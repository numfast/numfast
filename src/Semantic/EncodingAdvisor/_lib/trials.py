# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Empirical encoding trials: build real NFS v1 variants and measure them.

The advisor estimates from profile statistics; this module MEASURES. On a
bias-aware sample of the data it writes several storage variants through the
real NFS v1 writer and records, per variant:

    encoded size and ratio, write time, open time, time to first query,
    cold (first) read, warm (second) read, decompression is inside the read,
    sampled peak RSS, the cost of typical operations on the decoded data,
    and the round-trip accuracy (values + validity compared exactly).

Reproducibility: fixed seed, one deterministic sample, variants in sorted
order; the result records the seed, the sample size and every variant's
knobs. Disk is bounded: each variant file is deleted right after it is
measured (unless the caller asks to keep it), and the trial directory is a
private temp directory -- never the user's cache root (refused explicitly).
"""

import time
import uuid
from pathlib import Path

import numpy as np

from . import context

TRIALS_VERSION = "encoding-trials-v1"
DEFAULT_VARIANTS = (
    {"name": "fast", "profile": "fast", "codecs": []},
    {"name": "compact-zstd", "profile": "compact", "codecs": ["zstd"]},
    {"name": "compact-zlib", "profile": "compact", "codecs": ["zlib"]},
    {"name": "compact-lz4", "profile": "compact", "codecs": ["lz4"]},
    {"name": "compact-zstd-small-pages", "profile": "compact",
     "codecs": ["zstd"], "page_bytes": 1 << 18},
    {"name": "fast-blocks", "profile": "fast", "codecs": [],
     "block_rows": 32768},
)


def _now():
    return time.perf_counter()


def _ms(t0):
    return (time.perf_counter() - t0) * 1000.0


def _rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2 ** 20
    except Exception:  # noqa: BLE001 - optional dependency
        pass
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:  # noqa: BLE001 - not available on Windows
        return None


def _median(xs):
    xs = sorted(xs)
    if not xs:
        return None
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2.0


def _nfs_record(c):
    lg = c["logical"]
    rec = {"name": c["name"], "logical": lg, "values": c["values"],
           "validity": c.get("validity")}
    if lg == "text":
        d = c.get("dictionary")
        if d is not None and np.asarray(c["values"]).dtype.kind in "iu":
            rec["physical"] = "dictionary"
            rec["code_type"] = "int32"
            rec["dictionary"] = {"values": d}
        else:
            rec["physical"] = "utf8"
    elif lg == "timestamp":
        rec["physical"] = "int64"
        rec["unit"] = "us"
    elif lg == "bool":
        rec["physical"] = "bool"
    elif lg in ("int8", "int16", "int32", "int64", "uint8", "uint16",
                "uint32", "uint64", "float16", "float32", "float64"):
        rec["physical"] = lg
    else:
        rec["physical"] = "int64"
    return rec


def _canon_validity(v):
    """All-True is the same thing as no validity sidecar (NFS drops it)."""
    if v is None:
        return None
    v = np.asarray(v, dtype=bool)
    return None if bool(v.all()) else v


def _same_values(a, b, dictionary=None):
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype == object or b.dtype == object or a.dtype.kind in "OU" \
            or b.dtype.kind in "OU":
        return bool(np.array_equal(a.astype(str), b.astype(str)))
    if a.dtype.kind == "f" or b.dtype.kind == "f":
        return bool(np.array_equal(a.astype(np.float64),
                                   b.astype(np.float64), equal_nan=True))
    return bool(np.array_equal(a, b))


def _dict_equal(src, got):
    if isinstance(src, dict):
        src = src.get("values", src)
    if src is None:
        return True
    if got is None:
        return False
    if hasattr(src, "utf8_data"):
        if "data" not in got or "offsets" not in got:
            return False
        return bytes(src.utf8_data) == bytes(got["data"]) and np.array_equal(
            np.asarray(src.offsets), np.asarray(got["offsets"]))
    if "values" in got:
        return [str(x) for x in src] == [str(x) for x in got["values"]]
    if "data" in got and "offsets" in got:
        offs = np.asarray(got["offsets"])
        data = bytes(got["data"])
        vals = [data[int(offs[i]):int(offs[i + 1])].decode("utf-8")
                for i in range(int(got.get("d", len(offs) - 1)))]
        return [str(x) for x in src] == vals
    return False


def _roundtrip(src_records, got):
    cols = got.get("columns") or {}
    bad = []
    for c in src_records:
        g = cols.get(c["name"])
        if g is None:
            bad.append({"column": c["name"], "why": "missing on read-back"})
            continue
        sv = _canon_validity(c.get("validity"))
        gv = _canon_validity(g.get("validity"))
        if (sv is None) != (gv is None) or (
                sv is not None and not np.array_equal(sv, gv)):
            bad.append({"column": c["name"], "why": "validity mismatch"})
            continue
        if c["logical"] == "null" or g.get("values") is None:
            # A null column has no value buffer: validity is its content.
            continue
        a_vals = np.asarray(c["values"])
        b_vals = np.asarray(g.get("values"))
        if sv is not None:
            a_vals, b_vals = a_vals[sv], b_vals[sv]
        if not _same_values(a_vals, b_vals, c.get("dictionary")):
            bad.append({"column": c["name"], "why": "value mismatch"})
            continue
        if c["logical"] == "text" and c.get("dictionary") is not None \
                and not _dict_equal(c["dictionary"], g.get("dictionary")):
            bad.append({"column": c["name"], "why": "dictionary mismatch"})
    return {"exact": not bad, "mismatches": bad}


def _ops_cost(columns, repeats=7):
    """Typical operations on the decoded sample, median ms."""
    out = {}
    for c in columns:
        vals = np.asarray(c["values"])
        if vals.dtype.kind not in "iuf":
            continue
        try:
            med = float(np.median(vals))
        except (TypeError, ValueError):
            continue
        filt, summ = [], []
        for _ in range(repeats):
            t0 = _now()
            _ = vals[vals > med]
            filt.append(_ms(t0))
            t0 = _now()
            _ = vals.sum()
            summ.append(_ms(t0))
        out[c["name"]] = {"filter_ms": round(_median(filt), 4),
                          "sum_ms": round(_median(summ), 4)}
    return out


def _check_tmp_dir(tmp_dir, kernel):
    root = None
    try:
        root = Path(kernel.alias["nfs_cache_default_root"]()).resolve()
    except Exception:  # noqa: BLE001
        pass
    p = Path(tmp_dir).resolve()
    if root is not None:
        try:
            p.relative_to(root)
        except ValueError:
            pass
        else:
            raise ValueError(
                f"trials: refusing to use the user's cache root {root} as "
                "scratch space. Fix: pass a private temp directory.")
    return p


def run_trials(records, *, variants=None, sample_rows=65536,
               seed=42, tmp_dir=None, keep_files=False, ops_repeats=7):
    """Write real NFS v1 variants of a sample and measure them."""
    import tempfile
    kernel = context.kernel()
    a = kernel.alias
    cols, row_count, _meta = a["profile_normalize"](records)
    if not cols:
        raise ValueError("trials: no columns")
    idx = a["profile_sample_indices"](row_count, sample_rows, seed)
    sample = [dict(c, values=c["values"][idx],
                   validity=(c["validity"][idx]
                             if c["validity"] is not None else None))
              for c in cols]
    nfs_recs = [_nfs_record(c) for c in sample]
    info = a["nfs_snapshot_codec_info"]()
    available = sorted(k for k, v in (info.get("available") or {}).items()
                       if v)
    variants = [dict(v) for v in (variants or DEFAULT_VARIANTS)]
    variants = [v for v in variants
                if not v.get("codecs") or all(c in available
                                              for c in v["codecs"])]
    variants.sort(key=lambda v: v["name"])
    tmp = _check_tmp_dir(tmp_dir or tempfile.mkdtemp(
        prefix="nf-s25-trials-"), kernel)
    tmp.mkdir(parents=True, exist_ok=True)
    raw_bytes = int(sum(np.asarray(c["values"]).nbytes
                        + (c["validity"].nbytes if c["validity"] is not None
                           else 0) for c in sample))
    out = []
    for v in variants:
        path = tmp / f"trial-{v['name']}-{uuid.uuid4().hex[:8]}.nfs"
        rss0 = _rss_mb()
        try:
            t0 = _now()
            a["nfs_snapshot_write"](
                str(path), "table", nfs_recs, profile=v["profile"],
                codecs=(v.get("codecs") or None),
                page_bytes=v.get("page_bytes"),
                block_rows=v.get("block_rows"))
            write_ms = _ms(t0)
            size = path.stat().st_size
            rss_write = _rss_mb()
            t0 = _now()
            # No mmap in trials: the temporary file must be deletable as soon
            # as the measurement ends (Windows refuses to delete a mapped
            # file). The decoder is the same; only the page source differs.
            h = a["nfs_snapshot_open"](str(path), mmap_read=False)
            open_ms = _ms(t0)
            try:
                finfo = a["nfs_snapshot_info"](h)
                b0 = a["nfs_snapshot_block_info"](h, 0)
                t0 = _now()
                first = a["nfs_snapshot_read"](
                    h, row_start=0, row_stop=int(b0["rows"]))
                ttff_ms = _ms(t0)
                t0 = _now()
                got = a["nfs_snapshot_read"](h)
                cold_ms = _ms(t0)
                t0 = _now()
                got2 = a["nfs_snapshot_read"](h)
                warm_ms = _ms(t0)
            finally:
                a["nfs_snapshot_close"](h)
            rt = _roundtrip(nfs_recs, got)
            rt2 = _roundtrip(nfs_recs, got2)
            ops = _ops_cost(got["columns"].values() if isinstance(
                got["columns"], dict) else got["columns"],
                repeats=ops_repeats)
            first_vals = next(iter(first["columns"].values()))
            t0 = _now()
            _ = np.asarray(first_vals["values"])
            first_query_ms = ttff_ms + _ms(t0)
            rss_peak = max(x for x in (rss0, rss_write, _rss_mb())
                           if x is not None) if any(
                x is not None for x in (rss0, rss_write, _rss_mb())) else None
            out.append({
                "variant": v["name"], "knobs": v,
                "encoded_bytes": int(size),
                "raw_sample_bytes": raw_bytes,
                "ratio": round(raw_bytes / size, 4) if size else None,
                "write_ms": round(write_ms, 3),
                "open_ms": round(open_ms, 3),
                "time_to_first_query_ms": round(first_query_ms, 3),
                "cold_read_ms": round(cold_ms, 3),
                "warm_read_ms": round(warm_ms, 3),
                "ops_ms": ops,
                "pages": int(finfo["page_count"]),
                "blocks": int(finfo["block_count"]),
                "profile": finfo["profile"],
                "roundtrip": rt,
                "roundtrip_warm": rt2,
                "rss_sampled_mb": (round(rss_peak, 1)
                                   if rss_peak is not None else None),
                "rss_note": "sampled process RSS, not a peak meter"
                            if rss_peak is not None else
                            "RSS unavailable in this process",
            })
        finally:
            if not keep_files:
                # The read-back arrays can be zero-copy views of the mmap:
                # drop every reference before unlinking (Windows refuses to
                # delete an open/mapped file).
                got = got2 = first = first_vals = h = None
                import gc
                gc.collect()
                try:
                    path.unlink()
                except OSError:
                    pass
    def rank(key):
        return [t["variant"] for t in sorted(
            (t for t in out if t.get(key) is not None),
            key=lambda t: (t[key], t["variant"]))]

    best = {}
    if out:
        best["compact"] = min(out, key=lambda t: (t["encoded_bytes"],
                                                 t["variant"]))["variant"]
        best["fast-ingest"] = min(out, key=lambda t: (t["write_ms"],
                                                     t["variant"]))["variant"]
        best["analytics"] = min(
            out, key=lambda t: (t["time_to_first_query_ms"]
                                + t["warm_read_ms"], t["variant"]))["variant"]
    return {
        "trials_version": TRIALS_VERSION,
        "seed": int(seed),
        "sample_rows": int(idx.size),
        "row_count": int(row_count),
        "columns": [c["name"] for c in cols],
        "available_codecs": available,
        "tmp_dir": str(tmp),
        "kept_files": bool(keep_files),
        "trials": out,
        "rankings": {"by_bytes": rank("encoded_bytes"),
                     "by_write_ms": rank("write_ms"),
                     "by_warm_read_ms": rank("warm_read_ms"),
                     "by_first_query_ms": rank("time_to_first_query_ms")},
        "best": best,
        "notes": [
            "cold read = first read in this process; the OS file cache is "
            "warm, so it is NOT a cold-disk number",
            "decompression is included in the read times",
            "ops_ms are measured on the decoded sample (codes for TEXT)",
            "variant files are deleted after measurement unless kept",
            "trial files are read without mmap so they are always deletable",
        ],
    }


__all__ = ["TRIALS_VERSION", "DEFAULT_VARIANTS", "run_trials"]

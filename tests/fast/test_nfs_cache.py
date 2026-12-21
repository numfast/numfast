# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Managed persistent dataset cache: keys, lifecycle, safety, concurrency.

Everything here goes through the public nf.prepare / nf.cache_open /
nf.cache_check / nf.cache_info / nf.cache_clear surface. The cache is a
directory of immutable NFS entries keyed by source content + parameters +
format/logic versions; these tests pin that a changed source, parameter or
logic version is never reused, that a half-written entry is never valid,
that concurrent writers converge on one entry, and that clearing the cache
can never delete user data.
"""

import gc
import hashlib
import json
import os
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import numfast as nf


# -- helpers ------------------------------------------------------------------

def make_df(rows=1000, seed=42):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "id": np.arange(rows, dtype=np.int32),
        "value": rng.random(rows),
        "label": np.where(np.arange(rows) % 3 == 0, "alpha", "beta"),
    })


def write_csv(path, df):
    df.to_csv(path, index=False)
    return str(path)


CSV_SCHEMA = {"value": "float64", "label": "text"}


def prep(tmp_path, source=None, **kw):
    kw.setdefault("cache_dir", str(tmp_path / "cache"))
    return nf.prepare(source if source is not None else "", **kw)


def cache_root(tmp_path):
    return str(tmp_path / "cache")


def prepare_df(tmp_path, df=None, **kw):
    df = make_df() if df is None else df
    csv = write_csv(tmp_path / "data.csv", df)
    kw.setdefault("cache_dir", cache_root(tmp_path))
    kw.setdefault("import_params", {"schema": CSV_SCHEMA})
    return csv, nf.prepare(csv, **kw)


def kernel():
    return nf.get_kernel()


def _age_entry(entry_dir, seconds=10000):
    """Age last_access so a touch WOULD rewrite the manifest (setup only)."""
    path = Path(entry_dir) / "manifest.json"
    man = json.loads(path.read_text(encoding="utf-8"))
    man["last_access"] = time.time() - seconds
    path.write_text(json.dumps(man, indent=1, sort_keys=True) + "\n",
                    encoding="utf-8")
    return man


def _tree_fingerprint(root):
    """Every managed file with its size, mtime and content hash."""
    out = {}
    for p in sorted(Path(root).rglob("*")):
        if p.is_file():
            st = p.stat()
            out[str(p.relative_to(root))] = (
                st.st_size, st.st_mtime_ns,
                hashlib.sha256(p.read_bytes()).hexdigest())
    return out


# -- multiprocess workers (real OS processes, not threads) --------------------

_TOUCH_WORKER = textwrap.dedent("""
    import json, os, sys, time
    from Storage.NfsCache._lib import cache
    entry, count, start = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    while not os.path.exists(start):
        time.sleep(0.001)
    ok = 0
    for _ in range(count):
        if cache.touch_entry(entry, interval=0):
            ok += 1
    print(json.dumps({"ok": ok}))
""")

_READER_WORKER = textwrap.dedent("""
    import json, os, sys, time
    path, stop = sys.argv[1], sys.argv[2]
    reads = bad = busy = 0
    while not os.path.exists(stop):
        try:
            raw = open(path, "rb").read()
        except FileNotFoundError:
            continue
        except PermissionError:
            busy += 1      # Windows sharing race during os.replace
            continue
        try:
            man = json.loads(raw)
            if not isinstance(man, dict) or "key" not in man:
                bad += 1
        except ValueError:
            bad += 1
        reads += 1
        time.sleep(0.0005)
    print(json.dumps({"reads": reads, "bad": bad, "busy": busy}))
""")

_CRASH_WORKER = textwrap.dedent("""
    import os, sys
    from Storage.NfsCache._lib import cache
    entry = sys.argv[1]
    lock = cache.EntryLock(entry)
    lock.acquire()
    with open(os.path.join(entry, "manifest.json.tmp-crash"), "wb") as fh:
        fh.write(b'{"partial":')
    os._exit(1)
""")


def _popen(code, args):
    return subprocess.Popen([sys.executable, "-c", code, *map(str, args)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, env=dict(os.environ))


def _finish(proc, timeout=300):
    out, err = proc.communicate(timeout=timeout)
    assert proc.returncode == 0, err
    lines = out.strip().splitlines()
    return json.loads(lines[-1]) if lines else None


# -- key: content, not name ---------------------------------------------------

def test_same_content_same_entry(tmp_path):
    df = make_df()
    a, e1 = prepare_df(tmp_path, df)
    csv2 = write_csv(tmp_path / "copy.csv", df)
    e2 = nf.prepare(csv2, cache_dir=cache_root(tmp_path),
                   import_params={"schema": CSV_SCHEMA})
    assert e1["key"] == e2["key"]
    assert e2["hit"] is True


def test_changed_content_is_never_reused(tmp_path):
    csv, e1 = prepare_df(tmp_path)
    df = make_df()
    df.loc[0, "id"] = 999999
    write_csv(csv, df)
    e2 = nf.prepare(csv, cache_dir=cache_root(tmp_path),
                   import_params={"schema": CSV_SCHEMA})
    assert e2["key"] != e1["key"]
    assert e2["hit"] is False
    got = nf.cache_open(csv, cache_dir=cache_root(tmp_path),
                        import_params={"schema": CSV_SCHEMA})
    assert int(got.column("id")._values[0]) == 999999


def test_same_size_and_mtime_change_is_caught_by_content(tmp_path):
    csv, e1 = prepare_df(tmp_path)
    st = os.stat(csv)
    raw = bytearray(Path(csv).read_bytes())
    i = raw.index(b"0,")          # first row, id 0 -> 7 keeps the byte length
    raw[i] = ord("7")
    Path(csv).write_bytes(bytes(raw))
    os.utime(csv, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert os.stat(csv).st_size == st.st_size
    res = nf.cache_check(csv, cache_dir=cache_root(tmp_path),
                         import_params={"schema": CSV_SCHEMA})
    assert res["hit"] is False


def test_stat_mode_is_an_explicit_opt_in_with_documented_risk(tmp_path):
    csv, e1 = prepare_df(tmp_path, verify="stat")
    assert nf.cache_check(csv, cache_dir=cache_root(tmp_path),
                          import_params={"schema": CSV_SCHEMA},
                          verify="stat")["hit"] is True
    st = os.stat(csv)
    raw = bytearray(Path(csv).read_bytes())
    i = raw.index(b"0,")
    raw[i] = ord("7")
    Path(csv).write_bytes(bytes(raw))
    os.utime(csv, ns=(st.st_atime_ns, st.st_mtime_ns))
    # Content mode catches it; stat mode trusts size+mtime by definition.
    assert nf.cache_check(csv, cache_dir=cache_root(tmp_path),
                          import_params={"schema": CSV_SCHEMA})["hit"] is False
    assert nf.cache_check(csv, cache_dir=cache_root(tmp_path),
                          import_params={"schema": CSV_SCHEMA},
                          verify="stat")["hit"] is True


def test_import_parameters_are_part_of_the_key(tmp_path):
    csv, e_all = prepare_df(tmp_path)
    e_one = nf.prepare(csv, cache_dir=cache_root(tmp_path),
                       import_params={"schema": CSV_SCHEMA,
                                      "columns": ["id"]})
    assert e_one["key"] != e_all["key"]
    assert [c["name"] for c in e_one["columns"]] == ["id"]


def test_conversion_settings_are_part_of_the_key(tmp_path):
    csv, e_fast = prepare_df(tmp_path)
    e_compact = nf.prepare(csv, cache_dir=cache_root(tmp_path),
                           import_params={"schema": CSV_SCHEMA},
                           profile="compact")
    e_blocks = nf.prepare(csv, cache_dir=cache_root(tmp_path),
                          import_params={"schema": CSV_SCHEMA},
                          block_rows=128)
    e_pages = nf.prepare(csv, cache_dir=cache_root(tmp_path),
                         import_params={"schema": CSV_SCHEMA},
                         page_bytes=4096, page_rows=256)
    keys = {e_fast["key"], e_compact["key"], e_blocks["key"], e_pages["key"]}
    assert len(keys) == 4
    assert nf.cache_info(cache_root(tmp_path))["valid_entries"] == 4


def test_nfs_format_version_is_part_of_the_key(tmp_path, monkeypatch):
    csv, e1 = prepare_df(tmp_path)
    a = kernel().alias
    real = a["nfs_snapshot_format_info"]
    monkeypatch.setitem(a, "nfs_snapshot_format_info",
                        lambda: {**real(), "version": [1, 1]})
    e2 = nf.prepare(csv, cache_dir=cache_root(tmp_path),
                    import_params={"schema": CSV_SCHEMA})
    assert e2["key"] != e1["key"]


def test_cache_logic_version_is_part_of_the_key(tmp_path, monkeypatch):
    csv, e1 = prepare_df(tmp_path)
    a = kernel().alias
    real = a["nfs_cache_version"]
    monkeypatch.setitem(a, "nfs_cache_version",
                        lambda: {**real(), "logic_version": 999})
    e2 = nf.prepare(csv, cache_dir=cache_root(tmp_path),
                    import_params={"schema": CSV_SCHEMA})
    assert e2["key"] != e1["key"]


def test_numfast_version_is_part_of_the_key(tmp_path, monkeypatch):
    from numfast.adapters import cache as cache_adapter
    csv, e1 = prepare_df(tmp_path)
    monkeypatch.setattr(cache_adapter, "_pkg_version", lambda: "9.9.9")
    e2 = nf.prepare(csv, cache_dir=cache_root(tmp_path),
                    import_params={"schema": CSV_SCHEMA})
    assert e2["key"] != e1["key"]


def test_importer_logic_version_is_part_of_the_key(tmp_path, monkeypatch):
    from numfast.adapters import cache as cache_adapter
    csv, e1 = prepare_df(tmp_path)
    monkeypatch.setattr(cache_adapter, "IMPORT_LOGIC_VERSION", 999)
    e2 = nf.prepare(csv, cache_dir=cache_root(tmp_path),
                    import_params={"schema": CSV_SCHEMA})
    assert e2["key"] != e1["key"]


# -- source kinds -------------------------------------------------------------

def test_object_source_is_content_addressed(tmp_path):
    df = make_df(100)
    t = nf.from_pandas(df)
    e1 = nf.prepare(t, cache_dir=cache_root(tmp_path))
    e2 = nf.prepare(nf.from_pandas(df), cache_dir=cache_root(tmp_path))
    assert e1["hit"] is False and e2["hit"] is True
    assert e1["key"] == e2["key"]


def test_object_content_change_misses(tmp_path):
    t = nf.from_pandas(make_df(100))
    e1 = nf.prepare(t, cache_dir=cache_root(tmp_path))
    t2 = nf.from_pandas(make_df(100, seed=7))
    e2 = nf.prepare(t2, cache_dir=cache_root(tmp_path))
    assert e1["key"] != e2["key"] and e2["hit"] is False


def test_ndarray_source_roundtrip(tmp_path):
    arr = np.arange(24, dtype=np.float32).reshape(4, 6)
    e = nf.prepare(arr, cache_dir=cache_root(tmp_path))
    got = nf.cache_open(arr, cache_dir=cache_root(tmp_path))
    assert np.array_equal(got, arr)
    assert e["hit"] is False
    assert nf.prepare(arr, cache_dir=cache_root(tmp_path))["hit"] is True


def test_external_loader_runs_only_on_miss(tmp_path):
    calls = []

    def loader():
        calls.append(1)
        return nf.from_pandas(make_df(50))

    e1 = nf.prepare(loader, identity="etag-1", cache_dir=cache_root(tmp_path))
    e2 = nf.prepare(loader, identity="etag-1", cache_dir=cache_root(tmp_path))
    e3 = nf.prepare(loader, identity="etag-2", cache_dir=cache_root(tmp_path))
    assert e1["hit"] is False and e2["hit"] is True and e3["hit"] is False
    assert len(calls) == 2


def test_external_loader_needs_identity(tmp_path):
    with pytest.raises(ValueError, match="identity"):
        nf.prepare(lambda: nf.from_pandas(make_df(5)),
                   cache_dir=cache_root(tmp_path))


def test_file_identity_skips_hashing_and_is_used_verbatim(tmp_path):
    csv, e1 = prepare_df(tmp_path, identity="release-2026-01")
    assert e1["source"]["kind"] == "file"
    assert e1["source"]["identity"] == "release-2026-01"
    assert "sha256" not in e1["source"]
    e2 = nf.prepare(csv, cache_dir=cache_root(tmp_path),
                    import_params={"schema": CSV_SCHEMA},
                    identity="release-2026-01")
    assert e2["hit"] is True


# -- open: prepared representation reused -------------------------------------

def test_cache_open_reuses_prepared_file_and_selects(tmp_path):
    csv, e1 = prepare_df(tmp_path)
    t = nf.cache_open(csv, cache_dir=cache_root(tmp_path),
                      import_params={"schema": CSV_SCHEMA})
    assert isinstance(t, nf.Table)
    assert sorted(t.names) == ["id", "label", "value"]
    sub = nf.cache_open(csv, cache_dir=cache_root(tmp_path),
                        import_params={"schema": CSV_SCHEMA},
                        columns=["value"], rows=(10, 20))
    assert sub.names == ["value"]
    assert len(sub) == 10


def test_prepared_payload_is_a_plain_nfs_file(tmp_path):
    csv, e1 = prepare_df(tmp_path)
    # Copy the payload out, clear the cache, and open the copy directly:
    # the prepared representation is an ordinary NFS file, not cache magic.
    out = tmp_path / "standalone.nfs"
    out.write_bytes(Path(e1["payload"]).read_bytes())
    nf.cache_clear(cache_root(tmp_path))
    t = nf.open(str(out))
    assert sorted(t.names) == ["id", "label", "value"]
    assert len(t) == 1000


def test_text_dictionary_is_preserved(tmp_path):
    df = make_df(2000)
    csv = write_csv(tmp_path / "t.csv", df)
    e = nf.prepare(csv, cache_dir=cache_root(tmp_path),
                   import_params={"schema": CSV_SCHEMA})
    text = [c for c in e["columns"] if c["logical"] == "text"]
    assert text and text[0]["physical"] == "dictionary"
    # One dictionary of D=2 values for 2000 rows: the dictionary is stored,
    # not expanded to N strings.
    assert e["stats"]["dictionary_entries"] == 1
    assert e["dictionary"][0]["d"] == 2
    t = nf.cache_open(csv, cache_dir=cache_root(tmp_path),
                      import_params={"schema": CSV_SCHEMA})
    s = t.column("label")
    assert s.dtype == "text"
    assert sorted(s._sidecar["values"]) == ["alpha", "beta"]
    assert len(s) == 2000


def test_reopen_in_a_new_process(tmp_path):
    csv, e1 = prepare_df(tmp_path)
    code = textwrap.dedent(f"""
        import json
        import numfast as nf
        e = nf.prepare({csv!r}, cache_dir={cache_root(tmp_path)!r},
                       import_params={{"schema": {CSV_SCHEMA!r}}})
        t = nf.cache_open({csv!r}, cache_dir={cache_root(tmp_path)!r},
                          import_params={{"schema": {CSV_SCHEMA!r}}},
                          columns=["id"])
        print(json.dumps({{"hit": e["hit"], "key": e["key"],
                          "rows": len(t)}}))
    """)
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True,
                          text=True, env=dict(os.environ))
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["hit"] is True
    assert out["key"] == e1["key"]
    assert out["rows"] == 1000


# -- lifecycle: atomic publication, interrupted writes -----------------------

def test_entry_has_manifest_and_no_staging_left(tmp_path):
    csv, e = prepare_df(tmp_path)
    entry = Path(e["entry_dir"])
    man = json.loads((entry / "manifest.json").read_text(encoding="utf-8"))
    assert man["key"] == e["key"]
    assert (entry / man["prepared"]["data_file"]).is_file()
    assert list((Path(cache_root(tmp_path)) / "tmp").iterdir()) == []


def test_interrupted_write_is_never_a_valid_entry(tmp_path, monkeypatch):
    from numfast.adapters import cache as cache_adapter
    csv = write_csv(tmp_path / "t.csv", make_df())
    real_save = cache_adapter._snapshot.save

    def broken_save(kernel, obj, path, **kw):
        Path(path).write_bytes(b"partial garbage")
        raise OSError("simulated crash while writing")

    monkeypatch.setattr(cache_adapter._snapshot, "save", broken_save)
    with pytest.raises(OSError, match="simulated crash"):
        nf.prepare(csv, cache_dir=cache_root(tmp_path),
                   import_params={"schema": CSV_SCHEMA})
    monkeypatch.setattr(cache_adapter._snapshot, "save", real_save)
    info = nf.cache_info(cache_root(tmp_path))
    assert info["valid_entries"] == 0
    res = nf.cache_check(csv, cache_dir=cache_root(tmp_path),
                         import_params={"schema": CSV_SCHEMA})
    assert res["hit"] is False
    e = nf.prepare(csv, cache_dir=cache_root(tmp_path),
                   import_params={"schema": CSV_SCHEMA})
    assert e["hit"] is False and Path(e["payload"]).is_file()


def test_failed_import_leaves_no_entry(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,not_an_int\n", encoding="utf-8")
    with pytest.raises(ValueError):
        nf.prepare(str(bad), cache_dir=cache_root(tmp_path))
    info = nf.cache_info(cache_root(tmp_path))
    assert info["valid_entries"] == 0 and info["entry_count"] == 0


def test_missing_payload_is_a_miss_and_rebuilds(tmp_path):
    csv, e = prepare_df(tmp_path)
    os.remove(e["payload"])
    res = nf.cache_check(csv, cache_dir=cache_root(tmp_path),
                         import_params={"schema": CSV_SCHEMA})
    assert res["hit"] is False
    e2 = nf.prepare(csv, cache_dir=cache_root(tmp_path),
                    import_params={"schema": CSV_SCHEMA})
    assert e2["hit"] is False
    assert Path(e2["payload"]).is_file()


def test_corrupt_payload_detected_and_repaired(tmp_path):
    csv, e = prepare_df(tmp_path)
    p = Path(e["payload"])
    raw = bytearray(p.read_bytes())
    raw[-40] ^= 0xFF                     # inside the footer
    p.write_bytes(bytes(raw))
    res = nf.cache_check(csv, cache_dir=cache_root(tmp_path),
                         import_params={"schema": CSV_SCHEMA})
    assert res["hit"] is False
    t = nf.cache_open(csv, cache_dir=cache_root(tmp_path),
                      import_params={"schema": CSV_SCHEMA})
    assert len(t) == 1000 and sorted(t.names) == ["id", "label", "value"]


def test_corrupt_manifest_is_a_miss(tmp_path):
    csv, e = prepare_df(tmp_path)
    Path(e["entry_dir"], "manifest.json").write_text("{not json", "utf-8")
    res = nf.cache_check(csv, cache_dir=cache_root(tmp_path),
                         import_params={"schema": CSV_SCHEMA})
    assert res["hit"] is False and res["reason"] == "corrupt-manifest"
    e2 = nf.prepare(csv, cache_dir=cache_root(tmp_path),
                    import_params={"schema": CSV_SCHEMA})
    assert e2["hit"] is False and e2["key"] == e["key"]


def test_page_corruption_is_repaired_on_open(tmp_path):
    csv, e = prepare_df(tmp_path)
    p = Path(e["payload"])
    raw = bytearray(p.read_bytes())
    raw[64] ^= 0xFF                       # first stored page, not the footer
    p.write_bytes(bytes(raw))
    t = nf.cache_open(csv, cache_dir=cache_root(tmp_path),
                      import_params={"schema": CSV_SCHEMA})
    assert len(t) == 1000 and sorted(t.names) == ["id", "label", "value"]
    assert nf.cache_check(csv, cache_dir=cache_root(tmp_path),
                          import_params={"schema": CSV_SCHEMA})["hit"] is True


def test_disk_full_during_write_leaves_no_entry(tmp_path, monkeypatch):
    import errno
    from numfast.adapters import cache as cache_adapter
    csv = write_csv(tmp_path / "t.csv", make_df())

    def full(kernel, obj, path, **kw):
        Path(path).write_bytes(b"x" * 4096)
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(cache_adapter._snapshot, "save", full)
    with pytest.raises(OSError, match="No space left"):
        nf.prepare(csv, cache_dir=cache_root(tmp_path),
                   import_params={"schema": CSV_SCHEMA})
    info = nf.cache_info(cache_root(tmp_path))
    assert info["valid_entries"] == 0 and info["entry_count"] == 0
    assert info["tmp_bytes"] == 0        # the staging directory was removed


def test_dependent_intermediate_is_invalidated_by_its_source(tmp_path):
    """A cached intermediate names its upstream content, so it invalidates."""
    df = make_df(200)
    csv, e1 = prepare_df(tmp_path, df)
    t1 = nf.cache_open(csv, cache_dir=cache_root(tmp_path),
                       import_params={"schema": CSV_SCHEMA})
    app = nf.app()
    agg = app.query(t1).group("label", {"value": ("sum",)}).compile()
    mid = tmp_path / "intermediate.nfs"
    nf.save(agg, str(mid))
    e_mid1 = nf.prepare(str(mid), cache_dir=cache_root(tmp_path))
    # Same input -> same intermediate key.
    assert nf.prepare(str(mid), cache_dir=cache_root(tmp_path))["hit"] is True
    # Change the upstream source: the intermediate's content changes, so its
    # cache key changes and the old entry is not served.
    df2 = df.copy()
    df2.loc[0, "value"] = 123.5
    write_csv(tmp_path / "data.csv", df2)
    t2 = nf.cache_open(csv, cache_dir=cache_root(tmp_path),
                       import_params={"schema": CSV_SCHEMA})
    agg2 = app.query(t2).group("label", {"value": ("sum",)}).compile()
    nf.save(agg2, str(mid))
    e_mid2 = nf.prepare(str(mid), cache_dir=cache_root(tmp_path))
    assert e_mid2["key"] != e_mid1["key"]
    assert e_mid2["hit"] is False


def test_manifest_payload_escape_is_refused(tmp_path):
    csv, e = prepare_df(tmp_path)
    man_path = Path(e["entry_dir"], "manifest.json")
    man = json.loads(man_path.read_text(encoding="utf-8"))
    man["prepared"]["data_file"] = "../../outside.nfs"
    man_path.write_text(json.dumps(man), encoding="utf-8")
    res = nf.cache_check(csv, cache_dir=cache_root(tmp_path),
                         import_params={"schema": CSV_SCHEMA})
    assert res["hit"] is False and res["reason"] == "corrupt-manifest"


# -- concurrency --------------------------------------------------------------

def test_concurrent_prepare_threads_converge_on_one_entry(tmp_path):
    csv = write_csv(tmp_path / "t.csv", make_df(5000))
    root = cache_root(tmp_path)
    results, errors = [], []

    def work():
        try:
            results.append(nf.prepare(csv, cache_dir=root,
                                      import_params={"schema": CSV_SCHEMA}))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    assert len({r["key"] for r in results}) == 1
    assert sum(1 for r in results if not r["hit"]) == 1
    info = nf.cache_info(root)
    assert info["valid_entries"] == 1 and info["entry_count"] == 1


def test_concurrent_prepare_processes_converge_on_one_entry(tmp_path):
    csv = write_csv(tmp_path / "t.csv", make_df(20000))
    root = cache_root(tmp_path)
    code = textwrap.dedent(f"""
        import json
        import numfast as nf
        e = nf.prepare({csv!r}, cache_dir={root!r},
                       import_params={{"schema": {CSV_SCHEMA!r}}})
        print(json.dumps({{"hit": e["hit"], "key": e["key"]}}))
    """)
    procs = [subprocess.Popen([sys.executable, "-c", code],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, env=dict(os.environ))
             for _ in range(4)]
    outs = []
    for p in procs:
        o, err = p.communicate(timeout=300)
        assert p.returncode == 0, err
        outs.append(json.loads(o.strip().splitlines()[-1]))
    assert len({o["key"] for o in outs}) == 1
    assert sum(1 for o in outs if not o["hit"]) == 1
    assert nf.cache_info(root)["valid_entries"] == 1


def test_touch_entry_threads_lose_no_updates(tmp_path):
    csv, e = prepare_df(tmp_path)
    entry = Path(e["entry_dir"])
    c = _cache_mod()
    results = []

    def work():
        for _ in range(20):
            results.append(c.touch_entry(entry, interval=0))

    threads = [threading.Thread(target=work) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 80 and all(results)
    man = json.loads((entry / "manifest.json").read_text(encoding="utf-8"))
    assert man["access_count"] == 80


def test_touch_entry_same_entry_multiprocess_loses_no_updates(tmp_path):
    csv, e = prepare_df(tmp_path)
    entry = Path(e["entry_dir"])
    man_path = entry / "manifest.json"
    barrier, stop = tmp_path / "go", tmp_path / "stop"
    reader = _popen(_READER_WORKER, [man_path, stop])
    writer_procs = [_popen(_TOUCH_WORKER, [entry, 25, barrier])
                    for _ in range(4)]
    barrier.write_text("go", encoding="utf-8")
    try:
        got = [_finish(p) for p in writer_procs]
    finally:
        stop.write_text("stop", encoding="utf-8")
    seen = _finish(reader)
    # Four processes x 25 read-modify-write touches: every increment counts.
    assert [g["ok"] for g in got] == [25, 25, 25, 25]
    man = json.loads(man_path.read_text(encoding="utf-8"))
    assert man["access_count"] == 100
    # The manifest was never observed torn while being replaced.
    assert seen["bad"] == 0 and seen["reads"] > 0


def test_touch_entry_different_entries_multiprocess(tmp_path):
    csv = write_csv(tmp_path / "t.csv", make_df(400))
    root = cache_root(tmp_path)
    entries = []
    for i in range(4):
        e = nf.prepare(csv, cache_dir=root,
                       import_params={"schema": CSV_SCHEMA},
                       block_rows=64 * (i + 1))
        entries.append(e["entry_dir"])
    barrier = tmp_path / "go"
    writers = [_popen(_TOUCH_WORKER, [d, 20, barrier]) for d in entries]
    barrier.write_text("go", encoding="utf-8")
    got = [_finish(p) for p in writers]
    assert all(g["ok"] == 20 for g in got)
    for d in entries:
        man = json.loads((Path(d) / "manifest.json")
                         .read_text(encoding="utf-8"))
        assert man["access_count"] == 20


def test_touch_entry_recovers_after_a_crashed_writer(tmp_path):
    c = _cache_mod()
    csv, e = prepare_df(tmp_path)
    entry = Path(e["entry_dir"])
    proc = _popen(_CRASH_WORKER, [entry])
    _, err = proc.communicate(timeout=60)
    assert proc.returncode == 1, err
    # The commit record is untouched and still valid; the crash left only a
    # temp manifest, never a torn manifest.
    assert c.read_manifest(entry)["key"] == e["key"]
    assert list(entry.glob("manifest.json.tmp-*"))
    # The OS released the dead process's file lock: a short timeout succeeds.
    probe = c.EntryLock(entry, timeout=5)
    probe.acquire()
    probe.release()
    assert c.touch_entry(entry, interval=0) is True
    assert c.read_manifest(entry)["access_count"] == 1
    assert not list(entry.glob("manifest.json.tmp-*"))


# -- ownership: cache vs user data -------------------------------------------

def test_clear_never_touches_user_files(tmp_path):
    user_file = tmp_path / "user.nfs"
    nf.save(nf.from_pandas(make_df(20)), str(user_file))
    csv, e = prepare_df(tmp_path)
    res = nf.cache_clear(cache_root(tmp_path))
    assert res["removed_entries"] == 1
    assert user_file.is_file()
    assert nf.open(str(user_file)).names == ["id", "value", "label"]


def test_clear_refuses_a_foreign_directory(tmp_path):
    foreign = tmp_path / "not_a_cache"
    foreign.mkdir()
    (foreign / "important.txt").write_text("keep me", encoding="utf-8")
    with pytest.raises(Exception, match="cache"):
        nf.cache_clear(str(foreign))
    assert (foreign / "important.txt").is_file()


def test_nonempty_directory_without_marker_is_never_adopted(tmp_path):
    d = tmp_path / "busy"
    d.mkdir()
    (d / "x.txt").write_text("x", encoding="utf-8")
    with pytest.raises(Exception, match="refusing"):
        nf.prepare(nf.from_pandas(make_df(5)), cache_dir=str(d))
    assert (d / "x.txt").is_file()


def test_clear_can_filter_by_key_and_age(tmp_path):
    csv = write_csv(tmp_path / "t.csv", make_df(50))
    root = cache_root(tmp_path)
    e1 = nf.prepare(csv, cache_dir=root, import_params={"schema": CSV_SCHEMA})
    e2 = nf.prepare(csv, cache_dir=root, import_params={"schema": CSV_SCHEMA},
                   profile="compact")
    res = nf.cache_clear(root, key=e1["key"])
    assert res["removed_entries"] == 1
    info = nf.cache_info(root)
    assert info["valid_entries"] == 1
    assert info["entries"][0]["key"] == e2["key"]
    res = nf.cache_clear(root, older_than=3600)
    assert res["removed_entries"] == 0


# -- size limit / eviction ----------------------------------------------------

def test_max_bytes_evicts_least_recently_used(tmp_path):
    csv = write_csv(tmp_path / "t.csv", make_df(2000))
    root = cache_root(tmp_path)
    e1 = nf.prepare(csv, cache_dir=root, import_params={"schema": CSV_SCHEMA})
    # Age the first entry so the LRU order is deterministic.
    man_path = Path(e1["entry_dir"], "manifest.json")
    man = json.loads(man_path.read_text(encoding="utf-8"))
    man["last_access"] = time.time() - 10000
    man_path.write_text(json.dumps(man), encoding="utf-8")
    e2 = nf.prepare(csv, cache_dir=root, import_params={"schema": CSV_SCHEMA},
                    profile="compact")
    one = max(e1["bytes"], e2["bytes"])
    nf.prepare(csv, cache_dir=root, import_params={"schema": CSV_SCHEMA},
               block_rows=64, max_bytes=one)
    info = nf.cache_info(root)
    keys = {e["key"] for e in info["entries"]}
    assert e1["key"] not in keys           # oldest evicted
    assert info["total_bytes"] <= one or len(keys) == 1


def _three_entries(tmp_path, rows=1000):
    csv = write_csv(tmp_path / "t.csv", make_df(rows))
    root = cache_root(tmp_path)
    entries = [
        nf.prepare(csv, cache_dir=root, import_params={"schema": CSV_SCHEMA}),
        nf.prepare(csv, cache_dir=root, import_params={"schema": CSV_SCHEMA},
                   profile="compact"),
        nf.prepare(csv, cache_dir=root, import_params={"schema": CSV_SCHEMA},
                   block_rows=64),
    ]
    return csv, root, entries


def test_max_bytes_none_is_unlimited(tmp_path):
    csv, root, entries = _three_entries(tmp_path)
    nf.prepare(csv, cache_dir=root, import_params={"schema": CSV_SCHEMA},
               block_rows=32, max_bytes=None)
    assert nf.cache_info(root)["valid_entries"] == 4


def test_max_bytes_zero_keeps_only_the_published_entry(tmp_path):
    csv, root, entries = _three_entries(tmp_path)
    e = nf.prepare(csv, cache_dir=root, import_params={"schema": CSV_SCHEMA},
                   block_rows=32, max_bytes=0)
    info = nf.cache_info(root)
    assert info["valid_entries"] == 1
    assert info["entries"][0]["key"] == e["key"]
    # The entry just prepared is the result of the call: it stays usable.
    assert Path(e["payload"]).is_file()
    assert len(nf.cache_open(csv, cache_dir=root,
                             import_params={"schema": CSV_SCHEMA},
                             block_rows=32, max_bytes=0)) == 1000
    for old in entries:
        assert not Path(old["entry_dir"]).exists()


def test_max_bytes_zero_on_a_hit_keeps_only_the_hit(tmp_path):
    csv, root, entries = _three_entries(tmp_path)
    # e2 is already cached: a hit still honours the bound, and never evicts
    # the entry the call just used.
    e = nf.prepare(csv, cache_dir=root, import_params={"schema": CSV_SCHEMA},
                   profile="compact", max_bytes=0)
    assert e["hit"] is True and e["key"] == entries[1]["key"]
    info = nf.cache_info(root)
    assert [r["key"] for r in info["entries"]] == [entries[1]["key"]]


def test_max_bytes_smaller_than_one_entry_keeps_the_published_entry(tmp_path):
    csv, root, entries = _three_entries(tmp_path, rows=500)
    e = nf.prepare(csv, cache_dir=root, import_params={"schema": CSV_SCHEMA},
                   block_rows=32, max_bytes=1)
    info = nf.cache_info(root)
    assert [r["key"] for r in info["entries"]] == [e["key"]]
    # Documented: the protected entry may alone exceed the budget.
    assert info["total_bytes"] == e["bytes"] > 1


def test_evict_zero_clears_all_managed_content(tmp_path):
    csv, root, entries = _three_entries(tmp_path, rows=500)
    junk = Path(root) / "entries" / "zz" / ("f" * 8)
    junk.mkdir(parents=True)
    (junk / "junk.bin").write_bytes(b"x" * 16)
    res = kernel().alias["nfs_cache_evict"](root, 0)
    assert res["max_bytes"] == 0
    assert set(res["evicted"]) == {e["key"] for e in entries} | {junk.name}
    info = nf.cache_info(root)
    assert info["valid_entries"] == 0 and info["entry_count"] == 0
    assert not junk.exists()
    assert (Path(root) / ".numfast-cache").is_file()


def test_evict_none_is_unlimited(tmp_path):
    csv, root, entries = _three_entries(tmp_path, rows=500)
    res = kernel().alias["nfs_cache_evict"](root, None)
    assert res["max_bytes"] is None
    assert res["evicted"] == [] and res["bytes_after"] == res["bytes_before"]
    assert nf.cache_info(root)["valid_entries"] == 3


def test_evict_positive_budget_evicts_lru(tmp_path):
    csv, root, entries = _three_entries(tmp_path)
    _age_entry(entries[0]["entry_dir"], 20000)
    budget = entries[1]["bytes"]
    res = kernel().alias["nfs_cache_evict"](root, budget)
    assert res["bytes_after"] <= budget
    assert entries[0]["key"] in res["evicted"]
    keys = {r["key"] for r in nf.cache_info(root)["entries"]}
    assert entries[1]["key"] not in keys   # second in LRU order, evicted next


def test_cache_info_reports_usage(tmp_path):
    csv, e = prepare_df(tmp_path)
    # Age the entry so the access touch (at most hourly) applies.
    man_path = Path(e["entry_dir"], "manifest.json")
    man = json.loads(man_path.read_text(encoding="utf-8"))
    man["last_access"] = time.time() - 10000
    man_path.write_text(json.dumps(man), encoding="utf-8")
    nf.cache_open(csv, cache_dir=cache_root(tmp_path),
                  import_params={"schema": CSV_SCHEMA})
    info = nf.cache_info(cache_root(tmp_path))
    assert info["valid_entries"] == 1
    assert info["total_bytes"] == e["bytes"]
    row = info["entries"][0]
    assert row["rows"] == 1000
    assert row["source"]["kind"] == "file"
    assert row["access_count"] >= 1


def test_cache_info_of_missing_root_does_not_create_it(tmp_path):
    root = tmp_path / "absent"
    info = nf.cache_info(str(root))
    assert info["exists"] is False and info["entry_count"] == 0
    assert not root.exists()


def test_cache_check_is_read_only_in_both_modes(tmp_path):
    csv, e = prepare_df(tmp_path)
    # Age the entry: a touch would now rewrite last_access/access_count.
    aged = _age_entry(e["entry_dir"])
    before = _tree_fingerprint(cache_root(tmp_path))
    for verify in ("content", "stat"):
        res = nf.cache_check(csv, cache_dir=cache_root(tmp_path),
                             import_params={"schema": CSV_SCHEMA},
                             verify=verify)
        assert res["hit"] is True, (verify, res)
    # Not one managed byte changed: manifest (LRU fields included), payload,
    # marker, lock files.
    assert _tree_fingerprint(cache_root(tmp_path)) == before
    man = json.loads((Path(e["entry_dir"]) / "manifest.json")
                     .read_text(encoding="utf-8"))
    assert man["access_count"] == aged["access_count"]
    assert man["last_access"] == aged["last_access"]


def test_cache_check_does_not_create_a_missing_root(tmp_path):
    csv = write_csv(tmp_path / "t.csv", make_df(10))
    root = tmp_path / "absent"
    for verify in ("content", "stat"):
        res = nf.cache_check(csv, cache_dir=str(root),
                             import_params={"schema": CSV_SCHEMA},
                             verify=verify)
        assert res["hit"] is False
    assert not root.exists()


# -- errors -------------------------------------------------------------------

def test_unknown_format_is_refused(tmp_path):
    p = tmp_path / "x.unknown"
    p.write_bytes(b"x")
    with pytest.raises(ValueError, match="format"):
        nf.prepare(str(p), cache_dir=cache_root(tmp_path))


def test_unknown_import_param_is_refused(tmp_path):
    csv = write_csv(tmp_path / "t.csv", make_df(10))
    with pytest.raises(ValueError, match="not supported"):
        nf.prepare(csv, cache_dir=cache_root(tmp_path),
                   import_params={"nonsense": 1})


def test_bad_profile_is_refused(tmp_path):
    csv = write_csv(tmp_path / "t.csv", make_df(10))
    with pytest.raises(ValueError, match="profile"):
        nf.prepare(csv, cache_dir=cache_root(tmp_path), profile="tiny")


def test_bad_verify_is_refused(tmp_path):
    csv = write_csv(tmp_path / "t.csv", make_df(10))
    with pytest.raises(ValueError, match="verify"):
        nf.prepare(csv, cache_dir=cache_root(tmp_path), verify="trust")


def test_nfs_source_roundtrip(tmp_path):
    df = make_df(300)
    nfs_path = tmp_path / "src.nfs"
    nf.save(nf.from_pandas(df), str(nfs_path))
    e = nf.prepare(str(nfs_path), cache_dir=cache_root(tmp_path))
    t = nf.cache_open(str(nfs_path), cache_dir=cache_root(tmp_path))
    assert len(t) == 300
    assert nf.prepare(str(nfs_path), cache_dir=cache_root(tmp_path))["hit"]
    assert e["rows"] == 300


# -- incremental append ------------------------------------------------------

def _grow(tmp_path, df, extra):
    df2 = pd.concat([df, extra], ignore_index=True)
    write_csv(tmp_path / "data.csv", df2)
    return df2


def test_incremental_append_reuses_the_base(tmp_path):
    df = make_df(1000)
    csv, e1 = prepare_df(tmp_path, df)
    extra = make_df(400, seed=7)
    _grow(tmp_path, df, extra)
    e2 = nf.prepare(csv, cache_dir=cache_root(tmp_path),
                    import_params={"schema": CSV_SCHEMA}, incremental=True)
    assert e2["hit"] is False
    assert e2["incremental"]["mode"] == "append"
    assert e2["incremental"]["base_key"] == e1["key"]
    assert e2["incremental"]["base_rows"] == 1000
    assert e2["incremental"]["appended_rows"] == 400
    assert e2["rows"] == 1400


def _assert_same_prepared(a, b):
    """Keys are compared by the caller; this is the data contract."""
    assert a.names == b.names
    assert len(a) == len(b)
    for name in a.names:
        x, y = a.column(name), b.column(name)
        assert x.dtype == y.dtype, name
        xv = None if x._validity is None else np.asarray(x._validity)
        yv = None if y._validity is None else np.asarray(y._validity)
        assert (xv is None) == (yv is None), name
        if xv is not None:
            assert np.array_equal(xv, yv), name
        assert np.array_equal(np.asarray(x._values),
                              np.asarray(y._values)), name
        if x.dtype == "text":
            assert list(x._sidecar["values"]) == list(y._sidecar["values"])


def _group_answer(t):
    app = nf.app()
    return app.query(t).group("label", {"value": ("sum",)}).compile() \
        .to_pandas().set_index("label").sort_index()


def test_incremental_result_equals_a_full_rebuild(tmp_path):
    # Two independent worlds: the incremental run grows its own source in its
    # own cache root; the full rebuild gets a separately written source and a
    # separate cache root. Nothing (source file, entry, payload) is shared, so
    # the comparison cannot be a cache hit compared with itself.
    base = make_df(800)
    grown = pd.concat([base, make_df(200, seed=3)], ignore_index=True)
    inc_dir, full_dir = tmp_path / "inc", tmp_path / "full"
    inc_dir.mkdir()
    full_dir.mkdir()
    inc_csv = write_csv(inc_dir / "data.csv", base)
    inc_root, full_root = str(inc_dir / "cache"), str(full_dir / "cache")
    e_base = nf.prepare(inc_csv, cache_dir=inc_root,
                        import_params={"schema": CSV_SCHEMA})
    # Grow the incremental source in place (the base entry stays as its base).
    write_csv(inc_dir / "data.csv", grown)
    e_inc = nf.prepare(inc_csv, cache_dir=inc_root,
                       import_params={"schema": CSV_SCHEMA},
                       incremental=True)
    # The full rebuild reads an independently written copy of the final data.
    full_csv = write_csv(full_dir / "data.csv", grown)
    e_full = nf.prepare(full_csv, cache_dir=full_root,
                        import_params={"schema": CSV_SCHEMA})
    # The append really happened, and both produce the same content key.
    assert e_inc["incremental"]["mode"] == "append"
    assert e_inc["incremental"]["base_key"] == e_base["key"]
    assert e_inc["incremental"]["appended_rows"] == 200
    assert e_inc["key"] == e_full["key"]
    assert e_inc["rows"] == e_full["rows"] == 1000
    assert e_inc["entry_dir"] != e_full["entry_dir"]
    assert Path(e_inc["entry_dir"]).resolve().is_relative_to(
        Path(inc_root).resolve())
    assert Path(e_full["entry_dir"]).resolve().is_relative_to(
        Path(full_root).resolve())
    t_inc = nf.cache_open(inc_csv, cache_dir=inc_root,
                          import_params={"schema": CSV_SCHEMA},
                          incremental=True)
    t_full = nf.cache_open(full_csv, cache_dir=full_root,
                           import_params={"schema": CSV_SCHEMA})
    _assert_same_prepared(t_inc, t_full)
    # And the final answer: same aggregate, and equal to the pandas oracle.
    a_inc, a_full = _group_answer(t_inc), _group_answer(t_full)
    pd.testing.assert_frame_equal(a_inc, a_full)
    oracle = grown.groupby("label")["value"].sum().sort_index()
    assert np.allclose(a_inc["value.sum"].to_numpy(), oracle.to_numpy(),
                       rtol=0, atol=1e-12)


def test_incremental_equality_check_detects_divergence(tmp_path, monkeypatch):
    # Negative control: with a deliberately wrong append the comparison used
    # above MUST fail. If it passed, the equality test would be vacuous.
    from numfast.adapters import cache as cache_adapter
    base = make_df(300)
    grown = pd.concat([base, make_df(100, seed=5)], ignore_index=True)
    inc_dir, full_dir = tmp_path / "inc", tmp_path / "full"
    inc_dir.mkdir()
    full_dir.mkdir()
    inc_csv = write_csv(inc_dir / "data.csv", base)
    inc_root, full_root = str(inc_dir / "cache"), str(full_dir / "cache")
    nf.prepare(inc_csv, cache_dir=inc_root,
               import_params={"schema": CSV_SCHEMA})
    write_csv(inc_dir / "data.csv", grown)
    real = cache_adapter._concat_tables

    def wrong(kernel, first, more):
        out = real(kernel, first, more)
        col = out.column("value")
        vals = np.asarray(col._values).copy()
        vals[-1] = vals[-1] + 1.0
        bad = type(col)(kernel, col.name, vals, col.dtype,
                        validity=col._validity, sidecar=col._sidecar,
                        schema=col._schema)
        return type(out)(kernel, {n: bad if n == "value" else out.column(n)
                                  for n in out.names})

    monkeypatch.setattr(cache_adapter, "_concat_tables", wrong)
    e_inc = nf.prepare(inc_csv, cache_dir=inc_root,
                       import_params={"schema": CSV_SCHEMA}, incremental=True)
    assert e_inc["incremental"]["mode"] == "append"
    full_csv = write_csv(full_dir / "data.csv", grown)
    nf.prepare(full_csv, cache_dir=full_root,
               import_params={"schema": CSV_SCHEMA})
    t_inc = nf.cache_open(inc_csv, cache_dir=inc_root,
                          import_params={"schema": CSV_SCHEMA},
                          incremental=True)
    t_full = nf.cache_open(full_csv, cache_dir=full_root,
                           import_params={"schema": CSV_SCHEMA})
    with pytest.raises(AssertionError):
        _assert_same_prepared(t_inc, t_full)
    with pytest.raises(AssertionError):
        pd.testing.assert_frame_equal(_group_answer(t_inc),
                                      _group_answer(t_full))


def test_incremental_is_not_used_for_a_rewrite(tmp_path):
    df = make_df(500)
    csv, _ = prepare_df(tmp_path, df)
    df2 = df.copy()
    df2.loc[3, "id"] = 999999
    write_csv(tmp_path / "data.csv", df2)
    e = nf.prepare(csv, cache_dir=cache_root(tmp_path),
                   import_params={"schema": CSV_SCHEMA}, incremental=True)
    assert e["incremental"] is None  # prefix changed -> full import
    t = nf.cache_open(csv, cache_dir=cache_root(tmp_path),
                      import_params={"schema": CSV_SCHEMA})
    assert int(t.column("id")._values[3]) == 999999


# -- corrupt manifests: wrong types are a miss, never a crash ----------------

def _cache_mod():
    from Storage.NfsCache._lib import cache
    return cache


@pytest.mark.parametrize("field,bad", [
    ("cache_version", "not-a-number"),
    ("prepared.data_bytes", "lots"),
    ("prepared.data_bytes", None),
    ("prepared.rows", "many"),
    ("prepared.columns", "id,value,label"),
    ("prepared.data_file", 7),
    ("last_access", "yesterday"),
    ("created_at", [1]),
    ("access_count", {"n": 1}),
    ("key", 7),
    ("key_fields", ["a"]),
    ("source", "somewhere"),
])
def test_wrong_typed_manifest_is_a_miss_and_rebuilds(tmp_path, field, bad):
    csv, e = prepare_df(tmp_path)
    man_path = Path(e["entry_dir"], "manifest.json")
    man = json.loads(man_path.read_text(encoding="utf-8"))
    target = man
    parts = field.split(".")
    for p in parts[:-1]:
        target = target[p]
    target[parts[-1]] = bad
    man_path.write_text(json.dumps(man), encoding="utf-8")
    res = nf.cache_check(csv, cache_dir=cache_root(tmp_path),
                         import_params={"schema": CSV_SCHEMA})
    assert res["hit"] is False
    assert nf.cache_info(cache_root(tmp_path))["valid_entries"] == 0
    kernel().alias["nfs_cache_evict"](cache_root(tmp_path), 0)  # no crash
    nf.cache_clear(cache_root(tmp_path), older_than=0)   # never a crash
    e2 = nf.prepare(csv, cache_dir=cache_root(tmp_path),
                    import_params={"schema": CSV_SCHEMA})
    assert e2["hit"] is False and e2["key"] == e["key"]
    assert Path(e2["payload"]).is_file()


def test_touch_entry_ignores_wrong_typed_usage(tmp_path):
    c = _cache_mod()
    d = tmp_path / "entry"
    d.mkdir()
    assert c.touch_entry(d, {"last_access": "x", "access_count": 1}) is False
    assert c.touch_entry(d, {"last_access": 0,
                             "access_count": {"a": 1}}) is False


# -- open_entry retry around a concurrent republication -----------------------

def test_open_entry_retries_once_around_a_concurrent_rename(tmp_path,
                                                            monkeypatch):
    csv, e = prepare_df(tmp_path)
    c = _cache_mod()
    fields = json.loads(
        Path(e["entry_dir"], "manifest.json").read_text(encoding="utf-8")
    )["key_fields"]
    real = c.validate_entry
    calls = {"n": 0}

    def flaky(entry_dir, key=None, verify_data=False):
        calls["n"] += 1
        if calls["n"] == 1:
            raise c.CacheMiss("simulated concurrent rename",
                              reason="missing-payload")
        return real(entry_dir, key=key, verify_data=verify_data)

    monkeypatch.setattr(c, "validate_entry", flaky)
    man, payload = c.open_entry(cache_root(tmp_path), fields)
    assert calls["n"] == 2
    assert man["key"] == e["key"] and Path(payload).is_file()


def test_open_entry_of_an_absent_entry_raises_after_two_attempts(tmp_path,
                                                                monkeypatch):
    c = _cache_mod()
    nf.cache_info(cache_root(tmp_path))  # root need not exist: no creation
    calls = {"n": 0}
    real = c.validate_entry

    def counting(*a, **kw):
        calls["n"] += 1
        return real(*a, **kw)

    monkeypatch.setattr(c, "validate_entry", counting)
    with pytest.raises(c.CacheMiss):
        c.open_entry(cache_root(tmp_path), {"absent": True})
    assert calls["n"] == 2


# -- in-process lock registry does not grow forever ---------------------------

def test_local_lock_registry_is_pruned_after_release(tmp_path):
    c = _cache_mod()
    entry = tmp_path / "entry"
    lock = c.EntryLock(entry)
    lock.acquire()
    path = str(lock.lock_path)
    assert c._local_locks.get(path) is lock._local
    lock.release()
    del lock
    gc.collect()
    assert path not in c._local_locks


# -- clear: locked entries and staging left by a killed process --------------

def test_clear_skips_a_locked_entry(tmp_path):
    c = _cache_mod()
    csv, e = prepare_df(tmp_path)
    entry = Path(e["entry_dir"])
    with c.EntryLock(entry):
        res = nf.cache_clear(cache_root(tmp_path))
        assert res["skipped_locked"] == 1
        assert res["removed_entries"] == 0
        assert entry.is_dir()
    res = nf.cache_clear(cache_root(tmp_path))
    assert res["removed_entries"] == 1
    assert not entry.exists()


def test_clear_gc_of_staging_left_by_a_killed_process(tmp_path):
    csv, e = prepare_df(tmp_path)
    root = Path(cache_root(tmp_path))
    tmp = root / "tmp"
    old = tmp / "12345-deadbeef"
    old.mkdir()
    (old / "data.nfs").write_bytes(b"partial")
    stale = time.time() - 7200
    os.utime(old, (stale, stale))
    fresh = tmp / "23456-cafe"
    fresh.mkdir()
    (fresh / "data.nfs").write_bytes(b"partial")
    res = nf.cache_clear(str(root))
    assert res["removed_tmp"] == 1
    assert not old.exists()
    assert fresh.exists()               # newer than the grace period
    assert res["tmp_bytes"] == 7


# -- RAM limit: bounded page cache through the S22 API -----------------------

def test_cache_open_honours_cache_bytes(tmp_path):
    csv, e = prepare_df(tmp_path)
    kw = {"cache_dir": cache_root(tmp_path),
          "import_params": {"schema": CSV_SCHEMA}}
    big = nf.cache_open(csv, cache_bytes=8 << 20, **kw)
    small = nf.cache_open(csv, cache_bytes=1 << 20, **kw)
    none = nf.cache_open(csv, cache_bytes=0, **kw)
    for t in (big, small, none):
        assert len(t) == 1000
        assert np.array_equal(np.asarray(t.column("id")._values),
                              np.arange(1000, dtype=np.int32))
    assert big._nfs_stats["cache_bytes"] == 8 << 20
    assert small._nfs_stats["cache_bytes"] == 1 << 20
    assert none._nfs_stats["cache_bytes"] == 0
    assert small._nfs_stats["cache_used"] <= 1 << 20
    # A compressed (compact) payload materializes pages, so the bounded page
    # cache is actually populated: the limit must hold and 0 must cache
    # nothing, with the same answer in every case.
    nf.prepare(csv, profile="compact", **kw)
    for limit in (0, 1 << 20, 8 << 20):
        t = nf.cache_open(csv, profile="compact", cache_bytes=limit, **kw)
        st = t._nfs_stats
        assert st["cache_bytes"] == limit
        assert st["cache_used"] <= limit
        assert st["materialized_pages"] > 0
        assert len(t) == 1000
        assert np.array_equal(np.asarray(t.column("id")._values),
                              np.arange(1000, dtype=np.int32))
        if limit == 0:
            assert st["cache_entries"] == 0
        elif limit == 8 << 20:
            assert st["cache_entries"] > 0

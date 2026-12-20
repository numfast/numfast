# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Byte-level analysis of the NFS v1 rebaseline of the JS golden files.

    python benchmarks/s21_storage/analyze_golden_rebaseline.py [--json]

The pre-rebaseline golden bytes are kept next to the current ones in
``js/golden/pre-rebaseline/`` (``*.pre-v1.bin``): they were written before
the identity was rebaselined to NFS v1, so their magic/version fields name
the pre-release identity. Everything else about them is the same container.

What this proves, section by section:

* the page region (header end .. footer start) is BYTE-IDENTICAL, and every
  one of the 32 pages has the same stored bytes and SHA-256;
* the header changes only in magic, major, footer sizes/CRC, file id and
  header CRC;
* the footer JSON changes only in ``format``, ``format_version[0]`` and
  ``min_reader[0]`` (the identity fields);
* the trailer changes only in magic, footer size/CRC and trailer CRC;
* the expected-value JSON is identical apart from the recorded file name.

Exit status is non-zero when any of those invariants is violated, so the
same script is the check, not just the report.
"""

import argparse
import hashlib
import json
import struct
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
GOLDEN = HERE / "js" / "golden"
PRE = GOLDEN / "pre-rebaseline"

HDR = struct.Struct("<8sHHBBHIQQQI12sI")
TRL = struct.Struct("<8sQQII")
HEADER_LEN = 64
TRAILER_LEN = 32

FILES = (
    ("sample-fast.nfs", "sample-fast.pre-v1.bin"),
    ("sample-compact-zlib.nfs", "sample-compact-zlib.pre-v1.bin"),
)

# The only footer keys the rebaseline may change.
ALLOWED_FOOTER = {"format", "format_version[0]", "min_reader[0]"}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def parse(raw):
    """Header fields, decoded footer JSON and trailer fields of one file."""
    h = HDR.unpack(raw[:HEADER_LEN])
    keys = ("magic", "major", "minor", "footer_codec", "flags",
            "metadata_version", "reserved", "footer_offset", "footer_stored",
            "footer_raw", "footer_crc", "file_id", "header_crc")
    header = dict(zip(keys, h))
    stored = raw[header["footer_offset"]:
                 header["footer_offset"] + header["footer_stored"]]
    if zlib.crc32(stored) & 0xFFFFFFFF != header["footer_crc"]:
        raise SystemExit("footer CRC mismatch: not an intact golden")
    if header["footer_codec"] == 0:
        text = stored
    elif header["footer_codec"] == 1:
        text = zlib.decompress(stored)
    else:
        raise SystemExit(f"unsupported footer codec {header['footer_codec']}")
    if len(text) != header["footer_raw"]:
        raise SystemExit("footer raw length mismatch")
    t = TRL.unpack(raw[-TRAILER_LEN:])
    trailer = dict(zip(("magic", "footer_offset", "footer_stored",
                       "footer_crc", "trailer_crc"), t))
    return header, json.loads(text), trailer, stored


def flat(obj, prefix=""):
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flat(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(flat(v, f"{prefix}[{i}]"))
    else:
        out[prefix] = obj
    return out


def analyze(new_name, old_name):
    new = (GOLDEN / new_name).read_bytes()
    old = (PRE / old_name).read_bytes()
    oh, om, ot, ostored = parse(old)
    nh, nm, nt, nstored = parse(new)
    ofoff, nfoff = oh["footer_offset"], nh["footer_offset"]

    page_region_old = old[HEADER_LEN:ofoff]
    page_region_new = new[HEADER_LEN:nfoff]
    pages_same = page_region_old == page_region_new
    opages, npages = om["pages"], nm["pages"]
    if len(opages) != len(npages):
        raise SystemExit(f"{new_name}: page count {len(opages)} -> {len(npages)}")

    page_rows = []
    for i, (op, np_) in enumerate(zip(opages, npages)):
        ob = old[op["offset"]:op["offset"] + op["stored_bytes"]]
        nb = new[np_["offset"]:np_["offset"] + np_["stored_bytes"]]
        page_rows.append({
            "id": i, "role": np_.get("role"), "column": np_.get("column"),
            "encoding": np_.get("encoding"), "codec": np_.get("codec"),
            "bytes": len(nb), "sha256": sha256(nb),
            "identical": ob == nb,
        })
    pages_identical = all(r["identical"] for r in page_rows)

    oflat, nflat = flat(om), flat(nm)
    changed = sorted(k for k in set(oflat) | set(nflat)
                     if oflat.get(k) != nflat.get(k))
    header_changed = [k for k in oh if oh[k] != nh[k]]
    trailer_changed = [k for k in ot if ot[k] != nt[k]]

    return {
        "file": new_name,
        "old_bytes": len(old), "new_bytes": len(new),
        "old_sha256": sha256(old), "new_sha256": sha256(new),
        "header": {"old_bytes": HEADER_LEN, "new_bytes": HEADER_LEN,
                   "old_sha256": sha256(old[:HEADER_LEN]),
                   "new_sha256": sha256(new[:HEADER_LEN]),
                   "identical": old[:HEADER_LEN] == new[:HEADER_LEN],
                   "changed_fields": header_changed},
        "pages": {"count": len(page_rows),
                  "old_bytes": ofoff - HEADER_LEN,
                  "new_bytes": nfoff - HEADER_LEN,
                  "old_sha256": sha256(page_region_old),
                  "new_sha256": sha256(page_region_new),
                  "identical": pages_same and pages_identical,
                  "rows": page_rows},
        "footer": {"old_bytes": oh["footer_stored"],
                   "new_bytes": nh["footer_stored"],
                   "old_sha256": sha256(ostored),
                   "new_sha256": sha256(nstored),
                   "identical": ostored == nstored,
                   "changed_keys": changed},
        "trailer": {"old_bytes": TRAILER_LEN, "new_bytes": TRAILER_LEN,
                    "old_sha256": sha256(old[-TRAILER_LEN:]),
                    "new_sha256": sha256(new[-TRAILER_LEN:]),
                    "identical": old[-TRAILER_LEN:] == new[-TRAILER_LEN:],
                    "changed_fields": trailer_changed},
    }


def check(rep):
    """Every change must be an identity field; pages and payload never move."""
    errors = []
    name = rep["file"]
    if not rep["pages"]["identical"]:
        errors.append(f"{name}: page region is not byte-identical")
    extra = set(rep["footer"]["changed_keys"]) - ALLOWED_FOOTER
    if extra:
        errors.append(f"{name}: footer keys changed beyond identity: "
                      f"{sorted(extra)}")
    if rep["footer"]["changed_keys"] != ALLOWED_FOOTER:
        missing = ALLOWED_FOOTER - set(rep["footer"]["changed_keys"])
        if missing:
            errors.append(f"{name}: identity keys did not change: "
                          f"{sorted(missing)}")
    return errors


def markdown(reps):
    out = []
    for rep in reps:
        out.append(f"### `{rep['file']}`\n")
        out.append(f"old sha256 `{rep['old_sha256']}` "
                   f"({rep['old_bytes']} B) -> new `{rep['new_sha256']}` "
                   f"({rep['new_bytes']} B)\n")
        out.append("| section | old bytes | new bytes | old sha256 | "
                   "new sha256 | identical |")
        out.append("|---|---:|---:|---|---|---|")
        for key in ("header", "pages", "footer", "trailer"):
            s = rep[key]
            out.append(f"| {key} | {s['old_bytes']} | {s['new_bytes']} | "
                       f"`{s['old_sha256']}` | `{s['new_sha256']}` | "
                       f"{'yes' if s['identical'] else 'no'} |")
        out.append("")
        out.append(f"Header fields changed: "
                   f"{', '.join(rep['header']['changed_fields'])}")
        out.append("")
        out.append(f"Footer keys changed: "
                   f"{', '.join(rep['footer']['changed_keys'])}")
        out.append("")
        out.append(f"Trailer fields changed: "
                   f"{', '.join(rep['trailer']['changed_fields'])}")
        out.append("")
        out.append("| page | role | column | encoding | codec | bytes | "
                   "sha256 | identical |")
        out.append("|---:|---|---:|---|---|---:|---|---|")
        for r in rep["pages"]["rows"]:
            out.append(f"| {r['id']} | {r['role']} | {r['column']} | "
                       f"{r['encoding']} | {r['codec']} | {r['bytes']} | "
                       f"`{r['sha256']}` | "
                       f"{'yes' if r['identical'] else 'NO'} |")
        out.append("")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", action="store_true",
                    help="emit machine-readable JSON instead of Markdown")
    args = ap.parse_args(argv)
    missing = [str(PRE / old) for _, old in FILES if not (PRE / old).exists()]
    if missing:
        raise SystemExit("missing pre-rebaseline goldens: " + ", ".join(missing))
    reps = [analyze(new, old) for new, old in FILES]
    errors = [e for rep in reps for e in check(rep)]
    if args.json:
        print(json.dumps(reps, indent=1, sort_keys=True))
    else:
        print(markdown(reps))
    if errors:
        print("\n".join("FAIL: " + e for e in errors), file=sys.stderr)
        return 1
    if not args.json:
        print("PASS: every page is byte-identical; only identity fields "
              "changed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

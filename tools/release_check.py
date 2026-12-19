#!/usr/bin/env python3
# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Release-time consistency checks for the native artefacts and dist/.

Three questions, each answered from bytes rather than from a filename:

1. ``--artifacts`` - does every native artefact that is present export
   exactly the ``nf_*`` surface recorded in ``numfast-native/abi/census.json``,
   including the ``nf_abi_version`` handshake? A DLL, SO or WASM whose export
   set drifted from the census is a loader-visible ABI change and fails here.
2. ``--wheel PATH`` - does a built wheel contain the native binary built from
   this tree, and Python sources that are actually this tree's sources? A
   wheel is stale when its binary or any of its modules differs from the
   checkout; comparing hashes catches that even when the filename says the
   same version.
3. ``--dist DIR`` - runs the wheel check over every ``*.whl`` in a dist
   directory, so a stale build cannot reach a release unnoticed.

No third-party dependency: PE, ELF and WASM are parsed by hand, and the
wheel is read with ``zipfile``.

Usage:
    python tools/release_check.py --artifacts [--strict-hashes]
    python tools/release_check.py --wheel dist/numfast-*.whl [--allow-repaired-native]
    python tools/release_check.py --dist dist [--allow-repaired-native]
"""

import argparse
import hashlib
import json
import struct
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CENSUS = ROOT / "numfast-native" / "abi" / "census.json"
NATIVE_DIR = ROOT / "src" / "numfast" / "_native"
WASM = ROOT / "numfast-native" / "ts" / "dist" / "numfast_native.wasm"
PYPROJECT = ROOT / "pyproject.toml"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


# --- artefact readers ------------------------------------------------------

def pe_exports(d):
    """Named exports of a PE32+ image, from the export directory."""
    e = struct.unpack_from("<I", d, 0x3C)[0]
    if d[e:e + 4] != b"PE\0\0":
        raise ValueError("not a PE image")
    nsec = struct.unpack_from("<H", d, e + 6)[0]
    opt = e + 24
    magic = struct.unpack_from("<H", d, opt)[0]
    dd = opt + (112 if magic == 0x20B else 96)
    exp_rva = struct.unpack_from("<I", d, dd)[0]
    sec_off = opt + struct.unpack_from("<H", d, e + 20)[0]
    secs = []
    for i in range(nsec):
        o = sec_off + i * 40
        va = struct.unpack_from("<I", d, o + 12)[0]
        vsz = struct.unpack_from("<I", d, o + 8)[0]
        raw = struct.unpack_from("<I", d, o + 20)[0]
        secs.append((va, vsz, raw))

    def rva2off(rva):
        for va, vsz, raw in secs:
            if va <= rva < va + max(vsz, 1):
                return rva - va + raw
        raise ValueError("RVA %#x outside every section" % rva)

    off = rva2off(exp_rva)
    nnames = struct.unpack_from("<I", d, off + 24)[0]
    names_off = rva2off(struct.unpack_from("<I", d, off + 32)[0])
    names = []
    for i in range(nnames):
        o = rva2off(struct.unpack_from("<I", d, names_off + i * 4)[0])
        names.append(d[o:d.index(b"\0", o)].decode())
    return names


def elf_dynamic_exports(d):
    """Defined dynamic symbols of an ELF64 shared object, by name."""
    if d[:4] != b"\x7fELF" or d[4] != 2:
        raise ValueError("not an ELF64 file")
    shoff = struct.unpack_from("<Q", d, 0x28)[0]
    shentsize = struct.unpack_from("<H", d, 0x3A)[0]
    shnum = struct.unpack_from("<H", d, 0x3C)[0]

    def sh(i):
        o = shoff + i * shentsize
        return struct.unpack_from("<IIQQQQIIQQ", d, o)

    sections = [sh(i) for i in range(shnum)]
    names = []
    for sec in sections:
        if sec[1] != 11:  # SHT_DYNSYM
            continue
        _, _, _, _, offset, size, link, _, _, entsize = sec
        str_off = sections[link][4]
        for o in range(offset, offset + size, entsize or 24):
            st_name, st_info, st_other, st_shndx = struct.unpack_from("<IBBH", d, o)
            if st_shndx == 0 or not st_name:
                continue
            end = d.index(b"\0", str_off + st_name)
            names.append(d[str_off + st_name:end].decode())
    return names


def wasm_exports(d):
    """Export names of a WebAssembly module, from the export section."""
    if d[:4] != b"\0asm":
        raise ValueError("not a WASM module")

    def uleb(i):
        r = s = 0
        while True:
            b = d[i]
            i += 1
            r |= (b & 0x7F) << s
            if not b & 0x80:
                return r, i
            s += 7

    i = 8
    while i < len(d):
        sid = d[i]
        i += 1
        size, i = uleb(i)
        if sid == 7:
            n, j = uleb(i)
            out = []
            for _ in range(n):
                ln, j = uleb(j)
                out.append(d[j:j + ln].decode())
                j += ln + 1
                _, j = uleb(j)
            return out
        i += size
    return []


# --- checks ----------------------------------------------------------------

class Failure(Exception):
    pass


def load_census():
    doc = json.loads(CENSUS.read_text(encoding="utf-8"))
    return doc, set(doc["symbols"]), doc["_meta"]


def check_one(label, data, names, census):
    nf = {n for n in names if n.startswith("nf_")}
    missing = sorted(census - nf)
    extra = sorted(nf - census)
    if missing or extra:
        raise Failure(
            "%s: export surface differs from the census (%d vs %d)\n"
            "  missing: %s\n  extra:   %s"
            % (label, len(nf), len(census), missing[:8] or "-", extra[:8] or "-"))
    if "nf_abi_version" not in nf:
        raise Failure("%s: no nf_abi_version handshake export" % label)
    print("OK  %-9s %8d B  sha256 %s  %d nf_* exports"
          % (label, len(data), sha256(data)[:16] + "...", len(nf)))


def recorded_wasm_hashes(meta):
    """The accepted sha256 values of the shipped WASM, however recorded.

    WASM bytes depend on the building toolchain and host, so the census may
    record one hash (a string), several (a list), or a mapping name -> hash.
    """
    rec = meta.get("wasm_artifact_sha256_shipped")
    if not rec:
        return []
    if isinstance(rec, str):
        return [rec]
    if isinstance(rec, dict):
        return [str(v) for v in rec.values() if v]
    return [str(v) for v in rec if v]


def check_artifacts(strict_hashes=False):
    _, census, meta = load_census()
    found = 0
    for path, reader, label in (
        (NATIVE_DIR / "numfast_native.dll", pe_exports, "DLL"),
        (NATIVE_DIR / "libnumfast_native.so", elf_dynamic_exports, "SO"),
        (WASM, wasm_exports, "WASM"),
    ):
        if not path.exists():
            continue
        found += 1
        data = path.read_bytes()
        check_one(label, data, reader(data), census)
        if label == "WASM":
            # The recorded hashes are the RELEASE machine's bytes; a different
            # rustc or host legitimately produces a different module with the
            # same export surface. The surface above is the hard check; the
            # hash is checked only when asked (release machine).
            h = sha256(data)
            recorded = recorded_wasm_hashes(meta)
            if strict_hashes and not recorded:
                raise Failure("--strict-hashes: the census records no "
                              "wasm_artifact_sha256_shipped")
            if recorded and h not in recorded:
                msg = ("WASM sha256 %s is not one of the recorded shipped hashes [%s]"
                       % (h, ", ".join(r[:12] + "..." for r in recorded)))
                if strict_hashes:
                    raise Failure(msg + "; re-record the census on the release machine")
                print("WARN %s (local build differs from the recorded release bytes)"
                      % msg)
    if not found:
        raise Failure("no native artefact found under %s" % NATIVE_DIR)
    print("artefacts agree with %s" % CENSUS.relative_to(ROOT))


def _pyproject_version():
    import re
    m = re.search(r'^version\s*=\s*"([^"]+)"', PYPROJECT.read_text(encoding="utf-8"), re.M)
    if not m:
        raise Failure("no version in %s" % PYPROJECT)
    return m.group(1)


def check_wheel(wheel_path, allow_repaired_native=False):
    wheel_path = Path(wheel_path)
    version = _pyproject_version()
    z = zipfile.ZipFile(wheel_path)
    names = z.namelist()

    # 1. the wheel says it is this tree's version
    dist_info = {n.split("/")[0] for n in names if ".dist-info/" in n}
    expected = "numfast-%s.dist-info" % version
    if expected not in dist_info:
        raise Failure("%s: %s not present (found %s); the wheel is from another version"
                      % (wheel_path.name, expected, sorted(dist_info)))

    # 2. the native binary is exactly the source binary
    bin_name = next((n for n in names
                     if n.startswith("numfast/_native/")
                     and n.endswith((".dll", ".so", ".dylib"))), None)
    if bin_name is None:
        raise Failure("%s: no native binary inside" % wheel_path.name)
    src_bin = NATIVE_DIR / Path(bin_name).name
    if not src_bin.exists():
        raise Failure("%s: wheel carries %s but the tree has no %s"
                      % (wheel_path.name, bin_name, src_bin.name))
    if allow_repaired_native:
        # auditwheel legitimately rewrote the binary (RPATH, bundled libs), so
        # the byte-for-byte comparison against the tree does not apply. It is
        # the ONLY check skipped: the version and every Python module are still
        # checked below, and the export surface is checked here against the
        # same census as the other artefacts.
        data = z.read(bin_name)
        print("WARN repaired native: skipping the byte comparison of %s against %s "
              "(the wheel was repaired after it was built)" % (bin_name, src_bin))
        try:
            if bin_name.endswith(".dll"):
                exports = pe_exports(data)
            elif bin_name.endswith(".so"):
                exports = elf_dynamic_exports(data)
            else:  # a Mach-O dylib has no reader in this tool
                print("WARN repaired native: no ABI surface reader for %s" % bin_name)
                exports = None
        except (ValueError, struct.error, IndexError) as e:
            raise Failure("%s: the repaired %s cannot be read for its ABI surface: %s"
                          % (wheel_path.name, bin_name, e))
        if exports is not None:
            _, census, _ = load_census()
            check_one("WHEEL", data, exports, census)
    elif z.read(bin_name) != src_bin.read_bytes():
        raise Failure(
            "%s: the native binary is STALE - it differs from %s.\n"
            "  Rebuild the binary and the wheel; do not release this file."
            % (wheel_path.name, src_bin))

    # 3. every Python module is a file of this tree
    src_hashes = {}
    for p in (ROOT / "src").rglob("*.py"):
        src_hashes.setdefault(sha256(p.read_bytes()), []).append(p)
    checked = 0
    for n in names:
        if not n.endswith(".py") or not n.startswith("numfast/"):
            continue
        if n.startswith("numfast/_corresp_src/"):
            continue  # AGPL Corresponding Source copy, verified by corresp-src.mjs
        if n.startswith("numfast/_ext/"):
            h = sha256(z.read(n))
            if h not in src_hashes:
                raise Failure(
                    "%s: %s is STALE - its content exists nowhere in src/.\n"
                    "  Rebuild the wheel from this tree." % (wheel_path.name, n))
        else:
            src = ROOT / "src" / n
            if not src.exists() or src.read_bytes() != z.read(n):
                raise Failure(
                    "%s: %s is STALE - it differs from %s.\n"
                    "  Rebuild the wheel from this tree."
                    % (wheel_path.name, n, src if src.exists() else "a missing file"))
        checked += 1
    print("OK  WHEEL %s  %d modules match the tree, binary %s"
          % (wheel_path.name, checked, bin_name))


def check_dist(dist, allow_repaired_native=False):
    wheels = sorted(Path(dist).glob("*.whl"))
    if not wheels:
        raise Failure("no wheel in %s" % dist)
    for w in wheels:
        check_wheel(w, allow_repaired_native)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifacts", action="store_true",
                    help="census vs every native artefact present")
    ap.add_argument("--strict-hashes", action="store_true",
                    help="also require the recorded release artifact hash")
    ap.add_argument("--wheel", action="append", default=[],
                    help="a wheel to verify against this tree")
    ap.add_argument("--dist", help="verify every wheel in this directory")
    ap.add_argument("--allow-repaired-native", action="store_true",
                    help="the wheel went through auditwheel: compare the ABI "
                         "surface instead of the native bytes")
    a = ap.parse_args(argv)
    if a.strict_hashes and not a.artifacts:
        ap.error("--strict-hashes only applies to --artifacts")
    if a.allow_repaired_native and not (a.wheel or a.dist):
        ap.error("--allow-repaired-native only applies to --wheel/--dist")
    try:
        did = False
        if a.artifacts:
            check_artifacts(a.strict_hashes)
            did = True
        for w in a.wheel:
            check_wheel(w, a.allow_repaired_native)
            did = True
        if a.dist:
            check_dist(a.dist, a.allow_repaired_native)
            did = True
        if not did:
            ap.error("nothing to check: pass --artifacts, --wheel or --dist")
    except Failure as e:
        print("FAIL %s" % e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

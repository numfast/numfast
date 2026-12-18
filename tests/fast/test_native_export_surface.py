# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""The vendored DLL exports exactly the ABI census, nothing else.

Why this exists: the windows-gnu link once dropped rustc's `.def` file, and
GNU ld then exported every global symbol of the shared object - 2016 named
exports (213 `nf_*` plus ~1803 Rust internals) instead of 213. That is a
loader-visible ABI surface change that no behaviour test notices, because
ctypes only resolves the names it asks for. The census
(`numfast-native/abi/census.json`) is the source-derived authority for the
`nf_*` surface, so the export table is checked against it by NAME:

- every census symbol is exported (a missing kernel is named);
- no export is outside the census (no accidental Rust internals);
- every export starts with `nf_`.

The PE parser below is deliberately dependency-free (struct only): the test
must run anywhere the suite runs, including hosts without pefile/dumpbin.
"""
import json
import struct
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_DLL = _ROOT / "src" / "numfast" / "_native" / "numfast_native.dll"
_CENSUS = _ROOT / "numfast-native" / "abi" / "census.json"


def _pe_exports(path):
    """Named exports of a PE32+ image."""
    data = path.read_bytes()
    e_lfanew = struct.unpack_from("<I", data, 0x3C)[0]
    assert data[e_lfanew:e_lfanew + 4] == b"PE\0\0", "%s is not a PE image" % path
    coff = e_lfanew + 4
    nsec = struct.unpack_from("<H", data, coff + 2)[0]
    opt_size = struct.unpack_from("<H", data, coff + 16)[0]
    opt = coff + 20
    assert struct.unpack_from("<H", data, opt)[0] == 0x20B, "not PE32+"
    exp_rva = struct.unpack_from("<I", data, opt + 112)[0]
    sections = []
    sec0 = opt + opt_size
    for i in range(nsec):
        s = sec0 + i * 40
        vsize, vaddr, rawsize, rawptr = struct.unpack_from("<IIII", data, s + 8)
        sections.append((vaddr, max(vsize, rawsize), rawptr))

    def rva2off(rva):
        for vaddr, size, rawptr in sections:
            if vaddr <= rva < vaddr + size:
                return rawptr + (rva - vaddr)
        raise AssertionError("RVA %#x is outside every section" % rva)

    exp = rva2off(exp_rva)
    nnames = struct.unpack_from("<I", data, exp + 24)[0]
    names_rva = struct.unpack_from("<I", data, exp + 32)[0]
    off = rva2off(names_rva)
    names = []
    for i in range(nnames):
        name_rva = struct.unpack_from("<I", data, off + 4 * i)[0]
        start = rva2off(name_rva)
        names.append(data[start:data.index(b"\0", start)].decode())
    return names


@pytest.mark.fast
def test_dll_export_surface_matches_census():
    if not _DLL.exists():
        pytest.skip("no vendored DLL on this checkout/platform")
    if not _CENSUS.exists():
        pytest.skip("no source census outside the development checkout")
    census = json.loads(_CENSUS.read_text(encoding="utf-8"))
    symbols = set(census["symbols"])
    assert len(symbols) == census["_meta"]["symbol_count_source"]

    exports = _pe_exports(_DLL)
    assert len(exports) == len(set(exports)), "duplicate export names"
    actual = set(exports)

    assert not [e for e in exports if not e.startswith("nf_")], (
        "non-ABI exports in the DLL: %s"
        % sorted(e for e in exports if not e.startswith("nf_"))[:20])
    assert sorted(symbols - actual) == [], (
        "census symbols missing from the DLL: %s" % sorted(symbols - actual))
    assert sorted(actual - symbols) == [], (
        "DLL exports outside the census: %s" % sorted(actual - symbols))
    assert len(exports) == 213

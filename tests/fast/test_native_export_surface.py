# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Every native artefact exports exactly the ABI census, nothing else.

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
_NATIVE = _ROOT / "src" / "numfast" / "_native"
_DLL = _NATIVE / "numfast_native.dll"
_SO = _NATIVE / "libnumfast_native.so"
_WASM = _ROOT / "numfast-native" / "ts" / "dist" / "numfast_native.wasm"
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


def _elf_exports(path):
    """Defined dynamic-symbol names of an ELF64 shared object."""
    data = path.read_bytes()
    assert data[:4] == b"ELF" and data[4] == 2, "%s is not ELF64" % path
    shoff = struct.unpack_from("<Q", data, 0x28)[0]
    shentsize = struct.unpack_from("<H", data, 0x3A)[0]
    shnum = struct.unpack_from("<H", data, 0x3C)[0]
    secs = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize)
            for i in range(shnum)]
    names = []
    for sec in secs:
        if sec[1] != 11:  # SHT_DYNSYM
            continue
        _, _, _, _, offset, size, link, _, _, entsize = sec
        str_off = secs[link][4]
        for o in range(offset, offset + size, entsize or 24):
            st_name, _, _, st_shndx = struct.unpack_from("<IBBH", data, o)
            if st_shndx == 0 or not st_name:
                continue
            end = data.index(b"\0", str_off + st_name)
            names.append(data[str_off + st_name:end].decode())
    return names


def _wasm_exports(path):
    """Export names of a WebAssembly module."""
    data = path.read_bytes()
    assert data[:4] == b"\0asm", "%s is not a WASM module" % path

    def uleb(i):
        result = shift = 0
        while True:
            b = data[i]
            i += 1
            result |= (b & 0x7F) << shift
            if not b & 0x80:
                return result, i
            shift += 7

    i = 8
    while i < len(data):
        sid = data[i]
        i += 1
        size, i = uleb(i)
        if sid == 7:
            count, j = uleb(i)
            out = []
            for _ in range(count):
                ln, j = uleb(j)
                out.append(data[j:j + ln].decode())
                j += ln + 1
                _, j = uleb(j)
            return out
        i += size
    return []


@pytest.mark.fast
@pytest.mark.parametrize("kind", ["dll", "so", "wasm"])
def test_export_surface_matches_census(kind):
    """DLL, SO and WASM are three builds of one ABI: each must equal the census.

    The DLL is always in a checkout; the SO exists once the crate is built on
    Linux; the WASM once the wasm target is built. Each present artefact is
    checked, and the test fails (not skips) if a present one disagrees.
    """
    path = {"dll": _DLL, "so": _SO, "wasm": _WASM}[kind]
    if not path.exists():
        pytest.skip("no %s artefact on this checkout/platform" % kind.upper())
    if not _CENSUS.exists():
        pytest.skip("no source census outside the development checkout")
    census = json.loads(_CENSUS.read_text(encoding="utf-8"))
    symbols = set(census["symbols"])
    assert len(symbols) == census["_meta"]["symbol_count_source"]

    if kind == "dll":
        exports = _pe_exports(path)
    elif kind == "so":
        exports = _elf_exports(path)
    else:
        exports = [n for n in _wasm_exports(path) if n.startswith("nf_")]
    assert len(exports) == len(set(exports)), "duplicate export names"
    actual = set(exports)

    assert not [e for e in exports if not e.startswith("nf_")], (
        "non-ABI exports in the %s: %s"
        % (kind.upper(), sorted(e for e in exports if not e.startswith("nf_"))[:20]))
    assert sorted(symbols - actual) == [], (
        "census symbols missing from the %s: %s"
        % (kind.upper(), sorted(symbols - actual)))
    assert sorted(actual - symbols) == [], (
        "%s exports outside the census: %s"
        % (kind.upper(), sorted(actual - symbols)))
    assert len(exports) == census["_meta"]["symbol_count_source"]

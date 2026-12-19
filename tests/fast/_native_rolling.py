# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Shared helpers for the Window native tests: fresh native library + exports.

The Window production path is the Rust kernels inside the freshly built native
library (`numfast_native.dll` on Windows, `libnumfast_native.so` on Linux). The
repository also carries an older committed DLL under `src/numfast/_native/`,
and discovery prefers the package-relative copy, so a test that trusted the
default would exercise a stale binary. These helpers pin `NUMFAST_NATIVE_DLL`
to the NEWEST build-tree binary instead.

The binary NAME is derived from the platform, never a list of candidates: a
Linux checkout also holds the tracked Windows DLL, and loading it is an
`invalid ELF header` at best (measured in the S17 Linux run, 47 errors).
"""
import importlib.util
import os
import struct
import sys
from pathlib import Path

import pytest

if sys.platform.startswith("win"):
    _DLL_NAME = "numfast_native.dll"
elif sys.platform == "darwin":
    _DLL_NAME = "libnumfast_native.dylib"
else:
    _DLL_NAME = "libnumfast_native.so"


def repo_root():
    """The numfast checkout root (tests/fast/_native_rolling.py -> root)."""
    return Path(__file__).resolve().parents[2]


def fresh_dll():
    """The newest native library that actually exports the rolling ABI.

    Newest by mtime among the cargo build tree AND the package copy: a stale
    binary that predates the Window FFI would make these tests vacuous, so a
    candidate without `nf_rolling_sum_i32` is never selected. A checkout with
    no rolling-capable binary skips with a loud reason instead of failing the
    unrelated suite - the native capability is optional infrastructure here.
    """
    root = repo_root()
    target = root / "numfast-native" / "target"
    cands = list(target.glob("**/release/" + _DLL_NAME)) if target.is_dir() else []
    cands += list((root / "src" / "numfast" / "_native").glob(_DLL_NAME))
    cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for cand in cands:
        try:
            if "nf_rolling_sum_i32" in exports(cand):
                return cand
        except (OSError, ValueError):
            continue
    pytest.skip(
        "no %s with the Window rolling ABI found: build it with "
        "`cargo build --release` from numfast-native/ "
        "(Windows adds --target x86_64-pc-windows-gnu so its linker shim applies)"
        % _DLL_NAME)


@pytest.fixture(scope="module")
def fresh_native_dll():
    """Pin NUMFAST_NATIVE_DLL to the newest build-tree DLL for one module."""
    dll = fresh_dll()
    old = os.environ.get("NUMFAST_NATIVE_DLL")
    os.environ["NUMFAST_NATIVE_DLL"] = str(dll)
    yield dll
    if old is None:
        os.environ.pop("NUMFAST_NATIVE_DLL", None)
    else:
        os.environ["NUMFAST_NATIVE_DLL"] = old


def exports(path):
    """Sorted export names of a native library, PE or ELF."""
    return pe_exports(path) if str(path).endswith(".dll") else elf_exports(path)


def elf_exports(path):
    """Sorted defined dynamic-symbol names of an ELF64 shared object."""
    d = Path(path).read_bytes()
    if d[:4] != b"ELF" or d[4] != 2:
        raise ValueError(f"{path}: not an ELF64 file")
    shoff = struct.unpack_from("<Q", d, 0x28)[0]
    shentsize = struct.unpack_from("<H", d, 0x3A)[0]
    shnum = struct.unpack_from("<H", d, 0x3C)[0]
    secs = [struct.unpack_from("<IIQQQQIIQQ", d, shoff + i * shentsize)
            for i in range(shnum)]
    names = []
    for sec in secs:
        if sec[1] != 11:  # SHT_DYNSYM
            continue
        _, _, _, _, offset, size, link, _, _, entsize = sec
        str_off = secs[link][4]
        for o in range(offset, offset + size, entsize or 24):
            st_name, _, _, st_shndx = struct.unpack_from("<IBBH", d, o)
            if st_shndx == 0 or not st_name:
                continue
            end = d.index(b"\0", str_off + st_name)
            names.append(d[str_off + st_name:end].decode())
    return sorted(names)


def pe_exports(path):
    """Sorted export names of a PE file (the DLL's export table, no tool).

    Minimal PE32/PE32+ export-directory walk: DOS header -> PE header ->
    optional header data directory 0 -> export directory -> name table.
    """
    b = Path(path).read_bytes()
    e = struct.unpack_from("<I", b, 0x3C)[0]
    if b[e:e + 4] != b"PE\0\0":
        raise ValueError(f"{path}: not a PE file")
    coff = e + 4
    nsec = struct.unpack_from("<H", b, coff + 2)[0]
    optsz = struct.unpack_from("<H", b, coff + 16)[0]
    opt = coff + 20
    magic = struct.unpack_from("<H", b, opt)[0]
    dd = opt + (112 if magic == 0x20B else 96)
    exp_rva = struct.unpack_from("<I", b, dd)[0]
    if exp_rva == 0:
        return []
    secs = []
    sec = opt + optsz
    for i in range(nsec):
        o = sec + i * 40
        vsz, va, rsz, rp = struct.unpack_from("<IIII", b, o + 8)
        secs.append((va, vsz, rp, rsz))

    def rva2off(rva):
        for va, vsz, rp, rsz in secs:
            if va <= rva < va + max(vsz, rsz):
                return rp + (rva - va)
        raise ValueError(f"{path}: rva {rva:#x} outside every section")

    eo = rva2off(exp_rva)
    nnames = struct.unpack_from("<I", b, eo + 24)[0]
    aon = struct.unpack_from("<I", b, eo + 32)[0]
    out = []
    for i in range(nnames):
        nrva = struct.unpack_from("<I", b, rva2off(aon) + 4 * i)[0]
        o = rva2off(nrva)
        out.append(b[o:b.index(b"\0", o)].decode())
    return sorted(out)


def load_native_cpu():
    """Load native_cpu.py by path: its documented STANDALONE contract."""
    path = repo_root() / "src" / "Drivers" / "CPU" / "_lib" / "native_cpu.py"
    spec = importlib.util.spec_from_file_location("window_native_cpu", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

"""nf-link: cargo/rustc -> zig cc (windows-gnu) with an export-surface check.

`-Wl,*.def` handling: zig 0.16 cc rejects the `.def` file when it arrives
through `-Wl,` ("unsupported linker arg"), but accepts it as a plain input
file, and the linker then exports exactly the symbols listed there. Without
the `.def`, GNU ld exports every global symbol of the shared object, which
leaks the whole Rust-internal symbol table into the DLL (observed: 2016
named exports instead of 213). So the shim forwards it positionally.

After a cdylib link the shim reads the export table of the produced DLL and
fails the build if it differs from the `.def` list. A silent export-surface
change is a loader-visible ABI change, so it must stop the build, not a test
run later.

Other argument rewrites: drops `-l:libpthread.a` colon form (segfaults zig
0.16) plus `-nodefaultlibs -Wl,-Bstatic -Wl,-Bdynamic -lmsvcrt` (proven
single-threaded link set; MT uses std threads via system libs kept below).
A linked DLL also gets its PE TimeDateStamp zeroed after the link: lld
inserts the link time, so two builds of identical source differ in 1-2
bytes, and its MinGW driver rejects `--no-insert-timestamp`. The 4-byte
patch of that documented field is the whole reproducibility fix.
Everything else passes through untouched.
"""
import struct
import subprocess
import sys

ZIG = r"C:\Users\Mikech\AppData\Local\Temp\nfzig\zigfull\zig-x86_64-windows-0.16.0\zig.exe"
TARGET = "x86_64-windows-gnu"


def _def_exports(path):
    """Symbol names from the EXPORTS section of a linker .def file."""
    names = []
    in_exports = False
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.split(";", 1)[0].strip()
            if not line:
                continue
            if not in_exports:
                if line.upper().startswith("EXPORTS"):
                    in_exports = True
                continue
            if line.upper().startswith(("LIBRARY", "NAME", "DESCRIPTION",
                                       "STACKSIZE", "HEAPSIZE", "VERSION",
                                       "SECTIONS")):
                continue
            token = line.split()[0].strip('"')
            if token:
                names.append(token)
    return names


def _pe_exports(path):
    """Named exports of a PE32+ image (no external dependency)."""
    with open(path, "rb") as fh:
        d = fh.read()
    e_lfanew = struct.unpack_from("<I", d, 0x3C)[0]
    if d[e_lfanew:e_lfanew + 4] != b"PE\0\0":
        raise ValueError("%s is not a PE image" % path)
    coff = e_lfanew + 4
    nsec = struct.unpack_from("<H", d, coff + 2)[0]
    opt_size = struct.unpack_from("<H", d, coff + 16)[0]
    opt = coff + 20
    if struct.unpack_from("<H", d, opt)[0] != 0x20B:
        raise ValueError("%s is not PE32+" % path)
    exp_rva = struct.unpack_from("<I", d, opt + 112)[0]
    secs = []
    sec0 = opt + opt_size
    for i in range(nsec):
        s = sec0 + i * 40
        vsize, vaddr, rawsize, rawptr = struct.unpack_from("<IIII", d, s + 8)
        secs.append((vaddr, max(vsize, rawsize), rawptr))

    def rva2off(rva):
        for vaddr, size, rawptr in secs:
            if vaddr <= rva < vaddr + size:
                return rawptr + (rva - vaddr)
        raise ValueError("RVA %#x is outside every section" % rva)

    exp = rva2off(exp_rva)
    nnames = struct.unpack_from("<I", d, exp + 24)[0]
    names_rva = struct.unpack_from("<I", d, exp + 32)[0]
    off = rva2off(names_rva)
    out = []
    for i in range(nnames):
        name_rva = struct.unpack_from("<I", d, off + 4 * i)[0]
        start = rva2off(name_rva)
        end = d.index(b"\0", start)
        out.append(d[start:end].decode())
    return out


def _filtered(argv):
    fwd = []
    dropped = []
    defs = []
    for a in argv:
        if a.startswith("-Wl,") and a[4:].endswith(".def"):
            # zig cc accepts the .def only as a plain input file.
            fwd.append(a[4:])
            defs.append(a[4:])
            continue
        if a in ("-nodefaultlibs", "-Wl,-Bstatic", "-Wl,-Bdynamic", "-lmsvcrt",
                 "-l:libpthread.a"):
            dropped.append(a)
            continue
        fwd.append(a)
    return fwd, dropped, defs


def _check_export_surface(argv, defs):
    """Fail when the linked DLL exports anything but the .def symbols."""
    out = None
    for i, a in enumerate(argv):
        if a == "-o" and i + 1 < len(argv):
            out = argv[i + 1]
    if not defs or not out or not out.lower().endswith(".dll"):
        return 0
    expected = set(_def_exports(defs[-1]))
    actual = set(_pe_exports(out))
    extra = sorted(actual - expected)
    missing = sorted(expected - actual)
    if extra or missing:
        sys.stderr.write(
            "[nf-link] EXPORT SURFACE MISMATCH for %s: %d exports, expected "
            "%d from %s\n  unexpected (%d): %s\n  missing (%d): %s\n"
            % (out, len(actual), len(expected), defs[-1], len(extra),
               extra[:20], len(missing), missing[:20]))
        return 1
    return 0


def _output_path(argv):
    for i, a in enumerate(argv):
        if a == "-o" and i + 1 < len(argv):
            return argv[i + 1]
    return None


def _zero_timestamp(path):
    """Zero the PE TimeDateStamp - the only per-build byte of the DLL.

    lld stamps the header with the link time and this lld's MinGW driver
    rejects --no-insert-timestamp, so the reproducible-build fix is the
    documented 4-byte field patch. Sections, code and exports are untouched
    (and the PE checksum is not part of the header here: two builds differ
    in exactly those bytes).
    """
    with open(path, "rb") as fh:
        d = bytearray(fh.read())
    e = struct.unpack_from("<I", d, 0x3C)[0]
    if d[e:e + 4] != b"PE\0\0":
        raise ValueError("%s is not a PE image" % path)
    off = e + 8  # COFF header: Machine, NumberOfSections, TimeDateStamp
    if any(d[off:off + 4]):
        d[off:off + 4] = b"\0\0\0\0"
        with open(path, "wb") as fh:
            fh.write(d)


def main() -> int:
    fwd, dropped, defs = _filtered(sys.argv[1:])
    cmd = [ZIG, "cc", "-target", TARGET] + fwd
    r = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr)
    if dropped:
        sys.stderr.write("[nf-link] dropped: %s\n" % dropped)
    if r.returncode != 0:
        return r.returncode
    rc = _check_export_surface(fwd, defs)
    out = _output_path(fwd)
    if rc == 0 and out and out.lower().endswith(".dll"):
        _zero_timestamp(out)
    return rc


if __name__ == "__main__":
    sys.exit(main())

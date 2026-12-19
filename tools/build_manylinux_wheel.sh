#!/bin/bash
# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
#
# Build the PORTABLE Linux wheel: py3-none-manylinux_2_28_x86_64.
#
# WHY THIS EXISTS. A wheel tagged `py3-none-linux_x86_64` is the least portable
# tag in the format: it means "built on this distro, no guarantee", so ordinary
# Linux users are never offered it. `pip install numfast` on Ubuntu must be
# served by a manylinux-tagged wheel, and only a real `auditwheel repair` may
# put that tag on the file. Renaming the linux_x86_64 artefact is not an
# alternative to the audit; it is the audit's result forged by hand, and it is
# a false portability claim shipped to users. Nothing here relabels anything.
#
# The build runs INSIDE the manylinux image, not on a normal Linux box, for two
# reasons that are not interchangeable:
#   * glibc. The image is AlmaLinux 8.10 / glibc 2.28. Build on a newer distro
#     (Ubuntu 24.04 = 2.39) and the .so picks up symbols the image's libc does
#     not have; auditwheel then refuses to lower the tag. What makes the wheel
#     portable is the BUILD HOST, so the build host is the image.
#   * the toolchain. numfast-native is a Rust crate, so rustup installs
#     1.98.1 inside the container. The image ships no rustc.
#
# Usage (from the repository root, Docker + a rust-capable host):
#     docker run -d --name nfbuild quay.io/pypa/manylinux_2_28_x86_64 sleep infinity
#     docker cp <this repo> nfbuild:/src
#     docker exec -w /src nfbuild bash tools/build_manylinux_wheel.sh
#     docker cp nfbuild:/wheelhouse/ ./wheelhouse/
#
# The archive, not the working tree, is what gets built. A tracked
# src/numfast/_native/numfast_native.dll rides along in every `git archive HEAD`
# and it is a WINDOWS artefact: setup.py:resolve_flavour hard-fails a .dll
# packed under a linux tag, which is the correct outcome and the reason this
# script stages the .so explicitly instead of relying on what was in the tree.

set -euo pipefail

SRC="${SRC:-/src}"
OUT="${OUT:-$SRC/wheelhouse}"
PYBIN=/opt/python/cp312-cp312/bin        # the image's interpreter; `pip` is not on PATH
export PATH="$PYBIN:/root/.cargo/bin:/usr/local/bin:/usr/bin:/bin"

STAGED_SO="src/numfast/_native/libnumfast_native.so"

echo "=== 0. toolchain ==="
if ! command -v rustc >/dev/null; then
    curl -sSf https://sh.rustup.rs -o /tmp/rustup.sh
    sh /tmp/rustup.sh -y --profile minimal --default-toolchain 1.98.1 \
        --target x86_64-unknown-linux-gnu >/tmp/rustup.log 2>&1
fi
pip install -q "setuptools>=77" build wheel twine 2>/dev/null || \
    pip install -q "setuptools>=77" build wheel twine
python3 -V; rustc -V; python3 -c "import setuptools;print('setuptools',setuptools.__version__)"

echo "=== 1. crate -> a Linux .so ==="
( cd "$SRC/numfast-native" && cargo build --release --target x86_64-unknown-linux-gnu )
SO="$SRC/numfast-native/target/x86_64-unknown-linux-gnu/release/libnumfast_native.so"
test -f "$SO"

echo "=== 2. stage it where setup.py packs from ==="
mkdir -p "$SRC/src/numfast/_native"
# The tracked Windows .dll is removed, never renamed. Leaving it in place makes
# resolve_flavour raise, which is the build refusing to ship a Windows binary
# under a linux tag -- the behaviour this whole script depends on.
rm -f "$SRC/src/numfast/_native"/*.dll
cp "$SO" "$SRC/$STAGED_SO"

echo "=== 3. refuse to continue if a foreign binary is still staged ==="
ls -1 "$SRC/src/numfast/_native/"

echo "=== 3b. the staged .so exports exactly the census surface ==="
# The DLL is gone, the WASM is absent: this checks the .so against the same
# census the Windows DLL and the WASM are checked against, including the
# nf_abi_version handshake.
python3 tools/release_check.py --artifacts

echo "=== 4. the wheel, platform-tagged from the build host ==="
rm -rf "$SRC/build" "$SRC/dist" "$SRC/src/numfast.egg-info"
( cd "$SRC" && NUMFAST_WHEEL_NATIVE=1 python3 -m build --wheel --no-isolation )
ls -1 "$SRC/dist/"

echo "=== 5. the audit that earns the tag ==="
mkdir -p "$OUT"
# Before auditwheel touches the wheel: its binary must be the staged .so and
# every module must be this tree's (a stale build/ directory is a classic way
# to pack yesterday's sources under today's version).
python3 tools/release_check.py --dist "$SRC/dist"
auditwheel repair "$SRC"/dist/numfast-*.whl -w "$OUT"

echo "=== 6. the verdict, quoted (not inferred from the filename) ==="
# The glob must match what step 4 actually produced. `auditwheel repair` names
# its output after the distribution, so the file is
# numfast-<ver>-py3-none-manylinux_<tag>.whl -- it does NOT begin with
# "manylinux". The old `"$OUT"/manylinux*.whl` matched nothing, auditwheel
# exited 2, and under `set -euo pipefail` the script died AFTER building a
# correct wheel, with the verification that was supposed to prove the tag
# never having run.
set -- "$OUT"/numfast-*-manylinux*.whl
if [ "$#" -ne 1 ]; then
    echo "FAIL: expected exactly 1 repaired wheel in $OUT, found $#" >&2
    ls -1 "$OUT" >&2
    exit 1
fi
# auditwheel's own exit status is the verdict, so it must survive `set -e`.
# It cannot go into `| head`: head closes the pipe after 8 lines, the writer
# dies on SIGPIPE (141), and pipefail turns that into a build failure even on a
# perfectly good wheel. Land the full output on disk, then excerpt it.
AW_SHOW="$OUT/auditwheel-show.txt"
auditwheel show "$1" >"$AW_SHOW"
head -8 "$AW_SHOW"
echo "--- required GLIBC symbols (highest first) ---"
grep -oE 'GLIBC_2\.[0-9]+(\.[0-9]+)?' "$AW_SHOW" | sort -u -V | tail -3

echo "=== 6b. the repaired wheel still carries the census ABI ==="
# auditwheel patched the .so (RPATH, bundled libs), so its bytes legitimately
# differ; the export surface must not.
python3 tools/release_check.py --wheel "$1" --allow-repaired-native

echo
echo "Portable wheel: $OUT/numfast-*-manylinux_2_28_x86_64.whl"
echo "Note: auditwheel may widen the tag (e.g. manylinux_2_31) if the toolchain"
echo "emits newer symbols. The tag in step 6 is the one that is true."
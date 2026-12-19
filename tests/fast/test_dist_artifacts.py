# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S16 R6: a wheel in `dist/` must not silently disagree with this tree.

`dist/` is gitignored build output, so a wheel left there from an older
commit looks exactly like a fresh one (same version string) while carrying
an older native artifact - the "same version, different code" trap. This
test compares the native binary INSIDE every Windows wheel with the DLL in
the tree and refuses foreign-platform binaries in a platform wheel.

It skips when `dist/` has no wheels (a clean checkout), which is the
honest state: there is nothing to verify.
"""

import hashlib
import pathlib
import zipfile

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_DIST = _ROOT / "dist"
_TREE_DLL = _ROOT / "src" / "numfast" / "_native" / "numfast_native.dll"

_NATIVE_SUFFIXES = (".dll", ".so", ".dylib", ".wasm")


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


@pytest.mark.fast
def test_dist_wheels_carry_the_tree_native_artifact():
    wheels = sorted(_DIST.glob("*.whl")) if _DIST.is_dir() else []
    if not wheels:
        pytest.skip("no wheels in dist/: nothing to verify")
    tree = _sha256(_TREE_DLL.read_bytes()) if _TREE_DLL.is_file() else None
    for whl in wheels:
        with zipfile.ZipFile(whl) as z:
            natives = [n for n in z.namelist()
                       if n.endswith(_NATIVE_SUFFIXES)]
            if whl.name.endswith("win_amd64.whl"):
                dlls = [n for n in natives if n.endswith("numfast_native.dll")]
                assert len(dlls) == 1, (whl.name, natives)
                assert tree is not None, "tree DLL is missing"
                assert _sha256(z.read(dlls[0])) == tree, (
                    f"{whl.name} carries a native artifact that is NOT the "
                    "tree's: rebuild the wheel from HEAD or delete it")
                foreign = [n for n in natives if not n.endswith(".dll")]
                assert not foreign, (
                    f"{whl.name} is a Windows wheel with foreign-platform "
                    f"binaries: {foreign}")
            else:
                assert not any(n.endswith((".dll",)) for n in natives), (
                    f"{whl.name} is not a Windows wheel but carries a DLL: "
                    f"{natives}")

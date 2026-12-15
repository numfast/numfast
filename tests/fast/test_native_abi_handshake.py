# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S11 Block 4: the native ABI generation handshake.

Symbol probing detects an ABSENT kernel; it cannot detect a STALE artefact
that still exports the same names with OLD semantics. The loader therefore
reads `nf_abi_version` ONCE at bind time:

- absent  -> named error: found=none, required=N, fix named;
- older   -> named error: found=X, required=N;
- matching -> loads, and every existing native lane keeps working.

The second half of the contract is what the refusal must NOT do: it must not
turn into a silent NumPy result. `_AbiRefusal` keeps `available()` true and
raises from every attribute access, so a compatibility mirror is never
selected because the artefact is stale - only `NUMFAST_NATIVE_DISABLE=1`
does that.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

_FORK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_FORK / "src" / "Drivers" / "CPU"))

from _lib import native_cpu  # noqa: E402


class _FakeFn:
    def __init__(self, value):
        self.argtypes = None
        self.restype = None
        self._value = value

    def __call__(self):
        return self._value


class _FakeDll:
    """A CDLL stand-in: nf_abi_version is the only export it has."""

    def __init__(self, version, has_version=True):
        self._version = version
        self._has_version = has_version

    def __getattr__(self, name):
        if name == "nf_abi_version":
            if not self._has_version:
                raise AttributeError(name)
            return _FakeFn(self._version)
        raise AttributeError(name)


@pytest.fixture
def bind_fake():
    """Rebind the native loader onto a fake CDLL, then restore the real one."""
    old_env = os.environ.get("NUMFAST_NATIVE_DLL")
    old_cdll = native_cpu.ctypes.CDLL

    def run(version, has_version=True):
        os.environ["NUMFAST_NATIVE_DLL"] = native_cpu._DLL_DEFAULT + ".fake"
        native_cpu.ctypes.CDLL = lambda _path: _FakeDll(version, has_version)
        native_cpu._probe()
        return native_cpu._lib, native_cpu._why

    yield run
    native_cpu.ctypes.CDLL = old_cdll
    if old_env is None:
        os.environ.pop("NUMFAST_NATIVE_DLL", None)
    else:
        os.environ["NUMFAST_NATIVE_DLL"] = old_env
    native_cpu._probe()  # rebind to the real artefact for later tests


@pytest.mark.fast
def test_matching_abi_loads():
    native_cpu._probe()
    assert native_cpu._lib is not None
    assert native_cpu.why().startswith("loaded:")
    assert native_cpu.ABI_VERSION_REQUIRED == 1


@pytest.mark.fast
def test_missing_version_export_is_refused_by_name(bind_fake):
    lib, why = bind_fake(0, has_version=False)
    assert isinstance(lib, native_cpu._AbiRefusal)
    assert "incompatible native ABI version" in why
    assert "found=none" in why
    assert "required=1" in why
    assert "rebuild the DLL" in why


@pytest.mark.fast
def test_older_version_is_refused_with_found_and_required(bind_fake):
    lib, why = bind_fake(0)
    assert isinstance(lib, native_cpu._AbiRefusal)
    assert "incompatible native ABI version" in why
    assert "found=0" in why and "required=1" in why


@pytest.mark.fast
def test_refused_abi_never_falls_back_to_numpy(bind_fake):
    """A stale artefact is loud; the NumPy mirror is not silently chosen."""
    bind_fake(0)
    keys = np.array([3, 1, 2], dtype=np.int32)
    with pytest.raises(RuntimeError, match="incompatible native ABI version"):
        native_cpu.unique_inverse(keys)
    with pytest.raises(RuntimeError, match="incompatible native ABI version"):
        native_cpu.unique_sorted_required(keys)
    # available() stays true: "an artefact was found and is mandated", so no
    # caller reads False and takes a compatibility lane.
    assert native_cpu.available() is True


@pytest.mark.fast
def test_refused_abi_is_named_through_the_public_unique_op(bind_fake):
    """`nf.unique` crosses the refusal by name at every size.

    Below the measured native gate np.unique is the justified owner on a
    healthy artefact; on a REFUSED artefact the named ABI error must win,
    both below and above the gate (the two swallowing sites were the
    unique_inverse gate lane and the sorted-unique lane).
    """
    import numfast as nf

    bind_fake(0)
    small = nf.from_numpy(np.array([3, 1, 2], dtype=np.int32))
    with pytest.raises(RuntimeError, match="incompatible native ABI version"):
        nf.unique(small)
    above_gate = nf.from_numpy(np.arange(100_000, dtype=np.int32))
    with pytest.raises(RuntimeError, match="incompatible native ABI version"):
        nf.unique(above_gate)

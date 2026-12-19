# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S16 Part 2: one GPU ownership model, named device errors, recovery.

Covers the audit findings R1 (absent adapter is a named error), R2
(over-budget allocation is a shaped error and the device stays usable),
R3 (one wgpu device per process), R4 (a capability report does not
materialise a device) and R8 (a lost device is named and the context is
reset).

The Builder executes `_lib` modules outside `sys.modules`, so every
internal is reached through a loaded function's `__globals__` (the repo
convention), never through a fresh import - a fresh import would be a
SECOND module instance with its own context and would prove nothing.
"""

import numpy as np
import pytest

_MISSING = object()


def _gpu_ns():
    """The loaded `Drivers/GPU/_lib/gpu.py` namespace."""
    import numfast as nf
    a = nf.get_kernel().alias
    return a["gpu_device"].__globals__["_gpu_device_impl"].__globals__


def _fused_ns():
    """The loaded `Compute/Fused/_lib/fused.py` namespace."""
    import numfast as nf
    return nf.get_kernel().alias["fused_run"].__globals__


class _Restore:
    """Snapshot/restore of module globals (monkeypatch cannot patch a dict)."""

    def __init__(self, ns, keys):
        self.ns = ns
        self.saved = {k: ns.get(k, _MISSING) for k in keys}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            if v is _MISSING:
                self.ns.pop(k, None)
            else:
                self.ns[k] = v
        return False


def _no_adapter(monkeypatch):
    import wgpu
    monkeypatch.setattr(wgpu.gpu, "request_adapter_sync",
                        lambda *a, **k: None)


def _have_adapter():
    return _gpu_ns()["_adapter"]() is not None


@pytest.mark.fast
def test_explicit_gpu_without_adapter_is_a_named_error(monkeypatch):
    """R1: no adapter -> RuntimeError naming the GPU, never AttributeError."""
    import numfast as nf
    gpu_ns = _gpu_ns()
    fused_ns = _fused_ns()
    with _Restore(gpu_ns, ("_CTX", "_ADAPTER", "_ADAPTER_PROBED")), \
            _Restore(fused_ns, ("_CTX",)):
        gpu_ns["_CTX"] = None
        fused_ns["_CTX"] = None
        gpu_ns["_ADAPTER"] = None
        gpu_ns["_ADAPTER_PROBED"] = False
        _no_adapter(monkeypatch)
        with pytest.raises(RuntimeError, match="no WebGPU adapter"):
            gpu_ns["_ctx"]()
        s = nf.from_numpy(np.arange(64, dtype=np.float32))
        # The facade shapes the same failure with its Fix: text; the defect
        # being closed is the raw AttributeError, not the exception class.
        with pytest.raises((RuntimeError, ValueError),
                           match="no WebGPU (adapter|device)"):
            nf.fused(s, [{"name": "m", "op": "sma", "params": {"w": 4}}])
        # CPU work stays exact and never needs an adapter.
        base = np.arange(5, dtype=np.float64)
        got = nf.to_numpy(nf.cumsum(nf.from_numpy(base)))
        np.testing.assert_array_equal(got, np.cumsum(base))


@pytest.mark.fast
def test_capabilities_do_not_create_a_device():
    """R4: limits are adapter properties; the device stays lazy."""
    import numfast as nf
    gpu_ns = _gpu_ns()
    with _Restore(gpu_ns, ("_CTX",)):
        gpu_ns["_CTX"] = None
        caps = nf.app().capabilities()
        assert gpu_ns["_CTX"] is None, (
            "capabilities() materialised the GPU device")
        assert "max_buffer_bytes" in caps
        # The raw driver record carries the provenance of each limit.
        rec = nf.get_kernel().alias["gpu_capability"]()
        assert "limit_provenance" in rec
        assert "max_buffer_bytes" in rec["limit_provenance"]


@pytest.mark.fast
def test_over_budget_tensor_is_shaped_and_device_recovers():
    """R2: over-budget -> named error with size and limit; device healthy."""
    import numfast as nf
    if not _have_adapter():
        pytest.skip("no WebGPU adapter on this host")
    with pytest.raises(ValueError, match="max-buffer-size"):
        nf.tensor(length=2 ** 44, dtype="i32")
    t = nf.tensor(np.arange(8, dtype=np.float32))
    np.testing.assert_array_equal(t.download(), np.arange(8, dtype=np.float32))


@pytest.mark.fast
def test_tensor_and_fused_share_one_device():
    """R3: both APIs hold the same wgpu device and pipeline cache."""
    import numfast as nf
    if not _have_adapter():
        pytest.skip("no WebGPU adapter on this host")
    t = nf.tensor(np.arange(8, dtype=np.float32))
    s = nf.from_numpy(np.linspace(0, 1, 4096, dtype=np.float32), name="v")
    nf.fused(s, [{"name": "m", "op": "sma", "params": {"w": 5}}])
    gpu_ns, fused_ns = _gpu_ns(), _fused_ns()
    assert gpu_ns["_ctx"]().dev is fused_ns["_ctx"]().dev, (
        "two wgpu devices in one process")
    assert len(fused_ns["_ctx"]().pipes) == 0, (
        "Fused compiled its own pipeline instead of using the driver cache")
    assert len(gpu_ns["_ctx"]().pipes) >= 1
    assert t.byteLength == 8 * 4


@pytest.mark.fast
def test_device_loss_is_named_and_resets_the_context():
    """R8: a lost device is reported by name and the next call re-acquires."""
    gpu_ns = _gpu_ns()

    class GPUDeviceLostError(Exception):
        pass

    def boom(*a, **k):
        raise GPUDeviceLostError("Device lost: the GPU was removed")

    with _Restore(gpu_ns, ("_CTX", "_gpu_execute_once")):
        gpu_ns["_CTX"] = None
        gpu_ns["_gpu_execute_once"] = boom
        with pytest.raises(RuntimeError, match="device was lost"):
            gpu_ns["gpu_execute_impl"]([])
        assert gpu_ns["_CTX"] is None, (
            "the dead context survived the loss (no re-acquisition)")

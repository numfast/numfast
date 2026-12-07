# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Stage S5-A: Python Tensor/run_into over wgpu-py (TensorGPU Extension).

GPU-required surface: without a WebGPU adapter these tests skip
explicitly (there is no CPU fallback to pass through).
"""
import numpy as np
import pytest

import numfast as nf


def _gpu_or_skip():
    try:
        import wgpu
    except ImportError:
        pytest.skip("wgpu-py not installed")
    if wgpu.gpu.request_adapter_sync() is None:
        pytest.skip("no WebGPU adapter on this host")


SCALE_WGSL = """
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read_write> b: array<f32>;
@group(0) @binding(2) var<uniform> p: vec4<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= arrayLength(&a)) { return; }
  b[id.x] = a[id.x] * p.x;
}
"""


@pytest.mark.fast
def test_tensor_create_upload_download_dtypes():
    _gpu_or_skip()
    assert nf.get_kernel().alias["tensor_backend"]() == "webgpu"
    t = nf.tensor(np.array([1, 2, 3, 4], dtype=np.float32))
    assert t.dtype == "f32" and t.shape == (4,) and t.device == "webgpu"
    assert t.backend == "webgpu"
    np.testing.assert_array_equal(t.download(), [1, 2, 3, 4])
    t.upload(np.array([9.0], dtype=np.float32), element_offset=2)
    np.testing.assert_array_equal(t.download(), [1, 2, 9, 4])
    np.testing.assert_array_equal(t.download(1, 2), [2, 9])
    tu = nf.tensor(np.array([5, 6], dtype=np.uint32), dtype="u32")
    np.testing.assert_array_equal(tu.download(), [5, 6])
    ti = nf.tensor(np.array([-3, 7], dtype=np.int32))
    np.testing.assert_array_equal(ti.download(), [-3, 7])
    for x in (t, tu, ti):
        x.free()


@pytest.mark.fast
def test_tensor_errors_explicit():
    _gpu_or_skip()
    t = nf.tensor(np.zeros(4, dtype=np.float32))
    with pytest.raises((TypeError, ValueError)):
        t.upload(np.zeros(2, dtype=np.float64))
    with pytest.raises((TypeError, ValueError)):
        t.download(3, 5)
    with pytest.raises((TypeError, ValueError)):
        nf.tensor(np.zeros(2, dtype=np.float64))
    with pytest.raises((TypeError, ValueError)):
        nf.tensor(np.zeros(2, dtype=np.float32), dtype="f16")
    t.free()
    with pytest.raises(RuntimeError):
        t.download()
    with pytest.raises((TypeError, ValueError)):
        nf.run_into(SCALE_WGSL, [t], t)  # freed + missing workgroups


@pytest.mark.fast
def test_shared_device_identity_with_gpu_driver():
    """Device-sharing seam: TensorGPU dispatches on the GPU driver's own
    device object (identity, not a second equivalent device)."""
    _gpu_or_skip()
    alias = nf.get_kernel().alias
    dev_driver = alias["gpu_device"]()
    dev_tensor = alias["tensor_device"]()
    assert dev_tensor is dev_driver
    # creating tensors afterwards must not replace the shared device
    t = nf.tensor(np.zeros(4, dtype=np.float32))
    assert alias["tensor_device"]() is dev_driver
    assert alias["gpu_device"]() is dev_driver
    t.free()


@pytest.mark.fast
def test_shared_pipeline_cache_identity():
    """ABI v2 seam: gpu_pipeline compiles once per (source, types)."""
    _gpu_or_skip()
    import wgpu

    alias = nf.get_kernel().alias
    types = [wgpu.BufferBindingType.read_only_storage,
             wgpu.BufferBindingType.storage,
             wgpu.BufferBindingType.uniform]
    p1, l1 = alias["gpu_pipeline"](SCALE_WGSL, types)
    p2, l2 = alias["gpu_pipeline"](SCALE_WGSL, types)
    assert p1 is p2 and l1 is l2


@pytest.mark.fast
def test_run_into_scale_and_reuse():
    _gpu_or_skip()
    a = nf.tensor(np.array([1, 2, 3, 4], dtype=np.float32))
    b = nf.tensor(None, length=4)
    p = nf.tensor(np.array([2, 0, 0, 0], dtype=np.float32),
                  usage=["uniform", "copyDst"])
    assert p.byteLength == 16
    nf.run_into(SCALE_WGSL, [a], b, uniforms=[p], workgroups=(1, 1, 1))
    np.testing.assert_array_equal(b.download(), [2, 4, 6, 8])
    # repeat use of the same output tensor
    a.upload(np.array([10, 20, 30, 40], dtype=np.float32))
    nf.run_into(SCALE_WGSL, [a], b, uniforms=[p], workgroups=(1, 1, 1))
    np.testing.assert_array_equal(b.download(), [20, 40, 60, 80])
    d = b.descriptor()
    assert d["backend"] == "webgpu" and d["gpu"] is True and d["length"] == 4
    with pytest.raises((TypeError, ValueError)):
        nf.run_into(SCALE_WGSL, [a], b, uniforms=[p])  # workgroups required
    # encoder composition: records without submitting; caller submits
    dev = nf.get_kernel().alias["gpu_device"]()
    enc = dev.create_command_encoder()
    nf.run_into(SCALE_WGSL, [a], b, uniforms=[p], workgroups=(1, 1, 1),
                encoder=enc)
    dev.queue.submit([enc.finish()])
    np.testing.assert_array_equal(b.download(), [20, 40, 60, 80])
    for x in (a, b, p):
        x.free()


@pytest.mark.fast
def test_kernel_and_graph_compose_two_passes():
    _gpu_or_skip()
    import wgpu

    a = nf.tensor(np.array([1, 2, 3, 4], dtype=np.float32))
    mid = nf.tensor(None, length=4)
    out = nf.tensor(None, length=4)
    p2 = nf.tensor(np.array([2, 0, 0, 0], dtype=np.float32),
                   usage=["uniform", "copyDst"])
    p3 = nf.tensor(np.array([3, 0, 0, 0], dtype=np.float32),
                   usage=["uniform", "copyDst"])
    k = nf.kernel(SCALE_WGSL)
    types = [wgpu.BufferBindingType.read_only_storage,
             wgpu.BufferBindingType.storage,
             wgpu.BufferBindingType.uniform]
    assert k.prepare(types) is k
    # single kernel run (x2)
    k.run(inputs=[a], output=mid, uniforms=[p2], workgroups=(1, 1, 1))
    np.testing.assert_array_equal(mid.download(), [2, 4, 6, 8])
    # graph: x2 then x3 through shared intermediate (x6), one submit
    g = nf.graph()
    assert g.pass_(k, dict(inputs=[a], output=mid, uniforms=[p2],
                           workgroups=(1, 1, 1))) is g
    g.add(k, dict(inputs=[mid], output=out, uniforms=[p3], workgroups=(1, 1, 1)))
    assert g.run() is g
    np.testing.assert_array_equal(out.download(), [6, 12, 18, 24])
    # dispatch form + groups helper agree
    assert nf.groups((100, 5), (64, 2)) == (2, 3, 1)
    with pytest.raises((TypeError, ValueError)):
        k.run(inputs=[a], output=mid, uniforms=[p2])  # workgroups required
    for x in (a, mid, out, p2, p3):
        x.free()


@pytest.mark.fast
def test_encoder_records_without_submitting():
    """encoder= contract: record-only; caller owns finish/submit."""
    _gpu_or_skip()
    a = nf.tensor(np.array([1, 2, 3, 4], dtype=np.float32))
    b = nf.tensor(np.full(4, -1, dtype=np.float32))
    p = nf.tensor(np.array([5, 0, 0, 0], dtype=np.float32),
                  usage=["uniform", "copyDst"])
    dev = nf.get_kernel().alias["gpu_device"]()
    enc = dev.create_command_encoder()
    nf.run_into(SCALE_WGSL, [a], b, uniforms=[p], workgroups=(1, 1, 1),
                encoder=enc)
    # not submitted yet: b still holds the old contents
    np.testing.assert_array_equal(b.download(), [-1, -1, -1, -1])
    dev.queue.submit([enc.finish()])
    np.testing.assert_array_equal(b.download(), [5, 10, 15, 20])
    # encode error must not submit a partially recorded graph
    g = nf.graph()
    k = nf.kernel(SCALE_WGSL)
    g.pass_(k, dict(inputs=[a], output=b, uniforms=[p], workgroups=(1, 1, 1)))
    g.add(k, dict(inputs=[a], output=b, uniforms=[p]))  # missing workgroups
    enc2 = dev.create_command_encoder()
    with pytest.raises((TypeError, ValueError)):
        g.encode(enc2)
    # caller discards enc2 (never submitted): b unchanged
    np.testing.assert_array_equal(b.download(), [5, 10, 15, 20])
    for x in (a, b, p):
        x.free()

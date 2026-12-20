# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S20/B4: WebGPU cold start, decomposed.

The S19 W4 run showed a ~3.5 s first result for a kernel that then runs in
~1 ms. This script splits that interval into the parts a caller can and
cannot influence:

  import wgpu            Python package import
  request_adapter        instance + driver + physical-device enumeration
  request_device         logical device creation
  request_adapter again shows wgpu-py does NOT cache the probe: every call
                         that bypasses the driver's cache pays it again
  shader + pipeline      compile one small compute pipeline
  first dispatch         buffer alloc + submit + map
  warm dispatch          the same dispatch after warmup

    python b4_gpu_cold.py [--repeats 5]

Writes results/b4_gpu_cold.json. If no WebGPU adapter is available the
script records that instead of failing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
S19 = HERE.parent / "s19_real_workloads"
sys.path.insert(0, str(S19))

from common import env_meta, median_iqr, ms, now, write_json  # noqa: E402

WGSL = """
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read_write> b: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < arrayLength(&a)) { b[i] = a[i] * 2.0; }
}
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", default=str(HERE / "results" / "b4_gpu_cold.json"))
    args = ap.parse_args()
    out = {"env": env_meta(), "stages_ms": {}, "available": False}

    t = now()
    import wgpu
    out["stages_ms"]["import_wgpu"] = ms(t)

    t = now()
    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    out["stages_ms"]["request_adapter"] = ms(t)
    if adapter is None:
        out["reason"] = "no WebGPU adapter on this machine"
        write_json(args.out, out)
        print(json.dumps(out, indent=1))
        return
    out["available"] = True
    out["adapter"] = repr(adapter)

    t = now()
    device = adapter.request_device_sync()
    out["stages_ms"]["request_device"] = ms(t)

    t = now()
    wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    out["stages_ms"]["request_adapter_again"] = ms(t)

    t = now()
    module = device.create_shader_module(code=WGSL)
    bgl = device.create_bind_group_layout(entries=[
        {"binding": 0, "visibility": wgpu.ShaderStage.COMPUTE,
         "buffer": {"type": wgpu.BufferBindingType.read_only_storage}},
        {"binding": 1, "visibility": wgpu.ShaderStage.COMPUTE,
         "buffer": {"type": wgpu.BufferBindingType.storage}},
    ])
    layout = device.create_pipeline_layout(bind_group_layouts=[bgl])
    pipeline = device.create_compute_pipeline(
        layout=layout,
        compute={"module": module, "entry_point": "main"})
    out["stages_ms"]["shader_and_pipeline"] = ms(t)

    import numpy as np
    n = 1 << 16
    src = np.arange(n, dtype=np.float32)
    ba = device.create_buffer_with_data(data=src, usage=wgpu.BufferUsage.STORAGE)
    bb = device.create_buffer(size=src.nbytes,
                              usage=wgpu.BufferUsage.STORAGE
                              | wgpu.BufferUsage.COPY_SRC)
    bind = device.create_bind_group(layout=bgl, entries=[
        {"binding": 0, "resource": {"buffer": ba, "offset": 0, "size": ba.size}},
        {"binding": 1, "resource": {"buffer": bb, "offset": 0, "size": bb.size}},
    ])

    def dispatch():
        enc = device.create_command_encoder()
        cp = enc.begin_compute_pass()
        cp.set_pipeline(pipeline)
        cp.set_bind_group(0, bind)
        cp.dispatch_workgroups(n // 64)
        cp.end()
        device.queue.submit([enc.finish()])
        device.queue.read_buffer(bb)

    t = now()
    dispatch()
    out["stages_ms"]["first_dispatch_and_readback"] = ms(t)
    dispatch()  # warmup
    xs = []
    for _ in range(args.repeats):
        t = now()
        dispatch()
        xs.append(ms(t))
    med, iqr, lo, hi = median_iqr(xs)
    out["warm_dispatch"] = {"median_ms": med, "iqr_ms": iqr, "min_ms": lo,
                            "max_ms": hi, "repeats_ms": xs}
    out["stages_ms"]["cold_total"] = sum(
        v for k, v in out["stages_ms"].items()
        if k != "request_adapter_again" and k != "cold_total")
    write_json(args.out, out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

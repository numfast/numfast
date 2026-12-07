# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Python Tensor / run_into surface over the wgpu-py stack.

Mirror of the JS runtime contract (see
_specs/numfast/CROSS_PLATFORM_RUNTIME_API.md): ``nf.tensor`` +
``nf.run_into`` with the same names and binding order
(inputs -> output -> extras -> uniforms). This Extension owns only the
resident-buffer/dispatch surface; the frozen Planner/Drivers and their
graph execution are untouched, and there is no CPU fallback: when no
WebGPU adapter exists, creation fails explicitly.
"""
from _lib.tensor_rt import Tensor, backend_name, run_into, tensor_create

_box = {}


def _fmt():
    return _box["kernel"].alias["format_error"]


def _device_op():
    fn = _box["kernel"].alias.get("gpu_device")
    return fn() if fn is not None else None


def _pipeline_op():
    fn = _box["kernel"].alias.get("gpu_pipeline")
    return fn if fn is not None else None


def tensor_create(data=None, **opts):
    return tensor_create_impl(data, format_error=_fmt(),
                              device_op=_device_op, **opts)


def tensor_run_into(shader, inputs, out, **kw):
    return run_into_impl(shader, inputs, out, format_error=_fmt(),
                         device_op=_device_op, pipeline_op=_pipeline_op(),
                         **kw)


def tensor_device():
    return shared_device_impl(format_error=_fmt(), device_op=_device_op)


def tensor_kernel_create(shader):
    return kernel_create_impl(shader, format_error=_fmt(),
                              device_op=_device_op, pipeline_op=_pipeline_op())


def tensor_graph_create():
    return graph_create_impl(format_error=_fmt(), device_op=_device_op,
                             pipeline_op=_pipeline_op())


def tensor_groups(size, workgroup_size):
    return groups_op_impl(size, workgroup_size)


def tensor_backend():
    return backend_name()


# impl aliases (bound below to keep PUBLIC signatures the user-facing ones)
from _lib.tensor_rt import tensor_create as tensor_create_impl  # noqa: E402
from _lib.tensor_rt import run_into as run_into_impl  # noqa: E402
from _lib.tensor_rt import shared_device as shared_device_impl  # noqa: E402
from _lib.tensor_rt import kernel_create as kernel_create_impl  # noqa: E402
from _lib.tensor_rt import graph_create as graph_create_impl  # noqa: E402
from _lib.tensor_rt import groups_op as groups_op_impl  # noqa: E402


def setup(kernel):
    _box["kernel"] = kernel
    kernel.metadata.setdefault("TensorGPU", {})["version"] = "0.1.0"


PUBLIC = {
    "tensor_create": tensor_create,
    "tensor_run_into": tensor_run_into,
    "tensor_backend": tensor_backend,
    "tensor_device": tensor_device,
    "tensor_kernel_create": tensor_kernel_create,
    "tensor_graph_create": tensor_graph_create,
    "tensor_groups": tensor_groups,
}

__all__ = ["Tensor", "PUBLIC", "setup"]

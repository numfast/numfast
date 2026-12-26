# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Resident GPU tensors + one-pass dispatch over wgpu-py (Stage S5-A).

Device ownership follows the ABI v2 seam (owner decision 2026-12-07):
the GPU driver's persistent device is shared via its additive
``gpu_device`` alias op, and pipelines compile through the driver's
shared cache via ``gpu_pipeline`` when present (private fallbacks only
for kernels predating those ops). There is deliberately **no CPU
fallback**: a Tensor is a device-resident buffer, and asking for one
without a WebGPU adapter is an explicit error, never a silent
host-side substitute.
"""
import numpy as np

_DTYPE_MAP = {
    "f32": np.dtype("<f4"), "float32": np.dtype("<f4"),
    "u32": np.dtype("<u4"), "uint32": np.dtype("<u4"),
    "i32": np.dtype("<i4"), "int32": np.dtype("<i4"),
}
_NP_TO_NAME = {np.dtype("<f4"): "f32", np.dtype("<u4"): "u32",
               np.dtype("<i4"): "i32"}
_USAGE_NAMES = ("storage", "copySrc", "copyDst", "uniform", "vertex", "index")

_ctx = {"device": None, "adapter": None, "pipelines": {}}

# Small persistent readback staging buffers (per device, reused sequentially).
# Downloads create a staging buffer, copy, map and unmap; keeping a small
# buffer avoids per-call allocation/destruction and lets Tensor.download read
# the mapped range directly (one copy) instead of wgpu's read_buffer path
# (bytearray copy + another copy). Larger downloads stay one-shot.
_READBACK_CACHE = {}
_READBACK_CACHE_LIMIT = 1 << 20


def _err(format_error, what, fix):
    if format_error is not None:
        raise format_error(what, fix=fix, doc="")
    raise ValueError(f"{what} Fix: {fix}.")


def _wgpu():
    try:
        import wgpu
    except ImportError as e:  # pragma: no cover -- optional dependency
        raise RuntimeError(
            "TensorGPU needs wgpu-py (pip install numfast[gpu]). "
            f"Import failed: {e}") from e
    return wgpu


def _device(format_error=None, device_op=None):
    """Process device: the GPU driver's shared device when available.

    The device-sharing seam (Freeze Review item 1, owner-approved
    2026-12-07): ``device_op`` is the kernel's ``gpu_device`` alias op
    returning the driver's own persistent device, so TensorGPU and the
    Planner-dispatched GPU driver share one device/queue instead of
    creating a second pair per process. Falls back to a private device
    only when that op is absent (older kernels).
    """
    if _ctx["device"] is not None:
        return _ctx["device"]
    if device_op is not None:
        dev = device_op()
        if dev is not None:
            _ctx["device"] = dev
            return dev
    wgpu = _wgpu()
    adapter = _ctx["adapter"] or wgpu.gpu.request_adapter_sync(
        power_preference="high-performance")
    if adapter is None:
        _err(format_error,
             "TensorGPU: no WebGPU adapter is available on this machine",
             "run on a host with a WebGPU-capable GPU/driver; there is "
             "no CPU fallback for resident tensors")
    _ctx["adapter"] = adapter
    _ctx["device"] = adapter.request_device_sync()
    return _ctx["device"]


def _readback_staging(dev, wgpu, nbytes):
    """Return (staging_buffer, cached) for a readback of `nbytes`."""
    usage = wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ
    if nbytes <= _READBACK_CACHE_LIMIT:
        key = id(dev)
        ent = _READBACK_CACHE.get(key)
        if ent is not None and ent[0] is dev and ent[2] >= nbytes:
            return ent[1], True
        cap = 8
        while cap < nbytes:
            cap <<= 1
        if cap > _READBACK_CACHE_LIMIT:
            cap = nbytes
        if ent is not None and ent[0] is dev:
            try:
                ent[1].destroy()
            except Exception:  # noqa: BLE001
                pass
        tmp = dev.create_buffer(size=cap, usage=usage)
        _READBACK_CACHE[key] = (dev, tmp, cap)
        return tmp, True
    return dev.create_buffer(size=nbytes, usage=usage), False


def backend_name():
    """'webgpu' when an adapter exists, else None (never a CPU stand-in)."""
    if _ctx["device"] is not None:
        return "webgpu"
    try:
        wgpu = _wgpu()
    except RuntimeError:
        return None
    if _ctx["adapter"] is None:
        # The probe costs ~0.5 s on a Vulkan host and wgpu-py does not cache
        # it: keep the answer, like the GPU driver does.
        _ctx["adapter"] = wgpu.gpu.request_adapter_sync()
    return "webgpu" if _ctx["adapter"] is not None else None


class Tensor:
    """A resident device buffer (mirrors the JS runtime Tensor)."""

    __slots__ = ("_buf", "_shape", "_dtype", "_np_dtype", "_length", "_freed")

    def __init__(self, buf, shape, dtype_name, np_dtype, length):
        self._buf = buf
        self._shape = tuple(int(s) for s in shape)
        self._dtype = dtype_name
        self._np_dtype = np_dtype
        self._length = int(length)
        self._freed = False

    # -- metadata (JS names/shape) --
    @property
    def shape(self):
        return self._shape

    @property
    def dtype(self):
        return self._dtype

    @property
    def device(self):
        return "webgpu"

    @property
    def backend(self):
        return "webgpu"

    @property
    def buffer(self):
        self._require_live()
        return self._buf

    @property
    def byteLength(self):
        self._require_live()
        return int(self._length * self._np_dtype.itemsize)

    def __len__(self):
        return self._length

    def descriptor(self):
        self._require_live()
        return {"backend": "webgpu", "gpu": True, "buffer": self._buf,
                "dtype": self._dtype, "shape": self._shape,
                "length": self._length}

    def _require_live(self):
        if self._freed or self._buf is None:
            raise RuntimeError(
                "Tensor has been freed and cannot be used. "
                "Fix: create a new Tensor via nf.tensor(...).")

    def upload(self, data, element_offset=0):
        """Write `data` at `element_offset` (elements, not bytes)."""
        self._require_live()
        arr = np.asarray(data)
        if arr.dtype != self._np_dtype:
            raise TypeError(
                f"upload dtype {arr.dtype} does not match Tensor dtype "
                f"{self._dtype}; no silent cast is performed. "
                "Fix: pass data already in the Tensor dtype.")
        flat = np.ascontiguousarray(arr).reshape(-1)
        off = int(element_offset)
        if off < 0 or off + flat.size > self._length:
            raise ValueError(
                f"upload of {flat.size} elements at offset {off} exceeds "
                f"Tensor length {self._length}. Fix: check sizes before upload.")
        if flat.size:
            _device().queue.write_buffer(
                self._buf, off * self._np_dtype.itemsize, flat.tobytes())
        return self

    def download(self, element_offset=0, count=None):
        """Read elements back as a fresh numpy array (owner: caller)."""
        self._require_live()
        off = int(element_offset)
        cnt = self._length - off if count is None else int(count)
        if off < 0 or cnt < 0 or off + cnt > self._length:
            raise ValueError(
                f"download(offset={off}, count={cnt}) out of range for "
                f"Tensor length {self._length}. Fix: check sizes first.")
        if cnt == 0:
            out = np.empty(0, dtype=self._np_dtype)
            return out.reshape(self._shape) if off == 0 and count is None \
                else out
        dev = _device()
        wgpu = _wgpu()
        byte_off = off * self._np_dtype.itemsize
        nbytes = cnt * self._np_dtype.itemsize
        tmp, cached = _readback_staging(dev, wgpu, nbytes)
        mapped = False
        try:
            enc = dev.create_command_encoder()
            enc.copy_buffer_to_buffer(self._buf, byte_off, tmp, 0, nbytes)
            dev.queue.submit([enc.finish()])
            tmp.map_async("READ_NOSYNC").sync_wait()
            mapped = True
            view = tmp.read_mapped(copy=False)
            out = np.frombuffer(view, dtype=self._np_dtype, count=cnt).copy()
        except BaseException:
            if cached:
                ent = _READBACK_CACHE.get(id(dev))
                if ent is not None and ent[1] is tmp:
                    _READBACK_CACHE.pop(id(dev), None)
                    try:
                        tmp.destroy()
                    except Exception:  # noqa: BLE001
                        pass
            raise
        finally:
            if mapped:
                try:
                    tmp.unmap()
                except Exception:  # noqa: BLE001
                    pass
            if not cached:
                destroy = getattr(tmp, "destroy", None)
                if callable(destroy):
                    try:
                        destroy()
                    except Exception:  # noqa: BLE001
                        pass
        if off == 0 and count is None:
            return out.reshape(self._shape)
        return out

    def free(self):
        if self._freed:
            return
        self._freed = True
        buf, self._buf = self._buf, None
        destroy = getattr(buf, "destroy", None)
        if callable(destroy):
            try:
                destroy()
            except Exception:  # noqa: BLE001 -- GC owns it otherwise
                pass


def _resolve_dtype(data, dtype_opt, format_error):
    if dtype_opt is not None:
        if dtype_opt not in _DTYPE_MAP:
            _err(format_error,
                 f"tensor dtype {dtype_opt!r} is not supported (want "
                 "f32 | u32 | i32)",
                 "pass dtype='f32' | 'u32' | 'i32'")
        return _DTYPE_MAP[dtype_opt]
    if isinstance(data, np.ndarray):
        dt = np.dtype(data.dtype).newbyteorder("<")
        if dt not in _NP_TO_NAME:
            _err(format_error,
                 f"tensor cannot hold numpy dtype {data.dtype} (want "
                 "float32 | uint32 | int32)",
                 "cast the data or pass dtype= explicitly; no silent cast")
        return dt
    return np.dtype("<f4")  # python sequences default to f32, as in JS


def _max_buffer_bytes(dev):
    """max-buffer-size the device enforces, or None when unreadable."""
    try:
        raw = dev.limits.get("max-buffer-size")
    except (AttributeError, TypeError):
        return None
    try:
        n = int(raw)
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def _alloc_buffer(dev, size, usage, format_error, what):
    """One device buffer; over-budget/OOM becomes a shaped engine error.

    The raw failure is a wgpu GPUValidationError from inside the driver: it
    names neither the requested size nor the device limit.
    """
    lim = _max_buffer_bytes(dev)
    if lim is not None and int(size) > lim:
        _err(format_error,
             f"{what}: {int(size)} bytes exceeds the device max-buffer-size "
             f"({lim} bytes)",
             "shrink or chunk the request, or use a smaller dtype")
    try:
        return dev.create_buffer(size=max(4, int(size)), usage=usage)
    except Exception as e:
        msg = str(e).lower()
        if ("OutOfMemory" not in type(e).__name__
                and "not enough memory" not in msg
                and "out of memory" not in msg):
            raise
        _err(format_error,
             f"{what}: cannot allocate {int(size)} bytes on the GPU "
             f"(max-buffer-size={lim if lim is not None else 'unknown'}): {e}",
             "shrink or chunk the request, or free tensors you no longer use")


def tensor_create(data=None, dtype=None, shape=None, length=None,
                  usage=None, format_error=None, device_op=None):
    """nf.tensor(data, dtype=, shape=, length=, usage=) -> Tensor."""
    wgpu = _wgpu()
    dev = _device(format_error, device_op)
    np_dtype = _resolve_dtype(data, dtype, format_error)
    dtype_name = _NP_TO_NAME[np_dtype]
    if data is not None:
        arr = np.asarray(data)
        if isinstance(data, np.ndarray) and arr.dtype != np_dtype:
            _err(format_error,
                 f"tensor data dtype {arr.dtype} does not match requested "
                 f"dtype {dtype_name}",
                 "cast the data explicitly; no silent cast is performed")
        flat = np.ascontiguousarray(arr, dtype=np_dtype).reshape(-1)
        n_elems = int(flat.size)
        shp = tuple(int(s) for s in (shape if shape is not None else arr.shape))
        if int(np.prod(shp, dtype=np.int64)) != n_elems if shp else n_elems != 0:
            _err(format_error,
                 f"tensor shape {shp} does not match data size {n_elems}",
                 "pass shape consistent with the data")
    else:
        flat = None
        n_elems = int(length) if length is not None else 0
        shp = tuple(int(s) for s in (shape if shape is not None else (n_elems,)))
        if int(np.prod(shp, dtype=np.int64)) != n_elems if shp else n_elems != 0:
            _err(format_error,
                 f"tensor shape {shp} does not match length {n_elems}",
                 "pass shape consistent with length")
    usage_bits = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST \
        | wgpu.BufferUsage.COPY_SRC
    want_uniform = False
    _usage_map = {"storage": wgpu.BufferUsage.STORAGE,
                  "copySrc": wgpu.BufferUsage.COPY_SRC,
                  "copyDst": wgpu.BufferUsage.COPY_DST,
                  "uniform": wgpu.BufferUsage.UNIFORM,
                  "vertex": wgpu.BufferUsage.VERTEX,
                  "index": wgpu.BufferUsage.INDEX}
    if usage is not None:
        for u in usage:
            if u not in _USAGE_NAMES:
                _err(format_error, f"tensor usage {u!r} is not supported",
                     f"pass a subset of {_USAGE_NAMES}")
            if u == "uniform":
                want_uniform = True
            usage_bits |= _usage_map[u]
    n_bytes = n_elems * np_dtype.itemsize
    if want_uniform:
        n_bytes = max(16, -(-n_bytes // 16) * 16)  # 16-byte alignment, as JS
    buf = _alloc_buffer(dev, max(4, n_bytes), usage_bits, format_error,
                        "tensor")
    t = Tensor(buf, shp, dtype_name, np_dtype, n_elems)
    if flat is not None and flat.size:
        t.upload(flat)
    return t


def _check_tensor(x, role, format_error):
    if not isinstance(x, Tensor):
        _err(format_error,
             f"run_into {role} must be a Tensor from nf.tensor(...), "
             f"got {type(x).__name__}",
             "pass Tensors created by nf.tensor")
    x._require_live()


def _binding_types(wgpu, inputs, extras, uniforms):
    _ro = wgpu.BufferBindingType.read_only_storage
    _rw = wgpu.BufferBindingType.storage
    _un = wgpu.BufferBindingType.uniform
    return ([_ro] * len(inputs) + [_rw] + [_ro] * len(extras)
            + [_un] * len(uniforms))


def _groups(size, workgroup_size):
    """Dispatch group counts (mirror of JS ``groups(size, workgroupSize)``)."""
    sz = [int(v) for v in size]
    wg = [int(v) for v in workgroup_size]
    sz += [1] * (3 - len(sz))
    wg += [1] * (3 - len(wg))
    return tuple(max(1, -(-sz[i] // wg[i])) for i in range(3))


def _resolve_wg(workgroups, dispatch, format_error, opname):
    if dispatch is not None:
        if isinstance(dispatch, dict):
            size = dispatch.get("size")
            wgs = dispatch.get("workgroup_size") or dispatch.get("workgroupSize")
        elif isinstance(dispatch, (tuple, list)) and len(dispatch) == 2:
            size, wgs = dispatch
        else:
            _err(format_error, f"{opname} dispatch {dispatch!r} invalid",
                 "pass dispatch=(size, workgroup_size) or a dict with "
                 "size/workgroup_size")
        return _groups(size, wgs)
    if workgroups is None:
        _err(format_error, f"{opname} workgroups is required",
             "pass workgroups=(x, y, z) or dispatch=(size, workgroup_size)")
    wg = tuple(int(v) for v in workgroups)
    if not (1 <= len(wg) <= 3) or any(v <= 0 for v in wg):
        _err(format_error, f"{opname} workgroups {workgroups!r} invalid",
             "pass 1-3 positive integers")
    return wg + (1,) * (3 - len(wg))


def _compile(dev, shader, types, pipeline_op):
    """(pipeline, layout) via the shared driver cache when available."""
    if pipeline_op is not None:
        shared = pipeline_op(shader, list(types))
        if shared is not None:
            return shared
    pipe = _ctx["pipelines"].get(shader)
    if pipe is None:
        module = dev.create_shader_module(code=shader)
        pipe = dev.create_compute_pipeline(
            layout="auto", compute={"module": module, "entry_point": "main"})
        _ctx["pipelines"][shader] = pipe
    return pipe, pipe.get_bind_group_layout(0)


def _validate_tensors(inputs, out, extras, uniforms, format_error):
    for i, t in enumerate(inputs):
        _check_tensor(t, f"inputs[{i}]", format_error)
    _check_tensor(out, "out", format_error)
    for i, t in enumerate(extras):
        _check_tensor(t, f"extras[{i}]", format_error)
    for i, t in enumerate(uniforms):
        _check_tensor(t, f"uniforms[{i}]", format_error)


def _encode_one(dev, shader, inputs, out, extras, uniforms, wg, encoder,
                format_error, pipeline_op, prepared=None):
    """Record one pass into `encoder` (created when None). Returns encoder."""
    types = _binding_types(_wgpu(), inputs, extras, uniforms)
    if prepared is not None:
        pipe, layout = prepared
    else:
        pipe, layout = _compile(dev, shader, types, pipeline_op)
    ordered = inputs + [out] + extras + uniforms
    bind = dev.create_bind_group(
        layout=layout,
        entries=[{"binding": i, "resource": {"buffer": t._buf}}
                 for i, t in enumerate(ordered)])
    enc = encoder if encoder is not None else dev.create_command_encoder()
    pw = enc.begin_compute_pass()
    pw.set_pipeline(pipe)
    pw.set_bind_group(0, bind, [])
    pw.dispatch_workgroups(*wg)
    pw.end()
    return enc


def run_into(shader, inputs, out, extras=None, uniforms=None,
             workgroups=None, encoder=None, format_error=None, device_op=None,
             pipeline_op=None, dispatch=None):
    """Record one compute pass and submit it (or record only).

    Binding order mirrors the JS encode contract exactly: inputs,
    output, extras, uniforms. Synchronous in Python (the JS promise
    resolves on download; here submission is immediate and readback
    happens through Tensor.download()). With ``encoder=`` the pass is
    recorded into the caller's encoder and NOT submitted (the
    Kernel/Graph composition path).
    """
    if not isinstance(shader, str) or not shader.strip():
        _err(format_error, "run_into shader must be a non-empty WGSL string",
             "pass the shader source as a str")
    wg = _resolve_wg(workgroups, dispatch, format_error, "run_into")
    inputs = list(inputs or [])
    extras = list(extras or [])
    uniforms = list(uniforms or [])
    _validate_tensors(inputs, out, extras, uniforms, format_error)
    dev = _device(format_error, device_op)
    own = encoder is None
    enc = _encode_one(dev, shader, inputs, out, extras, uniforms, wg,
                      encoder, format_error, pipeline_op)
    if own:
        dev.queue.submit([enc.finish()])
    return None


class Kernel:
    """A compiled-once WGSL kernel (mirror of the JS Kernel class).

    ``prepare(types)`` compiles through the shared driver pipeline
    cache when binding types are given; without it, compilation is
    lazy at first encode using the spec's own binding types.
    """

    __slots__ = ("shader", "format_error", "_device_op", "_pipeline_op",
                 "_prepared")

    def __init__(self, shader, format_error=None, device_op=None,
                 pipeline_op=None):
        if not isinstance(shader, str) or not shader.strip():
            _err(format_error, "Kernel shader must be a non-empty WGSL string",
                 "pass the shader source as a str")
        self.shader = shader
        self.format_error = format_error
        self._device_op = device_op
        self._pipeline_op = pipeline_op
        self._prepared = None

    def prepare(self, types=None):
        if types is not None:
            dev = _device(self.format_error, self._device_op)
            self._prepared = _compile(dev, self.shader, list(types),
                                      self._pipeline_op)
        return self

    @staticmethod
    def _spec_parts(spec, kw, format_error):
        merged = dict(spec or {})
        merged.update(kw)
        if "inputs" not in merged or "output" not in merged:
            _err(format_error, "Kernel encode/run requires inputs and output",
                 "pass spec=dict(inputs=[...], output=..., workgroups=...)")
        return (list(merged.get("inputs") or []), merged["output"],
                list(merged.get("extras") or []),
                list(merged.get("uniforms") or []),
                merged.get("workgroups"), merged.get("dispatch"))

    def encode(self, encoder, spec=None, **kw):
        inputs, out, extras, uniforms, wg_spec, dispatch = self._spec_parts(
            spec, kw, self.format_error)
        if encoder is None:
            _err(self.format_error, "Kernel.encode requires an encoder",
                 "pass encoder=... or use Kernel.run")
        wg = _resolve_wg(wg_spec, dispatch, self.format_error, "Kernel.encode")
        _validate_tensors(inputs, out, extras, uniforms, self.format_error)
        dev = _device(self.format_error, self._device_op)
        _encode_one(dev, self.shader, inputs, out, extras, uniforms, wg,
                    encoder, self.format_error, self._pipeline_op,
                    prepared=self._prepared)
        return encoder

    def run(self, spec=None, **kw):
        inputs, out, extras, uniforms, wg_spec, dispatch = self._spec_parts(
            spec, kw, self.format_error)
        wg = _resolve_wg(wg_spec, dispatch, self.format_error, "Kernel.run")
        _validate_tensors(inputs, out, extras, uniforms, self.format_error)
        dev = _device(self.format_error, self._device_op)
        enc = _encode_one(dev, self.shader, inputs, out, extras, uniforms, wg,
                          None, self.format_error, self._pipeline_op,
                          prepared=self._prepared)
        dev.queue.submit([enc.finish()])
        return out


class Graph:
    """Ordered sequence of kernel passes over shared intermediates.

    ``pass_`` appends a pass (alias ``add``); JS calls this ``pass``.
    ``encode`` records every pass into one caller encoder; ``run``
    encodes and submits once.
    """

    __slots__ = ("format_error", "_device_op", "_pipeline_op", "passes")

    def __init__(self, format_error=None, device_op=None, pipeline_op=None):
        self.format_error = format_error
        self._device_op = device_op
        self._pipeline_op = pipeline_op
        self.passes = []

    def pass_(self, kernel, spec=None, **kw):
        if isinstance(kernel, str):
            kernel = Kernel(kernel, self.format_error, self._device_op,
                            self._pipeline_op)
        if not isinstance(kernel, Kernel):
            _err(self.format_error,
                 f"Graph.pass expects a Kernel or WGSL source, got "
                 f"{type(kernel).__name__}",
                 "pass nf.kernel(shader) or a WGSL string")
        merged = dict(spec or {})
        merged.update(kw)
        self.passes.append((kernel, merged))
        return self

    add = pass_

    def encode(self, encoder):
        if encoder is None:
            _err(self.format_error, "Graph.encode requires an encoder",
                 "pass encoder=... or use Graph.run()")
        for kernel, spec in self.passes:
            kernel.encode(encoder, spec)
        return encoder

    def run(self):
        dev = _device(self.format_error, self._device_op)
        enc = dev.create_command_encoder()
        self.encode(enc)
        dev.queue.submit([enc.finish()])
        return self


def kernel_create(shader, format_error=None, device_op=None, pipeline_op=None):
    return Kernel(shader, format_error, device_op, pipeline_op)


def graph_create(format_error=None, device_op=None, pipeline_op=None):
    return Graph(format_error, device_op, pipeline_op)


def groups_op(size, workgroup_size):
    return _groups(size, workgroup_size)


def shared_device(format_error=None, device_op=None):
    """The exact device object TensorGPU dispatches on (identity seam)."""
    return _device(format_error, device_op)

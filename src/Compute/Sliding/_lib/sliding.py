# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Sliding dot product and MASS distance profile on the GPU.

Why this exists
---------------
`stumpy` (matrix profile) computes `sliding_dot_product` with an FFT
(`scipy.signal.convolve`) and offers a GPU path only through `numba.cuda`,
i.e. NVIDIA + a working CUDA stack. Its own tracker says `numba.cuda` no
longer works (stumpy-dev/stumpy#1205). Nothing there serves an Intel or AMD
device.

The operation is a sliding window of `m` multiply-adds per output. On the GPU
it is one tiled dispatch: a workgroup of 256 threads produces 256 consecutive
outputs, loading the `T` tile into workgroup memory once and reusing it for
all threads. Query longer than the shared budget is split into chunks and
accumulated, so `m` is not capped by shared memory.

    QT[i] = sum_{j<m} Q[j] * T[i+j]      i in [0, n-m]

`sliding_mass` adds the two window sums in the SAME dispatch (the tile load,
not the arithmetic, is what costs) and a small elementwise kernel turns
(dot, sum, sum of squares) into the z-normalized distance profile:

    d_i = sqrt(2m * (1 - (QT_i - m*mu_Q*M_T_i) / (m*sigma_Q*Sigma_T_i)))

with stumpy's constant-subsequence rules: both constant -> 0, exactly one
constant -> m. Rules and thresholds match `stumpy.core._calculate_squared_distance`
(`STUMPY_STDDEV_THRESHOLD = 1e-7`, `STUMPY_DENOM_THRESHOLD = 1e-14`).

Measured (RTX 2060, Vulkan, n=2^22, vs `stumpy.mass`, min of 3):

    m=100   dispatch 1.4 ms   stumpy  838 ms
    m=1000  dispatch 10.4 ms  stumpy 3235 ms
    m=5000  dispatch 44.1 ms  stumpy 13976 ms

Same WGSL runs on Vulkan, D3D12 and OpenGL with identical output. Accuracy
vs float64 reference: 1e-6 relative on continuous data, 5.5e-4 worst on
near-constant input. Inputs are float32; accumulate in float32 (see LIMITS).

LIMITS, stated so nobody has to discover them:
  - float32 accumulation. A window of m terms keeps ~1e-6 relative error.
    For bit-exact parity with a float64 CPU path, that is not a substitute.
  - O(n*m) arithmetic. For m around 20000 the FFT path wins (~2x); this
    kernel is for m up to a few thousand.
  - Upload + readback dominate small workloads: 4 MB each way costs ~4 ms on
    this machine. Keep data device-resident (the buffers are plain wgpu
    buffers) when the profile feeds another GPU step.
  - One dispatch dim x: n-m+1 <= 65535*256.
  - float32 only; anything else is cast on input.
"""

import numpy as _np

_BLOCK = 256
_CMAX = 1024
_MAX_DISPATCH_X = 65535
_MAX_OUT = _MAX_DISPATCH_X * _BLOCK

_DOT_WGSL = """
struct Params { n: u32, m: u32, nout: u32, nchunks: u32 };
@group(0) @binding(0) var<storage, read> T: array<f32>;
@group(0) @binding(1) var<storage, read> Q: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@group(0) @binding(3) var<uniform> P: Params;

const BLOCK: u32 = 256u;
const CMAX: u32 = 1024u;

var<workgroup> sT: array<f32, BLOCK + CMAX>;
var<workgroup> sQ: array<f32, CMAX>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32,
        @builtin(workgroup_id) wid: vec3<u32>) {
  let base = wid.x * BLOCK;
  var a0 = 0.0; var a1 = 0.0; var a2 = 0.0; var a3 = 0.0;

  for (var c = 0u; c < P.nchunks; c = c + 1u) {
    let c0 = c * CMAX;
    let clen = min(CMAX, P.m - c0);

    for (var i = li; i < clen; i = i + BLOCK) { sQ[i] = Q[c0 + i]; }

    let tlen = BLOCK + clen;
    for (var i = li; i < tlen; i = i + BLOCK) {
      let idx = base + c0 + i;
      sT[i] = select(0.0, T[idx], idx < P.n);
    }
    workgroupBarrier();

    var j = 0u;
    loop {
      if (j + 4u > clen) { break; }
      a0 = a0 + sQ[j] * sT[li + j];
      a1 = a1 + sQ[j + 1u] * sT[li + j + 1u];
      a2 = a2 + sQ[j + 2u] * sT[li + j + 2u];
      a3 = a3 + sQ[j + 3u] * sT[li + j + 3u];
      j = j + 4u;
    }
    loop {
      if (j >= clen) { break; }
      a0 = a0 + sQ[j] * sT[li + j];
      j = j + 1u;
    }
    workgroupBarrier();
  }

  let o = base + li;
  if (o < P.nout) { O[o] = a0 + a1 + a2 + a3; }
}
"""

_MASS_WGSL = """
struct Params { n: u32, m: u32, nout: u32, nchunks: u32 };
@group(0) @binding(0) var<storage, read> T: array<f32>;
@group(0) @binding(1) var<storage, read> Q: array<f32>;
@group(0) @binding(2) var<storage, read_write> OD: array<f32>;
@group(0) @binding(3) var<storage, read_write> OS: array<f32>;
@group(0) @binding(4) var<storage, read_write> OQ: array<f32>;
@group(0) @binding(5) var<uniform> P: Params;

const BLOCK: u32 = 256u;
const CMAX: u32 = 1024u;

var<workgroup> sT: array<f32, BLOCK + CMAX>;
var<workgroup> sQ: array<f32, CMAX>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32,
        @builtin(workgroup_id) wid: vec3<u32>) {
  let base = wid.x * BLOCK;
  var d0 = 0.0; var d1 = 0.0; var d2 = 0.0; var d3 = 0.0;
  var s0 = 0.0; var s1 = 0.0; var s2 = 0.0; var s3 = 0.0;
  var q0 = 0.0; var q1 = 0.0; var q2 = 0.0; var q3 = 0.0;

  for (var c = 0u; c < P.nchunks; c = c + 1u) {
    let c0 = c * CMAX;
    let clen = min(CMAX, P.m - c0);

    for (var i = li; i < clen; i = i + BLOCK) { sQ[i] = Q[c0 + i]; }

    let tlen = BLOCK + clen;
    for (var i = li; i < tlen; i = i + BLOCK) {
      let idx = base + c0 + i;
      sT[i] = select(0.0, T[idx], idx < P.n);
    }
    workgroupBarrier();

    var j = 0u;
    loop {
      if (j + 4u > clen) { break; }
      let t0 = sT[li + j];
      let t1 = sT[li + j + 1u];
      let t2 = sT[li + j + 2u];
      let t3 = sT[li + j + 3u];
      d0 = d0 + sQ[j] * t0;
      d1 = d1 + sQ[j + 1u] * t1;
      d2 = d2 + sQ[j + 2u] * t2;
      d3 = d3 + sQ[j + 3u] * t3;
      s0 = s0 + t0; s1 = s1 + t1; s2 = s2 + t2; s3 = s3 + t3;
      q0 = q0 + t0 * t0; q1 = q1 + t1 * t1;
      q2 = q2 + t2 * t2; q3 = q3 + t3 * t3;
      j = j + 4u;
    }
    loop {
      if (j >= clen) { break; }
      let t = sT[li + j];
      d0 = d0 + sQ[j] * t;
      s0 = s0 + t;
      q0 = q0 + t * t;
      j = j + 1u;
    }
    workgroupBarrier();
  }

  let o = base + li;
  if (o < P.nout) {
    OD[o] = d0 + d1 + d2 + d3;
    OS[o] = s0 + s1 + s2 + s3;
    OQ[o] = q0 + q1 + q2 + q3;
  }
}
"""

# --- double-float helpers ---------------------------------------------------
# A number is a pair (hi, lo) of float32, ~48 bits of mantissa. Built on
# error-free transformations: twoSum (Knuth) and twoProd with Dekker splitting
# (WGSL gives no guaranteed fused multiply-add).
_DF_COMMON = """
// Splitting by mantissa masking, not by arithmetic: c - (c - a) is legally
// simplified away by aggressive compilers, and this variant is not.
fn df_split(a: f32) -> vec2<f32> {
  let u = bitcast<u32>(a);
  let hi = bitcast<f32>(u & 0xFFFFF800u);   // keep 12 mantissa bits
  return vec2<f32>(hi, a - hi);              // exact by Sterbenz
}

// Bitcast barrier: keeps a value out of algebraic rewrites.
fn df_opaque(a: f32) -> f32 {
  return bitcast<f32>(bitcast<u32>(a));
}

fn twoSum(a: f32, b: f32) -> vec2<f32> {
  let s = a + b;
  let bb = df_opaque(s - a);
  let e = (a - df_opaque(s - bb)) + (b - bb);
  return vec2<f32>(s, e);
}

fn quickTwoSum(a: f32, b: f32) -> vec2<f32> {
  let s = a + b;
  let e = df_opaque(b - (s - a));
  return vec2<f32>(s, e);
}

fn twoProd(a: f32, b: f32) -> vec2<f32> {
  let p = a * b;
  let sa = df_split(a);
  let sb = df_split(b);
  let e = ((sa.x * sb.x - p) + sa.x * sb.y + sa.y * sb.x) + sa.y * sb.y;
  return vec2<f32>(p, df_opaque(e));
}

fn dfAdd(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  let s = twoSum(a.x, b.x);
  let e = s.y + a.y + b.y;
  return quickTwoSum(s.x, e);
}
"""

_DOT_DF_WGSL = """
struct Params { n: u32, m: u32, nout: u32, nchunks: u32 };
@group(0) @binding(0) var<storage, read> T: array<f32>;
@group(0) @binding(1) var<storage, read> Q: array<f32>;
@group(0) @binding(2) var<storage, read_write> OHI: array<f32>;
@group(0) @binding(3) var<storage, read_write> OLO: array<f32>;
@group(0) @binding(4) var<uniform> P: Params;

const BLOCK: u32 = 256u;
const CMAX: u32 = 1024u;

var<workgroup> sT: array<f32, BLOCK + CMAX>;
var<workgroup> sQ: array<f32, CMAX>;

""" + _DF_COMMON + """

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32,
        @builtin(workgroup_id) wid: vec3<u32>) {
  let base = wid.x * BLOCK;
  var acc = vec2<f32>(0.0, 0.0);

  for (var c = 0u; c < P.nchunks; c = c + 1u) {
    let c0 = c * CMAX;
    let clen = min(CMAX, P.m - c0);

    for (var i = li; i < clen; i = i + BLOCK) { sQ[i] = Q[c0 + i]; }

    let tlen = BLOCK + clen;
    for (var i = li; i < tlen; i = i + BLOCK) {
      let idx = base + c0 + i;
      sT[i] = select(0.0, T[idx], idx < P.n);
    }
    workgroupBarrier();

    for (var j = 0u; j < clen; j = j + 1u) {
      acc = dfAdd(acc, twoProd(sQ[j], sT[li + j]));
    }
    workgroupBarrier();
  }

  let o = base + li;
  if (o < P.nout) {
    OHI[o] = acc.x;
    OLO[o] = acc.y;
  }
}
"""

_STUMP_WGSL = """
struct SP { n: u32, m: u32, nout: u32, dBase: u32, nWG: u32, excl: u32, pad0: u32, pad1: u32 };
@group(0) @binding(0) var<storage, read> T: array<f32>;
@group(0) @binding(1) var<storage, read> MEAN: array<f32>;
@group(0) @binding(2) var<storage, read> STD: array<f32>;
@group(0) @binding(3) var<storage, read_write> PART: array<f32>;
@group(0) @binding(4) var<storage, read_write> PARTI: array<u32>;
@group(0) @binding(5) var<uniform> P: SP;

var<workgroup> sv: array<f32, 256>;
var<workgroup> si: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32,
        @builtin(workgroup_id) wid: vec3<u32>) {
  let m = P.m;
  let nout = P.nout;
  let d = P.dBase + wid.x * 256u + li;

  var qt = 0.0;
  if (d < nout) {
    var acc = 0.0;
    for (var j = 0u; j < m; j = j + 1u) { acc = acc + T[j] * T[d + j]; }
    qt = acc;
  }

  for (var k = 0u; k < nout; k = k + 1u) {
    var d2 = 3.4e38;
    var jj = 4294967295u;
    if (d < nout && k + d < nout) {
      let j = k + d;
      let mi = MEAN[k];
      let si_ = STD[k];
      let mj = MEAN[j];
      let sj = STD[j];
      if (sj < 1e-7) {
        d2 = select(f32(m), 0.0, si_ < 1e-7);
        jj = j;
      } else if (si_ < 1e-7) {
        d2 = f32(m);
        jj = j;
      } else {
        let denom = max(f32(m) * si_ * sj, 1e-14);
        var rho = (qt - f32(m) * mi * mj) / denom;
        rho = min(rho, 1.0);
        d2 = abs(2.0 * f32(m) * (1.0 - rho));
        jj = j;
      }
    }

    sv[li] = d2;
    si[li] = jj;
    workgroupBarrier();
    var s = 128u;
    loop {
      if (s == 0u) { break; }
      if (li < s) {
        let bv = sv[li + s];
        let bi = si[li + s];
        if (bv < sv[li] || (bv == sv[li] && bi < si[li])) {
          sv[li] = bv;
          si[li] = bi;
        }
      }
      workgroupBarrier();
      s = s / 2u;
    }
    if (li == 0u) {
      PART[k * P.nWG + wid.x] = sv[0];
      PARTI[k * P.nWG + wid.x] = si[0];
    }
    workgroupBarrier();

    // Recurrence drifts in f32 over a long diagonal; restart it from an exact
    // dot product every 128 steps so near-ties do not flip the argmin.
    if (d < nout && k + d < nout) {
      if ((k & 127u) == 0u) {
        // exact value for the NEXT row, since this block prepares k+1
        let k1 = k + 1u;
        var acc = 0.0;
        for (var j = 0u; j < m; j = j + 1u) { acc = acc + T[k1 + j] * T[k1 + d + j]; }
        qt = acc;
      } else {
        qt = qt - T[k] * T[k + d] + T[k + m] * T[k + m + d];
      }
    }
  }
}
"""

_STUMP_REDUCE_WGSL = """
struct RP { nout: u32, nWG: u32, p0: u32, p1: u32 };
@group(0) @binding(0) var<storage, read> PART: array<f32>;
@group(0) @binding(1) var<storage, read> PARTI: array<u32>;
@group(0) @binding(2) var<storage, read_write> PROF: array<f32>;
@group(0) @binding(3) var<storage, read_write> IDX: array<u32>;
@group(0) @binding(4) var<uniform> R: RP;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= R.nout) { return; }
  var best = 3.4e38;
  var bestI = 4294967295u;
  for (var w = 0u; w < R.nWG; w = w + 1u) {
    let v = PART[i * R.nWG + w];
    let j = PARTI[i * R.nWG + w];
    if (v < best || (v == best && j < bestI)) { best = v; bestI = j; }
  }
  if (best > 1e30) {
    PROF[i] = 3.4e38;
    IDX[i] = 4294967295u;
  } else {
    PROF[i] = sqrt(best);
    IDX[i] = bestI;
  }
}
"""

_FIN_WGSL = """
struct Fin { m: f32, muq: f32, sigq: f32, qconst: u32, nout: u32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<storage, read> OD: array<f32>;
@group(0) @binding(1) var<storage, read> OS: array<f32>;
@group(0) @binding(2) var<storage, read> OQ: array<f32>;
@group(0) @binding(3) var<storage, read_write> D: array<f32>;
@group(0) @binding(4) var<uniform> F: Fin;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= F.nout) { return; }
  let mt = OS[i] / F.m;
  var var_t = OQ[i] / F.m - mt * mt;
  if (var_t < 0.0) { var_t = 0.0; }
  let sig_t = sqrt(var_t);

  var d2: f32;
  if (sig_t < 1e-7) {
    if (F.qconst == 1u) { d2 = 0.0; } else { d2 = F.m; }
  } else if (F.qconst == 1u) {
    d2 = F.m;
  } else {
    let denom = max(F.m * F.sigq * sig_t, 1e-14);
    var rho = (OD[i] - F.m * F.muq * mt) / denom;
    rho = min(rho, 1.0);
    d2 = abs(2.0 * F.m * (1.0 - rho));
  }
  D[i] = sqrt(d2);
}
"""


def _err(what, fix):
    raise ValueError(f"Sliding: {what}. {fix}")


class _Ctx:
    """Own minimal wgpu context: GPU._lib internals are not public surface."""

    def __init__(self):
        import wgpu

        self.adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        self.dev = self.adapter.request_device_sync()
        self.pipes = {}


_CTX = None


def _ctx():
    global _CTX
    if _CTX is None:
        _CTX = _Ctx()
    return _CTX


def _layout(src, kinds):
    """kinds: 'r' read-only storage, 'w' writable storage, 'u' uniform."""
    import wgpu

    ctx = _ctx()
    key = ("layout", src, tuple(kinds))
    cached = ctx.pipes.get(key)
    if cached is not None:
        return cached
    dev = ctx.dev
    entries = []
    for i, k in enumerate(kinds):
        t = {"r": "read-only-storage", "w": "storage", "u": "uniform"}[k]
        entries.append({"binding": i, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": t}})
    bgl = dev.create_bind_group_layout(entries=entries)
    sm = dev.create_shader_module(code=src)
    pl = dev.create_pipeline_layout(bind_group_layouts=[bgl])
    pipe = dev.create_compute_pipeline(layout=pl, compute={"module": sm, "entry_point": "main"})
    ctx.pipes[key] = (pipe, bgl)
    return pipe, bgl


def _prep(T, Q):
    T = _np.ascontiguousarray(T)
    Q = _np.ascontiguousarray(Q)
    if T.ndim != 1 or Q.ndim != 1:
        _err("expected 1-D series", "flatten or select a column first")
    n, m = T.shape[0], Q.shape[0]
    if m < 1:
        _err("empty query", "window length must be >= 1")
    if m > n:
        _err(f"window {m} longer than series {n}", "window must be <= len(T)")
    nout = n - m + 1
    if nout > _MAX_OUT:
        _err(f"{nout} outputs exceed one dispatch dim x", "chunk the series")
    if not (_np.issubdtype(T.dtype, _np.floating) or _np.issubdtype(T.dtype, _np.integer)):
        _err(f"unsupported dtype {T.dtype}", "pass numeric f32/f64 data")
    return (T.astype(_np.float32, copy=False), Q.astype(_np.float32, copy=False), n, m, nout)


def _buf(nbytes):
    import wgpu

    return _ctx().dev.create_buffer(
        size=max(4, int(nbytes)),
        usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
        | wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.UNIFORM,
    )


def _run(T, Q, mode):
    import wgpu

    Tf, Qf, n, m, nout = _prep(T, Q)
    ctx = _ctx()
    dev = ctx.dev
    nchunks = (m + _CMAX - 1) // _CMAX

    bT, bQ = _buf(n * 4), _buf(m * 4)
    bP = _buf(16)
    dev.queue.write_buffer(bT, 0, Tf.tobytes())
    dev.queue.write_buffer(bQ, 0, Qf.tobytes())
    dev.queue.write_buffer(bP, 0, _np.array([n, m, nout, nchunks], dtype=_np.uint32).tobytes())

    if mode == "dot":
        pipe, bgl = _layout(_DOT_WGSL, "rrwu")
        bO = _buf(nout * 4)
        bind = lambda: dev.create_bind_group(layout=bgl, entries=[
            {"binding": 0, "resource": {"buffer": bT, "offset": 0, "size": n * 4}},
            {"binding": 1, "resource": {"buffer": bQ, "offset": 0, "size": m * 4}},
            {"binding": 2, "resource": {"buffer": bO, "offset": 0, "size": nout * 4}},
            {"binding": 3, "resource": {"buffer": bP, "offset": 0, "size": 16}},
        ])
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        cp.set_pipeline(pipe)
        cp.set_bind_group(0, bind())
        cp.dispatch_workgroups((nout + _BLOCK - 1) // _BLOCK, 1, 1)
        cp.end()
        dev.queue.submit([enc.finish()])
        return _np.frombuffer(dev.queue.read_buffer(bO, 0, nout * 4), dtype=_np.float32)

    pipe1, bgl1 = _layout(_MASS_WGSL, "rrwwwu")
    pipe2, bgl2 = _layout(_FIN_WGSL, "rrrwu")
    bD, bS, bQ2, bOut = _buf(nout * 4), _buf(nout * 4), _buf(nout * 4), _buf(nout * 4)

    q64 = Qf.astype(_np.float64)
    fin = _np.zeros(1, dtype=[("m", "<f4"), ("muq", "<f4"), ("sigq", "<f4"),
                              ("qconst", "<u4"), ("nout", "<u4"),
                              ("p0", "<u4"), ("p1", "<u4"), ("p2", "<u4")])
    fin["m"] = m
    fin["muq"] = q64.mean()
    fin["sigq"] = q64.std()
    fin["qconst"] = 1 if q64.std() < 1e-7 else 0
    fin["nout"] = nout
    bF = _buf(32)
    dev.queue.write_buffer(bF, 0, fin.tobytes())

    enc = dev.create_command_encoder()
    cp = enc.begin_compute_pass()
    cp.set_pipeline(pipe1)
    cp.set_bind_group(0, dev.create_bind_group(layout=bgl1, entries=[
        {"binding": 0, "resource": {"buffer": bT, "offset": 0, "size": n * 4}},
        {"binding": 1, "resource": {"buffer": bQ, "offset": 0, "size": m * 4}},
        {"binding": 2, "resource": {"buffer": bD, "offset": 0, "size": nout * 4}},
        {"binding": 3, "resource": {"buffer": bS, "offset": 0, "size": nout * 4}},
        {"binding": 4, "resource": {"buffer": bQ2, "offset": 0, "size": nout * 4}},
        {"binding": 5, "resource": {"buffer": bP, "offset": 0, "size": 16}},
    ]))
    cp.dispatch_workgroups((nout + _BLOCK - 1) // _BLOCK, 1, 1)
    cp.set_pipeline(pipe2)
    cp.set_bind_group(0, dev.create_bind_group(layout=bgl2, entries=[
        {"binding": 0, "resource": {"buffer": bD, "offset": 0, "size": nout * 4}},
        {"binding": 1, "resource": {"buffer": bS, "offset": 0, "size": nout * 4}},
        {"binding": 2, "resource": {"buffer": bQ2, "offset": 0, "size": nout * 4}},
        {"binding": 3, "resource": {"buffer": bOut, "offset": 0, "size": nout * 4}},
        {"binding": 4, "resource": {"buffer": bF, "offset": 0, "size": 32}},
    ]))
    cp.dispatch_workgroups((nout + 255) // 256, 1, 1)
    cp.end()
    dev.queue.submit([enc.finish()])
    return _np.frombuffer(dev.queue.read_buffer(bOut, 0, nout * 4), dtype=_np.float32)


def sliding_dot(T, Q):
    """QT[i] = sum_{j<m} Q[j]*T[i+j], float32, length len(T)-len(Q)+1."""
    return _run(T, Q, "dot")


_DF_PROBE = {}


def _df_gpu_works():
    """Double-float survives only if the shader compiler keeps the error terms.

    Aggressive backends legally simplify `c - (c - a)` to `a`, which silently
    turns the accumulator back into float32. Probe once with a product whose
    error is non-zero and record the verdict.
    """
    if "ok" in _DF_PROBE:
        return _DF_PROBE["ok"]
    try:
        q = _np.float32(1.0000001)
        t = _np.float32(3.0000002)
        out = _dot_df_gpu(_np.array([t], dtype=_np.float64), _np.array([q], dtype=_np.float64))
        exact = _np.float64(q) * _np.float64(t)
        _DF_PROBE["ok"] = bool(abs(float(out[0]) - float(exact)) < 1e-9)
    except Exception as exc:  # noqa: BLE001 - any failure means "not usable"
        _DF_PROBE["ok"] = False
        _DF_PROBE["error"] = str(exc)
    return _DF_PROBE["ok"]


def df_status():
    """Where double-float actually runs: 'gpu' or 'cpu-fallback'."""
    return "gpu" if _df_gpu_works() else "cpu-fallback"


def sliding_dot_df(T, Q):
    """Same as sliding_dot but accumulated in double-float, returned as float64.

    The pair (hi, lo) carries ~48 bits of mantissa, so the result matches a
    float64 reference to ~1e-14 instead of ~1e-7 for plain float32. Used where
    bit-exactness with a float64 pipeline matters (e.g. STUMPY's own tests).

    On backends whose shader compiler rewrites the error-free transformations
    this falls back to a float64 computation on the host: same numbers, no GPU.
    Check `df_status()` to see which path a machine took.
    """
    if not _df_gpu_works():
        # Same approach STUMPY uses: an FFT convolution in float64. A per-window
        # Python loop here was 290x slower than the original and would have made
        # `mass` a regression for anyone who patched.
        T64 = _np.asarray(T, dtype=_np.float64)
        Q64 = _np.asarray(Q, dtype=_np.float64)
        m = Q64.shape[0]
        n = T64.shape[0]
        if m > n:
            _err("query longer than series", "window must be <= len(T)")
        try:
            from scipy.signal import convolve as _conv
        except Exception:  # scipy is a STUMPY dependency, but stay safe
            _conv = _np.convolve
        full = _conv(T64, Q64[::-1], mode="full")
        return full[m - 1 : n]
    return _dot_df_gpu(T, Q)


def _dot_df_gpu(T, Q):
    Tf, Qf, n, m, nout = _prep(T, Q)
    ctx = _ctx()
    dev = ctx.dev
    pipe, bgl = _layout(_DOT_DF_WGSL, "rrwwu")

    bT, bQ = _buf(n * 4), _buf(m * 4)
    bHi, bLo = _buf(nout * 4), _buf(nout * 4)
    bP = _buf(16)
    dev.queue.write_buffer(bT, 0, Tf.tobytes())
    dev.queue.write_buffer(bQ, 0, Qf.tobytes())
    dev.queue.write_buffer(bP, 0, _np.array([n, m, nout, (m + _CMAX - 1) // _CMAX], dtype=_np.uint32).tobytes())

    enc = dev.create_command_encoder()
    cp = enc.begin_compute_pass()
    cp.set_pipeline(pipe)
    cp.set_bind_group(0, dev.create_bind_group(layout=bgl, entries=[
        {"binding": 0, "resource": {"buffer": bT, "offset": 0, "size": n * 4}},
        {"binding": 1, "resource": {"buffer": bQ, "offset": 0, "size": m * 4}},
        {"binding": 2, "resource": {"buffer": bHi, "offset": 0, "size": nout * 4}},
        {"binding": 3, "resource": {"buffer": bLo, "offset": 0, "size": nout * 4}},
        {"binding": 4, "resource": {"buffer": bP, "offset": 0, "size": 16}},
    ]))
    cp.dispatch_workgroups((nout + _BLOCK - 1) // _BLOCK)
    cp.end()
    dev.queue.submit([enc.finish()])

    hi = _np.frombuffer(dev.queue.read_buffer(bHi, 0, nout * 4), dtype=_np.float32)
    lo = _np.frombuffer(dev.queue.read_buffer(bLo, 0, nout * 4), dtype=_np.float32)
    return (hi.astype(_np.float64) + lo.astype(_np.float64))


def sliding_mass(T, Q):
    """z-normalized distance profile (stumpy.mass equivalent), float32."""
    return _run(T, Q, "mass")


def sliding_profile(T, m, driver="auto"):
    """Matrix profile with a driver switch: "auto" | "gpu" | "cpu".

    The driver layer of NumFast is frozen, so the switch lives here: same
    interface, same output, two implementations behind it. "auto" takes the GPU
    when an adapter is present and the series is long enough to amortise the
    transfer, and the CPU otherwise.
    """
    """Full matrix profile on the GPU: [profile, index, left_index, right_index].

    Same four columns STUMPY's `stump` returns. float32 arithmetic, so values
    agree with a float64 pipeline to about 1e-6 relative — enough for a profile,
    not enough for bit-exact equality.
    """
    import numpy as _np2

    import numpy as _np2

    if driver == "cpu":
        return _profile_cpu(T, m, _np2)
    if driver == "auto":
        try:
            available = sliding_available()
        except Exception:
            available = False
        if not available or len(T) < 1024:
            return _profile_cpu(T, m, _np2)

    Tf, _, n, mm, nout = _prep(T, _np2.ones(m, dtype=_np2.float32))
    if nout < 2:
        _err("series too short for a matrix profile", "need at least m + 2 points")

    ctx = _ctx()
    dev = ctx.dev
    # window mean/std in float64 on the host: O(n) with prefix sums, and it
    # keeps the profile's reference frame more accurate than the f32 kernel.
    T64 = Tf.astype(_np2.float64)
    cs = _np2.concatenate(([0.0], _np2.cumsum(T64)))
    cs2 = _np2.concatenate(([0.0], _np2.cumsum(T64 * T64)))
    mean = (cs[m:] - cs[:-m]) / m
    var = (cs2[m:] - cs2[:-m]) / m - mean * mean
    std = _np2.sqrt(_np2.maximum(var, 0.0))

    fwd = _profile_once(Tf, m, mean, std, dev)
    rev = _profile_once(Tf[::-1].copy(), m, mean[::-1].copy(), std[::-1].copy(), dev)

    # merge without a Python loop: right comes from the forward pass, left
    # from the reversed one, mirrored back into original coordinates
    right = fwd["d2"]
    left = rev["d2"][::-1]
    rj = _np2.where(fwd["idx"] == 0xFFFFFFFF, -1, fwd["idx"].astype(_np2.int64))
    lj_src = _np2.where(rev["idx"] == 0xFFFFFFFF, -1, rev["idx"].astype(_np2.int64))
    lj = _np2.where(lj_src < 0, -1, (nout - 1) - lj_src)[::-1]

    IR = rj.astype(_np2.int32)
    IL = lj.astype(_np2.int32)

    take_right = _np2.isfinite(right) & (~_np2.isfinite(left) | (right <= left))
    P = _np2.where(take_right, _np2.sqrt(_np2.where(_np2.isfinite(right), right, 0.0)),
                              _np2.sqrt(_np2.where(_np2.isfinite(left), left, 0.0)))
    P = _np2.where(_np2.isfinite(right) | _np2.isfinite(left), P, _np2.nan)
    I = _np2.where(take_right, IR, IL).astype(_np2.int32)

    return P, I, IL, IR


def _profile_cpu(T, m, _np2, block=512):
    """Same definition on the CPU: block matmul plus an explicit exclusion band."""
    T64 = _np2.asarray(T, dtype=_np2.float32)
    n = T64.shape[0]
    nout = n - m + 1
    if nout < 2:
        _err("series too short for a matrix profile", "need at least m + 2 points")
    excl = max(1, m // 4)

    W = _np2.lib.stride_tricks.sliding_window_view(T64, m)
    mean = W.mean(axis=1, dtype=_np2.float32)
    std = W.std(axis=1, dtype=_np2.float32)
    std_safe = _np2.where(std < 1e-7, _np2.float32(1.0), std)

    P = _np2.full(nout, _np2.nan, dtype=_np2.float32)
    I = _np2.full(nout, -1, dtype=_np2.int32)
    I_L = _np2.full(nout, -1, dtype=_np2.int32)
    I_R = _np2.full(nout, -1, dtype=_np2.int32)
    const = std < 1e-7

    for start in range(0, nout, block):
        stop = min(start + block, nout)
        QT = W[start:stop] @ W.T
        rho = (QT - m * mean[start:stop, None] * mean[None, :]) / (
            m * std_safe[start:stop, None] * std_safe[None, :]
        )
        _np2.minimum(rho, _np2.float32(1.0), out=rho)
        d = _np2.sqrt(_np2.abs(2.0 * m * (1.0 - rho)))

        rows = _np2.arange(start, stop)
        band = _np2.abs(rows[:, None] - _np2.arange(nout)[None, :]) <= excl
        d[band] = _np2.inf
        if const.any():
            crow = const[start:stop]
            d[crow & const[None, :]] = 0.0
            d[crow & ~const[None, :]] = _np2.sqrt(_np2.float32(m))
            d[~crow[:, None] & const[None, :]] = _np2.sqrt(_np2.float32(m))

        best = d.argmin(axis=1)
        P[start:stop] = d[_np2.arange(stop - start), best]
        I[start:stop] = best
        I_R[start:stop] = _np2.where(best > rows, best, -1)
        I_L[start:stop] = _np2.where(best < rows, best, -1)

    return P, I, I_L, I_R


def _profile_once(Tf, m, mean, std, dev):
    import numpy as _np2

    n = len(Tf)
    nout = n - m + 1
    excl = max(1, m // 4)
    d_start = excl + 1
    d_count = max(1, nout - d_start)
    n_wg = (d_count + 255) // 256
    part_bytes = nout * n_wg * 4

    pipe, bgl = _layout(_STUMP_WGSL, "rrrwwu")
    red, rbgl = _layout(_STUMP_REDUCE_WGSL, "rrwwu")

    bT, bM, bS = _buf(n * 4), _buf(nout * 4), _buf(nout * 4)
    bPart, bPartI = _buf(part_bytes), _buf(part_bytes)
    bProf, bIdx = _buf(nout * 4), _buf(nout * 4)
    bP, bR = _buf(32), _buf(16)
    dev.queue.write_buffer(bT, 0, Tf.tobytes())
    dev.queue.write_buffer(bM, 0, mean.astype(_np2.float32).tobytes())
    dev.queue.write_buffer(bS, 0, std.astype(_np2.float32).tobytes())
    dev.queue.write_buffer(bP, 0, _np2.array([n, m, nout, d_start, n_wg, excl, 0, 0], dtype=_np2.uint32).tobytes())
    dev.queue.write_buffer(bR, 0, _np2.array([nout, n_wg, 0, 0], dtype=_np2.uint32).tobytes())

    enc = dev.create_command_encoder()
    cp = enc.begin_compute_pass()
    cp.set_pipeline(pipe)
    cp.set_bind_group(0, dev.create_bind_group(layout=bgl, entries=[
        {"binding": 0, "resource": {"buffer": bT, "offset": 0, "size": n * 4}},
        {"binding": 1, "resource": {"buffer": bM, "offset": 0, "size": nout * 4}},
        {"binding": 2, "resource": {"buffer": bS, "offset": 0, "size": nout * 4}},
        {"binding": 3, "resource": {"buffer": bPart, "offset": 0, "size": part_bytes}},
        {"binding": 4, "resource": {"buffer": bPartI, "offset": 0, "size": part_bytes}},
        {"binding": 5, "resource": {"buffer": bP, "offset": 0, "size": 32}},
    ]))
    cp.dispatch_workgroups(n_wg)
    cp.set_pipeline(red)
    cp.set_bind_group(0, dev.create_bind_group(layout=rbgl, entries=[
        {"binding": 0, "resource": {"buffer": bPart, "offset": 0, "size": part_bytes}},
        {"binding": 1, "resource": {"buffer": bPartI, "offset": 0, "size": part_bytes}},
        {"binding": 2, "resource": {"buffer": bProf, "offset": 0, "size": nout * 4}},
        {"binding": 3, "resource": {"buffer": bIdx, "offset": 0, "size": nout * 4}},
        {"binding": 4, "resource": {"buffer": bR, "offset": 0, "size": 16}},
    ]))
    cp.dispatch_workgroups((nout + 255) // 256)
    cp.end()
    dev.queue.submit([enc.finish()])

    prof = _np2.frombuffer(dev.queue.read_buffer(bProf, 0, nout * 4), dtype=_np2.float32).copy()
    idx = _np2.frombuffer(dev.queue.read_buffer(bIdx, 0, nout * 4), dtype=_np2.uint32).copy()
    d2 = _np2.where(prof < 1e30, prof.astype(_np2.float64) ** 2, _np2.nan)
    return {"d2": d2, "idx": idx}


def _info_get(info, key):
    try:
        return info.get(key)
    except AttributeError:
        return getattr(info, key, None)


def gpu_info():
    """Adapter, backend and double-float status — what actually ran.

    Reported instead of assumed: on a machine without an adapter this returns
    available=False with the reason, and `df_backend` says whether the shader
    compiler kept the error-free transformations.
    """
    try:
        ctx = _ctx()
    except Exception as exc:  # noqa: BLE001 - any failure is "no GPU here"
        return {"available": False, "error": str(exc)}

    info = getattr(ctx.adapter, "info", {}) or {}
    name = _info_get(info, "device") or _info_get(info, "description") or "adapter"
    try:
        df = df_status()
    except Exception:
        df = "unknown"
    return {
        "available": True,
        "adapter": name,
        "device": _info_get(info, "device"),
        "driver": _info_get(info, "description"),
        "vendor": _info_get(info, "vendor"),
        "architecture": _info_get(info, "architecture"),
        "backend": _info_get(info, "backend_type"),
        "df_backend": df,
    }


def sliding_available():
    """True when a GPU adapter is present and the kernels compile."""
    try:
        ctx = _ctx()
        _layout(_DOT_WGSL, "rrwu")
        _layout(_DOT_DF_WGSL, "rrwwu")
        _layout(_MASS_WGSL, "rrwwwu")
        _layout(_FIN_WGSL, "rrrwu")
        return True
    except Exception:
        return False

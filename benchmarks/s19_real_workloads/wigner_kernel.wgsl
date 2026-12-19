// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// Wigner-function kernel for W4. Copied from the NumFast QuTiP Wigner demo
// (develop/qutip-wigner-demo/docs/lib/shaders.js, COMPUTE) with the binding
// order unchanged; w4_wigner.py reorders the bindings to the NumFast kernel
// contract (inputs, output, uniform) and asserts the arithmetic is untouched.
//
// One invocation computes the full Wigner function of an M-dimensional
// density matrix on an nx*ny grid: each grid point runs a Clenshaw recurrence
// over the M x M matrix, so the work is nx*ny*M*M.

struct Params {
  M: u32,
  nx: u32,
  ny: u32,
  _pad: u32,
  x0: f32,
  dx: f32,
  y0: f32,
  dy: f32,
  g: f32,
  pref: f32,
  _pad2: f32,
  _pad3: f32,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> rhoRe: array<f32>;
@group(0) @binding(2) var<storage, read> rhoIm: array<f32>;
@group(0) @binding(3) var<storage, read> tabA: array<f32>;
@group(0) @binding(4) var<storage, read> tabB: array<f32>;
@group(0) @binding(5) var<storage, read> tabS: array<f32>;
@group(0) @binding(6) var<storage, read_write> outW: array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= P.nx || gid.y >= P.ny) { return; }
  let M = P.M;
  let x = P.x0 + f32(gid.x) * P.dx;
  let y = P.y0 + f32(gid.y) * P.dy;
  let a2r = P.g * x;
  let a2i = P.g * y;
  let B = a2r * a2r + a2i * a2i;

  var w0r = 2.0 * rhoRe[M - 1u];
  var w0i = 2.0 * rhoIm[M - 1u];

  var L: u32 = M - 2u;
  loop {
    let len = M - L;
    let scale = select(2.0, 1.0, L == 0u);

    var y0r: f32;
    var y0i: f32;
    var y1r: f32 = 0.0;
    var y1i: f32 = 0.0;

    if (len == 1u) {
      y0r = scale * rhoRe[L];
      y0i = scale * rhoIm[L];
    } else if (len == 2u) {
      y0r = scale * rhoRe[L];
      y0i = scale * rhoIm[L];
      let j = M + 1u + L;
      y1r = scale * rhoRe[j];
      y1i = scale * rhoIm[j];
    } else {
      var j = len - 2u;
      y0r = scale * rhoRe[j * M + j + L];
      y0i = scale * rhoIm[j * M + j + L];
      j = len - 1u;
      y1r = scale * rhoRe[j * M + j + L];
      y1i = scale * rhoIm[j * M + j + L];

      var k = len;
      for (var i: u32 = 3u; i <= len; i = i + 1u) {
        k = k - 1u;
        let ta = tabA[L * M + k];
        let tb = tabB[L * M + k];
        let t = (f32(L) + 2.0 * f32(k) - 1.0 - B) * tb;
        let jj = len - i;
        let cr = scale * rhoRe[jj * M + jj + L];
        let ci = scale * rhoIm[jj * M + jj + L];
        let n0r = cr - y1r * ta;
        let n0i = ci - y1i * ta;
        let n1r = y0r - y1r * t;
        let n1i = y0i - y1i * t;
        y0r = n0r;
        y0i = n0i;
        y1r = n1r;
        y1i = n1i;
      }
    }

    let s = tabS[L];
    let tf = (f32(L) + 1.0 - B) * s;
    y0r = y0r - y1r * tf;
    y0i = y0i - y1i * tf;

    let p0r = w0r;
    let p0i = w0i;
    w0r = y0r + (p0r * a2r - p0i * a2i) * s;
    w0i = y0i + (p0r * a2i + p0i * a2r) * s;

    if (L == 0u) { break; }
    L = L - 1u;
  }

  outW[gid.y * P.nx + gid.x] = w0r * exp(-B * 0.5) * P.pref;
}

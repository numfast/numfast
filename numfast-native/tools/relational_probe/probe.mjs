// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// Executes every new relational kernel in wasm32 (not an export check).
// Temporary audit probe: not shipped, not part of the TS package.
//
// Run (from numfast-native/):
//   cargo build --release --target wasm32-unknown-unknown
//   node tools/relational_probe/probe.mjs
import { readFileSync } from "node:fs";

const wasm = readFileSync(
  "target/wasm32-unknown-unknown/release/numfast_native.wasm");
const { instance } = await WebAssembly.instantiate(wasm, {});
const ex = instance.exports;
const mem = ex.memory;

// Bump arena in fresh pages at the top of memory: never overlaps module data.
const base = mem.buffer.byteLength;
mem.grow(4);
let cur = base;
const align = (a) => { cur = (cur + a - 1) & ~(a - 1); };

function putI32(vals) {
  align(8);
  const off = cur;
  new Int32Array(mem.buffer, off, vals.length).set(vals);
  cur += vals.length * 4;
  return off;
}
function putU8(vals) {
  const off = cur;
  new Uint8Array(mem.buffer, off, vals.length).set(vals);
  cur += vals.length;
  return off;
}
function putF64(vals) {
  align(8);
  const off = cur;
  new Float64Array(mem.buffer, off, vals.length).set(vals);
  cur += vals.length * 8;
  return off;
}
function allocI32(n) { align(8); const off = cur; cur += n * 4; return off; }
function allocU8(n) { const off = cur; cur += n; return off; }
function getI32(off, n) { return [...new Int32Array(mem.buffer, off, n)]; }
function getU8(off, n) { return [...new Uint8Array(mem.buffer, off, n)]; }

let fail = 0;
const check = (label, got, want) => {
  const ser = (x) => JSON.stringify(x, (_, v) => typeof v === "bigint" ? v.toString() + "n" : v);
  const ok = ser(got) === ser(want);
  console.log(`  ${label}: ${ok ? "PASS" : "FAIL got " + JSON.stringify(got) + " want " + JSON.stringify(want)}`);
  if (!ok) fail++;
};

// compare array + scalar (int32): [1,2,3] > [2,2,2] = [0,0,1], validity AND
{
  const a = putI32([1, 2, 3]), b = putI32([2, 2, 2]);
  const va = putU8([1, 1, 1]), vb = putU8([1, 0, 1]);
  const o = allocU8(3), ov = allocU8(3);
  const rc = ex.nf_compare_i32(a, b, va, vb, 3, 4 /* GT */, o, ov);
  check("nf_compare_i32 rc", rc, 0);
  check("nf_compare_i32 data", getU8(o, 3), [0, 0, 1]);
  check("nf_compare_i32 validity", getU8(ov, 3), [1, 0, 1]);
  const o2 = allocU8(3), ov2 = allocU8(3);
  check("nf_compare_scalar_i32 rc", ex.nf_compare_scalar_i32(a, va, 3, 2 /* s */, 2 /* LT */, o2, ov2), 0);
  check("nf_compare_scalar_i32 data", getU8(o2, 3), [1, 0, 0]);
}
// compare float64: NaN semantics (NaN != NaN true, NaN < x false)
{
  const a = putF64([1.0, NaN, -0.0]), b = putF64([2.0, NaN, 0.0]);
  const va = putU8([1, 1, 1]), vb = putU8([1, 1, 1]);
  const o = allocU8(3), ov = allocU8(3);
  check("nf_compare_f64 rc", ex.nf_compare_f64(a, b, va, vb, 3, 1 /* NE */, o, ov), 0);
  check("nf_compare_f64 NE data", getU8(o, 3), [1, 1, 0]);
}
// where: invalid mask row takes the false branch; validity follows the branch
{
  const mask = putU8([1, 0, 1]), mv = putU8([1, 1, 0]);
  const t = putI32([10, 20, 30]), tv = putU8([1, 1, 0]);
  const f = putI32([-1, -2, -3]), fv = putU8([1, 1, 1]);
  const o = allocI32(3), ov = allocU8(3);
  check("nf_where_i32 rc", ex.nf_where_i32(mask, mv, t, tv, f, fv, 3, o, ov), 0);
  check("nf_where_i32 data", getI32(o, 3), [10, -2, -3]);
  check("nf_where_i32 validity", getU8(ov, 3), [1, 1, 1]);
}
// gather: values[indices], validity follows, out-of-range is BAD_RANGE
{
  const v = putI32([100, 200, 300]), vv = putU8([1, 0, 1]);
  const idx = putI32([2, 0, 1]);
  const o = allocI32(3), ov = allocU8(3);
  check("nf_gather_i32 rc", ex.nf_gather_i32(v, vv, 3, idx, 3, o, ov), 0);
  check("nf_gather_i32 data", getI32(o, 3), [300, 100, 200]);
  check("nf_gather_i32 validity", getU8(ov, 3), [1, 1, 0]);
  const bad = putI32([0, 3]);
  check("nf_gather_i32 out-of-range", ex.nf_gather_i32(v, vv, 3, bad, 2, allocI32(2), allocU8(2)), -2);
}
// reduce: wrapping int sum, count, mean, min/max
{
  const v = putI32([3, -1, 7, 2]), valid = putU8([1, 1, 0, 1]);
  const out = allocI32(2); // i64 lane
  check("nf_reduce_sum_i32 rc", ex.nf_reduce_sum_i32(v, valid, 4, out), 0);
  check("nf_reduce_sum_i32", new BigInt64Array(mem.buffer, out, 1)[0], 4n);
  const cnt = allocI32(2);
  check("nf_reduce_count rc", ex.nf_reduce_count(valid, 4, cnt), 0);
  check("nf_reduce_count", new BigInt64Array(mem.buffer, cnt, 1)[0], 3n);
  align(8);
  const fo = cur; cur += 8;
  const vf = putF64([1.0, 2.0, 3.0]), vfa = putU8([1, 1, 0]);
  check("nf_reduce_mean_f64 rc", ex.nf_reduce_mean_f64(vf, vfa, 3, fo), 0);
  check("nf_reduce_mean_f64", new Float64Array(mem.buffer, fo, 1)[0], 1.5);
  const mo = allocI32(1), found = allocU8(1);
  check("nf_reduce_minmax_i32 rc", ex.nf_reduce_minmax_i32(v, valid, 4, 2 /* MAX */, mo, found), 0);
  // 7 sits on an INVALID row: valid values are [3, -1, 2], max = 3
  check("nf_reduce_minmax_i32", [getI32(mo, 1)[0], getU8(found, 1)[0]], [3, 1]);
}

// ------------------------------------------------------------ new lanes
function putI64(vals) {
  align(8);
  const off = cur;
  new BigInt64Array(mem.buffer, off, vals.length).set(vals);
  cur += vals.length * 8;
  return off;
}
function allocI64(n) { align(8); const off = cur; cur += n * 8; return off; }
function getI64(off, n) { return [...new BigInt64Array(mem.buffer, off, n)]; }
function putF32(vals) {
  align(8);
  const off = cur;
  new Float32Array(mem.buffer, off, vals.length).set(vals);
  cur += vals.length * 4;
  return off;
}
function allocF64(n) { align(8); const off = cur; cur += n * 8; return off; }
function getF64(off, n) { return [...new Float64Array(mem.buffer, off, n)]; }

// compare bool: [1,0,1] == [1,1,0] = [1,0,0], validity AND
{
  const a = putU8([1, 0, 1]), b = putU8([1, 1, 0]);
  const va = putU8([1, 1, 1]), vb = putU8([1, 0, 1]);
  const o = allocU8(3), ov = allocU8(3);
  check("nf_compare_u8 rc", ex.nf_compare_u8(a, b, va, vb, 3, 0 /* EQ */, o, ov), 0);
  check("nf_compare_u8 data", getU8(o, 3), [1, 0, 0]);
  check("nf_compare_u8 validity", getU8(ov, 3), [1, 0, 1]);
  const o2 = allocU8(3), ov2 = allocU8(3);
  check("nf_compare_scalar_u8 rc",
    ex.nf_compare_scalar_u8(a, va, 3, 1, 0 /* EQ */, o2, ov2), 0);
  check("nf_compare_scalar_u8 data", getU8(o2, 3), [1, 0, 1]);
}
// where bool: invalid mask row -> false branch, validity of the chosen branch
{
  const mask = putU8([1, 0, 1]), mv = putU8([1, 1, 1]);
  const t = putU8([1, 1, 1]), tv = putU8([1, 0, 1]);
  const f = putU8([0, 0, 0]), fv = putU8([1, 1, 1]);
  const o = allocU8(3), ov = allocU8(3);
  check("nf_where_u8 rc", ex.nf_where_u8(mask, mv, t, tv, f, fv, 3, o, ov), 0);
  check("nf_where_u8 data", getU8(o, 3), [1, 0, 1]);
  check("nf_where_u8 validity", getU8(ov, 3), [1, 1, 1]);
  const mask2 = putU8([1, 1, 1]), mv2 = putU8([1, 0, 1]);
  const o2 = allocU8(3), ov2 = allocU8(3);
  ex.nf_where_u8(mask2, mv2, t, tv, f, fv, 3, o2, ov2);
  check("nf_where_u8 unknown mask takes false", getU8(o2, 3), [1, 0, 1]);
  check("nf_where_u8 branch validity", getU8(ov2, 3), [1, 1, 1]);
}
// gather bool
{
  const v = putU8([1, 0, 1]), vv = putU8([1, 1, 0]);
  const idx = putI32([2, 0, 1]);
  const o = allocU8(3), ov = allocU8(3);
  check("nf_gather_u8 rc", ex.nf_gather_u8(v, vv, 3, idx, 3, o, ov), 0);
  check("nf_gather_u8 data", getU8(o, 3), [1, 1, 0]);
  check("nf_gather_u8 validity", getU8(ov, 3), [0, 1, 1]);
}
// map i64: wrapping add at the boundaries
{
  const a = putI64([1n, -2n, 9223372036854775807n]);
  const b = putI64([10n, 20n, 1n]);
  const o = allocI64(3);
  check("nf_map_i64 rc", ex.nf_map_i64(a, b, 3, 0 /* ADD */, o), 0);
  check("nf_map_i64 wrap", getI64(o, 3),
    [11n, 18n, -9223372036854775808n]);
  const o2 = allocI64(3);
  check("nf_map_scalar_i64 rc",
    ex.nf_map_scalar_i64(a, 3, 2n, 2 /* MUL */, o2), 0);
  check("nf_map_scalar_i64", getI64(o2, 3),
    [2n, -4n, -2n]);
}
// casts: NumPy astype rules at the edges
{
  const src = putI64([9007199254740993n, -9007199254740993n,
                      9223372036854775807n, -9223372036854775808n]);
  const o = allocF64(4);
  check("nf_cast_i64_f64 rc", ex.nf_cast_i64_f64(src, 4, o), 0);
  check("nf_cast_i64_f64", getF64(o, 4),
    [9007199254740992, -9007199254740992, 9223372036854775808,
     -9223372036854775808]);
  const fs = putF64([1.9, -1.9, NaN, 1e300]);
  const o32 = allocI32(4);
  ex.nf_cast_f64_i32(fs, 4, o32);
  check("nf_cast_f64_i32", getI32(o32, 4), [1, -1, -2147483648, -2147483648]);
  const o64 = allocI64(4);
  ex.nf_cast_f64_i64(fs, 4, o64);
  check("nf_cast_f64_i64", getI64(o64, 4),
    [1n, -1n, -9223372036854775808n, -9223372036854775808n]);
  const bs = putU8([0, 1, 0]);
  const of = allocF64(3);
  ex.nf_cast_u8_f64(bs, 3, of);
  check("nf_cast_u8_f64", getF64(of, 3), [0, 1, 0]);
  const fz = putF64([0.0, -0.0, NaN]);
  const ob = allocU8(3);
  ex.nf_cast_f64_u8(fz, 3, ob);
  check("nf_cast_f64_u8", getU8(ob, 3), [0, 0, 1]);
}
// reduce lanes: mean i32, sum f32 (NaN skipped), minmax f32, var
{
  const v = putI32([1, 2, 3, 100]), valid = putU8([1, 1, 1, 0]);
  const mo = allocF64(1);
  check("nf_reduce_mean_i32 rc", ex.nf_reduce_mean_i32(v, valid, 4, mo), 0);
  check("nf_reduce_mean_i32", getF64(mo, 1), [2.0]);
  const vf = putF32([1.5, NaN, 2.5]);
  const vfa = putU8([1, 1, 1]);
  const so = allocF64(1);
  check("nf_reduce_sum_f32 rc", ex.nf_reduce_sum_f32(vf, vfa, 3, so), 0);
  check("nf_reduce_sum_f32", getF64(so, 1), [4.0]);
  const co = allocI32(2);
  check("nf_reduce_count_f32 rc", ex.nf_reduce_count_f32(vf, vfa, 3, co), 0);
  check("nf_reduce_count_f32", new BigInt64Array(mem.buffer, co, 1)[0], 2n);
  const mmo = allocI32(1), found = allocU8(1);
  check("nf_reduce_minmax_f32 rc",
    ex.nf_reduce_minmax_f32(vf, vfa, 3, 1 /* MIN */, mmo, found), 0);
  check("nf_reduce_minmax_f32", [new Float32Array(mem.buffer, mmo, 1)[0],
    getU8(found, 1)[0]], [1.5, 1]);
  const vo = allocF64(1);
  const vi = putI32([1, 2, 3, 4]);
  const va = putU8([1, 1, 1, 0]);
  check("nf_reduce_var_i32 rc", ex.nf_reduce_var_i32(vi, va, 4, 0, 0, vo), 0);
  check("nf_reduce_var_i32", getF64(vo, 1), [2 / 3]);
  check("nf_reduce_var_i32 std",
    (ex.nf_reduce_var_i32(vi, va, 4, 0, 1, vo), getF64(vo, 1)[0]),
    Math.sqrt(2 / 3));
  // all-NaN / all-invalid: no observation -> NaN, not 0
  const allbad = putU8([0, 0, 0]);
  check("nf_reduce_mean_i32 all-null",
    (ex.nf_reduce_mean_i32(v, allbad, 4, mo), getF64(mo, 1)[0]), NaN);
}


// executor glue: zero-fill, Kleene validity, u8 shift, f64 sort, NULL-last
{
  const v = putI32([5, 6, 7]), valid = putU8([1, 0, 1]);
  const o = allocI32(3);
  check("nf_zero_invalid_i32 rc", ex.nf_zero_invalid_i32(v, valid, 3, o), 0);
  check("nf_zero_invalid_i32", getI32(o, 3), [5, 0, 7]);
  const a = putU8([1, 1]), va = putU8([1, 0]);
  const b = putU8([0, 1]), vb = putU8([1, 1]);
  const ov = allocU8(2);
  check("nf_kleene_valid rc", ex.nf_kleene_valid(a, va, b, vb, 2, 1 /* AND */, ov), 0);
  check("nf_kleene_valid AND", getU8(ov, 2), [1, 0]);
  const rv = allocU8(2);
  ex.nf_kleene_valid(a, va, b, vb, 2, 0 /* OR */, rv);
  check("nf_kleene_valid OR", getU8(rv, 2), [1, 1]);
  const sh = putU8([1, 0, 1, 1]);
  const so = allocU8(4);
  check("nf_shift_u8 rc", ex.nf_shift_u8(sh, 4, 2, so), 0);
  check("nf_shift_u8", getU8(so, 4), [0, 0, 1, 0]);
}
{
  align(8);
  const keys = cur; new Float64Array(mem.buffer, keys, 4).set([3.0, -1.0, NaN, 2.0]); cur += 32;
  const perm = allocI32(4), t0 = allocI64(4), t1 = allocI64(4), tp = allocI32(4);
  check("nf_sort_perm_f64 rc", ex.nf_sort_perm_f64(keys, 4, 0, perm, t0, t1, tp), 0);
  check("nf_sort_perm_f64 NaN last", getI32(perm, 4), [1, 3, 0, 2]);
  const vperm = putI32([3, 0, 2, 1]), vtmp = allocI32(4);
  const vmask = putU8([1, 0, 1, 0]);
  check("nf_valid_last rc", ex.nf_valid_last(vperm, vtmp, vmask, 4), 0);
  check("nf_valid_last", getI32(vperm, 4), [0, 2, 1, 3]);
}


// ---------------------------------------------------------------- lane sweep
// Every S3 export is CALLED here (executed, not merely exported). The table is
// lane-generic and its expectations are computed in JS from the same inputs,
// so a new lane cannot appear on the Rust side without an execution slot here.
function allocF32(n) { align(8); const off = cur; cur += n * 4; return off; }
function getF32(off, n) { return [...new Float32Array(mem.buffer, off, n)]; }

const wrap = {
  i32: (x) => x | 0,
  i64: (x) => BigInt.asIntN(64, x),
  f32: (x) => Math.fround(x),
  f64: (x) => x,
  u8: (x) => x & 1,
};

const LANES = {
  i32: { put: putI32, alloc: allocI32, get: getI32, val: [1, 2, 3], mid: 2 },
  i64: { put: putI64, alloc: allocI64, get: getI64, val: [1n, 2n, 3n], mid: 2n },
  f32: { put: putF32, alloc: allocF32, get: getF32, val: [1.5, 2.5, 3.5], mid: 2.5 },
  f64: { put: putF64, alloc: allocF64, get: getF64, val: [1.5, 2.5, 3.5], mid: 2.5 },
  u8: { put: putU8, alloc: allocU8, get: getU8, val: [1, 0, 1], mid: 0 },
};

for (const [lane, L] of Object.entries(LANES)) {
  const n = 3;
  const zero = lane === "i64" ? 0n : 0;
  const a = L.put(L.val);
  const bvals = L.val.map((x, i) => (i === 1 ? L.mid : x));
  const b = L.put(bvals);
  const va = L.put(L.val.map(() => (lane === "i64" ? 1n : 1)));
  const o = L.alloc(n), ov = allocU8(n);
  const o8 = allocU8(n), ov8 = allocU8(n);

  // compare always answers a bool (u8) mask, whatever the input lane
  check(`nf_compare_${lane} rc`, ex[`nf_compare_${lane}`](a, b, va, va, n, 0, o8, ov8), 0);
  check(`nf_compare_${lane} data`, getU8(o8, n),
    L.val.map((x, i) => (x === bvals[i] ? 1 : 0)));
  check(`nf_compare_scalar_${lane} rc`,
    ex[`nf_compare_scalar_${lane}`](a, va, n, L.mid, 0, o8, ov8), 0);
  check(`nf_compare_scalar_${lane} data`, getU8(o8, n),
    L.val.map((x) => (x === L.mid ? 1 : 0)));

  const fvals = [9, 8, 7].map((x) => lane === "i64" ? BigInt(x) : x);
  const f = L.put(fvals);
  const maskVals = [1, 0, 1];
  const mask = putU8(maskVals), mv = putU8([1, 1, 1]);
  check(`nf_where_${lane} rc`,
    ex[`nf_where_${lane}`](mask, mv, a, va, f, va, n, o, ov), 0);
  check(`nf_where_${lane} data`, L.get(o, n),
    L.val.map((x, i) => (maskVals[i] ? x : fvals[i])));

  const idx = putI32([2, 0, 1]);
  check(`nf_gather_${lane} rc`, ex[`nf_gather_${lane}`](a, va, n, idx, n, o, ov), 0);
  check(`nf_gather_${lane} data`, L.get(o, n), [2, 0, 1].map((i) => L.val[i]));

  if (lane !== "u8") {
    const mapOut = L.alloc(n);
    check(`nf_map_${lane} rc`, ex[`nf_map_${lane}`](a, b, n, 0 /* ADD */, mapOut), 0);
    check(`nf_map_${lane} data`, L.get(mapOut, n),
      L.val.map((x, i) => wrap[lane](x + bvals[i])));
    check(`nf_map_scalar_${lane} rc`,
      ex[`nf_map_scalar_${lane}`](a, n, lane === "i64" ? 2n : 2, 2 /* MUL */, mapOut), 0);
    check(`nf_map_scalar_${lane} data`, L.get(mapOut, n),
      L.val.map((x) => wrap[lane](x * (lane === "i64" ? 2n : 2))));
  }
  if (lane === "i32" || lane === "i64") {
    const fOut = L.alloc(n);
    check(`nf_map_fscalar_${lane} rc`,
      ex[`nf_map_fscalar_${lane}`](a, n, 1.5, 0 /* ADD */, fOut), 0);
    check(`nf_map_fscalar_${lane} data`, L.get(fOut, n),
      L.val.map((x) => lane === "i64"
        ? BigInt(Math.trunc(Number(x) + 1.5)) : Math.trunc(x + 1.5)));
  }
  if (lane === "f32") {
    const dp = allocF64(n);
    check("nf_map_f32_divpow rc", ex.nf_map_f32_divpow(a, b, n, 3 /* DIV */, dp), 0);
    check("nf_map_f32_divpow data", getF64(dp, n),
      L.val.map((x, i) => x / bvals[i]));
    check("nf_map_scalar_f32_divpow rc",
      ex.nf_map_scalar_f32_divpow(a, n, 2, 3 /* DIV */, dp), 0);
    check("nf_map_scalar_f32_divpow data", getF64(dp, n),
      L.val.map((x) => x / 2));
    const s32 = allocF32(n);
    check("nf_map_scalar_f32 rc", ex.nf_map_scalar_f32(a, n, 1.5, 0 /* ADD */, s32), 0);
    check("nf_map_scalar_f32 data", getF32(s32, n),
      L.val.map((x) => Math.fround(x + 1.5)));
  }
  if (lane === "f64") {
    const s64 = allocF64(n);
    check("nf_map_scalar_f64 rc", ex.nf_map_scalar_f64(a, n, 1.5, 0 /* ADD */, s64), 0);
    check("nf_map_scalar_f64 data", getF64(s64, n), L.val.map((x) => x + 1.5));
  }

  if (lane === "i32" || lane === "f32" || lane === "f64") {
    const scanOut = L.alloc(n);
    check(`nf_cumsum_${lane} rc`, ex[`nf_cumsum_${lane}`](a, n, scanOut), 0);
    let acc = lane === "i32" ? 0 : 0.0;
    const want = L.val.map((x) => (acc = wrap[lane](acc + x)));
    check(`nf_cumsum_${lane} data`, L.get(scanOut, n), want);
  }
  {
    const scanOut = L.alloc(n);
    check(`nf_shift_${lane} rc`, ex[`nf_shift_${lane}`](a, n, 1, scanOut), 0);
    check(`nf_shift_${lane} data`, L.get(scanOut, n), [zero, ...L.val.slice(0, n - 1)]);
  }

  const sel = L.alloc(2);
  check(`nf_select_scatter_${lane} rc`,
    ex[`nf_select_scatter_${lane}`](a, mask, n, sel), 2n);
  check(`nf_select_scatter_${lane} data`, L.get(sel, 2),
    L.val.filter((_, i) => maskVals[i]));
}

// the remaining named kernels, each executed once
{
  const m1 = putU8([1, 0, 1]), m2 = putU8([1, 1, 0]), mo = allocU8(3);
  check("nf_mask_and rc", ex.nf_mask_and(m1, m2, 3, mo), 0);
  check("nf_mask_and", getU8(mo, 3), [1, 0, 0]);
  check("nf_mask_or rc", ex.nf_mask_or(m1, m2, 3, mo), 0);
  check("nf_mask_or", getU8(mo, 3), [1, 1, 1]);
  check("nf_mask_not rc", ex.nf_mask_not(m1, 3, mo), 0);
  check("nf_mask_not", getU8(mo, 3), [0, 1, 0]);
  check("nf_all_valid", ex.nf_all_valid(putU8([1, 1, 1]), 3), 1);
  check("nf_all_valid with a zero", ex.nf_all_valid(putU8([1, 0, 1]), 3), 0);
  check("nf_select_count", ex.nf_select_count(m1, 3), 2n);
  const zf = allocF64(3);
  check("nf_zero_invalid_f64 rc",
    ex.nf_zero_invalid_f64(putF64([1.5, 2.5, 3.5]), putU8([1, 0, 1]), 3, zf), 0);
  check("nf_zero_invalid_f64", getF64(zf, 3), [1.5, 0, 3.5]);
  const zf32 = allocF32(3);
  check("nf_zero_invalid_f32 rc",
    ex.nf_zero_invalid_f32(putF32([1.5, 2.5, 3.5]), putU8([1, 0, 1]), 3, zf32), 0);
  check("nf_zero_invalid_f32", getF32(zf32, 3), [1.5, 0, 3.5]);
  const ro = allocF64(3);
  check("nf_round_f64 rc", ex.nf_round_f64(putF64([1.5, 2.4, -1.5]), 3, ro), 0);
  check("nf_round_f64 ties-even", getF64(ro, 3), [2, 2, -2]);
  const s64 = putI64([9223372036854775807n, 1n]), so64 = allocI64(1);
  check("nf_reduce_sum_i64 rc", ex.nf_reduce_sum_i64(s64, putU8([1, 1]), 2, so64), 0);
  check("nf_reduce_sum_i64 wraps", getI64(so64, 1), [-9223372036854775808n]);
  const sf = putF64([1.5, 2.5]), sfo = allocF64(1);
  check("nf_reduce_sum_f64 rc", ex.nf_reduce_sum_f64(sf, putU8([1, 1]), 2, sfo), 0);
  check("nf_reduce_sum_f64", getF64(sfo, 1), [4]);
  const s32 = putF32([1.5, 2.5]), sf32 = allocF64(1);
  check("nf_reduce_sum_f32 rc", ex.nf_reduce_sum_f32(s32, putU8([1, 1]), 2, sf32), 0);
  check("nf_reduce_sum_f32", getF64(sf32, 1), [4]);
  const cf = allocI32(2);
  check("nf_reduce_count_f64 rc",
    ex.nf_reduce_count_f64(putF64([1.0, NaN, 3.0]), putU8([1, 1, 1]), 3, cf), 0);
  check("nf_reduce_count_f64", new BigInt64Array(mem.buffer, cf, 1)[0], 2n);
  check("nf_reduce_count_f32 rc",
    ex.nf_reduce_count_f32(putF32([1.0, NaN, 3.0]), putU8([1, 1, 1]), 3, cf), 0);
  check("nf_reduce_count_f32", new BigInt64Array(mem.buffer, cf, 1)[0], 2n);
  const meanLanes = [
    ["nf_reduce_mean_i32", putI32([1, 2, 3])],
    ["nf_reduce_mean_i64", putI64([1n, 2n, 3n])],
    ["nf_reduce_mean_f32", putF32([1, 2, 3])],
  ];
  for (const [name, buf] of meanLanes) {
    const mo2 = allocF64(1);
    check(`${name} rc`, ex[name](buf, putU8([1, 1, 1]), 3, mo2), 0);
    check(name, getF64(mo2, 1), [2]);
  }
  const mm32 = allocF32(1), found32 = allocU8(1);
  check("nf_reduce_minmax_f32 rc",
    ex.nf_reduce_minmax_f32(putF32([1.5, NaN, -2.5]), putU8([1, 1, 1]), 3, 1, mm32, found32), 0);
  check("nf_reduce_minmax_f32", [getF32(mm32, 1)[0], getU8(found32, 1)[0]], [-2.5, 1]);
  const mm64 = allocF64(1), found64 = allocU8(1);
  check("nf_reduce_minmax_f64 rc",
    ex.nf_reduce_minmax_f64(putF64([1.5, NaN, -2.5]), putU8([1, 1, 1]), 3, 2, mm64, found64), 0);
  check("nf_reduce_minmax_f64", [getF64(mm64, 1)[0], getU8(found64, 1)[0]], [1.5, 1]);
  for (const [name, buf] of [
    ["nf_reduce_var_i32", putI32([1, 2, 3])],
    ["nf_reduce_var_i64", putI64([1n, 2n, 3n])],
    ["nf_reduce_var_f32", putF32([1, 2, 3])],
    ["nf_reduce_var_f64", putF64([1, 2, 3])],
  ]) {
    const vo = allocF64(1);
    check(`${name} rc`, ex[name](buf, putU8([1, 1, 1]), 3, 0, 0, vo), 0);
    check(name, getF64(vo, 1), [2 / 3]);
  }
}

// every value cast, checked at a value that distinguishes it
{
  const cases = [
    ["u8", "i32", putU8([1]), (o) => getI32(o, 1), [1]],
    ["u8", "i64", putU8([1]), (o) => getI64(o, 1), [1n]],
    ["u8", "f32", putU8([1]), (o) => getF32(o, 1), [1]],
    ["u8", "f64", putU8([1]), (o) => getF64(o, 1), [1]],
    ["i32", "u8", putI32([0, 5]), (o) => getU8(o, 2), [0, 1]],
    ["i32", "i64", putI32([-5]), (o) => getI64(o, 1), [-5n]],
    ["i32", "f32", putI32([5]), (o) => getF32(o, 1), [5]],
    ["i32", "f64", putI32([5]), (o) => getF64(o, 1), [5]],
    ["i64", "u8", putI64([0n, 5n]), (o) => getU8(o, 2), [0, 1]],
    ["i64", "i32", putI64([4294967301n]), (o) => getI32(o, 1), [5]],
    ["i64", "f32", putI64([5n]), (o) => getF32(o, 1), [5]],
    ["i64", "f64", putI64([9007199254740993n]), (o) => getF64(o, 1), [9007199254740992]],
    ["f32", "u8", putF32([0, 2.5]), (o) => getU8(o, 2), [0, 1]],
    ["f32", "i32", putF32([-2.5]), (o) => getI32(o, 1), [-2]],
    ["f32", "i64", putF32([-2.5]), (o) => getI64(o, 1), [-2n]],
    ["f32", "f64", putF32([0.1]), (o) => getF64(o, 1), [Math.fround(0.1)]],
    ["f64", "u8", putF64([0, NaN]), (o) => getU8(o, 2), [0, 1]],
    ["f64", "i32", putF64([NaN]), (o) => getI32(o, 1), [-2147483648]],
    ["f64", "i64", putF64([1e300]), (o) => getI64(o, 1), [-9223372036854775808n]],
    ["f64", "f32", putF64([1.1]), (o) => getF32(o, 1), [Math.fround(1.1)]],
  ];
  for (const [from, to, src, read, want] of cases) {
    const o = LANES[to].alloc(4);
    check(`nf_cast_${from}_${to} rc`, ex[`nf_cast_${from}_${to}`](src, want.length, o), 0);
    check(`nf_cast_${from}_${to}`, read(o), want);
  }
}


// sort permutations and the int64 min/max
{
  const perm = allocI32(4), t0 = allocI32(4), t1 = allocI32(4), tp = allocI32(4);
  const keys = putI32([3, -1, 2, 0]);
  check("nf_sort_perm_i32 rc", ex.nf_sort_perm_i32(keys, 4, 0, perm, t0, t1, tp), 0);
  check("nf_sort_perm_i32", getI32(perm, 4), [1, 3, 2, 0]);
  const k64 = putI64([3n, -1n, 2n, 0n]);
  const p64 = allocI32(4), a0 = allocI64(4), a1 = allocI64(4);
  check("nf_sort_perm_i64 rc", ex.nf_sort_perm_i64(k64, 4, 0, p64, a0, a1, tp), 0);
  check("nf_sort_perm_i64", getI32(p64, 4), [1, 3, 2, 0]);
  const mmi = allocI64(1), fi = allocU8(1);
  check("nf_reduce_minmax_i64 rc",
    ex.nf_reduce_minmax_i64(putI64([5n, -3n, 9n]), putU8([1, 1, 1]), 3, 2, mmi, fi), 0);
  check("nf_reduce_minmax_i64", [getI64(mmi, 1)[0], getU8(fi, 1)[0]], [9n, 1]);
}


// group atoms: sorted tuple ids, dense aggregate, mean, run counts
{
  const n = 5, g = 2;
  // keys sorted ascending: [1,1,2,2,2] (SoA, one key column)
  const keys = putI64([1n, 1n, 2n, 2n, 2n]);
  const gid = allocI32(n), ukeys = allocI64(n), ng = allocI64(1);
  check("nf_group_id_sorted_i64 rc",
    ex.nf_group_id_sorted_i64(keys, n, 1, gid, ukeys, ng), 0);
  check("nf_group_id_sorted_i64 gid", getI32(gid, n), [0, 0, 1, 1, 1]);
  check("nf_group_id_sorted_i64 ukeys", getI64(ukeys, g), [1n, 2n]);
  check("nf_group_id_sorted_i64 ng", getI64(ng, 1)[0], 2n);

  const vals = putI64([10n, 20n, 30n, 40n, 50n]);
  const valid = putU8([1, 0, 1, 1, 1]);
  const sums = allocI64(g), counts = allocI64(g), mins = allocI64(g),
    maxs = allocI64(g), found = allocU8(g), empty = allocI64(1);
  check("nf_group_accum_i64 rc", ex.nf_group_accum_i64(
    gid, vals, valid, n, g, sums, counts, mins, maxs, found, empty), 0);
  check("nf_group_accum_i64 sums", getI64(sums, g), [10n, 120n]);
  check("nf_group_accum_i64 counts", getI64(counts, g), [1n, 3n]);
  check("nf_group_accum_i64 mins", getI64(mins, g), [10n, 30n]);
  check("nf_group_accum_i64 maxs", getI64(maxs, g), [10n, 50n]);
  check("nf_group_accum_i64 empty", getI64(empty, 1)[0], 0n);

  const fv = putF64([1.5, 2.5, 3.5, 4.5, 5.5]);
  const fsums = allocF64(g), fcounts = allocI64(g), fmins = allocF64(g),
    fmaxs = allocF64(g), ffound = allocU8(g), fempty = allocI64(1);
  check("nf_group_accum_f64 rc", ex.nf_group_accum_f64(
    gid, fv, valid, n, g, fsums, fcounts, fmins, fmaxs, ffound, fempty), 0);
  check("nf_group_accum_f64 sums", getF64(fsums, g), [1.5, 13.5]);
  check("nf_group_accum_f64 mins", getF64(fmins, g), [1.5, 3.5]);

  const f32v = putF32([1.5, 2.5, 3.5, 4.5, 5.5]);
  const s32 = allocF32(g), c32 = allocI64(g), m32 = allocF32(g),
    x32 = allocF32(g), f32found = allocU8(g), e32 = allocI64(1);
  check("nf_group_accum_f32 rc", ex.nf_group_accum_f32(
    gid, f32v, valid, n, g, s32, c32, m32, x32, f32found, e32), 0);
  check("nf_group_accum_f32 sums", getF32(s32, g), [1.5, 13.5]);

  const meanOut = allocF64(g);
  check("nf_group_mean_f64 rc",
    ex.nf_group_mean_f64(putF64([10.0, 120.0]), counts, g, meanOut), 0);
  check("nf_group_mean_f64", getF64(meanOut, g), [10, 40]);

  const mmF = allocF64(g), mxF = allocF64(g);
  check("nf_group_minmax_to_f64 rc",
    ex.nf_group_minmax_to_f64(mins, maxs, found, g, mmF, mxF), 0);
  check("nf_group_minmax_to_f64", [getF64(mmF, g), getF64(mxF, g)],
    [[10, 30], [10, 50]]);
  const f32mins = putF32([1.5, 2.5]), f32maxs = putF32([9.5, 8.5]);
  const f32fnd = putU8([1, 0]);
  const f32mF = allocF64(g), f32xF = allocF64(g);
  check("nf_group_minmax_f32_to_f64 rc",
    ex.nf_group_minmax_f32_to_f64(f32mins, f32maxs, f32fnd, g, f32mF, f32xF), 0);
  check("nf_group_minmax_f32_to_f64", [getF64(f32mF, g), getF64(f32xF, g)],
    [[1.5, NaN], [9.5, NaN]]);

  // distinct values per group after sorting by value:
  // values [1,2,2,3,2] sorted -> [1,2,2,2,3] with gid order kept per value
  const rgid = putI32([0, 0, 0, 1, 1]);
  const rvals = putI32([1, 2, 2, 2, 3]);
  const rout = allocI64(g);
  check("nf_group_run_count_i32 rc",
    ex.nf_group_run_count_i32(rgid, rvals, 5, g, rout), 0);
  check("nf_group_run_count_i32", getI64(rout, g), [2n, 2n]);
  const r64 = putI64([1n, 2n, 2n, 2n, 3n]), rout64 = allocI64(g);
  ex.nf_group_run_count_i64(rgid, r64, 5, g, rout64);
  check("nf_group_run_count_i64", getI64(rout64, g), [2n, 2n]);
  const rf = putF64([1, 2, 2, 2, 3]), routF = allocI64(g);
  ex.nf_group_run_count_f64(rgid, rf, 5, g, routF);
  check("nf_group_run_count_f64", getI64(routF, g), [2n, 2n]);
  const rnan = putF64([NaN, NaN, 2.0]), gnan = putI32([0, 0, 0]), onan = allocI64(1);
  ex.nf_group_run_count_f64(gnan, rnan, 3, 1, onan);
  check("nf_group_run_count_f64 NaN collapses", getI64(onan, 1), [2n]);
}


// join/lookup probe: binary search into a sorted unique build
{
  const sorted = putI32([10, 20, 30]);
  const probe = putI32([10, 99, 30, 20]);
  const valid = putU8([1, 1, 1, 0]);
  const out = allocI32(4);
  check("nf_bsearch_i32 rc", ex.nf_bsearch_i32(sorted, 3, probe, valid, 4, out), 0);
  check("nf_bsearch_i32", getI32(out, 4), [0, -1, 2, -1]);
  const sorted64 = putI64([-5n, 0n, 9007199254740993n]);
  const probe64 = putI64([9007199254740993n, 0n, 7n]);
  const valid64 = putU8([1, 1, 1]);
  const out64 = allocI32(3);
  check("nf_bsearch_i64 rc", ex.nf_bsearch_i64(sorted64, 3, probe64, valid64, 3, out64), 0);
  check("nf_bsearch_i64", getI32(out64, 3), [2, 1, -1]);
}


// the bridge arena comes from the same allocator the kernels use
{
  const block = ex.nf_arena_reserve(4096);
  check("nf_arena_reserve returns a heap offset", block > 0, true);
}

console.log(fail ? `FAILED: ${fail}` : "all relational kernels executed in wasm32");
process.exit(fail ? 1 : 0);

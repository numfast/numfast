// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
// Shared NFIX conformance runner: replays the Python-generated fixtures
// through the PUBLIC relational API and compares against the stored oracle
// outputs. Used from the workspace test and, verbatim, from the packed npm
// install, so nothing here may import a workspace path.
//
//   node conformance.mjs <fixtures-dir>      (standalone, imports @numfast/core)
//
// Integer results are exact, validity and dtype exact, floats by ULP plus a
// relative tolerance (the documented sum/mean compensation limit).
import { readNFix } from "./nfix-reader.mjs";

const _F64 = new DataView(new ArrayBuffer(8));
const _F32 = new DataView(new ArrayBuffer(4));

function ordered64(v) {
  _F64.setFloat64(0, v);
  const b = _F64.getBigUint64(0);
  return (b >> 63n) ? (~b & 0xffffffffffffffffn) : b | 0x8000000000000000n;
}
function ordered32(v) {
  _F32.setFloat32(0, v);
  const b = _F32.getUint32(0);
  return (b >> 31) ? (~b >>> 0) : (b | 0x80000000) >>> 0;
}
function ulpDistance(a, b, dtype) {
  if (dtype === "float32") {
    const x = ordered32(a), y = ordered32(b);
    return x > y ? x - y : y - x;
  }
  const x = ordered64(a), y = ordered64(b);
  return x > y ? x - y : y - x;
}

function floatEq(a, b, dtype, tolUlp) {
  if (Number.isNaN(a) && Number.isNaN(b)) return true;
  if (a === b) {
    // signed zero is a real value distinction (mod/sort carry it)
    return a !== 0 || Object.is(a, b);
  }
  if (!Number.isFinite(a) || !Number.isFinite(b)) return false;
  const scale = Math.max(Math.abs(a), Math.abs(b));
  if (ulpDistance(a, b, dtype) <= BigInt(tolUlp)) return true;
  return Math.abs(a - b) <= 1e-12 * scale;
}

const TYPED = {
  int32: (v) => Int32Array.from(v),
  int64: (v) => BigInt64Array.from(v),
  float32: (v) => Float32Array.from(v),
  float64: (v) => Float64Array.from(v),
  bool: (v) => Uint8Array.from(v),
  text: (v) => Int32Array.from(v),
  timestamp: (v) => BigInt64Array.from(v),
};

function toSeries(nf, col) {
  return new nf.Series(col.name, col.dtype, TYPED[col.dtype](col.values), {
    validity: col.validity === null ? null : Uint8Array.from(col.validity),
    dictionary: col.dictionary,
  });
}

function toTable(nf, cols) {
  const out = {};
  for (const c of cols) out[c.name] = toSeries(nf, c);
  return new nf.Table(out);
}

function validityOf(series) {
  const n = series.length;
  const out = new Array(n);
  for (let i = 0; i < n; i++) out[i] = series.validity === null ? 1 : series.validity[i];
  return out;
}

/** JSON params -> runtime scalar: {"i64": "..."} is an exact bigint. */
function param(v) {
  if (v !== null && typeof v === "object" && "i64" in v) return BigInt(v.i64);
  return v;
}

function cmpExpr(app, op, left, right) {
  const e = app.c(left);
  switch (op) {
    case "==": return e.eq(right);
    case "!=": return e.ne(right);
    case "<": return e.lt(right);
    case "<=": return e.le(right);
    case ">": return e.gt(right);
    default: return e.ge(right);
  }
}

function mapExpr(app, fn, left, right) {
  const e = app.c(left);
  switch (fn) {
    case "add": return e.add(right);
    case "sub": return e.sub(right);
    case "mul": return e.mul(right);
    case "div": return e.truediv(right);
    case "pow": return e.pow(right);
    default: return e.mod(right);
  }
}

/**
 * The row-space pre-op some golden records pin (is_null after a row change):
 * the SAME public verbs a user would chain, never a private shortcut.
 */
function applyPre(app, q, pre) {
  if (!pre) return q;
  switch (pre.op) {
    case "sort":
      return q.sort(pre.keys ?? [pre.key], { desc: pre.desc ?? false });
    case "filter":
      return q.filter(cmpExpr(app, pre.predicate.op, pre.predicate.source,
        param(pre.predicate.value)));
    case "slice":
      return q.limit(pre.limit, pre.offset ?? 0);
    default:
      throw new Error(`conformance: unknown pre-op '${pre.op}'`);
  }
}

async function runOp(nf, app, rec) {
  const p = rec.params;
  if (rec.op === "join" || rec.op === "lookup") {
    const cols = rec.inputs.map((c) => toSeries(nf, c));
    return rec.op === "join"
      ? nf.join(cols[0], cols[1], cols[2], cols[3], { how: p.how ?? "inner" })
      : nf.lookup(cols[0], cols[1]);
  }
  const q = app.query(toTable(nf, rec.inputs));
  switch (rec.op) {
    case "identity":
      return q.toTable();
    case "map_scalar":
      return q.derive(p.out, mapExpr(app, p.fn, p.source, param(p.value))).toTable();
    case "map_array":
      return q.derive(p.out, mapExpr(app, p.fn, p.left, app.c(p.right))).toTable();
    case "cast":
      return q.derive(p.out, app.c(p.source).cast(p.dtype)).toTable();
    case "compare_scalar":
      return q.derive(p.out, cmpExpr(app, p.op, p.source, param(p.value))).toTable();
    case "compare_array":
      return q.derive(p.out, cmpExpr(app, p.op, p.left, app.c(p.right))).toTable();
    case "mask": {
      const a = app.c(p.left);
      const e = p.op === "not" ? a.not_()
        : p.op === "and" ? a.and_(app.c(p.right)) : a.or_(app.c(p.right));
      return q.derive(p.out, e).toTable();
    }
    case "where":
      return q.derive(p.out,
        app.c(p.then).where(app.c(p.mask), app.c(p.else))).toTable();
    case "filter":
      return q.filter(cmpExpr(app, p.predicate.op, p.predicate.source,
        param(p.predicate.value))).toTable();
    case "gather": {
      // No public take verb: replay the driver IR directly (the same level
      // the Python parity test uses with ir_gather), through the executor.
      const dictionaries = new Map();
      const nodes = [];
      for (const c of rec.inputs) {
        nodes.push(nf.ir.irSeries(c.name, TYPED[c.dtype](c.values), c.dtype,
          c.validity === null ? null : Uint8Array.from(c.validity)));
        if (c.dtype === "text") dictionaries.set(c.name, c.dictionary);
      }
      const outputs = {};
      for (const o of rec.outputs) {
        nodes.push(nf.ir.irGather(o.name, o.name, p.indices));
        outputs[o.name] = { node: o.name, dtype: o.dtype };
      }
      const bufs = await app.executor.execute(nodes, outputs, { dictionaries });
      return new nf.Table(bufs);
    }
    case "sort": {
      if (p.replay === "ir") {
        // Per-key direction is an IR contract the v0 facade does not expose
        // (one desc flag): replay irSort directly, like the Python test.
        const nodes = rec.inputs.map((c) => nf.ir.irSeries(c.name,
          TYPED[c.dtype](c.values), c.dtype,
          c.validity === null ? null : Uint8Array.from(c.validity)));
        nodes.push(nf.ir.irSort("__perm", p.keys ?? [p.key], p.desc ?? false));
        for (const o of rec.outputs) {
          nodes.push(nf.ir.irGather(o.name, o.name, "__perm"));
        }
        const outputs = {};
        for (const o of rec.outputs) outputs[o.name] = { node: o.name, dtype: o.dtype };
        const bufs = await app.executor.execute(nodes, outputs, {});
        return new nf.Table(bufs);
      }
      return q.sort(p.keys ?? [p.key], { desc: p.desc ?? false }).toTable();
    }
    case "cumsum":
      return q.derive(p.out, app.c(p.source).cumsum()).toTable();
    case "shift":
      return q.derive(p.out, app.c(p.source).shift(p.periods)).toTable();
    case "slice":
      return q.limit(p.limit, p.offset ?? 0).toTable();
    case "rolling":
      return q.derive(p.out, app.c(p.source)
        .rolling(p.agg, p.window, p.min_periods)).toTable();
    case "text": {
      // S14 Block 8: the text expression runs in the CURRENT row space.
      const qq = applyPre(app, q, p.pre);
      const e = app.c(p.source);
      const ex = p.fn === "length" ? e.strLen()
        : p.fn === "contains" ? e.strContains(p.needle)
        : p.fn === "startswith" ? e.strStartsWith(p.needle)
        : p.fn === "endswith" ? e.strEndsWith(p.needle) : e.strEq(p.needle);
      return qq.derive(p.out, ex).toTable();
    }
    case "unique": {
      // uniq has ng rows and inv has n rows: not one Table by construction,
      // so the result is the {uniq, inv, ng} object and runCases checks each
      // named output separately.
      const table = toTable(nf, rec.inputs);
      return nf.unique(table.column(p.source));
    }
    case "isin": {
      if (p.replay === "ir") {
        // The empty needle set: the PUBLIC facade refuses it (S11 pin), the
        // IR node is total. Replay the node directly, resolving ranks
        // against the input column's dictionary exactly like the facade.
        const dictionaries = new Map();
        const nodes = [];
        for (const c of rec.inputs) {
          nodes.push(nf.ir.irSeries(c.name, TYPED[c.dtype](c.values), c.dtype,
            c.validity === null ? null : Uint8Array.from(c.validity)));
          if (c.dtype === "text") dictionaries.set(c.name, c.dictionary);
        }
        const src = rec.inputs.find((c) => c.name === p.source);
        const rank = new Map(src.dictionary.map((v, i) => [v, i]));
        const ranks = [...new Set(p.needles
          .map((v) => rank.get(v))
          .filter((r) => r !== undefined))].sort((a, b) => a - b);
        nodes.push(nf.ir.irIsin(p.out, p.source, src.dictionary.length, ranks));
        const bufs = await app.executor.execute(nodes,
          { [p.out]: { node: p.out, dtype: "bool" } }, { dictionaries });
        return new nf.Table(bufs);
      }
      // The facade's isin: needles resolve against the source column's own
      // dictionary; works after filter/sort/limit (codes-based IR).
      return q.derive(p.out, app.c(p.source).isin(p.needles)).toTable();
    }
    case "is_null": {
      // Validity as a value: the mask must follow the row space the pre-op
      // produced, not the source buffer.
      const qq = applyPre(app, q, p.pre);
      return qq.derive(p.out, app.c(p.source).isNull()).toTable();
    }
    case "datetime": {
      // S14 Block 3: a calendar field of a timestamp, in the current row
      // space. The timestamp input arrives as a BigInt64Array of us.
      const qq = applyPre(app, q, p.pre);
      return qq.derive(p.out, app.c(p.source).dtExtract(p.component)).toTable();
    }
    case "reduce":
      return q.reduce(p.op, p.source, p.ddof ?? 0);
    case "group":
      return (await q.group(p.keys, p.aggs, p.ddof ?? 0)).toTable();

    default:
      throw new Error(`conformance: unsupported op '${rec.op}'`);
  }
}

const EXACT_OPS = new Set(["identity", "compare_scalar", "compare_array",
  "mask", "where", "filter", "sort", "cumsum", "shift", "slice", "gather"]);

function tolFor(op, params, dtype, column = "") {
  if (dtype !== "float32" && dtype !== "float64") return 0;
  if (op === "group") {
    return /\.(sum|mean|var|std)$/.test(column) ? 16 : 0;
  }
  if (op.startsWith("map")) return 2;
  if (op === "reduce") {
    return params.op === "median" ? 2
      : params.op === "sum" || params.op === "mean"
        || params.op === "var" || params.op === "std" ? 16 : 0;
  }
  return EXACT_OPS.has(op) ? 0 : 2;
}

function checkColumn(expected, actual, op, params, problems) {
  const tol = tolFor(op, params, expected.dtype, expected.name);
  if (actual.dtype !== expected.dtype) {
    problems.push(`${expected.name}: dtype ${actual.dtype} != ${expected.dtype}`);
  }
  if (actual.length !== expected.values.length) {
    problems.push(`${expected.name}: rows ${actual.length} != ${expected.values.length}`);
    return;
  }
  const av = validityOf(actual);
  const ev = expected.validity ?? new Array(expected.values.length).fill(1);
  for (let i = 0; i < ev.length; i++) {
    if (av[i] !== ev[i]) {
      problems.push(`${expected.name}: validity[${i}] ${av[i]} != ${ev[i]}`);
      break;
    }
  }
  for (let i = 0; i < expected.values.length; i++) {
    if (ev[i] === 0) continue;
    const want = expected.values[i];
    const got = actual.data[i];
    let ok;
    switch (expected.dtype) {
      case "float32": case "float64":
        ok = floatEq(got, want, expected.dtype, tol);
        break;
      case "int64":
        ok = typeof got === "bigint" && got === want;
        break;
      case "bool":
        ok = Boolean(got) === Boolean(want);
        break;
      default:
        ok = got === want;
    }
    if (!ok) {
      problems.push(`${expected.name}[${i}]: ${String(got)} != ${String(want)}`);
      break;
    }
  }
  if (expected.dtype === "text") {
    const a = actual.dictionary ?? [];
    const e = expected.dictionary ?? [];
    if (a.length !== e.length || a.some((v, i) => v !== e[i])) {
      problems.push(`${expected.name}: dictionary differs`);
    }
  }
}

function checkReduce(expected, actual, params, problems) {
  const got = actual;
  const want = expected.values[0];
  const tol = tolFor("reduce", params, expected.dtype);
  let ok;
  switch (expected.dtype) {
    case "float32": case "float64":
      ok = typeof got === "number" && floatEq(got, want, expected.dtype, tol);
      break;
    case "int64":
      ok = typeof got === "bigint" && got === want;
      break;
    case "bool":
      ok = typeof got === "boolean" && got === Boolean(want);
      break;
    default:
      ok = got === want;
  }
  if (!ok) problems.push(`reduce: ${String(got)} != ${String(want)}`);
}

/**
 * Run fixture cases through the public API of module `nf`.
 *
 * `cases` is the manifest's case list and `loadFixture(file)` returns the
 * parsed NFIX record - so the same runner serves Node (files) and the browser
 * (fetch), never a second definition of the comparison.
 */
export async function runCases(nf, cases, loadFixture) {
  const app = await nf.app();
  const results = [];
  for (const entry of cases) {
    const rec = await loadFixture(entry.file); // sync in Node, fetch in a browser
    const problems = [];
    if (rec.params.expect_error !== undefined) {
      // An error record pins a REFUSAL: the same named error must surface in
      // every runtime, never a silent value.
      let raised = null;
      try {
        await runOp(nf, app, rec);
      } catch (e) {
        raised = e;
      }
      if (raised === null) {
        problems.push("expected a refusal, none raised");
      } else if (!String(raised.message).includes(rec.params.expect_error)) {
        problems.push(
          `refusal '${raised.message}' does not name '${rec.params.expect_error}'`);
      }
      results.push({ file: entry.file, op: rec.op,
        ok: problems.length === 0, problems });
      continue;
    }
    try {
      const out = await runOp(nf, app, rec);
      if (rec.op === "reduce") {
        checkReduce(rec.outputs[0], out, rec.params, problems);
      } else if (rec.op === "unique") {
        const tag = rec.params.out ?? rec.params.source;
        for (const expected of rec.outputs) {
          if (expected.name === tag + "#ng") {
            if (out.ng !== Number(expected.values[0])) {
              problems.push(
                `unique ng: ${out.ng} != ${expected.values[0]}`);
            }
            continue;
          }
          const actual = expected.name === tag + "#inv" ? out.inv : out.uniq;
          checkColumn(expected, actual, rec.op, rec.params, problems);
        }
      } else if (rec.op === "join" || rec.op === "lookup") {
        for (const expected of rec.outputs) {
          if (rec.op === "lookup" && expected.name === "k") {
            if (out.k !== Number(expected.values[0])) {
              problems.push(`lookup k: ${out.k} != ${expected.values[0]}`);
            }
            continue;
          }
          checkColumn(expected, out[expected.name], rec.op, rec.params, problems);
        }
      } else {
        for (const expected of rec.outputs) {
          checkColumn(expected, out.column(expected.name), rec.op,
            rec.params, problems);
        }
      }
    } catch (e) {
      problems.push(`${e.name ?? "Error"}: ${e.message}`);
    }
    results.push({ file: entry.file, op: rec.op,
      ok: problems.length === 0, problems });
  }
  return results;
}

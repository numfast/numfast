// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
/**
 * The relational chain: Table -> query -> filter -> derive -> sort -> limit.
 *
 * Every op appends IR nodes to `jobs`; `toTable()` is the async terminal that
 * hands them to an executor (Worker-backed in the Browser, main-thread WASM in
 * Node). Bind memoization is keyed by the structural `exprKey` PLUS the
 * row-space epoch, so a cached node from before a filter/sort/limit can never
 * be returned after it.
 */
import type { LogicalDType } from "./dtypes.js";
import { bufferCtor } from "./dtypes.js";
import {
  c, cmpCodePoint, DT_UNITS, Expr, exprKey, ROLLING_AGG_CODE, ValueError,
  type RollingAgg,
} from "./expr.js";
import {
  IRValidationError, irCast, irCompare, irCumsum, irDatetimeExtract,
  irEwmAgg, irExpandingAgg, irFilter,
  irGather, irIsin, irIsNull, irMap, irMask, irReduce, irRollingAgg, irSeries,
  irShift, irSlice, irSort, irText, irTextDecode, irTextOn, irWhere,
  type CmpOp, type IRNode,
  type MapFn, type MaskOp, type ReduceOp, type TextOp,
} from "./ir.js";
import { Series } from "./series.js";
import { Table } from "./table.js";

export interface Executor {
  /**
   * Execute `nodes` and return one Series per requested COLUMN.
   *
   * `outputs` maps column name -> {node, dtype}, so the executor never has to
   * guess a column name or a dtype from a node id.
   *
   * `context` carries runtime-only metadata that is deliberately NOT part of
   * the IR: today the dictionaries of text source columns, keyed by the id of
   * their `series` node (the IR itself stores dictionary CODES).
   */
  execute(nodes: IRNode[],
          outputs: Record<string, { node: string; dtype: LogicalDType | null }>,
          context?: ExecContext): Promise<Record<string, Series>>;

  /**
   * Materialize a grouped Table (Python `Chain.group` + the carry step).
   * Optional: a backend that cannot group must refuse by name, never
   * silently fall back.
   */
  group?(table: Table, spec: GroupSpec): Promise<Table>;

  /** Release backend resources (the Browser Worker); no-op in Node. */
  close?(): void;
}

export interface ExecContext {
  dictionaries?: ReadonlyMap<string, readonly string[]>;
}

/** The v0 aggregate set (Semantic/TableExpr plan.GROUPBY_OPS + nunique). */
export type GroupAgg =
  "sum" | "count" | "mean" | "min" | "max" | "var" | "std" | "nunique";

/** One grouping request: key columns + measured aggregates. */
export interface GroupSpec {
  keys: string[];
  measures: { name: string; ops: GroupAgg[] }[];
  /** Denominator offset for var/std (S14 B6); 0 when absent. */
  ddof?: number;
}

interface Column {
  dtype: LogicalDType;
  node: string;
  series: Series;
  /** Id of the source `series` node (dictionary lookup anchor). */
  seriesNode?: string;
}

/**
 * One bound expression. `series` is present when the bind produced a TEXT
 * column of its own (S14 Block 5 dictionary-scale verbs): those carry codes
 * plus a dictionary, and `derive` must record both or the derived column
 * would lose its dictionary.
 */
interface BindResult {
  node: string;
  dtype: LogicalDType | null;
  series?: Series;
}

const _CMP_TO_IR: Record<string, CmpOp> = {
  eq: "==", ne: "!=", lt: "<", le: "<=", gt: ">", ge: ">=",
};
const _BIN_TO_IR: Record<string, MapFn> = {
  add: "add", sub: "sub", mul: "mul", truediv: "div", mod: "mod", pow: "pow",
};
//: The v0 aggregate set (Semantic/TableExpr plan.REDUCE_OPS).
const _REDUCE_OPS = new Set<ReduceOp>(
  ["sum", "count", "mean", "min", "max", "var", "std", "median"]);
const _GROUP_AGGS = new Set<GroupAgg>(
  ["sum", "count", "mean", "min", "max", "var", "std", "nunique"]);

//: NumPy-compatible promotion for the five logical dtypes (design D).
const _PROMOTE: LogicalDType[] = [
  "bool", "int32", "int64", "float32", "float64",
];

/** A timestamp scalar -> int64 microseconds (Date is exact: ms * 1000). */
function timestampUs(value: unknown): bigint | null {
  if (typeof value === "bigint") return value;
  if (value instanceof Date) {
    const t = value.getTime();
    if (Number.isNaN(t)) return null; // Invalid Date is no instant
    return BigInt(t) * 1000n;
  }
  return null;
}

//: S12 adaptive needle->rank threshold (owner decision 2026-12-16). Below it
//: the O(D) Map stays exactly as before; at or above it the dictionary is
//: scanned once (O(D) comparisons, no allocation) and - when it is already
//: ascending, the engine's normal shape - every needle is one binary search.
//: Measured in Node (S12_ISIN_BENCH.md "Rank resolution"): at D = 100 the
//: scan+bisect policy is 2-3 us against 5 us for the Map; below it the two
//: are equal within noise; at D = 1e6 (ascending) it is 12-13 ms against
//: 175-180 ms. No index is cached here: the scan is cheap and stateless, so
//: there is no identity/lifetime question.
const _RANK_SORTED_MIN = 100;

/**
 * True when `dict` is strictly ascending.
 *
 * UTF-16 code-unit order is a total order consistent with string equality, so
 * it is a valid binary-search order. It is NOT the code-point canonicalization
 * of a needle set (S12_ISIN_CONTRACT 2.6): ranks are sorted numerically.
 */
function _ascendingUnique(dict: readonly string[]): boolean {
  for (let i = 1; i < dict.length; i++) {
    if (dict[i - 1] >= dict[i]) return false;
  }
  return true;
}

/** Needle strings -> ascending unique dictionary ranks (exact equality). */
function _resolveRanks(dict: readonly string[], needles: readonly string[],
                      name: string): number[] {
  const d = dict.length;
  if (d >= _RANK_SORTED_MIN && _ascendingUnique(dict)) {
    const out = new Set<number>();
    for (const n of needles) {
      let lo = 0, hi = d;
      while (lo < hi) {
        const mid = (lo + hi) >>> 1;
        if (dict[mid] < n) lo = mid + 1; else hi = mid;
      }
      if (lo < d && dict[lo] === n) out.add(lo);
    }
    return [...out].sort((x, y) => x - y);
  }
  const rank = new Map<string, number>();
  dict.forEach((v, i) => {
    if (rank.has(v)) {
      throw new ValueError(
        `isin: dictionary of text column '${name}' has the ` +
        `duplicate entry '${v}' (ranks ${rank.get(v)} and ${i}); codes ` +
        "would be ambiguous. Fix: dedupe the dictionary.");
    }
    rank.set(v, i);
  });
  return [...new Set(needles.map((v) => rank.get(v))
    .filter((r): r is number => r !== undefined))].sort((x, y) => x - y);
}


/**
 * One TEXT value -> a number of `dtype`, or throw (never a guess).
 *
 * The grammar is the contract's (S14_B5_DATA_PREP_CONTRACT section 6) and is
 * the same one the Python facade matches: no surrounding whitespace, no
 * inf/nan words, no hex, no grouping. Overflow throws, underflow rounds per
 * IEEE.
 */
const _INT_RE = /^[+-]?[0-9]+$/;
const _FLOAT_RE = /^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$/;

function _parseNumber(
  value: string, dtype: "int32" | "int64" | "float32" | "float64",
): number | bigint {
  if (dtype === "int32" || dtype === "int64") {
    if (!_INT_RE.test(value)) throw new ValueError("not an integer");
    const iv = BigInt(value.startsWith("+") ? value.slice(1) : value);
    const lo = dtype === "int32" ? -(2n ** 31n) : -(2n ** 63n);
    const hi = dtype === "int32" ? 2n ** 31n - 1n : 2n ** 63n - 1n;
    if (iv < lo || iv > hi) {
      throw new ValueError(`overflow: ${value} does not fit ${dtype}`);
    }
    return dtype === "int64" ? iv : Number(iv);
  }
  if (!_FLOAT_RE.test(value)) throw new ValueError("not a number");
  const fv = Number(value);
  if (!Number.isFinite(fv)) {
    throw new ValueError(`overflow: '${value}' is not a finite float64`);
  }
  if (dtype === "float32") {
    const f32 = Math.fround(fv);
    if (!Number.isFinite(f32)) {
      throw new ValueError(`overflow: '${value}' does not fit float32`);
    }
    return f32;
  }
  return fv;
}


/** NumPy-compatible promotion of two logical dtypes (design D). */
export function resultType(a: LogicalDType, b: LogicalDType): LogicalDType {
  if (a === "text" || b === "text") return "text";
  const rank = (d: LogicalDType): number => {
    switch (d) {
      case "bool": return 0;
      case "int32": return 1;
      case "int64": return 2;
      case "float32": return 3;
      case "float64": return 4;
      default: throw new ValueError(`no promotion for ${d}`);
    }
  };
  const ra = rank(a), rb = rank(b);
  // NumPy widens a float32 mixed with any integer to float64.
  if (a === "float32" && b !== "float32" && b !== "bool") return "float64";
  if (b === "float32" && a !== "float32" && a !== "bool") return "float64";
  return _PROMOTE[Math.max(ra, rb)];
}

const INT32_MIN = -2147483648;
const INT32_MAX = 2147483647;

/**
 * Lane of a scalar literal (S14 contract section 3). An integer is int32 when
 * it fits that window and int64 otherwise - it NEVER wraps, and beyond the
 * exact JS integer range (2^53) it is refused by name rather than rounded.
 * A float is float64, except the one weak rule: with a float32 counterpart and
 * an exactly representable value it stays float32.
 */
export function literalLane(value: number | boolean | bigint,
                            other: LogicalDType | null): LogicalDType {
  if (typeof value === "boolean") return "bool";
  if (typeof value === "bigint") {
    // A JS bigint is the only exact carrier above 2^53; it is an int64
    // literal (or refused - no lane can hold it).
    if (value < -(2n ** 63n) || value > 2n ** 63n - 1n) {
      throw new ValueError(
        `the integer literal ${value} fits no value lane (int64 is the ` +
        "widest). Fix: use a float when the approximation is acceptable.");
    }
    return "int64";
  }
  if (!Number.isInteger(value)) {
    if (other === "float32" && Math.fround(value) === value) return "float32";
    return "float64";
  }
  if (value >= INT32_MIN && value <= INT32_MAX) {
    if (other === "float32" && Math.fround(value) === value) return "float32";
    return "int32";
  }
  if (!Number.isSafeInteger(value)) {
    throw new ValueError(
      `the integer literal ${value} is beyond the exact JS integer range ` +
      "(2^53): it would round silently. Fix: pass a bigint-backed column or a " +
      `smaller value.`);
  }
  return "int64";
}

/**
 * The lane a binary op computes in (S14 contract section 2). Known x known:
 * the one matrix. Unknown on one side: float64, the only lane that can hold
 * ANY unknown operand without truncating it.
 */
export function targetLane(ld: LogicalDType | null,
                           rd: LogicalDType | null): LogicalDType {
  if (ld !== null && rd !== null) return resultType(ld, rd);
  return "float64";
}

/** Contract dtype of a rolling aggregate (WINDOW_CONTRACT section 4). */
export function rollingDtype(src: LogicalDType, agg: number): LogicalDType | null {
  if (!["int32", "int64", "float32", "float64"].includes(src)) return null;
  if (agg === 1 || agg === 4) return "float64"; // mean, stddev
  if (agg === 0 && (src === "int32" || src === "int64")) return "int64"; // int sum
  return src; // min/max, float sum
}

export class Chain {
  private readonly _cols: Map<string, Column>;
  private readonly _order: string[];
  private _jobs: IRNode[];
  private _memo: Map<string, BindResult>;
  private readonly _space: number;
  private readonly _seq: { n: number };
  private readonly _executor: Executor | null;

  constructor(cols: Map<string, Column>, order: string[], jobs: IRNode[],
              memo: Map<string, BindResult>,
              space: number, seq: { n: number }, executor: Executor | null) {
    this._cols = cols;
    this._order = order;
    // Jobs are COPIED like Python (`self._jobs = list(jobs or ())`): sibling
    // chains must never see each other's emitted nodes.
    this._jobs = [...jobs];
    this._memo = memo;
    this._space = space;
    this._seq = seq;
    this._executor = executor;
  }

  static fromTable(table: Table, executor: Executor | null = null): Chain {
    const cols = new Map<string, Column>();
    const order: string[] = [];
    const jobs: IRNode[] = [];
    const seq = { n: 0 };
    for (const name of table.names()) {
      const s = table.column(name);
      const out = `s_${name}_${seq.n++}`;
      const params: Record<string, unknown> = { values: s.data, dtype: s.dtype };
      if (s.validity !== null) params.validity = s.validity;
      if (s.scale !== 1 || s.offset !== 0) {
        params.scale = s.scale;
        params.offset = s.offset;
      }
      jobs.push({ op: "series", inputs: [], params, out });
      cols.set(name, { dtype: s.dtype, node: out, series: s, seriesNode: out });
      order.push(name);
    }
    return new Chain(cols, order, jobs, new Map(), 0, seq, executor);
  }

  // -------------------------------------------------------- introspection

  get nrowsHint(): number {
    return this._cols.get(this._order[0])!.series.length;
  }

  /** Pure metadata: never executes. */
  jobs(): IRNode[] {
    return this._jobs.map((j) => ({ ...j }));
  }

  /** Pure metadata: never executes. */
  explain(): { nodes: number; ops: string[] } {
    return { nodes: this._jobs.length, ops: this._jobs.map((j) => j.op) };
  }

  /**
   * Detach this chain from its siblings before an op emits nodes: Python does
   * `self._jobs = list(self._jobs)` (and copies the memo) in `_branch()`.
   */
  private _branch(): void {
    this._jobs = [...this._jobs];
    this._memo = new Map(this._memo);
  }

  private _spawn(cols: Map<string, Column>, order: string[], jobs: IRNode[],
                 newSpace = false): Chain {
    // The memo is COPIED, like Python (`self._memo = dict(memo or {})`): a
    // sibling chain must never see a node bound for a different branch, and
    // `_space` is a depth counter, not a branch id.
    return new Chain(cols, order, jobs, new Map(this._memo),
                     this._space + (newSpace ? 1 : 0), this._seq,
                     this._executor);
  }

  private _next(prefix: string): string {
    return `${prefix}_${this._seq.n++}`;
  }

  private _emit(node: IRNode): string {
    this._jobs.push(node);
    return node.out;
  }

  private _col(name: string): Column {
    const col = this._cols.get(name);
    if (col === undefined) {
      throw new ValueError(
        `no column '${name}' (have ${this._order.join(", ")})`);
    }
    return col;
  }

  // ------------------------------------------------------- dtype inference

  /** Declared logical dtype, read-only (never emits a node). */
  dtypeOf(expr: Expr | string): LogicalDType | null {
    if (typeof expr === "string") return this._col(expr).dtype;
    switch (expr.kind) {
      case "col": return this._col(expr.name!).dtype;
      case "cmp":
      case "logic": return "bool";
      case "null": return "bool";
      case "where": {
        const [t, , f] = expr.arg as [Expr, Expr, Expr | number];
        const td = this.dtypeOf(t);
        const fd = f instanceof Expr ? this.dtypeOf(f) : "int32";
        if (td === null || fd === null) {
          return td === "text" || fd === "text" ? "text" : null;
        }
        return resultType(td, fd);
      }
      case "scan": {
        const source = (expr.arg as unknown[]).length === 3
          ? (expr.arg as [string, number | null, Expr])[2] : expr.name!;
        return this.dtypeOf(source);
      }
      case "rolling": {
        const agg = (expr.arg as [number, number, number])[0];
        const source = (expr.arg as unknown[]).length === 4
          ? (expr.arg as [number, number, number, Expr])[3] : expr.name!;
        const sd = this.dtypeOf(source);
        return sd === null ? null : rollingDtype(sd, agg);
      }
      case "text": {
        const [op] = expr.arg as [TextOp, string | null];
        return op === "length" ? "int32" : "bool";
      }
      case "cleantext": return "text";
      case "tonum": return (expr.arg as [LogicalDType, string])[0];
      case "fill": {
        const ld = this.dtypeOf(expr.name!);
        if (ld === null || ld === "text" || ld === "timestamp" || ld === "bool") {
          return ld;
        }
        return targetLane(ld, literalLane(expr.arg as number, ld));
      }
      case "coalesce": {
        const ld = this.dtypeOf(expr.name!);
        const rd = expr.arg instanceof Expr
          ? this.dtypeOf(expr.arg) : literalLane(expr.arg as number, ld);
        if (ld === "text" || rd === "text") return "text";
        if (ld === "timestamp" || rd === "timestamp") {
          return ld === rd ? "timestamp" : null;
        }
        return targetLane(ld, rd);
      }
      case "replace": {
        let lane = this.dtypeOf(expr.name!);
        for (const [, v] of expr.arg as [string, unknown][]) {
          if (v === null) continue;
          lane = resultType(lane as LogicalDType,
                            literalLane(v as number, lane));
        }
        return lane;
      }
      case "isin": return "bool";
      case "dt": return "int64";
      case "dt_offset": return "timestamp";
      case "bin": {
        const [fn, l, r] = expr.arg as
          [string, Expr, Expr | number | boolean | bigint];
        if (fn === "truediv") return "float64";
        const ld = this.dtypeOf(l);
        const rd = r instanceof Expr ? this.dtypeOf(r) : literalLane(r, ld);
        if (ld === "text" || rd === "text") return null;
        if (ld === "timestamp" || rd === "timestamp") {
          return fn === "sub" && ld === "timestamp" ? "int64" : null;
        }
        return targetLane(ld, rd);
      }
      case "cast":
        return (expr.arg as [Expr, LogicalDType])[1];
      default: return null;
    }
  }

  // ------------------------------------------------------------------ bind

  /**
   * Bind `operand` and promote it to `lane` with one explicit cast (S14).
   * `have === null` (unprovable dtype) is cast too: `targetLane` only asks
   * for float64 in that case, which cannot truncate an unknown.
   */
  private _bindLane(operand: Expr | string, have: LogicalDType | null,
                    lane: LogicalDType): string {
    const node = this._bind(operand).node;
    if (have === lane || lane === "text" || have === "text") return node;
    return this._castNode(node, lane);
  }

  /** One cast node over an already-bound buffer (S14). */
  private _castNode(node: string, lane: LogicalDType): string {
    const out = this._next("k");
    this._emit(irCast(out, node, lane));
    return out;
  }

  private _bind(expr: Expr | string): BindResult {
    if (typeof expr === "string") {
      // A flat scan/rolling source is its column name, exactly like Python's
      // `_bind(source)`; going through `_col` keeps the row-space epoch.
      const col = this._col(expr);
      return { node: col.node, dtype: col.dtype };
    }
    const key = `${this._space}:${exprKey(expr)}`;
    const hit = this._memo.get(key);
    if (hit !== undefined) return hit;
    const bound = this._bindNew(expr);
    this._memo.set(key, bound);
    return bound;
  }

  /** timestamp - timestamp (or datetime scalar) -> int64 duration in us. */
  private _bindTimestampBin(
    fn: string, left: Expr, right: Expr | number | boolean | bigint,
    ld: LogicalDType | null, rd: LogicalDType | null,
  ): { node: string; dtype: LogicalDType } {
    if (fn !== "sub" || ld !== "timestamp") {
      throw new ValueError(
        `${fn} between ${ld} and ${rd} involves a timestamp: an instant is ` +
        "not a multiplicand and a bare number carries no unit. " +
        "Fix: dtOffset(amount, unit) shifts a timestamp; timestamp - " +
        "timestamp is a duration.");
    }
    const lnode = this._bind(left).node;
    const out = this._next("m");
    if (right instanceof Expr) {
      if (rd !== "timestamp") {
        throw new ValueError(`timestamp - ${rd} has no meaning`);
      }
      this._emit(irMap(out, lnode, "sub", this._bind(right).node));
    } else {
      const us = timestampUs(right);
      if (us === null) {
        throw new ValueError(
          `timestamp - ${String(right)} has no meaning: the right operand ` +
          "is not a datetime (pass bigint microseconds or a Date)");
      }
      this._emit(irMap(out, lnode, "sub", us));
    }
    return { node: out, dtype: "int64" };
  }

  private _bindNew(expr: Expr): { node: string; dtype: LogicalDType | null } {
    switch (expr.kind) {
      case "col": {
        const col = this._col(expr.name!);
        return { node: col.node, dtype: col.dtype };
      }
      case "bin": {
        const [fn, left, right] = expr.arg as
          [string, Expr, Expr | number | boolean | bigint];
        // S14 Block 3: a timestamp has exactly one arithmetic rule
        // (timestamp - timestamp -> int64 us); everything else refuses.
        const tld = this.dtypeOf(left);
        const trd = right instanceof Expr ? this.dtypeOf(right) : null;
        if (tld === "timestamp" || trd === "timestamp"
            || (right instanceof Date)) {
          return this._bindTimestampBin(fn, left, right, tld, trd);
        }
        // S14: promote BOTH operands to the lane the answer needs. `map`
        // computes on its left operand, so a narrower left operand would
        // truncate the result (the release blocker this closes).
        const ld = tld;
        const rd = right instanceof Expr ? trd
          : literalLane(right, ld);
        if (ld === "text" || rd === "text") {
          throw new ValueError(
            "arithmetic on TEXT is refused: a text column is a dictionary " +
            "code vector and the codes are ranks, not values");
        }
        const lane = fn === "truediv" ? "float64" : targetLane(ld, rd);
        const leftNode = this._bindLane(left, ld, lane);
        const rightNode = right instanceof Expr
          ? this._bindLane(right, rd, lane) : right;
        const out = this._next("m");
        this._emit(irMap(out, leftNode, _BIN_TO_IR[fn], rightNode));
        return { node: out, dtype: lane };
      }
      case "cast": {
        const [source, dtype] = expr.arg as [Expr, LogicalDType];
        const sd = this.dtypeOf(source);
        if (sd === "text") {
          throw new ValueError(
            "cast on TEXT is refused: a text column executes as int32 " +
            "dictionary CODES, and those codes are ranks, not values");
        }
        const node = this._bind(source).node;
        if (sd === dtype) return { node, dtype };
        const out = this._next("k");
        this._emit(irCast(out, node, dtype));
        return { node: out, dtype };
      }
      case "cmp": {
        const [fn, left, right] = expr.arg as
          [string, Expr, Expr | number | string | bigint | Date];
        const l = this._bind(left);
        const op = _CMP_TO_IR[fn];
        const out = this._next("cmp");
        if (right instanceof Expr) {
          const r = this._bind(right);
          if (l.dtype === "timestamp" || r.dtype === "timestamp") {
            if (l.dtype !== "timestamp" || r.dtype !== "timestamp") {
              throw new ValueError(
                `compare between ${l.dtype} and ${r.dtype} involves a ` +
                "timestamp: an instant is not a number");
            }
            this._emit(irCompare(out, l.node, r.node, op));
            return { node: out, dtype: "bool" };
          }
          if (l.dtype === "text" || r.dtype === "text") {
            throw new ValueError(
              "text-to-text comparison is refused: the engine has no " +
              "collation (dictionary codes are ranks, not values)");
          }
          const lane = targetLane(l.dtype, r.dtype);
          this._emit(irCompare(out,
            l.dtype === lane ? l.node : this._castNode(l.node, lane),
            r.dtype === lane ? r.node : this._castNode(r.node, lane), op));
          return { node: out, dtype: "bool" };
        }
        if (typeof right === "string") {
          if (l.dtype !== "text") {
            throw new ValueError(
              `string comparison needs a TEXT column, got ${l.dtype}`);
          }
          if (op !== "==" && op !== "!=") {
            throw new ValueError(
              `'${op}' on TEXT has no lowering: ordering on text needs a ` +
              "collation the engine does not define (dictionary codes are " +
              "ranks, not values)");
          }
          // A string scalar cannot be an IR input NAME, but the shared
          // vocabulary allows it as compare's scalar param; the executor
          // resolves it through the column dictionary.
          this._emit({
            op: "compare", inputs: [l.node],
            params: { op, value: right }, out,
          });
          return { node: out, dtype: "bool" };
        }
        // S14: compare in the matrix lane, exactly like arithmetic.
        const ld = this.dtypeOf(left);
        if (ld === "timestamp") {
          const us = timestampUs(right);
          if (us === null) {
            throw new ValueError(
              `timestamp ${op} ${String(right)} has no meaning: the right ` +
              "operand is not a datetime (pass bigint microseconds or a Date)");
          }
          this._emit(irCompare(out, l.node, us, op));
          return { node: out, dtype: "bool" };
        }
        if (right instanceof Date) {
          throw new ValueError(
            `compare ${String(right)} with ${ld}: a datetime scalar needs a ` +
            "timestamp column");
        }
        const rd = literalLane(right, ld);
        const lane = targetLane(ld, rd);
        const leftNode = ld === lane ? l.node : this._castNode(l.node, lane);
        this._emit(irCompare(out, leftNode, right, op));
        return { node: out, dtype: "bool" };
      }
      case "logic": {
        const [op, a, b] = expr.arg as [MaskOp, Expr, Expr | null];
        const an = this._bind(a).node;
        const bn = b === null ? null : this._bind(b).node;
        const out = this._next("mk");
        this._emit(irMask(out, an, bn, op));
        return { node: out, dtype: "bool" };
      }
      case "text": {
        const [op, needle] = expr.arg as [TextOp, string | null];
        const col = this._col(expr.name!);
        if (col.dtype !== "text") {
          throw new ValueError(
            `text expression 'str_${op}' needs a TEXT column, got ${col.dtype}`);
        }
        // Current-row-space path: the codes are read at EXECUTE time from the
        // input node and decoded through the dictionary that travels with
        // them, so a text expression works after filter/sort/limit/gather.
        const dec = this._next("td");
        this._emit(irTextDecode(dec, col.node,
          col.series?.dictionary ?? []));
        const out = this._next("tx");
        this._emit(irTextOn(out, dec, op, needle ?? undefined));
        return { node: out, dtype: op === "length" ? "int32" : "bool" };
      }
      case "null": {
        const col = this._col(expr.name!);
        // Validity as a value: the node reads the input's validity in the
        // CURRENT row space and answers a fully valid boolean - so it works
        // after filter/sort/limit like any other column (Python ir_is_null).
        const out = this._next("nl");
        this._emit(irIsNull(out, col.node));
        return { node: out, dtype: "bool" };
      }
      case "isin": {
        // Point membership over dictionary codes: the needle strings are
        // resolved HERE against the column's OWN dictionary into ranks, and
        // the node carries {d, ranks} - O(K) ints. Codes and dictionary stay
        // in the same row space through filter/sort/limit (gather/filter/
        // slice preserve the dictionary), so this works after them, unlike
        // the text nodes that carry decoded values.
        const col = this._col(expr.name!);
        if (col.dtype !== "text") {
          throw new ValueError(
            `isin v0 lowers through the dictionary path only; ` +
            `'${expr.name}' is ${col.dtype}. Fix: filter on a text column.`);
        }
        const dict = col.series?.dictionary ?? null;
        if (dict === null) {
          throw new ValueError(
            `isin: text column '${expr.name}' carries no dictionary. ` +
            "Fix: pass the dictionary with the Series.");
        }
        const ranks = _resolveRanks(dict, expr.arg as string[], expr.name!);
        const out = this._next("isin");
        this._emit(irIsin(out, col.node, dict.length, ranks));
        return { node: out, dtype: "bool" };
      }
      case "cleantext": {
        const [op] = expr.arg as [string, null];
        return this._textClean(expr.name!, this._col(expr.name!), op);
      }
      case "fill":
        return this._bindFill(expr.name!, expr.arg);
      case "coalesce":
        return this._bindCoalesce(expr.name!, expr.arg);
      case "replace":
        return this._bindReplace(expr.name!, expr.arg as [string, unknown][]);
      case "tonum": {
        const [dt, errs] = expr.arg as
          ["int32" | "int64" | "float32" | "float64", "raise" | "null"];
        return this._strToNumber(expr.name!, this._col(expr.name!), dt, errs);
      }
      case "where": {
        const [t, cond, f] = expr.arg as [Expr, Expr, Expr | number];
        const cd = this.dtypeOf(cond);
        if (cd !== "bool") {
          throw new ValueError(`where condition must be a boolean predicate, got ${cd}`);
        }
        const cn = this._bind(cond).node;
        const tn = this._bind(t).node;
        // A literal branch is a ONE-element series: `where` broadcasts a
        // length-1 branch (the executor materializes it), so this stays
        // correct after filter/limit, where the row count is no longer the
        // source length.
        const fn = f instanceof Expr
          ? this._bind(f).node
          : this._emit(irSeries(this._next("lit"),
                                new Int32Array([Number(f)]), "int32"));
        const out = this._next("wh");
        this._emit(irWhere(out, cn, tn, fn));
        return { node: out, dtype: this.dtypeOf(expr) };
      }
      case "scan": {
        const [op, val] = expr.arg as [string, number | null];
        const source = (expr.arg as unknown[]).length === 3
          ? (expr.arg as [string, number | null, Expr])[2] : expr.name!;
        const sd = this.dtypeOf(source);
        if (sd === "text" || sd === "bool") {
          throw new ValueError(`${op} has no lowering over ${sd}`);
        }
        if (sd === "timestamp" && op === "cumsum") {
          throw new ValueError(
            "cumsum over a timestamp has no meaning: an instant is not a " +
            "summand. Fix: shift() a timestamp works; dtExtract a component " +
            "before accumulating");
        }
        const s = this._bind(source as Expr).node;
        const out = this._next("sc");
        this._emit(op === "cumsum" ? irCumsum(out, s) : irShift(out, s, val as number));
        return { node: out, dtype: sd };
      }
      case "rolling": {
        const [agg, w, mp] = expr.arg as [number, number, number];
        const rest = (expr.arg as unknown[]).slice(3);
        const source = rest.length ? rest[0] as Expr | string : expr.name!;
        const part = rest.length > 1 ? rest[1] as string : null;
        const sd = this.dtypeOf(source);
        const od = sd === null ? null : rollingDtype(sd, agg);
        if (od === null) {
          throw new ValueError(
            `rolling needs an int32/int64/float32/float64 column, got ${sd}`);
        }
        const s = this._bind(source as Expr).node;
        const pnode = part === null ? null : this._partitionNode(part, "rolling");
        const out = this._next("rw");
        this._emit(irRollingAgg(out, s, agg, w, mp, pnode));
        return { node: out, dtype: od };
      }
      case "expanding": {
        const [agg, mp] = expr.arg as [number, number];
        const rest = (expr.arg as unknown[]).slice(2);
        const source = rest.length ? rest[0] as Expr | string : expr.name!;
        const part = rest.length > 1 ? rest[1] as string : null;
        const sd = this.dtypeOf(source);
        const od = sd === null ? null : rollingDtype(sd, agg);
        if (od === null) {
          throw new ValueError(
            `expanding needs an int32/int64/float32/float64 column, got ${sd}`);
        }
        const s = this._bind(source as Expr).node;
        const pnode = part === null ? null : this._partitionNode(part, "expanding");
        const out = this._next("ex");
        this._emit(irExpandingAgg(out, s, agg, mp, pnode));
        return { node: out, dtype: od };
      }
      case "ewm": {
        const [alpha, adjust, mp, source] = expr.arg as
          [number, boolean, number, Expr];
        const sd = this.dtypeOf(source);
        if (sd !== "int32" && sd !== "int64" && sd !== "float32"
            && sd !== "float64") {
          throw new ValueError(
            `ewm needs an int32/int64/float32/float64 column, got ${sd}`);
        }
        const s = this._bind(source).node;
        const out = this._next("ew");
        this._emit(irEwmAgg(out, s, alpha, adjust, mp));
        return { node: out, dtype: "float64" };
      }
      case "dt": {
        const [component, source] = expr.arg as [string, Expr];
        const s = this._bind(source);
        if (s.dtype !== "timestamp") {
          throw new ValueError(
            `dtExtract needs a timestamp column, got ${s.dtype}`);
        }
        const out = this._next("dt");
        this._emit(irDatetimeExtract(out, s.node,
          component as Parameters<typeof irDatetimeExtract>[2]));
        return { node: out, dtype: "int64" };
      }
      case "dt_offset": {
        const [us, source] = expr.arg as [bigint, Expr];
        const s = this._bind(source);
        if (s.dtype !== "timestamp") {
          throw new ValueError(
            `dtOffset needs a timestamp column, got ${s.dtype}`);
        }
        const out = this._next("m");
        this._emit(irMap(out, s.node, "add", us));
        return { node: out, dtype: "timestamp" };
      }
      default:
        throw new ValueError(`no lowering for expression kind '${expr.kind}' yet`);
    }
  }

  // ------------------------------------------------------------- relational

  derive(name: string, expr: Expr): Chain {
    if (this._cols.has(name)) {
      throw new ValueError(`derive: column '${name}' already exists`);
    }
    this._branch();
    const { node, dtype, series } = this._bind(expr);
    const cols = new Map(this._cols);
    const col: Column = { dtype: dtype as LogicalDType, node,
                          series: null as unknown as Series };
    if (series !== undefined) {
      col.series = series;
      col.seriesNode = node;
    }
    cols.set(name, col);
    return this._spawn(cols, [...this._order, name], this._jobs);
  }

  filter(pred: Expr): Chain {
    this._branch();
    const d = this.dtypeOf(pred);
    if (d !== "bool") {
      throw new ValueError(`filter needs a boolean predicate, got ${d}`);
    }
    const mask = this._bind(pred).node;
    const cols = new Map<string, Column>();
    const jobs = this._jobs;
    for (const name of this._order) {
      const col = this._cols.get(name)!;
      const out = this._next("f");
      jobs.push(irFilter(out, col.node, mask));
      cols.set(name, { ...col, node: out });
    }
    return this._spawn(cols, this._order, jobs, true);
  }

  /**
   * Stable multi-key sort (Python `Chain.sort(*keys, desc=False)`).
   *
   * Keys in order, key[0] major; the facade takes ONE desc flag for all keys
   * (the IR is per-key). Accepted spellings: `sort("a")`, `sort("a", "b")`,
   * `sort(["a", "b"])`, each with an optional trailing `{ desc }`.
   */
  sort(...args: (string | string[] | { desc?: boolean })[]): Chain {
    this._branch();
    const names: string[] = [];
    let opts: { desc?: boolean } = {};
    for (const a of args) {
      if (typeof a === "string") names.push(a);
      else if (Array.isArray(a)) names.push(...a);
      else if (a !== null && typeof a === "object") opts = a;
      else throw new ValueError(`sort: key must be a column name, got ${String(a)}`);
    }
    if (names.length === 0) {
      throw new ValueError("sort needs >=1 key column");
    }
    const keyNodes = names.map((nm) => this._col(nm).node);
    const perm = this._next("perm");
    // One ir_sort node for the whole key tuple (key[0] major): the executor
    // composes one stable radix pass per key, from the LAST key to the first,
    // and normalizes TEXT keys to their value order.
    this._emit(irSort(perm, keyNodes, opts.desc ?? false));
    const cols = new Map<string, Column>();
    const jobs = this._jobs;
    for (const nm of this._order) {
      const out = this._next("g");
      jobs.push(irGather(out, this._cols.get(nm)!.node, perm));
      cols.set(nm, { ...this._cols.get(nm)!, node: out });
    }
    return this._spawn(cols, this._order, jobs, true);
  }

  limit(n: number, offset = 0): Chain {
    this._branch();
    if (!Number.isInteger(n) || n < 0) {
      throw new ValueError(`limit needs a non-negative int, got ${n}`);
    }
    if (!Number.isInteger(offset) || offset < 0) {
      throw new ValueError(`limit offset needs a non-negative int, got ${offset}`);
    }
    const cols = new Map<string, Column>();
    const jobs = this._jobs;
    for (const name of this._order) {
      const out = this._next("sl");
      jobs.push(irSlice(out, this._cols.get(name)!.node, n, offset));
      cols.set(name, { ...this._cols.get(name)!, node: out });
    }
    return this._spawn(cols, this._order, jobs, true);
  }

  // ---------------------------------------------------------------- terminal

  /**
   * Group by one column (`keys: "k"`) or several (`keys: ["a","b"]`) and
   * aggregate measured columns (Python `Chain.group`).
   *
   * ASYNC, unlike Python's synchronous `group`: grouping must execute to know
   * the group count and dtypes, and this runtime's contract is that anything
   * which may execute is async (owner decision 3). The result is a Chain over
   * the grouped Table, so the rest of the API keeps working on it.
   *
   * The v0 rules: NULL keys are refused, TEXT measures are refused, composite
   * keys support sum/count/mean only, `nunique` is single-key only.
   */
  async group(
    keys: string | string[],
    aggs: Record<string, GroupAgg | GroupAgg[]>,
    ddof = 0,
  ): Promise<Chain> {
    if (!Number.isInteger(ddof) || ddof < 0) {
      throw new ValueError(`group: ddof must be a non-negative integer, got ${ddof}`);
    }
    const keyNames = typeof keys === "string" ? [keys] : [...keys];
    if (keyNames.length === 0) {
      throw new ValueError("group needs at least one key column");
    }
    if (new Set(keyNames).size !== keyNames.length) {
      throw new ValueError(
        `duplicate key columns in [${keyNames.join(", ")}]: name each once`);
    }
    const composite = keyNames.length > 1;
    for (const k of keyNames) {
      const kc = this._col(k);
      if (kc.dtype !== "int32" && kc.dtype !== "int64" && kc.dtype !== "text"
          && kc.dtype !== "timestamp") {
        throw new ValueError(
          `group: key column '${k}' has dtype ${kc.dtype}; v1 keys must be ` +
          "integer, timestamp or text");
      }
    }
    if (aggs === null || typeof aggs !== "object"
        || Object.keys(aggs).length === 0) {
      throw new ValueError(
        "group: aggs must be a non-empty {col: (ops,)} object");
    }
    const measures: { name: string; ops: GroupAgg[] }[] = [];
    let anyVar = false;
    for (const [name, raw] of Object.entries(aggs)) {
      const ops = (typeof raw === "string" ? [raw] : [...raw]) as GroupAgg[];
      if (ops.length === 0) {
        throw new ValueError(`group: aggs['${name}'] is empty`);
      }
      for (const op of ops) {
        if (!_GROUP_AGGS.has(op)) {
          throw new ValueError(
            `group: unknown aggregate '${op}' for '${name}': use one of ` +
            `${[..._GROUP_AGGS].join(", ")}`);
        }
        if (op === "var" || op === "std") anyVar = true;
        if (composite && (op === "min" || op === "max" || op === "nunique")) {
          throw new ValueError(
            `group: aggregate '${op}' on composite keys is not supported in ` +
            "v1 (tuple lane is sum/count/mean; nunique is single-key only)");
        }
      }
      const mc = this._col(name);
      if (mc.dtype === "text") {
        throw new ValueError(
          `group: aggregate over TEXT column '${name}' is meaningless ` +
          "(dictionary codes are ranks, not values)");
      }
      if (mc.dtype === "timestamp" && ops.some((o) => o !== "count")) {
        throw new ValueError(
          `group: aggregate over timestamp column '${name}' supports count ` +
          "only: sum/mean/min/max of instants have no meaning");
      }
      measures.push({ name, ops });
    }
    if (ddof !== 0 && !anyVar) {
      throw new ValueError(
        `group: ddof=${ddof} is only meaningful for var/std`);
    }
    const table = await this.toTable();
    if (this._executor === null || this._executor.group === undefined) {
      throw new RuntimeError(
        "this executor has no group capability. Fix: use the WASM executor " +
        "(`await nf.app()`), or a backend that implements group().");
    }
    const grouped = await this._executor.group(table, {
      keys: keyNames, measures, ddof,
    });
    return Chain.fromTable(grouped, this._executor);
  }

  /**
   * Partition key node for a window op: any groupable column. TEXT travels as
   * its codes and the EXECUTOR normalizes them to sorted-dictionary ranks at
   * execute time (the dictionary survives row-space ops), so a partition key
   * works after filter/sort even though the bind is lazy. NULL keys are
   * refused by the executor in the current row space.
   */
  private _partitionNode(part: string, what: string): string {
    const col = this._col(part);
    if (col.dtype !== "int32" && col.dtype !== "int64" && col.dtype !== "bool"
        && col.dtype !== "text" && col.dtype !== "timestamp") {
      throw new ValueError(
        `${what} partition_by column '${part}' has dtype ${col.dtype}; v1 ` +
        "partitions need integer, timestamp, bool or text");
    }
    return col.node;
  }

  // ---------------------------------------------------------------- terminal

  /**
   * The source Table when this chain is a pure carrier of it, else null.
   *
   * Pure = every job is a source `series` node and every output column is
   * still bound to its own source node with the original Series attached.
   * Ops that emit series nodes (literal, text codes, datetime, rolling,
   * shift) rebind the column node, so they never qualify.
   */
  private _sourceTable(): Table | null {
    if (this._jobs.some((j) => j.op !== "series")) return null;
    const cols: Record<string, Series> = {};
    for (const name of this._order) {
      const col = this._cols.get(name);
      if (col === undefined || col.seriesNode === undefined
          || col.seriesNode !== col.node || col.series === undefined
          || col.series.name !== name) {
        return null;
      }
      cols[name] = col.series;
    }
    return new Table(cols);
  }

  /**
   * Async terminal (owner decision 3): ALWAYS a Promise, whatever the backend.
   * Never throws synchronously - validation failures reject too.
   */
  toTable(): Promise<Table> {
    try {
      // A chain that only carries its source table (no op appended and no
      // column rebound) needs no execution: the Worker round trip would copy
      // every column out and back unchanged. The no-executor contract is
      // kept (it still rejects). The Table shares the source Series, which
      // is consistent with their immutable contract.
      const source = this._sourceTable();
      if (this._executor !== null && source !== null) {
        return Promise.resolve(source);
      }
      const outputs: Record<string, { node: string; dtype: LogicalDType | null }> = {};
      for (const name of this._order) {
        const col = this._cols.get(name)!;
        // null = v0 declares no dtype for arithmetic; the executor then uses
        // the dtype of the buffer the kernel actually produced (as Python's
        // driver does), never a guess.
        outputs[name] = { node: col.node, dtype: col.dtype };
      }
      return this._execute(outputs).then((bufs) => {
        const cols: Record<string, Series> = {};
        for (const name of this._order) {
          const s = bufs[name];
          if (s === undefined) {
            throw new RuntimeError(
              `executor returned no buffer for column '${name}'`);
          }
          cols[name] = s;
        }
        return new Table(cols);
      });
    } catch (e) {
      return Promise.reject(e as Error);
    }
  }

  /**
   * One aggregate over one column (Python `Chain.reduce`, async by contract).
   *
   * The v0 aggregate rule is skipna: NULL rows are skipped and `count` is the
   * number of non-NULL values. The integer `sum` and `count` stay exact int64
   * and are returned as `bigint` (owner decision 2: int64 results are bigint,
   * never a silently narrowed number); float aggregates return `number`,
   * min/max keep their lane (`boolean` for a bool column).
   */
  async reduce(op: ReduceOp,
               col?: string, ddof = 0): Promise<bigint | number | boolean | null> {
    if (!_REDUCE_OPS.has(op)) {
      throw new ValueError(
        `unknown reduce op '${op}': use one of ${[..._REDUCE_OPS].join(", ")}`);
    }
    if (ddof !== 0 && op !== "var" && op !== "std") {
      throw new ValueError(
        `ddof=${ddof} is only meaningful for var/std, got '${op}'`);
    }
    let name = col;
    if (name === undefined) {
      if (this._order.length !== 1) {
        throw new ValueError(
          `reduce needs a column: the chain has [${this._order.join(", ")}]`);
      }
      name = this._order[0];
    }
    const target = this._col(name);
    if (target.dtype === "text") {
      throw new ValueError(
        `reduce over TEXT column '${name}' has no meaning`);
    }
    const out = this._next("red");
    // Do not mutate this chain's job list: Python's reduce detaches with
    // `_branch()` first, and a later terminal must not execute this node.
    const jobs = [...this._jobs, irReduce(out, target.node, op, true, ddof)];
    const bufs = await this._execute(
      { __reduce__: { node: out, dtype: null } }, jobs);
    const s = bufs.__reduce__;
    if (s === undefined || s.length === 0) return null;
    return s.get(0) as bigint | number | boolean | null;
  }

  // ------------------------------------------------- S14 Block 5 data prep
  // Contract: _specs/numfast/S14_B5_DATA_PREP_CONTRACT.md. The numeric verbs
  // compose existing IR nodes (is_null + series + where); TEXT verbs run at
  // dictionary scale and are limited to SOURCE-space columns in this slice
  // because their codes are read at bind time.

  private _textPrep(exprName: string, col: Column): {
    codes: Int32Array; validity: Uint8Array | null; dict: string[];
  } {
    if (col.seriesNode === undefined || col.node !== col.seriesNode
        || col.series === undefined || col.series === null) {
      throw new ValueError(
        `text data preparation on column '${exprName}' after ` +
        "filter/sort/limit is not in this slice: the codes are read at bind " +
        "time from the source column. Fix: apply it before row-changing ops.");
    }
    const s = col.series;
    if (s.dtype !== "text" || s.dictionary === null) {
      throw new ValueError(
        `text column '${exprName}' carries no dictionary. ` +
        "Fix: pass the dictionary with the Series.");
    }
    return {
      codes: s.data as Int32Array,
      validity: s.validity,
      dict: [...s.dictionary],
    };
  }

  private _safeCodes(codes: Int32Array,
                     validity: Uint8Array | null): Int32Array {
    if (validity === null) return codes;
    const out = codes.slice();
    for (let i = 0; i < out.length; i++) if (!validity[i]) out[i] = 0;
    return out;
  }

  private _textResult(exprName: string, codes: Int32Array,
                      validity: Uint8Array | null,
                      dict: string[]): BindResult {
    const out = this._next("tp");
    this._emit(irSeries(out, codes, "int32", validity));
    return {
      node: out, dtype: "text",
      series: new Series(exprName, "text", codes, { validity, dictionary: dict }),
    };
  }

  private _textClean(exprName: string, col: Column, op: string): BindResult {
    if (col.dtype !== "text") {
      throw new ValueError(`${op} needs a TEXT column, '${exprName}' is ${col.dtype}`);
    }
    const st = this._textPrep(exprName, col);
    const fn = op === "str_upper" ? (v: string) => v.toUpperCase()
      : op === "str_lower" ? (v: string) => v.toLowerCase()
      : (v: string) => v.replace(/^[ \t\n\r\v\f]+|[ \t\n\r\v\f]+$/g, "");
    const newValues = st.dict.map(fn);
    if (newValues.every((v, i) => v === st.dict[i])) {
      return { node: col.node, dtype: "text", series: col.series };
    }
    const newDict = [...new Set(newValues)].sort(cmpCodePoint);
    const rank = new Map(newDict.map((v, i) => [v, i]));
    const remap = Int32Array.from(newValues, (v) => rank.get(v)!);
    const safe = this._safeCodes(st.codes, st.validity);
    const newCodes = new Int32Array(safe.length);
    for (let i = 0; i < safe.length; i++) newCodes[i] = remap[safe[i]];
    return this._textResult(exprName, newCodes, st.validity, newDict);
  }

  private _textFill(exprName: string, col: Column, value: unknown): BindResult {
    if (typeof value !== "string") {
      throw new ValueError(
        `fill_null on TEXT column '${exprName}' needs a string, got ` +
        `${typeof value}`);
    }
    const st = this._textPrep(exprName, col);
    if (st.validity === null) {
      return { node: col.node, dtype: "text", series: col.series };
    }
    const newDict = [...new Set([...st.dict, value])].sort(cmpCodePoint);
    const rank = new Map(newDict.map((v, i) => [v, i]));
    const vrank = rank.get(value)!;
    const remap = Int32Array.from(st.dict, (v) => rank.get(v)!);
    const safe = this._safeCodes(st.codes, st.validity);
    const newCodes = new Int32Array(safe.length);
    for (let i = 0; i < safe.length; i++) {
      newCodes[i] = st.validity[i] ? remap[safe[i]] : vrank;
    }
    return this._textResult(exprName, newCodes, null, newDict);
  }

  private _textCoalesce(exprName: string, col: Column,
                        other: Expr): BindResult {
    const st = this._textPrep(exprName, col);
    if (other.kind !== "col" || other.name === null) {
      throw new ValueError(
        `coalesce on TEXT column '${exprName}' needs the other side to be a ` +
        "column reference. Fix: derive('b2', ...) first.");
    }
    const ocol = this._col(other.name);
    if (ocol.dtype !== "text") {
      throw new ValueError(
        `coalesce on TEXT column '${exprName}' needs TEXT on the other side, ` +
        `'${other.name}' is ${ocol.dtype}`);
    }
    const ob = this._textPrep(other.name, ocol);
    const union = [...new Set([...st.dict, ...ob.dict])].sort(cmpCodePoint);
    const rank = new Map(union.map((v, i) => [v, i]));
    const ra = Int32Array.from(st.dict, (v) => rank.get(v)!);
    const rb = Int32Array.from(ob.dict, (v) => rank.get(v)!);
    const safeA = this._safeCodes(st.codes, st.validity);
    const safeB = this._safeCodes(ob.codes, ob.validity);
    const newCodes = new Int32Array(st.codes.length);
    const newValid = new Uint8Array(st.codes.length);
    let anyInvalid = false;
    for (let i = 0; i < newCodes.length; i++) {
      const aOk = st.validity === null || st.validity[i] !== 0;
      const bOk = ob.validity === null || ob.validity[i] !== 0;
      newCodes[i] = aOk
        ? (ra.length ? ra[safeA[i]] : 0)
        : (rb.length ? rb[safeB[i]] : 0);
      newValid[i] = aOk || bOk ? 1 : 0;
      if (newValid[i] === 0) anyInvalid = true;
    }
    return this._textResult(exprName, newCodes,
                            anyInvalid ? newValid : null, union);
  }

  private _textReplace(exprName: string, col: Column,
                       entries: [string, unknown][]): BindResult {
    const mapping = new Map<string, string | null>();
    for (const [k, v] of entries) {
      if (typeof v !== "string" && v !== null) {
        throw new ValueError(
          `replace on TEXT column '${exprName}' needs str or null values, ` +
          `got ${typeof v}`);
      }
      mapping.set(k, v);
    }
    const st = this._textPrep(exprName, col);
    const mapped = st.dict.map(
      (v) => (mapping.has(v) ? mapping.get(v)! : v));
    const newDict = [...new Set(mapped.filter(
      (m): m is string => m !== null))].sort(cmpCodePoint);
    const rank = new Map(newDict.map((v, i) => [v, i]));
    const remap = Int32Array.from(
      mapped, (m) => (m === null ? 0 : rank.get(m)!));
    const keep = mapped.map((m) => m !== null);
    const safe = this._safeCodes(st.codes, st.validity);
    const newCodes = new Int32Array(safe.length);
    const newValid = new Uint8Array(safe.length);
    let anyInvalid = false;
    for (let i = 0; i < safe.length; i++) {
      newCodes[i] = remap.length ? remap[safe[i]] : 0;
      const base = st.validity === null || st.validity[i] !== 0;
      const ok = base && keep[safe[i]];
      newValid[i] = ok ? 1 : 0;
      if (!ok) anyInvalid = true;
    }
    return this._textResult(exprName, newCodes,
                            anyInvalid ? newValid : st.validity, newDict);
  }

  private _strToNumber(
    exprName: string, col: Column,
    dtype: "int32" | "int64" | "float32" | "float64",
    errors: "raise" | "null",
  ): BindResult {
    if (col.dtype !== "text") {
      throw new ValueError(
        `str_to_number needs a TEXT column, '${exprName}' is ${col.dtype}`);
    }
    const st = this._textPrep(exprName, col);
    const d = st.dict.length;
    const ctor = bufferCtor(dtype);
    const parsed = new ctor(d) as
      Int32Array | BigInt64Array | Float32Array | Float64Array;
    const ok: boolean[] = new Array(d).fill(true);
    let firstBad: { rank: number; value: string; why: string } | null = null;
    for (let i = 0; i < d; i++) {
      try {
        const v = _parseNumber(st.dict[i], dtype);
        if (dtype === "int64") (parsed as BigInt64Array)[i] = v as bigint;
        else (parsed as Int32Array | Float32Array | Float64Array)[i] =
          v as number;
      } catch (e) {
        ok[i] = false;
        if (firstBad === null) {
          firstBad = { rank: i, value: st.dict[i], why: (e as Error).message };
        }
      }
    }
    if (firstBad !== null && errors === "raise") {
      let row = -1;
      for (let i = 0; i < st.codes.length; i++) {
        const valid = st.validity === null || st.validity[i] !== 0;
        if (valid && st.codes[i] === firstBad.rank) { row = i; break; }
      }
      throw new ValueError(
        `str_to_number: '${firstBad.value}' is not a ${dtype} ` +
        `(${firstBad.why}); dictionary rank ${firstBad.rank}, row ${row}. ` +
        "Fix: fix the value, trim it first, or pass errors='null'");
    }
    const safe = this._safeCodes(st.codes, st.validity);
    const outData = new ctor(safe.length) as
      Int32Array | BigInt64Array | Float32Array | Float64Array;
    const outValid = new Uint8Array(safe.length);
    let anyInvalid = false;
    for (let i = 0; i < safe.length; i++) {
      const base = st.validity === null || st.validity[i] !== 0;
      const good = base && ok[safe[i]];
      if (d) {
        if (dtype === "int64") (outData as BigInt64Array)[i] =
          (parsed as BigInt64Array)[safe[i]];
        else (outData as Int32Array | Float32Array | Float64Array)[i] =
          (parsed as Int32Array | Float32Array | Float64Array)[safe[i]];
      }
      outValid[i] = good ? 1 : 0;
      if (!good) anyInvalid = true;
    }
    const out = this._next("tn");
    this._emit(irSeries(out, outData, dtype, anyInvalid ? outValid : null));
    return { node: out, dtype };
  }

  private _constSeries(value: number | bigint, lane: LogicalDType): string {
    const arr = new (bufferCtor(lane))(1);
    if (lane === "int64") (arr as BigInt64Array)[0] = value as bigint;
    else (arr as Int32Array | Float32Array | Float64Array | Uint8Array)[0] =
      Number(value);
    const out = this._next("lit");
    this._emit(irSeries(out, arr, lane));
    return out;
  }

  private _bindFill(exprName: string, value: unknown): BindResult {
    const col = this._col(exprName);
    if (col.dtype === "text") return this._textFill(exprName, col, value);
    if (col.dtype === "timestamp") {
      const us = timestampUs(value);
      if (us === null) {
        throw new ValueError(
          `fill_null on timestamp column '${exprName}' needs a naive ` +
          "datetime scalar (Date or bigint us), got " + String(value));
      }
      const mask = this._next("nul");
      this._emit(irIsNull(mask, col.node));
      const lit = this._constSeries(us, "int64");
      const out = this._next("w");
      this._emit(irWhere(out, mask, lit, col.node));
      return { node: out, dtype: "timestamp" };
    }
    const ld = col.dtype;
    let lane: LogicalDType;
    if (ld === "bool") {
      if (typeof value !== "boolean") {
        throw new ValueError(
          `fill_null on a bool column needs a boolean, got ${typeof value}`);
      }
      lane = "bool";
    } else {
      if (typeof value !== "number") {
        throw new ValueError(
          `fill_null on ${ld} column '${exprName}' needs a number, got ` +
          typeof value);
      }
      lane = targetLane(ld, literalLane(value, ld));
    }
    const mask = this._next("nul");
    this._emit(irIsNull(mask, col.node));
    const lit = this._constSeries(
      ld === "bool" ? ((value as boolean) ? 1 : 0) : (value as number), lane);
    const src = lane === ld ? col.node : this._castNode(col.node, lane);
    const out = this._next("w");
    this._emit(irWhere(out, mask, lit, src));
    return { node: out, dtype: lane };
  }

  private _bindCoalesce(exprName: string, other: unknown): BindResult {
    const col = this._col(exprName);
    if (!(other instanceof Expr)) return this._bindFill(exprName, other);
    const ld = col.dtype;
    const rd = this.dtypeOf(other);
    if (ld === "text" || rd === "text") {
      return this._textCoalesce(exprName, col, other);
    }
    if (ld === "timestamp" || rd === "timestamp") {
      if (ld !== "timestamp" || rd !== "timestamp") {
        throw new ValueError(`coalesce mixes a timestamp (${ld}) with ${rd}`);
      }
      const mask = this._next("nul");
      this._emit(irIsNull(mask, col.node));
      const b = this._bind(other).node;
      const out = this._next("w");
      this._emit(irWhere(out, mask, b, col.node));
      return { node: out, dtype: "timestamp" };
    }
    const lane = targetLane(ld, rd);
    const a = this._bindLane(exprName, ld, lane);
    const b = this._bindLane(other, rd, lane);
    const mask = this._next("nul");
    this._emit(irIsNull(mask, a));
    const out = this._next("w");
    this._emit(irWhere(out, mask, b, a));
    return { node: out, dtype: lane };
  }

  private _bindReplace(exprName: string,
                       entries: [string, unknown][]): BindResult {
    const col = this._col(exprName);
    if (col.dtype === "text") return this._textReplace(exprName, col, entries);
    if (col.dtype === "timestamp") {
      throw new ValueError(
        `replace on timestamp column '${exprName}' is refused in v1: a map ` +
        "over instants needs an equality and a key grammar that is not " +
        "pinned yet. Fix: replace on the extracted component instead.");
    }
    if (col.seriesNode === undefined || col.node !== col.seriesNode
        || col.series === undefined || col.series === null) {
      throw new ValueError(
        `replace on column '${exprName}' after filter/sort/limit is not in ` +
        "this slice: values are read at bind time. Fix: apply it before " +
        "row-changing ops.");
    }
    const ld = col.dtype;
    const s = col.series;
    let lane: LogicalDType = ld;
    const mapping = new Map<string, number | bigint>();
    for (const [rawKey, v] of entries) {
      if (ld === "bool") {
        if (rawKey !== "true" && rawKey !== "false") {
          throw new ValueError(
            `replace on a bool column needs 'true'/'false' keys, got '${rawKey}'`);
        }
        if (typeof v !== "boolean") {
          throw new ValueError(
            `replace on a bool column needs boolean values, got ${typeof v}`);
        }
        mapping.set(rawKey, v ? 1 : 0);
        continue;
      }
      if (typeof v !== "number") {
        throw new ValueError(
          `replace on ${ld} column '${exprName}' needs numeric values, got ` +
          typeof v);
      }
      if (ld === "int64") {
        if (!/^[+-]?\d+$/.test(rawKey)) {
          throw new ValueError(
            `replace on int64 column '${exprName}' needs integer keys, got '${rawKey}'`);
        }
        const k = BigInt(rawKey.startsWith("+") ? rawKey.slice(1) : rawKey);
        if (!Number.isInteger(v)) {
          throw new ValueError(
            `replace on int64 column '${exprName}' needs integer values, got ${v}`);
        }
        mapping.set(k.toString(), BigInt(v));
      } else {
        const numKey = Number(rawKey);
        if (rawKey === "" || Number.isNaN(numKey)) {
          throw new ValueError(
            `replace on ${ld} column '${exprName}' needs numeric keys, got '${rawKey}'`);
        }
        mapping.set(String(numKey), v);
      }
      lane = resultType(lane, literalLane(v, lane));
    }
    const n = s.data.length;
    const outData = new (bufferCtor(lane))(n);
    for (let i = 0; i < n; i++) {
      const v = (s.data as unknown as (number | bigint)[])[i];
      const key = ld === "bool" ? ((v as number) ? "true" : "false")
        : typeof v === "bigint" ? v.toString() : String(v);
      const hit = mapping.get(key);
      if (lane === "int64") {
        (outData as BigInt64Array)[i] =
          hit === undefined ? BigInt(v as number) : BigInt(hit as number);
      } else {
        (outData as Int32Array | Float32Array | Float64Array | Uint8Array)[i] =
          hit === undefined ? Number(v) : Number(hit);
      }
    }
    const out = this._next("rp");
    this._emit(irSeries(out, outData, lane, s.validity));
    return { node: out, dtype: lane };
  }

  /** Shared execution: attaches the row-space dictionaries text needs. */
  private _execute(
    outputs: Record<string, { node: string; dtype: LogicalDType | null }>,
    nodes: IRNode[] = this.jobs(),
  ): Promise<Record<string, Series>> {
    if (this._executor === null) {
      return Promise.reject(new RuntimeError(
        "no executor is attached to this Chain. Fix: create the app with " +
        "`await nf.app()` so the WASM executor is loaded."));
    }
    const dictionaries = new Map<string, readonly string[]>();
    for (const name of this._order) {
      const col = this._cols.get(name)!;
      const dict = col.series?.dictionary ?? null;
      if (col.seriesNode !== undefined && dict !== null) {
        dictionaries.set(col.seriesNode, dict);
      }
    }
    return this._executor.execute(nodes, outputs, { dictionaries });
  }

  /** Async because it may execute the graph (Python `Chain.nrows` does). */
  nrows(): Promise<number> {
    return this.toTable().then((t) => t.nrows);
  }
}

export class RuntimeError extends Error {
  constructor(message: string) { super(message); this.name = "RuntimeError"; }
}

/** The expression factory: `app.c('x')`, mirroring Python's App. */
export class App {
  readonly executor: Executor | null;
  constructor(executor: Executor | null = null) { this.executor = executor; }

  c(name: string): Expr { return c(name); }

  query(table: Table): Chain { return Chain.fromTable(table, this.executor); }

  /** Release the executor's resources (terminates the Browser Worker). */
  close(): void { this.executor?.close?.(); }
}

export { irSeries, IRValidationError, ROLLING_AGG_CODE };
export type { RollingAgg };

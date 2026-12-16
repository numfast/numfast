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
import { c, Expr, exprKey, ROLLING_AGG_CODE, ValueError, type RollingAgg } from "./expr.js";
import {
  IRValidationError, irCompare, irCumsum, irFilter, irGather, irIsin, irIsNull,
  irMap, irMask, irReduce, irRollingAgg, irSeries, irShift, irSlice, irSort,
  irText, irWhere, type CmpOp, type IRNode, type MapFn, type MaskOp,
  type ReduceOp, type TextOp,
} from "./ir.js";
import type { Series } from "./series.js";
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
export type GroupAgg = "sum" | "count" | "mean" | "min" | "max" | "nunique";

/** One grouping request: key columns + measured aggregates. */
export interface GroupSpec {
  keys: string[];
  measures: { name: string; ops: GroupAgg[] }[];
}

interface Column {
  dtype: LogicalDType;
  node: string;
  series: Series;
  /** Id of the source `series` node (dictionary lookup anchor). */
  seriesNode?: string;
}

const _CMP_TO_IR: Record<string, CmpOp> = {
  eq: "==", ne: "!=", lt: "<", le: "<=", gt: ">", ge: ">=",
};
const _BIN_TO_IR: Record<string, MapFn> = {
  add: "add", sub: "sub", mul: "mul", truediv: "div", mod: "mod", pow: "pow",
};
//: The v0 aggregate set (Semantic/TableExpr plan.REDUCE_OPS).
const _REDUCE_OPS = new Set<ReduceOp>(
  ["sum", "count", "mean", "min", "max", "var", "std"]);
const _GROUP_AGGS = new Set<GroupAgg>(
  ["sum", "count", "mean", "min", "max", "nunique"]);

//: NumPy-compatible promotion for the five logical dtypes (design D).
const _PROMOTE: LogicalDType[] = [
  "bool", "int32", "int64", "float32", "float64",
];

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
  private _memo: Map<string, { node: string; dtype: LogicalDType | null }>;
  private readonly _space: number;
  private readonly _seq: { n: number };
  private readonly _executor: Executor | null;

  constructor(cols: Map<string, Column>, order: string[], jobs: IRNode[],
              memo: Map<string, { node: string; dtype: LogicalDType | null }>,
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

  /**
   * Decoded values of a SOURCE text column: dictionary string, or null for a
   * NULL row. This is the Python `_text_values` materialization (the text IR
   * nodes carry values, not codes); it is only legal while the column is
   * still its source node, which the caller checks.
   */
  private _textValues(s: Series): (string | null)[] {
    const dict = s.dictionary;
    if (dict === null) {
      throw new ValueError(
        `text column '${s.name}' carries no dictionary. ` +
        "Fix: pass the dictionary with the Series.");
    }
    const codes = s.data as Int32Array;
    const out: (string | null)[] = new Array(s.length);
    for (let i = 0; i < s.length; i++) {
      out[i] = s.isValid(i) ? dict[codes[i]] : null;
    }
    return out;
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
      case "isin": return "bool";
      default: return null; // bin: no declared dtype in v0
    }
  }

  // ------------------------------------------------------------------ bind

  private _bind(expr: Expr | string): { node: string; dtype: LogicalDType | null } {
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

  private _bindNew(expr: Expr): { node: string; dtype: LogicalDType | null } {
    switch (expr.kind) {
      case "col": {
        const col = this._col(expr.name!);
        return { node: col.node, dtype: col.dtype };
      }
      case "bin": {
        const [fn, left, right] = expr.arg as [string, Expr, Expr | number];
        const l = this._bind(left);
        const rightNode = right instanceof Expr ? this._bind(right).node : right;
        const out = this._next("m");
        this._emit(irMap(out, l.node, _BIN_TO_IR[fn], rightNode));
        return { node: out, dtype: null };
      }
      case "cmp": {
        const [fn, left, right] = expr.arg as [string, Expr, Expr | number | string];
        const l = this._bind(left);
        const op = _CMP_TO_IR[fn];
        const out = this._next("cmp");
        if (right instanceof Expr) {
          const r = this._bind(right);
          if (l.dtype === "text" || r.dtype === "text") {
            throw new ValueError(
              "text-to-text comparison is refused: the engine has no " +
              "collation (dictionary codes are ranks, not values)");
          }
          this._emit(irCompare(out, l.node, r.node, op));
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
        this._emit(irCompare(out, l.node, right, op));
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
        if (col.seriesNode === undefined || col.node !== col.seriesNode) {
          throw new ValueError(
            `text expression 'str_${op}' on column '${expr.name}' after ` +
            "filter/sort/limit is not in this slice: values are read from the " +
            "source column and the shared IR has no text materialization " +
            "node. Fix: apply text expressions before row-changing ops.");
        }
        const out = this._next("tx");
        this._emit(irText(out, this._textValues(col.series), op,
                          needle ?? undefined));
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
      case "where": {
        const [t, cond, f] = expr.arg as [Expr, Expr, Expr | number];
        const cd = this.dtypeOf(cond);
        if (cd !== "bool") {
          throw new ValueError(`where condition must be a boolean predicate, got ${cd}`);
        }
        const cn = this._bind(cond).node;
        const tn = this._bind(t).node;
        const fn = f instanceof Expr
          ? this._bind(f).node
          : this._emit(irSeries(this._next("lit"),
                                new Int32Array(this.nrowsHint).fill(Number(f)), "int32"));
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
        const s = this._bind(source as Expr).node;
        const out = this._next("sc");
        this._emit(op === "cumsum" ? irCumsum(out, s) : irShift(out, s, val as number));
        return { node: out, dtype: sd };
      }
      case "rolling": {
        const [agg, w, mp] = expr.arg as [number, number, number];
        const source = (expr.arg as unknown[]).length === 4
          ? (expr.arg as [number, number, number, Expr])[3] : expr.name!;
        const sd = this.dtypeOf(source);
        const od = sd === null ? null : rollingDtype(sd, agg);
        if (od === null) {
          throw new ValueError(
            `rolling needs an int32/int64/float32/float64 column, got ${sd}`);
        }
        const s = this._bind(source as Expr).node;
        const out = this._next("rw");
        this._emit(irRollingAgg(out, s, agg, w, mp));
        return { node: out, dtype: od };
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
    const { node, dtype } = this._bind(expr);
    const cols = new Map(this._cols);
    cols.set(name, { dtype: dtype as LogicalDType, node,
                     series: null as unknown as Series });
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
  ): Promise<Chain> {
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
      if (kc.dtype !== "int32" && kc.dtype !== "int64" && kc.dtype !== "text") {
        throw new ValueError(
          `group: key column '${k}' has dtype ${kc.dtype}; v1 keys must be ` +
          "integer or text");
      }
    }
    if (aggs === null || typeof aggs !== "object"
        || Object.keys(aggs).length === 0) {
      throw new ValueError(
        "group: aggs must be a non-empty {col: (ops,)} object");
    }
    const measures: { name: string; ops: GroupAgg[] }[] = [];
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
      measures.push({ name, ops });
    }
    const table = await this.toTable();
    if (this._executor === null || this._executor.group === undefined) {
      throw new RuntimeError(
        "this executor has no group capability. Fix: use the WASM executor " +
        "(`await nf.app()`), or a backend that implements group().");
    }
    const grouped = await this._executor.group(table, {
      keys: keyNames, measures,
    });
    return Chain.fromTable(grouped, this._executor);
  }

  // ---------------------------------------------------------------- terminal

  /**
   * Async terminal (owner decision 3): ALWAYS a Promise, whatever the backend.
   * Never throws synchronously - validation failures reject too.
   */
  toTable(): Promise<Table> {
    try {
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
               col?: string): Promise<bigint | number | boolean | null> {
    if (!_REDUCE_OPS.has(op)) {
      throw new ValueError(
        `unknown reduce op '${op}': use one of ${[..._REDUCE_OPS].join(", ")}`);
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
    const jobs = [...this._jobs, irReduce(out, target.node, op, true, 0)];
    const bufs = await this._execute(
      { __reduce__: { node: out, dtype: null } }, jobs);
    const s = bufs.__reduce__;
    if (s === undefined || s.length === 0) return null;
    return s.get(0) as bigint | number | boolean | null;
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

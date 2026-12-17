// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Expression tree and its STRUCTURAL key.
 *
 * `exprKey` is the memo key of the chain, so it must carry everything that can
 * change the bound node - including the SOURCE column of a scan/rolling, which
 * lives in `name` (flat) or `arg[3]` (nested) and appears in neither
 * `toString()` nor any generic repr. A repr-keyed memo once handed
 * `c('a').rolling(...)` back for `c('b').rolling(...)`: a silent wrong answer
 * (fixed in Python commit 3623d58; this is the TS side of the same rule).
 */

export type ExprKind =
  | "col" | "bin" | "cmp" | "logic" | "where" | "scan" | "rolling"
  | "expanding" | "ewm"
  | "null" | "text" | "isin" | "cast" | "dt" | "dt_offset"
  | "cleantext" | "fill" | "coalesce" | "replace" | "tonum";

export type BinFn = "add" | "sub" | "mul" | "truediv" | "mod" | "pow";
export type CmpFn = "eq" | "ne" | "lt" | "le" | "gt" | "ge";
export type RollingAgg = "sum" | "mean" | "min" | "max" | "stddev";

/** Calendar fields dtExtract answers (mirrors Semantic/IR). */
export const DT_COMPONENTS = [
  "year", "month", "day", "hour", "minute", "second",
] as const;
export type DatetimeComponent = typeof DT_COMPONENTS[number];

/** Duration unit -> microseconds (all exact multiples of the stored unit). */
export const DT_UNITS: Record<string, number> = {
  s: 1_000_000, ms: 1_000, us: 1, min: 60_000_000, h: 3_600_000_000,
  d: 86_400_000_000,
};

/** Scalar a comparison accepts (timestamps take bigint us or a Date). */
export type CmpScalar = Expr | number | string | boolean | bigint | Date;

/** agg name -> ABI v2 typed code (mirrors IR ROLLING_AGG_CODE). */
export const ROLLING_AGG_CODE: Record<RollingAgg, number> = {
  sum: 0, mean: 1, min: 2, max: 3, stddev: 4,
};

let _anon = 0;

export class Expr {
  readonly kind: ExprKind;
  readonly name: string | null;
  readonly arg: unknown;
  /** Stable identity for chains that hold expressions in maps. */
  readonly id: number;

  constructor(kind: ExprKind, name: string | null, arg: unknown) {
    this.kind = kind;
    this.name = name;
    this.arg = arg;
    this.id = _anon++;
  }

  toString(): string {
    return `Expr(${this.kind}${this.name === null ? "" : " " + this.name})`;
  }

  // -- arithmetic -----------------------------------------------------
  add(o: Expr | number | boolean | bigint): Expr { return _bin("add", this, o); }
  sub(o: Expr | number | boolean | bigint): Expr { return _bin("sub", this, o); }
  mul(o: Expr | number | boolean | bigint): Expr { return _bin("mul", this, o); }
  truediv(o: Expr | number | boolean | bigint): Expr { return _bin("truediv", this, o); }
  mod(o: Expr | number | boolean | bigint): Expr { return _bin("mod", this, o); }
  pow(o: Expr | number | boolean | bigint): Expr { return _bin("pow", this, o); }

  // -- comparison -----------------------------------------------------
  eq(o: CmpScalar): Expr { return _cmp("eq", this, o); }
  ne(o: CmpScalar): Expr { return _cmp("ne", this, o); }
  lt(o: CmpScalar): Expr { return _cmp("lt", this, o); }
  le(o: CmpScalar): Expr { return _cmp("le", this, o); }
  gt(o: CmpScalar): Expr { return _cmp("gt", this, o); }
  ge(o: CmpScalar): Expr { return _cmp("ge", this, o); }

  // -- logic / null ---------------------------------------------------
  and_(o: Expr): Expr { return new Expr("logic", null, ["and", this, o]); }
  or_(o: Expr): Expr { return new Expr("logic", null, ["or", this, o]); }
  not_(): Expr { return new Expr("logic", null, ["not", this, null]); }
  isNull(): Expr { return new Expr("null", this._sourceName(), null); }

  // -- conditional ----------------------------------------------------
  where(cond: Expr, other: Expr | number): Expr {
    return new Expr("where", null, [this, cond, other]);
  }

  /**
   * Explicit lane cast (S14 arithmetic-promotion contract). The conversion is
   * the Rust `nf_cast_*` one (NumPy astype): int->int wraps, int->float rounds
   * to nearest even, float->int truncates toward zero (NaN/Inf -> INT_MIN),
   * anything->bool is `v != 0`. TEXT is refused: a text column executes as
   * int32 dictionary codes and codes are ranks, not values.
   */
  cast(dtype: "int32" | "int64" | "float32" | "float64" | "bool"): Expr {
    return new Expr("cast", null, [this, dtype]);
  }

  // -- positional -----------------------------------------------------
  cumsum(): Expr { return _scan("cumsum", null, this); }
  shift(periods: number): Expr { return _scan("shift", periods, this); }

  // -- datetime (S14 Block 3) ------------------------------------------
  /** Calendar field of a timestamp column (see S14_B3_DATETIME_CONTRACT). */
  dtExtract(component: DatetimeComponent): Expr {
    if (!DT_COMPONENTS.includes(component)) {
      throw new ValueError(
        `dt_extract component must be one of ${DT_COMPONENTS.join(",")}, ` +
        `got '${component}'`);
    }
    return new Expr("dt", null, [component, this]);
  }

  /** Shift a timestamp by amount * unit (negative subtracts). */
  dtOffset(amount: number, unit: string): Expr {
    if (!Number.isInteger(amount)) {
      throw new ValueError(`dt_offset amount must be an int, got ${amount}`);
    }
    const mult = DT_UNITS[unit];
    if (mult === undefined) {
      throw new ValueError(
        `dt_offset unit must be one of ${Object.keys(DT_UNITS).join(",")}, ` +
        `got '${unit}'`);
    }
    const us = BigInt(amount) * BigInt(mult);
    if (us < -(2n ** 63n) || us > 2n ** 63n - 1n) {
      throw new ValueError(`dt_offset ${amount} ${unit} does not fit int64`);
    }
    return new Expr("dt_offset", null, [us, this]);
  }

  rolling(agg: RollingAgg, window: number, minPeriods?: number,
          partitionBy?: string): Expr {
    if (!(agg in ROLLING_AGG_CODE)) {
      throw new ValueError(
        `rolling agg must be one of ${Object.keys(ROLLING_AGG_CODE)}, got '${agg}'`);
    }
    if (!Number.isInteger(window) || window < 1) {
      throw new ValueError(`rolling window must be an int >= 1, got ${window}`);
    }
    const mp = minPeriods ?? window;
    if (!Number.isInteger(mp) || mp < 1 || mp > window) {
      throw new ValueError(`rolling min_periods must be in [1, window], got ${mp}`);
    }
    return _rolling(ROLLING_AGG_CODE[agg], window, mp, this,
                    _partition(partitionBy, "rolling"));
  }

  expanding(agg: RollingAgg, minPeriods = 1, partitionBy?: string): Expr {
    if (!(agg in ROLLING_AGG_CODE)) {
      throw new ValueError(
        `expanding agg must be one of ${Object.keys(ROLLING_AGG_CODE)}, got '${agg}'`);
    }
    if (!Number.isInteger(minPeriods) || minPeriods < 1) {
      throw new ValueError(
        `expanding min_periods must be an int >= 1, got ${minPeriods}`);
    }
    return _expanding(ROLLING_AGG_CODE[agg], minPeriods, this,
                      _partition(partitionBy, "expanding"));
  }

  ewm(alpha: number | null = null, span: number | null = null,
      adjust = true, minPeriods = 0): Expr {
    if ((alpha === null) === (span === null)) {
      throw new ValueError(
        `ewm needs exactly one of alpha or span, got alpha=${alpha} span=${span}`);
    }
    let a: number;
    if (span !== null) {
      if (!Number.isInteger(span) || span < 1) {
        throw new ValueError(`ewm span must be an int >= 1, got ${span}`);
      }
      a = 2 / (span + 1);
    } else {
      a = alpha as number;
      if (!(a > 0 && a <= 1)) {
        throw new ValueError(`ewm alpha must be in (0, 1], got ${alpha}`);
      }
    }
    if (!Number.isInteger(minPeriods) || minPeriods < 0) {
      throw new ValueError(`ewm min_periods must be an int >= 0, got ${minPeriods}`);
    }
    return new Expr("ewm", null, [a, adjust, minPeriods, this]);
  }

  // -- text -------------------------------------------------------------
  // The five ops the shared `nf_text_*` kernels really implement. Values are
  // exact code points: no collation, no locale, no case folding.
  strLen(): Expr { return new Expr("text", this._textSource(), ["length", null]); }
  strContains(substr: string): Expr {
    return new Expr("text", this._textSource(), ["contains", _needle(substr, "substr")]);
  }
  strStartsWith(prefix: string): Expr {
    return new Expr("text", this._textSource(), ["startswith", _needle(prefix, "prefix")]);
  }
  strEndsWith(suffix: string): Expr {
    return new Expr("text", this._textSource(), ["endswith", _needle(suffix, "suffix")]);
  }
  strEq(value: string): Expr {
    return new Expr("text", this._textSource(), ["equals", _needle(value, "value")]);
  }

  // -- data preparation (S14 Block 5, S14_B5_DATA_PREP_CONTRACT) --------
  /** NULL becomes `value` (see the contract for the per-lane typing). */
  fillNull(value: unknown): Expr {
    if (value === null || value === undefined) {
      throw new ValueError(
        "fill_null(None) is refused: filling NULL with NULL is a no-op " +
        "spelled as an operation. Fix: pass a real value.");
    }
    return new Expr("fill", this._sourceName("fill_null()"), value);
  }

  /** First non-NULL of this column and `other` (column ref or scalar). */
  coalesce(other: Expr | unknown): Expr {
    if (other === null || other === undefined) {
      throw new ValueError(
        "coalesce(None) is refused: a NULL fallback can never be the first " +
        "non-NULL. Fix: pass a column or a value.");
    }
    return new Expr("coalesce", this._sourceName("coalesce()"), other);
  }

  /** One value map old -> new (never a chain per value). */
  replace(mapping: Record<string | number, unknown>): Expr {
    const name = this._sourceName("replace()");
    if (mapping === null || typeof mapping !== "object" || Array.isArray(mapping)) {
      throw new ValueError(
        `replace needs a mapping object, got ${typeof mapping}. ` +
        "Fix: c('x').replace({1: 10, 2: 20}).");
    }
    const entries = Object.entries(mapping);
    if (entries.length === 0) {
      throw new ValueError(
        "replace({}) is refused: an empty map is a mistake, not an identity " +
        "operation. Fix: pass at least one entry.");
    }
    return new Expr("replace", name, entries);
  }

  /** TEXT upper-case (Unicode case mapping; ASCII exact across runtimes). */
  strUpper(): Expr { return new Expr("cleantext", this._textSource(), ["str_upper", null]); }
  /** TEXT lower-case (Unicode case mapping; ASCII exact across runtimes). */
  strLower(): Expr { return new Expr("cleantext", this._textSource(), ["str_lower", null]); }
  /** Strip ASCII whitespace from both ends. */
  strTrim(): Expr { return new Expr("cleantext", this._textSource(), ["str_trim", null]); }

  /**
   * Parse TEXT as numbers with a stated grammar and failure rule.
   *
   * The whole value must match (no surrounding whitespace): int lanes
   * `[+-]?[0-9]+`; float lanes
   * `[+-]?([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][+-]?[0-9]+)?`. `errors="raise"`
   * names the first bad value and a row; `errors="null"` answers NULL there.
   */
  strToNumber(dtype: "int32" | "int64" | "float32" | "float64" = "float64",
              errors: "raise" | "null" = "raise"): Expr {
    if (!["int32", "int64", "float32", "float64"].includes(dtype)) {
      throw new ValueError(
        `str_to_number dtype must be one of int32/int64/float32/float64, got '${dtype}'`);
    }
    if (errors !== "raise" && errors !== "null") {
      throw new ValueError(
        `str_to_number errors must be 'raise' or 'null', got '${errors}'`);
    }
    return new Expr("tonum", this._textSource(), [dtype, errors]);
  }

  // -- set membership ---------------------------------------------------
  /**
   * Point membership of this TEXT column in a collection of str.
   *
   * The needles are a SET: duplicates collapse and order is irrelevant, so
   * the expression stores the canonical sorted-unique form (code-point
   * order) and `isin(["b","a","a"])` is the SAME expression as
   * `isin(["a","b"])` - same `exprKey`, same memo slot, same IR node.
   *
   * Refused by name: a bare string (it is a sequence of characters), a NULL
   * needle (SQL `IN (NULL)` would make non-matches UNKNOWN - a second 3VL
   * rule on the needle side), a non-str needle, a Series of needles (that is
   * column-vs-column membership: `lookup`/`join`), a non-iterable scalar and
   * a derived-expression operand (only a column reference has a dictionary).
   */
  isin(values: Iterable<string>): Expr {
    if (this.kind !== "col" || this.name === null) {
      throw new ValueError(
        `isin needs a column reference, got ${this.toString()}: the operand ` +
        "would be silently ignored. Fix: derive('s', ...) first, then " +
        "c('s').isin([...]).");
    }
    if (typeof values === "string") {
      throw new ValueError(
        `isin on column '${this.name}' got the bare string '${values}': a ` +
        "str is a sequence of characters, so it would split into " +
        `[${[...values].slice(0, 8).map((x) => `'${x}'`).join(",")}]. ` +
        `Fix: pass a list, e.g. isin(['${values}']).`);
    }
    if (_isSeriesLike(values)) {
      throw new ValueError(
        `isin on column '${this.name}' got a Series of needles: v0 does not ` +
        "convert a Series to an iterable of values (that would hide an " +
        "expensive materialization and the row-space question). Fix: use " +
        "lookup/join for column membership, or pass literal str needles.");
    }
    const it = (values as unknown as { [Symbol.iterator]?: unknown })
      ?.[Symbol.iterator];
    if (typeof it !== "function") {
      throw new ValueError(
        `isin on column '${this.name}' needs an iterable of str, got ` +
        `${_describe(values)}. Fix: pass a list of strings.`);
    }
    const raw = [...values] as unknown[];
    if (raw.length === 0) {
      throw new ValueError(
        `isin on column '${this.name}' got an empty needle list. ` +
        "Fix: pass at least one value, or drop the predicate.");
    }
    const set = new Set<string>();
    raw.forEach((v, i) => {
      if (v === null || v === undefined) {
        throw new ValueError(
          `isin on column '${this.name}' got a NULL needle (${String(v)}). ` +
          "A NULL needle is refused: SQL IN (NULL) is UNKNOWN for " +
          "non-matches and this predicate never propagates needle " +
          "NULL-ness. Fix: drop it, or test it with isNull().");
      }
      if (typeof v !== "string") {
        throw new ValueError(
          `isin on text column '${this.name}' needs str values, got ` +
          `${typeof v} (needle ${i}). v0 lowers isin through the dictionary ` +
          "path only. Fix: pass str values.");
      }
      set.add(v);
    });
    return new Expr("isin", this.name, [...set].sort(cmpCodePoint));
  }

  private _textSource(): string {
    if (this.kind !== "col" || this.name === null) {
      throw new ValueError(
        "text expressions need a column reference (nf.c('col').strLen())");
    }
    return this.name;
  }

  private _sourceName(verb = "is_null()"): string {
    if (this.kind !== "col" || this.name === null) {
      throw new ValueError(`${verb} needs a column reference`);
    }
    return this.name;
  }
}

export class ValueError extends Error {
  constructor(message: string) { super(message); this.name = "ValueError"; }
}

export function c(name: string): Expr {
  if (!name) throw new ValueError("column reference needs a non-empty name");
  return new Expr("col", name, null);
}

function _operand(o: Expr | number | string | boolean | bigint): Expr | number | string | boolean | bigint {
  return o instanceof Expr ? o : o;
}

/** A text needle must be a str literal (the Python IR ctor's rule). */
function _needle(v: unknown, label: string): string {
  if (typeof v !== "string") {
    throw new ValueError(`text ${label} must be a string, got ${typeof v}`);
  }
  return v;
}

function _bin(fn: BinFn, left: Expr, right: Expr | number | boolean | bigint): Expr {
  return new Expr("bin", null, [fn, left, _operand(right)]);
}

function _cmp(fn: CmpFn, left: Expr, right: CmpScalar): Expr {
  return new Expr("cmp", null, [fn, left, right]);
}

function _scan(op: "cumsum" | "shift", value: number | null, src: Expr): Expr {
  if (src.kind === "col") return new Expr("scan", src.name, [op, value]);
  return new Expr("scan", null, [op, value, src]);
}

function _rolling(agg: number, window: number, mp: number, src: Expr,
                  part: string | null = null): Expr {
  if (part === null) {
    if (src.kind === "col") return new Expr("rolling", src.name, [agg, window, mp]);
    return new Expr("rolling", null, [agg, window, mp, src]);
  }
  const slot = src.kind === "col" ? src.name : src;
  return new Expr("rolling", src.kind === "col" ? src.name : null,
                  [agg, window, mp, slot, part]);
}

function _expanding(agg: number, mp: number, src: Expr,
                    part: string | null = null): Expr {
  if (part === null) {
    if (src.kind === "col") return new Expr("expanding", src.name, [agg, mp]);
    return new Expr("expanding", null, [agg, mp, src]);
  }
  const slot = src.kind === "col" ? src.name : src;
  return new Expr("expanding", src.kind === "col" ? src.name : null,
                  [agg, mp, slot, part]);
}

function _partition(part: string | undefined, what: string): string | null {
  if (part === undefined || part === null) return null;
  if (typeof part !== "string" || part.length === 0) {
    throw new ValueError(`${what} partition_by must be a column name, got ${part}`);
  }
  return part;
}

// ------------------------------------------------------------- keys

/** Compare strings by CODE POINT (the order Python/UTF-8 uses). */
export function cmpCodePoint(a: string, b: string): number {
  const ia = a[Symbol.iterator]();
  const ib = b[Symbol.iterator]();
  for (;;) {
    const x = ia.next();
    const y = ib.next();
    if (x.done || y.done) return x.done === y.done ? 0 : x.done ? -1 : 1;
    const cx = x.value.codePointAt(0)!;
    const cy = y.value.codePointAt(0)!;
    if (cx !== cy) return cx - cy;
  }
}

/**
 * A Series-like needle collection: `list(series)` is not the intended use and
 * the runtime type is not imported here (Expr stays engine-agnostic).
 */
function _isSeriesLike(v: unknown): boolean {
  if (v === null || typeof v !== "object") return false;
  const o = v as Record<string, unknown>;
  return typeof o.length === "number" && "data" in o && "validity" in o
    && "dictionary" in o && "dtype" in o;
}

function _describe(v: unknown): string {
  if (v === null) return "null";
  if (Array.isArray(v)) return "array";
  return typeof v;
}

function _operandKey(v: unknown): string {
  if (v instanceof Expr) return exprKey(v);
  if (v === null) return "null";
  if (v instanceof Date) return `date:${v.getTime()}`;
  return `${typeof v}:${String(v)}`;
}

/** Structural memo key: identical expression -> identical key, never else. */
export function exprKey(e: Expr): string {
  switch (e.kind) {
    case "col":
      return `col:${e.name}`;
    case "bin": {
      const [fn, l, r] = e.arg as [BinFn, Expr, unknown];
      return `bin:${fn}:${exprKey(l)}:${_operandKey(r)}`;
    }
    case "cmp": {
      const [fn, l, r] = e.arg as [CmpFn, Expr, unknown];
      return `cmp:${fn}:${exprKey(l)}:${_operandKey(r)}`;
    }
    case "logic": {
      const [op, a, b] = e.arg as [string, Expr, Expr | null];
      return `logic:${op}:${exprKey(a)}:${b === null ? "-" : exprKey(b)}`;
    }
    case "where": {
      const [t, cond, f] = e.arg as [Expr, Expr, Expr | number];
      return `where:${exprKey(t)}:${exprKey(cond)}:${_operandKey(f)}`;
    }
    case "scan": {
      const [op, val] = e.arg as [string, number | null];
      const source = (e.arg as unknown[]).length === 3
        ? (e.arg as [string, number | null, Expr])[2] : e.name!;
      return `scan:${op}:${_operandKey(val)}:${_sourceKey(source)}`;
    }
    case "rolling": {
      const [agg, w, mp] = e.arg as [number, number, number];
      const rest = (e.arg as unknown[]).slice(3);
      const source = rest.length ? rest[0] as Expr | string : e.name!;
      const part = rest.length > 1 ? `:p${rest[1] as string}` : "";
      return `rolling:${agg}:${w}:${mp}:${_sourceKey(source)}${part}`;
    }
    case "expanding": {
      const [agg, mp] = e.arg as [number, number];
      const rest = (e.arg as unknown[]).slice(2);
      const source = rest.length ? rest[0] as Expr | string : e.name!;
      const part = rest.length > 1 ? `:p${rest[1] as string}` : "";
      return `expanding:${agg}:${mp}:${_sourceKey(source)}${part}`;
    }
    case "ewm": {
      const [alpha, adjust, mp, src] = e.arg as [number, boolean, number, Expr];
      return `ewm:${alpha}:${adjust}:${mp}:${exprKey(src)}`;
    }
    case "null":
      return `null:${e.name}`;
    case "text": {
      const [op, needle] = e.arg as [string, string | null];
      return `text:${op}:${needle === null ? "-" : `s:${needle}`}:${e.name}`;
    }
    case "isin": {
      // The needle list is canonical (sorted unique) and JSON-encoded so no
      // separator inside a needle can collide with the list structure.
      return `isin:${e.name}:${JSON.stringify(e.arg)}`;
    }
    case "cast": {
      const [src, dtype] = e.arg as [Expr, string];
      return `cast:${dtype}:${exprKey(src)}`;
    }
    case "dt": {
      const [component, src] = e.arg as [string, Expr];
      return `dt:${component}:${exprKey(src)}`;
    }
    case "dt_offset": {
      const [us, src] = e.arg as [bigint, Expr];
      return `dt_offset:${us.toString()}:${exprKey(src)}`;
    }
    case "cleantext": {
      const [op] = e.arg as [string, null];
      return `cleantext:${op}:${e.name}`;
    }
    case "fill":
      return `fill:${e.name}:${_operandKey(e.arg)}`;
    case "coalesce":
      return `coalesce:${e.name}:${_operandKey(e.arg)}`;
    case "replace": {
      const entries = e.arg as [string, unknown][];
      const canon = entries
        .map(([k, v]) => [typeof k, k, typeof v, String(v)] as const)
        .sort((a, b) => (JSON.stringify(a) < JSON.stringify(b) ? -1 : 1));
      return `replace:${e.name}:${JSON.stringify(canon)}`;
    }
    case "tonum": {
      const [dt, errs] = e.arg as [string, string];
      return `tonum:${e.name}:${dt}:${errs}`;
    }
  }
}

function _sourceKey(source: Expr | string): string {
  return source instanceof Expr ? exprKey(source) : `col:${source}`;
}

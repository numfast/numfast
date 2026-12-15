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
  | "null" | "reduce" | "text";

export type BinFn = "add" | "sub" | "mul" | "truediv" | "mod" | "pow";
export type CmpFn = "eq" | "ne" | "lt" | "le" | "gt" | "ge";
export type RollingAgg = "sum" | "mean" | "min" | "max" | "stddev";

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
  add(o: Expr | number): Expr { return _bin("add", this, o); }
  sub(o: Expr | number): Expr { return _bin("sub", this, o); }
  mul(o: Expr | number): Expr { return _bin("mul", this, o); }
  truediv(o: Expr | number): Expr { return _bin("truediv", this, o); }
  mod(o: Expr | number): Expr { return _bin("mod", this, o); }
  pow(o: Expr | number): Expr { return _bin("pow", this, o); }

  // -- comparison -----------------------------------------------------
  eq(o: Expr | number | string): Expr { return _cmp("eq", this, o); }
  ne(o: Expr | number | string): Expr { return _cmp("ne", this, o); }
  lt(o: Expr | number | string): Expr { return _cmp("lt", this, o); }
  le(o: Expr | number | string): Expr { return _cmp("le", this, o); }
  gt(o: Expr | number | string): Expr { return _cmp("gt", this, o); }
  ge(o: Expr | number | string): Expr { return _cmp("ge", this, o); }

  // -- logic / null ---------------------------------------------------
  and_(o: Expr): Expr { return new Expr("logic", null, ["and", this, o]); }
  or_(o: Expr): Expr { return new Expr("logic", null, ["or", this, o]); }
  not_(): Expr { return new Expr("logic", null, ["not", this, null]); }
  isNull(): Expr { return new Expr("null", this._sourceName(), null); }

  // -- conditional ----------------------------------------------------
  where(cond: Expr, other: Expr | number): Expr {
    return new Expr("where", null, [this, cond, other]);
  }

  // -- positional -----------------------------------------------------
  cumsum(): Expr { return _scan("cumsum", null, this); }
  shift(periods: number): Expr { return _scan("shift", periods, this); }

  rolling(agg: RollingAgg, window: number, minPeriods?: number): Expr {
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
    return _rolling(ROLLING_AGG_CODE[agg], window, mp, this);
  }

  reduce(op: string): Expr { return new Expr("reduce", null, [this, op]); }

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

  private _textSource(): string {
    if (this.kind !== "col" || this.name === null) {
      throw new ValueError(
        "text expressions need a column reference (nf.c('col').strLen())");
    }
    return this.name;
  }

  private _sourceName(): string {
    if (this.kind !== "col" || this.name === null) {
      throw new ValueError("is_null() needs a column reference");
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

function _operand(o: Expr | number | string | boolean): Expr | number | string | boolean {
  return o instanceof Expr ? o : o;
}

/** A text needle must be a str literal (the Python IR ctor's rule). */
function _needle(v: unknown, label: string): string {
  if (typeof v !== "string") {
    throw new ValueError(`text ${label} must be a string, got ${typeof v}`);
  }
  return v;
}

function _bin(fn: BinFn, left: Expr, right: Expr | number): Expr {
  return new Expr("bin", null, [fn, left, _operand(right)]);
}

function _cmp(fn: CmpFn, left: Expr, right: Expr | number | string): Expr {
  return new Expr("cmp", null, [fn, left, _operand(right)]);
}

function _scan(op: "cumsum" | "shift", value: number | null, src: Expr): Expr {
  if (src.kind === "col") return new Expr("scan", src.name, [op, value]);
  return new Expr("scan", null, [op, value, src]);
}

function _rolling(agg: number, window: number, mp: number, src: Expr): Expr {
  if (src.kind === "col") return new Expr("rolling", src.name, [agg, window, mp]);
  return new Expr("rolling", null, [agg, window, mp, src]);
}

// ------------------------------------------------------------- keys

function _operandKey(v: unknown): string {
  if (v instanceof Expr) return exprKey(v);
  if (v === null) return "null";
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
      const source = (e.arg as unknown[]).length === 4
        ? (e.arg as [number, number, number, Expr])[3] : e.name!;
      return `rolling:${agg}:${w}:${mp}:${_sourceKey(source)}`;
    }
    case "null":
      return `null:${e.name}`;
    case "reduce": {
      const [src, op] = e.arg as [Expr, string];
      return `reduce:${op}:${exprKey(src)}`;
    }
    case "text": {
      const [op, needle] = e.arg as [string, string | null];
      return `text:${op}:${needle === null ? "-" : `s:${needle}`}:${e.name}`;
    }
  }
}

function _sourceKey(source: Expr | string): string {
  return source instanceof Expr ? exprKey(source) : `col:${source}`;
}

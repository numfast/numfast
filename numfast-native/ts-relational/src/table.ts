// Copyright (c) 2026 NumFast
// SPDX-License-Identifier: AGPL-3.0-only
/** A named set of columns; buffers are owned by the caller (design section D4). */
import { ValueError, Series } from "./series.js";

export interface ColumnSchema {
  name: string;
  dtype: Series["dtype"];
  nullable: boolean;
}

export class Table {
  private readonly _cols: Map<string, Series>;
  private readonly _order: string[];

  constructor(columns: Record<string, Series> | Map<string, Series>) {
    const entries = columns instanceof Map ? [...columns.entries()]
      : Object.entries(columns);
    if (entries.length === 0) throw new ValueError("table needs at least one column");
    this._cols = new Map();
    this._order = [];
    let n: number | null = null;
    for (const [name, s] of entries) {
      if (s.name !== name) {
        throw new ValueError(
          `table column key '${name}' != series name '${s.name}'`);
      }
      if (n === null) n = s.length;
      else if (s.length !== n) {
        throw new ValueError(
          `table column '${name}' has ${s.length} rows, expected ${n}`);
      }
      this._cols.set(name, s);
      this._order.push(name);
    }
  }

  get nrows(): number { return this._cols.get(this._order[0])!.length; }

  get schema(): ColumnSchema[] {
    return this._order.map((name) => {
      const s = this._cols.get(name)!;
      return { name, dtype: s.dtype, nullable: s.validity !== null };
    });
  }

  names(): string[] { return [...this._order]; }

  column(name: string): Series {
    const s = this._cols.get(name);
    if (s === undefined) {
      throw new ValueError(`no column '${name}' (have ${this._order.join(", ")})`);
    }
    return s;
  }

  /** The stored series (alias) - documented; call `series.copy()` for a snapshot. */
  toColumns(): Record<string, Series> {
    const out: Record<string, Series> = {};
    for (const name of this._order) out[name] = this._cols.get(name)!;
    return out;
  }

  /** Snapshot copy of every column. */
  copy(): Table {
    const cols: Record<string, Series> = {};
    for (const name of this._order) cols[name] = this._cols.get(name)!.copy();
    return new Table(cols);
  }
}

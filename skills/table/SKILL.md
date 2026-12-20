---
name: numfast-table
description: Table and relational work in NumFast - filter, derive, group, composite group, join, sort, limit. Use for groupby/join/sort tasks and for deciding a key representation.
license: AGPL-3.0-only
---

# Table and relational work

Read `skills/numfast/SKILL.md` first; this adds the table-specific rules.

## Shape of a table program

```python
import numfast as nf
t = nf.from_pandas(frame)              # or from_arrow / from_numpy(2-D) / from_csv
out = (t.query()
        .filter(nf.app().c("units") > 2)
        .derive("gross", nf.app().c("units") * nf.app().c("price"))
        .sort("gross", desc=True)
        .limit(10)
        .compile())                    # -> Table
```

`jobs()` / `explain()` show the IR, but a chain returned by `group()` is a
new chain built from the materialised result: `jobs() == []` there. To count
traversals, wrap `kernel.alias["ir_groupby_multi"]`.

## Group

- one key column, or a list of key columns (composite: sum/count/mean only,
  no NULL keys, no float keys);
- aggregates are `sum`, `count`, `mean`, `min`, `max` (`var`/`std` are also
  accepted by the implementation but are not in the documented six;
  `nunique` is integer-only);
- the output key sorts ascending; a group with no valid value answers 0.

Contract: `contracts/tabular/group.json`.

## Join

`nf.join(left_keys, left_values, right_keys, right_values, how=...)` is the
package-boundary spelling (no `Chain.join`): keys are a Series or a list of
Series, payloads are int32, TEXT keys need their dictionary, invalid rows
never match, and a non-unique build side fans out many-to-many. `how` is
inner/left/right/outer/semi/anti.

## Sort

`s.sort(*keys, desc=False)` - one desc flag for all keys, stable, NULLs last
in both directions. A tie order is not a contract across planner paths.

## Key representation

INT32 is the logical value lane. Codes are ranks, not values: never aggregate
over a TEXT measure. To group by several columns cheaply, `group([...])` uses
the tuple path; packing keys yourself (`id1 * 1000003 + id2`) is the
documented alternative when you need the single-key aggregates.

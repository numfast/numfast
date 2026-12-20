---
name: numfast-series
description: Series and time-series work in NumFast - rolling, expanding, ewm, shift, cumsum, casts and reductions, with their NULL rules.
license: AGPL-3.0-only
---

# Series and time series

Read `skills/numfast/SKILL.md` first. A Series is one typed column (int32,
int64, float32, float64, bool, text, timestamp) with an explicit validity
mask: NULL is a mask bit, never a sentinel.

## Window aggregates

```python
q = t.query().derive("ma20", nf.app().c("close").rolling("mean", 20))
q = t.query().derive("es", nf.app().c("v").ewm(span=10, adjust=False))
q = t.query().derive("sh", nf.app().c("v").shift(1))
```

- `rolling(agg, window, min_periods=None, partition_by=None)`: trailing
  window in the CURRENT row order; `min_periods` defaults to `window`; rows
  with fewer valid values are NULL; `partition_by` restarts per key and
  keeps the row order.
- `ewm(alpha=None, span=None, adjust=True, min_periods=0)`: exponential
  weights; exactly one of alpha/span.
- `shift(n)`: vacated rows are NULL; negative periods are refused in v1.
- NULLs are skipped by the aggregates and do not count towards
  `min_periods`.

Contracts: `contracts/series/rolling.json`, `contracts/series/shift.json`.

## Lanes and exactness

Integer sums accumulate exactly in int64. Float window sums are exact only
within the documented dynamic range (KNOWN_LIMITATIONS §1): a prefix around
1e300 swallows a window sum of 1e-100. `stddev` is the population standard
deviation (ddof=0), unlike pandas' default.

## Timestamps

`timestamp` is int64 microseconds, naive. Comparing timestamp with timestamp
or a `np.datetime64`/`datetime` scalar is exact; `timestamp - timestamp` is
an int64 duration; `dt_extract` returns int64 calendar fields; `dt_offset`
shifts by a unit. Arithmetic, cast, cumsum, rolling and reduce on an instant
are refused by name - an instant is not a number.

## Reduce

`Chain.reduce("sum", "col")` skips NULLs; `Series.reduce("sum")` currently
propagates NULL as NaN (an open inconsistency recorded in
`contracts/numeric/reduce_sum.json`). Integer sums are exact; float sums are
IEEE-754 double accumulation.

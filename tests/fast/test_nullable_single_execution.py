# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S15: a nullable Series op executes its graph exactly ONCE.

The regression this pins: ``Series._run_array`` evaluated the graph for the
values and then called ``cpu_execute`` a second time for the validity
sidecar (measured: a 10M nullable sort ran twice). ``ExecSpy`` wraps the
kernel alias and counts every ``cpu_execute``/``evaluate`` call, so a second
execution cannot hide behind a helper. It also keeps the buffer dict of the
one execution: the result's values and validity must come from those
buffers (one row space, one data state), not from a re-derived second copy.

Every nullable public op is covered, not only Sort: sort (asc/desc), filter,
compare, elementwise (scalar and Series), shift, cumsum, rolling_mean,
returns, unique and reduce. Values are checked against a pandas/loop oracle
with and without NULLs.
"""
import gc

import numpy as np
import pandas as pd
import pytest

import numfast as nf


class ExecSpy:
    """Count executions through the kernel alias and keep their buffers."""

    def __init__(self, kernel):
        self.alias = kernel.alias
        self.calls = []
        self.buffers = []

    def __enter__(self):
        self._cpu = self.alias["cpu_execute"]
        self._eval = self.alias["evaluate"]

        def cpu(nodes):
            self.calls.append("cpu_execute")
            bufs = self._cpu(nodes)
            self.buffers.append(bufs)
            return bufs

        def evaluate(graph, backend, n, *args, **kwargs):
            self.calls.append("evaluate")
            return self._eval(graph, backend, n, *args, **kwargs)

        self.alias["cpu_execute"] = cpu
        self.alias["evaluate"] = evaluate
        return self

    def __exit__(self, *exc):
        self.alias["cpu_execute"] = self._cpu
        self.alias["evaluate"] = self._eval
        return False

    @property
    def executions(self):
        return self.calls.count("cpu_execute")

    def buffer(self, name):
        """The buffer dict entry `name` of the one execution."""
        for bufs in reversed(self.buffers):
            if name in bufs:
                return bufs[name]
        return None


def _i32(values, validity=None):
    return nf.from_numpy(np.ascontiguousarray(values, dtype=np.int32),
                         validity=validity)


def _f64(values, validity=None):
    return nf.from_numpy(np.ascontiguousarray(values, dtype=np.float64),
                         validity=validity)


VAL = np.array([3, 1, 2, 5, 4, 0], dtype=np.int32)
MASK = np.array([True, False, True, True, False, True])
FVAL = np.array([2.0, 4.0, 1.0, 8.0, 0.5, 2.5])
FMASK = np.array([True, True, False, True, True, False])


def _filter_case():
    s = _i32(VAL, MASK)
    mask = s.compare(">", 1)  # built BEFORE the spy: only filter is measured
    return s, lambda x: x.filter(mask)


#: name -> (build() -> (series, op), output tag, op goes through _run_array)
CASES = {
    "sort": (lambda: (_i32(VAL, MASK), lambda s: s.sort()), "g", True),
    "sort_desc": (lambda: (_i32(VAL, MASK),
                           lambda s: s.sort(descending=True)), "g", True),
    "filter": (_filter_case, "f", True),
    "compare": (lambda: (_i32(VAL, MASK), lambda s: s.compare(">", 1)),
                "c", True),
    "add_scalar": (lambda: (_i32(VAL, MASK), lambda s: s + 10), "m", True),
    "add_series": (lambda: (_i32(VAL, MASK),
                            lambda s: s + _i32(VAL[::-1].copy(),
                                               MASK[::-1].copy())), "m", True),
    "shift": (lambda: (_i32(VAL, MASK), lambda s: s.shift(2)), "h", True),
    "cumsum": (lambda: (_i32(VAL, MASK), lambda s: s.cumsum()), "h", True),
    "rolling_mean": (lambda: (_i32(VAL, MASK),
                              lambda s: s.rolling_mean(3)), "rm", True),
    "returns": (lambda: (_f64(FVAL, FMASK), lambda s: s.returns()), "r", True),
    "unique": (lambda: (_i32(VAL, MASK), lambda s: nf.unique(s)), None, False),
    "reduce_sum": (lambda: (_i32(VAL, MASK), lambda s: s.reduce("sum")),
                   None, False),
}


@pytest.mark.fast
@pytest.mark.parametrize("case", list(CASES))
def test_nullable_op_executes_its_graph_once(case):
    build, _out, run_array = CASES[case]
    series, op = build()
    with ExecSpy(nf.get_kernel()) as spy:
        op(series)
    assert spy.executions == 1, (
        f"{case}: {spy.calls} - the graph ran more than once")
    if run_array:
        # The nullable path must not go through evaluate at all: values and
        # sidecar are read from the single cpu_execute buffer dict.
        assert "evaluate" not in spy.calls, (case, spy.calls)


@pytest.mark.fast
@pytest.mark.parametrize("case", ["sort", "sort_desc", "filter", "compare",
                                 "add_scalar", "add_series", "shift",
                                 "cumsum", "returns"])
def test_values_and_sidecar_are_from_that_execution(case):
    build, out, _ra = CASES[case]
    series, op = build()
    with ExecSpy(nf.get_kernel()) as spy:
        result = op(series)
    values = spy.buffer(out)
    assert values is not None, (case, "output buffer not captured")
    # A BitPack buffer is logically the same data in a packed representation
    # (the existing width-1 contract), so identity is required only for plain
    # ndarray buffers; content equality holds for both.
    assert np.array_equal(result._values, np.asarray(values)), (
        f"{case}: values differ from the executed buffer")
    if isinstance(values, np.ndarray):
        assert np.shares_memory(result._values, values), (
            f"{case}: values are not the executed buffer")
    if result._validity is not None:
        side = spy.buffer(out + "#validity")
        assert side is not None, (case, "validity buffer not captured")
        assert np.shares_memory(result._validity, side), (
            f"{case}: validity is not the sidecar of the same execution")
        # One row space: the sidecar describes exactly the returned rows.
        # (filter is the only covered op that changes the row count.)
        assert len(result._validity) == len(result._values)
        if case != "filter":
            assert len(result._values) == len(series)


@pytest.mark.fast
@pytest.mark.parametrize("case", ["sort", "sort_desc", "filter", "compare",
                                 "add_scalar", "add_series", "shift",
                                 "cumsum", "returns"])
def test_result_outlives_the_executed_buffer_dict(case):
    build, _out, _ra = CASES[case]
    series, op = build()
    with ExecSpy(nf.get_kernel()) as spy:
        result = op(series)
    want_values = np.array(result._values, copy=True)
    want_valid = None if result._validity is None else result._validity.copy()
    spy.buffers.clear()  # drop the only reference to the executed buffers
    gc.collect()
    assert np.array_equal(result._values, want_values)
    if want_valid is not None:
        assert np.array_equal(result._validity, want_valid)


# -- differential oracles: NULL and no-NULL both correct --------------------

def _pdf(values, validity, dtype):
    s = pd.Series(values, dtype=dtype)
    if validity is not None:
        s = s.mask(~validity)
    return s


def _valid_of(series):
    return ([True] * len(series) if series._validity is None
            else [bool(v) for v in series._validity])


def _assert_same_rows(result, want_pdf):
    """Same row space: validity matches and every valid value matches."""
    want = want_pdf.tolist()
    assert _valid_of(result) == [v is not pd.NA for v in want]
    for got, exp in zip(result._values.tolist(), want):
        if exp is pd.NA:
            continue
        if isinstance(exp, float):
            assert got == pytest.approx(exp, rel=1e-12)
        else:
            assert got == exp


@pytest.mark.fast
@pytest.mark.parametrize("nulls", [False, True])
def test_sort_matches_pandas_nulls_last(nulls):
    validity = MASK if nulls else None
    pdf = _pdf(VAL, validity, "Int32")
    _assert_same_rows(_i32(VAL, validity).sort(),
                      pdf.sort_values(na_position="last"))
    _assert_same_rows(_i32(VAL, validity).sort(descending=True),
                      pdf.sort_values(ascending=False, na_position="last"))


@pytest.mark.fast
@pytest.mark.parametrize("nulls", [False, True])
def test_filter_and_elementwise_match_pandas(nulls):
    validity = MASK if nulls else None
    s = _i32(VAL, validity)
    pdf = _pdf(VAL, validity, "Int32")
    mask = s.compare(">", 1)
    keep = (pdf > 1).fillna(False).astype(bool)
    got = s.filter(mask)
    want = pdf[keep]
    assert got._values.tolist() == [v for v in want.tolist() if v is not pd.NA]
    assert _valid_of(got) == [v is not pd.NA for v in want.tolist()]
    _assert_same_rows(s + 10, pdf + 10)
    _assert_same_rows(s + s, pdf + pdf)


@pytest.mark.fast
@pytest.mark.parametrize("nulls", [False, True])
def test_shift_and_cumsum_match_oracles(nulls):
    validity = MASK if nulls else None
    s = _i32(VAL, validity)
    _assert_same_rows(s.shift(2), _pdf(VAL, validity, "Int32").shift(2))
    got = s.cumsum()
    # documented contract: invalid rows contribute 0 and stay invalid; the
    # running sum resumes after the gap (pandas skipna fills, so loop it).
    total, want_v, want_valid = 0, [], []
    for value, ok in zip(VAL.tolist(), (validity if validity is not None
                                       else [True] * len(VAL))):
        if ok:
            total += value
            want_v.append(total)
            want_valid.append(True)
        else:
            want_v.append(total)
            want_valid.append(False)
    assert got._values.tolist() == want_v
    assert _valid_of(got) == want_valid


@pytest.mark.fast
@pytest.mark.parametrize("nulls", [False, True])
def test_returns_and_rolling_match_oracles(nulls):
    validity = FMASK if nulls else None
    s = _f64(FVAL, validity)
    pdf = _pdf(FVAL, validity, "Float64")
    # row 0 is the shift head (invalid); an invalid previous row makes the
    # current one invalid too - exactly pandas' NA propagation here.
    _assert_same_rows(s.returns(), pdf / pdf.shift(1) - 1)
    got = s.rolling_mean(3)
    assert got._validity is None  # documented: no output sidecar
    rows = FVAL.tolist()
    ok = (validity if validity is not None else [True] * len(FVAL))
    for i in range(len(rows)):
        if i < 2:
            assert np.isnan(got._values[i])
            continue
        window = [rows[j] for j in range(i - 2, i + 1) if ok[j]]
        if len(window) < 3:
            assert np.isnan(got._values[i])
        else:
            assert got._values[i] == pytest.approx(np.mean(window), rel=1e-12)


@pytest.mark.fast
@pytest.mark.parametrize("nulls", [False, True])
def test_unique_and_reduce_match_oracles(nulls):
    validity = MASK if nulls else None
    s = _i32(VAL, validity)
    out = nf.unique(s)
    obs = [v for v, ok in zip(VAL.tolist(), (validity if validity is not None
                                            else [True] * len(VAL))) if ok]
    assert out["uniq"]._values.tolist() == sorted(set(obs))
    assert out["ng"] == len(set(obs))
    inv = out["inv"]._values.tolist()
    for i, (value, ok) in enumerate(zip(VAL.tolist(),
                                       (validity if validity is not None
                                        else [True] * len(VAL)))):
        if not ok:
            assert inv[i] == -1
        else:
            assert out["uniq"]._values[inv[i]] == value
    if nulls:
        assert np.isnan(s.reduce("sum"))  # delta-3: NA and skipna=False
    else:
        assert s.reduce("sum") == int(VAL.sum())

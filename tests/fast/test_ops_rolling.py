# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Golden: rolling_sum + rolling_mean as RollingSum+MapBinary(div) (spec 02).

int без NaN — exact; float — tolerance/ULP из conformance-profile.toml.
mean-композиция точна при min_periods == window (дефолт).
"""

import math
import time
from pathlib import Path

import numpy as np
import pytest

from harness import assert_float_close, load_profile

APP_DIR = str(Path(__file__).resolve().parents[2])
PROFILE = load_profile()


@pytest.fixture(scope="module")
def kernel():
    from builder import MAIN

    return MAIN["build"](APP_DIR)


def _bufs(a, jobs):
    s = time.perf_counter()
    graph = a["optimize"](a["compile"](jobs))
    t_compile = (time.perf_counter() - s) * 1000
    s = time.perf_counter()
    bufs = a["cpu_execute"](graph["nodes"])
    t_exec = (time.perf_counter() - s) * 1000
    print(f"\nstages ms: compile+optimize={t_compile:.3f} execute={t_exec:.3f}")
    return bufs


def _isnan(v):
    try:
        return math.isnan(float(v))
    except (TypeError, ValueError):
        return False


@pytest.mark.fast
def test_rolling_sum_full_windows_float(kernel):
    a = kernel.alias
    jobs = [a["ir_series"]("s", [1, 2, 3, 4, 5], "float32"), a["ir_rolling_sum"]("r", "s", 3)]
    got = list(_bufs(a, jobs)["r"])
    assert _isnan(got[0]) and _isnan(got[1])
    for v, w in zip(got[2:], [6.0, 9.0, 12.0]):
        assert_float_close(v, w, PROFILE, "f32", label="rolling_sum")


@pytest.mark.fast
def test_rolling_sum_min_periods_int_exact(kernel):
    a = kernel.alias
    jobs = [a["ir_series"]("s", [1, 2, 3, 4]), a["ir_rolling_sum"]("r", "s", 2, min_periods=1)]
    got = list(_bufs(a, jobs)["r"])
    assert [int(v) for v in got] == [1, 3, 5, 7]


@pytest.mark.fast
def test_rolling_mean_is_sum_plus_div(kernel):
    a = kernel.alias
    jobs = [
        a["ir_series"]("s", [1, 2, 3, 4, 5], "float32"),
        a["ir_rolling_sum"]("rs", "s", 3),
        a["ir_map"]("rm", "rs", "div", 3.0),
    ]
    bufs = _bufs(a, jobs)
    got = list(bufs["rm"])
    assert _isnan(got[0]) and _isnan(got[1])
    for v, w in zip(got[2:], [2.0, 3.0, 4.0]):
        assert_float_close(v, w, PROFILE, "f32", label="rolling_mean")


@pytest.mark.fast
def test_rolling_window_one_identity(kernel):
    a = kernel.alias
    jobs = [a["ir_series"]("s", [7, 8, 9]), a["ir_rolling_sum"]("r", "s", 1)]
    got = list(_bufs(a, jobs)["r"])
    assert [int(v) for v in got] == [7, 8, 9]


@pytest.mark.fast
def test_rolling_window_full_length(kernel):
    a = kernel.alias
    jobs = [a["ir_series"]("s", [2, 4, 6], "float32"), a["ir_rolling_sum"]("r", "s", 3)]
    got = list(_bufs(a, jobs)["r"])
    assert _isnan(got[0]) and _isnan(got[1])
    assert_float_close(got[2], 12.0, PROFILE, "f32", label="full-window")


@pytest.mark.fast
def test_rolling_bad_params_rejected(kernel):
    a = kernel.alias
    with pytest.raises(ValueError, match="window must be int >= 1"):
        a["ir_rolling_sum"]("r", "s", 0)
    with pytest.raises(ValueError, match="min_periods"):
        a["ir_rolling_sum"]("r", "s", 3, min_periods=4)


# -- rolling_sum semantics. OWNER-AUTHORIZED CONTRACT CHANGE (2026-12-14):
# the v1 node now follows the Window contract (WINDOW_CONTRACT.md section 3):
# NULL rows are SKIPPED (neither value nor count enters the window), a valid
# NaN is an observation that poisons its window (Any-NaN), and min_periods
# counts VALID observations. The compute is the native Rust `nf_rolling_sum_*`
# kernel. The v1 REPRESENTATION: an int32 source is ALWAYS float64 (owner
# decision F4 - the exact int64 kernel sum is never narrowed back to int32),
# an int64 source whose every row is present keeps int64, and every other
# case is float64 with NaN where a row is absent. The pre-change oracle
# treated NULL as NaN and summed with NumPy's pairwise order; the oracle here
# is exact (math.fsum) so the ULP pin below measures OUR error, not NumPy's.


def _window_obs(values, validity, window, min_periods, i):
    """Valid observations of row i's trailing window, or None when absent."""
    lo = max(0, i - window + 1)
    obs = [float(values[j]) for j in range(lo, i + 1)
           if validity is None or validity[j]]
    return obs if len(obs) >= min_periods else None


def _exact_sum(obs):
    """Correctly rounded sum of one window (IEEE-aware: NaN/+-inf rules)."""
    if any(math.isnan(v) for v in obs):
        return math.nan
    pinf = any(v == math.inf for v in obs)
    ninf = any(v == -math.inf for v in obs)
    if pinf and ninf:
        return math.nan
    if pinf:
        return math.inf
    if ninf:
        return -math.inf
    return math.fsum(obs)


def _exact_windows(values, validity, window, min_periods):
    """Per-row exact sum (None = absent), independent of the kernel."""
    vals = [float(v) for v in np.asarray(values)]
    v = None if validity is None else np.asarray(validity, dtype=bool)
    out = []
    for i in range(len(vals)):
        obs = _window_obs(vals, v, window, min_periods, i)
        out.append(None if obs is None else _exact_sum(obs))
    return out


def _oracle_rolling_sum(values, window, min_periods, validity=None):
    """Per-window oracle of the unified contract + the v1 output surface."""
    src = np.asarray(values)
    raw = _exact_windows(src, validity, window, min_periods)
    present = np.array([v is not None for v in raw], dtype=bool)
    # F4: only int64 may keep the integer lane; int32 is always float64.
    if src.dtype == np.int64 and present.all():
        return np.array([int(round(v)) for v in raw], dtype=src.dtype)
    out = np.full(src.size, np.nan)
    for i, v in enumerate(raw):
        if v is not None:
            out[i] = v
    return out


def _exact(got, ref, label):
    got, ref = np.asarray(got), np.asarray(ref)
    assert got.dtype == ref.dtype, f"{label}: dtype {got.dtype} != {ref.dtype}"
    gn = np.isnan(got.astype(np.float64))
    rn = np.isnan(ref.astype(np.float64))
    assert np.array_equal(gn, rn), f"{label}: NaN mask differs at {np.flatnonzero(gn != rn)}"
    m = ~rn
    assert np.array_equal(got[m], ref[m]), f"{label}: values differ"


def _ulp_of(x, dt):
    a = abs(float(x))
    if math.isnan(a):
        return math.nan
    if math.isinf(a):
        return math.inf
    if a == 0.0:
        return float(np.finfo(dt).smallest_subnormal)
    v = np.dtype(dt).type(a)
    nxt = np.nextafter(v, np.dtype(dt).type(np.inf))
    if math.isinf(float(nxt)):  # top of the range: step down instead
        nxt = np.nextafter(v, np.dtype(dt).type(0.0))
    return abs(float(nxt) - float(v))


def _ulp_err(got, exact, dt):
    """ULP distance between two floats, measured in lane `dt`."""
    got, exact = float(got), float(exact)
    if math.isnan(got) and math.isnan(exact):
        return 0.0
    if math.isnan(got) or math.isnan(exact):
        return math.inf
    if got == exact:
        return 0.0
    return abs(got - exact) / max(_ulp_of(got, dt), _ulp_of(exact, dt))


@pytest.mark.fast
def test_m7a_rolling_sum_ulp_bound_vs_exact_oracle(kernel):
    """OWNER-AUTHORIZED CONTRACT CHANGE (2026-12-14; was the M7a pin
    `test_m7a_rolling_sum_bit_identical_to_per_window_loop`).

    The native window sum is a double-double prefix, not NumPy's pairwise
    order, so bit-identity with the old per-window `np.sum` is no longer the
    contract: the owner accepted a <= 1 ULP difference. The budget is pinned
    against the CORRECTLY ROUNDED exact sum (`math.fsum`), not against
    `np.sum`. Proof that it cannot be pinned against `np.sum` (asserted at the
    end): on a cancelling window NumPy's pairwise order is off the exact sum
    by far more than 1 ULP, so the old oracle would pin NumPy's rounding
    error instead of ours. ULP is measured in the kernel's output lane (f32
    for float32 sources, f64 otherwise); integer lanes are compared exactly.
    """
    a = kernel.alias
    rng = np.random.default_rng(42)
    checked = 0
    for dtype in ("int32", "int64", "float32", "float64"):
        dt = np.dtype(dtype)
        for n in (1, 2, 7, 100, 1000):
            if dt.kind == "i":
                vals = rng.integers(-1000, 1000, size=n).astype(dtype)
            else:
                vals = (rng.standard_normal(n) * 100.0).astype(dtype)
            for window in (1, 2, 3, 7, 20, 64, 1000):
                for mp in sorted({1, window}):
                    jobs = [a["ir_series"]("s", np.ascontiguousarray(vals), dtype),
                            a["ir_rolling_sum"]("r", "s", window, min_periods=mp)]
                    got = np.asarray(_bufs(a, jobs)["r"])
                    ref = _exact_windows(vals, None, window, mp)
                    label = f"{dtype} n={n} w={window} mp={mp}"
                    assert got.size == n
                    for i, e in enumerate(ref):
                        if e is None:
                            assert _isnan(got[i]), f"{label}[{i}]: absent must ride as NaN"
                        elif dt.kind == "i":
                            assert int(got[i]) == int(e), f"{label}[{i}]: {got[i]} != {e}"
                        else:
                            u = _ulp_err(got[i], e, dt)
                            assert u <= 1.0, f"{label}[{i}]: {got[i]} vs exact {e} = {u} ULP"
                    checked += 1
    # specials: NaN is an observation (poisons), +-inf pair is NaN, and both
    # are window-local (a clean window after them sums normally)
    spec = np.array([1.0, np.nan, 3.0, np.inf, -np.inf, 5.0], dtype=np.float64)
    for window in (2, 3, 5):
        for mp in (1, window):
            jobs = [a["ir_series"]("s", spec, "float64"),
                    a["ir_rolling_sum"]("r", "s", window, min_periods=mp)]
            got = np.asarray(_bufs(a, jobs)["r"])
            for i, e in enumerate(_exact_windows(spec, None, window, mp)):
                if e is None:
                    assert _isnan(got[i])
                elif math.isnan(e) or math.isinf(e):
                    assert (math.isnan(got[i]) if math.isnan(e) else got[i] == e)
                else:
                    assert _ulp_err(got[i], e, np.float64) <= 1.0
            checked += 1
    # 4 dtypes x 5 n x 7 windows x mp in {1, window} (window == 1 collapses)
    assert checked == 4 * 5 * (7 * 2 - 1) + 3 * 2
    # Why the pin above cannot use the old np.sum oracle: a cancelling window
    # where NumPy's pairwise order loses both small terms while the exact sum
    # keeps them. (The kernel's answer on the same data is <= 1 ULP of exact,
    # covered by the grid above.)
    can = np.array([1e100, 1.0, -1e100, 2.0], dtype=np.float64)
    exact = math.fsum(can)
    npair = float(np.sum(can))
    assert exact == 3.0 and npair == 2.0
    assert _ulp_err(npair, exact, np.float64) > 1.0


@pytest.mark.fast
def test_m7a_rolling_sum_any_nan_in_window_poisons(kernel):
    """Rule 2: a NaN ANYWHERE in the window poisons it; clean windows after
    the NaN sum normally (no sticky/prefix poisoning)."""
    a = kernel.alias
    vals = np.array([1.0, np.nan, 3.0, 4.0, 5.0], dtype=np.float64)
    jobs = [a["ir_series"]("s", vals, "float64"),
            a["ir_rolling_sum"]("r", "s", 3, min_periods=1)]
    got = np.asarray(_bufs(a, jobs)["r"])
    assert float(got[0]) == 1.0
    assert _isnan(got[1]) and _isnan(got[2]) and _isnan(got[3])
    assert abs(float(got[4]) - 12.0) < 1e-9  # window [3,4,5] is clean again


@pytest.mark.fast
def test_m7a_rolling_sum_validity_row_is_skipped(kernel):
    """Rule 3, OWNER-AUTHORIZED CONTRACT CHANGE (2026-12-14): the validity
    sidecar marks NULL rows, which are SKIPPED - neither their value nor
    their count enters the window (it used to be injected as NaN and poison
    every window containing it). A valid NaN still poisons (rule 2)."""
    a = kernel.alias
    jobs = [a["ir_series"]("s", [1, 2, 3, 4, 5], "int32", validity=[1, 1, 0, 1, 1]),
            a["ir_rolling_sum"]("r", "s", 2, min_periods=1)]
    got = np.asarray(_bufs(a, jobs)["r"])
    ref = _oracle_rolling_sum(np.array([1, 2, 3, 4, 5], np.int32), 2, 1,
                              validity=[1, 1, 0, 1, 1])
    _exact(got, ref, "validity-gap w=2 mp=1")
    # F4: an int32 source is ALWAYS float64 - the int64 kernel sum is never
    # narrowed back to int32, even when every row is present.
    assert got.dtype == np.float64
    # row 2 is NULL: window [1, 2] keeps only row 1 (2); row 3 keeps only 4
    assert list(got) == [1, 3, 2, 4, 9]
    # min_periods counts VALID observations: a NULL-only window is absent
    jobs2 = [a["ir_series"]("s", [1, 2, 3], "int32", validity=[0, 1, 1]),
             a["ir_rolling_sum"]("r", "s", 2, min_periods=2)]
    got2 = np.asarray(_bufs(a, jobs2)["r"])
    assert got2.dtype == np.float64
    assert _isnan(got2[0]) and _isnan(got2[1])
    assert float(got2[2]) == 5.0


@pytest.mark.fast
def test_m7a_rolling_sum_int_surface_f4(kernel):
    """F4 (owner, 2026-12-14): the v1 surface NEVER narrows the int64 kernel
    sum. An int32 source is always float64 (exact beyond the int32 range); an
    int64 source keeps int64 while every row is present, and any absent row
    forces the float64 NaN surface."""
    a = kernel.alias
    clean = [a["ir_series"]("s", [1, 2, 3, 4], "int32"),
             a["ir_rolling_sum"]("r", "s", 2, min_periods=1)]
    got = np.asarray(_bufs(a, clean)["r"])
    assert got.dtype == np.float64 and list(got) == [1.0, 3.0, 5.0, 7.0]
    # int64 stays exact past 2^53 (a float64 lane could not represent it)
    big = np.array([2 ** 53, 1, 1], dtype=np.int64)
    jobs = [a["ir_series"]("s", big, "int64"),
            a["ir_rolling_sum"]("r", "s", 2, min_periods=1)]
    gb = np.asarray(_bufs(a, jobs)["r"])
    assert gb.dtype == np.int64
    assert list(gb) == [2 ** 53, 2 ** 53 + 1, 2]
    # same int32 source with a NULL gap: every row present -> still float64
    gapped = [a["ir_series"]("s", [1, 2, 3, 4], "int32", validity=[1, 1, 0, 1]),
              a["ir_rolling_sum"]("r", "s", 2, min_periods=1)]
    got2 = np.asarray(_bufs(a, gapped)["r"])
    assert got2.dtype == np.float64 and list(got2) == [1.0, 3.0, 2.0, 4.0]
    # an ABSENT row (mp == window) keeps the float64 NaN surface
    head = [a["ir_series"]("s", [1, 2, 3, 4], "int32"),
            a["ir_rolling_sum"]("r", "s", 2)]
    got3 = np.asarray(_bufs(a, head)["r"])
    assert got3.dtype == np.float64 and _isnan(got3[0])
    assert list(got3[1:]) == [3.0, 5.0, 7.0]


@pytest.mark.fast
def test_m7a_rolling_sum_int32_no_wraparound(kernel):
    """F4: an int32 window sum beyond the int32 range is the CORRECT float64
    value, not a wraparound.

    [2^30, 2^30, 5] with window 2: row 1 sums to 2^31, which the old
    `astype(int32)` surface wrapped to -2^31. Value AND dtype are pinned.
    """
    a = kernel.alias
    vals = np.array([2 ** 30, 2 ** 30, 5], dtype=np.int32)
    jobs = [a["ir_series"]("s", vals, "int32"),
            a["ir_rolling_sum"]("r", "s", 2, min_periods=1)]
    got = np.asarray(_bufs(a, jobs)["r"])
    assert got.dtype == np.float64
    assert list(got) == [float(2 ** 30), float(2 ** 31), float(2 ** 30 + 5)]
    assert got[1] == 2147483648.0 and got[1] > 0  # no int32 wraparound
    # the same window as an EXACT integer lives in Expr.rolling (int64 lane)
    import numfast as nf
    app = nf.app()
    t = nf.from_numpy(vals.reshape(-1, 1), names=["v"])
    pdf = app.query(t).derive(
        "r", app.c("v").rolling("sum", 2, min_periods=1)).compile().to_pandas()
    assert pdf["r"].dtype == np.int64
    assert pdf["r"].tolist() == [2 ** 30, 2 ** 31, 2 ** 30 + 5]


@pytest.mark.fast
def test_m7a_rolling_sum_int32_null_nan_and_empty_windows(kernel):
    """F4 surface edges for an int32 source: NULL is skipped (and keeps the
    float64 surface), a valid NaN poisons on the float lane, an all-NULL
    window is absent, and an empty input is an empty float64 array."""
    a = kernel.alias
    # NULL gap: row 2's window keeps only row 1 -> 2^30 (no dtype narrowing)
    jobs = [a["ir_series"]("s", [2 ** 30, 2 ** 30, 5], "int32",
                          validity=[1, 1, 0]),
            a["ir_rolling_sum"]("r", "s", 2, min_periods=1)]
    got = np.asarray(_bufs(a, jobs)["r"])
    assert got.dtype == np.float64
    assert list(got) == [float(2 ** 30), float(2 ** 31), float(2 ** 30)]
    # a NaN observation poisons its window on the float lane
    nan_jobs = [a["ir_series"]("s", [1.0, np.nan, 3.0], "float64"),
                a["ir_rolling_sum"]("r", "s", 2, min_periods=1)]
    gotn = np.asarray(_bufs(a, nan_jobs)["r"])
    assert gotn.dtype == np.float64
    assert gotn[0] == 1.0 and _isnan(gotn[1]) and _isnan(gotn[2])
    # an all-NULL window has no valid observation -> absent (NaN), not 0
    null_jobs = [a["ir_series"]("s", [1, 2, 3], "int32", validity=[0, 0, 0]),
                 a["ir_rolling_sum"]("r", "s", 2, min_periods=1)]
    gotz = np.asarray(_bufs(a, null_jobs)["r"])
    assert gotz.dtype == np.float64 and all(_isnan(v) for v in gotz)
    # empty input -> empty float64 (F4 applies to zero rows too)
    empty = np.asarray(_bufs(a, [
        a["ir_series"]("s", np.zeros(0, np.int32), "int32"),
        a["ir_rolling_sum"]("r", "s", 3, min_periods=1)])["r"])
    assert empty.size == 0 and empty.dtype == np.float64


@pytest.mark.fast
def test_m7a_rolling_sum_min_periods_gate(kernel):
    """Rule 1: cnt >= mp gate where cnt = i - max(0, i-window+1) + 1."""
    a = kernel.alias
    vals = np.array([1, 2, 3, 4, 5], dtype=np.int32)

    def run(mp):
        jobs = [a["ir_series"]("s", vals, "int32"),
                a["ir_rolling_sum"]("r", "s", 3, min_periods=mp)]
        return np.asarray(_bufs(a, jobs)["r"])

    full, loose, ones = run(3), run(2), run(1)
    # mp == window -> only the two full-window rows leave the NaN region
    _exact(full, _oracle_rolling_sum(vals, 3, 3), "mp=3")
    assert full.dtype == np.float64          # absent rows -> float64 surface
    assert list(full[2:]) == [6.0, 9.0, 12.0]
    _exact(loose, _oracle_rolling_sum(vals, 3, 2), "mp=2")
    assert list(loose[1:]) == [3.0, 6.0, 9.0, 12.0]
    # mp == 1 -> every row present, but an int32 source stays float64 (F4)
    _exact(ones, _oracle_rolling_sum(vals, 3, 1), "mp=1")
    assert ones.dtype == np.float64 and list(ones) == [1.0, 3.0, 6.0, 9.0, 12.0]


@pytest.mark.fast
def test_m7a_rolling_sum_edges_one_and_window_gt_n(kernel):
    """Edges: window=1 identity, n=1, window > n (all NaN), window > n with
    min_periods=1 (prefix sums), and +/-inf propagation."""
    a = kernel.alias
    vals = np.array([7.0, 8.0, 9.0], dtype=np.float64)

    def run(v, window, min_periods=None):
        job = a["ir_rolling_sum"](
            "r", "s", window,
            **({} if min_periods is None else {"min_periods": min_periods}))
        return np.asarray(_bufs(a, [a["ir_series"]("s", v, "float64"), job])["r"])

    assert list(run(vals, 1)) == [7.0, 8.0, 9.0]
    assert list(run(vals[:1], 1)) == [7.0]
    over = run(vals, 9)                       # window > n, mp == window
    assert all(_isnan(v) for v in over)
    over_mp1 = run(vals, 9, min_periods=1)     # window > n, mp == 1 -> prefixes
    _exact(over_mp1, _oracle_rolling_sum(vals, 9, 1), "window>n mp=1")
    assert list(over_mp1) == [7.0, 15.0, 24.0]
    inf = np.array([1.0, np.inf, -np.inf, 2.0], dtype=np.float64)
    got = run(inf, 2, min_periods=1)
    _exact(got, _oracle_rolling_sum(inf, 2, 1), "inf pairs")
    assert float(got[0]) == 1.0 and float(got[1]) == np.inf
    assert _isnan(got[2]) and float(got[3]) == -np.inf

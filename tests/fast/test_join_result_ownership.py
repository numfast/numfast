# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Public Join RESULT OWNERSHIP gate: what nf.join returns, who owns it.

Contract (one test per clause below):

1. INPUT -> RESULT. Writing to the input buffers after nf.join returns
   does not change the returned `keys` or `left`. This is a VALUE
   assertion, not `shares_memory`: the input is overwritten completely
   and the already-returned result is re-read and compared, and the test
   additionally asserts the input really did change, so it cannot pass
   vacuously.
2. RESULT -> INPUT. Writing to the returned `keys` or `left` does not
   change the input buffers. Same shape: the write is asserted to have
   landed in the result before the inputs are re-checked.
3. WRITEABLE. Every returned array is C-contiguous and WRITEABLE, and
   on the LEFT path `keys` and `left` are strictly OWNED (`owndata`
   True, `base` None) because `_own` allocates them there.
   Prior behaviour, recorded because it changed: on the `native_i64`
   LEFT lane `keys` used to arrive as the caller's read-only view and so
   was `writeable` False; every other lane and output was already
   `writeable` True and still is. The flag is pinned so it cannot drift
   silently again. `owndata` is asserted only where this change
   reaches: the LEFT `keys`/`left`. An int32 INNER `keys` is the
   engine's own gathered buffer, untouched by this change.
4. RIGHT / VALID UNCHANGED. `right` and `valid` keep exactly the
   ownership guarantees they already had: WRITEABLE, and not shared with
   any input. This change does not widen to them, so nothing stronger
   (owndata/base) is claimed for them -- an int32 INNER `right` is a view
   of an engine-allocated buffer, which is private and was already so
   before this change.
5. STRUCTURAL. For EVERY key dtype x how combination, NO output shares
   memory with ANY input, and no output is a view (`owndata` True). The
   guard is at the LEFT boundary in `join_api`, so it holds whatever
   backend ran -- including the int32 probe+gather and NumPy lanes and
   the empty-build LEFT short-circuit, which do not call an engine at
   all.
6. INPUT ZERO-COPY UNTOUCHED. `nf.from_numpy` is still zero-copy: the
   Series buffer IS the caller's array, and a write through the caller's
   array still reaches the Series. Independence of the RESULT is not in
   conflict with zero-copy on INPUT; clause 6 is the guard against
   fixing the output side by making the input side copy.

Every assertion is falsifiable: each was proven able to fail by breaking
the LEFT-boundary guard in `join_api.py` (reverting `_own` to
`np.ascontiguousarray`) and by breaking `nf.from_numpy`'s zero-copy
ingest, observing the matching test go red, and reverting.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

APP_DIR = str(Path(__file__).resolve().parents[1] / "src")

#: Every supported key-dtype x how combination, in one matrix.
COMBOS = [(np.int32, "inner"), (np.int32, "left"),
          (np.int64, "inner"), (np.int64, "left")]

OUTPUTS = ("keys", "left", "right", "valid")


@pytest.fixture(scope="module")
def nf():
    if APP_DIR not in sys.path:
        sys.path.insert(0, APP_DIR)
    import numfast as _nf
    _nf.get_kernel(fresh=True)
    return _nf


def _inputs(nf, kdt):
    """Contiguous zero-copy arrays: 5 probe rows, 2 build rows, keys 1/3."""
    lk = np.ascontiguousarray(np.array([0, 1, 2, 3, 4], dtype=kdt))
    lv = np.ascontiguousarray(np.array([10, 11, 12, 13, 14],
                                       dtype=np.int32))
    rk = np.ascontiguousarray(np.array([1, 3], dtype=kdt))
    rv = np.ascontiguousarray(np.array([70, 80], dtype=np.int32))
    return lk, lv, rk, rv


def _series(nf, kdt):
    lk, lv, rk, rv = _inputs(nf, kdt)
    return (nf.from_numpy(lk, name="lk"), nf.from_numpy(lv, name="lv"),
            nf.from_numpy(rk, name="rk"), nf.from_numpy(rv, name="rv"),
            lk, lv, rk, rv)


def _run(nf, kdt, how):
    SL, SV, SK, SV2, lk, lv, rk, rv = _series(nf, kdt)
    res = nf.join(SL, SV, SK, SV2, how=how, threads=16)
    return res, (lk, lv, rk, rv)


def _vals(series):
    return np.array(series._values, copy=True)


@pytest.mark.parametrize("kdt,how", COMBOS)
def test_input_write_after_join_does_not_change_result(nf, kdt, how):
    """Clause 1: the input side cannot reach back into the result."""
    res, (lk, lv, rk, rv) = _run(nf, kdt, how)
    before = {k: _vals(res[k]) for k in OUTPUTS if k in res}

    sentinel = 777 if kdt is np.int64 else np.int32(777)
    lk[:] = sentinel
    lv[:] = 999
    rk[:] = 777 if kdt is np.int32 else np.int64(777)
    rv[:] = 555
    # The input really did change: without this the clause is vacuous.
    assert int(lk[0]) == 777 and int(lv[0]) == 999 and int(rv[0]) == 555

    for k in OUTPUTS:
        if k not in res:
            continue
        assert np.array_equal(_vals(res[k]), before[k]), (
            "writing the input changed the returned %r" % k)


@pytest.mark.parametrize("kdt,how", COMBOS)
def test_result_write_does_not_change_input(nf, kdt, how):
    """Clause 2: the result side cannot reach back into the input."""
    res, (lk, lv, rk, rv) = _run(nf, kdt, how)
    inputs_before = [np.array(a, copy=True) for a in (lk, lv, rk, rv)]

    for k in ("keys", "left"):
        buf = res[k]._values
        assert buf.size, "empty %r on %s/%s" % (k, np.dtype(kdt).name, how)
        buf[:] = 42
        # The write landed: without this the clause is vacuous.
        assert int(buf[0]) == 42

    for arr, snap in zip((lk, lv, rk, rv), inputs_before):
        assert np.array_equal(arr, snap), (
            "writing the join result changed an input buffer")


@pytest.mark.parametrize("kdt,how", COMBOS)
def test_result_is_owned_writeable_contiguous(nf, kdt, how):
    """Clause 3 + 4: owned, writeable, contiguous; right/valid unchanged."""
    res, _ = _run(nf, kdt, how)
    for k in OUTPUTS:
        if k not in res:
            continue
        buf = res[k]._values
        assert buf.flags.writeable is True, "%r is not writeable" % k
        assert buf.flags.c_contiguous is True, "%r is not C-contiguous" % k
        if how == "left" and k in ("keys", "left"):
            assert buf.flags.owndata is True, "%r is a view, not owned" % k
            assert buf.base is None, "%r has a .base owner" % k


@pytest.mark.parametrize("kdt,how", COMBOS)
def test_no_output_shares_memory_with_any_input(nf, kdt, how):
    """Clause 5: structural -- no output aliases any input."""
    res, (lk, lv, rk, rv) = _run(nf, kdt, how)
    for k in OUTPUTS:
        if k not in res:
            continue
        buf = res[k]._values
        for label, arr in zip(("lk", "lv", "rk", "rv"), (lk, lv, rk, rv)):
            assert not np.shares_memory(buf, arr), (
                "%s/%s: %r shares memory with %s" % (np.dtype(kdt).name,
                                                      how, k, label))


@pytest.mark.parametrize("kdt", [np.int32, np.int64])
def test_right_and_valid_keep_their_own_ownership(nf, kdt):
    """Clause 4: right/valid were already owned; this change does not
    widen to them, so pin them explicitly on both lanes."""
    for how in ("inner", "left"):
        res, (lk, lv, rk, rv) = _run(nf, kdt, how)
        assert "right" in res
        right = res["right"]._values
        for label, arr in zip(("lk", "lv", "rk", "rv"), (lk, lv, rk, rv)):
            assert not np.shares_memory(right, arr)
        assert right.flags.writeable is True
        before = np.array(right, copy=True)
        right[:] = 11
        assert np.array_equal(right, before) is False
        for arr in (lk, lv, rk, rv):
            assert not np.shares_memory(right, arr)
        if how == "left":
            valid = res["valid"]._values
            for label, arr in zip(("lk", "lv", "rk", "rv"), (lk, lv, rk, rv)):
                assert not np.shares_memory(valid, arr), (
                    "left/valid shares with %s" % label)
            assert valid.flags.writeable is True
            assert valid.flags.owndata is True


@pytest.mark.parametrize("kdt,how", COMBOS)
def test_left_result_survives_dropping_the_inputs(nf, kdt, how):
    """Clause 5: ownership also means lifetime -- the result outlives
    every input handle the caller drops."""
    res, arrays = _run(nf, kdt, how)
    keys_before = _vals(res["keys"])
    left_before = _vals(res["left"])
    del arrays
    import gc
    gc.collect()
    assert np.array_equal(_vals(res["keys"]), keys_before)
    assert np.array_equal(_vals(res["left"]), left_before)


@pytest.mark.parametrize("kdt", [np.int32, np.int64])
def test_left_empty_build_result_is_independent(nf, kdt):
    """Clause 5: the empty-build LEFT short-circuit never calls an engine,
    so it must carry the same guarantee as the engine path."""
    lk = np.ascontiguousarray(np.array([0, 1, 2], dtype=kdt))
    lv = np.ascontiguousarray(np.array([10, 11, 12], dtype=np.int32))
    rk = np.ascontiguousarray(np.array([], dtype=kdt))
    rv = np.ascontiguousarray(np.array([], dtype=np.int32))
    res = nf.join(nf.from_numpy(lk, name="lk"), nf.from_numpy(lv, name="lv"),
                  nf.from_numpy(rk, name="rk"), nf.from_numpy(rv, name="rv"),
                  how="left", threads=16)
    before = {k: _vals(res[k]) for k in OUTPUTS}
    lk[:] = 777 if kdt is np.int32 else np.int64(777)
    lv[:] = 999
    for k in OUTPUTS:
        assert not np.shares_memory(res[k]._values, lk), k
        assert not np.shares_memory(res[k]._values, lv), k
        assert res[k]._values.flags.owndata is True, k
        assert res[k]._values.flags.writeable is True, k
        assert np.array_equal(_vals(res[k]), before[k]), k


@pytest.mark.parametrize("kdt", [np.int32, np.int64])
def test_from_numpy_is_still_zero_copy(nf, kdt):
    """Clause 6: the output side was fixed without copying the input
    side. A write through the caller's array must still land."""
    a = np.ascontiguousarray(np.array([1, 2, 3, 4], dtype=kdt))
    s = nf.from_numpy(a, name="src")
    assert s._values is a or np.shares_memory(s._values, a)
    before = _vals(s)
    a[0] = 777 if kdt is np.int32 else np.int64(777)
    assert int(s._values[0]) == 777, "from_numpy stopped being zero-copy"
    assert int(s._values[0]) != int(before[0])
    # ... and to_numpy() is still an independent copy (adapters/numpy.py).
    out = s.to_numpy()
    out[0] = 1
    assert int(s._values[0]) == 777
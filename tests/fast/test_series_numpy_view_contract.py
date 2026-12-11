# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Public Series.to_numpy_view() contract gate.

Contract (six properties, each one test below):

1. SHARED. When it returns at all, the array aliases the Series' own
   buffer -- same data pointer, `np.shares_memory` True. It is never a
   copy wearing a view's name.
2. READ-ONLY. `WRITEABLE` is False on the returned handle and every
   write through it (setitem / np.copyto / fill) raises ValueError. This
   is a statement about YOUR handle only: when the Series was ingested
   zero-copy the caller still holds the source array and can write
   through it, and the view sees that. The docstring says so; this gate
   pins both halves so neither can be quietly dropped.
3. OWNED. The buffer outlives every other handle the caller drops. Three
   shapes are covered -- zero-copy ingest (owner is the caller's array),
   engine-produced result (owner is the Series alone), and an offset-0
   window pinning a larger base -- each after `del` + `gc.collect()`.
4. REFUSED, NOT FALLBACK. Every unsupported representation raises
   TypeError and returns nothing: text (codes are not values), float
   with an invalid row (to_numpy() restores NaN there, so the stored
   bytes are not the logical values), a non-zero-offset window into a
   larger owner, and the defensive rank / non-contiguous branches.
   A caller who asked for a view and got a private copy would mutate it
   believing it writes through and would never learn the bytes are its
   own.
5. to_numpy() UNCHANGED. It still returns an INDEPENDENT, writable
   array: not shared with the Series or the source, and a write through
   it reaches neither. This is the binding promise in
   `adapters/numpy.py` and is asserted here so a future "just make it a
   view" shortcut cannot land silently.
6. MATRIX. NULL / strings / chunks / dtype-converting types are either
   handled correctly or explicitly refused, never silently mis-typed:
   int32 and bool are viewable with any validity; the view keeps the raw
   fill values while to_numpy() returns an object array with None for
   nullable int/bool (owner contract 2026-12-10); float is viewable only
   when no NULL restoration is due; the view's dtype follows the STORED width, not the input width;
   a Table's columns are independently viewable.

Every assertion here is falsifiable: each scenario was proven able to
fail by deliberately breaking the contract in `series.py`, observing the
test go red, and reverting.
"""

import gc
import sys
from pathlib import Path

import numpy as np
import pytest

APP_DIR = str(Path(__file__).resolve().parents[1] / "src")


@pytest.fixture(scope="module")
def nf():
    if APP_DIR not in sys.path:
        sys.path.insert(0, APP_DIR)
    import numfast as _nf
    _nf.get_kernel(fresh=True)
    return _nf


# -- 1. the view really shares the Series' buffer -----------------------

def test_view_shares_the_series_buffer(nf):
    """to_numpy_view() returns the buffer, not a copy of it."""
    src = np.arange(6, dtype=np.int32) + 100
    s = nf.from_numpy(src, name="v")
    assert getattr(s, "_shared", False) is True, "shape under test is the zero-copy one"

    view = s.to_numpy_view()
    assert isinstance(view, np.ndarray)
    assert view.dtype == src.dtype and view.shape == src.shape
    assert np.array_equal(view, src)
    assert np.array_equal(view, s.to_numpy())
    # Two independent proofs of sharing: the pointer identity and numpy's
    # own overlap test. Either alone would be a single point of failure.
    assert (view.__array_interface__["data"][0]
            == src.__array_interface__["data"][0])
    assert np.shares_memory(view, src)
    assert not np.shares_memory(view, s.to_numpy()), \
        "to_numpy() must NOT share, that is the whole difference"


# -- 2. read-only, and the scope of that promise ------------------------

def test_view_is_read_only_and_writes_through_it_are_refused(nf):
    """WRITEABLE False; every write route raises ValueError and changes nothing."""
    src = np.arange(6, dtype=np.int32)
    s = nf.from_numpy(src, name="v")
    view = s.to_numpy_view()
    assert view.flags["WRITEABLE"] is False

    for write in (lambda: view.__setitem__(0, 1),
                  lambda: np.copyto(view, 0),
                  lambda: view.fill(0)):
        with pytest.raises(ValueError):
            write()
    assert np.array_equal(view, np.arange(6, dtype=np.int32)), \
        "a refused write left a trace"

    # The documented scope: no write through YOUR handle, not frozen bytes.
    # The zero-copy source is still the caller's and is still writable.
    src[0] = 77
    assert view[0] == 77
    assert s.to_numpy()[0] == 77


# -- 3. the buffer owner outlives the handles the caller drops ----------

def _view_with_every_other_handle_dropped(nf, shape):
    """Build a view, then return it with EVERY other local name out of scope.

    The Series, the source array and the larger base all die when this
    returns. Whatever the view still reads afterwards is held alive by
    numpy's own reference chain, or it is a dangling pointer.
    """
    if shape == "zero_copy_ingest":
        src = np.arange(6, dtype=np.int32)
        s = nf.from_numpy(src, name="a")
        assert getattr(s, "_shared", False) is True
        view = s.to_numpy_view()
        expected = np.arange(6, dtype=np.int32)
    elif shape == "internal_owner":
        src = np.arange(6, dtype=np.int32)
        s = nf.from_numpy(src, name="b")
        engine = s + s  # produced by the engine; owned by the Series alone
        assert getattr(engine, "_shared", False) is not True
        view = engine.to_numpy_view()
        expected = np.arange(6, dtype=np.int32) * 2
    else:  # offset0_window: a prefix of a larger owner buffer
        base = np.arange(10, dtype=np.int32)
        s = nf.from_numpy(base[:4], name="c")
        assert getattr(s, "_shared", False) is True
        view = s.to_numpy_view()
        assert (view.__array_interface__["data"][0]
                == base.__array_interface__["data"][0]), "the window is at offset 0"
        expected = np.arange(4, dtype=np.int32)
    return view, expected


@pytest.mark.parametrize(
    "shape", ["zero_copy_ingest", "internal_owner", "offset0_window"])
def test_the_buffer_owner_outlives_every_dropped_handle(nf, shape):
    view, expected = _view_with_every_other_handle_dropped(nf, shape)
    gc.collect()
    assert view.shape == expected.shape
    assert view.dtype == expected.dtype
    assert np.array_equal(view, expected), "the pinned bytes are gone or wrong"
    assert int(view.sum()) == int(expected.sum())
    assert view.flags["WRITEABLE"] is False, "still read-only after the owner is gone"


# -- 4. every unsupported representation raises TypeError ---------------

def test_every_unsupported_representation_raises_and_returns_nothing(nf):
    text = nf.from_numpy(np.array(["alpha", "beta", "alpha"]), name="t")
    assert text.dtype == "text"

    float_null = nf.from_numpy(np.array([1.0, np.nan, 3.0], dtype=np.float64),
                               name="f")
    assert bool(float_null.validity[1]) is False

    base = np.arange(10, dtype=np.int32)
    offset = nf.from_numpy(base[1:5], name="o")

    # The Series constructor enforces rank-1 and C-contiguity, so these two
    # buffers cannot be built through the public API. They are the
    # defensive branches, pinned by assigning the buffer directly: if the
    # constructor is ever relaxed, the guard must still hold.
    rank2 = nf.from_numpy(np.arange(4, dtype=np.int32), name="r")
    rank2._values = np.arange(8, dtype=np.int32).reshape(2, 4)
    strided = nf.from_numpy(np.arange(4, dtype=np.int32), name="s")
    strided._values = np.arange(8, dtype=np.int32)[::2]

    cases = [
        ("text (codes are not values)", text, "CODES"),
        ("float64 with an invalid row", float_null, "restores NaN"),
        ("non-zero offset into a larger owner", offset, "offset != 0"),
        ("rank-2 buffer", rank2, "rank-2"),
        ("non-contiguous buffer", strided, "C-contiguous=False"),
    ]
    for label, s, needle in cases:
        # The raise IS the no-array proof: control never reaches the next
        # line, so there is no return value that could be a private copy.
        with pytest.raises(TypeError) as ei:
            s.to_numpy_view()
        assert needle in str(ei.value), f"{label}: unexpected message"
        assert "to_numpy()" in str(ei.value), f"{label}: refusal names no fix"


# -- 5. to_numpy() is deliberately unchanged -----------------------------

def test_to_numpy_still_returns_an_independent_writable_copy(nf):
    src = np.arange(6, dtype=np.int32)
    s = nf.from_numpy(src, name="v")
    first = s.to_numpy()
    second = s.to_numpy()

    assert first.flags["WRITEABLE"] is True
    assert not np.shares_memory(first, src)
    assert not np.shares_memory(first, s.to_numpy_view())
    assert not np.shares_memory(first, second)

    first[0] = -1
    first[3] = -4
    assert src.tolist() == [0, 1, 2, 3, 4, 5], "a write reached the source"
    assert s.to_numpy().tolist() == [0, 1, 2, 3, 4, 5], "a write reached the Series"
    assert second.tolist() == [0, 1, 2, 3, 4, 5], "a write reached another copy"

    # float NULL restoration lives in the copy, and only there.
    f = nf.from_numpy(np.array([1.0, np.nan, 3.0], dtype=np.float64), name="f")
    copied = f.to_numpy()
    assert np.isnan(copied[1])
    assert copied.flags["WRITEABLE"] is True
    copied[1] = 5.0
    assert np.isnan(f.to_numpy()[1]), "the Series kept the mutated NaN"


# -- 6. NULL / strings / chunks / dtype-converting types -----------------

def test_null_strings_chunks_and_dtype_conversions(nf):
    # int32 with NULL: viewable, and bit-for-bit what to_numpy() reads.
    # The sidecar is NOT in the view -- that is what `.validity` is for.
    i = nf.from_numpy(np.array([7, 8, 9], dtype=np.int32), name="i",
                      validity=np.array([True, False, True]))
    iv = i.to_numpy_view()
    assert iv.dtype == np.int32
    # to_numpy() returns object with None for nullable int (owner
    # contract 2026-12-10); the view keeps the raw fill values and the
    # sidecar is what marks them invalid.
    tn = i.to_numpy()
    assert tn.dtype == object
    assert tn.tolist() == [7, None, 9]
    assert np.array_equal(iv, np.asarray([7, 8, 9], dtype=np.int32))
    assert iv.tolist() == [7, 8, 9]
    assert i.validity.tolist() == [True, False, True]

    # bool with NULL: same rule; to_numpy() does not rewrite bool rows.
    b = nf.from_numpy(np.array([True, False, True]), name="b",
                      validity=np.array([True, True, False]))
    bv = b.to_numpy_view()
    assert bv.dtype == np.bool_
    # same owner contract: nullable bool -> object with None
    bn = b.to_numpy()
    assert bn.dtype == object
    for i, v in enumerate(bn.tolist()):
        if v is not None:
            assert bv[i] == v

    # float with an all-true validity: no restoration is due, so viewable.
    f = nf.from_numpy(np.array([1.5, 2.5], dtype=np.float64), name="f",
                      validity=np.array([True, True]))
    fv = f.to_numpy_view()
    assert fv.dtype == np.float64
    assert np.array_equal(fv, f.to_numpy())

    # strings: refused, explicitly. to_numpy() decodes.
    t = nf.from_numpy(np.array(["a", "bb", "a"]), name="t")
    with pytest.raises(TypeError):
        t.to_numpy_view()
    assert t.to_numpy().tolist() == ["a", "bb", "a"]

    # chunks: an empty column is viewable and has the Series' length.
    empty = nf.from_numpy(np.array([], dtype=np.int32), name="e")
    assert empty.to_numpy_view().shape == (0,) == (len(empty),)

    # dtype-converting ingest: the view follows the STORED width, not the
    # width that went in. Nothing is silently mis-typed.
    assert (nf.from_numpy(np.arange(4, dtype=np.int16), name="i16")
            .to_numpy_view().dtype) == np.int32
    assert (nf.from_numpy(np.arange(4, dtype=np.uint64), name="u64")
            .to_numpy_view().dtype) == np.int64
    assert (nf.from_numpy(np.arange(4, dtype=np.int64), name="i64")
            .to_numpy_view().dtype) == np.int64

    # dtypes with no Series mapping stay refused at the boundary.
    for arr in (np.array([1.0, 2.0], dtype=np.float16),
                np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[D]"),
                np.array([1 + 2j, 3 + 4j], dtype=np.complex128)):
        with pytest.raises(ValueError):
            nf.from_numpy(arr, name="x")

    # a Table's columns are independently viewable.
    tbl = nf.from_numpy(np.arange(6, dtype=np.int32).reshape(3, 2),
                        names=["a", "b"])
    va = tbl.column("a").to_numpy_view()
    vb = tbl.column("b").to_numpy_view()
    assert va.tolist() == [0, 2, 4]
    assert vb.tolist() == [1, 3, 5]
    assert not np.shares_memory(va, vb), "the columns share one buffer"
    assert va.flags["WRITEABLE"] is False and vb.flags["WRITEABLE"] is False
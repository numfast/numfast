"""S18 memory benchmark child: one scenario per fresh process.

Usage: python s18_child.py <scenario> [scale]

Prints one JSON line with RSS checkpoints, peak working set, result size,
timings and (optionally, S18_TRACE=1) tracemalloc peaks.
"""
import gc
import json
import os
import sys
import time

import numpy as np
import psutil

PROC = psutil.Process()


def rss():
    return PROC.memory_info().rss


def peak():
    mi = PROC.memory_info()
    return getattr(mi, "peak_wset", mi.rss)


def snap(tag, marks):
    gc.collect()
    marks[tag] = rss()


SCALE = float(os.environ.get("S18_SCALE", "1"))
TRACE = os.environ.get("S18_TRACE") == "1"
marks = {}
times = {}
tm_peak = {}


def tm_reset():
    import tracemalloc
    tracemalloc.start()
    tracemalloc.reset_peak()


def tm_take(tag):
    if not TRACE:
        return
    import tracemalloc
    cur, pk = tracemalloc.get_traced_memory()
    tm_peak[tag] = pk
    tracemalloc.reset_peak()


def N(x):
    return max(1, int(x * SCALE))


def nbytes_of(obj):
    """Total bytes of a Series / dict of Series / ndarray / list of those."""
    try:
        from numfast._lib.series import Series
    except Exception:
        Series = ()
    if isinstance(obj, dict):
        return sum(nbytes_of(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(nbytes_of(v) for v in obj)
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if Series and isinstance(obj, Series):
        tot = int(np.asarray(obj._values).nbytes)
        if obj._validity is not None:
            tot += int(np.asarray(obj._validity).nbytes)
        sc = obj._sidecar
        if isinstance(sc, dict):
            for v in sc.values():
                if isinstance(v, np.ndarray):
                    tot += int(v.nbytes)
                elif isinstance(v, list):
                    tot += sum(sys.getsizeof(x) for x in v)
                elif hasattr(v, "utf8_data"):
                    tot += int(len(v.utf8_data)) + int(np.asarray(v.offsets).nbytes)
        return tot
    return 0


def timed(fn):
    t0 = time.perf_counter()
    r = fn()
    return r, time.perf_counter() - t0


def result_rows(out):
    l = out.get("left")
    if l is None:
        return 0
    if isinstance(l, tuple):
        return int(len(l[0]))
    return int(len(l))


# ---------------------------------------------------------------- scenarios
def make_join_inputs(n, m, dkey, ncols=1):
    import numfast as nf
    rs = np.random.RandomState(42)
    lk, rk = [], []
    for c in range(ncols):
        lv = rs.randint(0, dkey, size=n).astype(np.int32)
        rv = rs.randint(0, dkey, size=m).astype(np.int32)
        lk.append(nf.from_numpy(lv))
        rk.append(nf.from_numpy(rv))
    lv_ = nf.from_numpy(rs.randint(0, 1 << 20, size=n).astype(np.int32))
    rv_ = nf.from_numpy(rs.randint(0, 1 << 20, size=m).astype(np.int32))
    return lk, lv_, rk, rv_


def sc_join_composite():
    import numfast as nf
    n, m = N(2_000_000), N(1_000_000)
    lk, lv, rk, rv = make_join_inputs(n, m, 500, ncols=2)
    snap("inputs", marks)
    tm_reset()
    out, dt = timed(lambda: nf.join(lk, lv, rk, rv, how="inner"))
    tm_take("join")
    times["op"] = dt
    snap("after_op", marks)
    marks["result_bytes"] = nbytes_of(out)
    marks["result_rows"] = result_rows(out)
    return out


def sc_join_composite_left():
    import numfast as nf
    n, m = N(2_000_000), N(1_000_000)
    lk, lv, rk, rv = make_join_inputs(n, m, 200_000, ncols=2)
    snap("inputs", marks)
    tm_reset()
    out, dt = timed(lambda: nf.join(lk, lv, rk, rv, how="left"))
    tm_take("join")
    times["op"] = dt
    snap("after_op", marks)
    marks["result_bytes"] = nbytes_of(out)
    marks["result_rows"] = result_rows(out)
    return out


def sc_join_single_i32():
    import numfast as nf
    n, m = N(4_000_000), N(400_000)
    lk, lv, rk, rv = make_join_inputs(n, m, 400_000, ncols=1)
    snap("inputs", marks)
    tm_reset()
    out, dt = timed(lambda: nf.join(lk, lv, rk, rv, how="inner"))
    tm_take("join")
    times["op"] = dt
    snap("after_op", marks)
    marks["result_bytes"] = nbytes_of(out)
    marks["result_rows"] = result_rows(out)
    return out


def sc_join_text():
    import numfast as nf
    n, m = N(2_000_000), N(1_000_000)
    rs = np.random.RandomState(42)
    dkey = 50_000
    side = ["word%06d" % i for i in range(dkey)]
    k = nf.from_numpy(np.zeros(1, dtype=np.int32))._kernel
    lv = rs.randint(0, dkey, size=n).astype(np.int32)
    rv = rs.randint(0, dkey, size=m).astype(np.int32)
    lk = [nf.Series(k, "k", lv, "text", sidecar={"values": side})]
    rk = [nf.Series(k, "k", rv, "text", sidecar={"values": side})]
    lval = nf.from_numpy(rs.randint(0, 1 << 20, size=n).astype(np.int32))
    rval = nf.from_numpy(rs.randint(0, 1 << 20, size=m).astype(np.int32))
    snap("inputs", marks)
    tm_reset()
    out, dt = timed(lambda: nf.join(lk, lval, rk, rval, how="inner"))
    tm_take("join")
    times["op"] = dt
    snap("after_op", marks)
    marks["result_bytes"] = nbytes_of(out)
    marks["result_rows"] = result_rows(out)
    return out


def _sort_case(n, dtype, null_share, descending=False):
    import numfast as nf
    rs = np.random.RandomState(42)
    if dtype == "f64":
        v = rs.standard_normal(n)
    elif dtype == "i64":
        v = (rs.randint(0, 1 << 30, size=n).astype(np.int64) << 10
             | rs.randint(0, 1024, size=n))
    elif dtype == "i32":
        v = rs.randint(0, 1 << 20, size=n).astype(np.int32)
    else:
        raise ValueError(dtype)
    valid = None
    if null_share:
        valid = rs.random_sample(n) >= null_share
        v = np.where(valid, v, 0)
    s = nf.from_numpy(v, validity=valid) if valid is not None else nf.from_numpy(v)
    snap("inputs", marks)
    tm_reset()
    out, dt = timed(lambda: s.sort(descending=descending))
    tm_take("sort")
    times["op"] = dt
    snap("after_op", marks)
    marks["result_bytes"] = nbytes_of(out)
    return out


def sc_sort_10m_i64():
    return _sort_case(N(10_000_000), "i64", 0.0)


def sc_sort_10m_f64():
    return _sort_case(N(10_000_000), "f64", 0.0)


def sc_sort_10m_i64_null():
    return _sort_case(N(10_000_000), "i64", 0.1)


def sc_sort_10m_i32():
    return _sort_case(N(10_000_000), "i32", 0.0)


def sc_text_to_pandas():
    import numfast as nf
    n = N(2_000_000)
    rs = np.random.RandomState(42)
    dkey = 10_000
    side = ["s%05d" % i for i in range(dkey)]
    k = nf.from_numpy(np.zeros(1, dtype=np.int32))._kernel
    codes = rs.randint(0, dkey, size=n).astype(np.int32)
    s = nf.Series(k, "t", codes, "text", sidecar={"values": side})
    nf.Series(k, "w", codes[:1000].copy(), "text",
              sidecar={"values": side}).to_pandas()  # warmup: pyarrow import
    snap("inputs", marks)
    tm_reset()
    out, dt = timed(lambda: s.to_pandas())
    tm_take("to_pandas")
    times["op"] = dt
    snap("after_op", marks)
    marks["result_bytes"] = int(out.memory_usage(deep=True))
    return out


def sc_text_from_pandas():
    import numfast as nf
    import pandas as pd
    n = N(2_000_000)
    rs = np.random.RandomState(42)
    dkey = 10_000
    vals = np.array(["s%05d" % i for i in range(dkey)], dtype=object)[
        rs.randint(0, dkey, size=n)]
    ser = pd.Series(vals, dtype="string")
    del vals
    # warmup: first-call pyarrow import is a dependency cost, not NumFast's
    nf.from_pandas(ser[:1000])
    snap("inputs", marks)
    tm_reset()
    out, dt = timed(lambda: nf.from_pandas(ser))
    tm_take("from_pandas")
    times["op"] = dt
    snap("after_op", marks)
    marks["result_bytes"] = nbytes_of(out)
    return out


def sc_text_to_arrow():
    import numfast as nf
    n = N(2_000_000)
    rs = np.random.RandomState(42)
    dkey = 10_000
    side = ["s%05d" % i for i in range(dkey)]
    k = nf.from_numpy(np.zeros(1, dtype=np.int32))._kernel
    codes = rs.randint(0, dkey, size=n).astype(np.int32)
    s = nf.Series(k, "t", codes, "text", sidecar={"values": side})
    snap("inputs", marks)
    tm_reset()
    out, dt = timed(lambda: s.to_arrow())
    tm_take("to_arrow")
    times["op"] = dt
    snap("after_op", marks)
    marks["result_bytes"] = int(out.nbytes)
    return out


SCENARIOS = {k[3:]: v for k, v in sorted(globals().items())
             if k.startswith("sc_")}


def main():
    name = sys.argv[1]
    base = rss()
    import numfast  # noqa: F401
    snap("import", marks)
    out = SCENARIOS[name]()
    del out
    gc.collect()
    snap("after_del", marks)
    res = {
        "scenario": name,
        "scale": SCALE,
        "python": sys.version.split()[0],
        "numfast": getattr(numfast, "__version__", "?"),
        "file": getattr(numfast, "__file__", "?"),
        "rss_before_import": base,
        "rss": marks,
        "peak_rss": peak(),
        "time_s": times,
        "tracemalloc_peak": tm_peak,
    }
    print(json.dumps(res))


if __name__ == "__main__":
    main()

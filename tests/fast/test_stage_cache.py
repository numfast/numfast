# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S23 compute-stage cache: identity, reuse, invalidation, concurrency.

Everything here goes through the public Chain surface
(``materialize`` / ``compile(cache=...)`` / ``cache_report`` /
``cache_explain`` / ``stage_dependencies``) on the shared NfsCache root.
The oracle is an ordinary uncached execution of the same chain (and pandas
where a second opinion matters): a fast reuse of a wrong buffer is the one
failure this file exists to catch.
"""

import json
import multiprocessing as mp
import os
import subprocess
import sys
import textwrap

import numpy as np
import pandas as pd
import pytest

import numfast as nf


# -- helpers ------------------------------------------------------------------

def cache_dir(tmp_path):
    return str(tmp_path / "cache")


def series_df(rows=5000, seed=42, nulls=True):
    rng = np.random.default_rng(seed)
    x = rng.random(rows)
    v = rng.integers(-1000, 1000, rows).astype(np.int64)
    if nulls:
        x[rng.random(rows) < 0.1] = np.nan
        mask = rng.random(rows) < 0.1
        v = v.astype(np.float64)
        v[mask] = np.nan
    return pd.DataFrame({
        "x": x,
        "v": v,
        "k": rng.integers(0, 5, rows).astype(np.int32),
        "ts": pd.date_range("2026-01-01", periods=rows, freq="s"),
    })


def make_table(df=None):
    return nf.from_pandas(series_df() if df is None else df)


def chain_of(table, marks=(), cache=None, policy="auto"):
    app = nf.app()
    q = (table.query()
         .derive("r20", app.c("x").rolling("mean", 20))
         .derive("e", app.c("x").ewm(alpha=0.3))
         .derive("s3", app.c("v").shift(3))
         .derive("cs", app.c("v").cumsum()))
    if marks:
        q = q.materialize(*marks)
    return q


def run(table, marks=(), cache=None, policy="auto"):
    q = chain_of(table, marks, cache, policy)
    out = q.compile(cache=cache, policy=policy) if cache else q.compile()
    return q, out


def assert_same(a, b):
    pd.testing.assert_frame_equal(a.to_pandas(), b.to_pandas(),
                                  check_exact=True)


# -- identity and keys --------------------------------------------------------

@pytest.mark.fast
def test_identity_is_content_based_and_out_names_do_not_matter():
    t = make_table()
    k = nf.get_kernel()
    q1 = t.query().derive("a", nf.app().c("x").rolling("sum", 5))
    q2 = t.query().derive("b", nf.app().c("x").rolling("sum", 5))
    r1 = k.alias["stage_identity"](q1.jobs())
    r2 = k.alias["stage_identity"](q2.jobs())
    by_op1 = [(r["op"], r["key"]) for r in r1 if r["op"] == "rolling_agg"]
    by_op2 = [(r["op"], r["key"]) for r in r2 if r["op"] == "rolling_agg"]
    assert by_op1 and by_op1 == by_op2, "out names must not enter identity"


@pytest.mark.fast
def test_identity_changes_with_a_parameter_and_with_source_content():
    t = make_table()
    k = nf.get_kernel()
    app = nf.app()

    def roll_key(df, window):
        q = nf.from_pandas(df).query().derive(
            "r", app.c("x").rolling("mean", window))
        recs = k.alias["stage_identity"](q.jobs())
        return [r["key"] for r in recs if r["op"] == "rolling_agg"][0]

    df = series_df(2000, nulls=False)
    base = roll_key(df, 10)
    assert roll_key(df, 20) != base, "window is part of identity"
    df2 = df.copy()
    df2.loc[7, "x"] += 1.0
    assert roll_key(df2, 10) != base, "one changed source value changes it"


@pytest.mark.fast
def test_identity_covers_validity_not_just_values():
    k = nf.get_kernel()
    app = nf.app()
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
    df_null = df.copy()
    df_null.loc[2, "x"] = np.nan

    def key(df):
        q = nf.from_pandas(df).query().derive(
            "r", app.c("x").rolling("mean", 2))
        recs = k.alias["stage_identity"](q.jobs())
        return [r["key"] for r in recs if r["op"] == "rolling_agg"][0]

    assert key(df) != key(df_null)


@pytest.mark.fast
def test_key_fields_carry_contract_dtype_and_versions():
    t = make_table()
    k = nf.get_kernel()
    q = t.query().derive("r", nf.app().c("x").rolling("mean", 5))
    recs = k.alias["stage_identity"](q.jobs())
    rec = [r for r in recs if r["op"] == "rolling_agg"][0]
    kf = k.alias["stage_key_fields"](rec, "float64")
    assert kf["kind"] == "compute-stage"
    assert kf["contract"] == "window-v1"
    assert kf["dtype"] == "float64"
    assert kf["determinism"]["backend"] == "cpu"
    assert kf["nfs"]["name"] == "nfs-v1"
    assert kf["identity"] == rec["key"]
    assert "null_rules" in kf and "precision" in kf
    changed = k.alias["stage_key_fields"](rec, "float32")
    assert changed["dtype"] != kf["dtype"]


@pytest.mark.fast
def test_nondeterministic_and_multi_buffer_ops_are_excluded_by_name():
    k = nf.get_kernel()
    reg = k.alias["stage_registry"]()
    for op in ("rng_fill_i32", "rng_permutation", "groupby", "groupby_multi",
               "text_decode", "series"):
        assert reg[op]["cacheable"] is False, op
        assert reg[op]["reason"], op
    for op in ("rolling_agg", "ewm_agg", "shift", "cumsum", "reduce"):
        assert reg[op]["cacheable"] is True, op


@pytest.mark.fast
def test_opaque_param_makes_the_node_and_descendants_uncacheable():
    # A native dictionary body carrier has no content identity: the node
    # must be refused with a reason, and so must everything downstream.
    from numfast._lib.series import Series
    k = nf.get_kernel()
    body = k.alias["dictionary_body"](b"abc", np.array([0, 3], dtype=np.int32))
    jobs = [
        {"op": "series", "out": "s", "inputs": [],
         "params": {"values": np.array([0, 1], dtype=np.int32),
                    "dtype": "text", "sidecar": body}},
        {"op": "shift", "out": "d", "inputs": ["s"], "params": {"periods": 1}},
    ]
    recs = k.alias["stage_identity"](jobs)
    assert recs[0]["key"] is None and recs[0]["reason"]
    assert recs[1]["key"] is None, "downstream of an opaque node is refused"


# -- reuse, pruning and correctness ------------------------------------------

@pytest.mark.fast
def test_reuse_skips_the_stage_and_returns_the_plain_result(tmp_path):
    t = make_table()
    c = cache_dir(tmp_path)
    q, first = run(t, marks=("r20",), cache=c)
    rep1 = q.cache_report()
    assert rep1["counts"]["hits"] == 0
    q2, second = run(t, marks=("r20",), cache=c)
    rep2 = q2.cache_report()
    assert rep2["counts"]["hits"] >= 1
    assert rep2["counts"]["jobs_skipped"] >= 1
    assert_same(first, second)
    assert_same(second, chain_of(t).compile())


@pytest.mark.fast
def test_reused_stage_feeds_a_downstream_stage(tmp_path):
    # The injected stage must exist as a source node in the executed graph:
    # a downstream window reads it. Without that, the graph would have a
    # dangling input (or, worse, a stale one).
    t = make_table(series_df(3000, nulls=False))
    c = cache_dir(tmp_path)
    app = nf.app()
    q = (t.query()
         .derive("r20", app.c("x").rolling("mean", 20))
         .derive("s20", app.c("r20").rolling("sum", 5))
         .materialize("r20"))
    first = q.compile(cache=c).to_pandas()
    q2 = (t.query()
          .derive("r20", app.c("x").rolling("mean", 20))
          .derive("s20", app.c("r20").rolling("sum", 5))
          .materialize("r20"))
    second = q2.compile(cache=c).to_pandas()
    rep = q2.cache_report()
    assert rep["counts"]["hits"] >= 1
    by_out = {s["out"]: s for s in rep["stages"]}
    reused = [s for s in by_out.values() if s["state"] == "hit"]
    assert reused, "r20 must be reused"
    # r20's own producer (rolling over x) is gone from the executed graph,
    # while s20 still computed from the injected r20.
    pd.testing.assert_frame_equal(first, second, check_exact=True)


@pytest.mark.fast
def test_reuse_carries_null_validity(tmp_path):
    t = make_table(series_df(rows=3000, nulls=True))
    c = cache_dir(tmp_path)
    _, first = run(t, marks=("s3",), cache=c)
    q2, second = run(t, marks=("s3",), cache=c)
    assert q2.cache_report()["counts"]["hits"] >= 1
    assert_same(first, second)
    assert second.to_pandas()["s3"].isna().any()


@pytest.mark.fast
def test_changed_parameter_is_a_new_stage_not_a_stale_hit(tmp_path):
    t = make_table()
    c = cache_dir(tmp_path)
    app = nf.app()
    q = t.query().derive("r", app.c("x").rolling("mean", 10)).materialize("r")
    a = q.compile(cache=c).to_pandas()
    q2 = t.query().derive("r", app.c("x").rolling("mean", 11)).materialize("r")
    b = q2.compile(cache=c).to_pandas()
    rep = q2.cache_report()
    assert rep["counts"]["hits"] == 0, "a different window must miss"
    assert not a.equals(b)
    # the original entry is still valid and still returns the original answer
    q3 = t.query().derive("r", app.c("x").rolling("mean", 10)).materialize("r")
    assert q3.compile(cache=c).to_pandas().equals(a)


@pytest.mark.fast
def test_changed_source_column_invalidates_only_dependent_stages(tmp_path):
    t = make_table(series_df(2000, nulls=False))
    c = cache_dir(tmp_path)
    app = nf.app()
    q = (t.query()
         .derive("a", app.c("x").rolling("mean", 10))
         .derive("b", app.c("v").rolling("mean", 10))
         .materialize("a", "b"))
    q.compile(cache=c)
    df2 = series_df(2000, nulls=False)
    df2["x"] = df2["x"] + 1.0          # only 'a' depends on x
    q2 = (nf.from_pandas(df2).query()
          .derive("a", app.c("x").rolling("mean", 10))
          .derive("b", app.c("v").rolling("mean", 10))
          .materialize("a", "b"))
    q2.compile(cache=c)
    states = {s["out"]: s["state"] for s in q2.cache_report()["stages"]}
    hits = [o for o, s in states.items() if s == "hit"]
    recomputed = [o for o, s in states.items()
                  if s in ("miss", "written", "skipped-cheap")]
    assert recomputed, "the changed column must be recomputed"
    assert hits, "the independent column must still be reused"


@pytest.mark.fast
def test_materialized_stage_survives_a_process_restart(tmp_path):
    t = make_table()
    c = cache_dir(tmp_path)
    _, first = run(t, marks=("r20",), cache=c)
    script = textwrap.dedent(f"""
        import sys, json
        sys.path.insert(0, {str(_src_dir())!r})
        import numfast as nf, numpy as np, pandas as pd
        rng = np.random.default_rng(42)
        rows = 5000
        x = rng.random(rows); v = rng.integers(-1000, 1000, rows).astype(np.int64)
        x[rng.random(rows) < 0.1] = np.nan
        mask = rng.random(rows) < 0.1
        v = v.astype(np.float64); v[mask] = np.nan
        df = pd.DataFrame({{"x": x, "v": v, "k": rng.integers(0, 5, rows).astype(np.int32),
                           "ts": pd.date_range("2026-01-01", periods=rows, freq="s")}})
        app = nf.app()
        q = (nf.from_pandas(df).query()
             .derive("r20", app.c("x").rolling("mean", 20))
             .derive("e", app.c("x").ewm(alpha=0.3))
             .derive("s3", app.c("v").shift(3))
             .derive("cs", app.c("v").cumsum())
             .materialize("r20"))
        out = q.compile(cache={c!r})
        rep = q.cache_report()
        print(json.dumps({{"hits": rep["counts"]["hits"],
                          "skipped": rep["counts"]["jobs_skipped"],
                          "digest": nf.app().c("x").__class__.__name__}}))
    """)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(_src_dir()), str(_builder_dir())])
    res = subprocess.run([sys.executable, "-c", script], capture_output=True,
                         text=True, env=env)
    assert res.returncode == 0, res.stderr
    out = json.loads(res.stdout.strip().splitlines()[-1])
    assert out["hits"] >= 1
    assert out["skipped"] >= 1


@pytest.mark.fast
def test_unrelated_columns_do_not_share_an_entry(tmp_path):
    t = make_table(series_df(2000, nulls=False))
    c = cache_dir(tmp_path)
    app = nf.app()
    q = t.query().derive("a", app.c("x").rolling("mean", 10)).materialize("a")
    q.compile(cache=c)
    n_before = nf.cache_info(cache_dir=c)["valid_entries"]
    q2 = t.query().derive("a", app.c("v").rolling("mean", 10)).materialize("a")
    q2.compile(cache=c)
    n_after = nf.cache_info(cache_dir=c)["valid_entries"]
    assert n_after == n_before + 1


# -- property and mutation checks ---------------------------------------------

@pytest.mark.fast
def test_property_random_chains_cache_equals_plain(tmp_path):
    rng = np.random.default_rng(1234)
    c = cache_dir(tmp_path)
    app = nf.app()
    for _ in range(10):
        n = int(rng.integers(800, 3000))
        null_rate = float(rng.random())
        w = int(rng.integers(2, 20))
        agg = str(rng.choice(["sum", "mean", "min", "max", "stddev"]))
        alpha = float(rng.uniform(0.05, 0.9))
        lag = int(rng.integers(0, 5))
        df = pd.DataFrame({
            "x": rng.random(n),
            "v": rng.integers(0, 100, n).astype(np.int64)})
        df.loc[rng.random(n) < null_rate, "x"] = np.nan

        def build():
            return (nf.from_pandas(df).query()
                    .derive("r", app.c("x").rolling(agg, w))
                    .derive("e", app.c("x").ewm(alpha=alpha, adjust=False))
                    .derive("l", app.c("v").shift(lag))
                    .materialize("r", "e"))

        plain = build().compile().to_pandas()
        q1 = build()
        q1.compile(cache=c, min_rows=1, min_bytes=1)
        q2 = build()
        cached = q2.compile(cache=c, min_rows=1, min_bytes=1).to_pandas()
        assert q2.cache_report()["counts"]["hits"] >= 1, (w, agg, alpha)
        pd.testing.assert_frame_equal(plain, cached, check_exact=True)
        blocked = build().compile(block_rows=257).to_pandas()
        pd.testing.assert_frame_equal(plain, blocked, check_exact=True)


@pytest.mark.fast
def test_mutating_the_source_between_runs_is_never_reused(tmp_path):
    # query() snapshots its sources, so a caller's later mutation is new bytes
    # and therefore a new identity: the cache cannot serve the old stage.
    c = cache_dir(tmp_path)
    df = series_df(1500, nulls=False)
    app = nf.app()

    def build(frame):
        return (nf.from_pandas(frame).query()
                .derive("r", app.c("x").rolling("mean", 10))
                .materialize("r"))

    first = build(df).compile(cache=c).to_pandas()
    df2 = df.copy()
    df2.loc[10, "x"] = df2.loc[10, "x"] + 1.0
    q = build(df2)
    got = q.compile(cache=c).to_pandas()
    assert q.cache_report()["counts"]["hits"] == 0
    pd.testing.assert_frame_equal(got, build(df2).compile().to_pandas(),
                                  check_exact=True)
    assert not got.equals(first)


@pytest.mark.fast
def test_policy_read_never_writes_and_payload_verify_reads(tmp_path):
    c = cache_dir(tmp_path)
    t = make_table(series_df(1000, nulls=False))
    q = t.query().derive("r", nf.app().c("x").rolling("mean", 10))
    q = q.materialize("r")
    q.compile(cache=c, policy="read")
    assert nf.cache_info(cache_dir=c)["valid_entries"] == 0
    q.compile(cache=c)
    assert nf.cache_info(cache_dir=c)["valid_entries"] == 1
    q2 = t.query().derive("r", nf.app().c("x").rolling("mean", 10))
    q2 = q2.materialize("r")
    out = q2.compile(cache=c, verify="payload")
    assert q2.cache_report()["counts"]["hits"] >= 1
    pd.testing.assert_frame_equal(out.to_pandas(), q.compile().to_pandas(),
                                  check_exact=True)


@pytest.mark.fast
def test_group_reuses_its_upstream_window(tmp_path):
    c = cache_dir(tmp_path)
    df = series_df(4000, nulls=False)
    app = nf.app()

    def build():
        q = nf.from_pandas(df).query()
        q = q.using_cache(c, min_rows=1, min_bytes=1)
        q = q.derive("r", app.c("x").rolling("mean", 10))
        return q.group("k", {"r": ("mean", "count")})

    a = build()
    out1 = a.compile().to_pandas()
    b = build()
    out2 = b.compile().to_pandas()
    assert b.cache_report()["counts"]["hits"] >= 1
    pd.testing.assert_frame_equal(out1, out2, check_exact=True)


# -- concurrency and recovery -------------------------------------------------
def _worker(args):
    cache, rows, seed = args
    import numfast as nf
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"x": rng.random(rows), "v": rng.random(rows)})
    app = nf.app()
    q = (nf.from_pandas(df).query()
         .derive("r", app.c("x").rolling("mean", 50))
         .materialize("r"))
    out = q.compile(cache=cache)
    rep = q.cache_report()
    return ([float(v) for v in np.asarray(out.to_pandas()["r"].fillna(-1.0))],
            rep["counts"], len(rep["concurrent_writers"]))


@pytest.mark.fast
def test_concurrent_processes_converge_on_one_entry(tmp_path):
    c = cache_dir(tmp_path)
    ctx = mp.get_context("spawn")
    with ctx.Pool(4) as pool:
        results = pool.map(_worker, [(c, 20000, 42)] * 4)
    answers = [r[0] for r in results]
    assert all(a == answers[0] for a in answers), "all processes must agree"
    info = nf.cache_info(cache_dir=c)
    assert info["valid_entries"] == 1, info["entry_count"]
    # One process computes and publishes. The others reuse: either at lookup
    # (hit) or when their own publication finds the entry already complete
    # (concurrent writer). Every one of them must reuse somehow.
    reused = sum(r[1]["hits"] for r in results) + sum(r[2] for r in results)
    assert reused >= 3, [r[1:] for r in results]


@pytest.mark.fast
def test_unfinished_entry_is_never_valid(tmp_path):
    import shutil
    t = make_table(series_df(1000, nulls=False))
    c = cache_dir(tmp_path)
    q = t.query().derive("r", nf.app().c("x").rolling("mean", 10))
    q = q.materialize("r")
    q.compile(cache=c)
    info = nf.cache_info(cache_dir=c)
    assert info["valid_entries"] == 1
    entry = info["entries"][0]["entry_dir"]
    # Simulate a writer killed between payload rename and manifest commit.
    man = os.path.join(entry, "manifest.json")
    backup = man + ".bak"
    shutil.move(man, backup)
    try:
        q2 = t.query().derive("r", nf.app().c("x").rolling("mean", 10))
        q2 = q2.materialize("r")
        q2.compile(cache=c, policy="read")
        assert q2.cache_report()["counts"]["hits"] == 0
    finally:
        shutil.move(backup, man)
    q3 = t.query().derive("r", nf.app().c("x").rolling("mean", 10))
    q3 = q3.materialize("r")
    q3.compile(cache=c, policy="read")
    assert q3.cache_report()["counts"]["hits"] >= 1


@pytest.mark.fast
def test_corrupt_payload_is_a_miss_with_a_reason_and_rebuilds(tmp_path):
    t = make_table(series_df(1000, nulls=False))
    c = cache_dir(tmp_path)
    app = nf.app()
    q = t.query().derive("r", app.c("x").rolling("mean", 10)).materialize("r")
    first = q.compile(cache=c).to_pandas()
    entry = nf.cache_info(cache_dir=c)["entries"][0]
    payload = entry["payload"]
    data = bytearray(open(payload, "rb").read())
    data[-40:-20] = b"\x00" * 20      # damage page bytes, keep the size
    open(payload, "wb").write(bytes(data))
    q2 = t.query().derive("r", app.c("x").rolling("mean", 10)).materialize("r")
    got = q2.compile(cache=c).to_pandas()
    rep = q2.cache_report()
    assert rep["counts"]["hits"] == 0
    assert any("payload" in (s["reason"] or "") or "corrupt" in
               (s["reason"] or "") for s in rep["stages"])
    pd.testing.assert_frame_equal(got, first)


@pytest.mark.fast
def test_cache_failures_never_fail_the_query(tmp_path):
    # A path that cannot be a cache root: a regular file.
    bad = tmp_path / "not-a-dir"
    bad.write_text("x")
    t = make_table(series_df(500, nulls=False))
    q = t.query().derive("r", nf.app().c("x").rolling("mean", 10))
    q = q.materialize("r")
    out = q.compile(cache=str(bad))
    assert out is not None
    rep = q.cache_report()
    assert rep["write_errors"] or any(s["state"] == "write-failed"
                                      for s in rep["stages"])


# -- bounds and management ----------------------------------------------------

@pytest.mark.fast
def test_max_bytes_bounds_the_shared_root(tmp_path):
    t = make_table(series_df(2000, nulls=False))
    c = cache_dir(tmp_path)
    app = nf.app()
    for w in (10, 20, 30):
        q = (t.query().derive("r", app.c("x").rolling("mean", w))
             .materialize("r"))
        q.compile(cache=c, max_bytes=1)
        total = nf.cache_info(cache_dir=c)["total_bytes"]
        assert total <= 1 or nf.cache_info(cache_dir=c)["valid_entries"] == 1


@pytest.mark.fast
def test_max_bytes_bounds_the_root_after_read_only_hits(tmp_path):
    # Publication evicts on a write; a run that only READ hits must still
    # honour the bound (it protects the entry it just used).
    t = make_table(series_df(2000, nulls=False))
    c = cache_dir(tmp_path)
    app = nf.app()
    for w in (10, 20):
        q = (t.query().derive(f"r{w}", app.c("x").rolling("mean", w))
             .materialize(f"r{w}"))
        q.compile(cache=c)
    assert nf.cache_info(cache_dir=c)["valid_entries"] == 2
    q = (t.query().derive("r10", app.c("x").rolling("mean", 10))
         .materialize("r10"))
    got = q.compile(cache=c, max_bytes=1)
    rep = q.cache_report()
    assert rep["counts"]["hits"] >= 1
    assert rep["evicted"]["entries"] >= 1
    assert nf.cache_info(cache_dir=c)["valid_entries"] == 1
    want = (t.query().derive("r10", app.c("x").rolling("mean", 10))
            .compile().to_pandas())
    pd.testing.assert_frame_equal(got.to_pandas(), want, check_exact=True)


@pytest.mark.fast
def test_read_and_write_knobs_are_independent(tmp_path):
    # read=False, write=True: execute everything and publish; never look up.
    t = make_table(series_df(1000, nulls=False))
    c = cache_dir(tmp_path)
    app = nf.app()

    def build():
        return (t.query().derive("r", app.c("x").rolling("mean", 10))
                .materialize("r"))

    q = build()
    plain = q.compile().to_pandas()
    q = build()
    out = q.compile(cache={"dir": c, "read": False, "write": True})
    rep = q.cache_report()
    assert rep["counts"]["hits"] == 0
    assert rep["bytes_written"] > 0
    assert nf.cache_info(cache_dir=c)["valid_entries"] == 1
    pd.testing.assert_frame_equal(out.to_pandas(), plain, check_exact=True)
    # the published entry is now servable to a normal run
    q2 = build()
    q2.compile(cache=c)
    assert q2.cache_report()["counts"]["hits"] >= 1
    # read=True, write=False: reuse what exists, publish nothing new
    c2 = cache_dir(tmp_path / "c2")
    q3 = build()
    q3.compile(cache={"dir": c2, "read": True, "write": False})
    assert q3.cache_report()["counts"]["hits"] == 0
    assert nf.cache_info(cache_dir=c2)["valid_entries"] == 0


@pytest.mark.fast
def test_map_param_identity_is_injective_over_key_types():
    # str(k) used to make int 1 and str "1" the same map key: two different
    # param dicts shared one identity (a wrong cache hit by construction).
    k = nf.get_kernel()
    base = {"values": np.array([1, 2], dtype=np.int32), "dtype": "int32"}

    def key(extra):
        job = {"op": "series", "out": "s", "inputs": [],
               "params": dict(base, extra=extra)}
        return k.alias["stage_identity"]([job])[0]["key"]

    assert key({1: "a"}) != key({"1": "a"})
    assert key({1: "a"}) == key({1: "a"})
    # insertion order is irrelevant
    assert key({"b": 2, "a": 1}) == key({"a": 1, "b": 2})


@pytest.mark.fast
def test_clear_removes_compute_entries_but_not_user_nfs(tmp_path):
    t = make_table(series_df(1000, nulls=False))
    c = cache_dir(tmp_path)
    q = t.query().derive("r", nf.app().c("x").rolling("mean", 10))
    q = q.materialize("r")
    q.compile(cache=c)
    user = tmp_path / "mine.nfs"
    nf.save(t, str(user))
    assert nf.cache_info(cache_dir=c)["valid_entries"] >= 1
    nf.cache_clear(cache_dir=c)
    assert nf.cache_info(cache_dir=c)["valid_entries"] == 0
    assert user.exists(), "clearing the cache must never delete user data"
    nf.open(str(user))


@pytest.mark.fast
def test_dry_dependency_check_executes_nothing(tmp_path):
    t = make_table(series_df(1000, nulls=False))
    c = cache_dir(tmp_path)
    q = t.query().derive("r", nf.app().c("x").rolling("mean", 10))
    q = q.materialize("r")
    rep0 = q.stage_dependencies(cache_dir=c)
    assert rep0["counts"]["hits"] == 0
    assert q._bufs is None, "a dependency check must not execute the chain"
    q.compile(cache=c)
    rep1 = q.stage_dependencies(cache_dir=c)
    assert rep1["counts"]["hits"] >= 1


@pytest.mark.fast
def test_explain_reports_states_reasons_and_cost(tmp_path):
    t = make_table(series_df(1000, nulls=False))
    c = cache_dir(tmp_path)
    q = t.query().derive("r", nf.app().c("x").rolling("mean", 10))
    q = q.materialize("r")
    q.compile(cache=c)
    text = q.cache_explain()
    assert "rolling_agg" in text and "written" in text
    q2 = t.query().derive("r", nf.app().c("x").rolling("mean", 10))
    q2 = q2.materialize("r")
    q2.compile(cache=c)
    assert "hit" in q2.cache_explain()


def _src_dir():
    import numfast
    return os.path.dirname(os.path.dirname(os.path.abspath(numfast.__file__)))


def _builder_dir():
    import builder
    return os.path.dirname(os.path.dirname(os.path.abspath(builder.__file__)))

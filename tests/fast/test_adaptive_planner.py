# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S24 adaptive execution planner: cost model, decisions, safety.

The pure layers are tested with exact numbers (a synthetic profile is passed
in, never read from disk), and the integration goes through the public Chain
surface (``compile(adaptive=...)`` / ``adaptive_report()`` /
``adaptive_explain()``). The two properties this file exists to prove:

* a WRONG cost estimate can change a choice but never a result -- the chosen
  plan still runs through the same exact executor and content-addressed
  cache, fuzzed with absurd profiles;
* a changed upstream dependency or semantic contract is never served from a
  stale artifact, whatever the planner chose.
"""

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import numfast as nf

REPO = Path(__file__).resolve().parents[2]


# -- helpers ------------------------------------------------------------------

def bench_module(name):
    """Load an S24 benchmark script as a module (stdlib-only at import)."""
    path = REPO / "benchmarks" / "s24_adaptive_planner" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"s24_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def kernel():
    return nf.get_kernel()


def A(name):
    return kernel().alias[name]


def synthetic_profile():
    """A tiny in-memory profile with exact, round numbers."""
    return {
        "schema": "nf-adaptive-cost-v1",
        "model_version": "test-profile",
        "numfast_version": "0.3.0",
        "hardware": {"cpu": "test", "platform": "test"},
        "estimates": {
            "op.rolling_agg": {
                "unit": "ms_per_row", "dtype": "float64",
                "confidence": "high", "repeats": 3,
                "source": "unit-test",
                "points": [[1000, 1.0, 0.1], [10000, 10.0, 1.0]],
            },
            "op.ewm_agg": {
                "unit": "ms_per_row", "confidence": "high",
                "points": [[1000, 2.0, 0.1], [10000, 20.0, 1.0]],
            },
            "cache.read": {
                "unit": "ms_per_mb", "confidence": "high",
                "points": [[0.01, 0.005, 0.0], [1, 0.5, 0.01],
                           [100, 50.0, 1.0]],
            },
            "cache.write": {
                "unit": "ms_per_mb", "confidence": "high",
                "points": [[0.01, 0.05, 0.0], [1, 5.0, 0.01],
                           [100, 500.0, 10.0]],
            },
            "block.overhead_ms": {
                "unit": "ms_per_block", "confidence": "low",
                "points": [[2, 1.0, 0.2], [100, 20.0, 2.0]],
            },
        },
    }


def series_df(rows=4000, seed=42):
    rng = np.random.default_rng(seed)
    x = rng.random(rows)
    x[rng.random(rows) < 0.1] = np.nan
    return pd.DataFrame({
        "x": x,
        "v": rng.integers(-100, 100, rows).astype(np.int64),
        "k": rng.integers(0, 5, rows).astype(np.int32),
    })


def make_table(df=None):
    return nf.from_pandas(series_df() if df is None else df)


def chain_of(table, marks=("r20", "e")):
    app = nf.app()
    q = (table.query()
         .derive("r20", app.c("x").rolling("mean", 20))
         .derive("e", app.c("x").ewm(alpha=0.3, adjust=False)))
    if marks:
        q = q.materialize(*marks)
    return q


def plain_answer(table):
    return _plain_window(table, 20)


def _plain_window(table, window):
    app = nf.app()
    q = (table.query()
         .derive("r20", app.c("x").rolling("mean", window))
         .derive("e", app.c("x").ewm(alpha=0.3, adjust=False)))
    return q.compile().to_pandas()


def assert_same(a, b):
    pd.testing.assert_frame_equal(a, b, check_exact=True)


# -- cost model ---------------------------------------------------------------

@pytest.mark.fast
def test_cost_estimate_interpolates_inside_the_measured_span():
    prof = synthetic_profile()
    fn = A("adaptive_cost")
    lo = fn(prof, "op", "rolling_agg", 1000)
    mid = fn(prof, "op", "rolling_agg", 5500)
    hi = fn(prof, "op", "rolling_agg", 10000)
    assert lo["known"] and hi["known"] and mid["known"]
    assert lo["value"] == pytest.approx(1.0)
    assert hi["value"] == pytest.approx(10.0)
    # linear interpolation between measured points, not a guessed exponent
    assert mid["value"] == pytest.approx(5.5)
    assert mid["inside_span"] is True


@pytest.mark.fast
def test_cost_estimate_is_unknown_outside_the_measured_span():
    prof = synthetic_profile()
    fn = A("adaptive_cost")
    # above: 4x the largest measured point is the cap; beyond it: unknown.
    far = fn(prof, "op", "rolling_agg", 40001)
    assert far["known"] is False
    assert "outside the measured span" in (far["reason"] or "")
    edge = fn(prof, "op", "rolling_agg", 40000)
    assert edge["known"] is True and edge.get("extrapolated") is True
    assert edge["confidence"] == "low"
    # below: no measurement means unknown, never the smallest point's cost
    low = fn(prof, "op", "rolling_agg", 500)
    assert low["known"] is False


@pytest.mark.fast
def test_cost_estimate_of_an_unmeasured_op_is_unknown_never_a_constant():
    fn = A("adaptive_cost")
    res = fn(synthetic_profile(), "op", "sort", 1000)
    assert res["known"] is False
    assert "not measured" in (res["reason"] or "")
    assert "value" not in res


@pytest.mark.fast
def test_cost_estimate_without_a_profile_is_unknown():
    fn = A("adaptive_cost")
    res = fn(None, "op", "rolling_agg", 1000)
    assert res["known"] is False


@pytest.mark.fast
def test_cost_profile_info_reports_staleness_and_versions():
    prof = synthetic_profile()
    prof["generated"] = "2000-01-01T00:00:00+00:00"
    info = A("adaptive_profile_info")(prof)
    assert info["known"] is True
    assert info["stale"] is True
    assert any("days old" in r for r in info["stale_reasons"])
    assert info["entries"] == 5


# -- decision rules -----------------------------------------------------------

@pytest.mark.fast
def test_break_even_is_the_exact_crossing_not_a_hit_is_faster_claim():
    be = A("adaptive_break_even")(100.0, 10.0, 50.0)
    # N* = (100 + 50 - 10) / (100 - 10) = 140/90
    assert be["known"] is True
    assert be["break_even_runs"] == pytest.approx(140 / 90, rel=1e-3)
    # at N* both horizons cost the same; before it the cache loses
    assert be["cached"]["1"] > be["baseline"]["1"]
    assert be["cached"]["2"] < be["baseline"]["2"]


@pytest.mark.fast
def test_break_even_refuses_when_a_hit_costs_at_least_the_recompute():
    be = A("adaptive_break_even")(100.0, 100.0, 1.0)
    assert be["known"] is False
    assert "never profitable" in be["reason"]
    be2 = A("adaptive_break_even")(100.0, 150.0, 1.0)
    assert be2["known"] is False


@pytest.mark.fast
def test_break_even_is_unknown_when_any_cost_is_unknown():
    be = A("adaptive_break_even")(100.0, None, 50.0)
    assert be["known"] is False
    assert "unknown" in be["reason"]


@pytest.mark.fast
def test_forecast_repeats_prefers_evidence_and_defaults_to_one(tmp_path):
    # explicit beats everything: the horizon in the ledger is the one given
    t = make_table()
    q = chain_of(t)
    q.compile(adaptive={"expected_runs": 7}, cache_dir=str(tmp_path))
    fc = q.adaptive_report()["forecast"]
    assert fc["repeats"] == 7 and fc["evidence"] == "explicit"
    # no evidence: the horizon is 1, never an invented frequency. (The source
    # column is shared by both roots, but a source view is not a rerun.)
    q2 = chain_of(t)
    q2.compile(adaptive=True, cache_dir=str(tmp_path))
    fc2 = q2.adaptive_report()["forecast"]
    assert fc2["repeats"] == 1 and fc2["evidence"] == "none"


@pytest.mark.fast
def test_shared_upstream_consumers_really_change_the_forecast(tmp_path):
    """W2 shape: the horizon grows with the consumers of one computed stage.

    This is the shared-upstream evidence the planner passes to
    forecast_repeats: with no explicit horizon, two consumers give 3 uses of
    ``u`` (its own root + 2 consumers), four give 5.
    """
    t = make_table()

    def forecast(consumers):
        app = nf.app()
        q = t.query().derive("u", app.c("x").rolling("mean", 20))
        for i in range(consumers):
            q = q.derive(f"c{i}", app.c("u") * float(i + 1))
        q.compile(adaptive=True, cache_dir=str(tmp_path / str(consumers)))
        return q.adaptive_report()["forecast"]

    fc2, fc4 = forecast(2), forecast(4)
    assert fc2["evidence"] == "shared-upstream"
    assert fc2["repeats"] == 3
    assert fc4["evidence"] == "shared-upstream"
    assert fc4["repeats"] == 5
    assert fc4["repeats"] > fc2["repeats"], \
        "more shared consumers must raise the repeat forecast"


@pytest.mark.fast
def test_stage_decision_never_enables_an_option_with_unknown_cost():
    fn = A("adaptive_decide_stage")
    res = fn({"recompute": {"ms": 10.0},
              "materialize": {"ms": None}}, repeats=5)
    assert res["chosen"] == "recompute"
    assert "cost unknown" in res["rejected"]["materialize"]


@pytest.mark.fast
def test_stage_decision_picks_the_lowest_full_cost_over_the_horizon():
    fn = A("adaptive_decide_stage")
    res = fn({"recompute": {"ms": 100.0},
              "materialize": {"ms": 60.0}}, repeats=5)
    assert res["chosen"] == "materialize"
    # and the reverse when the cache read is expensive
    res2 = fn({"recompute": {"ms": 10.0},
               "materialize": {"ms": 60.0}}, repeats=5)
    assert res2["chosen"] == "recompute"


@pytest.mark.fast
def test_incremental_is_chosen_only_when_the_full_sum_is_lower():
    fn = A("adaptive_incremental_decision")
    # 2 of 40 blocks changed, but reads+writes make it slower than the rebuild
    slow = fn(1000.0, {"changed_blocks": 2, "unchanged_blocks": 38,
                       "block_compute_ms": 30.0, "block_read_ms": 30.0,
                       "block_write_ms": 25.0, "state_restore_ms": 1.0,
                       "republish_ms": 40.0})
    assert slow["known"] is True
    assert slow["chosen"] == "recompute"
    assert "do not pay for themselves" in slow["reason"]
    # fewer rows recomputed is not a speedup: the same blocks with cheap
    # reads and no republish do win
    fast = fn(1000.0, {"changed_blocks": 2, "unchanged_blocks": 38,
                      "block_compute_ms": 10.0, "block_read_ms": 0.5,
                      "block_write_ms": 5.0, "state_restore_ms": 0.0,
                      "republish_ms": 1.0})
    assert fast["chosen"] == "incremental"


@pytest.mark.fast
def test_incremental_is_unknown_when_a_part_has_no_measurement():
    fn = A("adaptive_incremental_decision")
    res = fn(1000.0, {"changed_blocks": 2, "unchanged_blocks": 38,
                     "block_compute_ms": 10.0, "block_read_ms": None,
                     "block_write_ms": 5.0, "republish_ms": 1.0})
    assert res["known"] is False
    assert res["chosen"] == "recompute"


@pytest.mark.fast
def test_source_choice_never_picks_an_unmeasured_or_unavailable_option():
    fn = A("adaptive_source")
    prof = synthetic_profile()
    res = fn([{"kind": "nfs", "mb": 10, "ms": 5.0},
              {"kind": "csv", "mb": 10, "ms": None},
              {"kind": "prepared", "mb": 10, "ms": 2.0,
               "available": False}], profile=prof)
    assert res["chosen"] == "nfs"
    assert res["rejected"]["csv"] == "cost unknown"
    assert res["rejected"]["prepared"] == "unavailable"


# -- whole-pipeline cost ------------------------------------------------------

def _desc():
    # s -> a -> b ; s -> c ; b and c are roots (s shared by two branches)
    return {"nodes": [
        {"out": "s", "op": "series", "inputs": []},
        {"out": "a", "op": "rolling_agg", "inputs": ["s"]},
        {"out": "b", "op": "ewm_agg", "inputs": ["a"]},
        {"out": "c", "op": "rolling_agg", "inputs": ["s"]},
    ], "roots": ["b", "c"]}


def _costs():
    return {"s": {"op_ms": 0.0, "read_ms": None, "write_ms": None},
            "a": {"op_ms": 10.0, "read_ms": 1.0, "write_ms": 20.0},
            "b": {"op_ms": 5.0, "read_ms": 1.0, "write_ms": 20.0},
            "c": {"op_ms": 7.0, "read_ms": 1.0, "write_ms": 20.0}}


@pytest.mark.fast
def test_pipeline_cost_counts_a_shared_upstream_node_once():
    fn = A("adaptive_pipeline_cost")
    ev = fn(_desc(), _costs(), {"hits": (), "writes": ()}, 1)
    # a executes once for both roots, s once: 10 + 5 + 7
    assert ev["ms"] == pytest.approx(22.0)
    assert ev["known"] is True


@pytest.mark.fast
def test_pipeline_cost_horizon_is_build_once_then_read():
    fn = A("adaptive_pipeline_cost")
    # materialize b: run 1 = a(10) + b(5) + write(20); later runs read b(1)
    ev = fn(_desc(), _costs(), {"hits": (), "writes": ("b",)}, 3)
    assert ev["first_run_ms"] == pytest.approx(10 + 5 + 20 + 7)
    assert ev["later_run_ms"] == pytest.approx(1 + 7)
    assert ev["ms"] == pytest.approx(42 + 2 * 8)


@pytest.mark.fast
def test_pipeline_cost_a_hit_prunes_its_upstream():
    fn = A("adaptive_pipeline_cost")
    ev = fn(_desc(), _costs(), {"hits": ("b",), "writes": ()}, 1)
    # b is read (1); a is no longer needed by b, but c needs s only
    assert ev["ms"] == pytest.approx(1 + 7)


@pytest.mark.fast
def test_pipeline_cost_reports_unknown_instead_of_zero():
    fn = A("adaptive_pipeline_cost")
    costs = _costs()
    costs["a"]["op_ms"] = None
    ev = fn(_desc(), costs, {"hits": (), "writes": ()}, 1)
    assert ev["known"] is False
    assert any(u["out"] == "a" for u in ev["unknown"])


# -- learning -----------------------------------------------------------------

@pytest.mark.fast
def test_learning_needs_repeated_observations_before_it_changes_a_factor(tmp_path):
    path = str(tmp_path / "obs.json")
    learn = A("adaptive_learn")
    info = A("adaptive_learn_info")
    for _ in range(2):
        learn([{"key": "pipeline", "predicted_ms": 100.0,
                "actual_ms": 200.0}], path=path, model_version="m1")
    assert info(path=path, model_version="m1")["trusted_factors"] == {}
    learn([{"key": "pipeline", "predicted_ms": 100.0,
            "actual_ms": 200.0}], path=path, model_version="m1")
    fac = info(path=path, model_version="m1")["trusted_factors"]
    assert fac["pipeline"] == pytest.approx(2.0)


@pytest.mark.fast
def test_learning_smooths_and_ignores_absurd_ratios(tmp_path):
    path = str(tmp_path / "obs.json")
    learn = A("adaptive_learn")
    info = A("adaptive_learn_info")
    for _ in range(3):
        learn([{"key": "k", "predicted_ms": 100.0,
                "actual_ms": 100.0}], path=path, model_version="m1")
    out = learn([{"key": "k", "predicted_ms": 100.0,
                  "actual_ms": 1000.0}], path=path, model_version="m1")
    # 0.3 smoothing: 1.0 -> 0.7*1 + 0.3*10 = 3.7, not 10
    assert info(path=path, model_version="m1")["trusted_factors"]["k"] \
        == pytest.approx(3.7)
    out = learn([{"key": "k", "predicted_ms": 1.0,
                  "actual_ms": 1e9}], path=path, model_version="m1")
    assert out["ignored"], "a 1e9 ratio is a changed machine, not noise"
    # non-finite input is ignored, never learned
    learn([{"key": "k", "predicted_ms": float("nan"),
            "actual_ms": 5.0}], path=path, model_version="m1")


@pytest.mark.fast
def test_learning_resets_on_a_model_version_change(tmp_path):
    path = str(tmp_path / "obs.json")
    learn = A("adaptive_learn")
    info = A("adaptive_learn_info")
    for _ in range(3):
        learn([{"key": "k", "predicted_ms": 100.0,
                "actual_ms": 50.0}], path=path, model_version="m1")
    assert info(path=path, model_version="m1")["trusted_factors"]
    learn([{"key": "k", "predicted_ms": 100.0,
            "actual_ms": 50.0}], path=path, model_version="m2")
    assert info(path=path, model_version="m2")["trusted_factors"] == {}


@pytest.mark.fast
def test_learning_is_bounded_and_local_only(tmp_path):
    path = str(tmp_path / "obs.json")
    learn = A("adaptive_learn")
    info = A("adaptive_learn_info")
    for i in range(300):
        learn([{"key": f"k{i}", "predicted_ms": 10.0,
                "actual_ms": 11.0}], path=path, model_version="m1")
    desc = info(path=path, model_version="m1")
    assert desc["entries"] <= 256
    assert desc["local_only"] is True and desc["telemetry"] is False
    assert os.path.getsize(path) <= 1 << 20


# -- Chain integration --------------------------------------------------------

@pytest.mark.fast
def test_adaptive_compile_returns_the_plain_answer(tmp_path):
    t = make_table()
    want = plain_answer(t)
    q = chain_of(t)
    out = q.compile(adaptive={"ram_budget_mb": 4096}, cache_dir=str(tmp_path))
    assert_same(out.to_pandas(), want)
    rep = q.adaptive_report()
    assert rep is not None
    assert rep["stages"], "every candidate stage is in the ledger"
    for st in rep["stages"]:
        assert "options" in (st.get("local") or {})
        assert st["chosen"] in ("recompute", "reuse", "materialize")
        assert "confidence" in st
    assert "actual" in rep
    assert rep["actual"]["wall_ms"] > 0
    txt = q.adaptive_explain()
    assert "adaptive plan" in txt and "pipeline" in txt


@pytest.mark.fast
def test_adaptive_horizon_turns_materialization_on_and_off(tmp_path):
    t = make_table(series_df(rows=1_000_000))
    cache = str(tmp_path / "c1")
    # One run: a write cannot pay for itself, so nothing is written.
    q1 = chain_of(t)
    q1.compile(adaptive={"expected_runs": 1}, cache_dir=cache)
    r1 = q1.adaptive_report()
    assert not [s for s in r1["stages"] if s["chosen"] == "materialize"]
    # Many runs: the same stages become worth materializing.
    q2 = chain_of(t)
    q2.compile(adaptive={"expected_runs": 20}, cache_dir=cache)
    r2 = q2.adaptive_report()
    assert [s for s in r2["stages"] if s["chosen"] == "materialize"], \
        "with 20 expected runs a measured write must be amortized"
    # And the second run really reuses them.
    q3 = chain_of(t)
    q3.compile(adaptive={"expected_runs": 20}, cache_dir=cache)
    r3 = q3.adaptive_report()
    assert [s for s in r3["stages"] if s["chosen"] == "reuse"]


@pytest.mark.fast
def test_adaptive_ram_budget_refuses_an_impossible_plan(tmp_path):
    t = make_table()
    q = chain_of(t)
    with pytest.raises(Exception) as ei:
        q.compile(adaptive={"ram_budget_mb": 1e-9,
                            "block_rows_options": [32]},
                  cache_dir=str(tmp_path))
    assert "RAM budget" in str(ei.value) or "admissible" in str(ei.value)


@pytest.mark.fast
def test_adaptive_blocked_run_is_bit_identical_to_the_full_run(tmp_path):
    t = make_table(series_df(rows=50_000))
    want = plain_answer(t)
    q = chain_of(t)
    out = q.compile(adaptive={"ram_budget_mb": 0.2,
                              "block_rows_options": [4096, 8192]},
                    cache_dir=str(tmp_path))
    assert_same(out.to_pandas(), want)
    rep = q.adaptive_report()
    # The budget really forces blocking: the test must prove blocked mode
    # was chosen, not accept either mode.
    assert rep["chunking"]["mode"] == "blocked"
    assert rep["chunking"]["memory_forced"] is True
    assert q.block_report() is not None
    assert q.block_report()["block_rows"] == rep["chunking"]["block_rows"]



@pytest.mark.fast
def test_adaptive_without_a_cache_still_runs_and_explains(tmp_path):
    t = make_table()
    want = plain_answer(t)
    q = chain_of(t)
    out = q.compile(adaptive=True)
    assert_same(out.to_pandas(), want)
    rep = q.adaptive_report()
    assert rep["profile"]["known"] is True
    assert rep["knobs"]["cache"]["enabled"] in (True, False)


# -- correctness under wrong estimates and changed dependencies ---------------

@pytest.mark.fast
def test_wrong_cost_estimates_never_change_the_result(tmp_path, monkeypatch):
    """Absurd costs (hit free, write free) may flip choices, not answers."""
    t = make_table(series_df(rows=20_000))
    want = plain_answer(t)
    rng = np.random.default_rng(7)
    seen_plans = set()
    for i in range(6):
        prof = synthetic_profile()
        for rec in prof["estimates"].values():
            rec["points"] = [[p[0], float(abs(rng.normal(1, 5))), 0.0]
                             for p in rec["points"]]
        path = tmp_path / f"p{i}.json"
        path.write_text(json.dumps(prof), encoding="utf-8")
        q = chain_of(t)
        out = q.compile(adaptive={"expected_runs": int(rng.integers(1, 10)),
                                  "ram_budget_mb": 4096,
                                  "profile": str(path)},
                        cache_dir=str(tmp_path / f"c{i}"))
        assert_same(out.to_pandas(), want)
        pl = q.adaptive_report()["plan"]
        seen_plans.add((tuple(pl["hits"]), tuple(pl["writes"])))
    # The estimates really drive the choice (otherwise this proves nothing
    # about wrong estimates): different costs must produce different plans.
    assert len(seen_plans) > 1, "random cost profiles changed no decision"


@pytest.mark.fast
def test_changed_source_is_never_served_from_the_adaptive_cache(tmp_path):
    cache = str(tmp_path / "cache")
    df = series_df(rows=10_000)
    t1 = make_table(df)
    q1 = chain_of(t1)
    out1 = q1.compile(adaptive={"expected_runs": 20}, cache_dir=cache)
    df2 = df.copy()
    df2.loc[3, "x"] = 123.456
    t2 = make_table(df2)
    q2 = chain_of(t2)
    out2 = q2.compile(adaptive={"expected_runs": 20}, cache_dir=cache)
    want2 = plain_answer(t2)
    assert_same(out2.to_pandas(), want2)
    rep = q2.adaptive_report()
    # the stages that depend on x cannot be hits; the planner must not have
    # selected a stale artifact (the key changed, so they are misses)
    hits = [s for s in rep["stages"] if s["chosen"] == "reuse"]
    for s in hits:
        assert s["state"] == "hit", "a reuse choice is only a real entry"
    with pytest.raises(AssertionError):
        pd.testing.assert_frame_equal(out1.to_pandas(), out2.to_pandas(),
                                      check_exact=True)


@pytest.mark.fast
def test_parameter_change_never_reuses_the_changed_stage(tmp_path):
    """Mutation: a changed parameter is a different artifact, not a hit."""
    t = make_table(series_df(rows=1_000_000))
    cache = str(tmp_path / "c")
    q1 = chain_of(t)
    q1.compile(adaptive={"expected_runs": 5}, cache_dir=cache)
    app = nf.app()
    q2 = (t.query()
          .derive("r20", app.c("x").rolling("mean", 21))
          .derive("e", app.c("x").ewm(alpha=0.3, adjust=False))
          .materialize("r20", "e"))
    out2 = q2.compile(adaptive={"expected_runs": 5}, cache_dir=cache)
    rep = q2.adaptive_report()
    r20 = next(s for s in rep["stages"] if s["op"] == "rolling_agg")
    assert r20["state"] == "miss"
    assert r20["chosen"] != "reuse"
    # the unchanged ewm stage still has a valid entry: invalidation is per
    # dependency. Whether it is READ depends on the cost (a read can cost
    # more than recomputing a cheap stage) -- the ledger must justify it.
    e = next(s for s in rep["stages"] if s["op"] == "ewm_agg")
    assert e["state"] == "hit"
    assert e["chosen"] in ("reuse", "recompute")
    if e["chosen"] == "recompute":
        assert e["why_rejected"].get("reuse")
    assert_same(out2.to_pandas(), _plain_window(t, 21))


@pytest.mark.fast
def test_explain_lists_non_chosen_options_and_unknowns():
    ledger = {
        "profile": {"model_version": "p", "entries": 1},
        "stale": False, "horizon": 1, "forecast": {"evidence": "none"},
        "pipeline": {"chosen_ms": 10.0, "baseline_ms": 20.0, "gain_ms": 10.0,
                     "repeats": 1,
                     "alternatives": [{"name": "recompute-all", "ms": 20.0,
                                       "known": True}]},
        "chunking": {"mode": "full", "reason": "no RAM limit",
                     "options": []},
        "budget": {"ram_estimate_bytes": 1, "ram_fits": True,
                   "admissible": True},
        "stages": [{
            "out": "n", "op": "rolling_agg", "rows": 10, "bytes": 8,
            "state": "miss", "shared_uses": 1,
            "local": {"options": [
                {"option": "recompute", "ms": 2.0},
                {"option": "materialize", "ms": None}]},
            "break_even": {"known": False, "reason": "cost unknown"},
            "why_rejected": {"reuse": "no entry"},
            "chosen": "recompute", "confidence": "low"}],
        "unknown": [{"out": "n", "what": "cache write",
                     "reason": "not measured"}],
        "elapsed_ms": 0.1,
    }
    txt = A("adaptive_explain")(ledger)
    assert "materialize unknown" in txt
    assert "rejected: reuse: no entry" in txt
    assert "unknown estimates" in txt and "not measured" in txt
    assert "break-even: unknown" in txt


# -- Guardian S24 follow-ups --------------------------------------------------

@pytest.mark.fast
def test_cost_estimate_at_the_last_measured_point_is_inside_the_span():
    fn = A("adaptive_cost")
    hi = fn(synthetic_profile(), "op", "rolling_agg", 10000)
    assert hi["known"] is True
    assert hi["inside_span"] is True
    assert not hi.get("extrapolated")
    assert hi["confidence"] == "high"


@pytest.mark.fast
def test_cost_estimate_spread_is_interpolated_at_x():
    fn = A("adaptive_cost")
    # between [1, 0.5, 0.01] and [100, 50.0, 1.0]: spread 0.01 + t*(1-0.01)
    mid = fn(synthetic_profile(), "cache", "read", 50.5)
    assert mid["spread"] == pytest.approx(0.01 + 0.5 * 0.99)
    assert fn(synthetic_profile(), "cache", "read", 100)["spread"] \
        == pytest.approx(1.0)


@pytest.mark.fast
def test_decimal_mb_is_the_one_size_unit():
    # A 262144-row float64 block is 2.097152 MB; a profile point measured at
    # exactly that size must be found, not looked up as 2.0 "MiB".
    prof = {"schema": "nf-adaptive-cost-v1", "estimates": {
        "cache.read": {"unit": "ms_at_mb", "confidence": "high",
                       "points": [[2.097152, 4.0, 0.0], [8.0, 8.0, 0.0]]}}}
    r = A("adaptive_cost")(prof, "cache", "read", 262144 * 8 / 1e6)
    assert r["known"] is True and r["value"] == pytest.approx(4.0)
    assert r["inside_span"] is True


@pytest.mark.fast
def test_policy_really_changes_the_plan(tmp_path):
    t = make_table(series_df(rows=1_000_000))
    cache = str(tmp_path / "c")
    chain_of(t).compile(cache=cache, policy="explicit")
    seen = {}
    for pol in ("off", "read", "auto", "all"):
        q = chain_of(t)
        q.using_adaptive({"policy": pol, "expected_runs": 10},
                         cache_dir=cache)
        seen[pol] = q.adaptive_report()["knobs"]["cache"]
    assert seen["off"]["enabled"] is False
    assert seen["read"]["policy"] == "read"
    assert seen["read"]["write"] is False
    assert seen["auto"]["policy"] == "auto"
    assert seen["all"]["policy"] == "all"
    # at least two policies produce different executable specs
    shapes = {(c.get("enabled"), c.get("policy"), c.get("write"),
               tuple(c.get("targets") or ())) for c in seen.values()}
    assert len(shapes) > 1


@pytest.mark.fast
def test_using_adaptive_executes_the_block_plan_it_installed(tmp_path):
    t = make_table(series_df(rows=50_000))
    q = chain_of(t)
    q.using_adaptive({"ram_budget_mb": 0.2,
                      "block_rows_options": [4096, 8192]},
                     cache_dir=str(tmp_path))
    rep = q.adaptive_report()
    assert rep["chunking"]["mode"] == "blocked"
    assert rep["applied"]["block_rows"] == rep["chunking"]["block_rows"]
    out = q.compile()
    assert_same(out.to_pandas(), plain_answer(t))
    assert q.block_report() is not None
    assert q.block_report()["block_rows"] == rep["applied"]["block_rows"]


@pytest.mark.fast
def test_using_adaptive_block_plan_applies_to_eager_reduce(tmp_path):
    t = make_table(series_df(rows=50_000))
    q = chain_of(t)
    q.using_adaptive({"ram_budget_mb": 0.2,
                      "block_rows_options": [4096, 8192]},
                     cache_dir=str(tmp_path))
    got = q.reduce("max", "x")
    want = t.query().reduce("max", "x")
    assert got == pytest.approx(want)
    assert q.block_report() is not None, "the eager op ran full, not blocked"
    assert q.block_report()["block_rows"] == 4096


@pytest.mark.fast
def test_incremental_rule_is_consulted_by_compile(tmp_path):
    t = make_table(series_df(rows=1_000_000))
    q = chain_of(t)
    q.compile(adaptive={"block_rows_options": [262144],
                        "appended_rows": 200_000, "policy": "all"},
              cache_dir=str(tmp_path))
    rep = q.adaptive_report()
    assert rep["incremental"] is not None
    assert rep["incremental"]["known"] is True
    assert rep["knobs"]["incremental"]["chosen"] in ("incremental",
                                                    "recompute")
    # the applied block plan is exactly the one the ledger describes
    if rep["chunking"].get("overridden_by_incremental"):
        assert rep["applied"]["block_rows"] is None
    else:
        assert rep["applied"]["block_rows"] == rep["knobs"]["block_rows"]


@pytest.mark.fast
def test_calibration_store_is_discarded_on_read_for_foreign_hardware(tmp_path):
    path = tmp_path / "obs.json"
    data = {"schema": "nf-adaptive-observations-v1",
            "learn_version": "adaptive-learn-v1",
            "model_version": "m1", "numfast_version": "0.3.0",
            "hardware": {"cpu": "other-cpu", "platform": "other-os",
                         "machine": "other", "python": "0.0.0"},
            "entries": {"pipeline": {"n": 5, "ratio": 0.5,
                                     "updated": 1e12}}}
    path.write_text(json.dumps(data), encoding="utf-8")
    desc = A("adaptive_learn_info")(path=str(path), model_version="m1")
    assert desc["trusted_factors"] == {}
    assert "hardware" in (desc["ignored_reason"] or "")
    # a stale entry is discarded on read too
    data["hardware"] = {}
    data["entries"]["pipeline"]["updated"] = 0
    path.write_text(json.dumps(data), encoding="utf-8")
    desc2 = A("adaptive_learn_info")(path=str(path), model_version="m1")
    assert desc2["entries"] == 0 and desc2["trusted_factors"] == {}


@pytest.mark.fast
def test_pipeline_factor_is_applied_to_the_prediction(tmp_path):
    t = make_table(series_df(rows=1_000_000))
    store = str(tmp_path / "obs.json")
    for _ in range(3):
        A("adaptive_learn")([{"key": "pipeline", "predicted_ms": 100.0,
                              "actual_ms": 200.0}],
                            path=store, model_version="s24-measured-v1")
    base = chain_of(t)
    base.compile(adaptive={"expected_runs": 5},
                 cache_dir=str(tmp_path / "c1"))
    cal = chain_of(t)
    cal.compile(adaptive={"expected_runs": 5, "learn": True,
                          "learn_path": store},
                cache_dir=str(tmp_path / "c2"))
    r0 = base.adaptive_report()["pipeline"]
    r1 = cal.adaptive_report()["pipeline"]
    assert r1["calibration"]["ratio"] == pytest.approx(2.0)
    assert r1["chosen_ms"] == pytest.approx(2.0 * r0["chosen_ms"])
    # a global factor cannot reorder the alternatives
    assert ([a["name"] for a in r1["alternatives"]]
            == [a["name"] for a in r0["alternatives"]])


@pytest.mark.fast
def test_adaptive_finish_records_op_and_pipeline_factors(tmp_path):
    t = make_table(series_df(rows=1_000_000))
    store = str(tmp_path / "obs.json")
    for i in range(3):
        q = chain_of(t)
        q.compile(adaptive={"expected_runs": 3, "learn": True,
                            "learn_path": store},
                  cache_dir=str(tmp_path / f"c{i}"))
    desc = A("adaptive_learn_info")(path=store,
                                    model_version="s24-measured-v1")
    keys = desc["trusted_factors"]
    assert "pipeline" in keys
    assert any(k.startswith("op.") for k in keys), keys


@pytest.mark.fast
def test_source_decision_reopens_a_pure_source_chain(tmp_path):
    t1 = make_table(series_df(rows=100))
    t2 = make_table(pd.DataFrame({"x": np.arange(5.0)}))
    q = t1.query()
    q.using_adaptive({"source": [{"kind": "memory", "mb": 1.0, "ms": 1.0,
                                  "table": t2}]},
                     cache_dir=str(tmp_path))
    rep = q.adaptive_report()
    assert rep["source"]["chosen"] == "memory"
    assert rep["applied"]["source"]["applied"] is True
    assert_same(q.compile().to_pandas(), t2.to_pandas())


# -- cost extraction from the benchmark artifacts -----------------------------

def _op_doc(cases):
    return {"reps": 3, "conditions": "unit", "cases": cases}


@pytest.mark.fast
def test_cost_extraction_marks_and_excludes_impossible_points():
    """A non-positive TOTAL is kept on the record but never in the curve."""
    ex = bench_module("extract_costs")
    doc = _op_doc([
        {"name": "shift", "label": "shift@10", "dtype": "float64",
         "variant": {"agg": None, "param": 10},
         "points": [[1000, 2.0, 0.1], [2000, -3.0, 0.5]]},
        {"name": "map", "label": "map@mul", "dtype": "float64",
         "variant": {"agg": "mul", "param": "mul"},
         "points": [[1000, 4.0, 0.2], [2000, -1.5, 0.3]]},
        {"name": "map", "label": "map@sub", "dtype": "float64",
         "variant": {"agg": "sub", "param": "sub"},
         "points": [[1000, 3.0, 0.2], [2000, -2.5, 0.4]]},
    ])
    res = ex.op_entries(doc, "2026-12-21")
    shift = res["op.shift"]
    assert shift["points"] == [[1000, 2.0, 0.1]]
    bad = shift["invalid_points"]
    assert bad and bad[0]["ms"] == -3.0 and bad[0]["reason"]
    assert shift["measured_at"] == "2026-12-21"
    mp = res["op.map"]
    # the worst VALID variant at each size is the base curve; the impossible
    # 2000-row points of both variants are marked, not clamped
    assert mp["points"] == [[1000, 4.0, 0.2]]
    assert {b["label"] for b in mp["invalid_points"]} == {"map@mul", "map@sub"}
    assert all(p[0] != 2000 for pts in mp["details"].values() for p in pts)


@pytest.mark.fast
def test_cost_extraction_is_reproducible_with_a_frozen_date():
    ex = bench_module("extract_costs")
    doc = _op_doc([{"name": "ewm_agg", "label": "ewm_agg",
                    "dtype": "float64",
                    "variant": {"agg": None, "param": None},
                    "points": [[1000, 2.0, 0.1], [2000, 3.0, 0.2]]}])
    a = ex.op_entries(doc, "2026-12-21")
    b = ex.op_entries(doc, "2026-12-21")
    c = ex.op_entries(doc, "2026-12-22")
    assert a == b, "same inputs and date must extract identically"

    def undated(recs):
        return {k: {kk: vv for kk, vv in v.items() if kk != "measured_at"}
                for k, v in recs.items()}

    assert undated(a) == undated(c), "the date is the only field that varies"
    assert a["op.ewm_agg"]["measured_at"] == "2026-12-21"
    assert c["op.ewm_agg"]["measured_at"] == "2026-12-22"


@pytest.mark.fast
def test_shipped_profile_never_puts_a_non_positive_point_in_a_curve():
    prof = json.loads((REPO / "src" / "Semantic" / "AdaptivePlanner" / "_lib"
                       / "profiles" / "s24_measured_v1.json")
                      .read_text(encoding="utf-8"))
    for key, rec in prof["estimates"].items():
        pts = list(rec.get("points") or ())
        for group in ("details", "variants"):
            for g in (rec.get(group) or {}).values():
                pts.extend(g)
        assert all(p[1] > 0 for p in pts), key


@pytest.mark.fast
def test_explain_renders_actual_and_never_an_unknown_as_a_number():
    ledger = {
        "profile": {"model_version": "p", "entries": 1},
        "stale": False, "horizon": 20, "forecast": {"evidence": "explicit"},
        "pipeline": {"chosen_ms": None, "baseline_ms": None, "gain_ms": None,
                     "repeats": 20,
                     "alternatives": [{"name": "recompute-all", "ms": None,
                                       "known": False, "partial_ms": 0.0}]},
        "chunking": {"mode": "full", "reason": "no RAM limit", "options": []},
        "budget": {"ram_estimate_bytes": 1, "ram_fits": True,
                   "admissible": True},
        "stages": [{
            "out": "n", "op": "rolling_agg", "rows": 10, "bytes": 8,
            "state": "miss", "shared_uses": 1, "repeats": 20,
            "ram_bytes": 8, "disk_bytes": 0,
            "costs": {"op_ms": None, "read_ms": None, "write_ms": None},
            "evidence": {"op_ms": {"known": False, "reason": "not measured"}},
            "local": {"options": [
                {"option": "recompute", "ms": 2.0},
                {"option": "materialize", "ms": None}]},
            "break_even": {"known": False, "reason": "cost unknown"},
            "why_rejected": {"reuse": "no entry"},
            "chosen": "recompute", "confidence": "low"}],
        "unknown": [{"out": "n", "what": "op compute",
                     "reason": "not measured"}],
        "actual": {"wall_ms": 12.5, "predicted_ms": None, "error_pct": None,
                   "phases_ms": {"execute": 10.0, "read": 1.5},
                   "cache_hits": 1, "cache_misses": 0, "bytes_read": 100,
                   "bytes_written": 0},
        "elapsed_ms": 0.1,
    }
    txt = A("adaptive_explain")(ledger)
    chosen_line = next(l for l in txt.splitlines() if "pipeline: chosen" in l)
    assert "chosen unknown" in chosen_line
    assert "0.0 ms" not in chosen_line
    assert "actual: wall 12.5 ms" in txt
    assert "execute 10.0 ms" in txt and "read 1.5 ms" in txt
    assert "over 20 run(s)" in txt
    assert "RAM" in txt and "disk" in txt
    assert "recompute-all: unknown" in txt

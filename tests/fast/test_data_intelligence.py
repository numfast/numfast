# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S25 data intelligence: profiler, advisors, ingest plan, trials, pipeline.

The properties this file exists to prove:

* a sampled inference is NEVER labelled exact and never becomes a confirmed
  key -- whatever its confidence;
* the profiler's exact statistics equal the numpy oracle on full rows, and
  streaming equals full;
* the encoding advisor never prices an encoding the writer cannot produce,
  never picks a lossy transform by default and never uses a non-v1 code type;
* the Ingest Plan is deterministic, validates its own contract, refuses an
  invalid field and round-trips exactly into NFS v1;
* the empirical trials are reproducible, bounded on disk, never touch the
  user's cache, and report the round trip exactly.
"""

import json
import os

import numpy as np
import pandas as pd
import pytest

import numfast as nf


# -- helpers ------------------------------------------------------------------

def column(name, values, *, validity=None, logical=None, dictionary=None):
    rec = {"name": name, "values": np.asarray(values),
           "validity": None if validity is None else np.asarray(validity,
                                                                bool)}
    if logical is not None:
        rec["logical"] = logical
    if dictionary is not None:
        rec["dictionary"] = dictionary
    return rec


def table(*cols, row_count=None):
    cols = list(cols)
    n = row_count if row_count is not None else len(cols[0]["values"])
    return {"columns": {c["name"]: c for c in cols}, "row_count": n}


def stats_of(profile, name):
    for c in profile["columns"]:
        if c["name"] == name:
            return c["stats"]
    raise KeyError(name)


def col_of(profile, name):
    for c in profile["columns"]:
        if c["name"] == name:
            return c
    raise KeyError(name)


@pytest.fixture(scope="module")
def sample_table():
    n = 20_000
    rng = np.random.default_rng(42)
    t = np.arange(n, dtype=np.int64)
    x = rng.normal(size=n)
    valid = np.ones(n, bool)
    valid[::17] = False
    cat = np.array(["a", "b", "c", "d"], dtype=object)[np.arange(n) % 4]
    ts = 1_700_000_000_000_000 + np.cumsum(
        (np.arange(n) % 7 + 1) * 60_000_000).astype(np.int64)
    return table(
        column("id", t, logical="int64"),
        column("x", x, validity=valid, logical="float64"),
        column("cat", cat, logical="text"),
        column("ts", ts, logical="timestamp"),
    )


# -- provenance ---------------------------------------------------------------

def test_provenance_sampled_is_never_exact():
    a = nf.get_kernel().alias
    prof = a["profile_records"](table(
        column("v", np.arange(1000, dtype=np.int64), logical="int64")),
        mode="fast", sample_rows=100)
    st = stats_of(prof, "v")
    assert prof["exactness"] == "sampled"
    for name, rec in st.items():
        assert rec["accuracy"] in ("exact", "sampled")
        assert rec["accuracy"] == "sampled", name
    assert st["min"]["accuracy"] == "sampled"
    assert st["min"]["confidence"] < 1.0


def test_provenance_exact_has_confidence_one():
    a = nf.get_kernel().alias
    prof = a["profile_records"](table(
        column("v", np.arange(100, dtype=np.int64), logical="int64")),
        mode="full")
    st = stats_of(prof, "v")
    assert st["min"]["accuracy"] == "exact"
    assert st["min"]["confidence"] == 1.0


# -- sampling -----------------------------------------------------------------

def test_sampling_covers_the_whole_range():
    a = nf.get_kernel().alias
    idx = a["profile_sample_indices"](1_000_000, 1000, 42)
    assert idx.size == 1000
    assert np.all(np.diff(idx) > 0)
    assert idx[0] < 1000 and idx[-1] > 999_000
    # never only the first N rows
    assert np.mean(idx > 500_000) > 0.4
    again = a["profile_sample_indices"](1_000_000, 1000, 42)
    assert np.array_equal(idx, again)


def test_sampling_sorted_data_is_not_head_only():
    a = nf.get_kernel().alias
    n = 100_000
    sorted_col = np.arange(n, dtype=np.int64)
    prof = a["profile_records"](table(
        column("v", sorted_col, logical="int64")),
        mode="fast", sample_rows=2000)
    st = stats_of(prof, "v")
    # the sample spans the whole sorted range, so max is near n-1
    assert st["max"]["value"] > n * 0.95
    assert st["min"]["value"] < n * 0.05


# -- profiler against the oracle ---------------------------------------------

def test_full_profile_matches_numpy_oracle(sample_table):
    a = nf.get_kernel().alias
    prof = a["profile_records"](sample_table, mode="full")
    src = sample_table["columns"]
    for name, rec in src.items():
        vals = rec["values"]
        valid = rec["validity"]
        st = stats_of(prof, name)
        if rec.get("logical") in ("int64", "float64", "timestamp"):
            v = vals if valid is None else vals[valid]
            assert st["min"]["value"] == pytest.approx(float(v.min()))
            assert st["max"]["value"] == pytest.approx(float(v.max()))
            assert st["mean"]["value"] == pytest.approx(float(v.mean()))
            assert st["distinct_count"]["value"] == np.unique(v).size
            assert st["distinct_count"]["accuracy"] == "exact"
        assert st["null_count"]["value"] == (
            0 if valid is None else int(vals.size - valid.sum()))


def test_streaming_equals_full(sample_table):
    a = nf.get_kernel().alias
    full = a["profile_records"](sample_table, mode="full")
    n = sample_table["row_count"]
    blocks = []
    for s in range(0, n, 3000):
        e = min(n, s + 3000)
        blocks.append({"columns": {
            nm: dict(rec, values=rec["values"][s:e],
                     validity=(None if rec["validity"] is None
                               else rec["validity"][s:e]))
            for nm, rec in sample_table["columns"].items()},
            "row_count": e - s})
    stream = a["profile_blocks"](blocks, mode="streaming")
    assert stream["exactness"] == "exact"
    assert stream["rows_profiled"] == n
    for name in sample_table["columns"]:
        fs = stats_of(full, name)
        ss = stats_of(stream, name)
        for stat in ("min", "max", "distinct_count", "null_count"):
            if stat in fs:
                assert ss[stat]["value"] == fs[stat]["value"], (name, stat)
    assert stream["rows"]["duplicate_rows"]["value"] == \
        full["rows"]["duplicate_rows"]["value"]


def test_profile_is_json_safe(sample_table):
    a = nf.get_kernel().alias
    prof = a["profile_records"](sample_table, mode="fast", sample_rows=512)
    json.dumps(prof, allow_nan=False)


# -- nulls, time, text ---------------------------------------------------------

def test_null_handling(sample_table):
    a = nf.get_kernel().alias
    prof = a["profile_records"](sample_table, mode="full")
    x = col_of(prof, "x")
    assert x["null_count"] == int((~sample_table["columns"]["x"]
                                   ["validity"]).sum())
    assert x["storage"]["validity_bytes"] > 0
    assert stats_of(prof, "x")["min"]["value"] == pytest.approx(
        sample_table["columns"]["x"]["values"][
            sample_table["columns"]["x"]["validity"]].min())


def test_time_ordering_and_irregularity(sample_table):
    a = nf.get_kernel().alias
    prof = a["profile_records"](sample_table, mode="full")
    t = stats_of(prof, "ts")["time"]["value"]
    assert t["ordered"] is True
    assert t["duplicate_timestamps"] == 0
    assert t["median_step_us"] == 240_000_000
    assert 0.0 < t["irregular_share"] < 1.0


def test_unordered_time_is_reported():
    a = nf.get_kernel().alias
    ts = np.array([5, 3, 9, 1], dtype=np.int64)
    prof = a["profile_records"](table(column("ts", ts,
                                             logical="timestamp")),
                                mode="full")
    t = stats_of(prof, "ts")["time"]["value"]
    assert t["ordered"] is False
    assert t["out_of_order_pairs"] > 0


def test_text_dictionary_stats():
    a = nf.get_kernel().alias
    codes = np.array([0, 1, 2, 1, 0, 2], dtype=np.int32)
    dictionary = ["alpha", "bb", "c"]
    prof = a["profile_records"](table(column(
        "s", codes, logical="text", dictionary=dictionary)), mode="full")
    txt = stats_of(prof, "s")["text"]["value"]
    assert txt["dictionary_size"] == 3
    assert txt["dictionary_bytes"] == 5 + 2 + 1
    assert txt["total_value_bytes"] == 5 + 2 + 1 + 2 + 5 + 1
    assert txt["min_len"] == 1 and txt["max_len"] == 5


# -- keys -------------------------------------------------------------------

def test_duplicate_rows_exact():
    a = nf.get_kernel().alias
    x = np.array([1, 2, 1, 1], dtype=np.int64)
    y = np.array([10, 20, 10, 11], dtype=np.int64)
    prof = a["profile_records"](table(column("x", x, logical="int64"),
                                      column("y", y, logical="int64")),
                                mode="full")
    assert prof["rows"]["duplicate_rows"]["value"] == 1
    assert prof["rows"]["duplicate_rows"]["accuracy"] == "exact"


def test_candidate_key_confirmed_only_when_full():
    a = nf.get_kernel().alias
    n = 10_000
    recs = table(column("id", np.arange(n, dtype=np.int64), logical="int64"))
    fast = a["profile_records"](recs, mode="fast", sample_rows=500)
    full = a["profile_records"](recs, mode="full")
    assert fast["keys"]["candidate_keys"] == [] or all(
        not k["confirmed"] for k in fast["keys"]["candidate_keys"])
    assert any(k["confirmed"] for k in full["keys"]["candidate_keys"])
    for k in fast["keys"]["candidate_keys"]:
        assert k["guaranteed"] is False


def test_duplicates_refuted_in_sample():
    a = nf.get_kernel().alias
    x = np.array([1, 1, 2, 3], dtype=np.int64)
    prof = a["profile_records"](table(column("x", x, logical="int64")),
                                mode="full")
    assert not any(k["columns"] == ["x"]
                   for k in prof["keys"]["candidate_keys"])


def test_functional_dependency_found():
    a = nf.get_kernel().alias
    n = 500
    country = np.array(["US", "DE", "JP"], dtype=object)[np.arange(n) % 3]
    city = np.where(country == "US", "NY",
                    np.where(country == "DE", "Berlin", "Tokyo")).astype(object)
    prof = a["profile_records"](table(column("country", country,
                                              logical="text"),
                                       column("city", city, logical="text")),
                                mode="full")
    fds = prof["keys"]["functional_dependencies"]
    assert any((f["determinant"], f["dependent"]) == ("city", "country")
               for f in fds)
    assert any((f["determinant"], f["dependent"]) == ("country", "city")
               for f in fds)


# -- memory -----------------------------------------------------------------

def test_memory_modes():
    a = nf.get_kernel().alias
    fits = a["profile_memory_mode"](row_count=100, row_bytes=8,
                                    budget_bytes=1 << 20)
    chunked = a["profile_memory_mode"](row_count=10_000_000, row_bytes=8,
                                       budget_bytes=1 << 20)
    stream = a["profile_memory_mode"](row_count=10_000_000, row_bytes=8,
                                      budget_bytes=1 << 20, is_stream=True)
    assert fits["mode"] == "fits-memory"
    assert chunked["mode"] == "chunked"
    assert stream["mode"] == "streaming"
    assert 1 <= chunked["block_rows"] < 10_000_000


# -- schema advisor ---------------------------------------------------------

def test_schema_advisor_buckets(sample_table):
    a = nf.get_kernel().alias
    prof = a["profile_records"](sample_table, mode="fast", sample_rows=512)
    adv = a["advise_schema"](prof)
    assert "confirmed" in adv and "hypotheses" in adv
    for k in adv["confirmed"]["candidate_keys"]:
        assert k["confirmed"] and k["accuracy"] == "exact"
    roles = {c["name"]: c["role"] for c in adv["columns"]}
    assert roles["cat"] == "category"
    assert roles["ts"] == "time_index"
    assert roles["id"] == "identifier"


def test_foreign_key_checked_only_with_exact_parent_key():
    a = nf.get_kernel().alias
    dim = {"columns": {
        "customer_id": column("customer_id", np.arange(50, dtype=np.int64),
                              logical="int64"),
        "country": column("country", np.array(
            ["US", "DE"], dtype=object)[np.arange(50) % 2], logical="text")},
        "row_count": 50}
    fact = {"columns": {
        "order_id": column("order_id", np.arange(500, dtype=np.int64),
                           logical="int64"),
        "customer_id": column("customer_id",
                              (np.arange(500) % 50).astype(np.int64),
                              logical="int64")},
        "row_count": 500}
    pd_ = a["profile_records"](dim, mode="full")
    pf = a["profile_records"](fact, mode="full")
    adv = a["advise_schema"](pf, related={"dim": pd_})
    fwd = [r for r in adv["relations"]
           if r["child"]["table"] == "_self"
           and r["child"]["column"] == "customer_id"]
    assert fwd and fwd[0]["status"] == "checked"
    assert fwd[0]["guaranteed"] is False
    # the unique dimension key is never a child of a non-unique column
    rev = [r for r in adv["relations"]
           if r["child"]["table"] == "dim"]
    assert rev == []


def test_wide_table_never_splits_automatically():
    a = nf.get_kernel().alias
    prof = a["profile_records"](table(
        column("grp", np.array(["a", "b"], dtype=object)[
            np.arange(1000) % 2], logical="text"),
        column("big", np.arange(1000, dtype=np.int64), logical="int64")),
        mode="full")
    adv = a["advise_schema"](prof)
    assert adv["wide_table"]["automatic"] is False
    assert adv["wide_table"]["recommended"].startswith("keep")


# -- encoding advisor -------------------------------------------------------

def test_dictionary_chosen_for_low_cardinality_text():
    a = nf.get_kernel().alias
    codes = np.arange(5000) % 4
    prof = a["profile_records"](table(column(
        "s", codes.astype(np.int32), logical="text",
        dictionary=["alpha", "beta", "gamma", "delta"])), mode="full")
    adv = a["advise_encoding"](prof, available_codecs=["zstd"])
    chosen = adv["columns"][0]["chosen"]
    assert chosen == "dictionary"
    cand = {c["encoding"]: c for c in adv["columns"][0]["candidates"]}
    assert cand["dictionary"]["dictionary"]["code_type"] in ("int32", "int64")


def test_offset_width_from_real_bytes():
    a = nf.get_kernel().alias
    cp = {"name": "s", "logical": "text", "null_count": 0, "rows": 10,
          "dictionary": 2,
          "stats": {"text": {"value": {"total_value_bytes": 100,
                                      "dictionary_size": 2,
                                      "dictionary_bytes": 2 ** 31},
                             "accuracy": "exact", "confidence": 1.0},
                    "distinct_count": {"value": 2, "accuracy": "exact",
                                       "confidence": 1.0}}}
    adv = a["advise_encoding"]({"columns": [cp], "row_count": 10})
    d = {c["encoding"]: c for c in adv["columns"][0]["candidates"]}
    assert d["dictionary"]["dictionary"]["offset_width"] == 8


def test_encoding_advisor_never_prices_unproducible_encoding():
    a = nf.get_kernel().alias
    prof = a["profile_records"](table(
        column("v", np.arange(1000, dtype=np.int64), logical="int64")),
        mode="full")
    adv = a["advise_encoding"](prof)
    for c in adv["columns"]:
        for cand in c["candidates"]:
            assert cand["encoding"] in (
                "plain", "bitmap", "offsets", "dictionary", "rle",
                "constant", "delta", "null", "shuffled",
                "frame-of-reference") or cand["encoding"].startswith("codec:")


# -- numeric advisor --------------------------------------------------------

def test_no_lossy_transform_without_tolerance():
    a = nf.get_kernel().alias
    vals = np.random.default_rng(42).normal(size=1000)
    prof = a["profile_records"](table(column("x", vals, logical="float64")),
                                mode="full")
    adv = a["advise_numeric_transform"](prof)
    for t in adv["columns"][0]["transforms"]:
        if not t["reversible"]:
            assert t["requires_tolerance"] is True
            assert t["status"] != "recommended"
        assert t["applied"] is False
        assert adv["applied"] == []


def test_fixed_point_scale_detected_exactly():
    a = nf.get_kernel().alias
    vals = (np.arange(1000) * 0.01).round(2)
    prof = a["profile_records"](table(column("x", vals, logical="float64")),
                                mode="full")
    sample = {"columns": [column("x", vals, logical="float64")]}
    adv = a["advise_numeric_transform"](prof, sample=sample)
    fx = [t for t in adv["columns"][0]["transforms"]
          if t["transform"] == "fixed-point"]
    assert fx and fx[0]["params"]["scale"] == 100.0
    assert fx[0]["reversible"] is True
    assert fx[0]["error"]["abs_max"] == 0.0


def test_offset_transform_is_exact_and_advisory():
    a = nf.get_kernel().alias
    vals = np.array([10_000, 10_001, 10_005], dtype=np.int64)
    prof = a["profile_records"](table(column("v", vals, logical="int64")),
                                mode="full")
    adv = a["advise_numeric_transform"](prof)
    off = [t for t in adv["columns"][0]["transforms"]
           if t["transform"] == "offset"][0]
    assert off["reversible"] is True
    assert off["error"]["abs_max"] == 0
    assert off["applied"] is False and off["apply"] is False


# -- ingest plan ------------------------------------------------------------

def plan_for(sample_table, **kw):
    a = nf.get_kernel().alias
    prof = a["profile_records"](sample_table, mode="fast", sample_rows=1024)
    enc = a["advise_encoding"](prof)
    sch = a["advise_schema"](prof)
    return a["build_ingest_plan"](prof, schema_advice=sch,
                                  encoding_advice=enc, **kw)


def test_plan_is_deterministic(sample_table):
    p1 = plan_for(sample_table)
    p2 = plan_for(sample_table)
    assert p1["digest"] == p2["digest"]
    assert json.dumps(p1, sort_keys=True) == json.dumps(p2, sort_keys=True)


def test_plan_validation(sample_table):
    a = nf.get_kernel().alias
    plan = plan_for(sample_table)
    val = a["validate_ingest_plan"](plan)
    assert val["valid"], val["errors"]
    bad = json.loads(json.dumps(plan))
    bad["fields"][0]["logical_type"] = "not-a-type"
    bad["fields"][0]["compression"] = "brotli"
    bad["digest"] = None
    val2 = a["validate_ingest_plan"](bad)
    assert not val2["valid"]
    failed = {c["check"] for c in val2["errors"]}
    assert any(c.startswith("logical-type") for c in failed)
    assert any(c.startswith("codec-available") for c in failed)


def test_plan_never_applies_transforms(sample_table):
    a = nf.get_kernel().alias
    plan = plan_for(sample_table)
    for f in plan["fields"]:
        for t in f["transforms"]:
            assert t["applied"] is False


def test_plan_alternatives_all_listed(sample_table):
    a = nf.get_kernel().alias
    plan = plan_for(sample_table)
    names = {alt["profile"] for alt in plan["alternatives"]}
    assert names == set(a["storage_profile_catalogue"]()["profiles"])


def test_plan_workload_selects_profile(sample_table):
    a = nf.get_kernel().alias
    plan = plan_for(sample_table, workload={"time_range": True,
                                            "rolling": True})
    assert plan["storage_profile"]["name"] == "time-series"
    assert plan["storage_profile"]["decision"] == "measured-workload"


def test_plan_unknown_workload_offers_profiles(sample_table):
    a = nf.get_kernel().alias
    plan = plan_for(sample_table)
    assert plan["storage_profile"]["decision"] == "default-with-alternatives"
    assert len(plan["alternatives"]) == 5


def test_explain_lists_every_alternative(sample_table):
    a = nf.get_kernel().alias
    plan = plan_for(sample_table)
    text = a["explain_ingest_plan"](plan)
    for alt in plan["alternatives"]:
        assert alt["profile"] in text


# -- trials -----------------------------------------------------------------

def test_trials_roundtrip_and_cleanup(tmp_path):
    a = nf.get_kernel().alias
    recs = table(
        column("v", np.arange(5000, dtype=np.int64), logical="int64"),
        column("s", (np.arange(5000) % 3).astype(np.int32), logical="text",
               dictionary=["aa", "bbb", "c"]))
    avail = a["nfs_snapshot_codec_info"]()["available"]
    variants = [{"name": "fast", "profile": "fast", "codecs": []}]
    if avail.get("zstd"):
        variants.append({"name": "czstd", "profile": "compact",
                         "codecs": ["zstd"]})
    out = a["run_encoding_trials"](recs, sample_rows=2000,
                                  variants=variants, tmp_dir=str(tmp_path))
    assert len(out["trials"]) == len(variants)
    for t in out["trials"]:
        assert t["roundtrip"]["exact"], t["roundtrip"]
        assert t["encoded_bytes"] > 0
        assert t["warm_read_ms"] >= 0
    assert list(tmp_path.glob("*.nfs")) == []
    assert out["seed"] == 42


def test_trials_refuse_user_cache_as_scratch(tmp_path):
    a = nf.get_kernel().alias
    recs = table(column("v", np.arange(100, dtype=np.int64),
                        logical="int64"))
    root = a["nfs_cache_default_root"]()
    with pytest.raises(ValueError, match="cache root"):
        a["run_encoding_trials"](recs, sample_rows=50, tmp_dir=root,
                                 variants=[{"name": "fast", "profile":
                                            "fast", "codecs": []}])


# -- pipeline ---------------------------------------------------------------

def test_pipeline_end_to_end(tmp_path):
    csv = tmp_path / "t.csv"
    csv.write_text("id,cat,x\n" + "\n".join(
        f"{i},{'abc'[i % 3]},{i * 0.5:.1f}" for i in range(2000)) + "\n",
        encoding="utf-8")
    out = nf.ingest_plan(
        str(csv), format="csv",
        schema={"id": "int64", "cat": "text", "x": "float64"},
        workload={"predicates": ["cat"], "groupby": ["cat"]},
        out_path=str(tmp_path / "t.nfs"),
        trial_tmp_dir=str(tmp_path / "trials"),
        cache_dir=str(tmp_path / "cache"), budget_bytes=1 << 20)
    assert out["validation"]["valid"], out["validation"]["errors"]
    assert out["execution"]["verification"]["exact"]
    assert "dictionary" in out["execution"]["verification"]["compared"]
    # the plan's chunk record is exactly what execution passed to the writer
    assert out["execution"]["chunk"] == out["plan"]["fields"][0]["chunk"]
    assert out["plan"]["fields"][0]["chunk"]["page_rows"] is not None
    assert out["plan"]["storage_profile"]["name"] == "repeated-analytics"
    # the written file opens through the public path
    t = nf.open(str(tmp_path / "t.nfs"))
    assert t.names == ["id", "cat", "x"]
    assert len(t) == 2000


def test_pipeline_profile_reuse(tmp_path):
    csv = tmp_path / "t.csv"
    csv.write_text("v\n" + "\n".join(str(i) for i in range(500)) + "\n",
                   encoding="utf-8")
    p1 = nf.profile(str(csv), format="csv", cache_dir=str(tmp_path / "c"))
    p2 = nf.profile(str(csv), format="csv", cache_dir=str(tmp_path / "c"))
    assert (p1.get("reuse") or {}).get("stored") is True
    assert (p2.get("reuse") or {}).get("reused") is True
    assert json.dumps(p1["columns"], sort_keys=True) == json.dumps(
        p2["columns"], sort_keys=True)


# -- property / fuzz --------------------------------------------------------

@pytest.mark.parametrize("case", range(8))
def test_property_random_tables(case, tmp_path):
    """Absurd random tables: exact stats match the oracle, the plan validates
    and the round trip is exact whatever the advisor chose."""
    rng = np.random.default_rng(1000 + case)
    n = int(rng.integers(50, 4000))
    kind = case % 4
    cols = []
    if kind == 0:
        lo, hi = sorted(rng.integers(-10_000, 10_000, 2).tolist())
        cols.append(column("i", rng.integers(lo, hi, n).astype(np.int64),
                           logical="int64"))
    elif kind == 1:
        cols.append(column("f", rng.normal(size=n) * 1e6, logical="float64"))
    elif kind == 2:
        d = ["s%d" % i for i in range(int(rng.integers(1, 40)))]
        cols.append(column("t", rng.integers(0, len(d), n).astype(np.int32),
                           logical="text", dictionary=d))
    else:
        cols.append(column("b", rng.integers(0, 2, n).astype(bool),
                           logical="bool"))
    if case % 3 == 0:
        v = np.ones(n, bool)
        v[rng.integers(0, n, max(1, n // 10))] = False
        cols.append(column("n", rng.integers(0, 100, n).astype(np.int32),
                           validity=v, logical="int32"))
    recs = table(*cols)
    a = nf.get_kernel().alias
    full = a["profile_records"](recs, mode="full")
    for c in recs["columns"].values():
        st = stats_of(full, c["name"])
        v = c["values"] if c["validity"] is None else c["values"][
            c["validity"]]
        if c["logical"] in ("int64", "float64", "int32"):
            assert st["min"]["value"] == pytest.approx(float(v.min()))
            assert st["max"]["value"] == pytest.approx(float(v.max()))
    fast = a["profile_records"](recs, mode="fast", sample_rows=64)
    for c in fast["columns"]:
        for name, st in c["stats"].items():
            if st["accuracy"] == "exact":
                assert name in ("nan_count", "row_count"), name
    tdir = str(tmp_path)
    out = a["intelligence_pipeline"](
        records=recs, trials=True, out_path=os.path.join(tdir, "o.nfs"),
        trial_tmp_dir=os.path.join(tdir, "trials"), sample_rows=256)
    assert out["validation"]["valid"], out["validation"]["errors"]
    assert out["execution"]["verification"]["exact"]


# -- Guardian S25 findings: regressions --------------------------------------

@pytest.mark.parametrize("dtype", [np.float32, np.float16])
@pytest.mark.parametrize("n", [4, 5])
def test_float16_float32_lanes_profile_exactly(dtype, n):
    """Every first-class float lane hashes and profiles, even and odd sizes.

    The old raw-lane view reinterpreted float32 pairs as uint64 and refused
    an odd count; float16 was not 8 bytes at all.
    """
    a = nf.get_kernel().alias
    vals = (np.arange(n, dtype=dtype) + dtype(0.5))
    prof = a["profile_records"](table(
        column("v", vals, logical=str(np.dtype(dtype)))), mode="full")
    st = stats_of(prof, "v")
    assert st["distinct_count"]["value"] == np.unique(vals).size
    assert st["min"]["value"] == pytest.approx(float(vals.min()))
    assert st["max"]["value"] == pytest.approx(float(vals.max()))
    assert st["std"]["value"] == pytest.approx(
        float(np.std(vals.astype(np.float64))), abs=1e-6)
    # duplicate-row hashing uses the same lane-aware hash
    assert prof["rows"]["duplicate_rows"]["value"] == 0


def test_dictionary_text_top_values_are_values_with_real_counts():
    a = nf.get_kernel().alias
    codes = np.array([0, 0, 0, 1, 1], dtype=np.int32)
    prof = a["profile_records"](table(column(
        "s", codes, logical="text", dictionary=["a", "b"])), mode="full")
    tv = stats_of(prof, "s")["top_values"]
    assert tv["value"] == [{"value": "a", "count": 3},
                           {"value": "b", "count": 2}]
    assert tv["accuracy"] == "exact"
    assert tv["algorithm"] == "code-counter+decode"
    assert tv["confidence"] == 1.0


def test_raw_text_top_values_never_claims_exact_beyond_its_bound():
    a = nf.get_kernel().alias
    # more distinct strings than the heavy-hitter cap: the record must say it
    vals = np.array([f"s{i}" for i in range(5000)], dtype=object)
    prof = a["profile_records"](table(column("s", vals, logical="text")),
                                mode="full")
    tv = stats_of(prof, "s")["top_values"]
    assert tv["algorithm"] == "bounded-heavy-hitters"
    assert tv["accuracy"] == "sampled"
    assert "lower bounds" in (tv.get("note") or "")
    # a small raw column is a plain exact counter
    small = np.array(["a", "a", "b"], dtype=object)
    prof = a["profile_records"](table(column("s", small, logical="text")),
                                mode="full")
    tv = stats_of(prof, "s")["top_values"]
    assert tv["value"] == [{"value": "a", "count": 2},
                           {"value": "b", "count": 1}]
    assert tv["accuracy"] == "exact" and tv["algorithm"] == "counter"


def test_std_is_shift_stable():
    a = nf.get_kernel().alias
    vals = np.array([1e9, 1e9 + 1, 1e9 + 2], dtype=np.float64)
    prof = a["profile_records"](table(column("x", vals, logical="float64")),
                                mode="full")
    st = stats_of(prof, "x")
    assert st["std"]["value"] == pytest.approx(0.816496580927726, abs=1e-12)
    assert st["std"]["algorithm"] == "welford"
    assert st["std"]["accuracy"] == "exact"


def test_quantiles_are_not_a_head_sample_on_sorted_input():
    a = nf.get_kernel().alias
    n = 100_000
    prof = a["profile_records"](table(column(
        "v", np.arange(n, dtype=np.int64), logical="int64")), mode="full")
    q = stats_of(prof, "v")["quantiles"]
    assert q["accuracy"] == "sampled"
    assert q["algorithm"] == "reservoir-algorithm-r"
    # a head sample of 8192 rows would give p50 ~ 4096; a uniform reservoir
    # of sorted input gives p50 ~ n/2 and p99 ~ 0.99n
    assert 0.4 * n < q["value"]["p50"] < 0.6 * n
    assert q["value"]["p01"] < 0.05 * n
    assert q["value"]["p99"] > 0.95 * n


def test_offset_transform_states_the_real_error_for_fractional_floats():
    a = nf.get_kernel().alias
    vals = np.array([0.1, 0.2, 0.25])
    prof = a["profile_records"](table(column("x", vals, logical="float64")),
                                mode="full")
    sample = {"columns": [column("x", vals, logical="float64")]}
    adv = a["advise_numeric_transform"](prof, sample=sample)
    off = [t for t in adv["columns"][0]["transforms"]
           if t["transform"] == "offset"][0]
    assert off["reversible"] is False
    assert off["error"]["abs_max"] == pytest.approx(0.15)
    assert off["requires_tolerance"] is True
    assert off["status"] != "recommended"
    assert off["transformed"]["dtype"] != "int8"


def test_lossless_fractional_offset_is_recommended_not_rejected():
    a = nf.get_kernel().alias
    vals = np.array([0.5, 1.5, 2.5])
    prof = a["profile_records"](table(column("x", vals, logical="float64")),
                                mode="full")
    sample = {"columns": [column("x", vals, logical="float64")]}
    adv = a["advise_numeric_transform"](prof, sample=sample)
    off = [t for t in adv["columns"][0]["transforms"]
           if t["transform"] == "offset"][0]
    assert off["reversible"] is True
    assert off["error"]["abs_max"] == 0.0
    assert off["transformed"]["dtype"] == "int8"
    assert off["status"] == "recommended"


def test_wide_table_split_cost_is_not_multiplied_by_rows_twice():
    a = nf.get_kernel().alias
    n = 1000
    det = np.repeat(np.arange(10), n // 10).astype(np.int64)
    dep = (np.repeat(np.arange(10), n // 10) * 7).astype(np.int64)
    prof = a["profile_records"](table(
        column("k", det, logical="int64"),
        column("v", dep, logical="int64")), mode="full")
    adv = a["advise_schema"](prof)
    opts = [o for o in adv["wide_table"]["evaluated"]
            if o["determinant"] == "k" and "v" in o["dependent_columns"]]
    assert opts
    o = opts[0]
    k_bytes = col_of(prof, "k")["storage"]["raw_bytes"]
    v_bytes = col_of(prof, "v")["storage"]["raw_bytes"]
    # storage.raw_bytes is already a row total
    assert o["keep_wide"]["storage_bytes"] == k_bytes + v_bytes
    assert o["split"]["storage_bytes"] == int(round(
        10 * v_bytes / n + k_bytes))
    assert o["saving_ratio"] > 1.5


def test_streaming_dictionary_change_keeps_one_domain():
    a = nf.get_kernel().alias
    b1 = table(column("s", np.array([0, 0, 1], np.int32), logical="text",
                      dictionary=["a", "b"]))
    b2 = table(column("s", np.array([0, 1], np.int32), logical="text",
                      dictionary=["b", "c"]))
    prof = a["profile_blocks"]([b1, b2], mode="streaming")
    col = col_of(prof, "s")
    st = col["stats"]
    assert col["dictionary"] is None
    assert st["distinct_count"]["value"] == 3
    assert st["text"]["value"]["total_value_bytes"] == 5
    tv = {t["value"]: t["count"] for t in st["top_values"]["value"]}
    assert tv == {"a": 2, "b": 2, "c": 1}
    assert any("changed dictionary" in n for n in prof.get("notes") or [])
    # the reverse carrier change (strings first, dictionary later) decodes
    r1 = table(column("t", np.array(["a", "b"], dtype=object),
                      logical="text"))
    r2 = table(column("t", np.array([0, 1], np.int32), logical="text",
                      dictionary=["b", "c"]))
    prof = a["profile_blocks"]([r1, r2], mode="streaming")
    st = col_of(prof, "t")["stats"]
    assert st["distinct_count"]["value"] == 3
    tv = {t["value"]: t["count"] for t in st["top_values"]["value"]}
    assert tv == {"b": 2, "a": 1, "c": 1}


def test_all_null_column_is_planned_as_null(tmp_path):
    a = nf.get_kernel().alias
    n = 100
    recs = table(
        column("empty", np.zeros(n, np.int64), validity=np.zeros(n, bool),
               logical="int64"),
        column("k", np.arange(n, dtype=np.int64), logical="int64"))
    prof = a["profile_records"](recs, mode="full")
    plan = a["build_ingest_plan"](
        prof, schema_advice=a["advise_schema"](prof),
        encoding_advice=a["advise_encoding"](prof))
    f = next(x for x in plan["fields"] if x["source_column"] == "empty")
    assert (f["logical_type"], f["physical_type"], f["encoding"]) == (
        "null", "null", "null")
    val = a["validate_ingest_plan"](plan, profile=prof)
    assert val["valid"], val["errors"]
    ex = a["execute_ingest_plan"](recs, plan, str(tmp_path / "n.nfs"))
    assert ex["verification"]["exact"]


def test_sampled_memory_estimate_is_labelled():
    a = nf.get_kernel().alias
    recs = table(column("v", np.arange(10_000, dtype=np.int64),
                        logical="int64"))
    sampled = a["profile_records"](recs, mode="fast", sample_rows=100)
    full = a["profile_records"](recs, mode="full")
    assert sampled["memory"]["estimate_basis"] == "sample-scaled"
    assert "ESTIMATE" in sampled["memory"]["estimate_note"]
    assert full["memory"]["estimate_basis"] == "one-pass-column-sum"


# -- Guardian S25 round-2 findings -------------------------------------------

@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_integral_float_column_advises_for_every_float_lane(dtype):
    """Dtype widths are parsed by prefix: no lstrip('ui') eating 'int'."""
    a = nf.get_kernel().alias
    vals = np.array([1.0, 2.0, 3.0], dtype=dtype)
    prof = a["profile_records"](table(column(
        "v", vals, logical=str(np.dtype(dtype)))), mode="full")
    adv = a["advise_schema"](prof)
    props = [h for h in adv["hypotheses"]
             if h.get("kind") == "integer-like-float"]
    assert props and props[0]["proposal"] == "int8"


@pytest.mark.parametrize("vals", [
    np.array([np.nan, np.nan]),
    np.array([-np.inf, 1.0, np.inf]),
])
def test_nan_only_and_infinity_columns_advise_without_crashing(vals):
    a = nf.get_kernel().alias
    prof = a["profile_records"](table(column("v", vals, logical="float64")),
                                mode="full")
    adv = a["advise_schema"](prof)
    assert adv["columns"][0]["name"] == "v"


def test_ingest_plan_of_integral_float_array_does_not_crash():
    """The reported repro: nf.ingest_plan(np.array([1.0, 2.0, 3.0]))."""
    out = nf.ingest_plan(np.array([1.0, 2.0, 3.0]), trials=False)
    assert out["validation"]["valid"], out["validation"]["errors"]


def test_sample_measured_reversibility_is_never_exact():
    """The accuracy label follows the sample the error was measured on.

    The full profile is [0.5, 1.5, 2.5, 2.7] but the 3-value sample omits
    2.7: a zero error on the sample must not become an exact recommendation.
    """
    a = nf.get_kernel().alias
    vals = np.array([0.5, 1.5, 2.5, 2.7])
    prof = a["profile_records"](table(column("x", vals, logical="float64")),
                                mode="full")
    sample = {"columns": [column("x", np.array([0.5, 1.5, 2.5]),
                                logical="float64")]}
    adv = a["advise_numeric_transform"](prof, sample=sample)
    tr = {t["transform"]: t for t in adv["columns"][0]["transforms"]}
    for name in ("offset", "delta"):
        assert tr[name]["reversible"] is True
        assert tr[name]["accuracy"] == "sampled", name
        assert tr[name]["confidence"] < 1.0, name
        assert "sample" in (tr[name]["note"] or ""), name


@pytest.mark.parametrize("n", [5_000, 200_000])
def test_hll_distinct_estimate_is_within_its_error_band(n):
    a = nf.get_kernel().alias
    prof = a["profile_records"](
        table(column("v", np.arange(n, dtype=np.int64), logical="int64")),
        mode="full", max_distinct=1000)
    d = stats_of(prof, "v")["distinct_count"]
    assert d["accuracy"] == "sampled"
    # p=14 implies ~0.8% standard error; 5% catches the ~40% alpha_m bias
    # and a missing small-range (linear counting) correction.
    assert abs(d["value"] - n) / n < 0.05, d["value"]


@pytest.mark.parametrize("missing", [None, np.nan])
def test_object_text_missing_values_profile_as_null(missing):
    a = nf.get_kernel().alias
    vals = np.array(["a", missing, "b"], dtype=object)
    prof = a["profile_records"](table(column("s", vals, logical="text")),
                                mode="full")
    col = col_of(prof, "s")
    assert col["null_count"] == 1
    assert stats_of(prof, "s")["distinct_count"]["value"] == 2
    assert not any(k["columns"] == ["s"]
                   for k in prof["keys"]["candidate_keys"])


def test_functional_dependency_with_none_object_values():
    a = nf.get_kernel().alias
    det = np.array(["a", None, "a", "b"], dtype=object)
    dep = np.array(["x", "y", "x", "z"], dtype=object)
    prof = a["profile_records"](table(
        column("d", det, logical="text"),
        column("e", dep, logical="text")), mode="full")
    fds = prof["keys"]["functional_dependencies"]
    assert any((f["determinant"], f["dependent"]) == ("d", "e")
               for f in fds)


def test_tensor_column_with_row_validity_profiles():
    """A (4, 3) tensor column has 4 rows: the mask and counters are per row."""
    a = nf.get_kernel().alias
    prof = a["profile_records"](table(column(
        "t", np.zeros((4, 3)), validity=[True, True, False, True],
        logical="tensor")), mode="full")
    col = col_of(prof, "t")
    assert col["rows"] == 4
    assert col["null_count"] == 1
    assert prof["rows"]["duplicate_rows"]["rows"] == 4


def test_extreme_float_span_is_guarded_not_raised():
    a = nf.get_kernel().alias
    vals = np.array([-1e308, 1e308], dtype=np.float64)
    prof = a["profile_records"](table(column("z", vals, logical="float64")),
                                mode="full")
    st = stats_of(prof, "z")
    assert st["std"]["value"] is None
    assert st["std"]["accuracy"] == "unknown"
    assert st["std"]["confidence"] == 0.0
    assert "variance exceeds" in (st["std"].get("note") or "")
    json.dumps(prof, allow_nan=False)
    adv = a["advise_numeric_transform"](prof)
    assert not any(t["transform"] == "offset"
                   for t in adv["columns"][0]["transforms"])


# -- Guardian S25 round-3 findings: Welford overflow -------------------------

def test_n_old_zero_keeps_the_merge_correction_out_of_m2():
    """The first block has n_old=0: its correction is exactly 0, not inf*0.

    A NaN M2 used to finalize as std 0.0 labelled exact, so [1e308] then
    [1e308] must still be std 0.0 -- and be exact because it really is 0.
    """
    a = nf.get_kernel().alias
    one = table(column("z", np.array([1e308]), logical="float64"))
    prof = a["profile_blocks"]([one, one], mode="streaming")
    st = stats_of(prof, "z")
    assert st["std"]["value"] == 0.0
    assert st["std"]["accuracy"] == "exact"
    assert st["std"]["confidence"] == 1.0
    assert st["mean"]["value"] == 1e308


@pytest.mark.parametrize("vals", [
    [-1e308, 1e308],          # delta overflows when the blocks merge
    [1e308, -1e308, 1e308],    # delta and delta**2 overflow
    [1e308, 1e307],           # delta**2 overflows
])
def test_welford_overflow_is_unknown_never_an_exact_zero(vals):
    """An overflow is never coerced to 0.0 by max(0.0, NaN).

    The std is null, explicitly labelled unknown with confidence 0 --
    never exact, never an estimate -- and streaming equals full.
    """
    a = nf.get_kernel().alias
    full = a["profile_records"](
        table(column("z", np.asarray(vals), logical="float64")), mode="full")
    blocks = [table(column("z", np.array([v]), logical="float64"))
              for v in vals]
    stream = a["profile_blocks"](blocks, mode="streaming")
    for prof in (full, stream):
        st = stats_of(prof, "z")
        std = st["std"]
        assert std["value"] is None
        assert std["accuracy"] == "unknown"
        assert std["confidence"] == 0.0
        assert std["algorithm"] == "welford"
        assert "variance exceeds" in (std.get("note") or "")
        assert st["mean"]["accuracy"] == "exact"
        json.dumps(prof, allow_nan=False)
    fs = stats_of(full, "z")["std"]
    ss = stats_of(stream, "z")["std"]
    for k in ("value", "accuracy", "confidence", "algorithm", "note"):
        assert fs[k] == ss[k], k


# -- Guardian S25 round-4: quantile interpolation overflow ------------------

_QUANTILE_PROBS = {"p01": 0.01, "p25": 0.25, "p50": 0.50,
                   "p75": 0.75, "p99": 0.99}


def _exact_quantile_oracle(vals, p):
    """Independent oracle: exact rational interpolation, one final rounding.

    The position rule is numpy's ``linear`` method (``(n - 1) * p`` in
    float64), but the interpolation is carried out exactly on Fractions of
    the float64 endpoints and of the float64 mixing weight, then rounded to
    float64 once at the end. numpy's own lerp overflows on an extreme span
    (``b - a`` is 2e308), so np.quantile cannot serve as the oracle there.
    """
    from fractions import Fraction
    s = sorted(float(v) for v in vals)
    pos = p * (len(s) - 1)
    i = int(np.floor(pos))
    j = min(i + 1, len(s) - 1)
    t = Fraction(pos - i)
    return float((1 - t) * Fraction(s[i]) + t * Fraction(s[j]))


def _assert_extreme_quantiles(qrec, vals):
    assert qrec["accuracy"] == "exact"
    assert qrec["confidence"] == 1.0
    assert set(qrec["value"]) == set(_QUANTILE_PROBS)
    for name, p in _QUANTILE_PROBS.items():
        got = qrec["value"][name]
        assert got is not None and np.isfinite(got), (name, got)
        want = _exact_quantile_oracle(vals, p)
        assert got == pytest.approx(want, rel=1e-15, abs=0.0), (name, got, want)


@pytest.mark.parametrize("vals", [
    [-1e308, 1e308],                       # b - a overflows: the reported case
    [1e308, -1e308],                       # unsorted: the same span
    [-1e308, 0.0, 1e308],                  # the median hits 0 exactly
    [-np.finfo(np.float64).max, np.finfo(np.float64).max,
     -1e308, 1e308],                       # the widest finite span
    [-1e308, 1e308, 1e308, -1e308, 5e307],  # repeated extremes
])
def test_extreme_finite_quantiles_are_finite_exact_and_match_the_oracle(vals):
    """[-1e308, 1e308] used to serialize as null with accuracy=exact.

    np.quantile interpolates as a + t*(b - a); the difference of the two
    extremes is 2e308, overflows to inf, and the JSON assembly turned the
    result into null while the provenance still claimed exact / 1.0. A
    quantile is a convex combination of the data and therefore representable:
    it must be finite, match an exact rational oracle and never be labelled
    anything but exact when the whole column is the sample.
    """
    a = nf.get_kernel().alias
    arr = np.asarray(vals, dtype=np.float64)
    full = a["profile_records"](table(column("z", arr, logical="float64")),
                                mode="full")
    blocks = [table(column("z", np.array([v]), logical="float64"))
              for v in arr]
    stream = a["profile_blocks"](blocks, mode="streaming")
    for prof in (full, stream):
        _assert_extreme_quantiles(stats_of(prof, "z")["quantiles"], vals)
        json.dumps(prof, allow_nan=False)
    assert stats_of(full, "z")["quantiles"] == \
        stats_of(stream, "z")["quantiles"]


def test_extreme_span_quantiles_are_the_representable_convex_combination():
    """The symmetric case has exact binary answers, not just finite ones."""
    a = nf.get_kernel().alias
    vals = np.array([-1e308, 1e308], dtype=np.float64)
    prof = a["profile_records"](table(column("z", vals, logical="float64")),
                                mode="full")
    q = stats_of(prof, "z")["quantiles"]
    # t is exactly 0.25 / 0.5 / 0.75 here, so the convex combination is exact
    assert q["value"]["p25"] == -5e307
    assert q["value"]["p50"] == 0.0
    assert q["value"]["p75"] == 5e307


def test_capped_extreme_reservoir_is_finite_and_never_exact():
    """The interpolation fix also covers the sampled (capped) path.

    A reservoir of 8192 of 8193 alternating extremes still straddles
    -1e308 and 1e308: the median is a convex combination across the span,
    the record must stay sampled (never exact) and every value finite.
    """
    a = nf.get_kernel().alias
    n = 8193
    vals = np.where(np.arange(n) % 2 == 0, -1e308, 1e308)
    prof = a["profile_records"](table(column("z", vals, logical="float64")),
                                mode="full")
    q = stats_of(prof, "z")["quantiles"]
    assert q["accuracy"] == "sampled"
    assert q["algorithm"] == "reservoir-algorithm-r"
    for name, v in q["value"].items():
        assert v is not None and np.isfinite(v), (name, v)
        assert -1e308 <= v <= 1e308, (name, v)
    json.dumps(prof, allow_nan=False)


def test_quantiles_still_match_numpy_on_ordinary_values():
    """The stable interpolation must not move ordinary quantiles."""
    a = nf.get_kernel().alias
    rng = np.random.default_rng(42)
    vals = rng.normal(size=1000) * 1e6
    prof = a["profile_records"](table(column("z", vals, logical="float64")),
                                mode="full")
    q = stats_of(prof, "z")["quantiles"]["value"]
    for name, p in _QUANTILE_PROBS.items():
        np.testing.assert_allclose(q[name], float(np.quantile(vals, p)),
                                   rtol=1e-13, atol=1e-9)


def test_empty_numeric_state_has_no_std_or_mean():
    a = nf.get_kernel().alias
    prof = a["profile_records"](
        table(column("z", np.array([], dtype=np.float64),
                     logical="float64")), mode="full")
    st = stats_of(prof, "z")
    assert "std" not in st and "mean" not in st
    assert st["min"]["value"] is None and st["max"]["value"] is None
    json.dumps(prof, allow_nan=False)


def test_default_profile_is_fast_and_full_needs_asking_or_cache(tmp_path):
    """The preflight defaults to the fast sample, never a silent full pass."""
    a = nf.get_kernel().alias
    n = 100_000
    recs = table(column("v", np.arange(n, dtype=np.int64), logical="int64"))
    prof = a["profile_records"](recs)
    assert prof["mode"] == "fast" and prof["exactness"] == "sampled"
    assert prof["rows_profiled"] == 65_536
    # small data: the fast default covers every row (sampling saves nothing)
    small = a["profile_records"](table(column(
        "v", np.arange(100, dtype=np.int64), logical="int64")))
    assert small["mode"] == "fast" and small["exactness"] == "exact"
    assert small["rows_profiled"] == 100
    # full is an explicit request, and the cache key separates the modes:
    # a fast lookup never reuses a full profile
    csv = tmp_path / "d.csv"
    csv.write_text("v\n" + "\n".join(str(i) for i in range(1000)) + "\n",
                   encoding="utf-8")
    cache = str(tmp_path / "c")
    p_full = nf.profile(str(csv), format="csv", mode="full", cache_dir=cache)
    assert p_full["mode"] == "full"
    assert not (p_full.get("reuse") or {}).get("reused")
    p_fast = nf.profile(str(csv), format="csv", mode="fast",
                        sample_rows=100, cache_dir=cache)
    assert p_fast["mode"] == "fast" and p_fast["exactness"] == "sampled"
    assert not (p_fast.get("reuse") or {}).get("reused")
    # an identical full request is the only one that reuses the full profile
    p_full2 = nf.profile(str(csv), format="csv", mode="full", cache_dir=cache)
    assert (p_full2.get("reuse") or {}).get("reused") is True

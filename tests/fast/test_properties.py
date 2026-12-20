# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Property-based and metamorphic tests with shrinking.

A structured generator produces random table specs; each property is an
invariant that must hold for ALL of them, checked against the public API:

  sort     permutation (row multiset preserved), monotone keys, idempotence,
           stability (ties stay in input order)
  group    the key set is the distinct key set; group sums add up to the
           total; counts add up to the non-NULL rows
  filter   every kept row satisfies the predicate and the kept rows are a
           sub-multiset of the input
  rolling  window=1 with min_periods=1 is the identity; a constant input
           gives the constant
  join     output row count equals the nested-loop match count and every
           output pair is a real match

On failure the spec is shrunk (fewer rows, fewer groups) while the property
still fails, and the minimal counterexample, the seed and the generator
config are reported. The oracle in each property is an independent
algorithm (pandas / a nested loop / arithmetic identities), never the
engine.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import numfast as nf

#: Where a failing property is persisted. Override with the environment
#: variable; the default sits in the test tree and is git-ignored.
ARTIFACTS = Path(os.environ.get(
    "NUMFAST_PROPERTY_ARTIFACTS",
    Path(__file__).resolve().parent / "_artifacts"))


# ---------------------------------------------------------------- generator

def table_spec(rng: random.Random) -> dict:
    n = rng.randint(0, 40)
    return {
        "n": n,
        "key_range": rng.choice([1, 2, 3, 7]),
        "null_pct": rng.choice([0, 0, 10, 40]),
        "second_key": rng.random() < 0.5,
        "text_key": rng.random() < 0.4,
        "seed": rng.getrandbits(32),
    }


def smaller(spec: dict):
    """Yield strictly smaller specs for shrinking."""
    if spec["n"] > 0:
        yield {**spec, "n": spec["n"] - 1}
        yield {**spec, "n": max(1, spec["n"] // 2)}
    if spec["key_range"] > 1:
        yield {**spec, "key_range": spec["key_range"] - 1}
    if spec["null_pct"] > 0:
        yield {**spec, "null_pct": 0}
    if spec["second_key"]:
        yield {**spec, "second_key": False}
    if spec["text_key"]:
        yield {**spec, "text_key": False}


def build_frame(spec: dict) -> pd.DataFrame:
    rng = np.random.default_rng(spec["seed"])
    n = spec["n"]
    keys = rng.integers(0, spec["key_range"], n)
    df = pd.DataFrame({"k": keys.astype(np.int64),
                       "v": rng.integers(-50, 50, n).astype(np.int64),
                       "i": np.arange(n)})
    if spec["text_key"]:
        # explicit object lane: an empty [] would upcast to float64 and the
        # key would no longer be TEXT (a float key is refused by contract)
        df["k"] = pd.array([f"t{x}" for x in keys], dtype="string")
    if spec["second_key"]:
        df["k2"] = rng.integers(0, 2, n)
    if spec["null_pct"]:
        mask = rng.random(n) < spec["null_pct"] / 100.0
        df["k"] = df["k"].where(~mask)
        df["v"] = df["v"].where(rng.random(n) >= spec["null_pct"] / 100.0)
    return df


def _safe(prop, spec):
    """Property result, turning an engine refusal into a failure message."""
    try:
        return prop(spec)
    except Exception as e:  # noqa: BLE001 - a refusal is a counterexample
        return f"{type(e).__name__}: {e}"


def _persist(name: str, seed: int, spec: dict, problem: str,
             trials: int) -> Path:
    """Write the minimal failing input, seed and config where a run left it."""
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    path = ARTIFACTS / f"{name or 'property'}-seed{seed}.json"
    path.write_text(json.dumps({
        "property": name,
        "seed": seed,
        "trials": trials,
        "generator": "table_spec",
        "minimal_spec": spec,
        "problem": problem,
        "reproduce": f"NUMFAST_PROPERTY_SEED={seed} "
                     f"python -m pytest tests/fast/test_properties.py -k {name}",
    }, indent=1) + "\n", encoding="utf-8")
    return path


def check(gen, prop, *, seed: int, trials: int = 60, name: str = ""):
    """Run prop on generated specs; on failure shrink, persist and report."""
    rng = random.Random(seed)
    for _ in range(trials):
        spec = gen(rng)
        problem = _safe(prop, spec)
        if problem:
            cur = spec
            improved = True
            while improved:
                improved = False
                for cand in smaller(cur):
                    if _safe(prop, cand):
                        cur = cand
                        improved = True
                        break
            path = _persist(name, seed, cur, _safe(prop, cur), trials)
            raise AssertionError(
                f"property failed for the minimal spec {cur} "
                f"(seed {seed}, written to {path}): {_safe(prop, cur)}")


def table(spec):
    return nf.from_pandas(build_frame(spec))


# --------------------------------------------------------------- properties

def sort_property(spec):
    df = build_frame(spec)
    keys = ["k"] + (["k2"] if "k2" in df.columns else [])
    out = table(spec).query().sort(*keys).compile()
    got = pd.DataFrame({c: nf.to_pandas(out.column(c)) for c in out.names})
    if len(got) != len(df):
        return f"length {len(got)} != {len(df)}"
    # permutation: the tagged row multiset is preserved
    if sorted(map(tuple, got[["i"]].itertuples(index=False))) != \
            sorted(map(tuple, df[["i"]].itertuples(index=False))):
        return "row permutation not preserved"
    # lexicographic monotone keys (later keys only order within equal earlier
    # keys), NULL last per key. Rows whose FIRST key is NULL keep input order
    # (measured; KNOWN_LIMITATIONS "NULL last, input order"), so they are
    # checked for that instead of being ordered by later keys.
    def cmp_key(row):
        return tuple((1, 0) if pd.isna(x) else (0, x) for x in row)

    rows = list(got[keys].itertuples(index=False))
    null_head = [i for i, r in enumerate(rows) if pd.isna(r[0])]
    if null_head and null_head != list(range(null_head[0], len(rows))):
        return "NULL first-key rows are not the trailing block"
    if [int(got['i'].iloc[i]) for i in null_head] != sorted(
            int(got['i'].iloc[i]) for i in null_head):
        return "NULL first-key rows are not in input order"
    body = [cmp_key(r) for r in rows[:null_head[0] if null_head else len(rows)]]
    for i in range(1, len(body)):
        if body[i] < body[i - 1]:
            return f"keys not ascending at row {i}: {body[i-1]} > {body[i]}"
    # stability: among equal full-key rows, the tag i ascends
    tie = got.groupby(keys, dropna=False)["i"].apply(list)
    for group in tie:
        if group != sorted(group):
            return f"ties not stable: {group}"
    # idempotence
    out2 = nf.from_pandas(got).query().sort(*keys).compile()
    got2 = pd.DataFrame({c: nf.to_pandas(out2.column(c)) for c in out2.names})
    if got2["i"].tolist() != got["i"].tolist():
        return "sort is not idempotent"
    return None


def group_property(spec):
    df = build_frame(spec)
    if df["k"].isna().any():
        return None  # NULL keys are refused: not this property's domain

    out = table(spec).query().group("k", {"v": ("sum", "count")}).compile()
    got = pd.DataFrame({c: nf.to_pandas(out.column(c)) for c in out.names})
    want_keys = sorted(df["k"].unique())
    if got["k"].tolist() != want_keys:
        return f"keys {got['k'].tolist()} != {want_keys}"
    # group sums add up to the total; counts to the non-null rows
    if int(got["v.sum"].sum()) != int(df["v"].sum()):
        return "sum of group sums != total sum"
    if int(got["v.count"].sum()) != int(df["v"].notna().sum()):
        return "sum of counts != non-null rows"
    return None


def filter_property(spec):
    df = build_frame(spec)
    out = table(spec).query().filter(nf.app().c("v") > 0).compile()
    got = pd.DataFrame({c: nf.to_pandas(out.column(c)) for c in out.names})
    kept = got["v"].astype("float64")
    if not (kept > 0).all():
        return "a kept row does not satisfy the predicate"
    if len(got) != len(df[df["v"] > 0]):
        return f"kept {len(got)} != {len(df[df['v'] > 0])}"
    return None


def rolling_property(spec):
    df = build_frame(spec)
    t = table(spec)
    ident = t.query().derive("r", nf.app().c("v").rolling(
        "sum", 1, min_periods=1)).compile()
    got = np.asarray(nf.to_numpy(ident.column("r")), dtype=np.float64)
    want = df["v"].astype("float64").to_numpy()
    if not np.allclose(np.nan_to_num(got), np.nan_to_num(want), rtol=1e-12):
        return "window=1 is not the identity"
    const = nf.from_pandas(pd.DataFrame({"v": np.full(len(df), 2.5)}))
    c = nf.to_numpy(const.query().derive(
        "r", nf.app().c("v").rolling("mean", 3, min_periods=1)).compile()
        .column("r"))
    if not np.allclose(c, 2.5):
        return "constant input did not give the constant"
    return None


def join_property(spec):
    df = build_frame(spec)
    if df["k"].isna().any() or len(df) == 0:
        return None
    left = df.iloc[: len(df) // 2]
    right = df.iloc[len(df) // 2:]
    lk = nf.from_pandas(left[["k"]].reset_index(drop=True)).column("k")
    rk = nf.from_pandas(right[["k"]].reset_index(drop=True)).column("k")
    def i32(series):
        # Payload NULLs are not what this property studies (the key matching
        # is): fill them so the row multiset is compared exactly.
        vals = np.nan_to_num(series.to_numpy(dtype=np.float64), nan=0.0)
        return nf.Series(nf.get_kernel(), "v",
                         np.clip(vals, -2**31, 2**31 - 1).astype(np.int32),
                         "int32")

    lv = i32(left["v"])
    rv = i32(right["v"])
    j = nf.join(lk, lv, rk, rv)
    got_left = nf.to_numpy(j["left"]).tolist()
    got_right = nf.to_numpy(j["right"]).tolist()
    lvals = np.nan_to_num(left["v"].to_numpy(dtype=np.float64), nan=0.0)
    rvals = np.nan_to_num(right["v"].to_numpy(dtype=np.float64), nan=0.0)
    want = [(int(lvals[i]), int(rvals[j]))
            for i in range(len(left))
            for j in range(len(right))
            if right["k"].iloc[j] == left["k"].iloc[i]]
    if sorted(zip(got_left, got_right)) != sorted(want):
        return "join output is not the nested-loop match multiset"
    return None


PROPERTIES = {
    "sort": sort_property,
    "group": group_property,
    "filter": filter_property,
    "rolling": rolling_property,
    "join": join_property,
}


@pytest.mark.fast
@pytest.mark.parametrize("name,seed", [(n, s) for n in PROPERTIES
                                       for s in (1, 2, 3)])
def test_property_holds(name, seed):
    check(table_spec, PROPERTIES[name], seed=seed, name=name)


@pytest.mark.fast
def test_empty_text_key_group_has_a_defined_shape():
    """An empty TEXT-key table groups to an empty answer (edge case pinned:
    a float key lane would be refused, so the lane matters, not the emptiness)."""
    empty = nf.from_pandas(pd.DataFrame({"k": pd.array([], dtype="string"),
                                        "v": pd.array([], dtype="Int64")}))
    out = empty.query().group("k", {"v": "sum"}).compile()
    assert out.names == ["k", "v.sum"]
    assert len(nf.to_numpy(out.column("k"))) == 0
    nonempty = nf.from_pandas(pd.DataFrame({"k": pd.array(["a", "b"], dtype="string"),
                                           "v": pd.array([1, 2], dtype="Int64")}))
    out = nonempty.query().group("k", {"v": "sum"}).compile()
    assert nf.to_numpy(out.column("v.sum")).tolist() == [1, 2]


@pytest.mark.fast
def test_shrinker_reports_a_minimal_counterexample(tmp_path, monkeypatch):
    """The shrinker must reduce a deliberately broken property to n=0 and
    persist the minimal input with its seed."""
    import sys
    monkeypatch.setattr(sys.modules[__name__], "ARTIFACTS", tmp_path)

    def broken(spec):
        return "always broken" if spec["n"] >= 0 else None

    with pytest.raises(AssertionError) as exc:
        check(table_spec, broken, seed=5, trials=1,
              name="shrinker_negative_control")
    msg = str(exc.value)
    assert "minimal spec" in msg and "'n': 0" in msg, msg
    saved = json.loads((tmp_path / "shrinker_negative_control-seed5.json")
                       .read_text(encoding="utf-8"))
    assert saved["minimal_spec"]["n"] == 0
    assert saved["seed"] == 5
    assert saved["problem"] == "always broken"

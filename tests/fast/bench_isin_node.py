# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""S12 isin benchmark: the dictionary-LUT node vs the old OR composition.

Matrix (S12_ISIN_CONTRACT.md §4): N rows {1e3, 1e5, 1e7} x D dictionary
{10, 1e3, 1e6} x K needles {1, 2, 8, 64, 1024} x hit ratio H {0, .5, 1}.

Method (stated, seed 42):
- synthetic dictionary `v0..v{D-1}`, needles = the first K dictionary
  values (`K_eff = min(K, D)`; K > D is impossible), codes drawn by
  `np.random.default_rng(42)` with H of the rows in needle ranks and the
  rest outside; a fixed 5% of rows are NULL so the validity gate is
  measured. When K_eff == D every code hits by construction (effective H 1).
- Node path: the public `q.c('t').isin(needles)` chain. `bind_ms` is the
  chain build without execution, `node_ms` the full `compile()`.
- Stage split: the LUT build timed directly (exactly what the driver does),
  the gather and the gate timed around the driver's own `_native_gather` /
  `_native_mask_and` references on the same fixture.
- Composition: the HEAD `4c21315` recipe re-run in this process (one
  `dict_equal_lut` per needle OR-ed, `codes_lut_mask`, `ir_series` +
  `cpu_execute`), including the same `t.query()` setup as the node path.
  Skipped above a K*D budget because it is O(K*D).
- Rank resolution (S12 owner decision 2026-12-16): the adaptive policy keeps
  the O(D) map below the threshold and a sorted index + K bisects above it.
  The sweep section measures the REAL stages on the same DictionaryBody the
  facade sees: materialize (to_list), map, sorted build, K bisects, cold and
  warm. Both algorithms pay materialize, so it is reported apart.
- Median of 5 runs; memory is the RSS delta (informational). K=1 also
  measures the `str_eq` text node, capped at N <= 1e5 because it decodes
  every value per run (the TS bench records the 1e7 point).

Run: PYTHONPATH=<repo>/src;<app-builder> python tests/fast/bench_isin_node.py
"""
import json
import time
from pathlib import Path

import numpy as np

SEED = 42
ROUNDS = 5
#: Skip the O(K*D) composition above this many element comparisons.
COMP_BUDGET = 5e7
#: Skip the O(K*N) composition above this many mask rows (K bool masks of N
#: bytes each plus intermediates; the TS runtime runs out of wasm memory).
COMP_ROW_BUDGET = 2e8
NULL_RATE = 0.05

NS = (1_000, 100_000, 10_000_000)
DS = (10, 1_000, 1_000_000)
KS = (1, 2, 8, 64, 1024)
HS = (0.0, 0.5, 1.0)
#: Threshold-sweep dictionary sizes: the matrix D grid is too coarse to place
#: the map/sorted crossover, so the sweep spans it geometrically.
SWEEP_DS = (10, 30, 100, 300, 1_000, 3_000, 10_000, 30_000, 100_000,
            300_000, 1_000_000)


def _rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / (1024 * 1024)
    except Exception:  # noqa: BLE001 - memory is informational
        return 0.0


def _median(fn):
    vals = []
    for _ in range(ROUNDS):
        t0 = time.perf_counter()
        fn()
        vals.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(vals))


def _fixture(rng, n, d, k, h):
    """(dictionary, needles, codes int32, validity bool|None, effective H)."""
    dictionary = [f"v{i}" for i in range(d)]
    k_eff = min(k, d)
    needles = dictionary[:k_eff]
    hit = np.arange(k_eff)
    miss = np.arange(k_eff, d)
    want_hit = rng.random(n) < h
    if miss.size == 0:
        codes = rng.choice(hit, n).astype(np.int32)
        eff_h = 1.0
    else:
        codes = np.where(
            want_hit, rng.choice(hit, n), rng.choice(miss, n)).astype(np.int32)
        eff_h = float(np.mean(want_hit))
    validity = rng.random(n) >= NULL_RATE
    if bool(validity.all()):
        validity = None
    return dictionary, needles, codes, validity, eff_h


def _body(dictionary):
    """[str]*D -> DictionaryBody, the carrier dictionary_encode produces."""
    from Storage.Dictionary._lib.dictionary import DictionaryBody
    raw = [v.encode("utf-8") for v in dictionary]
    data = b"".join(raw)
    offs = np.zeros(len(dictionary) + 1, np.int32)
    offs[1:] = np.cumsum([len(b) for b in raw]).astype(np.int32)
    return DictionaryBody(data, offs)


def _series(nf, kernel, body, codes, validity):
    # The sidecar is a REAL native body, exactly what dictionary_encode hands
    # the facade in production: the rank stage then pays to_list(), which the
    # old list-carrier bench did not (its list copy was ~20x cheaper).
    return nf.Series(kernel, "t", np.asarray(codes, np.int32), "text",
                     validity=None if validity is None else np.asarray(validity),
                     sidecar={"values": body})


def _old_composition(a, codes, validity, needles, sidecar):
    """The HEAD 4c21315 `_bind_isin` recipe, same process, same fixture."""
    lut = None
    for needle in needles:
        one = np.asarray(a["dict_equal_lut"](sidecar, needle), dtype=bool)
        lut = one if lut is None else np.logical_or(lut, one)
    mask = np.ascontiguousarray(np.asarray(
        a["codes_lut_mask"](
            [codes], [lut],
            [None if validity is None else np.asarray(validity, dtype=bool)]),
        dtype=bool))
    node = a["ir_series"](
        "o", mask, "bool",
        None if validity is None
        else np.ascontiguousarray(np.asarray(validity, dtype=bool)))
    a["cpu_execute"](a["compile"]([node])["nodes"])


_RANK_CACHE = {}
_SORT_CACHE = {}


def _map_resolve(values, needles):
    """The O(D) map lane: build {value: rank}, resolve K needles."""
    rank = {}
    for i, v in enumerate(values):
        if v in rank:
            raise ValueError(v)
        rank[v] = i
    return sorted({rank[n] for n in needles if n in rank})


def _rank_stages(g, sidecar, needles):
    """The REAL bind-time rank stage, split into comparable pieces.

    Every number is measured on the same carrier the facade sees:
    - `materialize` is the D-scale read of the carrier (to_list() for a
      native body, a pointer copy for a list). BOTH algorithms pay it, so it
      is reported separately and never folded into one of them.
    - `map` is the O(D) map lane on the materialized values (status quo).
    - `build` is the sorted-index build (sort + duplicate pass), `bisect` the
      K needle searches.
    - `cold` is the first real `_resolve_needle_ranks` call (index built),
      `warm` the median of the next 5 (index reused when cached).
    """
    resolve = g["_resolve_needle_ranks"]
    threshold = g["_RANK_SORTED_MIN"]
    body = hasattr(sidecar, "offsets")
    materialize = (lambda: sidecar.to_list()) if body else (
        lambda: list(sidecar))
    values = materialize()
    d = len(values)
    mat_ms = _median(materialize)
    map_ms = _median(lambda: _map_resolve(values, needles))
    build_ms = _median(lambda: g["_build_rank_index"](values))
    ordered, order = g["_build_rank_index"](values)
    index = g["_RankIndex"](None, d, ordered, order)
    bis_ms = _median(lambda: g["_bisect_ranks"](index, needles))
    t0 = time.perf_counter()
    resolve("t", sidecar, needles)
    cold_ms = (time.perf_counter() - t0) * 1000.0
    warm_ms = _median(lambda: resolve("t", sidecar, needles))
    return {
        "rank_path": "map" if d < threshold else "sorted",
        "rank_materialize_ms": round(mat_ms, 3),
        "rank_map_ms": round(map_ms, 3),
        "rank_build_ms": round(build_ms, 3),
        "rank_bisect_ms": round(bis_ms, 4),
        "rank_cold_ms": round(cold_ms, 3),
        "rank_warm_ms": round(warm_ms, 4),
    }


def _lut(d, ranks):
    lut = np.zeros(d, dtype=np.uint8)
    lut[list(ranks)] = 1
    return lut


def _node_stages(a, codes, validity, d, ranks):
    """LUT build / gather / gate, each isolated on the same fixture."""
    g = a["cpu_execute"].__globals__["_cpu_execute_impl"].__globals__
    real_gather, real_mask = g["_native_gather"], g["_native_mask_and"]
    valid = None if validity is None else np.asarray(validity, bool)
    codes_safe = (codes if valid is None
                  else g["_native_zero_invalid"](codes, valid))
    lut = _lut(d, ranks)
    lut_ms = _median(lambda: _lut(d, ranks))
    gather_ms = _median(lambda: real_gather(lut, codes_safe))
    gate_ms = 0.0
    if valid is not None:
        data = real_gather(lut, codes_safe)[0].view(np.bool_)
        gate_ms = _median(lambda: real_mask(data, valid))
    return lut_ms, gather_ms, gate_ms


def _rank_sweep(g):
    """Threshold sweep on the real carrier: D x K x dictionary order.

    Prints one JSON row per (D, K, order): the comparable stages of the
    adaptive policy (materialize / map / build / bisect / cold / warm) on the
    SAME DictionaryBody the facade sees. `order` "lex" is the engine's normal
    sorted dictionary, "v" a maximally unsorted one.
    """
    rows = []
    for order_name, mk in (("lex", lambda i: f"v{i:07d}"),
                          ("v", lambda i: f"v{i}")):
        for d in SWEEP_DS:
            dictionary = [mk(i) for i in range(d)]
            for k in KS:
                if k > d:
                    continue
                needles = dictionary[:k]
                # Fresh body per row: a shared one would hit the rank cache
                # after the first K and report a warm number as "cold".
                st = _rank_stages(g, _body(dictionary), needles)
                row = {"sweep_d": d, "sweep_k": k, "sweep_order": order_name,
                       **st}
                rows.append(row)
                print(json.dumps(row), flush=True)
    return rows


def main():
    import numfast as nf
    kernel = nf.get_kernel()
    a = kernel.alias
    app = nf.app()
    q = app.c
    rng = np.random.default_rng(SEED)
    rows = []
    _probe = nf.Table(kernel, {"t": _series(
        nf, kernel, _body(["a"]), np.array([0], np.int32), None)})
    g = type(_probe.query()).__init__.__globals__
    sweep_rows = _rank_sweep(g)
    for n in NS:
        for d in DS:
            for k in KS:
                if k > d:
                    continue  # impossible: no K distinct needles above D
                for h in HS:
                    dictionary, needles, codes, validity, eff_h = _fixture(
                        rng, n, d, k, h)
                    body = _body(dictionary)
                    t = nf.Table(kernel, {"t": _series(
                        nf, kernel, body, codes, validity)})
                    t0 = time.perf_counter()
                    t.query().derive("m", q("t").isin(needles))
                    bind_cold_ms = (time.perf_counter() - t0) * 1000.0
                    bind_ms = _median(
                        lambda: t.query().derive("m", q("t").isin(needles)))
                    rss0 = _rss_mb()
                    node_ms = _median(
                        lambda: t.query().derive(
                            "m", q("t").isin(needles)).compile())
                    rss1 = _rss_mb()
                    rank = {v: i for i, v in enumerate(dictionary)}
                    ranks = sorted({rank[v] for v in needles})
                    # A separate body: the rank stages must measure their own
                    # cold build instead of the warm index the binds above left.
                    rank_st = _rank_stages(g, _body(dictionary), needles)
                    lut_ms, gather_ms, gate_ms = _node_stages(
                        a, codes, validity, d, ranks)
                    comp_ms = None
                    if k * d <= COMP_BUDGET and k * n <= COMP_ROW_BUDGET:
                        def comp_once():
                            t.query()
                            _old_composition(
                                a, codes, validity, needles, dictionary)
                        comp_ms = _median(comp_once)
                    str_eq_ms = None
                    if k == 1 and n <= 100_000:
                        # Above 1e5 the text node decodes every value per run
                        # (minutes at 1e7); the TS bench records that point.
                        str_eq_ms = _median(lambda: t.query().derive(
                            "e", q("t").str_eq(needles[0])).compile())
                    row = {
                        "n": n, "d": d, "k": k, "h": h, "eff_h": round(eff_h, 3),
                        "bind_cold_ms": round(bind_cold_ms, 3),
                        "bind_ms": round(bind_ms, 3),
                        **rank_st,
                        "lut_ms": round(lut_ms, 4),
                        "gather_ms": round(gather_ms, 3),
                        "gate_ms": round(gate_ms, 3),
                        "node_ms": round(node_ms, 3),
                        "comp_ms": None if comp_ms is None else round(comp_ms, 3),
                        "speedup": None if comp_ms is None else round(
                            comp_ms / node_ms, 2),
                        "str_eq_ms": None if str_eq_ms is None else round(
                            str_eq_ms, 3),
                        "node_vs_str_eq": None if str_eq_ms is None else round(
                            node_ms / str_eq_ms, 2),
                        "rss_mb": round(rss1 - rss0, 1),
                    }
                    rows.append(row)
                    print(json.dumps(row), flush=True)
    out = Path(__file__).resolve().parent / "isin_bench_results.json"
    out.write_text(json.dumps({"matrix": rows, "rank_sweep": sweep_rows},
                              indent=1) + "\n", encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()

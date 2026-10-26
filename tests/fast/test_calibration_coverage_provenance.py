# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""The calibration profile covers every GPU op, and says what it is tied to.

THE DEFECT THIS FILE EXISTS FOR. The shipped calibration profile was the
planner's measured cost table, and it covered ten of the fifteen GPU
operations. The five it left out were `series`, `map`, `cumsum`, `shift`
and `groupby_multi`. A graph using one of them was refused by the
coverage gate with the reason "calibrated routing has no measured cost
for op:<name>" -- and that refusal was the SAME on every machine, GPU or
not, because the profile had nothing to say about those operations. A
machine with an RTX 2060 never reached the GPU for `map`.

And the profile itself said nothing about WHERE it came from: no commit,
no binary hash, no result digest. A cost table that cannot be tied to a
build is not evidence.

WHAT IS ASSERTED HERE.

  * every operation the engine can route to the GPU is either MEASURED
    (the profile carries a fit for it) or REFUSED with a reason;
  * `backend='auto'` no longer refuses the four operations it now
    measures -- the decision is made from measured numbers, and the
    numbers are visible in the selection;
  * the profile carries its commit, the sha256 of the GPU backend binary
    that produced it, the machine it describes, and a result digest that
    can be recomputed from the file itself;
  * every operation that is NOT on the GPU has a published reason.

THE DISCRIMINATING TEST is `test_auto_is_decided_by_measured_cost_not_by_a_coverage_refusal`:
against the old profile it fails (the coverage gate refuses, and there
are no measured numbers to compare); against this one it passes.
"""

import hashlib
import json
import tomllib
from pathlib import Path

import numpy as np
import pytest

FORK = Path(__file__).resolve().parents[2]
PROFILE = FORK / "calibration.toml"

#: The five operations the profile used to leave uncovered.
GAP_OPS = ("series", "map", "cumsum", "shift", "groupby_multi")

#: The four of them that ARE operations, and are therefore measured.
MEASURED_NOW = ("map", "cumsum", "shift", "groupby_multi")

#: Rows for the routing checks. Big enough that the measured comparison
#: is not a tie, small enough to be instant.
N = 100_000


@pytest.fixture(scope="module")
def profile():
    """The shipped profile, read with a STANDARD TOML parser.

    Read with `tomllib`, not with a lenient reader, because the result
    digest is defined over exactly this reading: the file has to be
    readable by a parser anyone can name. A file that does not parse
    yields an empty dict here, so the tests below fail on the missing
    tables rather than erroring in setup; the parse itself is asserted
    by `test_the_shipped_profile_is_valid_toml`.
    """
    text = PROFILE.read_text(encoding="utf-8")
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return {}


@pytest.mark.fast
def test_the_shipped_profile_is_valid_toml():
    """The profile is a TOML file, and a standard parser reads it.

    The result digest is taken over exactly this reading, so a file that
    only a lenient reader can parse is a file whose digest nobody else
    can reproduce.
    """
    tomllib.loads(PROFILE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def alias():
    import numfast as nf
    return nf.get_kernel().alias


@pytest.fixture(scope="module")
def routing(alias):
    """The Planner's own verdict on which profile may route HERE."""
    return alias["calibrate_info"]()["routing"]


def _needs_profile(routing):
    """Skip with an accurate reason when the shipped profile is not ours."""
    if routing.get("routing"):
        return None
    return ("SKIP (accurate): the shipped profile does not drive routing on "
            "this machine -- " + str(routing.get("reason", "unknown")))


def _jobs(alias):
    """op -> (jobs, out) for the four operations the profile now measures."""
    v = (np.arange(N) % 100).astype(np.int32)
    k = (np.arange(N) % 100).astype(np.int32)
    return {
        "map": ([alias["ir_series"]("v", v),
                 alias["ir_map"]("m", "v", "add", 1)], "m"),
        "cumsum": ([alias["ir_series"]("v", v),
                    alias["ir_cumsum"]("c", "v")], "c"),
        "shift": ([alias["ir_series"]("v", v),
                   alias["ir_shift"]("s", "v", 1)], "s"),
        "groupby_multi": ([alias["ir_series"]("v", v),
                           alias["ir_series"]("k", k),
                           alias["ir_groupby_multi"]("g", "v", "k",
                                                    ("sum",))], "g"),
    }


# =============================================================================
# 1. The profile covers every operation the engine can route to the GPU
# =============================================================================

@pytest.mark.fast
def test_every_gpu_capable_op_is_measured_or_refused_with_a_reason(profile,
                                                                   alias):
    """The coverage invariant, stated over the ENGINE's own op list.

    The set is the live `gpu_capability` record, not a list written down
    here: an op the engine adds must be measured or refused, and an op
    the engine drops must not linger in the profile as a claim.
    """
    gpu_ops = sorted(alias["gpu_capability"]()["ops"])
    cost = profile.get("cost", {})
    refusals = profile.get("refusals", {})
    for op in gpu_ops:
        measured = (f"{op}_gpu_a" in cost and f"{op}_cpu_a" in cost)
        if not measured and op == "groupby":
            measured = any(k.startswith("groupby_M") and k.endswith("_gpu_a")
                           for k in cost)
        assert measured or refusals.get(op), (
            "the engine can route '%s' to the GPU, but the profile neither "
            "measures it nor says why it cannot: measured=%s, refusal=%r"
            % (op, measured, refusals.get(op)))


@pytest.mark.fast
def test_the_four_previously_uncovered_operations_are_measured(profile):
    """The cell that was empty is now filled by a measurement.

    FAILS BEFORE: the profile had no `map`/`cumsum`/`shift`/
    `groupby_multi` fit at all, which is exactly why the coverage gate
    refused them.
    """
    cost = profile.get("cost", {})
    metrics = profile.get("metrics", {})
    for op in MEASURED_NOW:
        for key in ("%s_cpu_a", "%s_cpu_b", "%s_gpu_a", "%s_gpu_b",
                    "%s_gpu_compile_ms", "%s_cpu_compile_ms"):
            assert key % op in cost, (op, key)
        # goodness of fit, per the harness's own convention
        for key in ("%s_cpu_r2", "%s_gpu_r2"):
            assert key % op in metrics, (op, key)
            assert 0.0 <= metrics[key % op] <= 1.0, (op, key, metrics[key % op])


@pytest.mark.fast
def test_series_is_refused_with_a_reason_not_measured(profile):
    """`series` is the graph's input node, not an operation.

    The cost model scores it structurally (0.000/0.000) and the coverage
    gate skips it by design, so there is no series kernel to time: a
    measured series cost would double-count the transfer that already
    rides inside every measured op fit. It is a refusal, and it says so.
    """
    cost = profile.get("cost", {})
    refusals = profile.get("refusals", {})
    assert "series_cpu_a" not in cost and "series_gpu_a" not in cost
    reason = refusals.get("series")
    assert reason, "series must carry a documented refusal, not a silence"
    assert "not an operation" in reason, reason


# =============================================================================
# 2. `auto` is decided by measured cost, not by a coverage refusal
# =============================================================================

@pytest.mark.fast
def test_auto_is_decided_by_measured_cost_not_by_a_coverage_refusal(alias,
                                                                   routing):
    """THE DISCRIMINATING TEST.

    FAILS BEFORE THE FIX: for `map`, `cumsum`, `shift` and
    `groupby_multi` the coverage gate answered "calibrated routing has no
    measured cost for op:<name>", the selection carried no numbers at
    all, and the outcome was the same on every machine.

    Now: the coverage gate is open for these four, the selection carries
    the measured CPU and GPU host costs, and the chosen backend IS the
    comparison of those two numbers. The outcome therefore follows the
    machine the profile was measured on -- and a machine with a
    different profile decides differently.
    """
    skip = _needs_profile(routing)
    if skip:
        pytest.skip(skip)
    for op, (jobs, _out) in _jobs(alias).items():
        sel = alias["select_backend"](alias["compile"](jobs), N)
        assert sel["gpu_eligible"] is True, (op, sel)
        cov = sel.get("coverage") or {}
        assert cov.get("ok") is True, (op, sel)
        assert "no measured cost" not in sel["reason"], (op, sel["reason"])
        est = sel.get("cost_estimate") or {}
        assert est.get("cpu") is not None, (op, sel)
        assert est.get("gpu") is not None, (op, sel)
        expected = "gpu" if est["gpu"] < est["cpu"] else "cpu"
        assert sel["backend"] == expected, (op, sel)
        # and the reason says which comparison was made
        assert "cpu=" in sel["reason"], (op, sel["reason"])


@pytest.mark.fast
def test_auto_reaches_the_gpu_where_the_measured_cost_says_so(alias,
                                                              routing):
    """The decision is live, not a blanket CPU default.

    NOT DISCRIMINATING between the old and the new profile: `rng_fill_i32`
    was measured before this change too. It is here because it is the
    proof that a MEASURED profile actually moves `auto` onto the GPU --
    measured on this machine at n=100000: cpu 6.30ms vs gpu_host 3.00ms.
    """
    skip = _needs_profile(routing)
    if skip:
        pytest.skip(skip)
    jobs = [alias["ir_rng_fill_i32"]("r", N, 42, 0, 0, 0, 100)]
    graph = alias["compile"](jobs)
    sel = alias["select_backend"](graph, N)
    assert sel["backend"] == "gpu", sel
    res = alias["evaluate"](alias["compile"](jobs), "auto", N)
    assert res["execution_info"]["requested"] == "auto", res["execution_info"]
    assert res["execution_info"]["actual"] == "gpu", res["execution_info"]


@pytest.mark.fast
def test_the_gpu_really_executes_the_four_newly_measured_operations(alias):
    """The GPU path exists and is exact, for the four operations the
    profile now measures.

    Needs working HARDWARE. The probe is the driver's own acquisition
    call; once it passes, the assertions run unguarded, so a real GPU
    defect fails instead of hiding behind a skip.
    """
    try:
        import wgpu
        wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    except Exception as exc:                      # pragma: no cover
        pytest.skip("SKIP (accurate): this box has no usable GPU adapter -- "
                    "%s: %s" % (type(exc).__name__, exc))
    for op, (jobs, out) in _jobs(alias).items():
        graph = alias["compile"](jobs)
        cpu = alias["cpu_execute"](graph["nodes"])[out]
        gpu = alias["gpu_execute"](graph["nodes"])[out]
        if isinstance(cpu, dict):
            assert cpu == gpu, op
        else:
            assert np.array_equal(np.asarray(cpu), np.asarray(gpu)), op


# =============================================================================
# 3. The profile is tied to a build
# =============================================================================

@pytest.mark.fast
def test_the_profile_carries_its_commit_binary_and_digest(profile):
    """The four requisites, on the file itself.

    A cost table that cannot be tied to a build is not evidence: this
    asserts the commit, the sha256 of the GPU backend binary, the
    machine, and the result digest are all present and well formed.
    """
    prov = profile.get("provenance")
    assert prov, "the profile carries no [provenance]: its numbers are not " \
                 "tied to any build"
    commit = prov.get("commit", "")
    assert len(commit) == 40 and all(c in "0123456789abcdef"
                                      for c in commit), commit
    sha = prov.get("binary_sha256", "")
    assert len(sha) == 64 and all(c in "0123456789abcdef"
                                   for c in sha), sha
    assert prov.get("binary", "").endswith(".dll"), prov.get("binary")
    digest = prov.get("result_digest", "")
    assert len(digest) == 64 and all(c in "0123456789abcdef"
                                     for c in digest), digest
    for key in ("env_cpu", "env_platform", "env_python", "env_gpu_device",
                "env_gpu_backend", "env_wgpu", "env_gpu_driver"):
        assert prov.get(key), key
    assert prov["env_gpu_device"], prov
    # the profile describes the machine it was measured on
    assert prov["env_gpu_device"] == profile["hardware"]["gpu_device"], prov
    assert prov["env_gpu_backend"] == profile["hardware"]["gpu_backend"], prov
    assert prov["env_python"] == profile["hardware"]["python"], prov


@pytest.mark.fast
def test_the_result_digest_is_recomputable_from_the_file(profile):
    """The digest is over the file's own tables, so anyone can check it.

    Recompute it from the shipped bytes with the standard TOML reader
    and the recorded algorithm; it must be the recorded value. A digest
    that cannot be recomputed is a claim, not a digest.
    """
    prov = profile["provenance"]
    covers = prov["result_digest_covers"].split(",")
    payload = {t: profile[t] for t in covers}
    again = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"),
                   default=str).encode("utf-8")).hexdigest()
    assert again == prov["result_digest"], (again, prov["result_digest"])


@pytest.mark.fast
def test_the_recorded_binary_hash_is_the_binary_that_is_installed(profile):
    """The sha256 in the profile is the sha256 of the file on this machine.

    Re-hashed here, not read from the profile. If the GPU backend is
    replaced, the profile describes a build that no longer exists and
    this fails -- which is the point: a stale profile must not look
    current.
    """
    prov = profile["provenance"]
    try:
        import wgpu
        root = Path(wgpu.__file__).resolve().parent
    except Exception:                              # pragma: no cover
        pytest.skip("SKIP (accurate): wgpu is not importable here")
    dll = root / "resources" / prov.get("binary", "wgpu_native-release.dll")
    if not dll.is_file():
        found = list(root.rglob("wgpu_native-release.dll"))
        if not found:
            pytest.skip("SKIP (accurate): the wgpu native binary is not "
                        "shipped in this installation")
        dll = found[0]
    h = hashlib.sha256()
    with open(dll, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    assert h.hexdigest() == prov["binary_sha256"], (
        "the GPU backend binary on this machine is not the one the profile "
        "was measured with: recalibrate")


# =============================================================================
# 4. Every operation that is NOT on the GPU says why
# =============================================================================

@pytest.mark.fast
def test_every_cpu_only_operation_has_a_published_reason(profile, alias):
    """The twelve that had no reason at all now have one each.

    The engine names eighteen operations that execute on the CPU. Six of
    them carried a reason in the driver's own refusal; twelve did not --
    they reached the driver's generic CPU-only branch, which names no
    cause. The profile now publishes a reason for every one of them, in
    the driver's style: one line, naming the cause.
    """
    cpu_only = alias["gpu_capability"]()  # keep the alias alive
    import numfast as nf
    ops = nf.app().capabilities()["cpu_only_ops"]
    refusals = profile.get("refusals", {})
    assert len(ops) == 18, ops
    for op in ops:
        reason = refusals.get(op)
        assert reason, ("the operation '%s' executes on the CPU and the "
                        "profile publishes no reason why" % op)
        assert len(reason) > 20, (op, reason)
    assert cpu_only["ops"], cpu_only


@pytest.mark.fast
def test_an_ineligible_operation_still_refuses_loudly_naming_it(alias):
    """The fix did not soften the hard gates.

    A CPU-only operation asked for on the GPU still raises, naming the
    operation. `auto` still refuses it, and the refusal names the op.
    """
    import numfast as nf
    ops = nf.app().capabilities()["cpu_only_ops"]
    assert "encode_pattern" in ops
    jobs = [alias["ir_series"]("s", [1, 2, 3]),
            alias["ir_encode_pattern"]("e", ["a1", "a2", "a3"], "a")]
    graph = alias["compile"](jobs)
    sel = alias["select_backend"](graph, 3)
    assert sel["gpu_eligible"] is False, sel
    assert "op:encode_pattern" in sel["gpu_blockers"], sel
    with pytest.raises(RuntimeError) as caught:
        alias["evaluate"](graph, "gpu", 3)
    assert "encode_pattern" in str(caught.value), str(caught.value)

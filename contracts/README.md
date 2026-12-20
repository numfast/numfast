# Operation contracts

A contract is an independent description of what an operation must do. It is
written from public API documentation, standards and explicitly approved
requirements - never from the implementation it governs - and it is checked
by tools, not by its author's memory.

This folder transfers the methodology of Anthropic's Rattle project
(https://github.com/anthropics/rattle: contracts as first-class values, a
threat model that names the trusted base, evidence that is never upgraded
for free), not its language or its proof assistant. NumFast is not rewritten
in Rattle, Rattle/AnTT are not runtime dependencies, and nothing here claims
formal verification of the library.

## Two levels, never mixed

| Level | Question | Here |
|---|---|---|
| Verification | does the implementation match the spec? | conformance runners, differential/property/mutation tests |
| Validation | is the spec right for the API's real purpose? | the independent Contract Audit before a contract is accepted |

A spec written, implemented and green-tested by the same agent is not
self-validating. The audit (`audit.py`) executes each contract's positive and
negative examples against the public API and can FAIL - `audit.py
--self-check` weakens a contract and requires the audit to reject it.

## Layout

```
schema.json              JSON Schema every contract validates against
registry.json            generated index (build.py) - never edited
tabular/*.json           sort, group
series/*.json            rolling, shift
numeric/*.json           reduce_sum
build.py                 validate + generate registry.json and docs/CONTRACTS.md
audit.py                 independent audit of the examples (+ --self-check)
audit/audit_result.json   the recorded audit run
MUTATION_RECORD.md       every deliberate break and whether the tests caught it
conformance/
  gen_vectors.py         generate shared vectors from independent oracles
  vectors/families.json  the vectors (pandas/numpy/math.fsum expectations)
  run_python.py          native CPU backend (Python)
  run_wasm.mjs           WASM backend (Node, @numfast/core)
  merge_status.py        results_*.json -> status.json (the measured matrix)
  status.json            generated status matrix
```

## Evidence vocabulary (never upgraded)

| Term | Meaning |
|---|---|
| example / regression | one recorded case, pinned by a test |
| differential | compared against an independently implemented oracle |
| property | an invariant checked over generated inputs, with shrinking |
| fuzz | generated inputs without an oracle, only for crashes/refusals |
| mutation | the implementation is deliberately broken and the tests must catch it |
| exhaustive | every input in a stated finite domain |
| formally proven | a machine-checked proof - **not claimed anywhere in this folder** |

`SUPPORTED` in a status matrix means the shared vectors pass on that
backend. It is not a proof. `NOT_VERIFIED` is never counted as passing.

## Backend statuses

`SUPPORTED` / `PARTIAL` / `UNSUPPORTED` / `NOT_VERIFIED` per contract and
backend. `PARTIAL` always names its limits; an unsupported operation is
refused explicitly - never silently served by another backend.

## Running it

```bash
# contracts + registry (needs jsonschema)
python contracts/build.py
# independent audit of the examples
python contracts/audit.py && python contracts/audit.py --self-check
# shared vectors from independent oracles
python contracts/conformance/gen_vectors.py
# per-backend conformance (PYTHONPATH: src;app-builder)
python contracts/conformance/run_python.py
node contracts/conformance/run_wasm.mjs
# fold into the measured matrix
python contracts/conformance/merge_status.py
```

The fast test suite runs the same checks:
`tests/fast/test_contract_conformance.py`,
`tests/fast/test_test_strength.py`, `tests/fast/test_properties.py`,
`tests/fast/test_interaction_matrix.py`, `tests/fast/test_exec_plan.py`.

## Writing a contract

1. Name the independent source. If none exists, `source.kind` is
   `project_internal` and the contract says so - never an "externally
   confirmed standard".
2. State types, shape, layout, preconditions, postconditions, NULL rules,
   dtype/overflow rules, order/stability, numeric precision, ownership.
3. Give at least one positive and one negative example that actually run.
4. List ambiguities, assumptions and exclusions. An empty list is a claim.
5. Describe each backend honestly: limits, or `NOT_VERIFIED` with a reason.
6. Validate (`build.py`), audit (`audit.py`), and only then accept.

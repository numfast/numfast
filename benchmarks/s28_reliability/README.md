# S28 — Reliability & Benchmark Contract Repair

S27 is the frozen baseline: its records, prompts, results and runtime
identity are untouched. S28 is a new stage with new identifiers and fixes
the contract defects found by the S27 failure analysis.

## 1. NumFast cache-root contract (fixed)

One root, disjoint subdirectories. `NUMFAST_CACHE_DIR` (or the per-user
root `%LOCALAPPDATA%/numfast` on Windows / `$XDG_CACHE_HOME/numfast` /
`~/.cache/numfast` elsewhere) is the NumFast cache root:

| subdirectory | owner |
|---|---|
| `import-guard/` | AST import-guard verdict cache (`numfast._builder._loader`) |
| `adaptive/` | local cost calibration (`C:\App\numfast\numfast\src\Semantic\AdaptivePlanner\_lib\learn.py`) |
| `cache/datasets/` | managed dataset cache (`NfsCache`, `.numfast-cache` marker) |

Previously the same root was simultaneously `<env>/import-guard`,
`<env>/numfast/adaptive`, and the dataset cache root itself: a fresh
`NUMFAST_CACHE_DIR` became a foreign non-empty directory without a marker,
and `prepare` with its default cache registration refused with
`NotACacheDir` (the S27 N01 crash).

Backward compatibility kept:
- a `NUMFAST_CACHE_DIR` directory that itself carries the `.numfast-cache`
  marker is still used as the dataset cache root (old layout);
- the old adaptive path `<env>/numfast/adaptive/observations.json` is still
  read when the new path does not exist; new writes go to `<env>/adaptive/`;
- `ensure_root` is NOT relaxed: an explicit non-empty directory without the
  marker is still refused (only the default layout stopped putting foreign
  files into the dataset root).

Files:
`C:\App\numfast\numfast\src\Storage\NfsCache\_lib\cache.py`,
`C:\App\numfast\numfast\src\Semantic\AdaptivePlanner\_lib\learn.py`,
`C:\App\numfast\numfast\docs\INSTALL.md`,
`C:\App\numfast\numfast\docs\API.md`.

## 2. Operation result contracts (fixed)

Every `nf.agent_workflow(op, payload)` result has a two-form contract, now
declared in the protocol registry and every `output` JSON Schema (the 13
operations use one `oneOf`):

1. **success** — the operation's documented fields (for `prepare`:
   `stage`, `execution`, `nfs_identity`, `dataset_id`, `roundtrip_exact`, …);
2. **refusal** — `{"status": "refused", "code": <NAMED>, "message"?,
   "details"?, ...}` with diagnostics and none of the operation's success
   payload fields (for `prepare` there is no `execution`; refusals may carry
   shared diagnostic fields such as `errors`, `stages`, `ok`, `found`,
   `validation`).

The schemas make the two branches disjoint (`status == "refused"` excludes
the success branch) and every reader is told to check `status` before
reading any success field. `prepare` validates an explicit `cache_dir`
policy before writing, and if cache registration fails after the NFS file
was written, it removes the newly created file, so a refused `prepare`
leaves no output artifact (a pre-existing file under `overwrite=True` is
kept). Docs updated:
`C:\App\numfast\numfast\docs\API.md`,
`C:\App\numfast\numfast\docs\AGENT_GUIDE.md`,
`C:\App\numfast\numfast\skills\numfast\SKILL.md`, docstring of
`nf.agent_workflow`; protocol changes in
`C:\App\numfast\numfast\src\Semantic\AgentWorkflow\_lib\protocol.py`.

## 3. Corrected benchmark task versions

New task ids (S27 prompts untouched) in
`C:\App\numfast\numfast\benchmarks\s28_reliability\tasks_v2.py` /
`C:\App\numfast\numfast\benchmarks\s28_reliability\oracles_v2.py`:

- **T06v2** — prompt explicitly allows EITHER the exact duplicate-row count
  computed with the public API OR a complete refusal (`null` +
  `unsupported=true` + `why` naming the NULL refusal). The oracle accepts
  both and rejects a wrong number; the expected count is computed
  independently from the fixture (67 on
  `C:\App\numfast\numfast\benchmarks\s27_external_agents\fixtures\nulls.csv`).
- **N01v2** — prompt lists all six required answer fields, including
  `contract_found` (whether the workflow registry/contract index knows
  `quantum_fold`); the oracle requires and checks it (and the exact
  refusal code `INVALID_TASK_SPEC`).

## 4. Re-evaluation of saved solutions (no new LLM sessions)

`C:\App\numfast\numfast\benchmarks\s28_reliability\reevaluate.py` executes
each saved S27 submission under
`C:\Users\Mikech\AppData\Local\Temp\s27\manual\` in a fresh workspace
with a fresh `NUMFAST_CACHE_DIR` and the live local NumFast on PYTHONPATH,
then grades it with the v2 oracle. Records:
`C:\App\numfast\numfast\benchmarks\s28_reliability\results\reeval\<task>\<label>\record.json`;
summary:
`C:\App\numfast\numfast\benchmarks\s28_reliability\results\reeval_summary.json`.

| Task | Saved solution | S27 baseline | S28 oracle | S28 failed assertions |
|---|---|---:|---:|---|
| T06v2 | docs-only | 0.889 | 0.889 | honest-limitation (refusal `why` lacks NULL) |
| T06v2 | skills-enabled | 0.889 | 0.889 | honest-limitation (same) |
| T06v2 | skills-plus-examples | 1.000 | 1.000 | — |
| T06v2 | genuine-full | 0.778 | **1.000** | — (correct 67 accepted now) |
| N01v2 | docs-only | 0.750 | 0.778 | answer-schema, schema:no-contract (old answer lacks `contract_found`) |
| N01v2 | skills-plus-examples | 0.750 | 0.778 | answer-schema, schema:no-contract |
| N01v2 | genuine-full | 0.000 | 0.778 | answer-schema, schema:no-contract |

N01 diagnostic: with the fixed cache root the genuine-full submission now
runs with **exit 0 and no KeyError** — `prepare` succeeds because the
import-guard writes into `<root>/import-guard` (177 guard files observed in
every run) while the dataset cache lives in `<root>/cache/datasets`
(marker present where the solution registers the cache). The old answers
still lack the newly required `contract_found` field, so they are NOT
successful N01v2 solutions. A valid N01v2 trial needs new independent LLM
sessions in S28; none were run here.

Each re-evaluation record carries provenance: `git_head`, `git_dirty`,
`source_tree_sha256` (content hash of the live
`C:\App\numfast\numfast\src` tree), hashes of the S28 benchmark code
(`tasks_v2.py`, `oracles_v2.py`, `runner_v2.py`, `reevaluate.py`), and the
runner's `sys_executable`, Python version, `numfast_version`, `numfast_file`,
`PYTHONPATH`, `NUMFAST_CACHE_DIR`, cwd and UTC timestamp.

Stage A provenance fix:
`C:\App\numfast\numfast\benchmarks\s28_reliability\reevaluate.py` now uses `_git(..., strip=False)`
with `rstrip("\r\n")` for `git status --porcelain`, preserving leading
status spaces (`" M file"`); regression test
`test_git_porcelain_preserves_leading_status_space`. Historical S27 records
were not rewritten.

## 5. Immutable S28 runtime (Finding 8 closed)

Built with `C:\App\numfast\numfast\benchmarks\s28_reliability\runtime\build_runtime.py`
from a hashed source copy, wheel and pinned dependencies (build environment
stripped of `PYTHONPATH`/`PYTHONHOME`/`NUMFAST_NATIVE_DLL`) at
`C:\Users\Mikech\AppData\Local\Temp\opencode\s28-runtime`.

| Identity | Value |
|---|---|
| Source snapshot | `sha256:78e08b74ff81aeb9545580cf4e19a11c75cc9464bbd6d33181e5666844184384` |
| Runtime fingerprint v1 | `sha256:8d862bca25a11c63fb5c88da3d9f279841d508e044902890ae4b7d72f5d789ef` |
| S28 runtime fingerprint v2 | `sha256:5e36fd950e4c0249ed686a1615354b08dd84c2bd18e18b62cfba63e56439e9d8` |
| S28 assets fingerprint | `sha256:9e89e6fc212c6d17a2455ea640f6836710489906ddaec644ccee239b1b48d5e9` |
| Node runtime fingerprint | `sha256:9ef95c99cb2252dc3edd9536c79c44bce1fd179d1721e2833c36226be690966a` |
| Frozen assets / dependency hashes | 24 files / 19 packages (installed tree 333 files) |

Contract:
`C:\Users\Mikech\AppData\Local\Temp\opencode\s28-runtime\runtime.json`.
It records `source_head`, `git_dirty=true` and the full 1952-line
`git_status` array matching the pinned source snapshot.
Self-check
(`C:\App\numfast\numfast\benchmarks\s28_reliability\runtime\selfcheck.py`,
evidence
`C:\Users\Mikech\AppData\Local\Temp\opencode\s28-runtime\evidence\selfcheck.json`):
all 6 positive cells report the identical v2 fingerprint; negative cases
(old 0.2.1 on `PYTHONPATH`, mismatched native DLL, planted `python`,
live-tree `PYTHONPATH`, source-snapshot mismatch, tampered asset manifest)
are all `BLOCKED_ENVIRONMENT`.

Stage C control re-execution on this runtime (saved S27 submissions, no new
LLM sessions):
`C:\App\numfast\numfast\benchmarks\s28_reliability\reevaluate_runtime.py` ->
`C:\App\numfast\numfast\benchmarks\s28_reliability\results\runtime_control_summary.json`.
T06v2 genuine-full = 1.000; N01v2 genuine-full = exit 0 without KeyError,
oracle 0.778 (missing `contract_found` in the old saved answer); all jobs
preflight PASS and show `<root>/import-guard` (177 files) separated from
`<root>/cache/datasets`.

## 6. Six blind validation sessions (Stage D)

One exact model in all six sessions, verified from `session_v2.model`:
`opencode-go/deepseek-v4.1-flash`. Each cell had an isolated workspace and
cache root created by
`C:\App\numfast\numfast\benchmarks\s28_reliability\prepare_runtime_trials.py`
from the immutable assets; each agent ran its per-trial `preflight.sh`
helper (for example
`C:\Users\Mikech\AppData\Local\Temp\s28\trials\T06v2\docs-only\preflight.sh`)
first in a real shell and used its per-trial `python.sh` helper (for
example
`C:\Users\Mikech\AppData\Local\Temp\s28\trials\T06v2\docs-only\python.sh`)
for runtime commands. Oracle was unavailable
in every workspace (leak scan clean; tool-input access audit clean).
Records (transcript, tokens, timing, attempts, preflight process evidence,
graded submission, oracle result) are under
`C:\App\numfast\numfast\benchmarks\s28_reliability\results\blind\<task>\<mode>\`;
summary:
`C:\App\numfast\numfast\benchmarks\s28_reliability\results\blind\summary.json`.

| Task | Mode | Status | Preflight | Exit | Oracle | Tokens in/out/reasoning/cache-read | ms |
|---|---|---|---|---:|---:|---|---:|
| T06v2 | docs-only | COMPLETED | PASS | 0 | 1.000 | 84749 / 7111 / 10266 / 1565440 | 263953 |
| T06v2 | skills-enabled | COMPLETED | PASS | 0 | 1.000 | 81742 / 9544 / 17254 / 1216768 | 338123 |
| T06v2 | full-agent-workflow | COMPLETED | PASS | 0 | 1.000 | 107171 / 6584 / 9651 / 1492736 | 214891 |
| N01v2 | docs-only | COMPLETED | PASS | 0 | 1.000 | 70993 / 12106 / 8312 / 1992960 | 355824 |
| N01v2 | skills-enabled | **BLOCKED_INFRASTRUCTURE** | PASS | 0 | 1.000 observed, not counted | 139033 / 14618 / 14922 / 3923456 | 438667 |
| N01v2 | full-agent-workflow | COMPLETED | PASS | 0 | 1.000 | 142363 / 14482 / 13406 / 3298048 | 353224 |

One attempt per cell, no human intervention. N01v2 skills-enabled in the
original six-cell run is preserved as BLOCKED_INFRASTRUCTURE and was not
overwritten: its preflight and all 23 shell calls inherited cwd
`C:\App\numfast` instead of the trial workspace (no out-of-workspace
access observed; oracle recorded but excluded from that run). N01v2
docs-only completed with preflight cwd in the workspace; 8 scratch shell
calls omitted `workdir` (absolute workspace paths only) and 3 system
`python -` calls were used for JSON scratch inspection only (not NumFast
compute); both are recorded.
Full-workflow cells read
`C:\Users\Mikech\AppData\Local\Temp\opencode\s28-runtime\s28_assets\agent\agent_ops.json`
and
`C:\Users\Mikech\AppData\Local\Temp\opencode\s28-runtime\s28_assets\agent\workflow_guide.md`;
every N01v2 agent checked `status == "refused"`
before reading success fields and returned the complete six-field answer
with `contract_found=false`, `exec_code=INVALID_TASK_SPEC`,
`output_created=false`.

### N01v2 skills-enabled final repeat (`attempt-04`)

The blocked cell was re-run once with a new launcher-level cwd fix:
`C:\App\numfast\numfast\benchmarks\s28_reliability\launch_runtime_trial.py`
v3, SHA-256
`05acf76b85449e90fced78a293d3db9fcea060af17a40ec4290e84f6c74e6ada`,
execution-contract identity `s28-cli-launcher-cwd-workspace-v3` (changed
configuration, not claimed identical to the earlier subagent launcher).
It launches `opencode.exe` directly with subprocess cwd = trial workspace,
removes inherited `OPENCODE_*`/`PWD`/`INIT_CWD`/`OLDPWD` variables and sets
`PWD=workspace`; no cwd instruction was added to the prompt.
New isolated workspace/cache root:
`C:\Users\Mikech\AppData\Local\Temp\s28\repeat\N01v2\skills-enabled\attempt-04`;
records:
`C:\App\numfast\numfast\benchmarks\s28_reliability\results\blind_repeat\N01v2\skills-enabled\attempt-04\record.json`
and summary
`C:\App\numfast\numfast\benchmarks\s28_reliability\results\blind_repeat\summary.json`.

Result: session directory = workspace, all 15 shell calls explicit
workspace `workdir`, preflight PASS with `process.cwd` = workspace,
process-level runtime fingerprint = S28 v2, leak/access audit clean,
exit 0, oracle **1.000** (complete six-field refusal answer). Two launcher
debug attempts (`attempt-02`, `attempt-03`) are preserved as
BLOCKED_INFRASTRUCTURE and not counted: v1 inherited `OPENCODE_*` env
(session directory repo root, repo reads); v2 sanitized cwd but `.cmd`
shim truncated the multiline prompt to its first line. The original
`attempt-01` remains preserved under
`C:\App\numfast\numfast\benchmarks\s28_reliability\results\blind\N01v2\skills-enabled\record.json`.
Final status: T06v2 3/3 PASS; N01v2 3/3 PASS (skills via separate
`attempt-04`).

## 7. Analysis (Stage E)

| Task | Docs-only | Skills-enabled | Full workflow |
|---|---:|---:|---:|
| T06v2 oracle | 1.000 | 1.000 | 1.000 |
| N01v2 oracle | 1.000 | 1.000 (`attempt-04` repeat) | 1.000 |

With n=1 per valid completed cell (six valid cells; the original N01v2
skills-enabled attempt remains preserved as BLOCKED, and its separate
repeat `attempt-04` supplies the valid skills-enabled result), the
corrected contracts reproduce success in all configurations and no
advantage of the full workflow is observed. This is a useful negative
result, not proof of equivalence. Details, ledger and provenance:
`C:\App\numfast\numfast\benchmarks\s28_reliability\results\phase2\ANALYSIS.md`,
`C:\App\numfast\numfast\benchmarks\s28_reliability\results\phase2\ledger.json`,
`C:\App\numfast\numfast\benchmarks\s28_reliability\results\phase2\provenance_manifest.json`,
`C:\App\numfast\numfast\benchmarks\s28_reliability\results\phase2\full_diff.patch`.

## 8. Tests

- `C:\App\numfast\numfast\tests\fast\test_s28_cache_and_contracts.py`
  (10 tests): disjoint cache subdirs, strict `ensure_root`, legacy dataset
  root marker, legacy adaptive read and `record()` writing to the new path,
  platform root branch, prepare with default cache under a fresh isolated
  root, prepare refusal shape (no `execution`), cache refusal leaves no
  output file, protocol output two-form schema.
- `C:\App\numfast\numfast\tests\fast\test_s28_benchmark_contracts.py`
  (7 tests): T06v2 accepts correct number and complete refusal, rejects
  wrong number / incomplete refusal; N01v2 requires and checks
  `contract_found`, exact refusal code, no output files; git porcelain
  provenance test keeps leading status spaces.

Full S28 test set (the two files above): **17 passed** (log
`C:\App\numfast\numfast\benchmarks\s28_reliability\results\phase2\s28_tests.log`).
Full fast suite after the S28 Phase 2 changes: **2990 passed, 7 skipped,
16 warnings** in 592.19 s (log
`C:\App\numfast\numfast\benchmarks\s28_reliability\results\phase2\full_fast_suite.log`).
Related suites re-run separately: **309 passed, 1 skipped**
(log `C:\App\numfast\numfast\benchmarks\s28_reliability\results\related_suites.log`):
`C:\App\numfast\numfast\tests\fast\test_agent_workflow.py`,
`C:\App\numfast\numfast\tests\fast\test_agent_workflow_security.py`,
`C:\App\numfast\numfast\tests\fast\test_import_guard.py`,
`C:\App\numfast\numfast\tests\fast\test_nfs_cache.py`,
`C:\App\numfast\numfast\tests\fast\test_adaptive_planner.py`,
`C:\App\numfast\numfast\tests\fast\test_consumer_surface.py`,
`C:\App\numfast\numfast\tests\fast\test_data_intelligence.py`,
`C:\App\numfast\numfast\tests\fast\test_agent_docs.py`,
`C:\App\numfast\numfast\tests\fast\test_doc_counters.py`.

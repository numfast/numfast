# S28 Phase 2 — immutable runtime seal and blind validation

Date: 2026-12-24. S27 remains frozen; its records, prompts, results and
runtime identity were not modified. No commit, push or release was made.
All file references below are absolute paths.

## Stage A — provenance `.strip()` fix

`C:\App\numfast\numfast\benchmarks\s28_reliability\reevaluate.py` now
uses `_git(args, strip=False)` -> `rstrip("\r\n")` for
`git status --porcelain`, preserving leading status spaces (for example
`" M file"`). Regression test
`test_git_porcelain_preserves_leading_status_space` in
`C:\App\numfast\numfast\tests\fast\test_s28_benchmark_contracts.py`.
S27 records were not regenerated or rewritten.

## Stage B — immutable S28 runtime

Runtime root:
`C:\Users\Mikech\AppData\Local\Temp\opencode\s28-runtime`

| Item | Value |
|---|---|
| Source snapshot | `sha256:78e08b74ff81aeb9545580cf4e19a11c75cc9464bbd6d33181e5666844184384` |
| Runtime fingerprint v1 | `sha256:8d862bca25a11c63fb5c88da3d9f279841d508e044902890ae4b7d72f5d789ef` |
| S28 runtime fingerprint v2 | `sha256:5e36fd950e4c0249ed686a1615354b08dd84c2bd18e18b62cfba63e56439e9d8` |
| S28 assets fingerprint | `sha256:9e89e6fc212c6d17a2455ea640f6836710489906ddaec644ccee239b1b48d5e9` |
| Node runtime fingerprint | `sha256:9ef95c99cb2252dc3edd9536c79c44bce1fd179d1721e2833c36226be690966a` |
| Frozen S28 assets | 24 files (tasks/oracles/runner, fixtures, docs, skills, examples, workflow materials) |
| Dependency hashes | 19 packages (installed tree 333 files) |
| Interpreter | `C:\Users\Mikech\AppData\Local\Temp\opencode\s28-runtime\venv\Scripts\python.exe` (Python 3.14.6, wheel `numfast-0.3.0-py3-none-win_amd64.whl`) |
| Native DLL | ABI 1, `sha256:498b21191e585d169046942b90de59923bd82fd31e3bc8b42c34f4b8045112eb` |

Contract: `C:\Users\Mikech\AppData\Local\Temp\opencode\s28-runtime\runtime.json`.
It records `source_head`, `git_dirty=true`, and the full 1952-line
`git_status` array (matching the pinned source snapshot).
The runtime was built from a hashed source copy and wheel with
`PYTHONPATH`/`PYTHONHOME`/`NUMFAST_NATIVE_DLL` stripped from the build
environment; no editable install or live-tree `PYTHONPATH` is used.

Self-check evidence:
`C:\Users\Mikech\AppData\Local\Temp\opencode\s28-runtime\evidence\selfcheck.json`.

- Positive: all six cells (T06v2/N01v2 x docs-only/skills-enabled/
  full-agent-workflow) passed preflight with the same v2 fingerprint.
- Negative (all BLOCKED_ENVIRONMENT): old published NumFast 0.2.1 on
  `PYTHONPATH`; mismatched native DLL; planted `python` on `PATH`;
  live checkout on `PYTHONPATH`; source-snapshot mismatch; tampered S28
  asset manifest.
- Preflight runs from real shell contexts and records process PID, cwd,
  argv, shell probe output, installed tree, dependencies and asset hashes.

## Stage C — control re-execution on the immutable runtime

`C:\App\numfast\numfast\benchmarks\s28_reliability\reevaluate_runtime.py`
re-ran the saved S27 submissions on the immutable runtime (not new LLM
trials). Summary:
`C:\App\numfast\numfast\benchmarks\s28_reliability\results\runtime_control_summary.json`.

| Task | Saved submission | S28 oracle | Preflight | Exit | Cache evidence |
|---|---|---:|---|---:|---|
| T06v2 | docs-only | 0.889 | PASS | 0 | import-guard 177 |
| T06v2 | skills-enabled | 0.889 | PASS | 0 | import-guard 177 |
| T06v2 | skills-plus-examples | 1.000 | PASS | 0 | import-guard 177 |
| T06v2 | genuine-full | 1.000 | PASS | 0 | import-guard 177 |
| N01v2 | docs-only | 0.778 | PASS | 0 | import-guard 177, dataset marker true |
| N01v2 | skills-plus-examples | 0.778 | PASS | 0 | import-guard 177 |
| N01v2 | genuine-full | 0.778 | PASS | 0 | import-guard 177 |

N01v2 genuine-full left the KeyError behind (exit 0) and scored 0.778
because the old saved answer lacks `contract_found`.

## Stage D — six blind sessions

Model in all six sessions (verified from `session_v2.model` exactly):
`opencode-go/deepseek-v4.1-flash`. One session per cell, isolated
workspace and cache root, one attempt each, no human intervention.
Workspaces and helpers were prepared by
`C:\App\numfast\numfast\benchmarks\s28_reliability\prepare_runtime_trials.py`;
the per-trial helper scripts (for example
`C:\Users\Mikech\AppData\Local\Temp\s28\trials\T06v2\docs-only\preflight.sh`
and
`C:\Users\Mikech\AppData\Local\Temp\s28\trials\T06v2\docs-only\python.sh`)
froze the exact runtime interpreter, native DLL and per-trial
`NUMFAST_CACHE_DIR`; each agent ran its preflight helper first in a real
shell. Records are under
`C:\App\numfast\numfast\benchmarks\s28_reliability\results\blind\<task>\<mode>\`
(per-cell `record.json`, `transcript.jsonl`, `submission.py`, preflight
evidence copy and grading logs). Summary:
`C:\App\numfast\numfast\benchmarks\s28_reliability\results\blind\summary.json`.

| Task | Mode | Status | Preflight | Exit | Oracle | Tokens in/out/reasoning/cache-read | Elapsed ms | Probes |
|---|---|---|---|---:|---:|---|---:|---|
| T06v2 | docs-only | COMPLETED | PASS | 0 | 1.000 | 84749 / 7111 / 10266 / 1565440 | 263953 | none |
| T06v2 | skills-enabled | COMPLETED | PASS | 0 | 1.000 | 81742 / 9544 / 17254 / 1216768 | 338123 | none |
| T06v2 | full-agent-workflow | COMPLETED | PASS | 0 | 1.000 | 107171 / 6584 / 9651 / 1492736 | 214891 | none |
| N01v2 | docs-only | COMPLETED | PASS | 0 | 1.000 | 70993 / 12106 / 8312 / 1992960 | 355824 | inspect_contract, discover, profile, recommend, plan_ingest, design_schema, prepare, validate x2, execute |
| N01v2 | skills-enabled | **BLOCKED_INFRASTRUCTURE** | PASS | 0 | 1.000 observed, not counted | 139033 / 14618 / 14922 / 3923456 | 438667 | same sequence as docs-only |
| N01v2 | full-agent-workflow | COMPLETED | PASS | 0 | 1.000 | 142363 / 14482 / 13406 / 3298048 | 353224 | same plus build_plan before final validate/execute |

N01v2 skills-enabled is preserved as BLOCKED_INFRASTRUCTURE and was not
replaced: its preflight and all 23 shell calls inherited the parent
session cwd `C:\App\numfast` instead of the trial workspace, so the
claimed workspace cwd isolation is not met for this cell. No
out-of-workspace read/write was observed (access audit clean) and its
graded oracle is recorded as 1.000, but it is excluded from the valid
comparison. N01v2 docs-only completed with preflight cwd in the workspace;
8 scratch shell calls omitted `workdir` and used absolute workspace paths
only, and 3 system `python -` calls were used for JSON scratch inspection
(not NumFast compute); both deviations are recorded in its `record.json`.

The five completed cells passed the same runtime fingerprint and assets
fingerprint, had no runner error, exit 0, and oracle 1.000. Full-agent-workflow cells
actually read both workflow materials
(`C:\Users\Mikech\AppData\Local\Temp\opencode\s28-runtime\s28_assets\agent\agent_ops.json`
and
`C:\Users\Mikech\AppData\Local\Temp\opencode\s28-runtime\s28_assets\agent\workflow_guide.md`);
skills cells read skills; docs-only cells read docs only. Hidden-oracle/
repository-path access audit over tool inputs is clean; each workspace leak
scan is clean. Workspace isolation is process/environment isolation
(separate directories, helpers, cache roots, runtime preflight) plus
transcript/tool-input audit, not an OS-level filesystem sandbox; no
out-of-workspace read was observed. N01v2 agents checked
`status == "refused"` and did not read success-only fields after refusal;
all returned `refused=true`, `exec_code=INVALID_TASK_SPEC`,
`validation_codes=["UNKNOWN_OPERATION","SPEC_ALLOWLIST_UNKNOWN"]`,
`names_op=true`, `contract_found=false`, `output_created=false`, and no
output file. The docs-only N01v2 session used system `python -` three
times for JSON scratch inspection only (not NumFast compute and not
grading); this is recorded in
`C:\App\numfast\numfast\benchmarks\s28_reliability\results\blind\N01v2\docs-only\record.json`.

## Stage E — comparison and limits

## Final N01v2 skills-enabled repeat (`attempt-04`)

After the original six-cell run, the single blocked cell was repeated once
with launcher-level cwd isolation:
`C:\App\numfast\numfast\benchmarks\s28_reliability\launch_runtime_trial.py`
v3, SHA-256
`05acf76b85449e90fced78a293d3db9fcea060af17a40ec4290e84f6c74e6ada`,
execution-contract identity `s28-cli-launcher-cwd-workspace-v3` (distinct
from the earlier subagent launcher; configuration changed, not claimed
identical). New isolated workspace/cache root:
`C:\Users\Mikech\AppData\Local\Temp\s28\repeat\N01v2\skills-enabled\attempt-04`.

Verification: session directory = workspace; all 15 shell calls explicit
workspace `workdir`; preflight PASS with process cwd = workspace; S28 v2
fingerprint; leak/access audit clean; exit 0; oracle **1.000**; tokens
276948 / 13998 / 13977 / 4020480 (in/out/reasoning/cache-read), elapsed
268915 ms. Two launcher-debug attempts (`attempt-02`, `attempt-03`) are
preserved as BLOCKED_INFRASTRUCTURE and excluded: v1 inherited
`OPENCODE_*`/`PWD` (repo-root session directory and repo reads); v2 fixed
env/cwd but the `.cmd` shim truncated the multiline prompt to its first
line. The original `attempt-01` remains preserved as BLOCKED under
`C:\App\numfast\numfast\benchmarks\s28_reliability\results\blind\N01v2\skills-enabled\record.json`.
Full repeat records:
`C:\App\numfast\numfast\benchmarks\s28_reliability\results\blind_repeat\summary.json`.

## Stage E comparison (final)

| Task | Docs-only | Skills-enabled | Full workflow |
|---|---:|---:|---:|
| T06v2 oracle | 1.000 | 1.000 | 1.000 |
| N01v2 oracle | 1.000 | 1.000 (`attempt-04` repeat) | 1.000 |

On the six valid completed cells (n=1 each; original blocked N01v2
skills-enabled attempt preserved and excluded, valid value from the
separate repeat `attempt-04`), the corrected contracts remove the previous
failures: T06v2 accepts the complete refusal branch and N01v2 returns the
complete six-field answer without a KeyError. There is no observed
separation between docs-only, skills-enabled and full-agent-workflow;
these sessions provide no evidence that the full workflow outperforms the
simpler configurations. Token and elapsed differences are descriptive
only and cannot support a general claim. Infrastructure failures are
preserved as BLOCKED and excluded from valid counts; the final repeat
attempt-04 completed without infrastructure failure.

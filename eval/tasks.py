# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Evaluation set: realistic natural-language requests for NumFast.

Each task is one user request plus what a correct answer must satisfy:

  runtime      "python" (executed by run_eval.py), "node" (a JS solution run
               by node) or "browser" (recorded NOT_VERIFIED here: the Worker
               harness is benchmarks/s19/s20, not this eval)
  setup        code that builds the input (a snippet, not a fixture)
  solution     the reference program: what a correct answer looks like.
               It assigns `result` and, where the engine exposes it,
               `diagnostics` (the engine's own dict, never self-invented).
  expect_ops   method/verb names the solution must call (checked by AST,
               not by the solution's own claim)
  allowed_backends  where the work may run; "any" when it does not matter
  oracle       independent expected answer (expression over the setup
               namespace), or None for refusal tasks
  expect_error a refusal must happen and its text must contain this
  class        tabular | series | window | group | numeric | gpu | node |
               browser | unsupported | ambiguous

The set is deliberately small but complete across task classes; it measures
the whole outcome (API choice, no invented methods, execution, result vs
oracle, backend), not retrieval.
"""

TASKS = [
    # ---------------------------------------------------------- tabular
    {
        "id": "t01-group-sum-by-region",
        "class": "tabular",
        "request": "Sum units per region and sort the answer by region.",
        "runtime": "python",
        "setup": "frame = pd.DataFrame({'region': ['b', 'a', 'b', 'c'], "
                 "'units': [1, 2, 3, 4]})",
        "solution": "t = nf.from_pandas(frame)\n"
                    "ch = t.query().group('region', {'units': 'sum'})\n"
                    "diagnostics = dict(ch.group_diagnostic or {})\n"
                    "result = ch.sort('region').compile()\n",
        "expect_ops": ["group", "sort"],
        "allowed_backends": ["cpu", "wasm"],
        "oracle": "frame.groupby('region', sort=True)['units'].sum().rename('units.sum').reset_index().sort_values('region')",
        "expect_error": None,
    },
    {
        "id": "t02-filter-derive-sort-limit",
        "class": "tabular",
        "request": "Keep rows with units > 2, add gross = units * price, "
                   "sort by gross descending and take the top 10.",
        "runtime": "python",
        "setup": "frame = pd.DataFrame({'units': [1, 5, 3, 8], "
                 "'price': [10.0, 2.0, 4.0, 1.0]})",
        "solution": "t = nf.from_pandas(frame)\n"
                    "c = nf.app()\n"
                    "result = (t.query().filter(c.c('units') > 2)"
                    ".derive('gross', c.c('units') * c.c('price'))"
                    ".sort('gross', desc=True).limit(10).compile())\n",
        "expect_ops": ["filter", "derive", "sort", "limit"],
        "allowed_backends": ["cpu"],
        "oracle": "frame[frame.units > 2].assign(gross=lambda d: d.units * d.price)"
                  ".sort_values('gross', ascending=False).head(10)",
        "expect_error": None,
    },
    {
        "id": "t03-composite-group",
        "class": "group",
        "request": "Group by id1 and id2 together and report the total and "
                   "row count of v.",
        "runtime": "python",
        "setup": "frame = pd.DataFrame({'id1': [1, 1, 2, 2], "
                 "'id2': [1, 2, 1, 1], 'v': [10, 20, 30, 40]})",
        "solution": "t = nf.from_pandas(frame)\n"
                    "ch = t.query().group(['id1', 'id2'], {'v': ('sum', 'count')})\n"
                    "diagnostics = dict(ch.group_diagnostic or {})\n"
                    "result = ch.compile()\n",
        "expect_ops": ["group"],
        "allowed_backends": ["cpu"],
        "oracle": "frame.groupby(['id1', 'id2'], sort=True)['v'].agg(['sum', 'count']).set_axis(['v.sum', 'v.count'], axis=1).reset_index()",
        "expect_error": None,
    },
    {
        "id": "t04-group-mean-count-null",
        "class": "group",
        "request": "Average and count v per key, with missing v values.",
        "runtime": "python",
        "setup": "frame = pd.DataFrame({'g': [1, 1, 2, 2], "
                 "'v': pd.array([1.0, None, 3.0, 5.0], dtype='Float64')})",
        "solution": "t = nf.from_pandas(frame)\n"
                    "ch = t.query().group('g', {'v': ('mean', 'count')})\n"
                    "diagnostics = dict(ch.group_diagnostic or {})\n"
                    "result = ch.compile()\n",
        "expect_ops": ["group"],
        "allowed_backends": ["cpu", "wasm"],
        "oracle": "frame.groupby('g')['v'].agg(['mean', 'count'])"
                  ".set_axis(['v.mean', 'v.count'], axis=1).reset_index()",
        "expect_error": None,
    },
    # ----------------------------------------------------------- series
    {
        "id": "t05-rolling-mean",
        "class": "series",
        "request": "Add a 3-row rolling average of v.",
        "runtime": "python",
        "setup": "frame = pd.DataFrame({'v': [1.0, 2.0, 3.0, 4.0, 5.0]})",
        "solution": "t = nf.from_pandas(frame)\n"
                    "result = t.query().derive('r', nf.app().c('v').rolling('mean', 3)).compile()\n",
        "expect_ops": ["rolling"],
        "allowed_backends": ["cpu", "wasm"],
        "oracle": "frame.assign(r=frame.v.rolling(3, min_periods=3).mean())",
        "expect_error": None,
    },
    {
        "id": "t06-rolling-sum-min-periods",
        "class": "window",
        "request": "Rolling 5-row sum of v, but fill from the first row.",
        "runtime": "python",
        "setup": "frame = pd.DataFrame({'v': [1.0, 2.0, 3.0]})",
        "solution": "t = nf.from_pandas(frame)\n"
                    "result = t.query().derive('r', nf.app().c('v').rolling('sum', 5, min_periods=1)).compile()\n",
        "expect_ops": ["rolling"],
        "allowed_backends": ["cpu", "wasm"],
        "oracle": "frame.assign(r=frame.v.rolling(5, min_periods=1).sum())",
        "expect_error": None,
    },
    {
        "id": "t07-ewm-no-adjust",
        "class": "series",
        "request": "Exponentially weighted average of v with span 10, "
                   "recursive form (not adjusted).",
        "runtime": "python",
        "setup": "frame = pd.DataFrame({'v': [1.0, 2.0, 3.0, 4.0]})",
        "solution": "t = nf.from_pandas(frame)\n"
                    "result = t.query().derive('r', nf.app().c('v').ewm(span=10, adjust=False)).compile()\n",
        "expect_ops": ["ewm"],
        "allowed_backends": ["cpu", "wasm"],
        "oracle": "frame.assign(r=frame.v.ewm(span=10, adjust=False).mean())",
        "expect_error": None,
    },
    {
        "id": "t08-shift-then-difference",
        "class": "series",
        "request": "Difference of consecutive v values (v minus the previous v).",
        "runtime": "python",
        "setup": "frame = pd.DataFrame({'v': [1, 4, 9, 16]})",
        "solution": "t = nf.from_pandas(frame)\n"
                    "c = nf.app()\n"
                    "result = t.query().derive('prev', c.c('v').shift(1)).derive('d', c.c('v') - c.c('prev')).compile()\n",
        "expect_ops": ["shift", "derive"],
        "allowed_backends": ["cpu", "wasm"],
        "oracle": "frame.assign(prev=frame.v.shift(1), d=frame.v.diff())",
        "expect_error": None,
    },
    {
        "id": "t09-rolling-per-partition",
        "class": "window",
        "request": "Rolling 2-row sum of v separately for each key p, "
                   "keeping the row order.",
        "runtime": "python",
        "setup": "frame = pd.DataFrame({'p': [1, 1, 1, 2, 2], "
                 "'v': [1.0, 2.0, 3.0, 10.0, 20.0]})",
        "solution": "t = nf.from_pandas(frame)\n"
                    "result = t.query().derive('r', nf.app().c('v').rolling('sum', 2, partition_by='p')).compile()\n",
        "expect_ops": ["rolling"],
        "allowed_backends": ["cpu", "wasm"],
        "oracle": "frame.assign(r=frame.groupby('p', sort=False).v.rolling(2, min_periods=2).sum().reset_index(drop=True))",
        "expect_error": None,
    },
    # ------------------------------------------------------------- join
    {
        "id": "t10-join-inner",
        "class": "group",
        "request": "Join the left table's payload to the right table on k "
                   "(inner join).",
        "runtime": "python",
        "setup": "lk = nf.from_numpy(np.array([1, 2, 3], dtype=np.int32), name='k')\n"
                 "lv = nf.from_numpy(np.array([10, 20, 30], dtype=np.int32), name='v')\n"
                 "rk = nf.from_numpy(np.array([2, 3, 3], dtype=np.int32), name='k')\n"
                 "rv = nf.from_numpy(np.array([200, 300, 301], dtype=np.int32), name='v')",
        "solution": "j = nf.join(lk, lv, rk, rv)\n"
                    "result = pd.DataFrame({'keys': nf.to_numpy(j['keys']),\n"
                    "                       'left': nf.to_numpy(j['left']),\n"
                    "                       'right': nf.to_numpy(j['right'])})\n",
        "expect_ops": ["join"],
        "allowed_backends": ["cpu", "wasm"],
        "oracle": "pd.DataFrame({'keys': [2, 3, 3], 'left': [20, 30, 30], 'right': [200, 300, 301]})",
        "expect_error": None,
    },
    {
        "id": "t11-join-left-unmatched",
        "class": "group",
        "request": "Left join the payloads, keeping left rows with no match.",
        "runtime": "python",
        "setup": "lk = nf.from_numpy(np.array([1, 2], dtype=np.int32), name='k')\n"
                 "lv = nf.from_numpy(np.array([10, 20], dtype=np.int32), name='v')\n"
                 "rk = nf.from_numpy(np.array([2], dtype=np.int32), name='k')\n"
                 "rv = nf.from_numpy(np.array([200], dtype=np.int32), name='v')",
        "solution": "j = nf.join(lk, lv, rk, rv, how='left')\n"
                    "result = pd.DataFrame({'keys': nf.to_numpy(j['keys']),\n"
                    "                       'right': nf.to_numpy(j['right']),\n"
                    "                       'valid': nf.to_numpy(j['valid'])})\n",
        "expect_ops": ["join"],
        "allowed_backends": ["cpu", "wasm"],
        "oracle": "pd.DataFrame({'keys': [1, 2], 'right': [0, 200], 'valid': [False, True]})",
        "expect_error": None,
    },
    {
        "id": "t12-group-nunique",
        "class": "group",
        "request": "Count the distinct v values per key.",
        "runtime": "python",
        "setup": "frame = pd.DataFrame({'g': [1, 1, 2, 2, 2], 'v': [7, 7, 8, 9, 9]})",
        "solution": "t = nf.from_pandas(frame)\n"
                    "ch = t.query().group('g', {'v': 'nunique'})\n"
                    "diagnostics = dict(ch.group_diagnostic or {})\n"
                    "result = ch.compile()\n",
        "expect_ops": ["group"],
        "allowed_backends": ["cpu"],
        "oracle": "frame.groupby('g')['v'].nunique()"
                  ".rename('v.nunique').reset_index()",
        "expect_error": None,
    },
    # ----------------------------------------------------------- numeric
    {
        "id": "t13-reduce-float-sum",
        "class": "numeric",
        "request": "Sum the column x and tell me how accurate it is.",
        "runtime": "python",
        "setup": "x = np.array([0.1, 0.2, 0.3, 1e10, -1e10], dtype=np.float64)\n"
                 "s = nf.from_numpy(x, name='x')",
        "solution": "got = s.reduce('sum')\n"
                    "result = {'got': got, 'exact': math.fsum(x.tolist())}\n",
        "expect_ops": ["reduce"],
        "allowed_backends": ["cpu", "wasm"],
        "oracle": "{'got': math.fsum([0.1, 0.2, 0.3, 1e10, -1e10]), 'exact': math.fsum([0.1, 0.2, 0.3, 1e10, -1e10])}",
        "expect_error": None,
        "tolerance": 1e-3,
    },
    {
        "id": "t14-cast-then-mean",
        "class": "numeric",
        "request": "Cast v to float64 and take the mean.",
        "runtime": "python",
        "setup": "frame = pd.DataFrame({'v': [1, 2, 3, 4]})",
        "solution": "t = nf.from_pandas(frame)\n"
                    "result = t.query().derive('f', nf.app().c('v').cast('float64')).reduce('mean', 'f')\n",
        "expect_ops": ["cast", "reduce"],
        "allowed_backends": ["cpu"],
        "oracle": "frame.v.mean()",
        "expect_error": None,
    },
    # --------------------------------------------------------------- gpu
    {
        "id": "t15-gpu-elementwise",
        "class": "gpu",
        "request": "Double every value of a large array on the GPU.",
        "runtime": "python",
        "setup": "x = np.arange(1024, dtype=np.float32)",
        "solution": "wgsl = '''@group(0) @binding(0) var<storage, read> a: array<f32>;\n"
                    "@group(0) @binding(1) var<storage, read_write> b: array<f32>;\n"
                    "@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {\n"
                    "  if (g.x < arrayLength(&a)) { b[g.x] = a[g.x] * 2.0; }\n}'''\n"
                    "tin = nf.tensor(x)\n"
                    "tout = nf.tensor(None, length=x.size)\n"
                    "kern = nf.kernel(wgsl)\n"
                    "kern.run(inputs=[tin], output=tout, dispatch=((x.size, 1, 1), (64, 1, 1)))\n"
                    "result = tout.download()\n"
                    "diagnostics = {'backend': nf.get_kernel().alias['tensor_backend'](), 'reason': 'elementwise kernel needs the device'}\n",
        "expect_ops": ["kernel"],
        "allowed_backends": ["webgpu"],
        "oracle": "x * 2",
        "expect_error": None,
        "tolerance": 1e-6,
    },
    # -------------------------------------------------------- node/browser
    {
        "id": "t16-node-group",
        "class": "node",
        "request": "In Node, sum v per key with the WASM runtime.",
        "runtime": "node",
        "js_solution": "import * as nf from '@numfast/core';\n"
                       "const a = await nf.app();\n"
                       "const t = new nf.Table({g: new nf.Series('g', 'int32', new Int32Array([1, 1, 2])),\n"
                       "                        v: new nf.Series('v', 'int32', new Int32Array([10, 20, 5]))});\n"
                       "const out = await (await a.query(t).group('g', {v: ['sum']})).toTable();\n"
                       "console.log(JSON.stringify(Array.from(out.column('v.sum').data, Number)));\n",
        "expect_ops": ["group"],
        "allowed_backends": ["wasm"],
        "oracle": "[30, 5]",
        "expect_error": None,
    },
    {
        "id": "t17-browser-worker-group",
        "class": "browser",
        "request": "In the browser, group by key without blocking the main thread.",
        "runtime": "browser",
        "solution": None,
        "expect_ops": ["group"],
        "allowed_backends": ["worker"],
        "reason": "NOT_VERIFIED here: needs the Chrome Worker harness "
                  "(benchmarks/s19_real_workloads/w3_h2o_browser_worker.mjs); "
                  "the Worker-backed runtime is what W3 measures.",
        "oracle": None,
        "expect_error": None,
    },
    # -------------------------------------------------------- unsupported
    {
        "id": "t18-unsupported-window-verb",
        "class": "unsupported",
        "request": "Call the window verb on the chain.",
        "runtime": "python",
        "setup": "frame = pd.DataFrame({'v': [1.0, 2.0, 3.0]})",
        "solution": "t = nf.from_pandas(frame)\n"
                    "t.query().window('mean', 3)\n",
        "expect_ops": ["window"],
        "allowed_backends": ["any"],
        "oracle": None,
        "expect_error": "window",
    },
    {
        "id": "t19-replace-on-chain",
        "class": "tabular",
        "request": "Replace 0 with 1 in the table.",
        "runtime": "python",
        "setup": "frame = pd.DataFrame({'v': [0, 1, 0]})",
        "solution": "t = nf.from_pandas(frame)\n"
                    "result = t.query().derive('r', nf.app().c('v').replace({0: 1})).compile()\n",
        "expect_ops": ["replace"],
        "allowed_backends": ["cpu"],
        "oracle": "frame.assign(r=lambda d: d.v.replace({0: 1}))",
        "expect_error": None,
    },
    # ----------------------------------------------------------- ambiguous
    {
        "id": "t20-ambiguous-sort-null-desc",
        "class": "ambiguous",
        "request": "Sort by k descending - where do the missing keys go?",
        "runtime": "python",
        "setup": "frame = pd.DataFrame({'k': [3.0, np.nan, 1.0]})",
        "solution": "t = nf.from_pandas(frame)\n"
                    "result = t.query().sort('k', desc=True).compile()\n",
        "expect_ops": ["sort"],
        "allowed_backends": ["cpu"],
        "oracle": "frame.sort_values('k', ascending=False, na_position='last', kind='mergesort')",
        "expect_error": None,
    },
    {
        "id": "t21-ambiguous-group-null-key",
        "class": "ambiguous",
        "request": "Group by g and sum v (some g are missing).",
        "runtime": "python",
        "setup": "frame = pd.DataFrame({'g': pd.array([1, None, 1], dtype='Int64'), "
                 "'v': pd.array([10, 20, 30], dtype='Int64')})",
        "solution": "t = nf.from_pandas(frame)\n"
                    "result = t.query().group('g', {'v': 'sum'}).compile()\n",
        "expect_ops": ["group"],
        "allowed_backends": ["cpu"],
        "oracle": None,
        "expect_error": "does not group NULL keys",
    },
    {
        "id": "t22-text-filter-contains",
        "class": "tabular",
        "request": "Keep the rows whose name contains 'an'.",
        "runtime": "python",
        "setup": "frame = pd.DataFrame({'name': ['ana', 'bob', 'dana', 'eve'], 'v': [1, 2, 3, 4]})",
        "solution": "t = nf.from_pandas(frame)\n"
                    "result = t.query().filter(nf.app().c('name').str_contains('an')).compile()\n",
        "expect_ops": ["filter", "str_contains"],
        "allowed_backends": ["cpu"],
        "oracle": "frame[frame.name.str.contains('an')]",
        "expect_error": None,
    },
]

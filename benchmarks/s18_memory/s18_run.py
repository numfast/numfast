"""S18 benchmark parent: fresh process per scenario, JSON table out.

This is the harness the S18 memory report was produced with (one fresh
process per scenario, peak working set from psutil in the child). The
repository copy differs from the run-time original only in path defaults:
the NumFast root is this checkout and the child's working directory is a
temporary dir, both overridable.

Usage: python s18_run.py [--trace] [--json out.json] scenario [scenario...]
       python s18_run.py --all

Environment:
  S18_NUMFAST_ROOT  checkout to measure (default: this repository)
  S18_TMP           working directory for the child processes
  S18_REPEAT        fresh repeats per scenario; the min-peak run is kept
  S18_SCALE         scale factor for the scenario sizes (default 1)
  S18_EXTRA_PATH    extra PYTHONPATH entry for the child (e.g. a builder
                    checkout), appended after <root>/src
"""
import json
import os
import subprocess
import sys
import tempfile

PY = sys.executable
HERE = os.path.dirname(os.path.abspath(__file__))
CHILD = os.path.join(HERE, "s18_child.py")
ROOT = os.environ.get(
    "S18_NUMFAST_ROOT", os.path.abspath(os.path.join(HERE, "..", "..")))
TMP = os.environ.get(
    "S18_TMP", os.path.join(tempfile.gettempdir(), "s18_memory"))

ALL = ["join_single_i32", "join_composite", "join_composite_left",
       "join_text", "sort_10m_i64", "sort_10m_f64", "sort_10m_i32",
       "sort_10m_i64_null", "text_to_pandas", "text_from_pandas",
       "text_to_arrow"]

MB = 1 << 20


def run(name, trace=False, timeout=1800):
    env = dict(os.environ)
    extra = os.environ.get("S18_EXTRA_PATH")
    env["PYTHONPATH"] = ROOT + "/src" + (
        os.pathsep + extra if extra else "")
    env["PYTHONIOENCODING"] = "utf-8"
    env["S18_TRACE"] = "1" if trace else "0"
    env["TMP"] = TMP
    os.makedirs(TMP, exist_ok=True)
    cmd = [PY, CHILD, name]
    p = subprocess.run(cmd, capture_output=True, text=True, env=env,
                       timeout=timeout, cwd=TMP)
    if p.returncode != 0:
        return {"scenario": name, "error": p.stderr[-4000:]}
    line = [l for l in p.stdout.splitlines() if l.startswith("{")][-1]
    return json.loads(line)


def fmt(r):
    if "error" in r:
        return f"{r['scenario']}: ERROR\n{r['error']}"
    m = r["rss"]
    t = r.get("time_s", {}).get("op")
    imp = m.get("import", 0) / MB
    inp = m.get("inputs", 0) / MB
    op = m.get("after_op", 0) / MB
    wr = m.get("with_result", 0) / MB
    pk = r["peak_rss"] / MB
    rb = r.get("rss", {}) and m.get("result_bytes", 0) / MB
    return (f"{r['scenario']:24s} import {imp:7.1f}  +inputs {inp:7.1f}  "
            f"after_op {op:7.1f}  with_result {wr:7.1f}  "
            f"PEAK {pk:7.1f} MB  result {rb:7.1f} MB  t {t:.3f}s"
            if t is not None else "")


def main():
    args = sys.argv[1:]
    trace = "--trace" in args
    args = [a for a in args if a != "--trace"]
    out_json = None
    if "--json" in args:
        i = args.index("--json")
        out_json = args[i + 1]
        del args[i:i + 2]
    names = ALL if (not args or args == ["--all"]) else args
    repeats = int(os.environ.get("S18_REPEAT", "1"))
    results = []
    for name in names:
        runs = [run(name, trace=trace) for _ in range(repeats)]
        if repeats > 1:
            runs = [min(runs, key=lambda r: r["peak_rss"])]
        r = runs[0]
        results.append(r)
        print(fmt(r), flush=True)
    if out_json:
        with open(out_json, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()

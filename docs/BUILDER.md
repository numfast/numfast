# Writing a Builder Extension

The engine is not a package of modules importing each other: it is assembled at
load time from **30 Extensions** listed in `full.toml:6-124`, each declaring what
it publishes and what it needs. This document states that contract as the code
enforces it. Where they disagree, the code is the truth and the document is the
bug — the same rule as `docs/README.md:3-5`. Paths below are relative to the
repository root.

## 1. What a Builder Extension is

An Extension is a folder named after itself holding three things
(`docs/ARCHITECTURE.md:107-121`):

```
src/Relational/Aggregate/
    Aggregate.toml      manifest: name, version, depends, alias[], mods[], [metadata]
    Aggregate.py        entry: imports from _lib/, exposes PUBLIC, calls setup(kernel)
    _lib/               implementation, one responsibility per file
```

Only the first two are mandatory, and `<Name>.py` is itself conditional: it is
required only when the manifest publishes at least one mod (§2).

Sharp edges that follow from the loader:

* The manifest filename comes from the **folder** name, not the `name` field: `manifest_path = ext_dir / f"{ext_name}.toml"` with `ext_name = ext_dir.name` (`src/numfast/_builder/_loader.py:76-79`), and the entry is `f"{ext_name}.py"` (`:91`). A folder `Aggregate/` carrying `Agg.toml` is a `FileNotFoundError`, not a rename.
* `name` becomes the alias owner and the `kernel.metadata` key (`_loader.py:80`, `:142`); the folder name is only an import allowance (`own = {ext_name, em["name"]}`, `:95`).

## 2. The `.toml` contract

`load_extension_manifest` (`src/numfast/_builder/_manifest.py:50-63`) is the whole schema. Missing keys get defaults; unknown keys are ignored, because only these seven are read.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `name` | string | folder name | alias owner, metadata key, `_versions` key |
| `version` | string | `"0.1.0"` | recorded in `kernel.metadata["_versions"][name]` (`_loader.py:86-88`) |
| `depends` | list[string] | `[]` | names of other Extensions, resolved first (§2, §6) |
| `alias` | list[string] | `[]` | names the Extension publishes into the kernel |
| `mods` | list[string] | `[]` | keys looked up in the entry's `PUBLIC` dict |
| `variables` | list[string] | `[]` | aliases that auto-invoke on attribute access (§7) |
| `[metadata]` | table | `{}` | copied into `kernel.metadata[name]` (`_loader.py:83`) |

### alias / mods are positionally paired

Registration is `zip(em["alias"], em["mods"])` (`_loader.py:138-142`): position 0 of `alias` names position 0 of `mods`; CPU pairs them one-to-one (`src/Drivers/CPU/CPU.toml:6-7`, `CPU.py:29`). Three behaviours this document does not hide:

1. **A mod missing from `PUBLIC` is skipped silently.** `func = ext_public.get(mod_name); if func is None: continue` (`_loader.py:139-141`). The Extension loads, the alias never exists, and the failure surfaces later as `AttributeError: alias '...' not found` (`_kernel.py:26-28`).
2. **Extra keys in `PUBLIC` are not registered.** Only names reached through `mods` become aliases.
3. **`zip` truncates.** Unequal list lengths do not raise; the tail of the longer list is dropped without a message.

### Marker Extensions

`if not em["mods"]: return` (`_loader.py:89-90`) — with empty `mods` the loader stops after writing metadata: no `<Name>.py` read, no import guard, no alias. `Sort` is such a marker (`alias = []`, `mods = []`, `[metadata] member = "marker"`, `src/Relational/Sort/Sort.toml:6-11`). `src/Relational/Sort/Sort.py` exists in the tree but is **never executed**, because line 90 returns first; its docstring says as much ("no code, Planner intention only", `Sort.py:3`).

### depends

`depends` names Extensions, never Python packages (`CPU.toml:5`: `depends = ["Core", "GroupedHash"]`). Resolution is a deterministic topological sort — Kahn with an alphabetical tiebreak (`src/numfast/_builder/_order.py:30-39`) — so one manifest always yields one load order. An unknown dependency raises (`_order.py:18-24`); a cycle raises and names the unresolved set (`:40-43`).

## 3. The entry point `<Name>.py`

Required only when `mods` is non-empty; if missing, `FileNotFoundError: Extension module not found` (`_loader.py:91-93`). The file is read as text, statically checked, then `exec`'d into a fresh dict — never imported as a module (`_loader.py:94-124`). Two names are read out of that dict:

**`PUBLIC`** — `dict[str, callable]` keyed by the names in `mods`. Empty or absent is a hard error for a non-marker Extension: `RuntimeError: CPU.py has no PUBLIC dict` (`_loader.py:135-137`).

**`setup(kernel)`** — optional, must be callable, invoked **after** all aliases are registered (`_loader.py:145-147`). Its only sanctioned job is filling `kernel.metadata` (`ARCHITECTURE.md:118`). The loader checks callability only; the metadata-only limit is a review rule, not an enforced one.

The shipped pattern for an Extension that needs another Extension's function:

```python
# src/Drivers/CPU/CPU.py:3-29 (abridged)
from _lib.cpu import cpu_capability_impl as cpu_capability
from _lib.cpu import cpu_execute_impl as _cpu_execute_impl

_box = {}

def cpu_execute(nodes):
    a = _box["kernel"].alias
    return _cpu_execute_impl(nodes, a["accum_dtype"], a["canonical_dtype"], ...)

def setup(kernel):
    _box["kernel"] = kernel
    kernel.metadata.setdefault("CPU", {})["version"] = "0.1.0"

PUBLIC = {"cpu_execute": cpu_execute, "cpu_capability": cpu_capability}
```

`_box` is a module-level dict because the entry has no other handle on the kernel. The alias lookup happens **inside** the function, at call time, so registration order does not matter — only that the alias exists when the call is made. That is the sanctioned reuse path (`_loader.py:5-7`, `:19-28`). `setup` runs last within its own Extension and before the next one loads, so it sees its own aliases plus every already-loaded Extension's.

## 4. `_lib/`

All implementation lives here; one responsibility per file; `_lib/` may have no `__init__.py` at all (`SKILL.md` §4; the loader tolerates namespace-only `_lib` dirs, `_loader.py:115-116`). The entry may hold imports, `_box`, thin wrappers and `PUBLIC` — nothing else. `_lib` is importable only while the entry is executed (§5), which is why entry imports read `from _lib.cpu import ...`, not `from ._lib...`.

## 5. Import rules

The loader parses the entry **and every `_lib/**/*.py`** with `ast` and rejects forbidden imports before execution (`_loader.py:97-106`, `_check_source` at `:47-72`). The check is static: it walks `ast.Import` and `ast.ImportFrom` (`:53-72`), nothing else.

| Import | Verdict | Source |
|---|---|---|
| `from _lib.x import y`, `import _lib.x` | allowed | `top == "_lib"` returns early (`_loader.py:39`) |
| `from .x import y` (level 1) | allowed | `node.level == 1` → `continue` (`:59-68`) |
| stdlib (`ast`, `math`, …) | allowed | not in `others`, not `x._lib` (`:42-44`) |
| third-party installed (`numpy`) | allowed | `_is_installed` → `find_spec` (`:31-35`, `:42-43`) |
| `from OtherExt.x import y` | **RuntimeError** | `top in others` (`:42-44`, message `:19-28`) |
| `from OtherExt._lib.x import y` | **RuntimeError** | `parts[1] == "_lib"`, not installed (`:42-43`) |
| `from ...` (level > 1) | **RuntimeError** | escapes the folder (`:61-67`) |

`others` is the known Extension names minus this Extension's own names (`:52`, `:95-96`); own names are the folder name and the manifest `name`.

The guard is mechanical, not stylistic. During assembly the loader purges every `_lib*` key from `sys.modules` (`_loader.py:110-111`), hides directories owning a regular `_lib/__init__.py` (`:117-120`), inserts the Extension folder at `sys.path[0]` (`:121`), `exec`s the entry (`:124`), then in `finally` removes the path entry, restores the hidden ones and purges `_lib*` again (`:126-134`). Two consequences cost real debugging time.

**Imports must be at module scope.** After `exec` the folder is off `sys.path` and `_lib.*` is out of `sys.modules`, so an `import _lib.x` inside a function body raises `ModuleNotFoundError` at call time, not at load time — and a call-site `except Exception: pass` swallows it (`ARCHITECTURE.md:75-79`).

**The live modules are not in `sys.modules`.** `import _lib.chain` fails from outside, and a spy hung on `sys.modules` watches a dead copy; reach internals through an alias (`ARCHITECTURE.md:63-73`). Reuse is never an import: it is `depends` in the manifest plus `kernel.alias["<alias>"]` at runtime.

## 6. The application manifest `full.toml`

`load_app_manifest` (`_manifest.py:9-47`):

```toml
[kernel]
name = "NumFast"          # default "App" (_manifest.py:41)

[[extensions]]
name = "Core"
path = "src/Core"         # relative to the manifest's own directory

[extensions_meta.CPU]     # merged into kernel.metadata["CPU"]
key = "value"

[tests]                   # read, not interpreted here
```

* `kernel.singleton` defaults to `True` (`_manifest.py:42`).
* `extends = "base.toml"` loads the base recursively, relative to the declaring file (`_manifest.py:14-20`); a missing base is a `FileNotFoundError` (`:18-19`).
* With `extends`, child `[[extensions]]` entries replace same-named base entries and `exclude = true` removes an inherited one (`:24-34`); with no `[[extensions]]` at all the base list is used verbatim (`:24-25`).
* `[extensions_meta]` is a shallow merge, child over base (`:37-45`).
* The shipped `full.toml` declares 30 Extensions (`full.toml:6-124`) under `name = "NumFast"` (`:3-4`).

Naming coupling (costs a real debugging hour): the manifest **filename** must equal
the Extension **folder** name (`Rollup/Rollup.toml`), while the manifest `name`
field and the `[[extensions]] name` in `full.toml` must equal each other (the
logical Extension name, used as the alias owner and the `kernel.metadata` key).
The folder name is only an import allowance (`_loader.py:76-79`, `:95`).

Before an Extension loads, `kernel.metadata[name]` receives its `[metadata]` table then the matching `[extensions_meta.<Name>]` override (`_loader.py:80-85`). Assembly order is the topological order of `depends` (§2), not the order of lines in `full.toml`; the manifest is a set and the tiebreak is alphabetical.

## 7. The kernel alias namespace

`Kernel` (`src/numfast/_builder/_kernel.py`) is one flat dict, `alias: str -> callable` (`:10`, `:16`). There is no per-Extension namespace.

* `register(alias, func, owner)` writes `alias[alias]` **and** a second entry `_{owner}_{alias}` (`_kernel.py:15-21`; owner is the manifest `name`, `_loader.py:142`). `alias["cpu_execute"]` and `alias["_CPU_cpu_execute"]` are the same function.
* Attribute access refuses names starting with `_` (`_kernel.py:23-25`), so the sys-alias is reachable only via `kernel.alias[...]`, never `kernel._CPU_cpu_execute`.
* An unknown alias raises `AttributeError: alias 'x' not found` (`:26-28`). Typos are loud at first use, not at load.
* Names in `variables` auto-invoke: `kernel.some_var` returns `fn()`, not `fn` (`:29-30`); only aliases actually registered through the loader can be variables (`_loader.py:143-144`).
* **Duplicate aliases are last-wins.** `register` overwrites the entry (`_kernel.py:16`) with no warning. Which Extension writes last is fixed by the topological order, so a collision is reproducible — and silent.
* `repr(kernel)` calls the `_default` alias when registered and returns its string (`_kernel.py:33-39`).

## 8. Worked example

A minimal Extension exposing one function. `Doubler/Doubler.toml`:

```toml
name = "Doubler"
version = "0.1.0"
depends = []
alias = ["double"]
mods = ["double"]

[metadata]
description = "Illustrative Extension: one alias, one _lib file"
```

`Doubler/Doubler.py`:

```python
from _lib.double import double_impl

_box = {}

def double(x):
    return double_impl(x)

def setup(kernel):
    _box["kernel"] = kernel
    kernel.metadata.setdefault("Doubler", {})["version"] = "0.1.0"

PUBLIC = {"double": double}
```

`Doubler/_lib/double.py`:

```python
def double_impl(x):
    return [int(v) * 2 for v in x]
```

`_lib/double.py` is illustrative: real numeric work here goes through primitives
reached by `kernel.alias[...]`, and a Python loop over a series is a correctness
reference, not an implementation.

Marker variant — declares intent, ships no code (loader returns at
`_loader.py:90`, so `Doubler.py` is not needed and, if present, is not executed;
`Sort` is the shipped precedent, `Sort.toml:6-11`):

```toml
name = "Doubler"
version = "0.1.0"
depends = []
alias = []
mods = []

[metadata]
member = "marker"
```

Mounting it — one entry in `full.toml`:

```toml
[[extensions]]
name = "Doubler"
path = "src/Relational/Doubler"

[extensions_meta.Doubler]        # optional; overrides [metadata] from Doubler.toml
description = "Doubles a small series"
```

## 9. Guardian checklist

From `.opencode/skills/builder/SKILL.md` §7 (lines 163-172). Any FAIL rejects the
Extension.

1. A folder `Extension/` with its three files exists.
2. `Extension.toml` carries `name`, `version`, `alias`, `mods`, `depends`.
3. `alias` and `mods` have the same length and the same names.
4. `Extension.py` imports from `_lib` and defines `setup(kernel)`.
5. `setup()` only fills `kernel.metadata`.
6. `_lib/` exists and all code is in it.
7. No standalone scripts.
8. No code in `__init__.py` — exports only.
9. The application manifest points at the Extension by the correct path.
10. Every Extension listed in the application manifest exists on disk.

## 10. Anti-patterns

* **Standalone script.** A `.py` without a `.toml` is not an Extension; the loader
  never sees it and `depends` cannot reference it.
* **Code in `__init__.py`.** Exports only (`_lib/` may have no `__init__.py`).
* **Cross-Extension Python import.** `from OtherExt._lib.x import y` is a
  `RuntimeError` at load (`_loader.py:42-44`); `depends` plus
  `kernel.alias["<alias>"]` is the only path.
* **`sys.path.append()` in application code.** The loader owns `sys.path` for the
  duration of `exec` and restores it in `finally` (`_loader.py:112-132`); entries
  added from an Extension fight the purge and leak past unload.
* **Editing an existing Extension to add behaviour.** Create a new Extension.
* **Business logic in `setup(kernel)`.** It runs once per process after
  registration; what it computes is outside the alias contract and invisible to
  `depends`.
* **Import inside a function body.** Works at load, fails at first call
  (`ARCHITECTURE.md:75-79`).
* **Assuming every `PUBLIC` key becomes callable.** Only keys in `mods` are
  registered, positionally against `alias`.

## 11. Loading an application from Python

`full.toml` (§6) is the application manifest. The Python entry point that reads it
and assembles the kernel is `builder.MAIN["build"]` (app-builder `builder/__init__.py`,
`builder/_lib/main.py`). There is no top-level `build()` function in the `builder`
package; the registry dict is the public surface.

```python
import os
from builder import MAIN

app_dir = os.path.dirname(os.path.abspath(__file__))
kernel = MAIN["build"](app_dir)   # app_dir must contain full.toml
```

`build(app_dir)` returns the assembled `Kernel`. `app_dir` is resolved relative to
the calling script; `full.toml` must sit in that directory (or be named via
`extends`). After the call, `kernel.alias[...]` holds every registered alias and
`kernel.metadata` holds every Extension's `[metadata]`.

A driver script must put both the numfast `src/` tree and the app-builder
checkout on `PYTHONPATH`, and `app_dir` must contain a `full.toml` (§6):
`MAIN["build"]` reads `full.toml` from `app_dir` and raises if it is absent.
Call `MAIN["build"]` once per process and reuse the kernel.

## 12. Third-party imports inside an Extension

Installed third-party packages are **allowed** in `_lib/` and in the entry:
`_is_installed` resolves them through `importlib.util.find_spec` (`_loader.py:31-35`),
so `import numfast`, `import numpy`, `import pandas` all pass the static guard.
The guard rejects only Extension-to-Extension Python imports (§5, §10); a dependency
on another Extension is declared with `depends` in the manifest and consumed through
`kernel.alias["<alias>"]` at runtime, never through `import`.

## 13. Worked example: an Extension that calls numfast

An Extension that performs a real computation and returns a value the driver can
use. `Rollup/Rollup.toml`:

```toml
name = "Rollup"
version = "0.1.0"
depends = []
alias = ["region_revenue"]
mods = ["region_revenue"]

[metadata]
description = "Per-region revenue rollup via numfast, returned as a Table"
```

`Rollup/Rollup.py`:

```python
from _lib.rollup import rollup_impl

_box = {}

def region_revenue(table):
    return rollup_impl(_box["kernel"], table)

def setup(kernel):
    _box["kernel"] = kernel
    kernel.metadata.setdefault("Rollup", {})["version"] = "0.1.0"

PUBLIC = {"region_revenue": region_revenue}
```

`Rollup/_lib/rollup.py`:

```python
import numfast as nf

def rollup_impl(kernel, table):
    # `table` must be a numfast.Table (e.g. nf.from_pandas(df));
    # a pandas DataFrame has no .query() and will raise.
    app = nf.app()
    return (table.query()
            .filter(app.c("units") > 2)
            .derive("gross", app.c("units") * app.c("price"))
            .group("region", {"gross": ("sum", "count")})
            .sort("gross.sum", desc=True)
            .compile())
```

Return-type convention: an alias may return any Python object. For data results
the convention is to return a `numfast.Table` (or `numfast.Series`) so the driver
can call `.to_pandas()` / `.to_numpy()`; returning a pandas object is also
acceptable but skips the engine's dtype contract. Document which one your
Extension returns in its `[metadata]`.

Mount it in `full.toml`:

```toml
[[extensions]]
name = "Rollup"
path = "develop/<your-app>/Rollup"
```

Driver:

```python
import os
import numfast as nf
from builder import MAIN

kernel = MAIN["build"](os.path.dirname(os.path.abspath(__file__)))
my_table = nf.from_pandas(df)   # the alias expects a numfast.Table
result = kernel.alias["region_revenue"](my_table)
print(result.to_pandas().to_string(index=False))
```

## 14. Guardian checklist additions

11. If the Extension imports a third-party package, that package is installed in
    the runtime environment (the guard only checks importability at load time).
12. The alias's return type is documented in `[metadata]`.

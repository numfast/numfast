# Quickstart — from a clean clone to a checked result

This page is the shortest honest path: clone, run, see the expected
output, and know which Python versions are actually exercised.

## 0. Which NumFast you are getting

There are two different things with the same version number today:

| Source | Version string | What it contains |
|---|---|---|
| PyPI `pip install numfast` | **0.2.1** | an **older public facade with the same version string**: no `nf.tensor`/`nf.kernel`/`nf.graph`, no `nf.join`, no composite `group([...])` |
| this checkout (`PYTHONPATH=src`) | **0.2.1** (from `pyproject.toml`) | current HEAD: everything documented in `README.md`, `docs/API.md` and `docs/EXAMPLES.md` |

The PyPI package is **stale relative to HEAD** — same version number,
older build. To try current functionality, use the source checkout
below. A fresh release is a separate decision; nothing is announced
here.

## 1. Requirements

- Python: **3.11+ is the claimed range** (`requires-python`). What the
  repository's recorded tests actually cover: **3.14 on Windows** and a
  **Linux/WSL suite run on CPython 3.12.3** (see docs/INSTALL.md "What
  is verified"); 3.11/3.12/3.13 on Windows are not covered. During the
  writing of this page both examples below were additionally run on
  3.11 and 3.14. Treat anything else as claimed-but-untested.
- `numpy>=1.24` (only hard dependency) and `pandas` are needed by the
  examples below. `pyarrow` is optional: the CPU path keeps a NumPy
  fallback.

## 2. Clone and put the source on the path

```bash
git clone <numfast-repo> numfast
cd numfast
export PYTHONPATH="$PWD/src"            # PowerShell: $env:PYTHONPATH="$PWD/src"
```

No install step is required for the examples: `PYTHONPATH=src` is
enough. Native kernels ship for Windows x86-64 and Linux x86-64
(the wheel carries them; a clone includes the committed Windows
`.dll`); on other platforms the Rust-backed calls fall back to the
NumPy reference executor, and `nf.native_info()` reports the
resolution facts (`disabled` / `dll` / `dll_exists`) rather than which
executor ran.

## 3. Run the first example

```bash
python examples/quickstart.py
```

Expected tail of the output:

```
NumFast:
region  revenue.sum  revenue.count
  emea        670.5              3
  apac        175.5              2
  amer         60.0              1

pandas:
region  revenue.sum  revenue.count
  emea        670.5              3
  apac        175.5              2
  amer         60.0              1

OK: NumFast and pandas agree on values and order.
```

The script asserts equality against pandas: a successful exit is the
proof, not the printed table.

## 4. Run the second example (join + composite group)

```bash
python examples/quickstart_join.py
```

It joins two small tables on a key with `nf.join`, derives a column,
groups by the **composite** key `(region, product)` and asserts the
result against pandas (keys, sums, counts). Expected tail:

```
OK: 5 composite groups agree with pandas (keys, sums, counts).
```

## 5. Where to go next

- `docs/EXAMPLES.md` — a collection of runnable snippets with their
  real output (the two quickstart scripts above are the entry point).
- `docs/API.md` — the 46-name consumer surface.
- `KNOWN_LIMITATIONS.md` — read this before relying on anything.
- `showcase/` — five executed notebooks, including a 200k-row
  real-task roll-up checked against pandas.

## Troubleshooting

- `AttributeError: module 'numfast' has no attribute 'tensor'`
  (or `join`): you imported the installed 0.2.1 package instead of
  the checkout. Set `PYTHONPATH` to `<repo>/src` or remove the
  installed package from the environment.
- Wrong-looking `nf.__version__`: check from a neutral directory;
  a stray `numfast.egg-info` next to your working directory can
  shadow the installed metadata.

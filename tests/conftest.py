# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Test gates: маркеры fast/heavy. Default = только fast; heavy — только явно (-m heavy).

Two run modes, one suite
------------------------
This suite was written against a source checkout. Most modules build their
kernel with ``from builder import MAIN; MAIN["build"](APP_DIR)``, where
APP_DIR is the repository root (``Path(__file__).resolve().parents[2]``) and
``builder`` lives in a separate repository. Against an *installed* numfast
neither holds: ``builder`` is absent, and APP_DIR names no engine. That is
why the artefact this repository ships had never been tested -- the suite
could not be pointed at it.

When ``numfast`` resolves outside this checkout's ``src/``, OR when the
``builder`` package cannot be imported at all (a clean CI checkout without the
separate app-builder repository), conftest:

* registers a ``builder`` stand-in whose ``MAIN["build"]`` returns this
  package's own kernel. An installed package resolves its fork root from
  ``numfast/full.toml`` beside ``numfast/_ext/``, so the application directory
  is not an input it can accept -- hence the kernel is preferred over the
  path. The stand-in rebuilds per call rather than sharing the singleton: two
  modules install a pyarrow blocker and then assert that the Arrow-less build
  refuses, and a shared kernel would quietly satisfy them with the
  Arrow-enabled one;
* leaves the modules listed in ``SOURCE_ONLY`` uncollected, and says why at the
  end of the run. Those read engine source text or import engine internals as
  top-level packages, neither of which exists in an installed wheel -- which
  does ship that source, at ``numfast/_ext/``. Repointing them is a per-module
  change; until then they are named rather than left to fail obscurely.

With the real ``builder`` package importable and a source checkout, none of
this engages: ``builder`` stays the real Builder, every module is collected,
and the run is the run that was measured before. Tests that need Builder
internals beyond ``MAIN["build"]`` request the ``real_builder`` fixture and
skip (loudly) under the stand-in instead of failing with a KeyError.
"""

import sys
from pathlib import Path

import pytest

# Test tooling: собственный _builder пакета; dev-запуск из корня репо через src/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

_CHECKOUT_SRC = (Path(__file__).resolve().parents[1] / "src").resolve()

#: Modules that need the source checkout, and the one reason each cannot run
#: against an installed package. Keyed by test module file name; empty of
#: effect in a checkout.
SOURCE_ONLY = {
    "test_agent_docs.py": (
        "reads docs/ from the checkout root"),
    "test_body_dict_lanes.py": (
        "imports engine internals as top-level packages (`Storage`)"),
    "test_doc_counters.py": (
        "reads docs/ from the checkout root"),
    "test_doc_gpu_residency.py": (
        "reads docs/ from the checkout root"),
    "test_isin_node.py": (
        "imports engine internals as top-level packages (`Drivers`)"),
    "test_join_version.py": (
        "reads the Join Extension manifest from src/"),
    "test_ops_groupby_budget_reason.py": (
        "reads src/Drivers/CPU/_lib/groupindex.py as a reference"),
    "test_ops_lookup_hash_probe.py": (
        "reads src/Drivers/CPU/_lib/native_cpu.py source text"),
    "test_spec_refs.py": (
        "reads docs/ and the error-contract text from the checkout"),
    "test_standalone_native_discovery.py": (
        "asserts the checkout's native discovery paths (src/, target/)"),
    "test_thread_safety.py": (
        "imports engine internals as top-level packages (`Drivers`)"),
    "test_unique_native_gate.py": (
        "spies on the native CPU module loaded from src/"),
    "test_calibration_guards.py": (
        "reads the Planner's routing source text (calibrate.py / planner.py)"),
    "test_calibration_profile_memo.py": (
        "imports the engine as a top-level package (`from _lib.calibrate`) "
        "and reads calibration.toml through the checkout root"),
    "test_columnar_io.py": (
        "reads the ColumnarIO Extension source text from src/Storage/"),
    "test_group_parity.py": (
        "loads numfast-native/ts-relational/test/nfix.py from the checkout"),
    "test_ir_canonical.py": (
        "imports engine internals as top-level packages (`Semantic`)"),
    "test_native_abi_handshake.py": (
        "imports the CPU driver's `_lib` as a top-level package"),
    "test_nfix_conformance.py": (
        "loads numfast-native/ts-relational/test/nfix.py from the checkout"),
    "test_rolling_native.py": (
        "loads src/Drivers/CPU/_lib/native_cpu.py by path for its reference "
        "implementation"),
    "test_sharded_selection.py": (
        "loads src/Relational/Join/_lib/native.py by path as a reference "
        "implementation"),
    "test_version_cwd_proof.py": (
        "reads the checkout's pyproject.toml / setup.py to prove version "
        "resolution"),
    "test_consumer_is_null.py": (
        "reads Extension source text from src/Semantic/TableExpr/_lib/"),
    "test_consumer_silent_regressions.py": (
        "reads Extension source text from src/Semantic/TableExpr/_lib/"),
    "test_consumer_surface.py": (
        "reads Extension source text from src/Semantic/TableExpr/_lib/"),
    "test_import_guard.py": (
        "asserts the Builder rejects source-tree cross-Extension import paths"),
    "test_ops_dict_ucs4.py": (
        "imports engine internals as top-level packages (`Storage.Dictionary`)"),
    "test_ops_filter.py": (
        "loads and compares against src/Drivers/CPU/_lib/native_cpu.py as a "
        "reference implementation"),
    "test_ops_gpu_filter.py": "reads src/Drivers/GPU/_lib/gpu.py source text",
    "test_ops_gpu_lookup.py": (
        "imports engine internals as top-level packages (`Drivers`) and reads "
        "src/Drivers/GPU/_lib/gpu.py source text"),
    "test_ops_gpu_resident_accum.py": (
        "opens src/Drivers/GPU/_lib/gpu.py at import time"),
    "test_ops_gpu_scan.py": (
        "imports engine internals as top-level packages (`Drivers`) and reads "
        "src/Drivers/GPU/_lib/gpu.py source text"),
    "test_ops_lookup.py": (
        "puts src/ on sys.path and imports `Drivers` / `Relational` / `_lib` "
        "as top-level packages"),
    "test_ops_lookup_api.py": (
        "loads src/Relational/Join/_lib/join.py as a reference implementation"),
    "test_ops_pairinsert_bitmasksweep.py": (
        "loads src/Relational/{PairInsert,BitmaskSweep}/_lib/*.py as reference "
        "implementations"),
    "test_ops_panic_safety.py": (
        "reads src/Drivers/CPU/_lib/native_cpu.py source text and imports "
        "`Drivers.CPU._lib` as a top-level package"),
    "test_ops_segmented.py": (
        "puts src/ on sys.path and imports `Relational.Segmented._lib` as a "
        "top-level package"),
    "test_ops_text_affix.py": (
        "imports the native CPU module by its bare name (`native_cpu`), which "
        "only resolves under the source-tree layout"),
    "test_planner_auto_v1.py": (
        "puts src/Runtime/Planner on sys.path and imports `_lib.calibrate` as "
        "a top-level package"),
    "test_planner_profile_validity.py": (
        "puts src/Runtime/Planner on sys.path and imports `_lib.calibrate` as "
        "a top-level package"),
    "test_release_blockers.py": (
        "asserts on engine source text (text guards over the Extension sources)"),
}


def _numfast_is_installed():
    """True when `numfast` resolves outside this checkout's src/."""
    try:
        import numfast
    except Exception:
        return False
    pkg = Path(numfast.__file__).resolve().parent
    return not pkg.is_relative_to(_CHECKOUT_SRC)


INSTALLED = _numfast_is_installed()

#: Filled by pytest_ignore_collect so the end-of-run summary can name what was
#: left out and why.
_not_collected = []


def _install_builder_stand_in():
    """`from builder import MAIN` resolves to the installed package's kernel.

    The 99 `MAIN["build"](APP_DIR)` call sites are deliberately left alone: they
    are correct against a checkout and they are the coupling being removed. Here
    they resolve to a stand-in that takes the kernel from the installed package
    instead of from an application directory that does not exist.

    Rebuilt per call, not shared: `MAIN["build"]` was a fresh build per call,
    and test_domain_lut_noarrow.py / test_ops_noarrow_fallback.py install a
    pyarrow import blocker and then assert that the Arrow-less build refuses.
    A cached kernel would hand them the Arrow-enabled one and the assertion
    would pass without testing anything.
    """
    import types

    import numfast

    def _build(*_args, **_kwargs):
        return numfast.get_kernel(fresh=True)

    mod = types.ModuleType("builder")
    mod.__doc__ = (
        "conftest stand-in for the app-builder package, active only when "
        "numfast resolves outside a source checkout. MAIN['build'] returns a "
        "freshly built kernel of the installed package; the application "
        "directory is ignored because an installed package resolves its own "
        "fork root.")
    mod.MAIN = {"build": _build}
    mod.__numfast_conftest_stand_in__ = True
    sys.modules["builder"] = mod


def _builder_importable():
    """True when the real app-builder package is on sys.path."""
    try:
        import builder  # noqa: F401
    except Exception:
        return False
    return True


#: True when `builder` is conftest's stand-in, not the real app-builder.
BUILDER_IS_STAND_IN = INSTALLED or not _builder_importable()

if BUILDER_IS_STAND_IN:
    _install_builder_stand_in()


def pytest_configure(config):
    config.addinivalue_line("markers", "fast: seconds-scale tests, default selection")
    config.addinivalue_line("markers", "heavy: memory/load tests, run only with -m heavy")
    config.addinivalue_line(
        "markers", "source_tree: needs the source checkout, not an installed package")


@pytest.fixture(scope="session")
def installed_kernel():
    """The kernel of the installed numfast package.

    Outside a checkout this is the only kernel the suite may use: it is the one
    an installed package builds from its own numfast/full.toml. Inside a
    checkout the fixture skips, so a dev run cannot silently pass against a
    stale installed wheel instead of the tree it is meant to be testing.
    """
    if not INSTALLED:
        pytest.skip("installed_kernel: numfast resolves inside this checkout")
    import numfast
    return numfast.get_kernel()


@pytest.fixture(scope="session")
def real_builder():
    """The real app-builder package, or a loud skip under the stand-in.

    Tests that need Builder internals beyond ``MAIN["build"]`` (the import
    guard, for example) cannot be satisfied by the stand-in; skipping with a
    reason is honest, a KeyError is not.
    """
    import builder
    if getattr(builder, "__numfast_conftest_stand_in__", False):
        pytest.skip(
            "needs the real app-builder package; conftest is using its "
            "stand-in because builder is not importable here")
    return builder


def pytest_ignore_collect(collection_path, config):
    """Leave the SOURCE_ONLY modules out of an installed-package run.

    They fail at import time (top-level engine imports) or read engine source
    under the checkout root, so they cannot produce a result here. They are
    not silently dropped: pytest_terminal_summary names each one.
    """
    if not INSTALLED:
        return None
    name = Path(str(collection_path)).name
    if name in SOURCE_ONLY:
        _not_collected.append(name)
        return True
    return None


def pytest_collection_modifyitems(config, items):
    if not config.option.markexpr.strip():
        skip_heavy = pytest.mark.skip(reason="heavy: run explicitly with pytest -m heavy")
        for item in items:
            if "heavy" in item.keywords:
                item.add_marker(skip_heavy)
    if not _gpu_adapter_available():
        skip_gpu = pytest.mark.skip(
            reason="no WebGPU adapter (or wgpu) on this host: GPU-dependent module "
                   "skipped; the CPU fallback tests still run")
        for item in items:
            if _module_needs_gpu(item):
                item.add_marker(skip_gpu)


#: A module needs a real GPU adapter when its source executes the GPU driver
#: or imports wgpu directly. Read once per module, not per test.
_GPU_SOURCE_MARKERS = ("gpu_execute", "import wgpu", "from wgpu", "fused_api")
_gpu_module_cache = {}
#: None = not probed yet; True/False = adapter usable.
_gpu_probe = None


def _module_needs_gpu(item):
    path = Path(str(item.fspath))
    if path.suffix != ".py":
        return False
    cached = _gpu_module_cache.get(path)
    if cached is None:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = ""
        cached = any(m in text for m in _GPU_SOURCE_MARKERS)
        _gpu_module_cache[path] = cached
    return cached


def _gpu_adapter_available():
    """Cheap probe, once per run: can a GPU-backed test actually dispatch?

    `NUMFAST_TEST_NO_GPU=1` forces the no-adapter path so the skip logic itself
    can be exercised on a GPU host.
    """
    global _gpu_probe
    if _gpu_probe is not None:
        return _gpu_probe
    import os
    if os.environ.get("NUMFAST_TEST_NO_GPU") == "1":
        _gpu_probe = False
        return False
    try:
        import wgpu  # noqa: F401
        import numfast
        caps = numfast.gpu_capabilities()
        _gpu_probe = bool(caps.get("ops"))
    except Exception:
        _gpu_probe = False
    return _gpu_probe


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    if not _not_collected:
        return
    w = terminalreporter.write_line
    w("")
    w("source_tree only -- %d module(s) not collected against an installed "
      "package:" % len(_not_collected))
    for name in sorted(_not_collected):
        w("  %-40s %s" % (name, SOURCE_ONLY[name]))

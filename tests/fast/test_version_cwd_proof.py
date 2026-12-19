# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Version resolution is cwd-proof (regression).

Defect: an installed wheel reported ``0.0.1`` when the cwd held a foreign
``numfast.egg-info`` -- ``importlib.metadata.version("numfast")`` scans
``sys.path`` (cwd first) and found the foreign metadata before the real
installation. Fix: source resolves from its own ``pyproject.toml``;
installed resolves ONLY from metadata beside the loaded ``__file__``.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SRC = str(REPO / "src")
APP_BUILDER = str(REPO.parents[0] / "app-builder")

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore

with open(REPO / "pyproject.toml", "rb") as _f:
    EXPECTED = str(tomllib.load(_f)["project"]["version"])

SNIPPET = (
    "import json, numfast as nf; "
    "print(json.dumps({'file': nf.__file__, 'version': nf.__version__, "
    "'source': nf.__version_source__}))"
)


def _run(cwd, pythonpath, extra_env=None):
    env = dict(os.environ)
    env["PYTHONPATH"] = pythonpath
    env.pop("PYTHONDONTWRITEBYTECODE", None)
    if extra_env:
        env.update(extra_env)
    p = subprocess.run(
        [sys.executable, "-s", "-c", SNIPPET],
        cwd=str(cwd), env=env, capture_output=True, text=True, timeout=300,
    )
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


def _make_stale_egginfo(where):
    egg = Path(where) / "numfast.egg-info"
    egg.mkdir(parents=True, exist_ok=True)
    (egg / "PKG-INFO").write_text(
        "Metadata-Version: 2.1\nName: numfast\nVersion: 0.0.1\n",
        encoding="utf-8",
    )
    return egg


def _make_fake_site(base, version):
    """Fake installed layout: package copy WITHOUT pyproject + dist-info."""
    site = Path(base) / "site"
    site.mkdir(parents=True, exist_ok=True)
    shutil.copytree(REPO / "src" / "numfast", site / "numfast")
    # A package copy carries no pyproject.toml; drop it if setup copied one.
    try:
        (site / "numfast" / "pyproject.toml").unlink()
    except OSError:
        pass
    di = site / ("numfast-%s.dist-info" % version)
    di.mkdir(parents=True, exist_ok=True)
    (di / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: numfast\nVersion: %s\n" % version,
        encoding="utf-8",
    )
    return site


def test_1_source_import_from_project_dir():
    got = _run(REPO, os.pathsep.join([SRC, APP_BUILDER]))
    assert got["version"] == EXPECTED, got
    assert got["source"] == "pyproject", got


def test_4and5_fake_site_ignores_cwd_egginfo(tmp_path):
    site = _make_fake_site(tmp_path / "fake", EXPECTED)
    pp = os.pathsep.join([str(site), APP_BUILDER])
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    _make_stale_egginfo(foreign)
    # (2) from the project dir itself with stale egg-info in cwd
    _make_stale_egginfo(REPO / "numfast.egg-info")
    try:
        a = _run(REPO, pp)
    finally:
        shutil.rmtree(REPO / "numfast.egg-info", ignore_errors=True)
    assert a["version"] == EXPECTED, a
    assert a["source"] == "dist-info", a
    # (3/4) same layout from a foreign cwd holding stale 0.0.1 egg-info
    b = _run(foreign, pp)
    assert b == a, (a, b)
    # (5) absence of foreign egg-info: same answer
    clean = tmp_path / "clean"
    clean.mkdir()
    c = _run(clean, pp)
    assert c == a, (a, c)


def test_6_fake_site_version_matches_dist_and_source(tmp_path):
    site = _make_fake_site(tmp_path / "fake2", EXPECTED)
    pp = os.pathsep.join([str(site), APP_BUILDER])
    got = _run(tmp_path, pp)
    assert got["version"] == EXPECTED, got
    assert got["source"] == "dist-info", got
    assert "0.0.1" not in got["version"], got


def test_absent_metadata_is_explicit(tmp_path):
    site = Path(tmp_path) / "bare"
    site.mkdir()
    shutil.copytree(REPO / "src" / "numfast", site / "numfast")
    try:
        (site / "numfast" / "pyproject.toml").unlink()
    except OSError:
        pass
    got = _run(tmp_path, os.pathsep.join([str(site), APP_BUILDER]))
    assert got["version"] == "0.0.0+unknown", got
    assert got["source"] == "unknown", got


def test_ambiguous_metadata_is_explicit(tmp_path):
    site = _make_fake_site(tmp_path / "amb", EXPECTED)
    other = site / "numfast-9.9.9.dist-info"
    other.mkdir()
    (other / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: numfast\nVersion: 9.9.9\n",
        encoding="utf-8",
    )
    got = _run(tmp_path, os.pathsep.join([str(site), APP_BUILDER]))
    assert got["version"] == "0.0.0+ambiguous", got
    assert got["source"] == "ambiguous", got


@pytest.mark.fast
def test_no_blind_importlib_fallback_in_source():
    src = (REPO / "src" / "numfast" / "__init__.py").read_text(encoding="utf-8")
    assert 'version("numfast")' not in src, "cwd-scanning fallback still present"
    # No plausible hardcoded fallback version may remain.
    assert '_FALLBACK_VERSION = "0.2.1"' not in src


@pytest.mark.fast
def test_real_wheel_import_ignores_cwd_egginfo(tmp_path):
    """Real built wheel, installed via --target, from hostile cwds.

    This is the defect's own shape: a stale ``numfast.egg-info`` (0.0.1)
    in the cwd must not move ``__version__`` off the wheel's own
    distribution version, from ANY cwd -- including the project dir.
    """
    whl_dir = tmp_path / "whl"
    whl_dir.mkdir()
    # A checkout holds the tracked Windows DLL; on a non-Windows host
    # setup.py refuses to pack it under this host's tag (by design), so ask
    # for the pure wheel. This test is about the version metadata, not the
    # native binary.
    env = dict(os.environ)
    if not sys.platform.startswith("win"):
        env["NUMFAST_WHEEL_NATIVE"] = "0"
    b = subprocess.run(
        [sys.executable, "-m", "pip", "wheel", "--no-deps", "-w",
         str(whl_dir), str(REPO)],
        capture_output=True, text=True, timeout=900, env=env,
    )
    assert b.returncode == 0, b.stderr[-2000:]
    wheels = sorted(whl_dir.glob("numfast-*.whl"))
    assert len(wheels) == 1, [p.name for p in wheels]
    target = tmp_path / "target"
    ins = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-deps",
         "--target", str(target), str(wheels[0])],
        capture_output=True, text=True, timeout=900,
    )
    assert ins.returncode == 0, ins.stderr[-2000:]
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    _make_stale_egginfo(foreign)
    pp = os.pathsep.join([str(target), APP_BUILDER])
    from_proj = _run(REPO, pp)
    from_foreign = _run(foreign, pp)
    assert from_proj == from_foreign, (from_proj, from_foreign)
    assert from_proj["version"] == EXPECTED, from_proj
    assert from_proj["source"] == "dist-info", from_proj
    assert "0.0.1" not in from_proj["version"], from_proj

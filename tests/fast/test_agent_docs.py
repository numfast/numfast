# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Agent instructions: CLI, canonical sources, packaged copies.

`python -m numfast.agent` must work from a checkout and from an
installed wheel. The packaged copies are produced by setup.py's
_vendor_agent_docs into build_lib, so the drift test really builds that
layout (into a temp dir) and compares byte for byte with the canonical
files.
"""
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAPPING = {"llms.txt": ROOT / "llms.txt",
           "AGENT_GUIDE.md": ROOT / "docs" / "AGENT_GUIDE.md",
           "AGENT_SNIPPET.md": ROOT / "docs" / "AGENT_SNIPPET.md",
           "API.md": ROOT / "docs" / "API.md",
           "KNOWN_LIMITATIONS.md": ROOT / "KNOWN_LIMITATIONS.md"}


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _run_cli(*args):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    return subprocess.run([sys.executable, "-m", "numfast.agent", *args],
                          capture_output=True, text=True, env=env,
                          timeout=300)


def test_cli_prints_entry_page_from_checkout():
    out = _run_cli()
    assert out.returncode == 0, out.stderr
    assert "NumFast" in out.stdout
    assert "python -m numfast.agent --snippet" in out.stdout


def test_cli_snippet_block():
    out = _run_cli("--snippet")
    assert out.returncode == 0, out.stderr
    assert out.stdout.startswith("## Data processing")
    assert "never silently substitute" in out.stdout.lower()


def test_cli_rejects_unknown_argument():
    out = _run_cli("--bogus")
    assert out.returncode == 2
    assert "unknown argument" in out.stderr


def test_canonical_sources_exist_and_snippet_is_markdown_block():
    for p in MAPPING.values():
        assert p.is_file(), p
    text = (ROOT / "docs" / "AGENT_SNIPPET.md").read_text(encoding="utf-8")
    assert text.count("```markdown") == 1
    assert "AGENTS.md" in text


def test_packaged_copies_match_canonical():
    # build_py writes into build_lib: build that layout for real in a
    # temp dir (setup.py _vendor_agent_docs) and compare with the canon.
    with tempfile.TemporaryDirectory() as tmp:
        # On a non-Windows host the tracked Windows DLL cannot be packed under
        # this host's tag (setup.py refuses by design); this test only checks
        # the documentation copies, so build the pure flavour there.
        env = dict(os.environ)
        if not sys.platform.startswith("win"):
            env["NUMFAST_WHEEL_NATIVE"] = "0"
        proc = subprocess.run(
            [sys.executable, "setup.py", "build_py", "--build-lib", tmp],
            cwd=ROOT, capture_output=True, text=True, timeout=900, env=env)
        assert proc.returncode == 0, proc.stderr[-2000:]
        pkg = Path(tmp) / "numfast" / "_lib" / "agent"
        for name, canon in MAPPING.items():
            shipped = pkg / name
            assert shipped.is_file(), f"missing from build_lib: {name}"
            assert _sha(shipped) == _sha(canon), f"drift: {name}"

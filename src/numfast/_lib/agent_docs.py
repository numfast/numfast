# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Read the agent instructions shipped inside the package.

The canonical sources live at the repository root (`llms.txt`) and in
`docs/` (`AGENT_GUIDE.md`, `AGENT_SNIPPET.md`); `setup.py` copies them
into `numfast/_lib/agent/` when building the wheel. From a source
checkout (no build step) this module falls back to the repo paths, so
`python -m numfast.agent` works in both cases.
"""
import sys
from pathlib import Path

DOCS = ("llms.txt", "AGENT_GUIDE.md", "AGENT_SNIPPET.md")


def _repo_root():
    # src/numfast/_lib/agent_docs.py -> src/numfast/_lib -> src/numfast
    # -> src -> <repo root>
    return Path(__file__).resolve().parents[3]


def _package_dir():
    try:
        from importlib import resources
        base = resources.files("numfast._lib").joinpath("agent")
        return Path(str(base))
    except (ImportError, ModuleNotFoundError, TypeError):
        return None


def read(name):
    """Return the text of one agent doc (package copy first, else repo)."""
    pkg = _package_dir()
    if pkg is not None and (pkg / name).is_file():
        return (pkg / name).read_text(encoding="utf-8")
    root = _repo_root()
    cand = root / name if name == "llms.txt" else root / "docs" / name
    if cand.is_file():
        return cand.read_text(encoding="utf-8")
    raise FileNotFoundError(
        f"agent doc {name!r} not found in the package data nor at {cand}")


def snippet():
    """The copyable AGENTS.md block from AGENT_SNIPPET.md."""
    text = read("AGENT_SNIPPET.md")
    start = text.find("```markdown")
    end = text.find("```", start + len("```markdown"))
    if start < 0 or end < 0:
        return text
    return text[start + len("```markdown"):end].strip() + "\n"


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--snippet":
        sys.stdout.write(snippet())
        return 0
    if argv and argv[0] in ("-h", "--help"):
        print("usage: python -m numfast.agent [--snippet]\n\n"
              "  (no args)   print the entry page and where the full guide is\n"
              "  --snippet   print the copyable AGENTS.md block")
        return 0
    if argv:
        print(f"unknown argument {argv[0]!r}; use --snippet or --help",
              file=sys.stderr)
        return 2
    sys.stdout.write(read("llms.txt"))
    print()
    pkg = _package_dir()
    installed = pkg is not None and (pkg / "AGENT_GUIDE.md").is_file()
    if installed:
        print(f"Shipped docs directory: {pkg}")
        print("If you installed from PyPI, ignore the checkout commands "
              "above: they refer to the source repository.")
    else:
        print("Full guide: numfast/docs/AGENT_GUIDE.md (source checkout).")
    print("Copyable snippet for your project's AGENTS.md: "
          "python -m numfast.agent --snippet")
    return 0

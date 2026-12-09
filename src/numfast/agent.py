# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Agent entry point: `python -m numfast.agent`.

Prints the agent instructions that ship inside the package
(llms.txt, the AGENT_GUIDE pointer, and the copyable snippet).
`--snippet` prints only the snippet block.
"""
from ._lib.agent_docs import main

if __name__ == "__main__":
    raise SystemExit(main())

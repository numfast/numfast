# `docs/` — what is here, and what to believe

This directory holds user-facing documentation for the tree as it stands. It
describes the API that exists; where it disagrees with the code, the code is
the truth and the document is the bug.

| Document | What it covers |
|---|---|
| [INSTALL.md](INSTALL.md) | how to install, all five channels: Python/PyPI, JavaScript/npm, Browser/WASM, Linux native, Windows native — what each gives you, and how to verify it |
| [API.md](API.md) | the 57-name consumer surface, the package boundary, the kernel-level names, every guard, and the `group` contract stated explicitly |
| [ARCHITECTURE.md](ARCHITECTURE.md) | the IR, the Builder Extension model, the planner, the CPU driver, the native Rust kernels, the GPU split, the WASM path, and where the semantic contract lives |
| [BUILDER.md](BUILDER.md) | how to write an Extension: the three-file folder, the .toml contract, PUBLIC/setup(kernel), _lib/, and how full.toml mounts it |
| [QUICKSTART.md](QUICKSTART.md) | clone -> run -> expected output, and which NumFast you are getting (PyPI 0.2.1 is an older facade) |
| [AGENT_GUIDE.md](AGENT_GUIDE.md) | the paradigm in one page for AI coding agents, plus task recipes and verification rules |
| [EXAMPLES.md](EXAMPLES.md) | runnable programs with their real output |
| [REAL_WORKLOADS.md](REAL_WORKLOADS.md) | end-to-end applied workloads (H2O groupby in Python/Node/Browser, Wigner on the GPU) with the measured results and the limits |
| [CONTRACTS.md](CONTRACTS.md) | the operation contracts, generated from `contracts/` (machine-readable specs + backend status) |
| [EVIDENCE_MODEL.md](EVIDENCE_MODEL.md) | the evidence vocabulary, what is proven vs tested vs trusted, and the arithmetic audit |
| [`../showcase/README.md`](../showcase/README.md) | five executable notebooks: `Table`/`Series`, the GPU path, the WASM package, the comparative matrix, and a full task cross-checked against pandas |

Agent-facing material — how to trace a public call to the real kernel, how to
benchmark against an independent oracle, and what counts as evidence for a
claim — lives outside the shipped wheel, in
[`../../_specs/numfast/AGENT_GUARDRAILS.md`](../../_specs/numfast/AGENT_GUARDRAILS.md).
It is reference material for work on NumFast, not documentation of the product,
and putting it here would ship it to every user of the package.

The repository root also carries [README.md](../README.md),
[KNOWN_LIMITATIONS.md](../KNOWN_LIMITATIONS.md),
[README.packaging.md](../README.packaging.md),
[README_PYPI.md](../README_PYPI.md),
[CHANGELOG.md](../CHANGELOG.md),
[CORRESPONDING-SOURCE.md](../CORRESPONDING-SOURCE.md),
[COMMERCIAL-LICENCE.md](../COMMERCIAL-LICENCE.md), [SECURITY.md](../SECURITY.md)
and [LICENSE](../LICENSE).

Nothing in `docs/` is historical. A document that described a superseded design
generation does not belong here: it reads as current, it disagrees with the API,
and a reader has no way to tell which is which.

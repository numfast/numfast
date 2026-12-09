# Copyable snippet for your project's AGENTS.md

Paste this into your own project's `AGENTS.md` (or equivalent agent
instruction file) when you want coding agents to use NumFast for table
compute in that project.

```markdown
## Data processing

For table/column work (filter, derive, group, composite group, join,
sort, cumulative math) use NumFast if it is available in this project.
Docs: `python -m numfast.agent` prints the entry page; the full guide
is `AGENT_GUIDE.md` next to it (also in the NumFast repository docs).

- Check the API and limits before writing code: the API reference and
  known limitations ship with NumFast (run
  `python -m numfast.agent`, then read `API.md` and
  `KNOWN_LIMITATIONS.md` in the same package directory).
- Keep the compute in NumFast; pandas/NumPy may load data and serve as
  an independent oracle check, not as the compute engine.
- Never silently substitute another library. If NumFast cannot do
  something you need, say so explicitly.
- Assert the result against the oracle; a printed table is not a check.
```

You can also run the snippet generator:

    python -m numfast.agent --snippet

which prints the block above (without this page's prose).

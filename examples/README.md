# examples/

Runnable examples.

Run them from the repository root with `PYTHONPATH=<repo>/src` alone
(nothing else from the repository is needed):

```bash
export PYTHONPATH="<repo>/src"     # PowerShell: $env:PYTHONPATH="<repo>/src"
python examples/quickstart.py
```

| File | What it is | State |
|---|---|---|
| [`quickstart.py`](quickstart.py) | the smallest NumFast program that produces a real result: group, sort, and assert agreement with pandas | **runs clean — start here** |
| [`quickstart_join.py`](quickstart_join.py) | join two tables on a key, derive a column, composite group, assert against pandas | **runs clean** |
| [`app_aggregate.py`](app_aggregate.py) | a complete little app: CSV in, grouped CSV out, oracle-checked before writing | **runs clean** |
| [`app_revenue_pipeline.py`](app_revenue_pipeline.py) | a complete applied task: 200k orders joined to a catalogue, revenue grouped by (region, product), written to CSV after an oracle assertion | **runs clean** |
| [`end_to_end.py`](end_to_end.py) | one complete program: filter, derive, group, sort, verified against pandas | **runs clean** |

The development microbenchmarks that used to sit here are gone; none of them
was quotable, and three of them could not even run as committed.

Rule of the directory: new demos go here, not into the repository root and not
into `src/`. A file whose numbers may be quoted belongs in an organisation
benchmark repository, published alongside its input data and the command that
produced it — not here, where neither can travel.

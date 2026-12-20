# Pre-rebaseline golden bytes (evidence, not an oracle)

These two files are the golden snapshots as they were written before the
format identity was rebaselined to NFS v1. Their magic, major version and
footer `format`/`format_version`/`min_reader` fields name the pre-release
identity; every data page is the same as the current golden.

They exist only so `benchmarks/s21_storage/analyze_golden_rebaseline.py`
can prove, byte by byte, that the rebaseline changed identity fields and
nothing else:

    python benchmarks/s21_storage/analyze_golden_rebaseline.py

Do not read them with the current reader (it refuses the old magic by
design) and do not use them as expected values - the `.expected.json` next
to the current goldens is the oracle.

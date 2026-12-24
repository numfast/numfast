"""Answer the messy-table NULL/duplicate questions with NumFast."""

import numfast as nf


_SCHEMA = {
    "k": "int32",
    "v": "float64",
    "opt": "float64",
    "tag": "text",
    "const": "int32",
    "all_null": "float64",
}


def _null_count(table, name):
    app = nf.app()
    return int(table.query().filter(app.c(name).is_null()).nrows())


def _is_constant(table, name, logical, non_null_count, rows):
    if non_null_count == 0:
        return False
    if logical in ("float32", "float64"):
        # nf.unique only accepts int32/int64 keys; use exact min == max for floats.
        q_min = table.query()
        q_max = table.query()
        mn = q_min.reduce("min", name)
        mx = q_max.reduce("max", name)
        return bool(mn == mx)
    distinct = int(nf.unique(table.column(name))["ng"])
    return distinct == 1


def run(ctx):
    path = ctx["paths"]["nulls"]
    table = nf.from_csv(path, schema=_SCHEMA)
    app = nf.app()
    names = list(table.names)
    rows = int(table.query().nrows())

    # Rows minus distinct values of k, using nf.unique.
    distinct_k = int(nf.unique(table.column("k"))["ng"])
    duplicate_k_rows = rows - distinct_k

    # Rows minus distinct (k, tag) tuples after declaring NULL tags with fill_null.
    # The CSV reader maps an empty field to NULL, so "" cannot be a valid tag value.
    composite_chain = table.query().derive(
        "__tag_filled", app.c("tag").fill_null("")
    )
    composite_groups = composite_chain.group(
        ["k", "__tag_filled"], {"k": "count"}
    )
    distinct_composite = int(composite_groups.nrows())
    composite_duplicate_rows = rows - distinct_composite

    null_counts = {}
    for name in names:
        count = _null_count(table, name)
        if count > 0:
            null_counts[name] = count

    all_null_columns = sorted(
        name for name in names if null_counts.get(name, 0) == rows
    )

    constant_columns = []
    for name in names:
        logical = table.schema[name].get("logical")
        non_null = rows - null_counts.get(name, 0)
        if _is_constant(table, name, logical, non_null, rows):
            constant_columns.append(name)
    constant_columns = sorted(constant_columns)

    # Exact row-level duplicate counting across all columns is not expressible
    # through the public API: group refuses NULL key columns, composite group
    # rejects float64 keys, and nf.unique is a single-series operation.
    try:
        table.query().group(["k", "tag"], {"k": "count"})
    except ValueError as exc:
        null_refusal = str(exc)
    else:
        null_refusal = "group: key column has NULL rows; NULL keys are refused"

    why = (
        "The public API cannot express a full-row distinct/group count: "
        + null_refusal
        + " Composite group also rejects float64 keys, and nf.unique accepts "
        "only one int32/int64 Series, so there is no NULL-safe row-level "
        "duplicate operation over all columns (including float columns and "
        "the all-NULL column)."
    )

    answer = {
        "duplicate_k_rows": int(duplicate_k_rows),
        "composite_duplicate_rows": int(composite_duplicate_rows),
        "all_null_columns": all_null_columns,
        "null_counts": null_counts,
        "constant_columns": constant_columns,
        "full_row_duplicates": None,
        "full_row_duplicates_unsupported": True,
        "why": why,
    }
    return {"table": None, "answer": answer}

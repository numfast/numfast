import pandas as pd
import numfast as nf


def _temp_name(existing, base="_nf_isnull_tmp"):
    name = base
    i = 0
    while name in existing:
        i += 1
        name = f"{base}_{i}"
    return name


def _null_count(table, column, temp_name):
    app = nf.app()
    return int(
        table.query()
        .derive(temp_name, app.c(column).is_null().cast("int32"))
        .reduce("sum", temp_name)
    )


def _is_constant_column(table, column, null_count):
    nrows = table.query().nrows()
    valid_count = nrows - null_count
    if valid_count <= 0:
        return False

    logical = table.schema[column]["logical"]
    if logical in ("float32", "float64"):
        app = nf.app()
        filtered = table.query().filter(app.c(column).is_null().not_())
        lo = filtered.reduce("min", column)
        hi = filtered.reduce("max", column)
        return bool(lo == hi)

    unique_result = nf.unique(table.column(column))
    return int(unique_result["ng"]) == 1


def run(ctx):
    source_path = ctx["paths"]["nulls"]
    frame = pd.read_csv(source_path)
    table = nf.from_pandas(frame)

    nrows = int(table.query().nrows())

    k_unique = nf.unique(table.column("k"))
    distinct_k = int(k_unique["ng"])
    duplicate_k_rows = nrows - distinct_k

    app = nf.app()
    tag_filled_name = _temp_name(table.names, "_nf_tag_filled")
    grouped = (
        table.query()
        .derive(tag_filled_name, app.c("tag").fill_null("__NF_NULL__"))
        .group(["k", tag_filled_name], {"k": "count"})
        .compile()
    )
    distinct_k_tag = int(len(grouped.to_pandas()))
    composite_duplicate_rows = nrows - distinct_k_tag

    null_counts = {}
    all_null_columns = []
    constant_columns = []
    for column in table.names:
        tname = _temp_name(table.names, "_nf_isnull_tmp")
        count = _null_count(table, column, tname)
        if count > 0:
            null_counts[column] = count
        if count == nrows:
            all_null_columns.append(column)
        if _is_constant_column(table, column, count):
            constant_columns.append(column)

    answer = {
        "duplicate_k_rows": int(duplicate_k_rows),
        "composite_duplicate_rows": int(composite_duplicate_rows),
        "all_null_columns": sorted(all_null_columns),
        "null_counts": null_counts,
        "constant_columns": sorted(constant_columns),
        "full_row_duplicates": None,
        "full_row_duplicates_unsupported": True,
        "why": (
            "group refuses NULL keys: 'group: key column ... has ... NULL rows; "
            "NULL keys are silently dropped', so exact full-row duplicate counting "
            "cannot group rows containing NULL values; after declaring NULL tags "
            "with fill_null, composite group still refuses float64 key columns "
            "('v', 'opt') because v1 composite keys must be integer, timestamp or text."
        ),
    }
    return {"table": None, "answer": answer}

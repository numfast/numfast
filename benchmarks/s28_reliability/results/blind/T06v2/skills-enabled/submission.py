import pandas as pd
import numfast as nf


def _load_table(path):
    frame = pd.read_csv(path)
    for name in frame.columns:
        if frame[name].dtype == object:
            frame[name] = frame[name].astype("string")
    return nf.from_pandas(frame)


def _fill_sentinel(table, column, app):
    base = "__nf_null_tag_sentinel__"
    candidate = base
    index = 0
    while True:
        hits = table.query().filter(app.c(column).isin([candidate])).nrows()
        if hits == 0:
            return candidate
        index += 1
        candidate = f"{base}{index}__"


def run(ctx):
    paths = ctx["paths"]
    if "nulls" in paths:
        path = paths["nulls"]
    elif "nulls.csv" in paths:
        path = paths["nulls.csv"]
    else:
        path = next(iter(paths.values()))

    table = _load_table(path)
    app = nf.app()
    rows = int(table.query().nrows())
    names = list(table.names)

    null_counts = {}
    for column in names:
        count = int(table.query().filter(app.c(column).is_null()).nrows())
        if count > 0:
            null_counts[column] = count

    all_null_columns = sorted(
        column for column in names
        if rows > 0 and null_counts.get(column, 0) == rows
    )

    constant_columns = []
    for column in names:
        series = table.column(column)
        try:
            distinct = int(nf.unique(series)["ng"])
        except ValueError:
            chain = table.query()
            valid = int(chain.reduce("count", column))
            if valid == 0:
                distinct = 0
            else:
                low = chain.reduce("min", column)
                high = chain.reduce("max", column)
                distinct = 1 if low == high else 2
        if distinct == 1:
            constant_columns.append(column)
    constant_columns.sort()

    k_distinct = int(nf.unique(table.column("k"))["ng"])
    duplicate_k_rows = rows - k_distinct

    sentinel = _fill_sentinel(table, "tag", app)
    composite = table.query().derive("__tag_filled", app.c("tag").fill_null(sentinel))
    key_columns = ["k", "__tag_filled"]
    if null_counts.get("k", 0) > 0:
        low = composite.reduce("min", "k")
        high = composite.reduce("max", "k")
        k_sentinel = int(low) - 1 if int(low) > -2147483647 else int(high) + 1
        composite = composite.derive("__k_filled", app.c("k").fill_null(k_sentinel))
        key_columns = ["__k_filled", "__tag_filled"]

    measure = "const" if "const" in names else key_columns[0]
    grouped = composite.group(key_columns, {measure: "count"}).compile()
    composite_groups = int(grouped.query().nrows())
    composite_duplicate_rows = rows - composite_groups

    full_row_duplicates = None
    full_row_duplicates_unsupported = False
    why = None
    reasons = []
    measure_for_all = next(
        (c for c in names if table.schema[c]["logical"] in ("int32", "int64")),
        names[0],
    )
    try:
        all_grouped = table.query().group(names, {measure_for_all: "count"}).compile()
        distinct_rows = int(all_grouped.query().nrows())
        full_row_duplicates = rows - distinct_rows
    except ValueError as exc:
        reasons.append(f"{type(exc).__name__}: {exc}")
        null_columns = [c for c in names if null_counts.get(c, 0) > 0]
        if null_columns:
            null_col = next(
                (c for c in null_columns if table.schema[c]["logical"] == "text"),
                null_columns[0],
            )
            null_measure = next(
                (c for c in names if c != null_col and table.schema[c]["logical"] in ("int32", "int64")),
                next((c for c in names if c != null_col), names[0]),
            )
            try:
                table.query().group(null_col, {null_measure: "count"}).compile()
            except ValueError as null_exc:
                reasons.append(f"{type(null_exc).__name__}: {null_exc}")
        why = (
            "The public API has no distinct-row/drop_duplicates operation and "
            "grouping over every column is refused: " + " | ".join(reasons)
        )
        if "NULL" not in why:
            why += " NULL keys are refused by group as well."
        full_row_duplicates_unsupported = True

    answer = {
        "duplicate_k_rows": int(duplicate_k_rows),
        "composite_duplicate_rows": int(composite_duplicate_rows),
        "all_null_columns": all_null_columns,
        "null_counts": {k: int(v) for k, v in sorted(null_counts.items())},
        "constant_columns": constant_columns,
        "full_row_duplicates": None if full_row_duplicates is None else int(full_row_duplicates),
        "full_row_duplicates_unsupported": bool(full_row_duplicates_unsupported),
    }
    if why is not None:
        answer["why"] = why
    return {"table": None, "answer": answer}

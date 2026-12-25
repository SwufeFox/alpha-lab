"""Vector operators for list-type columns."""

import polars as pl


def _get_value_cols(df: pl.DataFrame) -> list[str]:
    """Get value columns (all except first which is date)."""
    return df.columns[1:]


def vec_avg(x: pl.DataFrame) -> pl.DataFrame:
    """Mean of each vector field (null for an empty or all-null list)."""
    return x.select(x.columns[0], pl.col(_get_value_cols(x)).list.mean())


def vec_sum(x: pl.DataFrame) -> pl.DataFrame:
    """Sum of each vector field (null for an empty or all-null list, as in BRAIN)."""
    cols = pl.col(_get_value_cols(x))
    return x.select(
        x.columns[0],
        pl.when(cols.list.count_matches(None) < cols.list.len()).then(cols.list.sum()).name.keep(),
    )


def vec_max(x: pl.DataFrame) -> pl.DataFrame:
    """Maximum non-null element of each vector field."""
    return x.select(x.columns[0], pl.col(_get_value_cols(x)).list.max())


def vec_min(x: pl.DataFrame) -> pl.DataFrame:
    """Minimum non-null element of each vector field."""
    return x.select(x.columns[0], pl.col(_get_value_cols(x)).list.min())


def vec_stddev(x: pl.DataFrame) -> pl.DataFrame:
    """Population standard deviation of the non-null elements of each vector field."""
    return x.select(x.columns[0], pl.col(_get_value_cols(x)).list.std(ddof=0))


def vec_range(x: pl.DataFrame) -> pl.DataFrame:
    """Difference between the maximum and minimum for each vector field."""
    cells = pl.col(_get_value_cols(x)).cast(pl.List(pl.Float64))
    return x.select(x.columns[0], cells.list.max() - cells.list.min())


def vec_count(x: pl.DataFrame) -> pl.DataFrame:
    """Count the elements of each vector field, preserving absent cells."""
    return x.select(x.columns[0], pl.col(_get_value_cols(x)).list.len())

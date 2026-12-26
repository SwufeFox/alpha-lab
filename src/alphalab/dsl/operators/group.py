"""Group operators for wide tables.

All operators work on groups defined by a separate group DataFrame:
- First column (date) is unchanged
- Operations applied within groups across symbols at each date

Uses numba-optimized row-wise operations for performance. Non-finite inputs (+-inf) in values and weights are
missing, like null/NaN: excluded from the group statistics and NaN where a missing input gives NaN.
"""

import os

import numpy as np
import polars as pl

from alphalab.dsl.operators._elementwise import reconstruct_int64
from alphalab.dsl.operators.cross_sectional import finite_values
from alphalab.dsl.operators._numba_kernels import (
    factorize_float64_bits,
    GROUP_BACKFILL_CELL_BYTES,
    GROUP_BACKFILL_DEFAULT_TABLE_BYTES,
    GROUP_BACKFILL_MIN_GROUPS,
    group_backfill_kernel,
    group_cartesian_product_f_order,
    group_extreme_rows,
    group_mean_rows,
    group_neutralize_rows,
    group_rank_gauss_rows,
    group_rank_rows,
    group_robust_zscore_rows,
    group_scale_rows,
    group_zscore_rows,
    transpose_c_to_f_float64,
)
from alphalab.dsl.validation import validate_int_param, validate_same_height

MAX_GROUP_BACKFILL_GROUPS_MIN = GROUP_BACKFILL_MIN_GROUPS
# Prefix-table budget (cum_sum + cum_count); ALPHALAB_GROUP_BACKFILL_MAX_MIB overrides it (e.g. lower on the 3 GB server).
MAX_GROUP_BACKFILL_TABLE_BYTES = (
    int(os.environ["ALPHALAB_GROUP_BACKFILL_MAX_MIB"]) * 1024 * 1024
    if os.environ.get("ALPHALAB_GROUP_BACKFILL_MAX_MIB")
    else GROUP_BACKFILL_DEFAULT_TABLE_BYTES
)


def _validate_group_backfill_cardinality(n_rows: int, n_cols: int, n_groups: int) -> None:
    """Reject high-cardinality group inputs that would allocate excessive prefix tables."""
    max_groups = max(n_cols, MAX_GROUP_BACKFILL_GROUPS_MIN)
    if n_groups > max_groups:
        raise ValueError(
            f"group_backfill group cardinality ({n_groups:,}) exceeds maximum allowed ({max_groups:,}); "
            "use a categorical or bucketed group field instead of a continuous series"
        )
    table_bytes = GROUP_BACKFILL_CELL_BYTES * (n_rows + 1) * n_groups
    if table_bytes > MAX_GROUP_BACKFILL_TABLE_BYTES:
        raise ValueError(
            f"group_backfill prefix table ({table_bytes / (1024 * 1024):.1f} MiB for "
            f"{n_rows}x{n_groups}) exceeds {MAX_GROUP_BACKFILL_TABLE_BYTES // (1024 * 1024)} MiB budget; "
            "use a lower-cardinality group field"
        )


def _get_value_cols(df: pl.DataFrame) -> list[str]:
    """Get value columns (all except first which is date)."""
    return df.columns[1:]


def _dense_codes(group: pl.DataFrame) -> np.ndarray:
    """Group ids as dense int32 codes 0..K-1 (null/NaN -> -1).

    The kernels size their per-row buffers by the largest code, so raw ids (8-digit GICS codes) are factorized
    first: allocation then scales with the number of distinct groups, not the code values.
    """
    if group.width == 0 or group.height == 0:
        return np.empty(group.shape, dtype=np.int32)
    if any(dt in (pl.Utf8, pl.Categorical) or isinstance(dt, pl.Enum) for dt in group.dtypes):
        # Dense-rank all labels as one Series (column-major) so codes follow sorted label order and are identical
        # on every call; a shared Categorical table filled by parallel per-column casts is thread-timing dependent.
        flat = pl.concat([group.get_column(c).cast(pl.Utf8).alias("g") for c in group.columns], rechunk=True)
        codes = (flat.rank("dense").cast(pl.Int64) - 1).fill_null(-1).to_numpy()
        return np.ascontiguousarray(codes.reshape(group.shape, order="F"), dtype=np.int32)
    if all(dt == pl.Float64 for dt in group.dtypes):
        raw = group.to_numpy(order="c")
    else:
        raw = group.select(pl.all().cast(pl.Float64)).to_numpy(order="c")
    flat = np.ascontiguousarray(raw, dtype=np.float64).ravel()
    return factorize_float64_bits(flat.view(np.uint64)).reshape(raw.shape, order="C")


def _aligned_codes(group: pl.DataFrame, value_cols: list[str], *, expected_height: int | None = None) -> np.ndarray:
    """Encode group labels after aligning to the requested security columns."""
    if expected_height is not None and group.height != expected_height:
        raise ValueError(
            f"group inputs must have the same number of rows ({expected_height} vs {group.height})"
        )
    key, *group_cols = group.columns
    if group_cols == value_cols:
        aligned = group.drop(key)
    else:
        have = set(group_cols)
        aligned = group.select(
            pl.col(key), *[pl.col(c) if c in have else pl.lit(None).alias(c) for c in value_cols]
        ).drop(key)
    return _dense_codes(aligned)


def _align_and_extract(
    x: pl.DataFrame, group: pl.DataFrame,
) -> tuple[np.ndarray, np.ndarray, str, list[str]]:
    validate_same_height(x, group, "group inputs")
    date_col, *value_cols = x.columns
    return finite_values(x, value_cols, order="c"), _aligned_codes(group, value_cols, expected_height=x.height), date_col, value_cols


def _rebuild_dataframe(
    result: np.ndarray,
    x: pl.DataFrame,
    date_col: str,
    value_cols: list[str],
    *,
    nan_to_null: bool = False,
) -> pl.DataFrame:
    """Rebuild DataFrame from numpy result array."""
    if not value_cols:
        return x.select(date_col)
    if result.flags.f_contiguous:
        f_result = result
    elif result.dtype == np.float64 and result.ndim == 2 and result.flags.c_contiguous:
        f_result = transpose_c_to_f_float64(result).T
    else:
        f_result = np.asfortranarray(result)
    return pl.DataFrame(
        f_result, schema=value_cols, orient="row", nan_to_null=nan_to_null,
    ).insert_column(0, x[date_col])


def group_min(x: pl.DataFrame, group: pl.DataFrame) -> pl.DataFrame:
    """Return the row's minimum finite value for each group member."""
    values, groups, date_col, cols = _align_and_extract(x, group)
    return _rebuild_dataframe(group_extreme_rows(values, groups, True), x, date_col, cols)


def group_max(x: pl.DataFrame, group: pl.DataFrame) -> pl.DataFrame:
    """Return the row's maximum finite value for each group member."""
    values, groups, date_col, cols = _align_and_extract(x, group)
    return _rebuild_dataframe(group_extreme_rows(values, groups, False), x, date_col, cols)


def group_cartesian_product(g1: pl.DataFrame, g2: pl.DataFrame) -> pl.DataFrame:
    """Encode the pair of group labels at each instrument and date."""
    date_series = g1.to_series(0)
    if not date_series.equals(g2.to_series(0)):
        raise ValueError("group_cartesian_product requires matching dates")
    cols = _get_value_cols(g1)
    if not cols:
        return g1
    if g1.height == 0:
        return reconstruct_int64(date_series, cols, np.empty((len(cols), 0), dtype=np.int64))
    g2_cols = _get_value_cols(g2)
    if g2_cols == cols:
        second = g2.drop(g2.columns[0])
    else:
        have = set(g2_cols)
        second = g2.with_columns([pl.lit(None).alias(c) for c in cols if c not in have]).select(cols)
    a, b = _dense_codes(g1.drop(g1.columns[0])), _dense_codes(second)
    out, valid_bits, null_counts = group_cartesian_product_f_order(a, b)
    return reconstruct_int64(date_series, cols, out, valid_bits, null_counts)


def group_neutralize(x: pl.DataFrame, group: pl.DataFrame) -> pl.DataFrame:
    """Subtract group mean from each value.

    Args:
        x: Wide DataFrame with date + symbol columns
        group: Wide DataFrame with group assignments (same shape as x)

    Returns:
        Wide DataFrame with group-neutralized values
    """
    values, groups, date_col, value_cols = _align_and_extract(x, group)
    result = group_neutralize_rows(values, groups)
    return _rebuild_dataframe(result, x, date_col, value_cols)


def group_zscore(x: pl.DataFrame, group: pl.DataFrame) -> pl.DataFrame:
    """Z-score within groups: (x - group_mean) / group_std.

    Args:
        x: Wide DataFrame with date + symbol columns
        group: Wide DataFrame with group assignments (same shape as x)

    Returns:
        Wide DataFrame with group z-scored values
    """
    values, groups, date_col, value_cols = _align_and_extract(x, group)
    result = group_zscore_rows(values, groups)
    return _rebuild_dataframe(result, x, date_col, value_cols)


def group_scale(x: pl.DataFrame, group: pl.DataFrame) -> pl.DataFrame:
    """Min-max scale within groups to [0, 1].

    Args:
        x: Wide DataFrame with date + symbol columns
        group: Wide DataFrame with group assignments (same shape as x)

    Returns:
        Wide DataFrame with group-scaled values in [0, 1]
    """
    values, groups, date_col, value_cols = _align_and_extract(x, group)
    result = group_scale_rows(values, groups)
    return _rebuild_dataframe(result, x, date_col, value_cols)


def group_rank(x: pl.DataFrame, group: pl.DataFrame) -> pl.DataFrame:
    """Rank within groups, normalized to [0, 1].

    Single-member groups return 0.5.

    Args:
        x: Wide DataFrame with date + symbol columns
        group: Wide DataFrame with group assignments (same shape as x)

    Returns:
        Wide DataFrame with group rank values in [0, 1]
    """
    values, groups, date_col, value_cols = _align_and_extract(x, group)
    result = group_rank_rows(values, groups)
    return _rebuild_dataframe(result, x, date_col, value_cols)


def group_rank_gauss(
    x: pl.DataFrame,
    group: pl.DataFrame,
    method: str = "blom",
) -> pl.DataFrame:
    """Within-group tie-averaged normal quantile (Blom by default).

    Single-member groups return 0.0; missing values or missing group labels return NaN.

    Args:
        x: Wide DataFrame with date + symbol columns
        group: Wide DataFrame with group assignments (same shape as x)
        method: ``"blom"`` (default) or ``"vdw"`` / ``"van_der_waerden"``

    Returns:
        Wide DataFrame with within-group Gaussian normal scores
    """
    method_map = {"blom": 0, "vdw": 1, "van_der_waerden": 1}
    if method not in method_map:
        raise ValueError(f"Unknown method: {method!r}. Expected 'blom', 'vdw', or 'van_der_waerden'.")
    values, groups, date_col, value_cols = _align_and_extract(x, group)
    result = group_rank_gauss_rows(values, groups, method_map[method])
    return _rebuild_dataframe(result, x, date_col, value_cols)


def group_robust_zscore(
    x: pl.DataFrame,
    group: pl.DataFrame,
    limit: float = 3.0,
) -> pl.DataFrame:
    """Within-group MAD robust z-score with IQR -> std -> 0 fallback and +/-limit clipping.

    Single-member or constant groups return 0.0; missing values or missing group labels return NaN.

    Args:
        x: Wide DataFrame with date + symbol columns
        group: Wide DataFrame with group assignments (same shape as x)
        limit: Symmetric clipping bound (default: 3.0; 0 disables clipping)

    Returns:
        Wide DataFrame with within-group robust z-scored values
    """
    limit_f = float(limit)
    if np.isnan(limit_f) or limit_f < 0.0:
        raise ValueError(f"limit must be non-negative, got: {limit}")
    values, groups, date_col, value_cols = _align_and_extract(x, group)
    result = group_robust_zscore_rows(values, groups, limit_f)
    return _rebuild_dataframe(result, x, date_col, value_cols)


def group_mean(
    x: pl.DataFrame,
    weight: pl.DataFrame | float,
    group: pl.DataFrame,
) -> pl.DataFrame:
    """Weighted mean within groups.

    Computes sum(x * weight) / sum(weight) for each group.

    Args:
        x: Wide DataFrame with date + symbol columns
        weight: Wide DataFrame with weights (same shape as x), or a constant (BRAIN's ``group_mean(x, 1, g)``)
        group: Wide DataFrame with group assignments (same shape as x)

    Returns:
        Wide DataFrame with weighted group means (broadcast to all members)
    """
    validate_same_height(x, group, "group inputs")
    if isinstance(weight, pl.DataFrame):
        validate_same_height(x, weight, "group_mean weight")
    date_col = x.columns[0]
    value_cols = _get_value_cols(x)

    # Extract aligned arrays
    values = finite_values(x, value_cols, order="c")
    if isinstance(weight, (int, float)):
        weights = np.full(values.shape, float(weight) if np.isfinite(weight) else np.nan)
    else:
        weights = finite_values(weight, value_cols, order="c")

    groups = _aligned_codes(group, value_cols, expected_height=x.height)

    result = group_mean_rows(values, weights, groups)
    return _rebuild_dataframe(result, x, date_col, value_cols)


def group_backfill(
    x: pl.DataFrame,
    group: pl.DataFrame,
    d: int,
    std: float = 4.0,
) -> pl.DataFrame:
    """Fill NaN with winsorized group mean over d days.

    For each NaN, looks back up to d days and computes the winsorized
    mean of non-NaN group values. If all values in the lookback window
    are NaN, keeps NaN.

    Args:
        x: Wide DataFrame with date + symbol columns
        group: Wide DataFrame with group assignments (same shape as x)
        d: Number of days to look back
        std: Number of standard deviations for winsorization (default: 4.0)

    Returns:
        Wide DataFrame with NaN values filled
    """
    d_int = validate_int_param(d, min_value=1, type_error="rolling window must be positive")
    validate_same_height(x, group, "group inputs")
    d = min(d_int, max(x.height, 1))
    date_col, *value_cols = x.columns
    values = finite_values(x, value_cols, order="c")
    groups = _aligned_codes(group, value_cols, expected_height=x.height)
    n_groups = int(groups.max(initial=-1)) + 1
    if n_groups == 0:
        return _rebuild_dataframe(values, x, date_col, value_cols, nan_to_null=True)
    _validate_group_backfill_cardinality(groups.shape[0], groups.shape[1], n_groups)
    result = group_backfill_kernel(
        values, groups, d, std, MAX_GROUP_BACKFILL_GROUPS_MIN,
        MAX_GROUP_BACKFILL_TABLE_BYTES // GROUP_BACKFILL_CELL_BYTES,
    )
    return _rebuild_dataframe(result, x, date_col, value_cols, nan_to_null=True)

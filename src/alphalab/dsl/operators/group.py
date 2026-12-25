"""Group operators for wide tables.

All operators work on groups defined by a separate group DataFrame:
- First column (date) is unchanged
- Operations applied within groups across symbols at each date

Uses numba-optimized row-wise operations for performance. Non-finite inputs (+-inf) in values and weights are
missing, like null/NaN: excluded from the group statistics and NaN where a missing input gives NaN.
"""

from collections import OrderedDict
import threading
from typing import Literal
import weakref

import numpy as np
import polars as pl

from alphalab.dsl.operators.cross_sectional import fortran_values
from alphalab.dsl.operators._numba_kernels import (
    factorize_float64_bits,
    group_backfill_kernel,
    group_extreme_rows,
    group_mean_rows,
    group_neutralize_rows,
    group_rank_rows,
    group_scale_rows,
    group_zscore_rows,
    transpose_c_to_f_float64,
)
from alphalab.dsl.validation import validate_int_param, validate_same_height

DEFAULT_GROUP_CODE_CACHE_MAX_BYTES = 256 * 1024 * 1024  # 256 MiB
MAX_GROUP_BACKFILL_GROUPS_MIN = 4096
MAX_GROUP_BACKFILL_TABLE_BYTES = 64 * 1024 * 1024  # 64 MiB for cum_sum + cum_count

_CacheKey = tuple[int, int, int, tuple[str, ...], tuple[str, ...], tuple[pl.DataType, ...]]


class _GroupCodeCache:
    """Thread-safe bounded weak-reference LRU cache for Fortran-order int32 group codes."""

    def __init__(self, max_bytes: int = DEFAULT_GROUP_CODE_CACHE_MAX_BYTES) -> None:
        self._lock = threading.Lock()
        self._max_bytes = max(0, int(max_bytes))
        self._total_bytes = 0
        self._entries: OrderedDict[_CacheKey, tuple[weakref.ref[pl.DataFrame], np.ndarray]] = OrderedDict()
        # Maps id(group) -> (owner_token, weakref, set_of_keys) so weakref.finalize
        # only evicts entries belonging to the exact collected DataFrame instance.
        self._owners: dict[int, tuple[int, weakref.ref[pl.DataFrame], set[_CacheKey]]] = {}
        self._next_token = 1
        self.hits = 0
        self.misses = 0

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    @max_bytes.setter
    def max_bytes(self, value: int) -> None:
        with self._lock:
            self._max_bytes = max(0, int(value))
            self._evict_to_budget()

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._total_bytes

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._owners.clear()
            self._total_bytes = 0
            self.hits = 0
            self.misses = 0

    @staticmethod
    def _make_key(group: pl.DataFrame, value_cols: list[str]) -> _CacheKey:
        return (
            id(group),
            group.height,
            group.width,
            tuple(value_cols),
            tuple(group.columns),
            tuple(group.dtypes),
        )

    def _remove_key_locked(self, key: _CacheKey) -> None:
        entry = self._entries.pop(key, None)
        if entry is None:
            return
        self._total_bytes -= entry[1].nbytes
        df_id = key[0]
        owner = self._owners.get(df_id)
        if owner is not None:
            owner[2].discard(key)
            if not owner[2]:
                self._owners.pop(df_id, None)

    def _evict_to_budget(self) -> None:
        while self._total_bytes > self._max_bytes and self._entries:
            oldest_key = next(iter(self._entries))
            self._remove_key_locked(oldest_key)

    def _on_finalize(self, df_id: int, token: int) -> None:
        with self._lock:
            owner = self._owners.get(df_id)
            if owner is None or owner[0] != token:
                return
            keys = list(owner[2])
            self._owners.pop(df_id, None)
            for key in keys:
                entry = self._entries.pop(key, None)
                if entry is not None:
                    self._total_bytes -= entry[1].nbytes

    def get(self, group: pl.DataFrame, value_cols: list[str]) -> np.ndarray | None:
        key = self._make_key(group, value_cols)
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self.misses += 1
                return None
            ref, codes = entry
            if ref() is not group:
                self._remove_key_locked(key)
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            self.hits += 1
            return codes

    def put(self, group: pl.DataFrame, value_cols: list[str], codes: np.ndarray) -> np.ndarray:
        codes.setflags(write=False)
        nbytes = codes.nbytes
        if nbytes > self._max_bytes:
            return codes
        key = self._make_key(group, value_cols)
        df_id = key[0]
        with self._lock:
            if key in self._entries:
                self._remove_key_locked(key)

            owner = self._owners.get(df_id)
            if owner is not None and owner[1]() is not group:
                # Reused id(group) before finalizer ran: purge stale owner entries first.
                for stale_key in list(owner[2]):
                    self._remove_key_locked(stale_key)
                self._owners.pop(df_id, None)
                owner = None

            if owner is None:
                token = self._next_token
                self._next_token += 1
                ref = weakref.ref(group)
                owner_keys: set[_CacheKey] = set()
                self._owners[df_id] = (token, ref, owner_keys)
                weakref.finalize(group, self._on_finalize, df_id, token)
            else:
                ref = owner[1]
                owner_keys = owner[2]

            self._entries[key] = (ref, codes)
            self._total_bytes += nbytes
            owner_keys.add(key)
            self._evict_to_budget()
        return codes


_GROUP_CODE_CACHE = _GroupCodeCache()


def _validate_group_backfill_cardinality(n_rows: int, n_cols: int, n_groups: int) -> None:
    """Reject high-cardinality group inputs that would allocate excessive prefix tables."""
    max_groups = max(n_cols, MAX_GROUP_BACKFILL_GROUPS_MIN)
    if n_groups > max_groups:
        raise ValueError(
            f"group_backfill group cardinality ({n_groups:,}) exceeds maximum allowed ({max_groups:,}); "
            "use a categorical or bucketed group field instead of a continuous series"
        )
    table_bytes = 16 * (n_rows + 1) * n_groups
    if table_bytes > MAX_GROUP_BACKFILL_TABLE_BYTES:
        raise ValueError(
            f"group_backfill prefix table ({table_bytes / (1024 * 1024):.1f} MiB for "
            f"{n_rows}x{n_groups}) exceeds {MAX_GROUP_BACKFILL_TABLE_BYTES // (1024 * 1024)} MiB budget; "
            "use a lower-cardinality group field"
        )

def _get_value_cols(df: pl.DataFrame) -> list[str]:
    """Get value columns (all except first which is date)."""
    return df.columns[1:]


def _dense_codes(group: pl.DataFrame, *, order: Literal["c", "fortran"] = "c") -> np.ndarray:
    """Group ids as dense int32 codes 0..K-1 (null/NaN -> -1).

    The kernels size their per-row buffers by the largest code, so raw ids (8-digit GICS codes) are factorized
    first: allocation then scales with the number of distinct groups, not the code values.
    """
    np_order = "F" if order == "fortran" else "C"
    if group.width == 0 or group.height == 0:
        return np.empty(group.shape, dtype=np.int32, order=np_order)
    if any(dt in (pl.Utf8, pl.Categorical) or isinstance(dt, pl.Enum) for dt in group.dtypes):
        # Local Polars category table encodes non-null labels to dense 0..K-1 in Rust without Python objects.
        dtype = pl.Categorical(pl.Categories.random())
        codes = (
            group.select(
                pl.all().cast(pl.Utf8).cast(dtype).to_physical().cast(pl.Int32).fill_null(-1)
            )
            .to_numpy(order=order, writable=False)
        )
        if order == "fortran":
            return np.asfortranarray(codes, dtype=np.int32)
        return np.ascontiguousarray(codes, dtype=np.int32)
    if all(dt == pl.Float64 for dt in group.dtypes):
        raw = group.to_numpy(order=order, writable=False)
    else:
        raw = group.select(pl.all().cast(pl.Float64)).to_numpy(order=order, writable=False)
    if order == "fortran":
        f_raw = np.asfortranarray(raw, dtype=np.float64)
        flat = f_raw.ravel(order="F")
        return factorize_float64_bits(flat.view(np.uint64)).reshape(f_raw.shape, order="F")
    flat = np.ascontiguousarray(raw, dtype=np.float64).ravel()
    return factorize_float64_bits(flat.view(np.uint64)).reshape(raw.shape, order="C")


def _aligned_codes(group: pl.DataFrame, value_cols: list[str], *, expected_height: int | None = None) -> np.ndarray:
    """Encode group labels after aligning to the requested security columns (cached Fortran-order int32)."""
    if expected_height is not None and group.height != expected_height:
        raise ValueError(
            f"group inputs must have the same number of rows ({expected_height} vs {group.height})"
        )
    if not value_cols or group.height == 0:
        return np.empty((group.height, len(value_cols)), dtype=np.int32, order="F")
    cached = _GROUP_CODE_CACHE.get(group, value_cols)
    if cached is not None:
        return cached
    key, *group_cols = group.columns
    if group_cols == value_cols:
        aligned = group.drop(key)
    else:
        have = set(group_cols)
        aligned = group.select(
            pl.col(key), *[pl.col(c) if c in have else pl.lit(None).alias(c) for c in value_cols]
        ).drop(key)
    codes = _dense_codes(aligned, order="fortran")
    return _GROUP_CODE_CACHE.put(group, value_cols, codes)


def _align_and_extract(
    x: pl.DataFrame, group: pl.DataFrame,
) -> tuple[np.ndarray, np.ndarray, str, list[str]]:
    validate_same_height(x, group, "group inputs")
    date_col, *value_cols = x.columns
    return fortran_values(x, value_cols), _aligned_codes(group, value_cols, expected_height=x.height), date_col, value_cols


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
    if not g1.to_series(0).equals(g2.to_series(0)):
        raise ValueError("group_cartesian_product requires matching dates")
    cols = _get_value_cols(g1)
    if not cols:
        return g1
    have = set(_get_value_cols(g2))
    second = g2.with_columns([pl.lit(None).alias(c) for c in cols if c not in have]).select(cols)
    a, b = _dense_codes(g1.select(cols)), _dense_codes(second)
    product = a.astype(np.int64) * (int(b.max(initial=-1)) + 1) + b
    product[(a < 0) | (b < 0)] = -1
    return (
        pl.DataFrame(product, schema=cols, orient="row")
        .with_columns(pl.when(pl.all() >= 0).then(pl.all()).otherwise(None))
        .insert_column(0, g1.to_series(0))
    )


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
    values = fortran_values(x, value_cols)
    if isinstance(weight, (int, float)):
        weights = np.full(
            values.shape,
            float(weight) if np.isfinite(weight) else np.nan,
            dtype=np.float64,
            order="F",
        )
    else:
        weights = fortran_values(weight, value_cols)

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
    values = fortran_values(x, value_cols)
    groups = _aligned_codes(group, value_cols, expected_height=x.height)
    n_groups = int(groups.max(initial=-1)) + 1
    if n_groups == 0:
        if np.isinf(values).any():
            values = np.asfortranarray(np.where(np.isfinite(values), values, np.nan))
        return _rebuild_dataframe(values, x, date_col, value_cols, nan_to_null=True)
    _validate_group_backfill_cardinality(groups.shape[0], groups.shape[1], n_groups)
    result = group_backfill_kernel(values, groups, d, std)
    return _rebuild_dataframe(result, x, date_col, value_cols, nan_to_null=True)

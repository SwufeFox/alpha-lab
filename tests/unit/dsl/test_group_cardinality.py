"""Regression tests for group_backfill cardinality bounds and row-wise group ID compaction."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from alphalab.dsl.operators._numba_kernels import (
    group_backfill_kernel,
    group_extreme_rows,
    group_mean_rows,
    group_neutralize_rows,
    group_rank_rows,
    group_scale_rows,
    group_zscore_rows,
)
from alphalab.dsl.operators.group import (
    MAX_GROUP_BACKFILL_GROUPS_MIN,
    group_backfill,
    group_cartesian_product,
    group_max,
    group_mean,
    group_min,
    group_neutralize,
    group_rank,
    group_scale,
    group_zscore,
)


def _make_wide_df(arr: np.ndarray) -> pl.DataFrame:
    n_rows, n_cols = arr.shape
    dates = [date(2020, 1, 1) + timedelta(days=i) for i in range(n_rows)]
    cols = [f"S{j:03d}" for j in range(n_cols)]
    return pl.DataFrame(np.asfortranarray(arr), schema=cols, orient="row").insert_column(
        0, pl.Series("Date", dates)
    )


class TestGroupBackfillCardinalityGuard:
    def test_rejects_continuous_high_cardinality_group(self) -> None:
        rng = np.random.default_rng(7)
        n_rows, n_cols = 500, 250
        x = _make_wide_df(rng.standard_normal((n_rows, n_cols)))
        # 125,000 distinct float64 values (simulating continuous `close`)
        continuous_group = _make_wide_df(
            np.arange(n_rows * n_cols, dtype=np.float64).reshape(n_rows, n_cols) * 0.01 + 10.0
        )

        with pytest.raises(ValueError, match="group_backfill group cardinality"):
            group_backfill(x, continuous_group, 5)

    def test_rejects_prefix_table_exceeding_memory_budget(self, monkeypatch) -> None:
        from alphalab.dsl.operators import group as group_mod

        # n_groups=2500 <= max(n_cols=2500, 4096), but 16 * 2001 * 2500 = ~76.3 MiB > a 64 MiB budget
        n_rows, n_cols = 2000, 2500
        budget = 64 * 1024 * 1024
        monkeypatch.setattr(group_mod, "MAX_GROUP_BACKFILL_TABLE_BYTES", budget)
        values = np.ones((n_rows, n_cols), dtype=np.float64)
        values[10, 0] = np.nan
        # Each column j gets group id j (2,500 distinct groups)
        groups = np.broadcast_to(np.arange(n_cols, dtype=np.int32), (n_rows, n_cols)).copy()

        with pytest.raises(ValueError, match="memory budget"):
            group_backfill_kernel(values, groups, 5, 4.0, MAX_GROUP_BACKFILL_GROUPS_MIN, budget // 16)
        # The default 256 MiB budget admits this (~76 MiB) legitimate high-cardinality grouping.
        assert group_backfill_kernel(values, groups, 5, 4.0).shape == (n_rows, n_cols)

        x = _make_wide_df(values)
        g = _make_wide_df(groups.astype(np.float64))
        with pytest.raises(ValueError, match="budget"):
            group_backfill(x, g, 5)

    def test_kernel_directly_rejects_excessive_cardinality(self) -> None:
        values = np.ones((10, 10), dtype=np.float64)
        groups = np.zeros((10, 10), dtype=np.int32)
        groups[0, 0] = MAX_GROUP_BACKFILL_GROUPS_MIN + 100

        with pytest.raises(ValueError, match="cardinality"):
            group_backfill_kernel(values, groups, 5, 4.0)

    def test_allows_all_nan_empty_and_categorical_groups(self) -> None:
        rng = np.random.default_rng(13)
        n_rows, n_cols = 500, 250
        vals = rng.standard_normal((n_rows, n_cols))
        vals[0, 0] = np.nan
        vals[10, 5] = np.nan
        x = _make_wide_df(vals)

        # Categorical sector (11 groups) succeeds cleanly
        sector = _make_wide_df(rng.integers(0, 11, size=(n_rows, n_cols)).astype(np.float64))
        filled = group_backfill(x, sector, 5)
        assert filled.shape == x.shape
        assert filled["S000"][0] is not None
        assert filled["S005"][10] is not None

        # All-NaN group (n_groups == 0) preserves input without error
        all_nan_group = _make_wide_df(np.full((n_rows, n_cols), np.nan, dtype=np.float64))
        unchanged = group_backfill(x, all_nan_group, 5)
        assert unchanged.shape == x.shape
        assert unchanged["S000"][0] is None
        assert unchanged["S005"][10] is None

        # Empty DataFrame
        empty_x = pl.DataFrame({"Date": pl.Series([], dtype=pl.Date), "S000": pl.Series([], dtype=pl.Float64)})
        empty_g = pl.DataFrame({"Date": pl.Series([], dtype=pl.Date), "S000": pl.Series([], dtype=pl.Float64)})
        assert group_backfill(empty_x, empty_g, 5).shape == (0, 2)


class TestRowWiseGroupCompaction:
    def test_sparse_huge_group_ids_match_dense_codes_exactly(self) -> None:
        """Row-wise kernels compact arbitrary int32 group IDs without allocating O(max_gid) buffers."""
        rng = np.random.default_rng(42)
        n_rows, n_cols = 140, 24  # > 2 chunks of 64 rows
        values = np.ascontiguousarray(rng.standard_normal((n_rows, n_cols)), dtype=np.float64)
        values[rng.random((n_rows, n_cols)) < 0.1] = np.nan
        weights = np.ascontiguousarray(np.abs(rng.standard_normal((n_rows, n_cols))) + 0.2, dtype=np.float64)
        weights[rng.random((n_rows, n_cols)) < 0.05] = np.nan

        dense_groups = rng.integers(-1, 5, size=(n_rows, n_cols)).astype(np.int32)
        # Map 0..4 to huge sparse int32 IDs (~1e9..2e9) that would OOM if used as direct indices
        sparse_map = np.array([1_000_000_003, 1_250_000_007, 1_500_000_011, 1_750_000_019, 2_000_000_033], dtype=np.int32)
        sparse_groups = np.where(dense_groups >= 0, sparse_map[np.maximum(dense_groups, 0)], -1).astype(np.int32)

        np.testing.assert_allclose(
            group_neutralize_rows(values, sparse_groups),
            group_neutralize_rows(values, dense_groups),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            group_zscore_rows(values, sparse_groups),
            group_zscore_rows(values, dense_groups),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            group_scale_rows(values, sparse_groups),
            group_scale_rows(values, dense_groups),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            group_extreme_rows(values, sparse_groups, True),
            group_extreme_rows(values, dense_groups, True),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            group_extreme_rows(values, sparse_groups, False),
            group_extreme_rows(values, dense_groups, False),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            group_rank_rows(values, sparse_groups),
            group_rank_rows(values, dense_groups),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            group_mean_rows(values, weights, sparse_groups),
            group_mean_rows(values, weights, dense_groups),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )

    def test_row_wise_operators_on_continuous_500x250_panel(self) -> None:
        """All row-wise group_* operators run in bounded O(n_cols) scratch memory on 125k distinct floats."""
        rng = np.random.default_rng(101)
        n_rows, n_cols = 500, 250
        vals = rng.standard_normal((n_rows, n_cols))
        x = _make_wide_df(vals)
        continuous_group = _make_wide_df(
            np.arange(n_rows * n_cols, dtype=np.float64).reshape(n_rows, n_cols) * 0.01 + 10.0
        )

        # Single-member groups per cell:
        neut = group_neutralize(x, continuous_group).drop("Date").to_numpy()
        np.testing.assert_allclose(neut, 0.0, atol=1e-12)

        z = group_zscore(x, continuous_group).drop("Date").to_numpy()
        assert np.isnan(z).all()

        sc = group_scale(x, continuous_group).drop("Date").to_numpy()
        assert np.isnan(sc).all()

        mn = group_min(x, continuous_group).drop("Date").to_numpy()
        mx = group_max(x, continuous_group).drop("Date").to_numpy()
        np.testing.assert_allclose(mn, vals, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(mx, vals, rtol=1e-12, atol=1e-12)

        rk = group_rank(x, continuous_group).drop("Date").to_numpy()
        np.testing.assert_allclose(rk, 0.5, atol=1e-12)

        gm = group_mean(x, 1.0, continuous_group).drop("Date").to_numpy()
        np.testing.assert_allclose(gm, vals, rtol=1e-12, atol=1e-12)

    def test_group_cartesian_product_works_with_row_wise_and_backfill(self) -> None:
        rng = np.random.default_rng(55)
        n_rows, n_cols = 40, 30
        vals = rng.standard_normal((n_rows, n_cols))
        vals[5, 3] = np.nan
        x = _make_wide_df(vals)
        g1 = _make_wide_df(rng.integers(0, 6, size=(n_rows, n_cols)).astype(np.float64))
        g2 = _make_wide_df(rng.integers(0, 5, size=(n_rows, n_cols)).astype(np.float64))

        prod = group_cartesian_product(g1, g2)
        neut = group_neutralize(x, prod)
        bf = group_backfill(x, prod, 5)
        assert neut.shape == x.shape
        assert bf.shape == x.shape

"""Regression tests for parallel group kernels and tiled C-to-F transpose."""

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
    transpose_c_to_f_float64,
)
from alphalab.dsl.operators.group import (
    group_backfill,
    group_max,
    group_mean,
    group_min,
    group_neutralize,
    group_rank,
    group_scale,
    group_zscore,
)


def _make_wide_df(arr: np.ndarray, prefix: str = "S") -> pl.DataFrame:
    n_rows, n_cols = arr.shape
    dates = [date(2020, 1, 1) + timedelta(days=i) for i in range(n_rows)]
    cols = [f"{prefix}{j:03d}" for j in range(n_cols)]
    return pl.DataFrame(np.asfortranarray(arr), schema=cols, orient="row").insert_column(
        0, pl.Series("Date", dates)
    )


class TestTiledTranspose:
    """Verify transpose_c_to_f_float64 matches np.asfortranarray across shapes."""

    @pytest.mark.parametrize(
        "shape",
        [
            (0, 0),
            (0, 5),
            (5, 0),
            (1, 1),
            (1, 70),
            (70, 1),
            (31, 33),
            (32, 32),
            (65, 97),
            (200, 150),
        ],
    )
    def test_matches_asfortranarray(self, shape: tuple[int, int]) -> None:
        rng = np.random.default_rng(123)
        arr = np.ascontiguousarray(rng.standard_normal(shape), dtype=np.float64)
        if arr.size > 0:
            arr.ravel()[::7] = np.nan

        actual = transpose_c_to_f_float64(arr).T
        expected = np.asfortranarray(arr)

        assert actual.shape == expected.shape
        assert actual.dtype == np.float64
        assert actual.flags.f_contiguous
        np.testing.assert_array_equal(actual, expected)


class TestGroupParallelDeterminism:
    """Verify multi-threaded group operators are bit-for-bit deterministic across repeated runs."""

    def test_all_eight_operators_deterministic_across_runs(self) -> None:
        # 260 rows > 4 * 64-row chunks so multiple prange chunks execute concurrently.
        rng = np.random.default_rng(42)
        n_rows, n_cols = 260, 120
        vals = rng.standard_normal((n_rows, n_cols))
        vals[rng.random((n_rows, n_cols)) < 0.08] = np.nan
        weights = np.abs(rng.standard_normal((n_rows, n_cols))) + 0.1
        weights[rng.random((n_rows, n_cols)) < 0.05] = np.nan
        groups = rng.integers(0, 15, size=(n_rows, n_cols)).astype(np.float64)
        groups[rng.random((n_rows, n_cols)) < 0.03] = np.nan

        x_df = _make_wide_df(vals)
        w_df = _make_wide_df(weights)
        g_df = _make_wide_df(groups)

        for op in (group_neutralize, group_zscore, group_scale, group_min, group_max, group_rank):
            first = op(x_df, g_df)
            for _ in range(3):
                assert op(x_df, g_df).equals(first), f"non-deterministic output for {op.__name__}"

        first_mean = group_mean(x_df, w_df, g_df)
        for _ in range(3):
            assert group_mean(x_df, w_df, g_df).equals(first_mean)

        first_bf = group_backfill(x_df, g_df, d=10, std=3.0)
        for _ in range(3):
            assert group_backfill(x_df, g_df, d=10, std=3.0).equals(first_bf)

    def test_high_cardinality_more_groups_than_cols(self) -> None:
        """Exercise the n_groups > n_cols reset path across multiple chunks."""
        rng = np.random.default_rng(99)
        n_rows, n_cols = 130, 8
        values = np.ascontiguousarray(rng.standard_normal((n_rows, n_cols)), dtype=np.float64)
        weights = np.ascontiguousarray(np.abs(rng.standard_normal((n_rows, n_cols))) + 0.5, dtype=np.float64)
        # Distinct group IDs spanning 0..1039 (>> n_cols=8)
        groups = np.ascontiguousarray(
            np.arange(n_rows * n_cols, dtype=np.int32).reshape(n_rows, n_cols) // 2
        )

        # Every group has exactly 2 members per row; verify exact neutrality & extremes.
        neut = group_neutralize_rows(values, groups)
        for i in range(n_rows):
            for k in range(0, n_cols, 2):
                m = 0.5 * (values[i, k] + values[i, k + 1])
                np.testing.assert_allclose(neut[i, k], values[i, k] - m, atol=1e-12)
                np.testing.assert_allclose(neut[i, k + 1], values[i, k + 1] - m, atol=1e-12)

        z = group_zscore_rows(values, groups)
        np.testing.assert_allclose(np.abs(z), 1.0, atol=1e-12)

        sc = group_scale_rows(values, groups)
        for i in range(n_rows):
            for k in range(0, n_cols, 2):
                pair = sorted([sc[i, k], sc[i, k + 1]])
                np.testing.assert_allclose(pair, [0.0, 1.0], atol=1e-12)

        mn = group_extreme_rows(values, groups, True)
        mx = group_extreme_rows(values, groups, False)
        gm = group_mean_rows(values, weights, groups)
        for i in range(n_rows):
            for k in range(0, n_cols, 2):
                expected_min = min(values[i, k], values[i, k + 1])
                expected_max = max(values[i, k], values[i, k + 1])
                expected_wmean = (
                    values[i, k] * weights[i, k] + values[i, k + 1] * weights[i, k + 1]
                ) / (weights[i, k] + weights[i, k + 1])
                np.testing.assert_allclose(mn[i, k : k + 2], expected_min, atol=1e-12)
                np.testing.assert_allclose(mx[i, k : k + 2], expected_max, atol=1e-12)
                np.testing.assert_allclose(gm[i, k : k + 2], expected_wmean, atol=1e-12)


class TestGroupEdgeCases:
    """Verify edge cases: single-member groups, all-NaN rows, zero-variance groups, ties, winsorization."""

    def test_single_member_groups_and_all_nan_rows_and_zero_variance(self) -> None:
        # Row 0: single-member group (gid=0), zero-variance group (gid=1), normal group (gid=2)
        # Row 1: all-NaN values with valid groups
        # Row 2: valid values with all-missing groups (-1)
        values = np.ascontiguousarray(
            [
                [5.0, 3.0, 3.0, 10.0, 20.0],
                [np.nan, np.nan, np.nan, np.nan, np.nan],
                [1.0, 2.0, 3.0, 4.0, 5.0],
            ],
            dtype=np.float64,
        )
        weights = np.ascontiguousarray(np.ones_like(values), dtype=np.float64)
        groups = np.ascontiguousarray(
            [
                [0, 1, 1, 2, 2],
                [0, 1, 1, 2, 2],
                [-1, -1, -1, -1, -1],
            ],
            dtype=np.int32,
        )

        # group_neutralize
        neut = group_neutralize_rows(values, groups)
        np.testing.assert_allclose(neut[0], [0.0, 0.0, 0.0, -5.0, 5.0])
        assert np.isnan(neut[1]).all()
        assert np.isnan(neut[2]).all()

        # group_zscore: single-member and zero-variance -> NaN
        z = group_zscore_rows(values, groups)
        assert np.isnan(z[0, :3]).all()
        np.testing.assert_allclose(z[0, 3:], [-1.0, 1.0])
        assert np.isnan(z[1]).all()
        assert np.isnan(z[2]).all()

        # group_scale: single-member and zero-variance -> NaN
        sc = group_scale_rows(values, groups)
        assert np.isnan(sc[0, :3]).all()
        np.testing.assert_allclose(sc[0, 3:], [0.0, 1.0])
        assert np.isnan(sc[1]).all()
        assert np.isnan(sc[2]).all()

        # group_min / group_max
        mn = group_extreme_rows(values, groups, True)
        mx = group_extreme_rows(values, groups, False)
        np.testing.assert_allclose(mn[0], [5.0, 3.0, 3.0, 10.0, 10.0])
        np.testing.assert_allclose(mx[0], [5.0, 3.0, 3.0, 20.0, 20.0])
        assert np.isnan(mn[1]).all() and np.isnan(mn[2]).all()
        assert np.isnan(mx[1]).all() and np.isnan(mx[2]).all()

        # group_rank: single-member -> 0.5
        rk = group_rank_rows(values, groups)
        np.testing.assert_allclose(rk[0], [0.5, 0.0, 1.0, 0.0, 1.0])
        assert np.isnan(rk[1]).all()
        assert np.isnan(rk[2]).all()

        # group_mean
        gm = group_mean_rows(values, weights, groups)
        np.testing.assert_allclose(gm[0], [5.0, 3.0, 3.0, 15.0, 15.0])
        assert np.isnan(gm[1]).all()
        assert np.isnan(gm[2]).all()

    @pytest.mark.parametrize("group_size", [8, 40])
    def test_group_rank_tie_breaking_small_and_large_groups(self, group_size: int) -> None:
        """Preserve left-to-right stable tie-breaking for both <=32 (insertion sort) and >32 (mergesort)."""
        values = np.ascontiguousarray(np.full((1, group_size), 42.0, dtype=np.float64))
        groups = np.ascontiguousarray(np.zeros((1, group_size), dtype=np.int32))
        rk = group_rank_rows(values, groups)
        expected = np.linspace(0.0, 1.0, group_size)
        np.testing.assert_allclose(rk[0], expected, atol=1e-12)

    def test_group_backfill_winsorization_exact(self) -> None:
        """Verify group_backfill clips outliers to mean +/- std * sigma over the lookback window."""
        # Group 0 has values [10, 10, 10, 10, 100] on day 0, and a NaN on day 1.
        values = np.ascontiguousarray(
            [
                [10.0, 10.0, 10.0, 10.0, 100.0],
                [np.nan, 10.0, 10.0, 10.0, 10.0],
            ],
            dtype=np.float64,
        )
        groups = np.ascontiguousarray(np.zeros((2, 5), dtype=np.int32))
        d = 2
        std_mult = 1.0

        got = group_backfill_kernel(values, groups, d, std_mult)

        # Window for row 1 with d=2 includes all 9 finite values across rows 0 and 1 in (row, col) order
        hist = np.array([10.0, 10.0, 10.0, 10.0, 100.0, 10.0, 10.0, 10.0, 10.0])
        mean = hist.mean()
        sigma = hist.std(ddof=0)
        lower, upper = mean - std_mult * sigma, mean + std_mult * sigma
        expected_fill = np.clip(hist, lower, upper).mean()

        np.testing.assert_allclose(got[1, 0], expected_fill, rtol=1e-12, atol=1e-12)
        # Non-NaN entries remain untouched
        np.testing.assert_array_equal(got[0], values[0])
        np.testing.assert_array_equal(got[1, 1:], values[1, 1:])

    def test_group_zscore_and_backfill_large_offset_no_cancellation(self) -> None:
        """Two-pass centered variance avoids catastrophic cancellation on large-offset near-constant groups."""
        values = np.ascontiguousarray([[1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0]], dtype=np.float64)
        groups = np.ascontiguousarray([[0, 0, 0]], dtype=np.int32)
        gz = group_zscore_rows(values, groups)
        expected = np.array([-1.224744871391589, 0.0, 1.224744871391589])
        np.testing.assert_allclose(gz[0], expected, rtol=1e-10, atol=1e-10)

        bf_vals = np.ascontiguousarray(
            [
                [1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0, 1e9 + 100.0],
                [np.nan, 1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0],
            ],
            dtype=np.float64,
        )
        bf_groups = np.ascontiguousarray(np.zeros((2, 4), dtype=np.int32))
        bf_got = group_backfill_kernel(bf_vals, bf_groups, 2, 1.0)
        hist = np.array([1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0, 1e9 + 100.0, 1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0])
        mean = hist.mean()
        sigma = hist.std(ddof=0)
        expected_fill = np.clip(hist, mean - sigma, mean + sigma).mean()
        np.testing.assert_allclose(bf_got[1, 0], expected_fill, rtol=1e-12, atol=1e-6)

    def test_group_operators_reject_mismatched_heights(self) -> None:
        """Group operators must reject mismatched row counts before calling Numba kernels."""
        x5 = pl.DataFrame({"Date": [date(2024, 1, d) for d in range(1, 6)], "A": [1.0, 2.0, 3.0, 4.0, 5.0]})
        g2 = pl.DataFrame({"Date": [date(2024, 1, d) for d in range(1, 3)], "A": [1, 1]})
        g5 = pl.DataFrame({"Date": [date(2024, 1, d) for d in range(1, 6)], "A": [1, 1, 1, 1, 1]})
        w2 = pl.DataFrame({"Date": [date(2024, 1, d) for d in range(1, 3)], "A": [1.0, 1.0]})

        for call in (
            lambda: group_neutralize(x5, g2),
            lambda: group_zscore(x5, g2),
            lambda: group_mean(x5, 1.0, g2),
            lambda: group_mean(x5, w2, g5),
            lambda: group_backfill(x5, g2, 2),
        ):
            with pytest.raises(ValueError, match="same number of rows"):
                call()


def _reference_group_backfill(
    values: np.ndarray,
    groups: np.ndarray,
    d: int,
    std: float,
) -> np.ndarray:
    """Straightforward NumPy reference implementation of group_backfill_kernel."""
    n_rows, n_cols = values.shape
    expected = values.copy()
    for i in range(n_rows):
        start_row = max(0, i - d + 1)
        for j in range(n_cols):
            if np.isnan(values[i, j]) and groups[i, j] >= 0:
                gid = groups[i, j]
                win_vals = []
                for r in range(start_row, i + 1):
                    for c in range(n_cols):
                        if groups[r, c] == gid and not np.isnan(values[r, c]):
                            win_vals.append(values[r, c])
                if win_vals:
                    arr = np.array(win_vals, dtype=np.float64)
                    mean = arr.mean()
                    sigma = arr.std(ddof=0)
                    if sigma <= 0.0:
                        expected[i, j] = mean
                    else:
                        lower = mean - std * sigma
                        upper = mean + std * sigma
                        expected[i, j] = np.clip(arr, lower, upper).mean()
    return expected


class TestGroupBackfillPruningAndEdgeCases:
    """Verify parallel prepasses, Chan variance merge, and clipping-scan pruning."""

    def test_zero_clipping_and_partial_clipping_windows_match_reference(self) -> None:
        """Mix of clean windows (no clipping), partial-clipping windows (some clean rows, some outlier rows), and dynamic groups."""
        rng = np.random.default_rng(77)
        n_rows, n_cols = 80, 40
        values = np.ascontiguousarray(rng.normal(0.0, 1.0, size=(n_rows, n_cols)), dtype=np.float64)
        # Inject sparse large outliers on select rows so some windows clip only a subset of rows
        values[5, 0] = 50.0
        values[20, 3] = -60.0
        values[55, 10] = 80.0
        # Inject NaNs across various rows and leave some rows completely NaN-free
        nan_mask = rng.random((n_rows, n_cols)) < 0.08
        nan_mask[10:15, :] = False  # guaranteed NaN-free rows
        values[nan_mask] = np.nan

        groups = np.ascontiguousarray(rng.integers(-1, 6, size=(n_rows, n_cols), dtype=np.int32))

        for d in (1, 5, 25):
            for std_mult in (4.0, 1.5, 0.0):
                got = group_backfill_kernel(values, groups, d, std_mult)
                expected = _reference_group_backfill(values, groups, d, std_mult)
                np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12, equal_nan=True)

    def test_large_offset_multi_row_chan_merge_and_pruned_clipping(self) -> None:
        """Verify Welford + Chan variance merge stays accurate across many rows with 1e9 offset."""
        rng = np.random.default_rng(1234)
        n_rows, n_cols = 20, 12
        values = np.ascontiguousarray(1e9 + rng.normal(0.0, 2.0, size=(n_rows, n_cols)), dtype=np.float64)
        values[3, 2] = 1e9 + 200.0  # outlier in one row
        values[12, 5] = 1e9 - 200.0  # outlier in another row
        values[rng.random((n_rows, n_cols)) < 0.1] = np.nan
        groups = np.ascontiguousarray(rng.integers(0, 3, size=(n_rows, n_cols), dtype=np.int32))

        got = group_backfill_kernel(values, groups, 10, 1.5)
        expected = _reference_group_backfill(values, groups, 10, 1.5)
        np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-5, equal_nan=True)

    def test_all_negative_group_ids_returns_copy(self) -> None:
        """When all group IDs are negative, kernel returns an unchanged copy without error."""
        values = np.ascontiguousarray([[1.0, np.nan], [np.nan, 4.0]], dtype=np.float64)
        groups = np.ascontiguousarray([[-1, -2], [-1, -1]], dtype=np.int32)
        got = group_backfill_kernel(values, groups, 2, 4.0)
        np.testing.assert_array_equal(got, values)
        assert got is not values

    def test_no_nan_in_valid_groups_returns_copy(self) -> None:
        """When no valid-group cell is NaN, kernel returns an unchanged copy."""
        values = np.ascontiguousarray([[1.0, 2.0, np.nan], [3.0, 4.0, np.nan]], dtype=np.float64)
        groups = np.ascontiguousarray([[0, 1, -1], [0, 1, -1]], dtype=np.int32)
        got = group_backfill_kernel(values, groups, 2, 4.0)
        np.testing.assert_array_equal(got, values)
        assert got is not values

    @pytest.mark.parametrize("shape", [(0, 0), (0, 5), (5, 0)])
    def test_empty_panels(self, shape: tuple[int, int]) -> None:
        """Empty panels return an empty copy of the same shape."""
        values = np.ascontiguousarray(np.empty(shape, dtype=np.float64))
        groups = np.ascontiguousarray(np.empty(shape, dtype=np.int32))
        got = group_backfill_kernel(values, groups, 3, 4.0)
        assert got.shape == shape
        assert got.dtype == np.float64
        assert got is not values

    def test_std_zero_returns_window_mean(self) -> None:
        """With std=0.0, all window values clip to the window mean."""
        values = np.ascontiguousarray(
            [
                [1.0, 2.0, 100.0],
                [np.nan, 3.0, 4.0],
            ],
            dtype=np.float64,
        )
        groups = np.ascontiguousarray(np.zeros((2, 3), dtype=np.int32))
        got = group_backfill_kernel(values, groups, 2, 0.0)
        expected_mean = np.mean([1.0, 2.0, 100.0, 3.0, 4.0])
        np.testing.assert_allclose(got[1, 0], expected_mean, rtol=1e-12, atol=1e-12)

    def test_non_positive_window_raises(self) -> None:
        """d < 1 still raises ValueError."""
        values = np.ascontiguousarray([[1.0, np.nan]], dtype=np.float64)
        groups = np.ascontiguousarray([[0, 0]], dtype=np.int32)
        with pytest.raises(ValueError, match="rolling window must be positive"):
            group_backfill_kernel(values, groups, 0, 4.0)



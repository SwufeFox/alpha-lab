"""Equivalence, numerical stability, and regression tests for fused ts_zscore, ts_scale, and signed_power kernels."""

from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from alphalab.dsl.operators import arithmetic, time_series


def _make_dates(n: int) -> list[date]:
    base = date(2024, 1, 1)
    return [base + timedelta(days=i) for i in range(n)]


def _ref_ts_zscore(x: pl.DataFrame, d: int) -> pl.DataFrame:
    """Original Polars reference expression for ts_zscore."""
    date_col = x.columns[0]
    vals = pl.exclude(date_col)
    return x.select(
        pl.first(),
        (vals - vals.rolling_mean(window_size=d, min_samples=1))
        / vals.rolling_std(window_size=d, min_samples=2),
    )


def _ref_ts_scale(x: pl.DataFrame, d: int, constant: float = 0) -> pl.DataFrame:
    """Original Polars reference expression for ts_scale."""
    date_col = x.columns[0]
    if len(x.columns) == 1:
        return x.select(pl.first())
    vals = x.drop(date_col)
    rmin = x.select(pl.exclude(date_col).rolling_min(window_size=d, min_samples=2))
    rmax = x.select(pl.exclude(date_col).rolling_max(window_size=d, min_samples=2))
    scaled = (vals - rmin) / (rmax - rmin)
    if constant != 0:
        scaled = scaled.select(pl.all() + constant)
    return scaled.insert_column(0, x[date_col])


def _ref_signed_power(
    x: pl.DataFrame | float | int,
    y: pl.DataFrame | float | int,
) -> pl.DataFrame | float:
    """Original four-operator eager chain for signed_power."""
    if isinstance(x, (int, float)) and isinstance(y, (int, float)):
        return arithmetic.sign(x) * arithmetic.power(arithmetic.abs(x), y)
    return arithmetic.multiply(arithmetic.sign(x), arithmetic.power(arithmetic.abs(x), y))


def _assert_frames_equivalent(
    actual: pl.DataFrame,
    expected: pl.DataFrame,
    *,
    rtol: float = 1e-11,
    atol: float = 1e-12,
    check_signed_zero: bool = False,
) -> None:
    """Assert identical schema, columns, date column, null positions, NaN positions, and values."""
    assert actual.columns == expected.columns
    assert actual.shape == expected.shape
    assert actual.schema == expected.schema
    assert actual[actual.columns[0]].equals(expected[expected.columns[0]])

    for col in actual.columns[1:]:
        a_list = actual[col].to_list()
        e_list = expected[col].to_list()
        for row_idx, (av, ev) in enumerate(zip(a_list, e_list, strict=True)):
            if ev is None:
                assert av is None, f"col={col} row={row_idx}: expected None, got {av!r}"
                continue
            assert av is not None, f"col={col} row={row_idx}: expected {ev!r}, got None"
            if isinstance(ev, float) and math.isnan(ev):
                assert isinstance(av, float) and math.isnan(av), (
                    f"col={col} row={row_idx}: expected NaN, got {av!r}"
                )
            elif isinstance(ev, float) and math.isinf(ev):
                assert av == ev, f"col={col} row={row_idx}: expected {ev!r}, got {av!r}"
            else:
                if check_signed_zero and ev == 0.0 and isinstance(ev, float):
                    assert math.copysign(1.0, av) == math.copysign(1.0, ev), (
                        f"col={col} row={row_idx}: zero sign mismatch {av!r} vs {ev!r}"
                    )
                assert av == pytest.approx(ev, rel=rtol, abs=atol), (
                    f"col={col} row={row_idx}: {av!r} != {ev!r}"
                )


class TestRollingZscoreAndScaleEquivalence:
    """Verify fused ts_zscore and ts_scale match Polars across random and edge-case frames."""

    @pytest.mark.parametrize("d", [2, 3, 5, 20, 60])
    def test_random_float64_no_nulls(self, d: int) -> None:
        rng = np.random.default_rng(123 + d)
        n_rows, n_cols = 45, 12
        data = rng.standard_normal((n_rows, n_cols)) * 25.0 + 100.0
        cols = [f"s{i}" for i in range(n_cols)]
        df = pl.DataFrame(data, schema=cols).insert_column(0, pl.Series("date", _make_dates(n_rows)))
        df_orig = df.clone()

        _assert_frames_equivalent(time_series.ts_zscore(df, d), _ref_ts_zscore(df, d))
        _assert_frames_equivalent(time_series.ts_scale(df, d), _ref_ts_scale(df, d))
        _assert_frames_equivalent(
            time_series.ts_scale(df, d, constant=0.5),
            _ref_ts_scale(df, d, constant=0.5),
        )
        _assert_frames_equivalent(
            time_series.ts_scale(df, d, constant=-1.25),
            _ref_ts_scale(df, d, constant=-1.25),
        )
        # Ensure in-place buffer reuse never mutates caller DataFrame
        assert df.equals(df_orig)

    @pytest.mark.parametrize("d", [2, 3, 5, 10, 30])
    def test_sparse_nulls_nans_constants_and_infs(self, d: int) -> None:
        n_rows = 20
        dates = _make_dates(n_rows)
        df = pl.DataFrame(
            {
                "date": dates,
                "const": [5.0] * n_rows,
                "sparse_null": [
                    1.0, None, None, 4.0, None, 6.0, 7.0, None, None, None,
                    11.0, 12.0, None, 14.0, 15.0, 16.0, None, 18.0, None, 20.0,
                ],
                "all_null": pl.Series([None] * n_rows, dtype=pl.Float64),
                "leading_null": [None, None, None, 1.0, 2.0, 3.0, 4.0, 5.0] + [float(i) for i in range(8, n_rows)],
                "nans": [
                    1.0, float("nan"), 3.0, 4.0, 5.0, 6.0, float("nan"), float("nan"), 9.0, 10.0,
                    11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0,
                ],
                "mixed": [
                    1.0, None, float("nan"), 4.0, 5.0, None, 7.0, 8.0, float("nan"), None,
                    11.0, 12.0, 13.0, None, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0,
                ],
                "infs": [
                    1.0, float("inf"), 3.0, 4.0, 5.0, float("-inf"), 7.0, 8.0, 9.0, 10.0,
                    11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0,
                ],
            }
        )
        df_orig = df.clone()

        _assert_frames_equivalent(time_series.ts_zscore(df, d), _ref_ts_zscore(df, d))
        _assert_frames_equivalent(time_series.ts_scale(df, d), _ref_ts_scale(df, d))
        _assert_frames_equivalent(
            time_series.ts_scale(df, d, constant=0.25),
            _ref_ts_scale(df, d, constant=0.25),
        )
        assert df.equals(df_orig)

    def test_empty_single_row_and_date_only_frames(self) -> None:
        empty = pl.DataFrame(
            {"date": pl.Series([], dtype=pl.Date), "a": pl.Series([], dtype=pl.Float64)}
        )
        _assert_frames_equivalent(time_series.ts_zscore(empty, 5), _ref_ts_zscore(empty, 5))
        _assert_frames_equivalent(time_series.ts_scale(empty, 5), _ref_ts_scale(empty, 5))
        _assert_frames_equivalent(
            time_series.ts_scale(empty, 5, constant=1.0),
            _ref_ts_scale(empty, 5, constant=1.0),
        )

        one_row = pl.DataFrame({"date": _make_dates(1), "a": [42.0], "b": [None]}).with_columns(
            pl.col("b").cast(pl.Float64)
        )
        _assert_frames_equivalent(time_series.ts_zscore(one_row, 3), _ref_ts_zscore(one_row, 3))
        _assert_frames_equivalent(time_series.ts_scale(one_row, 3), _ref_ts_scale(one_row, 3))

        date_only = pl.DataFrame({"date": _make_dates(4)})
        _assert_frames_equivalent(time_series.ts_zscore(date_only, 3), _ref_ts_zscore(date_only, 3))
        _assert_frames_equivalent(time_series.ts_scale(date_only, 3), _ref_ts_scale(date_only, 3))

    def test_int_and_float32_dtypes_and_invalid_window(self) -> None:
        df_i = pl.DataFrame({"date": _make_dates(6), "a": [1, 2, 3, 4, 5, 6], "b": [2, None, 4, 6, 8, 10]})
        _assert_frames_equivalent(time_series.ts_zscore(df_i, 3), _ref_ts_zscore(df_i, 3))
        _assert_frames_equivalent(time_series.ts_scale(df_i, 3), _ref_ts_scale(df_i, 3))

        df_f32 = pl.DataFrame(
            {"date": _make_dates(6), "a": pl.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=pl.Float32)}
        )
        _assert_frames_equivalent(time_series.ts_zscore(df_f32, 3), _ref_ts_zscore(df_f32, 3), rtol=1e-5, atol=1e-6)
        _assert_frames_equivalent(time_series.ts_scale(df_f32, 3), _ref_ts_scale(df_f32, 3), rtol=1e-5, atol=1e-6)

        with pytest.raises(pl.exceptions.InvalidOperationError):
            time_series.ts_zscore(df_i, 1)
        with pytest.raises(pl.exceptions.InvalidOperationError):
            time_series.ts_scale(df_i, 1)

    def test_zscore_numerical_stability_large_level_spike_and_overflow(self) -> None:
        n = 40
        x = np.full(n, 50_000.0) + np.sin(np.arange(n)) * 10.0
        x[10] = 1e12
        df = pl.DataFrame({"date": _make_dates(n), "A": x})
        z = time_series.ts_zscore(df, 5)["A"].to_numpy()
        window = x[25:30]
        true_z = (window[-1] - float(np.mean(window))) / float(np.std(window, ddof=1))
        assert abs(float(z[29]) - true_z) < 1e-10

        # Finite square overflow (1e200^2 -> inf) recovers cleanly after exit
        x_ovf = np.linspace(1.0, 30.0, 30)
        x_ovf[5] = 1e200
        df_ovf = pl.DataFrame({"date": _make_dates(30), "A": x_ovf})
        z_ovf = time_series.ts_zscore(df_ovf, 5)["A"].to_numpy()
        assert np.all(np.isfinite(z_ovf[10:]))
        w_ovf = x_ovf[15:20]
        true_z_ovf = (w_ovf[-1] - float(np.mean(w_ovf))) / float(np.std(w_ovf, ddof=1))
        assert abs(float(z_ovf[19]) - true_z_ovf) < 1e-10


class TestSignedPowerEquivalence:
    """Verify fused signed_power matches eager Polars chain across all input combinations."""

    def test_df_df_special_floats_and_nulls(self) -> None:
        vals_x = [0.0, -0.0, 1.0, -1.0, 2.0, -2.0, float("inf"), float("-inf"), float("nan"), None]
        vals_y = [0.0, -0.0, 0.5, 1.0, 2.0, -1.0, float("inf"), float("-inf"), float("nan"), None]
        xs = [x for x in vals_x for _ in vals_y]
        ys = [y for _ in vals_x for y in vals_y]
        dates = _make_dates(len(xs))
        df_x = pl.DataFrame({"date": dates, "a": pl.Series(xs, dtype=pl.Float64), "b": pl.Series(list(reversed(xs)), dtype=pl.Float64)})
        df_y = pl.DataFrame({"date": dates, "a": pl.Series(ys, dtype=pl.Float64), "b": pl.Series(list(reversed(ys)), dtype=pl.Float64)})
        df_x_orig = df_x.clone()
        df_y_orig = df_y.clone()

        _assert_frames_equivalent(
            arithmetic.signed_power(df_x, df_y),
            _ref_signed_power(df_x, df_y),
            check_signed_zero=True,
        )
        # Reordered columns on right DataFrame
        df_y_reordered = df_y.select("date", "b", "a")
        _assert_frames_equivalent(
            arithmetic.signed_power(df_x, df_y_reordered),
            _ref_signed_power(df_x, df_y_reordered),
            check_signed_zero=True,
        )
        assert df_x.equals(df_x_orig)
        assert df_y.equals(df_y_orig)

    @pytest.mark.parametrize(
        "exp",
        [0.5, 2.0, 1.0, 0.0, -1.0, 1.5, -0.5, 3, -2, float("nan"), float("inf"), float("-inf")],
    )
    def test_df_scalar_special_floats_and_nulls(self, exp: float | int) -> None:
        vals = [0.0, -0.0, 1.0, -1.0, 4.0, -4.0, float("inf"), float("-inf"), float("nan"), None]
        df_with_null = pl.DataFrame({"date": _make_dates(len(vals)), "a": pl.Series(vals, dtype=pl.Float64)})
        df_no_null = pl.DataFrame({"date": _make_dates(len(vals) - 1), "a": pl.Series(vals[:-1], dtype=pl.Float64)})

        _assert_frames_equivalent(
            arithmetic.signed_power(df_with_null, exp),
            _ref_signed_power(df_with_null, exp),
            check_signed_zero=True,
        )
        _assert_frames_equivalent(
            arithmetic.signed_power(df_no_null, exp),
            _ref_signed_power(df_no_null, exp),
            check_signed_zero=True,
        )

    @pytest.mark.parametrize(
        "base",
        [0.0, -0.0, 0, 2.0, -2.0, 2, -2, float("nan"), float("inf"), float("-inf")],
    )
    def test_scalar_df_special_floats_and_nulls(self, base: float | int) -> None:
        vals = [0.0, -0.0, 0.5, 1.0, 2.0, -1.0, float("inf"), float("-inf"), float("nan"), None]
        df_with_null = pl.DataFrame({"date": _make_dates(len(vals)), "a": pl.Series(vals, dtype=pl.Float64)})
        df_no_null = pl.DataFrame({"date": _make_dates(len(vals) - 1), "a": pl.Series(vals[:-1], dtype=pl.Float64)})

        _assert_frames_equivalent(
            arithmetic.signed_power(base, df_with_null),
            _ref_signed_power(base, df_with_null),
            check_signed_zero=True,
        )
        _assert_frames_equivalent(
            arithmetic.signed_power(base, df_no_null),
            _ref_signed_power(base, df_no_null),
            check_signed_zero=True,
        )

    def test_empty_date_only_scalar_and_non_float64_fallbacks(self) -> None:
        # Scalar-only fast path
        assert arithmetic.signed_power(-4.0, 0.5) == pytest.approx(-2.0)
        assert arithmetic.signed_power(0.0, 2.0) == 0.0

        # Empty-row and date-only frames
        empty = pl.DataFrame({"date": pl.Series([], dtype=pl.Date), "a": pl.Series([], dtype=pl.Float64)})
        _assert_frames_equivalent(arithmetic.signed_power(empty, empty), _ref_signed_power(empty, empty))
        _assert_frames_equivalent(arithmetic.signed_power(empty, 0.5), _ref_signed_power(empty, 0.5))
        _assert_frames_equivalent(arithmetic.signed_power(-2.0, empty), _ref_signed_power(-2.0, empty))

        date_only = pl.DataFrame({"date": _make_dates(3)})
        _assert_frames_equivalent(arithmetic.signed_power(date_only, date_only), _ref_signed_power(date_only, date_only))
        _assert_frames_equivalent(arithmetic.signed_power(date_only, 0.5), _ref_signed_power(date_only, 0.5))
        _assert_frames_equivalent(arithmetic.signed_power(-2.0, date_only), _ref_signed_power(-2.0, date_only))

        # Non-Float64-output fallbacks preserve exact Polars dtypes
        dates = _make_dates(4)
        df_i = pl.DataFrame({"date": dates, "a": pl.Series([2, -3, 0, None], dtype=pl.Int64)})
        df_i_pos = pl.DataFrame({"date": dates, "a": pl.Series([2, 3, 0, 1], dtype=pl.Int64)})
        df_f32 = pl.DataFrame({"date": dates, "a": pl.Series([2.0, -3.0, 0.0, None], dtype=pl.Float32)})
        df_f64 = pl.DataFrame({"date": dates, "a": pl.Series([2.0, 0.5, 1.0, 2.0], dtype=pl.Float64)})

        _assert_frames_equivalent(arithmetic.signed_power(df_i, df_i_pos), _ref_signed_power(df_i, df_i_pos))
        _assert_frames_equivalent(arithmetic.signed_power(df_i, 2), _ref_signed_power(df_i, 2))
        _assert_frames_equivalent(arithmetic.signed_power(df_i, 0.5), _ref_signed_power(df_i, 0.5))
        _assert_frames_equivalent(arithmetic.signed_power(df_i, df_f64), _ref_signed_power(df_i, df_f64))
        _assert_frames_equivalent(arithmetic.signed_power(df_f32, 0.5), _ref_signed_power(df_f32, 0.5), rtol=1e-5, atol=1e-6)
        _assert_frames_equivalent(arithmetic.signed_power(df_f32, df_f32), _ref_signed_power(df_f32, df_f32), rtol=1e-5, atol=1e-6)
        _assert_frames_equivalent(arithmetic.signed_power(-2, df_i_pos), _ref_signed_power(-2, df_i_pos))
        _assert_frames_equivalent(arithmetic.signed_power(-2, df_f32), _ref_signed_power(-2, df_f32), rtol=1e-5, atol=1e-6)


class TestFusedAllocationAndExpressionCountRegressions:
    """Verify fused operators avoid intermediate full-table DataFrames and keep constant expression counts."""

    def test_signed_power_does_not_delegate_to_eager_chain_on_float64(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        dates = _make_dates(8)
        df_x = pl.DataFrame({"date": dates, "a": [-4.0, -1.0, 0.0, 2.0, 3.0, None, float("nan"), 5.0]})
        df_y = pl.DataFrame({"date": dates, "a": [0.5, 2.0, 1.0, 3.0, -1.0, 2.0, 2.0, 0.5]})

        def _forbid(*_args, **_kwargs):
            raise AssertionError("Fused signed_power should not invoke eager intermediate operators")

        monkeypatch.setattr(arithmetic, "sign", _forbid)
        monkeypatch.setattr(arithmetic, "power", _forbid)
        monkeypatch.setattr(arithmetic, "multiply", _forbid)

        arithmetic.signed_power(df_x, df_y)
        arithmetic.signed_power(df_x, 0.5)
        arithmetic.signed_power(-2.0, df_y)

    @pytest.mark.parametrize(
        "name,op_fn",
        [
            ("ts_zscore", lambda d: time_series.ts_zscore(d, 5)),
            ("ts_scale", lambda d: time_series.ts_scale(d, 5)),
            ("ts_scale_const", lambda d: time_series.ts_scale(d, 5, constant=0.5)),
            ("signed_power_df_df", lambda d: arithmetic.signed_power(d, d)),
            ("signed_power_df_scalar", lambda d: arithmetic.signed_power(d, 0.5)),
            ("signed_power_scalar_df", lambda d: arithmetic.signed_power(-2.0, d)),
        ],
    )
    def test_zero_selects_on_nonull_and_constant_expression_counts(
        self,
        monkeypatch: pytest.MonkeyPatch,
        name: str,
        op_fn,
    ) -> None:
        orig_select = pl.DataFrame.select
        counts: list[int] = []

        def counting_select(self: pl.DataFrame, *exprs, **named_exprs):
            n_exprs = sum(len(e) if isinstance(e, (list, tuple)) else 1 for e in exprs) + len(named_exprs)
            counts.append(n_exprs)
            return orig_select(self, *exprs, **named_exprs)

        monkeypatch.setattr(pl.DataFrame, "select", counting_select)

        def make_frame(n_cols: int, *, with_nulls: bool) -> pl.DataFrame:
            cols: dict[str, list] = {"date": _make_dates(10)}
            for j in range(n_cols):
                vals: list[float | None] = [float((i + 1) * (j + 1)) for i in range(10)]
                if with_nulls:
                    vals[3] = None
                cols[f"s{j}"] = vals
            return pl.DataFrame(cols)

        # Non-null Float64 frames: 0 Polars select calls (single-pass Numba + zero-copy Arrow)
        counts.clear()
        op_fn(make_frame(20, with_nulls=False))
        assert counts == [], f"{name}: expected 0 Polars select calls on non-null Float64, got {counts}"

        # Nullable Float64 frames: constant expression count independent of column count
        counts.clear()
        op_fn(make_frame(2, with_nulls=True))
        small_counts = list(counts)

        counts.clear()
        op_fn(make_frame(20, with_nulls=True))
        wide_counts = list(counts)

        assert small_counts == wide_counts, f"{name}: expression counts grew with columns: {small_counts} vs {wide_counts}"
        assert all(c <= 1 for c in wide_counts), f"{name}: expected <=1 expression per select, got {wide_counts}"

"""Parity and constant-expression-count regression tests for selector/frame-op DSL refactor."""

from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from alphalab.dsl import Alpha, ColumnMismatchError, DateMismatchError
from alphalab.dsl.operators import arithmetic, logical, time_series
from alphalab.dsl.parser import _apply_unary


def _edge_frames() -> tuple[pl.DataFrame, pl.DataFrame]:
    dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(6)]
    df1 = pl.DataFrame({
        "date": dates,
        "a": [0.0, -0.0, 1.0, -4.0, float("nan"), None],
        "b": [None, 2.0, 0.0, 9.0, -1.0, 4.0],
        "c": [10.0, 10.0, 10.0, 10.0, 10.0, 10.0],
    })
    df2 = pl.DataFrame({
        "date": dates,
        "a": [1.0, 0.0, -0.0, 2.0, 3.0, 4.0],
        "b": [2.0, None, float("nan"), 0.0, -2.0, 2.0],
        "c": [0.0, 5.0, 2.0, -5.0, float("nan"), None],
    })
    return df1, df2


def _date_only_frame() -> pl.DataFrame:
    return pl.DataFrame({"date": [date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 3)]})


def _wide_frame(n_cols: int, n_rows: int = 8) -> pl.DataFrame:
    dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(n_rows)]
    data: dict[str, list[object]] = {"date": dates}
    for j in range(n_cols):
        data[f"s{j}"] = [float(i + j + 1) if (i + j) % 5 != 0 else 0.0 for i in range(n_rows)]
    return pl.DataFrame(data)


class TestEdgeCaseSemantics:
    """Verify exact null, NaN, zero, negative, and dtype semantics across modified operators."""

    def test_arithmetic_divide_and_inverse_zero_returns_null(self) -> None:
        df1, df2 = _edge_frames()

        inv = arithmetic.inverse(df1)
        assert inv.columns == df1.columns
        assert inv["a"][0] is None  # 0.0 -> null
        assert inv["a"][1] is None  # -0.0 -> null
        assert inv["a"][2] == pytest.approx(1.0)
        assert inv["a"][3] == pytest.approx(-0.25)
        assert math.isnan(inv["a"][4])
        assert inv["a"][5] is None

        div = arithmetic.divide(df1, df2)
        assert div.columns == df1.columns
        assert div["a"][0] == pytest.approx(0.0)
        assert div["a"][1] is None  # / 0.0 -> null
        assert div["a"][2] is None  # / -0.0 -> null
        assert div["a"][3] == pytest.approx(-2.0)
        assert math.isnan(div["a"][4])
        assert div["a"][5] is None
        assert math.isnan(div["b"][2])  # 0.0 / NaN -> NaN
        assert div["b"][3] is None  # 9.0 / 0.0 -> null

    def test_core_truediv_preserves_polars_zero_division_and_validation(self) -> None:
        df1, df2 = _edge_frames()
        res = (Alpha(df1) / Alpha(df2)).data
        assert res.columns == df1.columns
        assert math.isnan(res["a"][1])  # -0.0 / 0.0 -> NaN
        assert math.isinf(res["a"][2])  # 1.0 / -0.0 -> -inf
        assert math.isinf(res["b"][3]) and res["b"][3] > 0  # 9.0 / 0.0 -> +inf
        assert res["a"][5] is None

        bad_cols = df2.rename({"c": "z"})
        with pytest.raises(ColumnMismatchError):
            _ = Alpha(df1) / Alpha(bad_cols)

        bad_rows = df2.head(3)
        with pytest.raises(DateMismatchError):
            _ = Alpha(df1) / Alpha(bad_rows)

    def test_arithmetic_log_and_sqrt_domain_guards(self) -> None:
        df1, _ = _edge_frames()

        lg = arithmetic.log(df1)
        assert lg["a"][0] is None  # log(0) -> null
        assert lg["a"][1] is None  # log(-0.0) -> null
        assert lg["a"][2] == pytest.approx(0.0)  # log(1) = 0
        assert lg["a"][3] is None  # log(-4) -> null
        assert math.isnan(lg["a"][4])  # NaN > 0 in Polars -> log(NaN) = NaN
        assert lg["a"][5] is None

        sq = arithmetic.sqrt(df1)
        assert sq["a"][0] == pytest.approx(0.0)
        assert sq["a"][1] == pytest.approx(0.0)
        assert sq["a"][2] == pytest.approx(1.0)
        assert sq["a"][3] is None  # sqrt(-4) -> null
        assert math.isnan(sq["a"][4])
        assert sq["a"][5] is None
        assert sq["b"][3] == pytest.approx(3.0)

    def test_parser_apply_unary_matches_polars_behavior(self) -> None:
        df1, _ = _edge_frames()

        lg = _apply_unary(df1, "log").data
        assert math.isinf(lg["a"][0]) and lg["a"][0] < 0  # Polars log(0) = -inf
        assert math.isnan(lg["a"][3])  # Polars log(-4) = NaN
        assert lg["a"][5] is None

        sq = _apply_unary(df1, "sqrt").data
        assert sq["a"][0] == pytest.approx(0.0)
        assert math.isnan(sq["a"][3])  # Polars sqrt(-4) = NaN
        assert sq["a"][5] is None

        sg = _apply_unary(df1, "sign").data
        assert sg["a"][0] == 0.0
        assert sg["a"][2] == 1.0
        assert sg["a"][3] == -1.0
        assert math.isnan(sg["a"][4])
        assert sg["a"][5] is None

    def test_logical_compare_scalar_and_nan_returns_boolean_with_null_missing(self) -> None:
        df1, _ = _edge_frames()
        for fn in (logical.lt, logical.le, logical.gt, logical.ge, logical.eq, logical.ne):
            # Scalar 0.0: null and NaN must return null, dtype must be Boolean
            res_zero = fn(df1, 0.0)
            assert res_zero.columns == df1.columns
            for col in ("a", "b", "c"):
                assert res_zero.schema[col] == pl.Boolean
            assert res_zero["a"][4] is None  # NaN -> null
            assert res_zero["a"][5] is None  # null -> null
            assert res_zero["b"][0] is None  # null -> null

            # Scalar NaN: every cell must be null with Boolean dtype
            res_nan = fn(df1, float("nan"))
            for col in ("a", "b", "c"):
                assert res_nan.schema[col] == pl.Boolean
                assert res_nan[col].null_count() == len(df1)

        # Verify integer DataFrame + scalar int comparison
        int_df = pl.DataFrame({"date": [date(2024, 1, 1), date(2024, 1, 2)], "x": [-1, None]})
        lt_int = logical.lt(int_df, 0)
        assert lt_int.schema["x"] == pl.Boolean
        assert lt_int["x"].to_list() == [True, None]

    def test_core_invert_returns_float64_and_null_for_missing(self) -> None:
        df1, _ = _edge_frames()
        inv = (~Alpha(df1)).data
        assert inv.schema["a"] == pl.Float64
        assert inv["a"][0] == 1.0  # 0.0 -> 1.0
        assert inv["a"][1] == 1.0  # -0.0 -> 1.0
        assert inv["a"][2] == 0.0  # 1.0 -> 0.0
        assert inv["a"][3] == 0.0  # -4.0 -> 0.0
        assert inv["a"][4] is None  # NaN -> null
        assert inv["a"][5] is None  # null -> null

    def test_multiply_scalar_and_filter_combinations(self) -> None:
        df1, df2 = _edge_frames()
        # Scalar first with filter=False and filter=True
        m1 = arithmetic.multiply(2.0, df1)
        assert m1["a"][2] == pytest.approx(2.0)
        assert m1["a"][5] is None

        m2 = arithmetic.multiply(2.0, df1, filter=True)
        assert m2["a"][2] == pytest.approx(2.0)
        assert m2["a"][5] == pytest.approx(2.0)  # null filled with 1, then * 2.0

        # DataFrame first with scalar and filter=True (scalar does not fill_null)
        m3 = arithmetic.multiply(df1, 2.0, filter=True)
        assert m3["a"][5] is None

        # Two DataFrames with filter=True
        m4 = arithmetic.multiply(df1, df2, filter=True)
        assert m4["a"][5] == pytest.approx(4.0)  # 1 * 4.0

    def test_ts_step_and_ts_scale_edge_cases(self) -> None:
        df1, _ = _edge_frames()
        step = time_series.ts_step(df1)
        assert step.columns == df1.columns
        for col in ("a", "b", "c"):
            assert step.schema[col] == pl.Int64
            assert step[col].to_list() == [1, 2, 3, 4, 5, 6]

        # Empty rows
        empty_rows = df1.head(0)
        step_empty = time_series.ts_step(empty_rows)
        assert step_empty.shape == (0, 4)
        assert step_empty.schema["a"] == pl.Int64

        # ts_scale with constant != 0
        sc0 = time_series.ts_scale(df1, 3, constant=0)
        sc5 = time_series.ts_scale(df1, 3, constant=0.5)
        for i in range(len(df1)):
            v0, v5 = sc0["b"][i], sc5["b"][i]
            if v0 is None:
                assert v5 is None
            elif math.isnan(v0):
                assert math.isnan(v5)
            else:
                assert v5 == pytest.approx(v0 + 0.5)

    def test_empty_value_columns_date_only_dataframe(self) -> None:
        df = _date_only_frame()
        ops_to_check = [
            lambda: time_series.ts_count_nans(df, 2),
            lambda: time_series.ts_zscore(df, 2),
            lambda: time_series.ts_scale(df, 2),
            lambda: time_series.ts_av_diff(df, 2),
            lambda: time_series.ts_step(df),
            lambda: time_series.ts_backfill(df, 2),
            lambda: time_series.kth_element(df, 2, 1),
            lambda: arithmetic.add(df, df),
            lambda: arithmetic.subtract(df, df),
            lambda: arithmetic.multiply(df, df),
            lambda: arithmetic.multiply(2.0, df),
            lambda: arithmetic.divide(df, df),
            lambda: arithmetic.inverse(df),
            lambda: arithmetic.log(df),
            lambda: arithmetic.sqrt(df),
            lambda: arithmetic.sign(df),
            lambda: arithmetic.reverse(df),
            lambda: arithmetic.power(df, 2.0),
            lambda: arithmetic.power(2.0, df),
            lambda: logical.is_nan(df),
            lambda: logical.lt(df, 0.0),
            lambda: logical.lt(df, float("nan")),
            lambda: (Alpha(df) / Alpha(df)).data,
            lambda: (~Alpha(df)).data,
            lambda: _apply_unary(df, "log").data,
            lambda: _apply_unary(df, "sqrt").data,
            lambda: _apply_unary(df, "sign").data,
        ]
        for fn in ops_to_check:
            out = fn()
            assert out.columns == ["date"]
            assert out["date"].equals(df["date"])


class TestConstantExpressionCounts:
    """Verify refactored unary, scalar, and rolling operators build constant expression counts."""

    @pytest.mark.parametrize(
        "name,op_fn",
        [
            ("ts_count_nans", lambda d: time_series.ts_count_nans(d, 3)),
            ("ts_zscore", lambda d: time_series.ts_zscore(d, 3)),
            ("ts_scale", lambda d: time_series.ts_scale(d, 3)),
            ("ts_scale_const", lambda d: time_series.ts_scale(d, 3, constant=1.0)),
            ("ts_av_diff", lambda d: time_series.ts_av_diff(d, 3)),
            ("ts_step", lambda d: time_series.ts_step(d)),
            ("ts_backfill", lambda d: time_series.ts_backfill(d, 3)),
            ("kth_element", lambda d: time_series.kth_element(d, 3, 1)),
            ("inverse", lambda d: arithmetic.inverse(d)),
            ("log", lambda d: arithmetic.log(d)),
            ("sqrt", lambda d: arithmetic.sqrt(d)),
            ("sign", lambda d: arithmetic.sign(d)),
            ("reverse", lambda d: arithmetic.reverse(d)),
            ("power_scalar_exp", lambda d: arithmetic.power(d, 2.0)),
            ("power_scalar_base", lambda d: arithmetic.power(2.0, d)),
            ("multiply_df_scalar", lambda d: arithmetic.multiply(d, 2.5)),
            ("multiply_scalar_df", lambda d: arithmetic.multiply(2.5, d)),
            ("add", lambda d: arithmetic.add(d, d)),
            ("subtract", lambda d: arithmetic.subtract(d, d)),
            ("multiply_df_df", lambda d: arithmetic.multiply(d, d)),
            ("divide", lambda d: arithmetic.divide(d, d)),
            ("logical_is_nan", lambda d: logical.is_nan(d)),
            ("logical_lt_scalar", lambda d: logical.lt(d, 0.0)),
            ("logical_lt_nan", lambda d: logical.lt(d, float("nan"))),
            ("core_truediv", lambda d: (Alpha(d) / Alpha(d)).data),
            ("core_invert", lambda d: (~Alpha(d)).data),
            ("parser_log", lambda d: _apply_unary(d, "log").data),
            ("parser_sqrt", lambda d: _apply_unary(d, "sqrt").data),
            ("parser_sign", lambda d: _apply_unary(d, "sign").data),
        ],
    )
    def test_expression_count_independent_of_column_count(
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

        small = _wide_frame(2)
        wide = _wide_frame(20)

        counts.clear()
        op_fn(small)
        small_counts = list(counts)

        counts.clear()
        op_fn(wide)
        wide_counts = list(counts)

        assert small_counts == wide_counts, f"{name}: expression counts grew with columns: {small_counts} vs {wide_counts}"
        assert all(c <= 3 for c in wide_counts), f"{name}: expected <=3 expressions per select, got {wide_counts}"

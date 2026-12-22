"""Tests for AST depth limits and bounded scalar exponentiation in the DSL."""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from alphalab.dsl import AlphaParseError, compute, operators
from alphalab.dsl.operators.arithmetic import power, signed_power
from alphalab.dsl.parser import MAX_AST_DEPTH, _evaluate, alpha_eval, alpha_query


@pytest.fixture
def close_df() -> pl.DataFrame:
    return pl.DataFrame({
        "Date": [date(2024, 1, 1), date(2024, 1, 2)],
        "A": [2.0, 3.0],
        "B": [-1.0, 4.0],
    })


class TestAstDepthLimits:
    @pytest.mark.parametrize("expr", [
        "- " * 1200 + "close",
        "+ " * (MAX_AST_DEPTH + 10) + "close",
        "rank(" * 300 + "close" + ")" * 300,
    ])
    def test_deep_expressions_rejected_by_all_entrypoints(self, close_df: pl.DataFrame, expr: str) -> None:
        variables = {"close": close_df}
        with pytest.raises(AlphaParseError):
            _evaluate(expr, variables, ops=operators)
        with pytest.raises(AlphaParseError):
            alpha_eval(expr, variables, ops=operators)
        with pytest.raises(AlphaParseError):
            alpha_query(expr, variables, ops=operators)

    @settings(max_examples=50, deadline=None)
    @given(
        depth=st.integers(min_value=MAX_AST_DEPTH + 1, max_value=1400),
        op=st.sampled_from(["- ", "+ "]),
    )
    def test_property_deep_unary_chains_always_raise_parse_error(self, depth: int, op: str) -> None:
        df = pl.DataFrame({"Date": [date(2024, 1, 1)], "A": [1.0]})
        expr = op * depth + "close"
        with pytest.raises(AlphaParseError):
            _evaluate(expr, {"close": df}, ops=operators)


class TestBoundedScalarExponentiation:
    def test_large_ast_pow_raises_overflow(self, close_df: pl.DataFrame) -> None:
        with pytest.raises(OverflowError):
            _evaluate("x = 2**2**20\nclose", {"close": close_df}, ops=operators)
        with pytest.raises(OverflowError):
            alpha_eval("2**2**20 + close", {"close": close_df}, ops=operators)
        with pytest.raises(OverflowError):
            alpha_query("x = 2**2**20\nclose", {"close": close_df}, ops=operators)

    def test_large_power_operator_raises_overflow(self, close_df: pl.DataFrame) -> None:
        with pytest.raises(OverflowError):
            power(2, power(2, 20))
        with pytest.raises(OverflowError):
            signed_power(2, signed_power(2, 20))
        with pytest.raises(OverflowError):
            compute("x = power(2, power(2, 20))\nclose", close=close_df)

    def test_negative_base_fractional_exponent_raises_value_error(self, close_df: pl.DataFrame) -> None:
        with pytest.raises(ValueError):
            power(-2, 0.5)
        with pytest.raises(ValueError):
            alpha_eval("((-2.0) ** 0.5) + close", {"close": close_df}, ops=operators)
        with pytest.raises(ValueError):
            compute("x = power(-2, 0.5)\nclose", close=close_df)

    def test_normal_power_expressions_preserve_results(self, close_df: pl.DataFrame) -> None:
        assert power(2, 3) == 8.0
        assert signed_power(-2, 3) == -8.0
        out = compute("close ** 2", close=close_df)
        assert out["A"].to_list() == [4.0, 9.0]
        assert out["B"].to_list() == [1.0, 16.0]
        out_op = compute("close + power(2, 3)", close=close_df)
        assert out_op["A"].to_list() == [10.0, 11.0]

    @settings(max_examples=50, deadline=None)
    @given(
        base=st.integers(min_value=2, max_value=100),
        exp=st.integers(min_value=1025, max_value=10**7),
    )
    def test_property_large_scalar_powers_overflow_immediately(self, base: int, exp: int) -> None:
        with pytest.raises(OverflowError):
            power(base, exp)
        df = pl.DataFrame({"Date": [date(2024, 1, 1)], "A": [1.0]})
        with pytest.raises(OverflowError):
            _evaluate(f"x = {base} ** {exp}\nclose", {"close": df}, ops=operators)

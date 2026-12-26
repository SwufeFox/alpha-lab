"""Tests for AST depth limits and bounded scalar exponentiation in the DSL."""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from alphalab.dashboard.simulation import _simulation_expression
from alphalab.dsl import AlphaParseError, compute, operators
from alphalab.dsl.operators.arithmetic import MAX_SCALAR_INT_BITS, multiply, power, signed_power
from alphalab.dsl.parser import (
    MAX_AST_DEPTH,
    MAX_AST_NODES,
    MAX_AST_STATEMENTS,
    SafeEvaluator,
    _evaluate,
    alpha_eval,
    alpha_query,
)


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


class TestBoundedScalarArithmetic:
    def test_repeated_squaring_via_mult_raises_overflow(self, close_df: pl.DataFrame) -> None:
        expr = "x = 2\n" + "x = x * x\n" * 16 + "close"
        with pytest.raises(OverflowError):
            _evaluate(expr, {"close": close_df}, ops=operators)
        with pytest.raises(OverflowError):
            alpha_query(expr, {"close": close_df}, ops=operators)
        with pytest.raises(OverflowError):
            compute(expr, close=close_df)

    def test_repeated_squaring_via_multiply_operator_raises_overflow(self, close_df: pl.DataFrame) -> None:
        expr = "x = 2\n" + "x = multiply(x, x)\n" * 16 + "close"
        with pytest.raises(OverflowError):
            _evaluate(expr, {"close": close_df}, ops=operators)
        with pytest.raises(OverflowError):
            alpha_query(expr, {"close": close_df}, ops=operators)
        with pytest.raises(OverflowError):
            compute(expr, close=close_df)

    def test_scalar_add_sub_mul_div_and_literals_overflow(self, close_df: pl.DataFrame) -> None:
        huge_literal = "9" * 400
        for expr in (
            f"x = {huge_literal}\nclose",
            "x = 2 ** 1023\ny = x + x\nclose",
            "x = 2 ** 1023\ny = -x - x\nclose",
            "x = 2 ** 600\ny = x * x\nclose",
            "x = 1e308 * 10.0\nclose",
            "x = 1e308 / 1e-308\nclose",
        ):
            with pytest.raises(OverflowError):
                _evaluate(expr, {"close": close_df}, ops=operators)
            with pytest.raises(OverflowError):
                alpha_query(expr, {"close": close_df}, ops=operators)

        with pytest.raises(OverflowError):
            alpha_eval(f"{huge_literal} + close", {"close": close_df}, ops=operators)
        with pytest.raises(OverflowError):
            alpha_eval("(10 ** 200 * 10 ** 200) + close", {"close": close_df}, ops=operators)

    def test_multiply_operator_bounds_scalar_and_pending_scalar_products(self, close_df: pl.DataFrame) -> None:
        with pytest.raises(OverflowError):
            multiply(2**600, 2**600)
        with pytest.raises(OverflowError):
            multiply(2**600, 2**600, close_df)
        with pytest.raises(OverflowError):
            multiply(1e308, 10.0)
        with pytest.raises(OverflowError):
            multiply(1e308, 10.0, close_df)
        with pytest.raises(OverflowError):
            multiply(2**2000, close_df)

    def test_small_int_type_and_bool_bitwise_ops_preserved(self, close_df: pl.DataFrame) -> None:
        assert type(multiply(2, 3)) is int
        assert multiply(2, 3) == 6
        assert type(multiply(2, 3, 4)) is int
        assert multiply(2, 3, 4) == 24

        # Small integer arithmetic preserves int for window/lag parameters
        out = compute("ts_delta(close, 1 * 1)", close=close_df)
        assert out["A"].to_list() == [None, 1.0]
        assert out["B"].to_list() == [None, 5.0]

        # Bool bitwise ops continue to work unchanged
        ev = SafeEvaluator({"a": True, "b": False})
        import ast
        assert ev.visit(ast.parse("a & b", mode="eval")) is False
        assert ev.visit(ast.parse("a | b", mode="eval")) is True

    @settings(max_examples=50, deadline=None)
    @given(
        bits=st.integers(min_value=MAX_SCALAR_INT_BITS // 2 + 2, max_value=MAX_SCALAR_INT_BITS - 1),
    )
    def test_property_scalar_squaring_beyond_cap_always_overflows(self, bits: int) -> None:
        val = 1 << bits
        with pytest.raises(OverflowError):
            multiply(val, val)
        df = pl.DataFrame({"Date": [date(2024, 1, 1)], "A": [1.0]})
        with pytest.raises(OverflowError):
            _evaluate("x = v * v\nclose", {"close": df, "v": val}, ops=operators)

    @settings(max_examples=50, deadline=None)
    @given(
        bits=st.integers(min_value=MAX_SCALAR_INT_BITS + 1, max_value=MAX_SCALAR_INT_BITS + 2000),
    )
    def test_property_oversized_int_literals_always_overflow(self, bits: int) -> None:
        literal = str(1 << bits)
        df = pl.DataFrame({"Date": [date(2024, 1, 1)], "A": [1.0]})
        with pytest.raises(OverflowError):
            _evaluate(f"x = {literal}\nclose", {"close": df}, ops=operators)


class TestAstNodeAndStatementLimits:
    def test_excessive_statements_rejected_across_entrypoints(self, close_df: pl.DataFrame) -> None:
        expr = "x = 1\n" * (MAX_AST_STATEMENTS + 1) + "close"
        variables = {"close": close_df}
        with pytest.raises(AlphaParseError, match="statements"):
            _evaluate(expr, variables, ops=operators)
        with pytest.raises(AlphaParseError, match="statements"):
            alpha_query(expr, variables, ops=operators)
        with pytest.raises(AlphaParseError, match="statements"):
            _simulation_expression(expr)

    def test_excessive_ast_nodes_rejected_across_entrypoints(self, close_df: pl.DataFrame) -> None:
        # Flat call with many arguments: low depth, 1 statement, > MAX_AST_NODES nodes
        expr = "add(" + ", ".join(["close"] * (MAX_AST_NODES // 2 + 10)) + ")"
        variables = {"close": close_df}
        with pytest.raises(AlphaParseError, match="AST nodes"):
            _evaluate(expr, variables, ops=operators)
        with pytest.raises(AlphaParseError, match="AST nodes"):
            alpha_eval(expr, variables, ops=operators)
        with pytest.raises(AlphaParseError, match="AST nodes"):
            alpha_query(expr, variables, ops=operators)
        with pytest.raises(AlphaParseError, match="AST nodes"):
            _simulation_expression(expr)

    @settings(max_examples=30, deadline=None)
    @given(
        n_stmts=st.integers(min_value=MAX_AST_STATEMENTS + 1, max_value=MAX_AST_STATEMENTS + 100),
    )
    def test_property_statement_counts_above_cap_always_raise_parse_error(self, n_stmts: int) -> None:
        df = pl.DataFrame({"Date": [date(2024, 1, 1)], "A": [1.0]})
        expr = "x = 1\n" * (n_stmts - 1) + "close"
        with pytest.raises(AlphaParseError):
            _evaluate(expr, {"close": df}, ops=operators)
        with pytest.raises(AlphaParseError):
            _simulation_expression(expr)



def test_multiply_preserves_nan_and_inf_float_scalars() -> None:
    """Explicit NaN/inf float scalars follow IEEE arithmetic instead of raising OverflowError."""
    import math
    from alphalab.dsl.operators.arithmetic import multiply

    df = pl.DataFrame({"Date": [1, 2], "A": [2.0, -3.0]})
    out_nan = multiply(df, float("nan"))
    assert all(math.isnan(v) for v in out_nan["A"].to_list())

    out_inf = multiply(df, float("inf"))
    assert out_inf["A"].to_list() == [float("inf"), float("-inf")]

    assert math.isnan(multiply(2.0, float("nan")))


def test_check_expression_enforces_ast_node_and_statement_limits() -> None:
    from alphalab.dsl.parser import MAX_AST_NODES, MAX_AST_STATEMENTS
    from alphalab.sim.expr import check_expression

    too_many_stmts = "; ".join(f"x{i} = close" for i in range(MAX_AST_STATEMENTS + 1)) + "; x0"
    problems = check_expression(too_many_stmts, fields=["close"], operators=["rank"])
    assert problems and "statements" in problems[0]

    too_many_nodes = "add(" + ", ".join(["close"] * (MAX_AST_NODES // 2 + 50)) + ")"
    problems_n = check_expression(too_many_nodes, fields=["close"], operators=["add"])
    assert problems_n and "AST nodes" in problems_n[0]

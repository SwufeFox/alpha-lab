import pytest

from alphalab.brain.translator import translate
from alphalab.dsl import AlphaParseError


def test_translates_only_input_names_and_operator_calls():
    expression = """
        baseline = ops.ts_std(revenue, 20)
        revenue = cashflow
        ops.rank(baseline + revenue + close)
    """
    assert translate(expression) == (
        "baseline = ts_std_dev(sales, 20);\n"
        "revenue = cashflow_op;\n"
        "rank(baseline + revenue + close)"
    )


def test_requires_explicit_identifier_for_unmapped_fields():
    with pytest.raises(AlphaParseError, match="gross_profit"):
        translate("rank(gross_profit)")
    assert translate("rank(gross_profit)", {"gross_profit": "account_gp"}) == "rank(account_gp)"


def test_rejects_an_alias_captured_by_local_assignment():
    with pytest.raises(AlphaParseError, match="already bound"):
        translate("sales = close; rank(revenue + sales)")


def test_translates_comparison_calls_to_their_brain_names():
    assert translate("and_(gt(revenue, 0), le(assets, 5))") == "and(greater(sales, 0), less_equal(assets, 5))"


def test_translates_python_power_and_ternary_into_fast_expression_calls():
    assert translate("revenue ** 2 if (close > 0) & ~(assets < 0) else 0") == (
        "if_else(and(close > 0, not(assets < 0)), power(sales, 2), 0)"
    )


@pytest.mark.parametrize(("local", "brain"), [
    ("lt", "less"), ("le", "less_equal"), ("gt", "greater"), ("ge", "greater_equal"),
    ("eq", "equal"), ("ne", "not_equal"),
])
@pytest.mark.parametrize("prefix", ["", "ops."])
def test_fast_expression_comparison_compounds(local, brain, prefix):
    local_expression = f"c = {prefix}{local}(revenue, assets); revenue ** 2 if (c & True) | ~c else False"
    assert translate(local_expression) == (
        f"c = {brain}(sales, assets);\n"
        "if_else(or(and(c, true), not(c)), power(sales, 2), false)"
    )

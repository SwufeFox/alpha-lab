"""BRAIN FASTEXPR -> local DSL source, plus static checks (fields referenced, operators the DSL lacks).

BRAIN expressions are Python-syntax compatible except for operator names that are Python keywords (``and``,
``or``, ``not``) or that the local DSL spells differently; ``prepare`` renames those in call position only.
Anything else that is not Python syntax (e.g. ``?:``) fails loudly in the DSL parser rather than being guessed.
"""

from __future__ import annotations

import ast
import re
import textwrap
from inspect import signature

from alphalab.dsl import AlphaParseError, operators
from alphalab.dsl.parser import SafeEvaluator, _BINARY_OPS, _BUILTINS, _UNARY_OPS

BRAIN_TO_LOCAL = {
    "ts_std_dev": "ts_std", "and": "and_", "or": "or_", "not": "not_",
    "less": "lt", "less_equal": "le", "greater": "gt", "greater_equal": "ge",
    "equal": "eq", "not_equal": "ne",
}

_CALL = re.compile(r"\b([A-Za-z_]\w*)(?=\s*\()")
_BOOLEAN = re.compile(r"\b(true|false)\b")


def prepare(expr: str) -> str:
    """Return DSL source for a BRAIN expression: BRAIN operator names mapped via ``BRAIN_TO_LOCAL``."""
    src = textwrap.dedent(expr).strip()
    src = _BOOLEAN.sub(lambda match: match[0].capitalize(), src)
    return _CALL.sub(lambda m: BRAIN_TO_LOCAL.get(m.group(1), m.group(1)), src)


def _tree(expr: str) -> ast.Module:
    try:
        return ast.parse(prepare(expr), mode="exec")
    except SyntaxError as e:
        raise AlphaParseError(f"Invalid expression syntax: {e}") from e


class _FieldReads(ast.NodeVisitor):
    def __init__(self) -> None:
        self.nodes: list[ast.Name] = []
        self.locals: set[str] = set()

    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        # Like the DSL, the assignment takes effect only after evaluating the right-hand side.
        if isinstance(node.targets[0], ast.Name):
            self.locals.add(node.targets[0].id)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load) and node.id not in self.locals:
            self.nodes.append(node)

    def visit_Call(self, node: ast.Call) -> None:
        if not isinstance(node.func, ast.Name):
            self.visit(node.func)
        for arg in node.args:
            self.visit(arg)
        for kw in node.keywords:
            if kw.arg is not None:
                self.visit(kw.value)


def referenced_fields(expr: str, known: set[str]) -> set[str]:
    """Field inputs read before any local binding, including VWAP supplied by the all-session feed."""
    names = variable_names(expr)
    inputs = names & known
    if "vwap" in names and "_vwap_all" in known:
        inputs.add("vwap")
    return inputs


_PANEL = object()
_VARIADIC_MINIMUMS = {
    operators.add: "add requires at least 2 inputs",
    operators.multiply: "multiply requires at least 2 inputs",
    _BUILTINS["min"]: "min requires at least 2 arguments",
    _BUILTINS["max"]: "max requires at least 2 arguments",
}


class _CheckMissingInputs(SafeEvaluator):
    """Check DSL names, syntax and call signatures when fields cannot be evaluated."""

    def visit_Assign(self, node: ast.Assign):
        if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            raise AlphaParseError("Expected a simple name assignment")
        return super().visit_Assign(node)

    def visit_BinOp(self, node: ast.BinOp):
        if type(node.op) not in _BINARY_OPS:
            raise AlphaParseError(f"Unsupported operator: {type(node.op).__name__}")
        left, right = self.visit(node.left), self.visit(node.right)
        return _PANEL if left is _PANEL or right is _PANEL else 0

    def visit_UnaryOp(self, node: ast.UnaryOp):
        if type(node.op) not in _UNARY_OPS:
            raise AlphaParseError(f"Unsupported unary operator: {type(node.op).__name__}")
        return self.visit(node.operand)

    def visit_Compare(self, node: ast.Compare):
        for op in node.ops:
            if type(op) not in _BINARY_OPS:
                raise AlphaParseError(f"Unsupported comparison: {type(op).__name__}")
        return self._visit_values([node.left, *node.comparators])

    def visit_BoolOp(self, node: ast.BoolOp):
        return self._visit_values(node.values)

    def visit_IfExp(self, node: ast.IfExp):
        cond = self.visit(node.test)
        self._visit_values([node.body, node.orelse])
        if cond is not _PANEL:
            raise AlphaParseError("Condition must be a field or alpha expression")
        return _PANEL

    def visit_Call(self, node: ast.Call):
        func = self.visit(node.func)
        if not callable(func):
            raise AlphaParseError(f"Not callable: {ast.unparse(node.func)}")
        args = [self.visit(arg) for arg in node.args]
        kwargs = {kw.arg: self.visit(kw.value) for kw in node.keywords if kw.arg is not None}
        signature(func).bind(*args, **kwargs)
        if len(args) < 2 and func in _VARIADIC_MINIMUMS:
            raise ValueError(_VARIADIC_MINIMUMS[func])
        return 0 if func is abs and args[0] is not _PANEL else _PANEL

    def _visit_values(self, nodes: list[ast.expr]):
        values = [self.visit(node) for node in nodes]
        return _PANEL if any(v is _PANEL for v in values) else 0


def _check_missing_expression(expr: str, fields: set[str]) -> None:
    variables = dict.fromkeys(fields, _PANEL)
    variables["ops"] = operators
    if _CheckMissingInputs(variables, operators).visit(_tree(expr)) is not _PANEL:
        raise AlphaParseError("Expression did not return Alpha/DataFrame")


def variable_names(expr: str) -> set[str]:
    """Names read before any local binding, excluding function names in call position."""
    reads = _FieldReads()
    reads.visit(_tree(expr))
    return {n.id for n in reads.nodes}


def unsupported_operators(expr: str, allowed: set[str]) -> list[str]:
    """Called names, as written, that are neither in ``allowed`` nor map into it via ``BRAIN_TO_LOCAL``.

    Order of first appearance, without duplicates.
    """
    out: list[str] = []
    for name in _CALL.findall(expr):
        if name not in allowed and BRAIN_TO_LOCAL.get(name) not in allowed and name not in out:
            out.append(name)
    return out


VECTOR_OPERATORS = frozenset({"vec_avg", "vec_sum"})


def vector_misuse(expr: str, vector_fields: set[str]) -> str | None:
    """The first VECTOR field read anywhere but as the whole first positional argument of ``vec_avg`` / ``vec_sum``
    (in source order), else None."""
    if not vector_fields:
        return None
    tree = _tree(expr)
    reads = _FieldReads()
    reads.visit(tree)
    allowed = set()
    for n in ast.walk(tree):
        if not isinstance(n, ast.Call) or not n.args:
            continue
        func = n.func
        if isinstance(func, ast.Name) and func.id in VECTOR_OPERATORS:
            allowed.add(n.args[0])
        elif (isinstance(func, ast.Attribute) and func.attr in VECTOR_OPERATORS
              and isinstance(func.value, ast.Name) and func.value.id == "ops"):
            allowed.add(n.args[0])
    return next((n.id for n in reads.nodes if n.id in vector_fields and n not in allowed), None)

"""AST-based safe expression evaluator for alpha DSL.

Provides alpha_eval() for parsing string expressions like:
    alpha_eval("min(close, vwap)", {"close": close_df, "vwap": vwap_df})
    alpha_eval("rank(-ts_delta(close, 5))", {"close": close_df}, ops=alphalab.operators)

For GP/RL alpha mining, operator functions are injected directly into the namespace,
allowing clean expressions without 'ops.' prefix:
    alpha_eval("rank(ts_delta(close, 5))", {"close": close_df}, ops=alphalab.operators)
"""

from __future__ import annotations

import ast
import math
import operator
import textwrap
from collections.abc import Callable
from typing import Any

import polars as pl

from alphalab.dsl.core import Alpha
from alphalab.dsl.operators.arithmetic import (
    MAX_SCALAR_INT_BITS,
    _bounded_scalar_binop,
    _check_scalar_int,
    extreme,
)
from alphalab.dsl.operators.logical import if_else
from alphalab.dsl.types import AlphaLike, Scalar


class AlphaParseError(Exception):
    """Raised when expression parsing fails."""


# Maximum AST depth, total node count, and top-level statements allowed before
# running recursive visitors or unparsing. MAX_AST_DEPTH matches alphalab.sim.expr.MAX_DEPTH.
MAX_AST_DEPTH = 100
MAX_AST_NODES = 2000
MAX_AST_STATEMENTS = 100


def _ast_stats(tree: ast.AST) -> tuple[int, int]:
    """Return ``(depth, node_count)`` of an AST iteratively without recursion."""
    depth = 0
    nodes = 0
    stack: list[tuple[ast.AST, int]] = [(tree, 1)]
    while stack:
        node, current = stack.pop()
        nodes += 1
        if current > depth:
            depth = current
        stack.extend((child, current + 1) for child in ast.iter_child_nodes(node))
    return depth, nodes


def _ast_depth(tree: ast.AST) -> int:
    """Return the depth of an AST iteratively without recursion."""
    depth, _ = _ast_stats(tree)
    return depth


def _validate_ast_limits(
    tree: ast.AST,
    *,
    max_depth: int = MAX_AST_DEPTH,
    max_nodes: int = MAX_AST_NODES,
    max_statements: int = MAX_AST_STATEMENTS,
) -> None:
    """Raise AlphaParseError if an AST exceeds depth, node, or statement limits."""
    if isinstance(tree, ast.Module) and len(tree.body) > max_statements:
        raise AlphaParseError(
            f"Expression has {len(tree.body)} statements (at most {max_statements})"
        )
    depth, nodes = _ast_stats(tree)
    if depth > max_depth:
        raise AlphaParseError(f"Expression nested {depth} levels deep (at most {max_depth})")
    if nodes > max_nodes:
        raise AlphaParseError(f"Expression has {nodes} AST nodes (at most {max_nodes})")


def _validate_ast_depth(tree: ast.AST, max_depth: int = MAX_AST_DEPTH) -> None:
    """Raise AlphaParseError if an AST exceeds AST limits (including ``max_depth``)."""
    _validate_ast_limits(tree, max_depth=max_depth)


# Safe binary operators
_BINARY_OPS: dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
}

# Scalar binary operators whose Python int/float arithmetic must be magnitude-bounded
_BOUNDED_SCALAR_OPS = (ast.Add, ast.Sub, ast.Mult, ast.Div)

# Safe unary operators
_UNARY_OPS: dict[type, Callable[[Any], Any]] = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.Invert: operator.invert,
}

# Safe builtin functions (element-wise on DataFrames)
_BUILTINS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "min": lambda *args: _elem_min(*args),
    "max": lambda *args: _elem_max(*args),
    "log": lambda x: _apply_unary(x, "log"),
    "sqrt": lambda x: _apply_unary(x, "sqrt"),
    "sign": lambda x: _apply_unary(x, "sign"),
}


def _apply_unary(x: AlphaLike, op: str) -> Alpha:
    """Apply unary function to Alpha/DataFrame."""
    if isinstance(x, Alpha):
        df = x.data
    elif isinstance(x, pl.DataFrame):
        df = x
    else:
        raise TypeError(f"Cannot apply {op} to {type(x)}")

    date_col = df.columns[0]
    vals = pl.exclude(date_col)

    if op == "log":
        expr = vals.log()
    elif op == "sqrt":
        expr = vals.sqrt()
    elif op == "sign":
        expr = vals.sign()
    else:
        raise ValueError(f"Unknown unary op: {op}")

    return Alpha(df.select(pl.first(), expr))


def _elem_minmax(func_name: str, use_less_than: bool, args: tuple[AlphaLike, ...]) -> Alpha:
    """Element-wise min/max across arguments (``operators.arithmetic.extreme``).

    Args:
        func_name: Function name for error messages ('min' or 'max')
        use_less_than: If True, min; if False, max
        args: Values to compare; the first must be an Alpha/DataFrame, the others may also be scalars

    Returns:
        Alpha with element-wise min/max result; null where any argument is null or NaN
    """
    if len(args) < 2:
        raise ValueError(f"{func_name} requires at least 2 arguments")
    vals = [a.data if isinstance(a, Alpha) else a for a in args]
    if not isinstance(vals[0], pl.DataFrame):
        raise TypeError(f"Cannot apply {func_name} to {type(args[0])}")
    for a in vals[1:]:
        if not isinstance(a, (pl.DataFrame, int, float)):
            raise TypeError(f"Cannot apply {func_name} to {type(a)}")
    return Alpha(extreme(tuple(vals), largest=not use_less_than))


def _elem_min(*args: AlphaLike) -> Alpha:
    """Element-wise minimum across arguments."""
    return _elem_minmax("min", True, args)


def _elem_max(*args: AlphaLike) -> Alpha:
    """Element-wise maximum across arguments."""
    return _elem_minmax("max", False, args)


class SafeEvaluator(ast.NodeVisitor):
    """AST visitor for safe expression evaluation.

    Only allows:
    - Variable references (from provided namespace)
    - Numeric literals
    - String literals as operator arguments
    - Binary/unary operators
    - Function calls (from ops namespace or builtins)
    - Attribute access (for ops.func style - backward compat)
    """

    def __init__(
        self,
        variables: dict[str, AlphaLike],
        ops: Any | None = None,
        *,
        inspect_assignment: Callable[[str, Any], None] | None = None,
    ) -> None:
        """Initialize evaluator.

        Args:
            variables: Mapping of variable names to Alpha/DataFrame values
            ops: Module/namespace containing operator functions (e.g., alphalab.operators)
        """
        self.variables = variables
        self.ops = ops
        self._inspect_assignment = inspect_assignment
        # Build explicit allowlist of public callable operator functions
        self._allowed_ops: dict[str, Callable[..., Any]] = {}
        if ops is not None:
            all_names = getattr(ops, "__all__", None)
            if all_names is not None:
                for name in all_names:
                    if isinstance(name, str) and not name.startswith("_"):
                        func = getattr(ops, name, None)
                        if callable(func):
                            self._allowed_ops[name] = func
            else:
                for name, func in vars(ops).items():
                    if not name.startswith("_") and callable(func):
                        self._allowed_ops[name] = func
        # Track which functions are operator functions (for Alpha unwrapping)
        self._op_funcs: set[int] = {id(func) for func in self._allowed_ops.values()}

    def visit_Module(self, node: ast.Module) -> Any:
        """Handle multi-statement sequences (exec mode)."""
        if len(node.body) > MAX_AST_STATEMENTS:
            raise AlphaParseError(
                f"Expression has {len(node.body)} statements (at most {MAX_AST_STATEMENTS})"
            )
        result = None
        for stmt in node.body:
            result = self.visit(stmt)
        return result

    def visit_Assign(self, node: ast.Assign) -> Any:
        """Handle variable assignment: x = expr."""
        value = self.visit(node.value)
        if isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            self.variables[name] = value
            if self._inspect_assignment is not None:
                self._inspect_assignment(name, value)
        return value

    def visit_Expr(self, node: ast.Expr) -> Any:
        """Handle standalone expression statement."""
        return self.visit(node.value)

    def visit_Expression(self, node: ast.Expression) -> Any:
        return self.visit(node.body)

    def visit_Constant(self, node: ast.Constant) -> int | float:
        if isinstance(node.value, bool):
            return node.value
        if isinstance(node.value, int):
            return _check_scalar_int(node.value)
        if isinstance(node.value, float):
            if not math.isfinite(node.value):
                raise OverflowError("Scalar constant is not finite")
            return node.value
        raise AlphaParseError(f"Unsupported constant type: {type(node.value)}")

    def visit_Name(self, node: ast.Name) -> AlphaLike:
        name = node.id
        if name in self.variables:
            val = self.variables[name]
            if isinstance(val, pl.DataFrame):
                return Alpha(val)
            if isinstance(val, int) and not isinstance(val, bool):
                return _check_scalar_int(val)
            return val
        if name in _BUILTINS:
            return _BUILTINS[name]  # type: ignore[return-value]
        # Check if it's an allowlisted operator function (injected directly)
        if name in self._allowed_ops:
            return self._allowed_ops[name]  # type: ignore[return-value]
        raise AlphaParseError(f"Unknown variable: {name}")

    def visit_Attribute(self, node: ast.Attribute) -> Any:
        # Handle ops.func_name
        value = self.visit(node.value)
        if self.ops is not None and value is self.ops:
            func = self._allowed_ops.get(node.attr)
            if func is None:
                raise AlphaParseError(f"Unknown operator: ops.{node.attr}")
            return func
        raise AlphaParseError(f"Unsupported attribute access: {ast.dump(node)}")

    def visit_BinOp(self, node: ast.BinOp) -> Any:
        left = self.visit(node.left)
        right = self.visit(node.right)
        op_type = type(node.op)
        if op_type not in _BINARY_OPS:
            raise AlphaParseError(f"Unsupported operator: {op_type.__name__}")
        if isinstance(left, (int, float)) and isinstance(right, (int, float)):
            if op_type is ast.Pow:
                return math.pow(left, right)
            if op_type in _BOUNDED_SCALAR_OPS:
                return _bounded_scalar_binop(_BINARY_OPS[op_type], left, right)
        return _BINARY_OPS[op_type](left, right)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Any:
        operand = self.visit(node.operand)
        op_type = type(node.op)
        if op_type not in _UNARY_OPS:
            raise AlphaParseError(f"Unsupported unary operator: {op_type.__name__}")
        return _UNARY_OPS[op_type](operand)

    def visit_Compare(self, node: ast.Compare) -> Any:
        # Handle chained comparisons: a < b < c
        left = self.visit(node.left)
        result = None
        for op, comparator in zip(node.ops, node.comparators, strict=True):
            right = self.visit(comparator)
            op_type = type(op)
            if op_type not in _BINARY_OPS:
                raise AlphaParseError(f"Unsupported comparison: {op_type.__name__}")
            comp_result = _BINARY_OPS[op_type](left, right)
            result = comp_result if result is None else result & comp_result
            left = right
        return result

    def visit_BoolOp(self, node: ast.BoolOp) -> Any:
        # Handle and/or with multiple operands
        values = [self.visit(v) for v in node.values]
        if isinstance(node.op, ast.And):
            result = values[0]
            for v in values[1:]:
                result = result & v
            return result
        if isinstance(node.op, ast.Or):
            result = values[0]
            for v in values[1:]:
                result = result | v
            return result
        raise AlphaParseError(f"Unsupported bool op: {type(node.op).__name__}")

    def _is_ops_func(self, node: ast.AST) -> bool:
        """Check if node is ops.func_name (backward compat)."""
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            return node.value.id == "ops"
        return False

    def _is_operator_func(self, func: Any) -> bool:
        """Check if func is an operator function (for Alpha unwrapping)."""
        return id(func) in self._op_funcs

    def _operator_arg(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        value = self.visit(node)
        return value.data if isinstance(value, Alpha) else value

    def visit_Call(self, node: ast.Call) -> Any:
        func = self.visit(node.func)
        is_operator = self._is_operator_func(func)
        unwrap = is_operator or self._is_ops_func(node.func)
        arg = self._operator_arg if is_operator else self.visit
        args = [arg(node_arg) for node_arg in node.args]
        kwargs = {kw.arg: arg(kw.value) for kw in node.keywords if kw.arg}
        if unwrap and not is_operator:
            args = [a.data if isinstance(a, Alpha) else a for a in args]
            kwargs = {k: v.data if isinstance(v, Alpha) else v for k, v in kwargs.items()}
        if not callable(func):
            raise AlphaParseError(f"Not callable: {func}")
        result = func(*args, **kwargs)
        return Alpha(result) if unwrap and isinstance(result, pl.DataFrame) else result

    def visit_IfExp(self, node: ast.IfExp) -> Alpha:
        test = self.visit(node.test)
        if isinstance(test, Alpha):
            test = test.data
        body = self.visit(node.body)
        orelse = self.visit(node.orelse)
        if not isinstance(test, pl.DataFrame):
            raise TypeError(f"Condition must be Alpha/DataFrame, got {type(test)}")
        return Alpha(if_else(test, body.data if isinstance(body, Alpha) else body,
                             orelse.data if isinstance(orelse, Alpha) else orelse))

    def generic_visit(self, node: ast.AST) -> None:
        raise AlphaParseError(f"Unsupported syntax: {type(node).__name__}")


def _evaluate(
    expr: str,
    variables: dict[str, AlphaLike],
    ops: Any | None = None,
    *,
    inspect_assignment: Callable[[str, Any], None] | None = None,
    broadcast_scalar: Callable[[Scalar], pl.DataFrame] | None = None,
) -> Alpha:
    """Internal: evaluate expression (single or multi-line).

    Automatically detects whether to use eval or exec mode based on
    whether the expression contains assignments or semicolons.

    Args:
        expr: Expression string
        variables: Variable mappings
        ops: Operator module
        broadcast_scalar: Optional conversion of a final numeric or boolean scalar to a wide frame

    Returns:
        Alpha with computed result
    """
    # Normalize indentation for multi-line strings
    expr = textwrap.dedent(expr).strip()

    # Try eval mode first (single expression), fall back to exec mode (statements)
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        try:
            tree = ast.parse(expr, mode="exec")
        except (SyntaxError, RecursionError) as e:
            raise AlphaParseError(f"Invalid expression syntax: {e}") from e
    except RecursionError as e:
        raise AlphaParseError(f"Invalid expression syntax: {e}") from e

    _validate_ast_limits(tree)

    eval_vars: dict[str, Any] = dict(variables)
    if ops is not None:
        eval_vars["ops"] = ops

    evaluator = SafeEvaluator(eval_vars, ops, inspect_assignment=inspect_assignment)
    result = evaluator.visit(tree)

    if isinstance(result, Alpha):
        return result
    if isinstance(result, pl.DataFrame):
        return Alpha(result)
    if broadcast_scalar is not None and isinstance(result, (int, float)):
        return Alpha(broadcast_scalar(result))
    raise AlphaParseError(f"Expression did not return Alpha/DataFrame: {type(result)}")


def alpha_eval(
    expr: str,
    variables: dict[str, AlphaLike],
    ops: Any | None = None,
) -> Alpha:
    """Evaluate alpha expression string safely.

    Uses AST parsing for safe evaluation without exec/eval.
    Operator functions are available directly without 'ops.' prefix.

    Args:
        expr: Expression string, e.g., "rank(-ts_delta(close, 5))"
        variables: Mapping of variable names to Alpha/DataFrame values
        ops: Module containing operator functions (e.g., alphalab.operators)

    Returns:
        Alpha with computed result

    Example:
        >>> import alphalab.operators as ops
        >>> # Clean syntax (recommended for GP/RL):
        >>> result = alpha_eval(
        ...     "rank(-ts_delta(close, 5))",
        ...     {"close": close_df},
        ...     ops=ops,
        ... )

        >>> # Legacy syntax (still supported):
        >>> result = alpha_eval(
        ...     "ops.rank(-ops.ts_delta(close, 5))",
        ...     {"close": close_df},
        ...     ops=ops,
        ... )

        >>> # Builtins work without ops:
        >>> result = alpha_eval("min(close, vwap)", {"close": close_df, "vwap": vwap_df})
    """
    try:
        tree = ast.parse(expr, mode="eval")
    except (SyntaxError, RecursionError) as e:
        raise AlphaParseError(f"Invalid expression syntax: {e}") from e

    _validate_ast_limits(tree)

    # Inject ops as a variable if provided
    eval_vars: dict[str, Any] = dict(variables)
    if ops is not None:
        eval_vars["ops"] = ops

    evaluator = SafeEvaluator(eval_vars, ops)
    result = evaluator.visit(tree)

    if isinstance(result, Alpha):
        return result
    if isinstance(result, pl.DataFrame):
        return Alpha(result)
    raise AlphaParseError(f"Expression did not return Alpha/DataFrame: {type(result)}")


def alpha_query(
    expr: str,
    variables: dict[str, AlphaLike],
    ops: Any | None = None,
) -> Alpha:
    """Evaluate multi-line expression with variable assignments.

    Uses exec-mode AST parsing to support semicolons and assignment statements.
    The last expression's value is returned.

    Args:
        expr: Multi-line expression, e.g., "x = rank(close); x + 1"
        variables: Mapping of variable names to Alpha/DataFrame values
        ops: Module containing operator functions

    Returns:
        Alpha with computed result
    """
    try:
        tree = ast.parse(expr, mode="exec")
    except (SyntaxError, RecursionError) as e:
        raise AlphaParseError(f"Invalid expression syntax: {e}") from e

    _validate_ast_limits(tree)

    eval_vars: dict[str, Any] = dict(variables)
    if ops is not None:
        eval_vars["ops"] = ops

    evaluator = SafeEvaluator(eval_vars, ops)
    result = evaluator.visit(tree)

    if isinstance(result, Alpha):
        return result
    if isinstance(result, pl.DataFrame):
        return Alpha(result)
    raise AlphaParseError(f"Expression did not return Alpha/DataFrame: {type(result)}")

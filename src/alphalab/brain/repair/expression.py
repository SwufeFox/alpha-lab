"""Scope-aware FASTEXPR edits validated against the local DSL."""

from __future__ import annotations

import ast
import math
from copy import deepcopy
from typing import TYPE_CHECKING

from alphalab.dsl import AlphaParseError, operators
from alphalab.sim.expr import BRAIN_TO_LOCAL, prepare

if TYPE_CHECKING:
    from alphalab.brain.repair.playbook import RepairContext

_LOCAL_OPERATORS = frozenset(operators.__all__)
_LOCAL_TO_BRAIN = {local: brain for brain, local in BRAIN_TO_LOCAL.items()}
_WINDOWS = (5, 20, 60, 120, 252)
_WINDOW_CALLS = {
    "ts_mean", "ts_rank", "ts_std", "ts_sum", "ts_min", "ts_max", "ts_delta", "ts_zscore",
}
_PRICE_LEVELS = {"open", "high", "low", "close", "vwap"}
_NORMALIZED = {"rank", "zscore", "normalize", "group_rank", "group_zscore"}
_SMOOTHED = {"ts_decay_linear", "hump", "trade_when"}


class Inapplicable(ValueError):
    """A repair's guard did not hold."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise Inapplicable(message)


def _parse(expression: str, mode: str) -> ast.AST:
    try:
        return ast.parse(prepare(expression), mode=mode)
    except SyntaxError as exc:
        raise AlphaParseError(f"Invalid FASTEXPR syntax: {exc}") from exc


def _name(node: ast.AST) -> str | None:
    return node.id if isinstance(node, ast.Name) else None


def _call_name(node: ast.AST) -> str | None:
    return _name(node.func) if isinstance(node, ast.Call) else None


def _call(operator: str, *args: ast.expr) -> ast.Call:
    return ast.Call(func=ast.Name(id=operator, ctx=ast.Load()), args=list(args), keywords=[])


def _load(name: str) -> ast.Name:
    return ast.Name(id=name, ctx=ast.Load())


def _target(stmt: ast.Assign) -> str:
    if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
        raise AlphaParseError("FASTEXPR assignments require a single variable target")
    name = stmt.targets[0].id
    if name == "ops":
        raise AlphaParseError("'ops' is reserved by the local DSL")
    return name


class _Inspector(ast.NodeVisitor):
    """Restrict edits to shared FASTEXPR syntax and report operators in lexical scope."""

    def __init__(self, fields: set[str]):
        self.names = fields.copy()
        self.calls: set[str] = set()

    def visit_Assign(self, node: ast.Assign) -> None:
        name = _target(node)
        self.visit(node.value)
        self.names.add(name)

    def visit_Call(self, node: ast.Call) -> None:
        name = _call_name(node)
        if name not in _LOCAL_OPERATORS:
            raise AlphaParseError(f"Operator unavailable in the local DSL: {name or ast.unparse(node.func)}")
        if name in self.names:
            raise AlphaParseError(f"Operator is shadowed by a variable: {name}")
        self.calls.add(_LOCAL_TO_BRAIN.get(name, name))
        for arg in node.args:
            self.visit(arg)
        for keyword in node.keywords:
            if keyword.arg is None or len(node.keywords) != len({kw.arg for kw in node.keywords}):
                raise AlphaParseError("FASTEXPR requires explicit, unique keyword arguments")
            self.visit(keyword.value)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id not in self.names:
            raise AlphaParseError(f"Field or variable unavailable: {node.id}")

    def visit_Constant(self, node: ast.Constant) -> None:
        if type(node.value) not in (int, float) or (isinstance(node.value, float) and not math.isfinite(node.value)):
            raise AlphaParseError("FASTEXPR requires finite numeric literals in this playbook")

    def visit_Compare(self, node: ast.Compare) -> None:
        if len(node.ops) != 1:
            raise AlphaParseError("Use the FASTEXPR logical operators to combine comparisons")
        self.generic_visit(node)

    def generic_visit(self, node: ast.AST) -> None:
        if not isinstance(node, (ast.Expr, ast.BinOp, ast.UnaryOp, ast.Compare, ast.Add, ast.Sub,
                                 ast.Mult, ast.Div, ast.UAdd, ast.USub, ast.Lt, ast.LtE, ast.Eq,
                                 ast.NotEq, ast.Gt, ast.GtE)):
            raise AlphaParseError(f"Unsupported FASTEXPR syntax for repair: {type(node).__name__}")
        super().generic_visit(node)


def inspect(tree: ast.Module, fields: set[str]) -> set[str]:
    if not tree.body:
        raise AlphaParseError("FASTEXPR is empty")
    inspector = _Inspector(fields)
    for stmt in tree.body:
        inspector.visit(stmt)
    return inspector.calls


def parse_program(expression: str) -> ast.Module:
    return _parse(expression, "exec")


def _value(expression: str) -> ast.expr:
    return _parse(expression, "eval").body


class _BrainNames(ast.NodeTransformer):
    def visit_Call(self, node: ast.Call) -> ast.Call:
        name = _call_name(node)
        if name in _LOCAL_TO_BRAIN:
            node.func.id = _LOCAL_TO_BRAIN[name]
        return self.generic_visit(node)


def render(tree: ast.Module) -> str:
    """Render BRAIN call spellings and delimit statements with FASTEXPR semicolons."""
    tree = _BrainNames().visit(deepcopy(tree))
    if isinstance(tree.body[-1], ast.Assign):
        tree.body.append(ast.Expr(value=_load(_target(tree.body[-1]))))
    ast.fix_missing_locations(tree)
    return ";\n".join(ast.unparse(stmt) for stmt in tree.body)


def _output_slot(tree: ast.Module) -> ast.Assign | ast.Expr:
    last = tree.body[-1]
    if isinstance(last, ast.Expr) and isinstance(last.value, ast.Name) and len(tree.body) > 1:
        previous = tree.body[-2]
        if isinstance(previous, ast.Assign) and _target(previous) == last.value.id:
            return previous
    return last


def _output_head(tree: ast.Module) -> str | None:
    """Follow simple output aliases backwards without moving any reads across assignments."""
    value = tree.body[-1].value
    for stmt in reversed(tree.body[:-1]):
        if not isinstance(value, ast.Name):
            break
        if isinstance(stmt, ast.Assign) and _target(stmt) == value.id:
            value = stmt.value
    return _call_name(value)


def _output_ref(tree: ast.Module) -> ast.expr:
    last = tree.body[-1]
    if isinstance(last, ast.Assign):
        return _load(_target(last))
    return tree.body.pop().value


def _needs_fields(tree: ast.Module, fields: set[str], *names: str) -> None:
    missing = set(names) - fields
    _require(not missing, f"Needs fields: {', '.join(sorted(missing))}")
    shadowed = set(names) & {_target(stmt) for stmt in tree.body if isinstance(stmt, ast.Assign)}
    _require(not shadowed, f"Fields shadowed by assignments: {', '.join(sorted(shadowed))}")


def _fresh_name(tree: ast.Module, fields: set[str], stem: str) -> str:
    used = fields | {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    name = stem
    while name in used:
        name += "_"
    return name


def _assign(name: str, value: ast.expr) -> ast.Assign:
    return ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=value)


def _shift_window(output: ast.Call, longer: bool) -> None:
    _require(_call_name(output) in _WINDOW_CALLS and len(output.args) == 2 and not output.keywords,
             "Needs a supported output time-series call with a literal window")
    window = output.args[1]
    _require(isinstance(window, ast.Constant) and type(window.value) is int and window.value > 0,
             "Needs a positive literal output window")
    allowed = (step for step in _WINDOWS if (step > window.value if longer else step < window.value))
    next_window = next(allowed, None) if longer else max(allowed, default=None)
    _require(next_window is not None, "No adjacent approved horizon in this direction")
    output.args[1] = ast.Constant(next_window)


def adjacent_window(expression: str) -> str | None:
    """Move the first supported literal window to its next grid neighbor, or the previous one at the top."""
    tree = parse_program(expression)
    unary = _WINDOW_CALLS | {"ts_delay", "ts_decay_linear", "ts_arg_max", "ts_arg_min", "ts_product"}
    for node in ast.walk(tree):
        name = _call_name(node)
        if name in unary:
            arity = 2
        elif name in {"ts_corr", "ts_covariance"}:
            arity = 3
        else:
            continue
        if len(node.args) != arity or node.keywords:
            continue
        window = node.args[-1]
        if not isinstance(window, ast.Constant) or type(window.value) is not int or window.value <= 0:
            continue
        larger = next((step for step in _WINDOWS if step > window.value), None)
        size = larger if larger is not None else max(step for step in _WINDOWS if step < window.value)
        node.args[-1] = ast.Constant(size)
        return render(tree)
    return None


def _price_spread(node: ast.expr) -> bool:
    return (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub)
            and _name(node.left) in _PRICE_LEVELS and _name(node.right) in _PRICE_LEVELS
            and _name(node.left) != _name(node.right))


def _size_overlay(node: ast.expr) -> int:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and _name(node.operand) == "assets":
        return -1  # retain the sign that this nonpositive multiplier imparted to the signal
    if _call_name(node) == "rank" and len(node.args) == 1 and not node.keywords:
        value = node.args[0]
        if _name(value) == "cap" or (
            isinstance(value, ast.UnaryOp) and isinstance(value.op, ast.USub) and _name(value.operand) == "assets"
        ):
            return 1
    return 0


class _FieldSwap(ast.NodeTransformer):
    def __init__(self, source: str, replacement: str):
        self.source = source
        self.replacement = replacement
        self.source_shadowed = False
        self.count = 0

    def visit_Assign(self, node: ast.Assign) -> ast.Assign:
        node.value = self.visit(node.value)
        self.source_shadowed |= _target(node) == self.source
        return node

    def visit_Name(self, node: ast.Name) -> ast.Name:
        if not self.source_shadowed and node.id == self.source:
            node.id = self.replacement
            self.count += 1
        return node

    def visit_Call(self, node: ast.Call) -> ast.Call:
        node.args = [self.visit(arg) for arg in node.args]
        for keyword in node.keywords:
            keyword.value = self.visit(keyword.value)
        return node


# Actions that do not need a setting change. A locational edit touches the output
# expression or its adjacent binding only, so it never moves reads across assignments.
EXPRESSION_ACTIONS = frozenset({
    "linear_decay", "trade_when", "hump", "longer_window", "shorter_window", "rank", "zscore",
    "floor_range", "relative_price", "ts_backfill", "group_backfill", "group_rank", "remove_size_overlay",
    "liquidity_decay", "replace_field", "group_neutralize", "vector_neut", "regression_neut", "blend_low_volatility",
})


def rewrite(parent: ast.Module, action: str, context: RepairContext, fields: set[str]) -> ast.Module:
    tree = deepcopy(parent)
    slot = _output_slot(tree)
    output = slot.value
    head = _output_head(tree)
    match action:
        case "longer_window" | "shorter_window":
            _require(context.adjust_horizon, "The card must allow a horizon change")
            _shift_window(output, longer=action == "longer_window")
        case "floor_range":
            _require(isinstance(output, ast.BinOp) and isinstance(output.op, ast.Div)
                     and isinstance(output.right, ast.BinOp) and isinstance(output.right.op, ast.Sub)
                     and _name(output.right.left) == "high" and _name(output.right.right) == "low",
                     "Needs an output divided by a nonnegative high-minus-low range")
            _needs_fields(tree, fields, "high", "low")
            output.right = _call("max", output.right, ast.Constant(1e-6))
        case "relative_price":
            _require(context.relative_price, "The card must call for relative prices")
            _require(_name(output) in _PRICE_LEVELS - {"close"} or _price_spread(output),
                     "Needs a raw price level other than close, or a price spread")
            prices = {_name(node) for node in ast.walk(output) if isinstance(node, ast.Name)}
            _needs_fields(tree, fields, "close", *sorted(prices - {"close"}))
            slot.value = ast.BinOp(left=output, op=ast.Div(), right=_load("close"))
        case "remove_size_overlay":
            _require(context.remove_size_overlay, "The card must identify size as an incidental overlay")
            _require(isinstance(output, ast.BinOp) and isinstance(output.op, ast.Mult),
                     "Needs a top-level multiplicative size overlay")
            left, right = _size_overlay(output.left), _size_overlay(output.right)
            _require(bool(left) != bool(right), "Needs exactly one recognizable size overlay")
            factor = output.left if left else output.right
            field = "cap" if isinstance(factor, ast.Call) and _name(factor.args[0]) == "cap" else "assets"
            _needs_fields(tree, fields, field)
            signal = output.right if left else output.left
            slot.value = ast.UnaryOp(op=ast.USub(), operand=signal) if left + right < 0 else signal
        case "replace_field":
            _require(context.field_swap is not None, "Needs a field substitution supported by the same card")
            source, replacement = context.field_swap
            _require(source != replacement and source in fields, "Needs a different, available source field")
            _needs_fields(tree, fields, replacement)
            swap = _FieldSwap(source, replacement)
            swap.visit(tree)
            _require(swap.count > 0, f"The expression never reads the field {source!r}")
        case "liquidity_decay":
            _require(context.liquidity_dependent, "The card must support slower updates in less liquid names")
            _require(head not in _SMOOTHED, "The output already uses smoothing or conditional updates")
            _needs_fields(tree, fields, "volume", "close")
            signal, liquidity = (_fresh_name(tree, fields, stem) for stem in ("repair_signal", "repair_liquidity"))
            original = _output_ref(tree)
            if not isinstance(original, ast.Name):
                tree.body.append(_assign(signal, original))
                original = _load(signal)
            tree.body.append(_assign(liquidity, _value("rank(volume * close)")))
            result = _value(f"ts_decay_linear({original.id}, 5) * {liquidity} + "
                            f"ts_decay_linear({original.id}, 10) * (1 - {liquidity})")
            tree.body.append(ast.Expr(value=result))
        case _:
            tree.body.append(ast.Expr(value=_wrap(tree, action, context, fields, head, _output_ref(tree))))
    return tree


def _wrap(tree: ast.Module, action: str, context: RepairContext, fields: set[str],
          head: str | None, signal: ast.expr) -> ast.expr:
    if action in {"rank", "zscore", "group_rank"}:
        _require(head not in _NORMALIZED, "The output already uses cross-sectional normalization")
    if action in {"linear_decay", "hump", "trade_when"}:
        _require(head not in _SMOOTHED, "The output already uses smoothing or conditional updates")
    if action in {"ts_backfill", "group_backfill"}:
        _require(context.sparse_signal, "Needs evidence that the signal is sparse")
        _require(head not in {"ts_backfill", "group_backfill"}, "The output already uses backfill")
    if action in {"group_rank", "group_backfill", "group_neutralize"}:
        _require(context.peer_comparison, "The card must support industry peer comparisons")
        _needs_fields(tree, fields, "industry")
    match action:
        case "linear_decay":
            return _call("ts_decay_linear", signal, ast.Constant(5))
        case "trade_when":
            _require(context.trade_entry is not None and context.trade_exit is not None,
                     "Needs entry and exit expressions supported by the card")
            return _call("trade_when", _value(context.trade_entry), signal, _value(context.trade_exit))
        case "hump":
            return _call(action, signal, ast.Constant(0.01))
        case "rank" | "zscore":
            return _call(action, signal)
        case "ts_backfill":
            return _call(action, signal, ast.Constant(5))
        case "group_backfill":
            return _call(action, signal, _load("industry"), ast.Constant(5))
        case "group_rank" | "group_neutralize":
            _require(head != action, f"The output already uses {action}")
            return _call(action, signal, _load("industry"))
        case "vector_neut" | "regression_neut":
            _require(context.correlated_signal is not None, "Needs the correlated signal expression")
            return _call(action, signal, _value(context.correlated_signal))
        case "blend_low_volatility":
            _require(context.low_volatility_signal is not None, "Needs a low-volatility signal supported by the card")
            other = _value(context.low_volatility_signal)
            _require(ast.dump(other) != ast.dump(signal), "Needs a distinct low-volatility signal")
            return ast.BinOp(left=ast.BinOp(left=ast.Constant(0.5), op=ast.Mult(), right=_call("rank", signal)),
                             op=ast.Add(), right=ast.BinOp(left=ast.Constant(0.5), op=ast.Mult(), right=_call("rank", other)))
        case _:
            raise ValueError(f"Unexpected expression repair action: {action}")

import tomllib
from dataclasses import replace
from datetime import date, timedelta

import polars as pl
import pytest
import yaml
from polars.testing import assert_frame_equal

from alphalab.brain.checks import CheckLine, CheckReport, load_config
from alphalab.brain.repair import RepairCapabilities, RepairContext, load_playbook
from alphalab.brain.repair.expression import adjacent_window
from alphalab.brain.repair.playbook import DEFAULT_PLAYBOOK
from alphalab.dsl import AlphaParseError, compute
from alphalab.sim import settings as sim_settings
from alphalab.sim.expr import prepare
from alphalab.sim.settings import SimSettings


@pytest.fixture(scope="module")
def playbook():
    return load_playbook()


@pytest.fixture(scope="module")
def panel():
    dates = [date(2020, 1, 1) + timedelta(days=i) for i in range(28)]

    def wide(get):
        return pl.DataFrame({"date": dates, **{str(j): [get(i, j) for i in range(len(dates))] for j in range(4)}})

    return {
        "close": wide(lambda i, j: 10.0 + i * 0.1 + j),
        "open": wide(lambda i, j: 10.0 + i * 0.1 + j - (-1) ** (i + j) * 0.2),
        "high": wide(lambda i, j: 10.0 + i * 0.1 + j),
        "low": wide(lambda i, j: 10.0 + i * 0.1 + j - (0 if j == 0 else 0.1)),
        "volume": wide(lambda i, j: float(10 + (i + j) % 4 + 4 * j)),
        "adv20": wide(lambda i, j: float(11 + 4 * j)),
        "returns": wide(lambda i, j: (i % 5 - 2) * 0.01 + j / 1000),
        "sparse": wide(lambda i, j: None if (i + j) % 5 == 0 else float(i + j)),
        "cap": wide(lambda i, j: float(20 + i + j**2)),
        "assets": wide(lambda i, j: float(8 + i + j)),
        "industry": wide(lambda i, j: 100 if j < 2 else 200),
        "subindustry": wide(lambda i, j: 101 if j < 2 else 201),
    }


def _rules(playbook, *ids):
    chosen = tuple(rule for rule in playbook.rules if rule.id in ids)
    assert set(ids) == {rule.id for rule in chosen}
    return replace(playbook, rules=chosen)


# Synthetic capabilities exercise the gate. They are not evidence about any BRAIN account.
ACCOUNT = RepairCapabilities(operators=frozenset({"trade_when", "hump", "ts_backfill", "group_backfill"}))


@pytest.mark.parametrize(("rule", "failure", "parent", "expected", "kwargs", "caps"), [
    ("linear_decay", "HIGH_TURNOVER", "returns", "ts_decay_linear(returns, 5)", {}, None),
    ("trade_on_event", "HIGH_TURNOVER", "returns", "trade_when(volume > adv20, returns, close < open)",
     {"trade_entry": "volume > adv20", "trade_exit": "close < open"}, ACCOUNT),
    ("suppress_small_updates", "HIGH_TURNOVER", "returns", "hump(returns, 0.01)", {}, ACCOUNT),
    ("longer_horizon", "LOW_SHARPE", "ts_std(close, 5)", "ts_std_dev(close, 20)", {"adjust_horizon": True}, None),
    ("shorter_horizon", "LOW_TURNOVER", "ts_rank(close, 20)", "ts_rank(close, 5)", {"adjust_horizon": True}, None),
    ("rank_weights", "CONCENTRATED_WEIGHT", "returns", "rank(returns)", {}, None),
    ("standardize_weights", "CONCENTRATED_WEIGHT", "returns", "zscore(returns)", {}, None),
    ("floor_price_range", "CONCENTRATED_WEIGHT", "open / (high - low)",
     "open / max(high - low, 1e-06)", {}, None),
    ("normalize_price_level", "CONCENTRATED_WEIGHT", "open - low", "(open - low) / close",
     {"relative_price": True}, None),
    ("temporal_backfill", "LOW_COVERAGE", "sparse", "ts_backfill(sparse, 5)", {"sparse_signal": True}, ACCOUNT),
    ("peer_backfill", "LOW_COVERAGE", "sparse", "group_backfill(sparse, industry, 5)",
     {"sparse_signal": True, "peer_comparison": True}, ACCOUNT),
    ("industry_relative_rank", "LOW_SHARPE", "returns", "group_rank(returns, industry)",
     {"peer_comparison": True}, None),
    ("remove_size_overlay", "LOW_SUB_UNIVERSE_SHARPE", "rank(cap) * returns", "returns",
     {"remove_size_overlay": True}, None),
    ("remove_size_overlay", "LOW_SUB_UNIVERSE_SHARPE", "returns * -assets", "-returns",
     {"remove_size_overlay": True}, None),
    ("decay_by_liquidity", "LOW_SUB_UNIVERSE_SHARPE", "returns",
     "repair_liquidity = rank(volume * close);\n"
     "ts_decay_linear(returns, 5) * repair_liquidity + ts_decay_linear(returns, 10) * (1 - repair_liquidity)",
     {"liquidity_dependent": True}, None),
    ("replace_card_field", "SELF_CORRELATION", "ts_mean(close, 5)", "ts_mean(open, 5)",
     {"field_swap": ("close", "open")}, None),
    ("remove_industry_exposure", "POOL_CORRELATION", "returns", "group_neutralize(returns, industry)",
     {"peer_comparison": True}, None),
    ("blend_low_volatility", "HIGH_DRAWDOWN", "returns", "0.5 * rank(returns) + 0.5 * rank(-close)",
     {"low_volatility_signal": "-close"}, None),
])
def test_expression_repairs(playbook, panel, rule, failure, parent, expected, kwargs, caps):
    settings = SimSettings()
    plan = _rules(playbook, rule).propose(parent, settings, RepairContext(frozenset({failure}), **kwargs), panel,
                                         capabilities=caps or RepairCapabilities())
    assert plan.skipped == ()
    proposal, = plan.proposals
    assert proposal.rule_id == rule
    assert proposal.targets == {failure}
    assert proposal.settings is settings
    assert proposal.expression == expected
    assert proposal.account_verified is (caps is not None)
    result = compute(prepare(proposal.expression), **panel)
    assert result.shape == panel["close"].shape
    if rule == "floor_price_range":
        assert result["0"].is_finite().all()


@pytest.mark.parametrize(("rule", "failure", "parent_settings", "change"), [
    ("increase_decay", "HIGH_TURNOVER", {}, {"decay": 4}),
    ("increase_decay", "HIGH_DRAWDOWN", {"decay": 4}, {"decay": 8}),
    ("decrease_decay", "LOW_TURNOVER", {"decay": 8}, {"decay": 4}),
    ("decrease_decay", "LOW_TURNOVER", {"decay": 4}, {"decay": 0}),
    ("lower_truncation", "CONCENTRATED_WEIGHT", {}, {"truncation": 0.05}),
    ("industry_neutralization", "LOW_SHARPE", {}, {"neutralization": "INDUSTRY"}),
    ("subindustry_neutralization", "LOW_SUB_UNIVERSE_SHARPE", {}, {"neutralization": "SUBINDUSTRY"}),
])
def test_setting_repairs(playbook, panel, rule, failure, parent_settings, change):
    parent = SimSettings(**parent_settings)
    caps = RepairCapabilities(operators=frozenset({"ts_std_dev"}), settings=frozenset(change.items()))
    plan = _rules(playbook, rule).propose("ts_std(returns, 5)", parent,
                                         RepairContext(frozenset({failure}), coverage_passed=True), panel,
                                         capabilities=caps)
    assert plan.skipped == ()
    proposal, = plan.proposals
    assert proposal.settings == replace(parent, **change)
    assert proposal.expression == "ts_std_dev(returns, 5)"
    assert proposal.account_verified
    assert_frame_equal(compute(prepare(proposal.expression), **panel), compute("ts_std(returns, 5)", **panel))


def test_unverified_and_locally_unsupported_capabilities(playbook, panel):
    context = RepairContext(frozenset({"HIGH_TURNOVER", "LOW_COVERAGE", "POOL_CORRELATION"}), sparse_signal=True,
                            peer_comparison=True, trade_entry="volume > adv20", trade_exit="-1",
                            correlated_signal="rank(open)")
    rules = _rules(playbook, "trade_on_event", "suppress_small_updates", "temporal_backfill", "peer_backfill",
                   "nan_handling", "vector_residualization", "regression_residualization")
    plan = rules.propose("sparse", SimSettings(), context, panel)
    assert plan.proposals == ()
    assert len(plan.skipped) == len(rules.rules)
    assert all("availability unverified" in skip.reason for skip in plan.skipped)
    caps = RepairCapabilities(operators=ACCOUNT.operators | {"vector_neut", "regression_neut", "rank"},
                              settings=frozenset({("nanHandling", "ON")}))
    plan = rules.propose("sparse", SimSettings(), context, panel, capabilities=caps)
    assert [p.rule_id for p in plan.proposals] == ["trade_on_event", "suppress_small_updates", "temporal_backfill"]
    reasons = {s.rule_id: s.reason for s in plan.skipped}
    assert "trial budget" in reasons["vector_residualization"]
    assert "local DSL" in reasons["regression_residualization"]
    assert "OFF only" in reasons["nan_handling"]
    assert "trial budget" in reasons["peer_backfill"]

    residualization = _rules(playbook, "vector_residualization")
    plan = residualization.propose("sparse", SimSettings(), context, panel, capabilities=caps)
    assert [(p.rule_id, p.expression) for p in plan.proposals] == [
        ("vector_residualization", "vector_neut(sparse, rank(open))"),
    ]


def test_complete_account_snapshots_check_common_operators_and_setting_values(playbook, panel):
    context = RepairContext(frozenset({"CONCENTRATED_WEIGHT"}), coverage_passed=True)
    caps = RepairCapabilities(operators=frozenset(), settings=frozenset({("truncation", 0.075)}))
    only = _rules(playbook, "rank_weights", "lower_truncation")
    plan = only.propose("returns", SimSettings(), context, panel, capabilities=caps)
    assert plan.proposals == ()
    assert [(s.rule_id, s.reason) for s in plan.skipped] == [
        ("rank_weights", "BRAIN operator availability unverified: rank"),
        ("lower_truncation", "BRAIN setting availability unverified: truncation=0.05"),
    ]


def test_rank_repair_skips_unneutralized_weights(playbook, panel):
    context = RepairContext(frozenset({"CONCENTRATED_WEIGHT"}))
    plan = _rules(playbook, "rank_weights").propose("returns", SimSettings(neutralization="NONE"), context, panel)
    assert plan.proposals == ()
    assert "two-sided weights" in plan.skipped[0].reason


def test_logical_call_spelling_is_restored_in_event_repair(playbook, panel):
    context = RepairContext(frozenset({"HIGH_TURNOVER"}),
                            trade_entry="and_(volume > adv20, not(returns > 0))", trade_exit="close < open")
    caps = RepairCapabilities(operators=frozenset({"trade_when", "and", "not"}))
    plan = _rules(playbook, "trade_on_event").propose("returns", SimSettings(), context, panel, capabilities=caps)
    proposal, = plan.proposals
    assert proposal.expression == "trade_when(and(volume > adv20, not(returns > 0)), returns, close < open)"
    assert proposal.account_verified


def test_multiline_assignments_and_call_position_spelling(playbook, panel):
    parent = "ts_std_dev = close;\nfeature = ts_std(ts_std_dev, 5);\nfeature = feature + returns;"
    plan = _rules(playbook, "rank_weights").propose(parent, SimSettings(),
                                                   RepairContext(frozenset({"CONCENTRATED_WEIGHT"})), panel)
    proposal, = plan.proposals
    assert proposal.expression == (
        "ts_std_dev = close;\nfeature = ts_std_dev(ts_std_dev, 5);\nfeature = feature + returns;\nrank(feature)"
    )
    expected = compute("feature = ts_std(close, 5) + returns; rank(feature)", **panel)
    assert_frame_equal(compute(prepare(proposal.expression), **panel), expected)


def test_window_edit_keeps_assignment_scope_and_semantics(playbook, panel):
    parent = "factor = open;\nfactor = ts_mean(factor, 5);\nfactor"
    context = RepairContext(frozenset({"LOW_SHARPE"}), adjust_horizon=True)
    plan = _rules(playbook, "longer_horizon").propose(parent, SimSettings(), context, panel)
    proposal, = plan.proposals
    assert proposal.expression == "factor = open;\nfactor = ts_mean(factor, 20);\nfactor"
    assert_frame_equal(compute(prepare(proposal.expression), **panel), compute("ts_mean(open, 20)", **panel))


def test_field_swap_respects_reassignment_and_function_names(playbook, panel):
    parent = "x = close;\nclose = returns;\nrank(x + close)"
    context = RepairContext(frozenset({"LOW_SHARPE"}), field_swap=("close", "open"))
    plan = _rules(playbook, "replace_card_field").propose(parent, SimSettings(), context, panel)
    proposal, = plan.proposals
    assert proposal.expression == "x = open;\nclose = returns;\nrank(x + close)"
    assert_frame_equal(compute(prepare(proposal.expression), **panel), compute("rank(open + returns)", **panel))
    shadowed = "open = returns;\nts_mean(close, 5)"
    plan = _rules(playbook, "replace_card_field").propose(shadowed, SimSettings(), context, panel)
    assert plan.proposals == ()
    assert "shadowed" in plan.skipped[0].reason


def test_liquidity_decay_uses_fresh_temporaries(playbook, panel):
    parent = "repair_signal = returns; repair_liquidity = open; repair_signal + repair_liquidity"
    context = RepairContext(frozenset({"LOW_SUB_UNIVERSE_SHARPE"}), liquidity_dependent=True)
    plan = _rules(playbook, "decay_by_liquidity").propose(parent, SimSettings(), context, panel)
    proposal, = plan.proposals
    assert proposal.expression.splitlines()[:4] == ["repair_signal = returns;", "repair_liquidity = open;",
                                                   "repair_signal_ = repair_signal + repair_liquidity;",
                                                   "repair_liquidity_ = rank(volume * close);"]
    expected = compute("signal = returns + open; liq = rank(volume * close); "
                       "ts_decay_linear(signal, 5) * liq + ts_decay_linear(signal, 10) * (1 - liq)", **panel)
    assert_frame_equal(compute(prepare(proposal.expression), **panel), expected)


@pytest.mark.parametrize(("rule", "failure", "expression", "context", "message"), [
    ("rank_weights", "CONCENTRATED_WEIGHT", "score = rank(returns); score", {}, "already uses"),
    ("rank_weights", "CONCENTRATED_WEIGHT", "score = rank(returns); old = score; score = close; old", {}, "already uses"),
    ("floor_price_range", "CONCENTRATED_WEIGHT", "open / (low - high)", {}, "nonnegative"),
    ("floor_price_range", "CONCENTRATED_WEIGHT", "high = low; open / (high - low)", {}, "shadowed"),
    ("normalize_price_level", "CONCENTRATED_WEIGHT", "open", {}, "relative prices"),
    ("normalize_price_level", "CONCENTRATED_WEIGHT", "close", {"relative_price": True}, "other than close"),
    ("longer_horizon", "LOW_SHARPE", "ts_mean(close, 5)", {}, "horizon change"),
    ("longer_horizon", "LOW_SHARPE", "n = 5; ts_mean(close, n)", {"adjust_horizon": True}, "positive literal"),
    ("longer_horizon", "LOW_SHARPE", "ts_mean(close, 252)", {"adjust_horizon": True}, "No adjacent"),
    ("remove_size_overlay", "LOW_SUB_UNIVERSE_SHARPE", "returns * rank(cap)", {}, "incidental"),
    ("remove_size_overlay", "LOW_SUB_UNIVERSE_SHARPE", "rank(cap) * -assets", {"remove_size_overlay": True},
     "exactly one"),
    ("lower_truncation", "CONCENTRATED_WEIGHT", "returns", {}, "instrument-count"),
    ("trade_on_event", "HIGH_TURNOVER", "returns", {"trade_entry": "volume > adv20"}, "entry and exit"),
    ("trade_on_event", "HIGH_TURNOVER", "returns", {"trade_entry": "volume > adv20; returns", "trade_exit": "-1"},
     "Invalid FASTEXPR"),
    ("blend_low_volatility", "HIGH_DRAWDOWN", "returns", {"low_volatility_signal": "returns"}, "distinct"),
])
def test_context_guards(playbook, panel, rule, failure, expression, context, message):
    plan = _rules(playbook, rule).propose(expression, SimSettings(), RepairContext(frozenset({failure}), **context),
                                         panel, capabilities=ACCOUNT if rule == "trade_on_event" else RepairCapabilities())
    assert plan.proposals == ()
    assert message in plan.skipped[0].reason


def test_real_dsl_rejects_wrong_arity_before_returning_child(playbook, panel):
    caps = replace(ACCOUNT, operators=ACCOUNT.operators | {"ts_mean"})
    context = RepairContext(frozenset({"HIGH_TURNOVER"}), trade_entry="volume > adv20", trade_exit="ts_mean(close)")
    plan = _rules(playbook, "trade_on_event").propose("returns", SimSettings(), context, panel, capabilities=caps)
    assert plan.proposals == ()
    assert "Local validation failed" in plan.skipped[0].reason


@pytest.mark.parametrize("parent", ["x = y = returns; x", "made_up(returns)", "rank = returns; rank(close)",
                                   "returns if close > open else close", "unknown_field + returns"])
def test_invalid_parent_rejected_before_editing(playbook, panel, parent):
    with pytest.raises(AlphaParseError):
        playbook.propose(parent, SimSettings(), RepairContext(frozenset({"CONCENTRATED_WEIGHT"})), panel)


def test_fitness_routing_priority_and_trial_budgets(playbook, panel):
    high = RepairContext(frozenset({"LOW_FITNESS"}), turnover=0.31, repairs_tried=1, card_trials_remaining=1)
    plan = playbook.propose("returns", SimSettings(), high, panel)
    assert plan.remaining_trials == 1
    proposal, = plan.proposals
    assert proposal.rule_id == "increase_decay"
    assert proposal.targets == {"LOW_FITNESS"}
    assert any(s.rule_id == "linear_decay" and "trial budget" in s.reason for s in plan.skipped)
    low = replace(high, turnover=0.30, repairs_tried=0, card_trials_remaining=2)
    plan = playbook.propose("returns", SimSettings(), low, panel)
    assert [p.rule_id for p in plan.proposals] == ["industry_neutralization", "subindustry_neutralization"]
    assert all(p.targets == {"LOW_FITNESS"} for p in plan.proposals)
    assert playbook.propose("returns", SimSettings(), replace(low, repairs_tried=3), panel).remaining_trials == 0
    assert playbook.propose("returns", SimSettings(), replace(low, card_trials_remaining=0), panel).proposals == ()
    assert playbook.propose("returns", SimSettings(), replace(low, turnover=None), panel).proposals == ()
    unstable = replace(high, failures=high.failures | {"UNSTABLE_IS_YEARS"})
    plan = playbook.propose("returns", SimSettings(), unstable, panel)
    assert plan.proposals == ()
    assert plan.rejection and "Unstable" in plan.rejection


def test_adapt_local_checks_without_conflating_ladder_and_unstable_years():
    report = CheckReport([
        CheckLine("turnover", False, 0.01, 0.70, ""), CheckLine("weight_count", True, 0.90, 0.90, ""),
        CheckLine("max_weight", False, 0.12, 0.10, ""), CheckLine("correlation", False, 0.80, 0.70, ""),
        CheckLine("sub_TOP500", False, 0.0, 1.0, ""), CheckLine("ladder", False, 0.0, 1.0, ""),
    ], False, "")
    ctx = RepairContext.from_report(report, additional_failures=frozenset({"HIGH_DRAWDOWN"}), card_trials_remaining=2)
    assert ctx.turnover == 0.01
    assert ctx.coverage_passed
    assert ctx.card_trials_remaining == 2
    assert ctx.failures == {"LOW_TURNOVER", "CONCENTRATED_WEIGHT", "POOL_CORRELATION", "LOW_SUB_UNIVERSE_SHARPE",
                            "HIGH_DRAWDOWN", "LOW_SHARPE"}
    high = replace(report, lines=[CheckLine("turnover", False, 0.70, 0.70, "")])
    assert RepairContext.from_report(high).failures == {"HIGH_TURNOVER"}


def test_public_catalog_and_schema(playbook, tmp_path):
    assert playbook.version == 0
    assert {r.account_requirement for r in playbook.rules if r.account_requirement} == {
        "hump", "trade_when", "ts_backfill", "group_backfill", "vector_neut", "regression_neut", "nanHandling=ON",
    }
    assert len(playbook.rules) >= 15
    assert all(rule.sources and all(url.startswith("https://github.com/") for url in rule.sources) for rule in playbook.rules)
    assert playbook.max_repair_trials_per_card == 3
    assert len(playbook.forbidden_moves) >= 4
    raw = yaml.safe_load(DEFAULT_PLAYBOOK.read_text(encoding="utf-8"))
    raw["rules"][0]["sources"] = ["unknown"]
    malformed = tmp_path / "rules.yaml"
    malformed.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown source IDs"):
        load_playbook(malformed)


@pytest.mark.parametrize(("window", "neighbor"), [(5, 20), (20, 60), (60, 120), (120, 252), (252, 120)])
def test_adjacent_window_changes_only_the_first_eligible_grid_window(window, neighbor):
    assert adjacent_window(f"ts_corr(close, open, {window}) + ts_mean(returns, 5)") == (
        f"ts_corr(close, open, {neighbor}) + ts_mean(returns, 5)"
    )


@pytest.mark.parametrize(("name", "loader"), [
    ("brain_consultant_tests.yaml", load_config), ("repair_playbook.yaml", load_playbook),
])
def test_brain_config_paths_resolve_in_checkout_and_wheel_layouts(tmp_path, monkeypatch, name, loader):
    checkout = sim_settings.CONFIG_DIR.parent
    project = tomllib.loads((checkout / "pyproject.toml").read_text(encoding="utf-8"))
    includes = project["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
    relative_config = f"configs/{name}"
    source = checkout / relative_config
    assert sim_settings.bundled_config(name) == source
    installed_config = tmp_path / includes[relative_config]
    installed_config.parent.mkdir(parents=True)
    installed_config.write_bytes(source.read_bytes())
    monkeypatch.setattr(sim_settings, "CONFIG_DIR", tmp_path / "missing-checkout" / "configs")
    monkeypatch.setattr(sim_settings, "__file__", str(tmp_path / "alphalab" / "sim" / "settings.py"))
    resolved = sim_settings.bundled_config(name)
    assert resolved == installed_config
    assert loader(resolved) == loader(source)

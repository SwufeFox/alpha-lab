"""Pool scoring, local evaluation and the daily copy-paste export for the WorldQuant BRAIN UI.

``evaluate_and_add`` runs the BRAIN-style local evaluation (IS 2014-01-01..2023-12-31 with TOP1000/TOP500
sub-universes, OS 2024-01-01..latest session), the consultant checks with correlation against the pool, then stores
the candidate and runs admission. ``today`` ranks pooled entries; OS is never part of the score. Every pool metric
is in-window (``metrics(..., extended=False)``). The IS view cuts the calendar and price adjustment anchors off
at the end of 2023. ``format_entry`` displays non-finite numbers as ``n/a`` and an OS without sessions
(``alphalab.search.holdout``) as ``no held-out run``.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace
from datetime import date

import polars as pl

from alphalab.brain.checks import CheckReport, CorrResult, load_config, run_checks
from alphalab.brain.pool.admission import DEFAULT_AGAINST, PoolCorrIndex, admit, correlation_check, pool_pnls
from alphalab.brain.pool.registry import Pool, PoolEntry
from alphalab.sim.engine import simulate
from alphalab.sim.expr import referenced_fields
from alphalab.sim.metrics import Metrics, metrics, pct
from alphalab.sim.settings import SimSettings

IS_START, IS_END, OS_START = "2014-01-01", "2023-12-31", "2024-01-01"
SUB_UNIVERSES = ("TOP1000", "TOP500")
SEPARATOR = "-" * 60


def score_of(sharpe: float, fitness: float, trial_count: int, max_corr_submitted: float | None) -> float:
    """The pool score of IS ``sharpe`` and ``fitness``, penalized by the trials made and by the max correlation to
    submitted alphas (None: nothing to compare with, no penalty)."""
    return ((sharpe - 1.58) / 1.58 + (fitness - 1.0) - 0.05 * math.log(1 + trial_count)
            - max(0.0, (max_corr_submitted or 0.0) - 0.3))


def score(e: PoolEntry, max_corr_submitted: float | None) -> float:
    return score_of(e.is_metrics.sharpe, e.is_metrics.fitness, e.trial_count, max_corr_submitted)


def max_corr_to_submitted(
    pool: Pool, e: PoolEntry,
    submitted: Mapping[str, tuple[pl.DataFrame, float]] | PoolCorrIndex | None = None,
) -> float | None:
    """Max IS-PnL correlation of ``e`` with the submitted alphas (None when there are none to compare with)."""
    if submitted is None:
        others: Mapping[str, tuple[pl.DataFrame, float]] | PoolCorrIndex = pool_pnls(pool, {"submitted"}, e.pool_id)
        if not others:
            return None
        return correlation_check(pool.pnl(e.pool_id, "IS"), e.is_metrics.sharpe, others).max_corr
    if isinstance(submitted, PoolCorrIndex):
        if len(submitted) == 0 or (len(submitted) == 1 and e.pool_id in submitted):
            return None
        e_pnl = submitted.raw_pnl(e.pool_id) if e.pool_id in submitted else pool.pnl(e.pool_id, "IS")
        exclude = e.pool_id if e.pool_id in submitted else None
        return correlation_check(e_pnl, e.is_metrics.sharpe, submitted, exclude=exclude).max_corr
    if e.pool_id in submitted:
        others = {pid: val for pid, val in submitted.items() if pid != e.pool_id}
    else:
        others = submitted
    if not others:
        return None
    e_pnl = submitted[e.pool_id][0] if e.pool_id in submitted else pool.pnl(e.pool_id, "IS")
    return correlation_check(e_pnl, e.is_metrics.sharpe, others).max_corr


def today_scored(pool: Pool, n: int = 5) -> list[tuple[PoolEntry, float | None]]:
    """Top ``n`` pooled entries with their max IS-PnL correlation to submitted alphas, using live trial counts for
    cards with a repair journal."""
    from alphalab.brain.repair.journal import RepairJournal

    entries = pool.members({"pooled"})
    if not entries:
        return []
    cards = {e.card_id for e in entries if e.card_id is not None}
    lake_root = pool.root.parent
    if cards and (lake_root / RepairJournal.RELATIVE_PATH).is_file():
        journal = RepairJournal(lake_root)
        totals = {card_id: journal.usage(card_id)[0] for card_id in cards}
        entries = [replace(e, trial_count=max(e.trial_count, totals.get(e.card_id, 0))) for e in entries]
    submitted = PoolCorrIndex(pool_pnls(pool, {"submitted"}))
    ranked = []
    for e in entries:
        corr = max_corr_to_submitted(pool, e, submitted=submitted)
        ranked.append((score(e, corr), e, corr))
    ranked.sort(key=lambda t: (-t[0], t[1].pool_id))
    return [(e, corr) for _, e, corr in ranked[:n]]


def today(pool: Pool, n: int = 5) -> list[PoolEntry]:
    """Top ``n`` pooled entries, using live trial counts for cards with a repair journal."""
    return [e for e, _ in today_scored(pool, n)]


def fmt(x: float | None, spec: str = ".2f") -> str:
    """``x`` formatted with ``spec``; ``n/a`` when it is None or not finite."""
    return format(x, spec) if x is not None and math.isfinite(x) else "n/a"


def fmt_pct(x: float | None) -> str:
    """A fraction as a percentage with one decimal; ``n/a`` when it is None or not finite."""
    return "n/a" if x is None or not math.isfinite(pct(x)) else f"{pct(x):.1f}%"


def os_line(o: Metrics) -> str:
    """The OS line of ``format_entry``: Sharpe, turnover and returns, or ``no held-out run`` without sessions."""
    if o.days <= 0:
        return "Local OS 2024–: no held-out run"
    return f"Local OS 2024–: Sharpe {fmt(o.sharpe)} | Turnover {fmt_pct(o.turnover)} | Returns {fmt_pct(o.returns)}"


def format_entry(e: PoolEntry, max_corr_submitted: float | None = None) -> str:
    i = e.is_metrics
    corr = f"{fmt(e.max_corr)} ({e.max_corr_id})" if e.max_corr is not None else "n/a"
    return "\n".join([
        f"{e.pool_id}  score {fmt(score(e, max_corr_submitted))}",
        "Expression:",
        e.expression,
        "Settings:",
        e.settings.ui_block(),
        f"Why: {e.rationale}",
        f"Local IS 2014–2023: Sharpe {fmt(i.sharpe)} | Fitness {fmt(i.fitness)} | Turnover {fmt_pct(i.turnover)} | "
        f"Returns {fmt_pct(i.returns)} | Drawdown {fmt_pct(i.drawdown)} | Max corr {corr}",
        os_line(e.os_metrics),
    ])


def evaluate_and_add(
    expr: str, settings: SimSettings, rationale: str, store, conv, pool: Pool,
    card_id: str | None = None, trial_count: int = 1, against: set[str] = DEFAULT_AGAINST,
) -> tuple[str, CheckReport, CorrResult]:
    is_s = replace(settings, startDate=IS_START, endDate=IS_END)
    last: date = store.sessions(date.min, date.max)[-1].item()
    os_s = replace(settings, startDate=OS_START, endDate=last.isoformat())

    is_store = store.as_of(date.fromisoformat(IS_END))
    is_res = simulate(expr, is_s, is_store, conv, include_next_session=False, keep_weights=False)
    is_m = metrics(is_res, extended=False)
    sub = {u: metrics(simulate(expr, is_s, is_store, conv, universe_override=u, include_next_session=False,
                               keep_weights=False), extended=False) for u in SUB_UNIVERSES}
    os_res = simulate(expr, os_s, store, conv, include_next_session=False, keep_weights=False)
    os_m = metrics(os_res, extended=False)

    others = PoolCorrIndex(pool_pnls(pool, against))
    corr = correlation_check(is_res.pnl, is_m.sharpe, others)
    report = run_checks(is_res, is_m, sub, corr, load_config())

    fields = sorted(referenced_fields(expr, store.fields()))
    pid = pool.add_candidate(expr, is_s, rationale, fields, card_id, is_res.pnl, os_res.pnl, is_m, os_m,
                             report, trial_count)  # stored settings = the IS settings simulated
    if pool.get(pid).status == "candidate":  # an existing duplicate keeps its earlier outcome
        corr = admit(pool, pid, against=set(against), others=others)
    return pid, report, corr

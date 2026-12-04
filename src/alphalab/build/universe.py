"""Daily TOPN universe membership (liquidity-ranked), approximating BRAIN TOP3000/2000/1000/500/200.

``build_universes`` is a pure function of (panel, calendar, rule); file writing is separate
(``write_universes`` / ``build_universe``). The rule fields are calibration knobs.

Conventions
-----------
* Ranking on a rebalance date R uses trading inputs through the previous session only.
* ``adv20_dollar`` = mean of ``close * volume`` over the ``lookback`` sessions ending at the previous
  session, ignoring null-close rows. A security with fewer than ``lookback`` valid sessions in the
  window still ranks if it has at least ``lookback // 2`` (10 for the default 20). ``cap`` = the previous
  session's ``cap`` (a security without a row on that session does not rank).
* ``size_liquidity`` = geometric mean of the previous session's cap and trailing mean daily
  dollar volume through that same session. It uses 20 or 60 exchange sessions and the same
  minimum observation count as ADV. Only positive closes and finite, nonnegative share volumes contribute.
  A security needs an eligible previous-session row with positive finite cap, a positive finite
  score and a panel row on R. Only row presence is used on R, including delisting pseudo-rows.
* With daily ``size_liquidity``, a nonzero ``stay_in_buffer`` retains incumbents ranked at most
  ``N + ceil(N * stay_in_buffer)`` and fills vacant slots in rank order. At each requested size
  below the largest, both retention and entry are limited to members of the next larger requested
  universe. An incumbent outside that parent is excluded. The cutoff uses the global rank.
* Eligibility: only panel rows whose ``security_subtype`` is in ``eligible_subtypes`` count. The real
  panel codes common stock as ``COM``; REIT and ADR are not coded separately (CRSP carries ETF/CEF/UNK
  for the rest), so the default is ``{"COM"}``. ETFs, funds and unknowns are excluded.
* A security whose last panel row precedes the rebalance date is not ranked (already gone).
* Rebalance: ``daily`` every session, ``monthly`` first session of each month, ``quarterly`` first
  session of Jan/Apr/Jul/Oct. The first session has no previous session and never rebalances.
* Membership holds until the next rebalance and ends early after the security's last panel row
  (delisting pseudo-rows are panel rows). Ties break by lower ``sec_id``.
* Every membership row carries ``source`` = ``SOURCE`` and ``available_at`` = 00:00 America/New_York (in UTC)
  of the rebalance date that started its membership period (the ranking uses data through the previous session).
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl

from alphalab.build.master import UTC_US, _git_commit, avail_at
from alphalab.lake.client import LakeClient, clear_etag

log = logging.getLogger(__name__)

PANEL_PREFIX = "alphalab/panel/equity_daily/"
CALENDAR_KEY = "alphalab/master/calendar.parquet"
UPLOAD_PREFIX = "alphalab/universe/"
DEFAULT_SIZES = (3000, 2000, 1000, 500, 200)
OUTPUT_YEARS = range(2010, 2027)  # 2009 is warm-up only
SOURCE = "alphalab_universe"
SCHEMA = {"date": pl.Date, "sec_id": pl.Int64, "source": pl.String, "available_at": UTC_US}


@dataclass(frozen=True)
class UniverseRule:
    metric: Literal["adv20_dollar", "cap", "size_liquidity"] = "adv20_dollar"
    lookback: int = 20
    rebalance: Literal["daily", "monthly", "quarterly"] = "monthly"
    eligible_subtypes: frozenset[str] = frozenset({"COM"})
    stay_in_buffer: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.stay_in_buffer) or self.stay_in_buffer < 0:
            raise ValueError("stay_in_buffer must be finite and nonnegative")
        if self.metric == "size_liquidity":
            if self.rebalance != "daily" or self.lookback not in (20, 60):
                raise ValueError("size_liquidity requires daily rebalance and a lookback of 20 or 60 sessions")
        elif self.stay_in_buffer:
            raise ValueError("stay_in_buffer requires metric='size_liquidity'")


def rule_meta(rule: UniverseRule) -> dict:
    """The rule as recorded in each universe file's meta JSON (``rule``) and checked by ``FeatureStore.universe``."""
    meta: dict = {
        "metric": rule.metric,
        "lookback": rule.lookback,
        "rebalance": rule.rebalance,
        "eligible_subtypes": sorted(rule.eligible_subtypes),
    }
    if rule.stay_in_buffer:
        meta["stay_in_buffer"] = rule.stay_in_buffer
    return meta


def _rebalance_idx(calendar: list[dt.date], rebalance: str) -> list[int]:
    out = []
    for i in range(1, len(calendar)):
        d, prev = calendar[i], calendar[i - 1]
        new_month = (d.year, d.month) != (prev.year, prev.month)
        if rebalance == "daily" or (new_month and (rebalance == "monthly" or d.month in (1, 4, 7, 10))):
            out.append(i)
    return out


def _buffered_top(ranked: pl.DataFrame, size: int, cutoff: int) -> pl.DataFrame:
    """Select each session's incumbents and replacements from rows sorted by session and rank."""
    if size <= 0 or ranked.is_empty():
        return ranked.clear()

    days = ranked["r"].rle().struct.unnest().select("value", "len")
    sec_ids = ranked["sec_id"].to_numpy()
    ranks = ranked["rank"].to_numpy()
    take = np.empty(min(ranked.height, days.height * size), dtype=np.intp)
    offset = used = 0
    last_day = -1
    previous: set[int] = set()
    for day, count in days.iter_rows():
        if day != last_day + 1:
            previous.clear()  # a session with no candidates ends the previous membership
        if previous and count > size:
            within = np.searchsorted(ranks[offset:offset + count], cutoff, side="right")
            ids = sec_ids[offset:offset + max(size, within)].tolist()
            keep = [i for i, sec_id in enumerate(ids[:within]) if sec_id in previous]
            need = size - len(keep)
            if need:
                available = [i for i, sec_id in enumerate(ids[:size]) if i >= within or sec_id not in previous]
                keep.extend(available[:need])
                keep.sort()  # preserve global rank order for the next smaller universe
        else:
            count_to_take = min(size, count)
            ids = sec_ids[offset:offset + count_to_take].tolist()
            keep = list(range(count_to_take))
        stop = used + len(keep)
        take[used:stop] = keep
        take[used:stop] += offset
        previous = {ids[i] for i in keep}
        used, offset, last_day = stop, offset + count, day
    return ranked[take[:used]]


def _build_size_liquidity(
    panel: pl.LazyFrame, cal: pl.DataFrame, sizes: tuple[int, ...], rule: UniverseRule
) -> dict[int, pl.DataFrame]:
    if not sizes:
        return {}

    rows = panel.join(cal.lazy(), on="date")
    dollar_volume = pl.col("close").cast(pl.Float64) * pl.col("volume")
    valid_trade = (pl.col("close") > 0) & (pl.col("volume") >= 0) & dollar_volume.is_finite()
    cutoffs = {n: n + math.ceil(n * rule.stay_in_buffer) for n in sizes}
    ranked = (
        rows.filter(pl.col("security_subtype").is_in(list(rule.eligible_subtypes)))
        .select(
            "sec_id", "idx", pl.col("cap").cast(pl.Float64),
            pl.when(valid_trade).then(dollar_volume).alias("dv"),
        )
        .sort("sec_id", "idx")
        .rolling("idx", period=f"{rule.lookback}i", group_by="sec_id")
        .agg(pl.col("cap").last(), pl.col("dv").mean().alias("adv"), pl.col("dv").count().alias("n"))
        .filter((pl.col("n") >= rule.lookback // 2) & pl.col("cap").is_finite() & (pl.col("cap") > 0))
        .with_columns((pl.col("cap") * pl.col("adv")).sqrt().alias("score"), (pl.col("idx") + 1).alias("r"))
        .filter(pl.col("score").is_finite() & (pl.col("score") > 0))
        .join(rows.select("sec_id", pl.col("idx").alias("r")), on=["sec_id", "r"], how="semi")
        .sort(["r", "score", "sec_id"], descending=[False, True, False])
        .with_columns((pl.int_range(pl.len()).over("r") + 1).alias("rank"))
        .filter(pl.col("rank") <= max(cutoffs.values()))
        .select("r", "sec_id", "rank")
        .collect()
    )
    dates = cal.rename({"idx": "r"})
    out: dict[int, pl.DataFrame] = {}
    for n, cutoff in sorted(cutoffs.items(), reverse=True):
        if rule.stay_in_buffer:
            ranked = _buffered_top(ranked, n, cutoff)
        else:
            ranked = ranked.filter(pl.col("rank") <= n)
        out[n] = (
            ranked.join(dates, on="r")
            .select("date", "sec_id", pl.lit(SOURCE).alias("source"), avail_at("date"))
            .sort("date", "sec_id")
        )
    return {n: out[n] for n in sizes}


def build_universes(
    panel: pl.LazyFrame,
    calendar: list[dt.date],
    sizes: tuple[int, ...] = DEFAULT_SIZES,
    rule: UniverseRule = UniverseRule(),
) -> dict[int, pl.DataFrame]:
    """Long membership per size: date, sec_id, source, available_at (``SCHEMA``). ``panel``: date, sec_id, close,
    volume, cap, security_subtype."""
    cal = pl.DataFrame({"date": calendar, "idx": range(len(calendar))}, schema={"date": pl.Date, "idx": pl.Int64})
    empty = pl.DataFrame(schema=SCHEMA)
    rebal = _rebalance_idx(calendar, rule.rebalance)
    if not rebal:
        return {n: empty for n in sizes}

    if rule.metric == "size_liquidity":
        return _build_size_liquidity(panel, cal, sizes, rule)

    adv = rule.metric == "adv20_dollar"
    window = rule.lookback if adv else 1
    min_obs = max(1, window // 2) if adv else 1
    value = pl.col("close") * pl.col("volume") if adv else pl.col("cap")

    rows = (
        panel.filter(pl.col("security_subtype").is_in(list(rule.eligible_subtypes)))
        .join(cal.lazy(), on="date")
        .select("sec_id", "idx", value.alias("v"))
    )
    last_idx = rows.group_by("sec_id").agg(pl.col("idx").max().alias("last_idx"))
    # one row per (rebalance, offset): the window sessions ending at the previous session
    wins = (
        pl.DataFrame({"r": rebal}, schema={"r": pl.Int64})
        .join(pl.DataFrame({"k": range(window)}, schema={"k": pl.Int64}), how="cross")
        .select("r", (pl.col("r") - 1 - pl.col("k")).alias("idx"))
    )
    ranked = (
        wins.lazy()
        .join(rows.filter(pl.col("v").is_not_null()), on="idx")
        .group_by("r", "sec_id")
        .agg(pl.col("v").mean().alias("score"), pl.len().alias("n"))
        .filter(pl.col("n") >= min_obs)
        .join(last_idx, on="sec_id")
        .filter(pl.col("last_idx") >= pl.col("r"))
        .sort(["r", "score", "sec_id"], descending=[False, True, False])
        .with_columns((pl.int_range(pl.len()).over("r") + 1).alias("rank"))
        .select("r", "sec_id", "rank", "last_idx")
        .collect()
    )
    nxt = pl.DataFrame(
        {"r": rebal, "nxt": rebal[1:] + [len(calendar)]}, schema={"r": pl.Int64, "nxt": pl.Int64}
    )
    out: dict[int, pl.DataFrame] = {}
    for n in sizes:
        top = ranked.filter(pl.col("rank") <= n).join(nxt, on="r")
        if top.is_empty():
            out[n] = empty
            continue
        out[n] = (
            top.select(
                "sec_id",
                "r",
                pl.int_ranges("r", pl.min_horizontal(pl.col("nxt"), pl.col("last_idx") + 1)).alias("idx"),
            )
            .explode("idx")
            .join(cal, on="idx")
            .join(cal.select(pl.col("idx").alias("r"), pl.col("date").alias("rebalance_date")), on="r")
            .select("date", "sec_id", pl.lit(SOURCE).alias("source"), avail_at("rebalance_date"))
            .sort("date", "sec_id")
        )
    return out


def write_universes(
    universes: dict[int, pl.DataFrame], client: LakeClient, rule: UniverseRule, inputs: dict, years=OUTPUT_YEARS,
    *, upload: bool = True,
) -> list[Path]:
    """Write every universe to the mirror before uploading the completed year files."""
    commit, built_at = _git_commit(), dt.datetime.now(dt.timezone.utc).isoformat()
    paths: list[Path] = []
    uploads: list[tuple[Path, str]] = []
    for n, df in universes.items():
        prefix = f"{UPLOAD_PREFIX}top{n}/"
        out_dir = client.local_path(prefix.rstrip("/"))
        out_dir.mkdir(parents=True, exist_ok=True)
        for year in years:
            part = df.filter(pl.col("date").dt.year() == year)
            if part.is_empty():
                continue
            path = out_dir / f"year={year}.parquet"
            meta = out_dir / f"year={year}.meta.json"
            clear_etag(path), clear_etag(meta)  # rewritten locally: the mirrored ETags no longer describe them
            part.write_parquet(path)
            meta.write_text(
                json.dumps(
                    {
                        "size": n,
                        "year": year,
                        "rule": rule_meta(rule),
                        "inputs": inputs,
                        "rows": part.height,
                        "sessions": part["date"].n_unique(),
                        "git_commit": commit,
                        "built_at": built_at,
                    },
                    indent=2,
                )
            )
            paths.append(path)
            uploads += [(path, prefix + path.name), (meta, prefix + meta.name)]
    if upload:
        for local, key in uploads:
            client.put_file(local, key)
    return paths


def build_universe(
    client: LakeClient, rule: UniverseRule = UniverseRule(), sizes: tuple[int, ...] = DEFAULT_SIZES,
    *, local_only: bool = False,
) -> tuple[dict[int, pl.DataFrame], list[Path]]:
    panel_dir = client.local_path(PANEL_PREFIX) if local_only else client.mirror(PANEL_PREFIX)
    panel = pl.scan_parquet(str(panel_dir / "year=*.parquet")).select(
        "date", "sec_id", "close", "volume", "cap", "security_subtype"
    )
    calendar = pl.read_parquet(client.local_path(CALENDAR_KEY))["date"].sort().to_list()
    universes = build_universes(panel, calendar, sizes, rule)
    paths = write_universes(universes, client, rule, {"panel": PANEL_PREFIX, "calendar": CALENDAR_KEY},
                            upload=not local_only)
    return universes, paths

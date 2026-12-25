from __future__ import annotations

import datetime as dt
import logging
from pathlib import Path

import polars as pl
import pytest

from alphalab.build import features_fnd2
from alphalab.build.features_fnd2 import (
    CALENDAR_KEY,
    COMPANY_PREFIX,
    CONFIG_PATH,
    FACT_COLS,
    FACTS_PREFIX,
    FX_KEY,
    ID_MAP_KEY,
    Recipe,
    _stage_facts,
    acceptance_session,
    build_features_fnd2,
    cik_links,
    field_state,
    load_config,
    panel,
    state,
    to_usd,
    usd_rates,
    versions,
)

D = dt.date
# sessions: Mon 2022-02-28 .. Fri 2022-03-04, Mon 2022-03-07 ..
SESSIONS = [D(2022, 2, 28) + dt.timedelta(days=i) for i in range(400) if (D(2022, 2, 28) + dt.timedelta(days=i)).weekday() < 5]
NO_FX = pl.DataFrame(schema={"cur": pl.String, "date": pl.Date, "usd_per": pl.Float64})


def _ts(y, m, d, h=12, mi=0):
    return dt.datetime(y, m, d, h, mi, tzinfo=dt.timezone.utc)


def _facts(rows):
    """rows: (cik, concept, unit, period_start, period_end, value, form, accn, available_at[UTC datetime])."""
    return pl.DataFrame(rows, schema={"cik": pl.Int64, "concept": pl.String, "unit": pl.String,
                                      "period_start": pl.Date, "period_end": pl.Date, "value": pl.Float64,
                                      "form": pl.String, "accn": pl.String,
                                      "available_at": pl.Datetime("us", "UTC")}, orient="row")


def _state_on(st: pl.DataFrame, day: dt.date, cik: int = 1):
    s = st.filter((pl.col("cik") == cik) & (pl.col("e") <= day)).sort("e")
    return s["value"][-1] if s.height else None


def test_acceptance_session_uses_the_new_york_date_whatever_the_time():
    f = pl.DataFrame({"available_at": [
        _ts(2022, 3, 1, 15),  # 10:00 ET Tue -> Tue
        _ts(2022, 3, 2, 1, 30),  # Tue 20:30 ET (after the close) -> still Tue
        _ts(2022, 3, 5, 15),  # Saturday -> Monday
        _ts(2022, 3, 1, 4, 59),  # Mon 23:59 ET -> Mon
    ]}, schema={"available_at": pl.Datetime("us", "UTC")}).with_row_index("i")
    out = {r["i"]: r["a"] for r in acceptance_session(f, SESSIONS).iter_rows(named=True)}
    assert out == {0: D(2022, 3, 1), 1: D(2022, 3, 1), 2: D(2022, 3, 7), 3: D(2022, 2, 28)}


def test_tag_priority_within_a_filing_and_fallback_tag_elsewhere():
    fy = (D(2021, 1, 1), D(2021, 12, 31))
    f = _facts([
        (1, "B", "USD", *fy, 20.0, "10-K", "k1", _ts(2022, 3, 1)),
        (1, "A", "USD", *fy, 10.0, "10-K", "k1", _ts(2022, 3, 1)),  # same filing: A beats B
        (2, "B", "USD", *fy, 30.0, "10-K", "k2", _ts(2022, 3, 1)),  # only B reported: B
    ])
    st = field_state(f, Recipe("a", ("A", "B")), NO_FX, SESSIONS)
    assert _state_on(st, D(2022, 3, 1), 1) == 10.0 and _state_on(st, D(2022, 3, 1), 2) == 30.0


def test_restatement_counts_only_from_its_own_acceptance_and_older_periods_never_override():
    f = _facts([
        (1, "A", "USD", D(2021, 1, 1), D(2021, 12, 31), 10.0, "10-K", "k21", _ts(2022, 3, 1)),
        (1, "A", "USD", D(2021, 1, 1), D(2021, 12, 31), 12.0, "10-K/A", "k21a", _ts(2022, 5, 2)),
        (1, "A", "USD", D(2022, 1, 1), D(2022, 12, 31), 15.0, "10-K", "k22", _ts(2023, 3, 1)),
        # FY2021 restated again as a comparative in the FY2022 10-K and a later 10-K/A: older period, ignored
        (1, "A", "USD", D(2021, 1, 1), D(2021, 12, 31), 13.0, "10-K", "k22", _ts(2023, 3, 1)),
        (1, "A", "USD", D(2021, 1, 1), D(2021, 12, 31), 14.0, "10-K/A", "k21b", _ts(2023, 4, 3)),
        (1, "A", "USD", D(2022, 1, 1), D(2022, 3, 31), 99.0, "10-Q", "q1", _ts(2022, 5, 9)),  # 10-Q: not annual
    ])
    st = field_state(f, Recipe("a", ("A",)), NO_FX, SESSIONS)
    assert _state_on(st, D(2022, 2, 28)) is None
    assert _state_on(st, D(2022, 4, 29)) == 10.0
    assert _state_on(st, D(2022, 5, 2)) == 12.0
    assert _state_on(st, D(2022, 12, 30)) == 12.0
    assert _state_on(st, D(2023, 3, 1)) == 15.0
    assert _state_on(st, D(2023, 4, 3)) == 15.0


def test_quarterly_ytd_differencing_and_q4_from_the_annual_total():
    s = D(2022, 1, 1)
    f = _facts([
        (1, "A", "USD", s, D(2022, 3, 31), 5.0, "10-Q", "q1", _ts(2022, 5, 2)),  # Q1 3M
        (1, "A", "USD", s, D(2022, 6, 30), 12.0, "10-Q", "q2", _ts(2022, 8, 1)),  # 6M YTD only -> Q2 = 7
        (1, "A", "USD", D(2022, 7, 1), D(2022, 9, 30), 8.0, "10-Q", "q3", _ts(2022, 10, 31)),  # Q3 3M reported
        (1, "A", "USD", s, D(2022, 9, 30), 20.0, "10-Q", "q3", _ts(2022, 10, 31)),  # 9M YTD (not used for Q3)
        (1, "A", "USD", s, D(2022, 12, 31), 30.0, "10-K", "k", _ts(2023, 2, 27)),  # FY -> Q4 = 30 - 20
        # a rate (non-monetary unit) is never differenced: only its 3-month value counts
        (2, "A", "pure", s, D(2022, 3, 31), 0.20, "10-Q", "r1", _ts(2022, 5, 2)),
        (2, "A", "pure", s, D(2022, 6, 30), 0.25, "10-Q", "r2", _ts(2022, 8, 1)),
    ])
    st = field_state(f, Recipe("q", ("A",)), NO_FX, SESSIONS)
    assert _state_on(st, D(2022, 5, 2)) == 5.0
    assert _state_on(st, D(2022, 8, 1)) == pytest.approx(7.0)
    assert _state_on(st, D(2022, 10, 31)) == 8.0
    assert _state_on(st, D(2023, 2, 27)) == pytest.approx(10.0)
    assert _state_on(st, D(2022, 8, 1), 2) == pytest.approx(0.20)


def test_ytd_difference_needs_a_previous_ytd_visible_at_the_filing():
    s = D(2022, 1, 1)
    f = _facts([
        (1, "A", "USD", s, D(2022, 6, 30), 12.0, "10-Q", "q2", _ts(2022, 8, 1)),  # 6M, no Q1 known yet
        (1, "A", "USD", s, D(2022, 3, 31), 5.0, "10-Q/A", "q1a", _ts(2022, 9, 1)),  # Q1 arrives later
    ])
    v = versions(to_usd(acceptance_session(f.with_columns(pl.lit(0).alias("pri")), SESSIONS), NO_FX), "q")
    assert v.filter(pl.col("period_end") == D(2022, 6, 30)).is_empty()


def test_fx_conversion_direct_inverse_and_euro_cross():
    fx = pl.DataFrame({
        "pair": ["EURUSD", "USDJPY", "EURPLN"], "base": ["EUR", "USD", "EUR"], "quote": ["USD", "JPY", "PLN"],
        "observation_date": [D(2022, 12, 30)] * 3, "rate": [1.07, 130.0, 4.68]})
    rates = usd_rates(fx)
    f = _facts([
        (1, "A", "EUR", D(2022, 1, 1), D(2022, 12, 31), 100.0, "10-K", "k1", _ts(2023, 3, 1)),
        (2, "A", "JPY", D(2022, 1, 1), D(2022, 12, 31), 1300.0, "10-K", "k2", _ts(2023, 3, 1)),
        (3, "A", "PLN", D(2022, 1, 1), D(2022, 12, 31), 468.0, "10-K", "k3", _ts(2023, 3, 1)),
        (4, "A", "pure", D(2022, 1, 1), D(2022, 12, 31), 0.21, "10-K", "k4", _ts(2023, 3, 1)),
        (5, "A", "CHF", D(2022, 1, 1), D(2022, 12, 31), 5.0, "10-K", "k5", _ts(2023, 3, 1)),  # no rate: dropped
    ])
    out = {r["cik"]: r["value"] for r in to_usd(f, rates).iter_rows(named=True)}
    assert out[1] == pytest.approx(107.0) and out[2] == pytest.approx(10.0) and out[3] == pytest.approx(107.0)
    assert out[4] == 0.21 and 5 not in out


def test_cik_links_fallback_share_classes_and_panel_carry_forward():
    id_map = pl.DataFrame({
        "sec_id": [10, 11, 20], "id_type": ["cik", "cik", "gvkey"], "id_value": ["0000000001", "0000000001", "001234"],
        "valid_from": [D(2000, 1, 1), D(2000, 1, 1), D(2000, 1, 1)], "valid_to": [None, None, D(2022, 3, 2)]})
    company = pl.DataFrame({"gvkey": ["001234"], "cik": ["0000000002"]})
    links = cik_links(id_map, company)
    assert set(links.select("sec_id", "cik").iter_rows()) == {(10, 1), (11, 1), (20, 2)}
    st = pl.DataFrame({"cik": [1, 2], "e": [D(2022, 3, 1), D(2022, 3, 1)], "value": [0.0, 7.0]})
    days = [d for d in SESSIONS if d <= D(2022, 3, 4)]
    p = panel(st, links, days, "f")
    got = {(r["date"], r["sec_id"]): r["f"] for r in p.iter_rows(named=True)}
    assert (D(2022, 2, 28), 10) not in got  # nothing visible yet
    assert got[(D(2022, 3, 4), 10)] == 0.0 and got[(D(2022, 3, 4), 11)] == 0.0  # zero kept, both share classes
    assert got[(D(2022, 3, 2), 20)] == 7.0 and (D(2022, 3, 3), 20) not in got  # gvkey link ended 03-02


def test_state_same_session_latest_acceptance_wins():
    v = pl.DataFrame({"cik": [1, 1], "period_end": [D(2021, 12, 31)] * 2, "a": [D(2022, 3, 1)] * 2,
                      "available_at": [_ts(2022, 3, 1, 14), _ts(2022, 3, 1, 20)], "value": [1.0, 2.0]})
    assert state(v)["value"].to_list() == [2.0]


def test_config_parses_and_has_the_probed_fields():
    cfg = load_config(CONFIG_PATH)
    assert cfg and all(r.freq in ("a", "q") and r.tags for r in cfg.values())
    assert cfg["fn_allocated_share_based_compensation_expense_q"].tags[:2] == (
        "AllocatedShareBasedCompensationExpense", "ShareBasedCompensation")
    assert cfg["fn_oth_income_loss_fx_transaction_and_tax_translation_adj_a"].freq == "a"
    assert set(FACT_COLS) >= {"cik", "concept", "available_at"}


def _raw_facts(rows):
    """rows: (taxonomy, cik, concept, unit, period_start, period_end, value, form, accn, available_at)."""
    return pl.DataFrame(rows, schema={
        "taxonomy": pl.String, "cik": pl.Int64, "concept": pl.String, "unit": pl.String,
        "period_start": pl.Date, "period_end": pl.Date, "value": pl.Float64,
        "form": pl.String, "accn": pl.String, "available_at": pl.Datetime("us", "UTC"),
    }, orient="row")


class _FakeLake:
    """Minimal LakeClient stand-in backed by a local mirror directory."""

    def __init__(self, root: Path):
        self.mirror_root = root
        self.uploads: list[tuple[Path, str]] = []

    def local_path(self, key: str) -> Path:
        return self.mirror_root / key

    def mirror(self, key: str) -> Path:
        return self.local_path(key)

    def put_files(self, pairs: list[tuple[Path, str]]) -> None:
        self.uploads.extend(pairs)


def _setup_fake_lake(root: Path, fact_frames: list[pl.DataFrame]) -> _FakeLake:
    lake = _FakeLake(root)
    for rel in (CALENDAR_KEY, ID_MAP_KEY, FX_KEY):
        lake.local_path(rel).parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"date": SESSIONS}, schema={"date": pl.Date}).write_parquet(lake.local_path(CALENDAR_KEY))
    pl.DataFrame({
        "sec_id": [10, 20],
        "id_type": ["cik", "cik"],
        "id_value": ["0000000001", "0000000002"],
        "valid_from": [D(2000, 1, 1), D(2000, 1, 1)],
        "valid_to": [None, None],
    }, schema={"sec_id": pl.Int64, "id_type": pl.String, "id_value": pl.String,
               "valid_from": pl.Date, "valid_to": pl.Date}).write_parquet(lake.local_path(ID_MAP_KEY))
    pl.DataFrame({
        "pair": ["EURUSD"], "base": ["EUR"], "quote": ["USD"],
        "observation_date": [D(2022, 12, 30)], "rate": [1.07],
    }).write_parquet(lake.local_path(FX_KEY))
    company_dir = lake.local_path(COMPANY_PREFIX)
    company_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"gvkey": pl.Series([], dtype=pl.String), "cik": pl.Series([], dtype=pl.String)}).write_parquet(
        company_dir / "part-0000.parquet"
    )
    facts_dir = lake.local_path(FACTS_PREFIX)
    facts_dir.mkdir(parents=True, exist_ok=True)
    for i, frame in enumerate(fact_frames):
        frame.write_parquet(facts_dir / f"facts-{i:04d}.parquet")
    return lake


def test_stage_facts_partitions_by_concept_into_indexed_subdirs(tmp_path):
    f0 = tmp_path / "src0.parquet"
    f1 = tmp_path / "src1.parquet"
    _raw_facts([
        ("us-gaap", 1, "Revenues", "USD", D(2021, 1, 1), D(2021, 12, 31), 100.0, "10-K", "a1", _ts(2022, 3, 1)),
        ("us-gaap", 1, "Assets", "USD", None, D(2021, 12, 31), 500.0, "10-K", "a1", _ts(2022, 3, 1)),
        ("ifrs-full", 1, "Revenues", "USD", D(2021, 1, 1), D(2021, 12, 31), 999.0, "10-K", "a1", _ts(2022, 3, 1)),
        ("us-gaap", 1, "Revenues", "USD", D(2021, 1, 1), D(2021, 12, 31), 888.0, "8-K", "a2", _ts(2022, 3, 2)),
        ("us-gaap", 1, "Ignored", "USD", D(2021, 1, 1), D(2021, 12, 31), 777.0, "10-K", "a1", _ts(2022, 3, 1)),
    ]).write_parquet(f0)
    _raw_facts([
        ("us-gaap", 2, "Revenues", "USD", D(2021, 1, 1), D(2021, 12, 31), 200.0, "10-Q", "b1", _ts(2022, 3, 2)),
    ]).write_parquet(f1)

    stage_dir = tmp_path / "stage"
    stage_dir.mkdir()
    staged = _stage_facts([f0, f1], {"Revenues", "Assets", "Missing"}, stage_dir)

    assert set(staged) == {"Assets", "Revenues"}
    assert len(staged["Assets"]) == 1
    assert len(staged["Revenues"]) == 2
    # Sorted tags: Assets -> c0000, Missing -> c0001, Revenues -> c0002
    assert [p.relative_to(stage_dir).as_posix() for p in staged["Assets"]] == ["c0000/part-0000.parquet"]
    assert [p.relative_to(stage_dir).as_posix() for p in staged["Revenues"]] == [
        "c0002/part-0000.parquet", "c0002/part-0001.parquet",
    ]
    rev = pl.read_parquet(staged["Revenues"])
    assert rev.columns == FACT_COLS
    assert rev["concept"].unique().to_list() == ["Revenues"]
    assert sorted(rev["value"].to_list()) == [100.0, 200.0]


def test_stage_facts_handles_empty_inputs(tmp_path):
    src = tmp_path / "empty.parquet"
    _raw_facts([
        ("ifrs-full", 1, "Revenues", "USD", D(2021, 1, 1), D(2021, 12, 31), 10.0, "10-K", "a1", _ts(2022, 3, 1)),
    ]).write_parquet(src)
    out = tmp_path / "stage"
    out.mkdir()

    assert _stage_facts([], {"Revenues"}, out) == {}
    assert _stage_facts([src], set(), out) == {}
    assert _stage_facts([src], {"Revenues"}, out) == {}
    assert list(out.iterdir()) == []


def test_build_features_fnd2_shared_tags_parity_and_selective_reads(tmp_path, monkeypatch, caplog):
    part0 = _raw_facts([
        # Shared tag "Rev" used by both annual and quarterly fields
        ("us-gaap", 1, "Rev", "USD", D(2021, 1, 1), D(2021, 12, 31), 100.0, "10-K", "k1", _ts(2022, 3, 1)),
        ("us-gaap", 1, "Rev", "USD", D(2022, 1, 1), D(2022, 3, 31), 25.0, "10-Q", "q1", _ts(2022, 5, 2)),
        # Unrelated concept "Cash" used only by cash_a
        ("us-gaap", 1, "Cash", "USD", None, D(2021, 12, 31), 50.0, "10-K", "k1", _ts(2022, 3, 1)),
    ])
    part1 = _raw_facts([
        ("us-gaap", 2, "RevFallback", "USD", D(2021, 1, 1), D(2021, 12, 31), 200.0, "10-K", "k2", _ts(2022, 3, 1)),
        ("us-gaap", 2, "Rev", "USD", D(2022, 1, 1), D(2022, 3, 31), 60.0, "10-Q", "q2", _ts(2022, 5, 2)),
        ("us-gaap", 2, "Cash", "USD", None, D(2021, 12, 31), 80.0, "10-K", "k2", _ts(2022, 3, 1)),
    ])
    lake = _setup_fake_lake(tmp_path, [part0, part1])

    recipes = {
        "rev_a": Recipe("a", ("Rev", "RevFallback", "Rev")),  # duplicate tag should be deduplicated
        "rev_q": Recipe("q", ("Rev",)),  # shares "Rev" with rev_a
        "cash_a": Recipe("a", ("Cash",)),
        "missing_a": Recipe("a", ("NoSuchTag",)),
    }
    monkeypatch.setattr(features_fnd2, "load_config", lambda path=CONFIG_PATH: recipes)

    # Spy on pl.read_parquet to verify each field reads only its own concept files (and no duplicates)
    real_read_parquet = pl.read_parquet
    staged_reads: list[list[Path]] = []

    def spy_read_parquet(source, *args, **kwargs):
        if isinstance(source, list) and source and all(
            isinstance(p, Path) and p.parent.parent.name.startswith("fnd2_") for p in source
        ):
            staged_reads.append(list(source))
        return real_read_parquet(source, *args, **kwargs)

    monkeypatch.setattr(features_fnd2.pl, "read_parquet", spy_read_parquet)

    with caplog.at_level(logging.WARNING, logger=features_fnd2.__name__):
        written = build_features_fnd2(lake, years=range(2022, 2023))

    assert written == ["rev_a", "rev_q", "cash_a"]
    assert any("missing_a: no facts for NoSuchTag" in r.message for r in caplog.records)

    # Verify selective reads: exactly 3 staged reads (missing_a never touched disk)
    # Sorted unique tags: Cash -> c0000, NoSuchTag -> c0001, Rev -> c0002, RevFallback -> c0003
    assert len(staged_reads) == 3
    read_subdirs = [[p.parent.name for p in paths] for paths in staged_reads]
    assert all(len(paths) == len(set(paths)) for paths in staged_reads)  # deduplicated
    assert read_subdirs[0] == ["c0002", "c0002", "c0003"]  # rev_a: Rev (2 files) + RevFallback (1 file), no Cash
    assert read_subdirs[1] == ["c0002", "c0002"]           # rev_q: Rev only, no Cash or RevFallback
    assert read_subdirs[2] == ["c0000", "c0000"]           # cash_a: Cash only, no Rev or RevFallback

    # Output parity against baseline full-scan filtering across all source files
    all_raw = pl.concat([part0, part1]).filter(pl.col("taxonomy") == "us-gaap").select(FACT_COLS)
    links = cik_links(pl.read_parquet(lake.local_path(ID_MAP_KEY)),
                      pl.DataFrame({"gvkey": pl.Series([], dtype=pl.String), "cik": pl.Series([], dtype=pl.String)}))
    rates = usd_rates(pl.read_parquet(lake.local_path(FX_KEY)))
    days_2022 = [d for d in SESSIONS if d.year == 2022]

    for field in written:
        recipe = recipes[field]
        expected_long = panel(
            field_state(all_raw.filter(pl.col("concept").is_in(list(recipe.tags))), recipe, rates, SESSIONS),
            links, days_2022, field,
        )
        actual_wide = pl.read_parquet(lake.local_path(f"alphalab/features/{field}/year=2022.parquet"))
        actual_long = (
            actual_wide.unpivot(index="date", variable_name="sec_id", value_name=field)
            .with_columns(pl.col("sec_id").cast(pl.Int64))
            .filter(pl.col(field).is_not_null())
            .sort("date", "sec_id")
        )
        assert actual_long.equals(expected_long.sort("date", "sec_id"))


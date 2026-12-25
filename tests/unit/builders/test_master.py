import datetime as dt

import polars as pl
import pytest

from alphalab.build import master as m

D = dt.date


def _perm(*v):
    return pl.Series(v, dtype=pl.Int64)


def test_sec_id_uses_lake_id_when_permno_known():
    lake = pl.DataFrame({"sec_id": [5, 7], "permno": [100, None]}, schema={"sec_id": pl.Int64, "permno": pl.Int64})
    out = m.resolve_sec_ids(lake, _perm(100))
    assert out.to_dicts() == [{"permno": 100, "sec_id": 5, "predecessor": False}]


def test_sec_id_prefers_lake_id_map():
    lake = pl.DataFrame({"sec_id": [5], "permno": [100]})
    idm = pl.DataFrame({"key_type": ["permno", "cusip"], "key": ["150", "x"], "sec_id": [5, 5]})
    out = m.resolve_sec_ids(lake, _perm(100, 150), idm).sort("permno")
    assert out["sec_id"].to_list() == [5, 5]
    assert out["predecessor"].to_list() == [False, True]


def test_sec_id_falls_back_to_permno():
    lake = pl.DataFrame({"sec_id": [5], "permno": [100]})
    out = m.resolve_sec_ids(lake, _perm(100, 200)).sort("permno")
    assert out.select("permno", "sec_id").to_dicts() == [{"permno": 100, "sec_id": 5}, {"permno": 200, "sec_id": 200}]


def test_sec_id_collision_raises():
    # lake-generated sec_id (null permno) equals a CRSP permno of some other security
    lake = pl.DataFrame({"sec_id": [200], "permno": [None]}, schema={"sec_id": pl.Int64, "permno": pl.Int64})
    with pytest.raises(m.MasterBuildError, match="200"):
        m.resolve_sec_ids(lake, _perm(200, 300))


def test_predecessor_permno_maps_to_lake_sec_id():
    # WKEY (CRSP permno 19147) became WQEY (permno 29907); the lake keeps sec_id 19147
    lake = pl.DataFrame({"sec_id": [19147], "permno": [29907]})
    out = m.resolve_sec_ids(lake, _perm(19147, 29907)).sort("permno")
    assert out.to_dicts() == [
        {"permno": 19147, "sec_id": 19147, "predecessor": True},
        {"permno": 29907, "sec_id": 19147, "predecessor": False},
    ]


def _crsp_names():
    return pl.DataFrame(
        {
            "permno": [10, 10],
            "permco": [1, 1],
            "namedt": [D(2018, 1, 1), D(2020, 6, 1)],
            "nameenddt": [D(2020, 5, 31), D(2022, 12, 31)],
            "cusip": ["AAAAAAAA", "BBBBBBBB"],
            "ticker": ["OLD", "NEW"],
            "issuernm": ["Old Co", "New Co"],
            "primaryexch": ["Q", "N"],
            "tradingstatusflg": ["A", "A"],
            "shareclass": [None, None],
            "securitytype": ["EQTY", "EQTY"],
            "securitysubtype": ["COM", "COM"],
            "available_at": [dt.datetime(2026, 12, 1, tzinfo=dt.timezone.utc)] * 2,
        },
        schema_overrides={"permno": pl.Int32, "permco": pl.Int32, "shareclass": pl.String},
    )


def test_boundary_continuity():
    lake = pl.DataFrame(
        {
            "sec_id": [5],
            "valid_from": [D(2021, 1, 4)],
            "valid_to": [None],  # open
            "ticker": ["NEW"],
            "exchange": ["NYSE"],
            "source": ["taq"],
            "available_at": [dt.datetime(2021, 1, 4, 14, 30, tzinfo=dt.timezone.utc)],
        },
        schema_overrides={"valid_to": pl.Date},
    )
    sec_map = pl.DataFrame({"permno": [10], "sec_id": [5]})
    out = m.build_listings(_crsp_names().lazy(), lake.lazy(), sec_map.lazy()).sort("valid_from")
    assert out["sec_id"].unique().to_list() == [5]
    assert out["valid_from"].to_list() == [D(2018, 1, 1), D(2020, 6, 1), D(2021, 1, 4)]
    # inclusive valid_to; each row starts the day after the previous one ends
    assert out["valid_to"].to_list() == [D(2020, 5, 31), D(2021, 1, 3), None]
    m.assert_no_overlap(out)


def test_lake_half_open_valid_to_becomes_inclusive():
    lake = pl.DataFrame(
        {
            "sec_id": [5, 5],
            "valid_from": [D(2021, 1, 4), D(2022, 3, 1)],
            "valid_to": [D(2022, 3, 1), None],
            "ticker": ["A", "B"],
            "exchange": ["NYSE", "NYSE"],
            "source": ["taq", "taq"],
            "available_at": [dt.datetime(2021, 1, 4, tzinfo=dt.timezone.utc)] * 2,
        }
    )
    out = m.build_listings(
        _crsp_names().clear().lazy(), lake.lazy(), pl.DataFrame({"permno": [10], "sec_id": [5]}).lazy()
    ).sort("valid_from")
    assert out["valid_to"].to_list() == [D(2022, 2, 28), None]
    m.assert_no_overlap(out)


def test_assert_no_overlap_raises():
    bad = pl.DataFrame(
        {
            "sec_id": [1, 1],
            "valid_from": [D(2020, 1, 1), D(2020, 6, 1)],
            "valid_to": [D(2020, 6, 1), None],
        }
    )
    with pytest.raises(m.MasterBuildError):
        m.assert_no_overlap(bad)


def test_gics_via_ccm_respects_link_dates():
    hgic = pl.DataFrame(
        {
            "gvkey": ["001", "001", "002"],
            "indtype": ["GICS", "GICS", "SIC"],
            "gsector": ["20", "25", "99"],
            "gind": ["201010", "251010", "990000"],
            "gsubind": ["20101010", "25101010", "99000000"],
            "indfrom": [D(2000, 1, 1), D(2016, 1, 1), D(2000, 1, 1)],
            "indthru": [D(2015, 12, 31), None, None],
        }
    )
    ccm = pl.DataFrame(
        {
            "gvkey": ["001", "001", "001"],
            "linktype": ["LU", "LC", "NU"],
            "linkprim": ["P", "C", "P"],
            "lpermno": [10.0, 10.0, 11.0],
            "linkdt": [D(2010, 1, 1), D(2017, 1, 1), D(2000, 1, 1)],
            "linkenddt": [D(2016, 12, 31), None, None],
        }
    )
    sec_map = pl.DataFrame({"permno": [10, 11], "sec_id": [5, 6]})
    out = m.gics_via_ccm(hgic.lazy(), ccm.lazy(), sec_map.lazy()).sort("date_from")
    assert out.columns == ["sec_id", "date_from", "date_to", "sector", "industry", "subindustry"]
    rows = out.select("sec_id", "date_from", "date_to", "sector", "industry").rows()
    assert rows == [
        (5, D(2010, 1, 1), D(2015, 12, 31), "20", "201010"),
        (5, D(2016, 1, 1), D(2016, 12, 31), "25", "251010"),
        (5, D(2017, 1, 1), None, "25", "251010"),
    ]  # NU link and non-GICS rows excluded; nothing before linkdt


def test_taq_symbol_format():
    taq = pl.DataFrame(
        {
            "date": [D(2020, 1, 2), D(2020, 1, 3), D(2020, 1, 6), D(2020, 1, 2), D(2020, 1, 8)],
            "sym_root": ["BRK", "BRK", "BRK", "AAPL", "AAPL"],
            "sym_suffix": ["B", "B", "B", None, None],
            "permno": [10, 10, 10, 20, 20],
        }
    )
    out = m.taq_ranges(taq.lazy()).sort("id_value", "valid_from").collect()
    assert out["id_value"].to_list() == ["AAPL", "AAPL", "BRK B"]
    # 01-06 follows 01-03 in the table's own trading days (weekend gap) -> one range;
    # AAPL 01-08 comes after 01-03/01-06 trading days were skipped -> separate range
    assert out["valid_from"].to_list() == [D(2020, 1, 2), D(2020, 1, 8), D(2020, 1, 2)]
    assert out["valid_to"].to_list() == [D(2020, 1, 2), D(2020, 1, 8), D(2020, 1, 6)]


def test_collapse_ranges_merges_touching_and_open():
    df = pl.DataFrame(
        {
            "sec_id": [1, 1, 1, 2],
            "id_value": ["X", "X", "X", "X"],
            "valid_from": [D(2020, 1, 1), D(2020, 3, 1), D(2021, 1, 1), D(2020, 1, 1)],
            "valid_to": [D(2020, 2, 29), D(2020, 12, 31), None, D(2020, 5, 1)],
        }
    )
    out = m.collapse_ranges(df.lazy(), ["sec_id", "id_value"]).sort("sec_id").collect()
    assert out.rows() == [(1, "X", D(2020, 1, 1), None), (2, "X", D(2020, 1, 1), D(2020, 5, 1))]


def test_cli_registers_build_master():
    from alphalab import cli

    assert cli.SUBCOMMANDS["build"]["master"][1] is cli._cmd_build_master


def _lake_listing(sec_id, ticker, valid_from, valid_to=None):
    return pl.DataFrame(
        {
            "sec_id": [sec_id],
            "valid_from": [valid_from],
            "valid_to": [valid_to],
            "ticker": [ticker],
            "exchange": ["NYSE"],
            "source": ["taq"],
            "available_at": [dt.datetime(2021, 1, 4, tzinfo=dt.timezone.utc)],
        },
        schema_overrides={"valid_to": pl.Date},
    )


def test_non_trading_period_is_not_a_listing():
    names = pl.concat(
        [
            _crsp_names().with_columns(tradingstatusflg=pl.lit("A")).head(1),
            _crsp_names()
            .head(1)
            .with_columns(
                namedt=pl.lit(D(2020, 6, 1)), nameenddt=pl.lit(D(2022, 10, 13)),
                ticker=pl.lit(None, dtype=pl.String), primaryexch=pl.lit("X"), tradingstatusflg=pl.lit("X"),
            ),
        ]
    )
    sec_map = pl.DataFrame({"permno": [10], "sec_id": [5]})
    out = m.build_listings(names.lazy(), _lake_listing(5, "NEW", D(2022, 10, 14)).lazy(), sec_map.lazy())
    assert "OTHER" not in out["exchange"].to_list()
    assert out["valid_from"].to_list() == [D(2018, 1, 1), D(2022, 10, 14)]
    assert out["valid_to"].to_list() == [D(2020, 5, 31), None]  # gap while CRSP says not trading
    # cusip history still covers the OTC period
    cus = m.cusip8_parts(names.lazy(), sec_map.lazy(), _lake_sec_empty())[0].collect()
    assert D(2022, 10, 13) in cus["valid_to"].to_list()


def test_dual_class_ticker_uses_lake_spelling_across_handoff():
    names = _crsp_names().head(1).with_columns(
        ticker=pl.lit("BRK"), namedt=pl.lit(D(2018, 1, 1)), nameenddt=pl.lit(D(2022, 12, 31))
    )
    taq = pl.DataFrame(
        {
            "date": [D(2019, 1, 2), D(2020, 12, 30)],
            "sym_root": ["BRK", "BRK"],
            "sym_suffix": ["B", "B"],
            "permno": [10, 10],
            "ticker": ["BRK", "BRK"],
        }
    )
    sec_map = pl.DataFrame({"permno": [10], "sec_id": [5]})
    out = m.build_listings(
        names.lazy(), _lake_listing(5, "BRK B", D(2021, 1, 4)).lazy(), sec_map.lazy(), m.taq_spellings(taq.lazy())
    ).sort("valid_from")
    assert out["ticker"].to_list() == ["BRK B", "BRK B"]
    # a permno without a TAQ row keeps the CRSP ticker
    out2 = m.build_listings(names.lazy(), _lake_listing(6, "X", D(2021, 1, 4)).lazy(), sec_map.lazy(), m.taq_spellings(taq.clear().lazy()))
    assert out2.sort("valid_from")["ticker"].to_list()[0] == "BRK"


def _lake_sec_empty():
    return pl.DataFrame(
        {"sec_id": [], "permno": [], "cusip8": [], "security_type": [], "first_trading_date": [], "last_trading_date": [], "is_active": []},
        schema={"sec_id": pl.Int64, "permno": pl.Int64, "cusip8": pl.String, "security_type": pl.String,
                "first_trading_date": pl.Date, "last_trading_date": pl.Date, "is_active": pl.Boolean},
    )


def _cusip_id_map(crsp_end, lake_first, lake_last=None):
    names = _crsp_names().head(1).with_columns(
        cusip=pl.lit("45950610"), namedt=pl.lit(D(2018, 1, 1)), nameenddt=pl.lit(crsp_end)
    )
    lake = pl.DataFrame(
        {
            "sec_id": [1001638],
            "permno": [None],
            "cusip8": ["45950610"],
            "security_type": ["common_stock"],
            "first_trading_date": [lake_first],
            "last_trading_date": [lake_last],
            "is_active": [lake_last is None],
        },
        schema={"sec_id": pl.Int64, "permno": pl.Int64, "cusip8": pl.String, "security_type": pl.String,
                "first_trading_date": pl.Date, "last_trading_date": pl.Date, "is_active": pl.Boolean},
    )
    sec_map = pl.DataFrame({"permno": [10], "sec_id": [40272]})
    crsp, lk = m.cusip8_parts(names.lazy(), sec_map.lazy(), lake)
    return pl.concat(
        [m._typed(crsp, "cusip8", "crsp").collect(), m._typed(lk, "cusip8", "lake").collect()]
    )


def test_cusip8_pit_no_two_sec_ids_on_same_date():
    idm = _cusip_id_map(D(2022, 5, 31), D(2022, 6, 15))
    m.assert_unique_per_date(idm, "cusip8")
    crsp = idm.filter(pl.col("sec_id") == 40272)
    assert crsp["valid_to"].to_list() == [D(2022, 5, 31)]  # valid past 2021, not cut at the handoff
    assert idm.filter(pl.col("sec_id") == 1001638)["valid_from"].to_list() == [D(2022, 6, 15)]  # not backdated
    # a lake-only line overlapping a CRSP security on the same dates is dropped: CRSP wins
    clash = _cusip_id_map(D(2023, 1, 31), D(2022, 6, 15))
    assert clash["sec_id"].to_list() == [40272]
    m.assert_unique_per_date(clash, "cusip8")


def test_assert_unique_per_date_raises_on_overlap():
    bad = pl.DataFrame(
        {"sec_id": [1, 2], "id_type": ["cusip8"] * 2, "id_value": ["X", "X"],
         "valid_from": [D(2020, 1, 1), D(2020, 6, 1)], "valid_to": [None, None]},
        schema_overrides={"valid_to": pl.Date},
    )
    with pytest.raises(m.MasterBuildError):
        m.assert_unique_per_date(bad, "cusip8")


def test_available_at_is_midnight_new_york_in_utc():
    out = pl.DataFrame({"d": [D(2021, 1, 4), D(2021, 7, 1)]}).select(m.avail_at("d"))
    assert out["available_at"].to_list() == [
        dt.datetime(2021, 1, 4, 5, 0, tzinfo=dt.timezone.utc),
        dt.datetime(2021, 7, 1, 4, 0, tzinfo=dt.timezone.utc),
    ]


def test_when_issued_lake_security_gets_no_cusip8():
    lake = _lake_sec_empty().vstack(
        pl.DataFrame(
            {"sec_id": [1001], "permno": [None], "cusip8": ["45950610"], "security_type": ["when_issued"],
             "first_trading_date": [D(2022, 1, 3)], "last_trading_date": [D(2022, 1, 5)], "is_active": [False]},
            schema=_lake_sec_empty().schema,
        )
    )
    _, lk = m.cusip8_parts(_crsp_names().lazy(), pl.DataFrame({"permno": [10], "sec_id": [5]}).lazy(), lake)
    assert lk.collect().height == 0


def test_dual_class_ticker_without_taq_row_uses_lake_spelling():
    names = _crsp_names().head(1).with_columns(ticker=pl.lit("PTVCB"), nameenddt=pl.lit(D(2022, 12, 31)))
    empty_taq = pl.DataFrame(
        schema={"date": pl.Date, "sym_root": pl.String, "sym_suffix": pl.String, "permno": pl.Int64, "ticker": pl.String}
    )
    out = m.build_listings(
        names.lazy(), _lake_listing(5, "PTVC B", D(2021, 1, 4)).lazy(),
        pl.DataFrame({"permno": [10], "sec_id": [5]}).lazy(), m.taq_spellings(empty_taq.lazy()),
    )
    assert out.sort("valid_from")["ticker"].to_list() == ["PTVC B", "PTVC B"]


def _spell_rows(ticker, start=D(2018, 1, 1), end=D(2020, 12, 31)):
    return pl.DataFrame(
        {"permno": [10], "ticker": [ticker], "valid_from": [start], "valid_to": [end]}, schema_overrides={"permno": pl.Int64}
    )


def _taq(*rows):
    # rows: (ticker, root, suffix, first, last)
    return pl.DataFrame(
        {
            "permno": [10] * len(rows),
            "ticker": [r[0] for r in rows],
            "sym_root": [r[1] for r in rows],
            "sym_suffix": [r[2] for r in rows],
            "date": [r[4] for r in rows],
        },
        schema_overrides={"permno": pl.Int64},
    )


def _pick(ticker, taq_rows, **kw):
    sp = m.taq_spellings(
        pl.concat(
            [
                _taq(*taq_rows),
                _taq(*[(r[0], r[1], r[2], r[3], r[3]) for r in taq_rows]),  # also a first_seen date
            ]
        ).lazy()
    )
    return m.pick_spellings(_spell_rows(ticker, **kw).lazy(), sp).collect()["symbol"][0]


def test_spelling_prefers_class_letter_over_preferred_and_is_deterministic():
    late = D(2020, 12, 30)
    rows = [("XX", "XX", "PRA", D(2019, 1, 2), late), ("XX", "XX", "A", D(2019, 1, 2), late)]
    for order in (rows, rows[::-1]):
        assert _pick("XX", order) == "XX A"
    # common vs preferred: the spelling equal to the CRSP ticker wins, preferred suffix never used
    rows = [("SI", "SI", "PRA", D(2019, 1, 2), late), ("SI", "SI", None, D(2019, 1, 2), late)]
    assert _pick("SI", rows) == "SI"
    assert _pick("SI", rows[:1]) is None  # preferred / when-issued only: keep the CRSP ticker


def test_spelling_seen_only_outside_row_dates_is_ignored():
    # TAQ showed "UA C" only until 2016; the CRSP row covers 2018-2020
    assert _pick("UA", [("UA", "UA", "C", D(2014, 1, 2), D(2016, 12, 6))]) is None
    # first seen after the row ended (lookahead)
    assert _pick("SI", [("SI", "SI", "A", D(2021, 8, 6), D(2021, 9, 1))], start=D(2019, 11, 7)) is None
    # seen inside the row but not near its end
    assert _pick("UA", [("UA", "UA", "C", D(2018, 2, 1), D(2019, 6, 1))]) is None


def test_listing_available_at_is_effective_date_for_crsp_rows_only():
    lake = _lake_listing(5, "NEW", D(2021, 1, 4))
    out = m.build_listings(_crsp_names().lazy(), lake.lazy(), pl.DataFrame({"permno": [10], "sec_id": [5]}).lazy()).sort("valid_from")
    assert out["available_at"].to_list()[:2] == [
        dt.datetime(2018, 1, 1, 5, 0, tzinfo=dt.timezone.utc),
        dt.datetime(2020, 6, 1, 4, 0, tzinfo=dt.timezone.utc),
    ]
    assert out["available_at"].to_list()[2] == dt.datetime(2021, 1, 4, tzinfo=dt.timezone.utc)  # lake's own


def _permno_sec(cusip8, active, last=None, first=D(2010, 1, 4)):
    return pl.DataFrame(
        {"sec_id": [40272], "permno": [10], "cusip8": [cusip8], "security_type": ["common_stock"],
         "first_trading_date": [first], "last_trading_date": [last], "is_active": [active]},
        schema=_lake_sec_empty().schema,
    )


def _permno_cusip_map(lake):
    names = _crsp_names().head(1).with_columns(
        cusip=pl.lit("90137F70"), namedt=pl.lit(D(2018, 1, 1)), nameenddt=pl.lit(D(2026, 10, 30))
    )
    crsp, lk = m.cusip8_parts(names.lazy(), pl.DataFrame({"permno": [10], "sec_id": [40272]}).lazy(), lake)
    return pl.concat([m._typed(crsp, "cusip8", "crsp").collect(), m._typed(lk, "cusip8", "lake").collect()]).sort("valid_from")


def test_cusip8_continues_after_crsp_end_for_active_permno_security():
    idm = _permno_cusip_map(_permno_sec("90137F80", True))  # newer lake cusip than CRSP's last
    assert idm["id_value"].to_list() == ["90137F70", "90137F80"]
    assert idm["valid_to"].to_list() == [D(2026, 10, 30), None]
    assert idm["valid_from"].to_list()[1] == D(2026, 10, 31)
    m.assert_unique_per_date(idm, "cusip8")


def test_cusip8_inactive_permno_security_ends_at_last_trading_date():
    idm = _permno_cusip_map(_permno_sec("90137F70", False, last=D(2026, 11, 20)))
    assert idm["valid_to"].to_list() == [D(2026, 10, 30), D(2026, 11, 20)]
    # last trading date inside CRSP's range: nothing to add
    assert _permno_cusip_map(_permno_sec("90137F70", False, last=D(2026, 10, 1))).height == 1


@pytest.mark.parametrize("start_offset", [-1, 0, 1])
def test_lake_only_cusip_cannot_backdate_or_share_crsp_cusip(start_offset):
    boundary = D(2022, 5, 31)
    lake_first = boundary + dt.timedelta(days=start_offset)
    idm = _cusip_id_map(boundary, lake_first)
    m.assert_unique_per_date(idm, "cusip8")
    lake = idm.filter(pl.col("source") == "lake")
    assert lake["valid_from"].to_list() == ([lake_first] if start_offset > 0 else [])


@pytest.mark.parametrize("end_offset", [-1, 0, 1, 2, None])
def test_cusip_continuation_is_only_visible_within_inclusive_dates(end_offset):
    boundary = D(2026, 10, 30)
    last = None if end_offset is None else boundary + dt.timedelta(days=end_offset)
    idm = _permno_cusip_map(_permno_sec("90137F80", end_offset is None, last))
    m.assert_unique_per_date(idm, "cusip8")
    for offset in range(-2, 4):
        day = boundary + dt.timedelta(days=offset)
        current = idm.filter(
            (pl.col("valid_from") <= day) & (pl.col("valid_to").is_null() | (pl.col("valid_to") >= day))
        )
        if offset <= 0:
            assert current["id_value"].to_list() == ["90137F70"]
        elif end_offset is None or offset <= end_offset:
            assert current["id_value"].to_list() == ["90137F80"]
            assert current["available_at"].to_list() == [dt.datetime(2026, 10, 31, 4, tzinfo=dt.timezone.utc)]
        else:
            assert current.is_empty()


def test_future_spelling_cannot_replace_earlier_crsp_ticker_form():
    first, last = D(2020, 11, 30), D(2020, 12, 31)
    in_range = ("UA", "UA", "C", first, last)
    future = ("UA", "UA", "", D(2021, 1, 4), D(2021, 12, 31))
    assert _pick("UA", [future], start=first, end=last) is None
    assert _pick("UA", [future, in_range], start=first, end=last) == "UA C"


def test_predecessor_permno_range_is_bounded_in_emitted_id_map():
    successor_start = D(2023, 1, 1)
    names = _crsp_names().with_columns(namedt=pl.Series([D(2008, 1, 1), D(2020, 6, 1)]))
    lake = _permno_sec("90137F80", True, first=successor_start).with_columns(
        permno=pl.lit(20, dtype=pl.Int64), cik=pl.lit(None, dtype=pl.String), composite_figi=pl.lit(None, dtype=pl.String),
    )
    links = pl.DataFrame({"key_type": ["permno"], "key": ["10"], "sec_id": [40272]})
    resolved = m.resolve_sec_ids(lake, _perm(20, 10, 10), links)
    assert resolved.rows() == [(10, 40272, True), (20, 40272, False)]
    securities = lake.select("sec_id", "permno", pl.lit(1, dtype=pl.Int64).alias("permco"),
                             pl.col("first_trading_date").alias("first_date"))
    sec_map = resolved.select("permno", "sec_id")
    listings = m.build_listings(names.lazy(), _lake_listing(40272, "NEW", successor_start).lazy(), sec_map.lazy())
    ccm = pl.LazyFrame(schema={"linktype": pl.String, "linkprim": pl.String, "lpermno": pl.Int64,
                               "gvkey": pl.String, "linkdt": pl.Date, "linkenddt": pl.Date})
    other_links = {"permno": pl.Int64, "sdate": pl.Date, "edate": pl.Date}
    ibes = pl.LazyFrame(schema={**other_links, "score": pl.Int64, "ticker": pl.String})
    optionm = pl.LazyFrame(schema={**other_links, "secid": pl.Int64})
    taq = pl.LazyFrame(schema={"permno": pl.Int64, "date": pl.Date, "sym_root": pl.String, "sym_suffix": pl.String})
    idm = m.build_id_map(securities, listings, names.lazy(), lake, ccm, ibes, optionm, taq,
                         sec_map, resolved.filter(pl.col("predecessor")))
    assert idm.filter(pl.col("id_type") == "permno").select("sec_id", "id_value", "valid_from", "valid_to", "source").rows() == [
        (40272, "10", m.HISTORY_START, D(2022, 12, 31), "crsp_ciz+lake_predecessor"),
        (40272, "20", successor_start, None, "master:securities"),
    ]


def test_build_master_uploads_via_put_files_with_valid_etags(tmp_path, monkeypatch):
    import hashlib
    import threading
    from unittest.mock import MagicMock

    from alphalab.lake.client import LakeClient, mirror_etag

    s3 = MagicMock()
    uploaded: dict[str, bytes] = {}
    lock = threading.Lock()

    def put_object(*, Bucket, Key, Body):
        data = Body.read() if hasattr(Body, "read") else Body
        etag = hashlib.md5(data).hexdigest()
        with lock:
            uploaded[Key] = data
        return {"ETag": f'"{etag}"'}

    s3.put_object.side_effect = put_object
    s3.get_paginator.return_value.paginate.return_value = [{"Contents": []}]
    monkeypatch.setattr("alphalab.lake.client.boto3.Session", MagicMock(return_value=MagicMock(client=MagicMock(return_value=s3))))

    client = LakeClient(bucket="b", profile="p", endpoint="http://e", mirror_root=tmp_path)
    monkeypatch.setattr(client, "put_file", lambda *a, **kw: pytest.fail("build_master must use put_files"))
    batches: list[list[str]] = []
    real_put_files = client.put_files

    def spy_put_files(items, max_workers=None):
        pairs = list(items)
        batches.append([key for _, key in pairs])
        return real_put_files(pairs, max_workers=max_workers)

    monkeypatch.setattr(client, "put_files", spy_put_files)

    lake_sec = pl.DataFrame(
        {
            "sec_id": [5],
            "permno": [10],
            "permco": [1],
            "name": ["New Co"],
            "security_type": ["common_stock"],
            "first_trading_date": [D(2021, 1, 4)],
            "last_trading_date": [None],
            "is_active": [True],
            "cusip8": ["BBBBBBBB"],
            "cik": [None],
            "composite_figi": [None],
            "sources": ["taq"],
            "available_at": [dt.datetime(2021, 1, 4, tzinfo=dt.timezone.utc)],
        },
        schema_overrides={
            "sec_id": pl.Int64, "permno": pl.Int64, "permco": pl.Int64,
            "last_trading_date": pl.Date, "cik": pl.String, "composite_figi": pl.String,
        },
    )
    lake_id_map = pl.DataFrame(
        {"key_type": ["permno"], "key": ["10"], "sec_id": [5]},
        schema={"key_type": pl.String, "key": pl.String, "sec_id": pl.Int64},
    )
    ccm = pl.DataFrame(
        {
            "gvkey": ["001"], "linktype": ["LU"], "linkprim": ["P"],
            "lpermno": [10.0], "linkdt": [D(2018, 1, 1)], "linkenddt": [None],
        },
        schema_overrides={"linkenddt": pl.Date},
    )
    hgic = pl.DataFrame(
        {
            "gvkey": ["001"], "indtype": ["GICS"], "gsector": ["20"],
            "gind": ["201010"], "gsubind": ["20101010"],
            "indfrom": [D(2018, 1, 1)], "indthru": [None],
        },
        schema_overrides={"indthru": pl.Date},
    )
    other_links = {"permno": pl.Int64, "sdate": pl.Date, "edate": pl.Date}
    ibes = pl.DataFrame(schema={**other_links, "score": pl.Int64, "ticker": pl.String})
    optionm = pl.DataFrame(schema={**other_links, "secid": pl.Int64})
    taq = pl.DataFrame(
        schema={"permno": pl.Int64, "date": pl.Date, "sym_root": pl.String, "sym_suffix": pl.String, "ticker": pl.String}
    )
    dsf_v2 = pl.DataFrame({"dlycaldt": [D(2020, 1, 2), D(2021, 1, 4)]})

    for key, df in (
        (m.RAW_KEYS["lake_securities"], lake_sec),
        (m.RAW_KEYS["lake_listings"], _lake_listing(5, "NEW", D(2021, 1, 4))),
        (m.RAW_KEYS["lake_id_map"], lake_id_map),
    ):
        p = client.local_path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(p)

    for key, df in (
        (m.RAW_KEYS["stocknames"], _crsp_names()),
        (m.RAW_KEYS["dsf_v2"], dsf_v2),
        (m.RAW_KEYS["ccm"], ccm),
        (m.RAW_KEYS["hgic"], hgic),
        (m.RAW_KEYS["ibcrsphist"], ibes),
        (m.RAW_KEYS["opcrsphist"], optionm),
        (m.RAW_KEYS["taqmclink"], taq),
    ):
        d = client.local_path(key.rstrip("/"))
        d.mkdir(parents=True, exist_ok=True)
        df.write_parquet(d / "part-0.parquet")

    paths = m.build_master(client)
    assert set(paths) == {"securities", "listings", "id_map", "classification", "calendar"}
    assert len(batches) == 1
    expected_keys = {
        f"{m.UPLOAD_PREFIX}{name}.{suf}"
        for name in ("securities", "listings", "id_map", "classification", "calendar")
        for suf in ("parquet", "meta.json")
    }
    assert set(uploaded) == expected_keys
    s3.head_object.assert_not_called()
    for key, payload in uploaded.items():
        local = client.local_path(key)
        assert local.read_bytes() == payload
        assert mirror_etag(local) == hashlib.md5(payload).hexdigest()

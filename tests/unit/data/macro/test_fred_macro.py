"""Unit tests for FRED macro & liquidity regime PIT collector and feature builder."""

from __future__ import annotations

import datetime as dt
from unittest.mock import Mock

import polars as pl
import pytest

from alphalab.data.macro import (
    FRED_SERIES_BY_FIELD,
    FRED_SERIES_SPECS,
    MACRO_FIELDS,
    FredMacroClient,
    build_macro_table,
    build_macro_wide_features,
    parse_fred_csv,
)


class TestParseFredCsv:
    def test_parses_observation_date_and_legacy_date_headers_and_skips_dots(self):
        csv_new = "observation_date,BAMLH0A0HYM2\n2024-01-02,3.50\n2024-01-03,.\n2024-01-04,3.62\n"
        df_new = parse_fred_csv(csv_new, "BAMLH0A0HYM2", "fred_hy_oas", pit_lag_days=1)
        assert len(df_new) == 2
        assert df_new["observation_date"].to_list() == [dt.date(2024, 1, 2), dt.date(2024, 1, 4)]
        # Explicit +1d PIT lag
        assert df_new["as_of_date"].to_list() == [dt.date(2024, 1, 3), dt.date(2024, 1, 5)]
        assert df_new["value"].to_list() == [3.5, 3.62]

        csv_old = "DATE,WALCL\n2024-01-03,7680000\n"
        df_old = parse_fred_csv(csv_old, "WALCL", "fred_walcl", pit_lag_days=2)
        assert df_old["as_of_date"].to_list() == [dt.date(2024, 1, 5)]

    def test_rejects_negative_pit_lag_and_bad_header(self):
        with pytest.raises(ValueError, match="pit_lag_days"):
            parse_fred_csv("observation_date,DFF\n2024-01-02,5.33\n", "DFF", "fred_dff", pit_lag_days=-1)
        with pytest.raises(ValueError, match="Unexpected FRED CSV header"):
            parse_fred_csv("foo,bar\n1,2\n", "DFF", "fred_dff", pit_lag_days=1)


class TestFredSpecsAndClient:
    def test_series_specs_enforce_expected_pit_lags(self):
        assert len(FRED_SERIES_SPECS) == 11
        assert len(MACRO_FIELDS) == 12
        # Daily market/policy/RRP series have +1d lag
        for f in ("fred_hy_oas", "fred_ig_oas", "fred_t10y2y", "fred_t10y3m", "fred_dff", "fred_t10yie", "fred_dtwexbgs", "fred_rrp"):
            assert FRED_SERIES_BY_FIELD[f].pit_lag_days == 1
        # Weekly Fed H.4.1 and NFCI series have +2d lag
        for f in ("fred_walcl", "fred_tga", "fred_nfci"):
            assert FRED_SERIES_BY_FIELD[f].pit_lag_days == 2

    def test_client_fetches_passes_cosd_and_caches(self, tmp_path):
        mock_session = Mock()
        resp = Mock(status_code=200, text="observation_date,DFF\n2024-01-02,5.33\n")
        resp.raise_for_status = Mock()
        mock_session.get.return_value = resp
        limiter = Mock()

        client = FredMacroClient(cache_dir=tmp_path, rate_limiter=limiter, session=mock_session)
        spec = FRED_SERIES_BY_FIELD["fred_dff"]

        df1 = client.fetch_series(spec, start_date="2024-01-01", end_date="2024-01-10")
        assert len(df1) == 1
        assert mock_session.get.call_count == 1
        params = mock_session.get.call_args.kwargs["params"]
        assert params == {"id": "DFF", "cosd": "2024-01-01", "coed": "2024-01-10"}

        # Second call uses cache -> zero additional HTTP calls
        df2 = client.fetch_series(spec, start_date="2024-01-01", end_date="2024-01-10")
        assert df2.equals(df1)
        assert mock_session.get.call_count == 1


class TestBuildMacroTableAndWide:
    def test_strict_pit_lags_net_usd_liq_units_and_causality(self):
        # Tue Jan 2 .. Mon Jan 8, 2024
        days = [
            dt.date(2024, 1, 2),  # Tue (idx 0)
            dt.date(2024, 1, 3),  # Wed (idx 1)
            dt.date(2024, 1, 4),  # Thu (idx 2)
            dt.date(2024, 1, 5),  # Fri (idx 3)
            dt.date(2024, 1, 8),  # Mon (idx 4)
        ]
        # Daily HY OAS observed Tue Jan 2 (+1d -> Wed Jan 3) and Thu Jan 4 (+1d -> Fri Jan 5)
        hy = parse_fred_csv(
            "observation_date,BAMLH0A0HYM2\n2024-01-02,3.40\n2024-01-03,.\n2024-01-04,3.55\n",
            "BAMLH0A0HYM2",
            "fred_hy_oas",
            pit_lag_days=1,
        )
        # Daily RRP (Billions USD) observed Tue Jan 2 (+1d -> Wed Jan 3) and Thu Jan 4 (+1d -> Fri Jan 5)
        rrp = parse_fred_csv(
            "observation_date,RRPONTSYD\n2024-01-02,700.0\n2024-01-04,650.0\n",
            "RRPONTSYD",
            "fred_rrp",
            pit_lag_days=1,
        )
        # Weekly Fed H.4.1 WALCL & WTREGEN (Millions USD) observed Wed Jan 3 -> +2d -> Fri Jan 5!
        walcl = parse_fred_csv(
            "observation_date,WALCL\n2024-01-03,7500000\n",
            "WALCL",
            "fred_walcl",
            pit_lag_days=2,
        )
        tga = parse_fred_csv(
            "observation_date,WTREGEN\n2024-01-03,750000\n",
            "WTREGEN",
            "fred_tga",
            pit_lag_days=2,
        )

        long_df = pl.concat([hy, rrp, walcl, tga], how="vertical")
        table = build_macro_table(long_df, trading_days=days)
        assert table.columns == ["Date", *MACRO_FIELDS]

        # Daily HY OAS: None on Tue Jan 2; 3.40 on Wed Jan 3 & Thu Jan 4 (dot on Jan 3 didn't erase!); 3.55 on Fri Jan 5 & Mon Jan 8
        assert table["fred_hy_oas"].to_list() == [None, 3.4, 3.4, 3.55, 3.55]

        # Weekly WALCL/TGA: None on Tue, Wed, Thu (even though observation_date is Wed Jan 3!); visible Fri Jan 5!
        assert table["fred_walcl"].to_list() == [None, None, None, 7_500_000.0, 7_500_000.0]
        assert table["fred_tga"].to_list() == [None, None, None, 750_000.0, 750_000.0]

        # Net USD Liquidity in Billions USD = (7500000 - 750000)/1000 - 650 = 6100.0 on Fri Jan 5!
        # Must remain None on Tue/Wed/Thu until WALCL & TGA become available on Friday!
        assert table["fred_net_usd_liq"].to_list() == [None, None, None, 6100.0, 6100.0]

        # Future shock invariance: adding a huge observation on Fri Jan 5 (+1d -> Sat Jan 6 -> Mon Jan 8)
        # MUST NOT change Fri Jan 5 or earlier!
        rrp_shock = parse_fred_csv(
            "observation_date,RRPONTSYD\n2024-01-02,700.0\n2024-01-04,650.0\n2024-01-05,9999.0\n",
            "RRPONTSYD",
            "fred_rrp",
            pit_lag_days=1,
        )
        table_shock = build_macro_table(pl.concat([hy, rrp_shock, walcl, tga], how="vertical"), trading_days=days)
        assert table_shock["fred_net_usd_liq"].to_list()[:4] == table["fred_net_usd_liq"].to_list()[:4]
        assert table_shock["fred_net_usd_liq"][4] == pytest.approx((7_500_000.0 - 750_000.0) / 1000.0 - 9999.0)

        # Broadcast to wide Date x security_id matrices
        wide = build_macro_wide_features(table, security_ids=["NVDA", "AAPL"])
        assert set(wide.keys()) == set(MACRO_FIELDS)
        assert wide["fred_net_usd_liq"].columns == ["Date", "AAPL", "NVDA"]
        assert wide["fred_net_usd_liq"]["AAPL"].to_list() == wide["fred_net_usd_liq"]["NVDA"].to_list()
        assert wide["fred_net_usd_liq"]["AAPL"][3] == pytest.approx(6100.0)

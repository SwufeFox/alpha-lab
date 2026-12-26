"""Unit tests for FINRA RegSHO daily short sale volume collector and PIT feature builder."""

from __future__ import annotations

import datetime as dt
from unittest.mock import Mock

import polars as pl
import pytest

from alphalab.data.short_volume import (
    SHORT_VOLUME_FIELDS,
    FinraShortVolumeClient,
    build_short_volume_features,
    parse_cnms_text,
)

SAMPLE_CNMS_TEXT = (
    "Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\r\n"
    "20261224|AAPL|73441.922870|654|150000.500000|B,Q,N\r\n"
    "20261224|MSFT|100000|1000|250000|B,Q,N\r\n"
    "20261224|MSFT|25000|500|50000|Q\r\n"
    "20261224|ZERO|0|0|0|Q\r\n"
    "20261224|BAD|-5|0|100|Q\r\n"
    "20261224|NAN|nan|0|100|Q\r\n"
    "12507\r\n"
)


class TestParseCnmsText:
    def test_parses_fractional_shares_skips_footer_and_aggregates_duplicates(self):
        df = parse_cnms_text(SAMPLE_CNMS_TEXT)
        assert df.columns == ["date", "symbol", "short_vol", "short_exempt_vol", "total_vol", "market"]
        assert df.schema["date"] == pl.Date
        assert df.schema["short_vol"] == pl.Float64

        # BAD and NAN skipped; footer 12507 skipped; MSFT duplicates aggregated
        assert df["symbol"].to_list() == ["AAPL", "MSFT", "ZERO"]

        aapl = df.filter(pl.col("symbol") == "AAPL").row(0, named=True)
        assert aapl["date"] == dt.date(2026, 12, 24)
        assert aapl["short_vol"] == pytest.approx(73441.92287)
        assert aapl["short_exempt_vol"] == pytest.approx(654.0)
        assert aapl["total_vol"] == pytest.approx(150000.5)

        msft = df.filter(pl.col("symbol") == "MSFT").row(0, named=True)
        assert msft["short_vol"] == pytest.approx(125000.0)
        assert msft["short_exempt_vol"] == pytest.approx(1500.0)
        assert msft["total_vol"] == pytest.approx(300000.0)

    def test_symbol_filter_case_insensitive(self):
        df = parse_cnms_text(SAMPLE_CNMS_TEXT, symbols=["aapl"])
        assert df["symbol"].to_list() == ["AAPL"]

    def test_empty_or_header_only_returns_canonical_empty_df(self):
        df = parse_cnms_text("Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\n0\n")
        assert len(df) == 0
        assert df.columns == ["date", "symbol", "short_vol", "short_exempt_vol", "total_vol", "market"]


class TestFinraShortVolumeClient:
    def test_skips_weekends_handles_404_and_caches_200(self, tmp_path):
        mock_session = Mock()
        resp_200 = Mock(status_code=200, text=SAMPLE_CNMS_TEXT)
        resp_200.raise_for_status = Mock()
        resp_404 = Mock(status_code=404, text="Not Found")

        def fake_get(url, timeout):
            if "20261224" in url:
                return resp_200
            return resp_404

        mock_session.get.side_effect = fake_get
        limiter = Mock()

        client = FinraShortVolumeClient(
            cache_dir=tmp_path,
            rate_limiter=limiter,
            session=mock_session,
        )

        # Saturday -> skipped without HTTP request
        assert client.fetch_day_raw(dt.date(2026, 12, 26)) is None
        assert mock_session.get.call_count == 0

        # Holiday (Christmas Friday 2026-12-25) -> 404 returns empty cleanly
        df_holiday = client.fetch_day(dt.date(2026, 12, 25))
        assert len(df_holiday) == 0
        assert mock_session.get.call_count == 1

        # Valid trading day -> fetched, parsed, cached on disk
        df1 = client.fetch_day(dt.date(2026, 12, 24), symbols=["AAPL"])
        assert len(df1) == 1
        assert mock_session.get.call_count == 2
        assert (tmp_path / "CNMSshvol20261224.txt").is_file()

        # Second call hits disk cache -> zero additional HTTP or rate-limiter calls
        calls_before = mock_session.get.call_count
        limiter_before = limiter.acquire.call_count
        df2 = client.fetch_day(dt.date(2026, 12, 24), symbols=["AAPL"])
        assert len(df2) == 1
        assert mock_session.get.call_count == calls_before
        assert limiter.acquire.call_count == limiter_before


class TestBuildShortVolumeFeatures:
    def _make_series_df(self, days: list[dt.date], ratios: list[float], sym: str = "AAPL") -> pl.DataFrame:
        return pl.DataFrame({
            "date": days,
            "symbol": [sym] * len(days),
            "short_vol": [r * 1000.0 for r in ratios],
            "short_exempt_vol": [10.0] * len(days),
            "total_vol": [1000.0] * len(days),
            "market": ["B,Q,N"] * len(days),
        })

    def test_strict_pit_no_forward_fill_and_zero_total_safe(self):
        days = [dt.date(2026, 11, 2) + dt.timedelta(days=i) for i in range(6)]
        # Omit day index 2; day index 3 has total_vol == 0
        df = pl.DataFrame({
            "date": [days[0], days[1], days[3], days[4]],
            "symbol": ["AAPL"] * 4,
            "short_vol": [400.0, 500.0, 0.0, 600.0],
            "short_exempt_vol": [20.0, 25.0, 0.0, 30.0],
            "total_vol": [1000.0, 1000.0, 0.0, 1000.0],
            "market": ["Q"] * 4,
        })

        feats = build_short_volume_features(
            df,
            trading_days=days,
            security_ids=["SEC1"],
            symbol_to_sid={"AAPL": "SEC1"},
        )
        assert set(feats.keys()) == set(SHORT_VOLUME_FIELDS)

        # Missing day index 2 and 5 MUST remain None (zero forward-fill)
        assert feats["finra_short_vol"]["SEC1"].to_list() == [400.0, 500.0, None, 0.0, 600.0, None]
        # Zero total_vol on day 3 yields None ratio (safe division)
        assert feats["finra_short_ratio"]["SEC1"].to_list() == [0.4, 0.5, None, None, 0.6, None]
        assert feats["finra_short_exempt_ratio"]["SEC1"].to_list() == [0.02, 0.025, None, None, 0.03, None]

    def test_z20_and_chg5_are_strictly_causal_and_exact(self):
        days = [dt.date(2026, 10, 1) + dt.timedelta(days=i) for i in range(25)]
        ratios = [0.40 + 0.01 * (i % 5) for i in range(25)]
        df_base = self._make_series_df(days, ratios)

        # Mutate the final 5 days dramatically — earlier values MUST be bit-for-bit identical
        ratios_mut = list(ratios)
        for i in range(20, 25):
            ratios_mut[i] = 0.99
        df_mut = self._make_series_df(days, ratios_mut)

        f_base = build_short_volume_features(df_base, days, ["AAPL"], id_col="symbol")
        f_mut = build_short_volume_features(df_mut, days, ["AAPL"], id_col="symbol")

        # Strict causality: rows 0..19 identical despite future shock
        assert f_base["finra_short_ratio_z20"]["AAPL"].to_list()[:20] == (
            f_mut["finra_short_ratio_z20"]["AAPL"].to_list()[:20]
        )
        assert f_base["finra_short_ratio_chg5"]["AAPL"].to_list()[:20] == (
            f_mut["finra_short_ratio_chg5"]["AAPL"].to_list()[:20]
        )

        # chg5 exact check: first 5 rows None, row 5 == ratios[5] - ratios[0]
        chg5 = f_base["finra_short_ratio_chg5"]["AAPL"].to_list()
        assert all(v is None for v in chg5[:5])
        assert chg5[5] == pytest.approx(ratios[5] - ratios[0])
        assert chg5[6] == pytest.approx(ratios[6] - ratios[1])

        # z20 is finite starting at min_samples=10 (index 9)
        z20 = f_base["finra_short_ratio_z20"]["AAPL"].to_list()
        assert all(v is None for v in z20[:9])
        assert all(v is not None for v in z20[9:])

    def test_constant_ratio_z20_returns_none_and_arrow_ipc_roundtrip(self, tmp_path):
        days = [dt.date(2026, 10, 1) + dt.timedelta(days=i) for i in range(15)]
        df = self._make_series_df(days, [0.5] * 15)
        feats = build_short_volume_features(df, days, ["AAPL"], id_col="symbol")

        # Zero std -> None (no NaN/inf poisoning)
        assert feats["finra_short_ratio_z20"]["AAPL"].null_count() == 15

        # Arrow IPC roundtrip
        p = tmp_path / "finra_short_ratio.arrow"
        feats["finra_short_ratio"].write_ipc(p)
        loaded = pl.read_ipc(p)
        assert loaded.equals(feats["finra_short_ratio"])

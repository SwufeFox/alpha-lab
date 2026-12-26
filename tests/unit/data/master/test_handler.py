"""Unit tests for Top3000Handler."""

import datetime as dt

import pytest
from unittest.mock import Mock, MagicMock, patch
import logging

from alphalab.data.master.handler import Top3000Handler


@pytest.fixture
def deps():
    return {
        'data_publishers': Mock(),
        'data_collectors': Mock(),
        'universe_manager': Mock(),
        'validator': Mock(),
        'calendar': Mock(),
        'logger': Mock(spec=logging.Logger),
        'alpaca_start_year': 2025,
    }


@pytest.fixture
def handler(deps):
    return Top3000Handler(**deps)


class TestTop3000Handler:

    def test_init(self, handler, deps):
        assert handler.publishers is deps['data_publishers']
        assert handler.collectors is deps['data_collectors']
        assert handler.universe_manager is deps['universe_manager']
        assert handler.validator is deps['validator']
        assert handler.calendar is deps['calendar']
        assert handler.alpaca_start_year == 2025

    def test_upload_year_no_symbols(self, handler, deps):
        """Test upload_year with no symbols skips all months."""
        deps['universe_manager'].load_symbols_for_year.return_value = []

        result = handler.upload_year(2020)

        # All 12 months should be skipped when no symbols
        assert result['skipped'] == 12

    def test_upload_year_skips_existing(self, handler, deps):
        deps['universe_manager'].load_symbols_for_year.return_value = ['AAPL']
        deps['validator'].top_3000_exists.return_value = True

        with patch('alphalab.data.master.handler.dt') as mock_dt:
            mock_dt.date.today.return_value = dt.date(2020, 12, 31)
            mock_dt.datetime = dt.datetime
            result = handler.upload_year(2020, overwrite=False)

        assert result['skipped'] == 12  # All 12 months skipped

    def test_upload_year_no_trading_days(self, handler, deps):
        """Test upload_year with no trading days skips all months."""
        deps['universe_manager'].load_symbols_for_year.return_value = ['AAPL']
        deps['validator'].top_3000_exists.return_value = False
        deps['calendar'].load_trading_days.return_value = []

        with patch('alphalab.data.master.handler.dt') as mock_dt:
            mock_dt.date.today.return_value = dt.date(2020, 12, 31)
            mock_dt.datetime = dt.datetime
            result = handler.upload_year(2020)

        assert result['skipped'] == 12

    def test_upload_year_stops_at_future(self, handler, deps):
        deps['universe_manager'].load_symbols_for_year.return_value = ['AAPL']
        deps['validator'].top_3000_exists.return_value = False

        # Only month 1 has data, month 2 is in the future
        def load_trading_days(year, month):
            if month == 1:
                return ['2025-01-31']
            elif month == 2:
                return ['2025-02-28']
            return []

        deps['calendar'].load_trading_days.side_effect = load_trading_days
        deps['universe_manager'].get_top_3000.return_value = ['AAPL']
        deps['data_publishers'].publish_top_3000.return_value = {'status': 'success'}

        with patch('alphalab.data.master.handler.dt') as mock_dt:
            mock_dt.date.today.return_value = dt.date(2025, 1, 31)
            mock_dt.datetime = dt.datetime
            result = handler.upload_year(2025)

        assert result['success'] == 1
        # Should have stopped before month 2's future date

    def test_upload_year_success(self, handler, deps):
        deps['universe_manager'].load_symbols_for_year.return_value = ['AAPL', 'MSFT']
        deps['validator'].top_3000_exists.return_value = False
        deps['calendar'].load_trading_days.return_value = ['2020-01-31']
        deps['universe_manager'].get_top_3000.return_value = ['AAPL', 'MSFT']
        deps['data_publishers'].publish_top_3000.return_value = {'status': 'success'}

        with patch('alphalab.data.master.handler.dt') as mock_dt:
            mock_dt.date.today.return_value = dt.date(2020, 12, 31)
            mock_dt.datetime = dt.datetime
            result = handler.upload_year(2020)

        assert result['success'] == 12

    def test_upload_year_skipped_result(self, handler, deps):
        deps['universe_manager'].load_symbols_for_year.return_value = ['AAPL']
        deps['validator'].top_3000_exists.return_value = False
        deps['calendar'].load_trading_days.return_value = ['2020-01-31']
        deps['universe_manager'].get_top_3000.return_value = ['AAPL']
        deps['data_publishers'].publish_top_3000.return_value = {'status': 'skipped', 'error': 'No data'}

        with patch('alphalab.data.master.handler.dt') as mock_dt:
            mock_dt.date.today.return_value = dt.date(2020, 12, 31)
            mock_dt.datetime = dt.datetime
            result = handler.upload_year(2020)

        assert result['skipped'] == 12

    def test_upload_year_failed_result(self, handler, deps):
        deps['universe_manager'].load_symbols_for_year.return_value = ['AAPL']
        deps['validator'].top_3000_exists.return_value = False
        deps['calendar'].load_trading_days.return_value = ['2020-01-31']
        deps['universe_manager'].get_top_3000.return_value = ['AAPL']
        deps['data_publishers'].publish_top_3000.return_value = {'status': 'failed', 'error': 'S3 err'}

        with patch('alphalab.data.master.handler.dt') as mock_dt:
            mock_dt.date.today.return_value = dt.date(2020, 12, 31)
            mock_dt.datetime = dt.datetime
            result = handler.upload_year(2020)

        assert result['failed'] == 12

    def test_upload_year_crsp_source(self, handler, deps):
        """Year < alpaca_start_year uses crsp source for get_top_3000."""
        deps['universe_manager'].load_symbols_for_year.return_value = ['AAPL']
        deps['validator'].top_3000_exists.return_value = False
        deps['calendar'].load_trading_days.return_value = ['2020-01-31']
        deps['universe_manager'].get_top_3000.return_value = ['AAPL']
        deps['data_publishers'].publish_top_3000.return_value = {'status': 'success'}

        with patch('alphalab.data.master.handler.dt') as mock_dt:
            mock_dt.date.today.return_value = dt.date(2020, 12, 31)
            mock_dt.datetime = dt.datetime
            handler.upload_year(2020)

        # Verify get_top_3000 was called with source='crsp' (2020 < 2025)
        calls = deps['universe_manager'].get_top_3000.call_args_list
        assert len(calls) == 12
        # First call should have source='crsp'
        assert calls[0][1].get('source') == 'crsp' or calls[0][0][2] == 'crsp'

    def test_upload_year_overwrite(self, handler, deps):
        deps['universe_manager'].load_symbols_for_year.return_value = ['AAPL']
        deps['validator'].top_3000_exists.return_value = True  # exists but overwrite=True
        deps['calendar'].load_trading_days.return_value = ['2020-01-31']
        deps['universe_manager'].get_top_3000.return_value = ['AAPL']
        deps['data_publishers'].publish_top_3000.return_value = {'status': 'success'}

        with patch('alphalab.data.master.handler.dt') as mock_dt:
            mock_dt.date.today.return_value = dt.date(2020, 12, 31)
            mock_dt.datetime = dt.datetime
            result = handler.upload_year(2020, overwrite=True)

        assert result['success'] == 12
        # validator.top_3000_exists should not have been checked
        deps['validator'].top_3000_exists.assert_not_called()

    def test_upload_range_batches_multi_month_and_scans_each_parquet_once(self, tmp_path):
        """Multi-month upload_range over local ticks reads each ticks.parquet once."""
        import polars as pl
        from collections import Counter
        from alphalab.data.universe.manager import UniverseManager
        from alphalab.utils.calendar import TradingCalendar

        # Build calendar covering Oct 2023 - Apr 2024 (weekdays)
        cal_dates = []
        cur = dt.date(2023, 10, 1)
        while cur <= dt.date(2024, 4, 30):
            if cur.weekday() < 5:
                cal_dates.append(cur)
            cur += dt.timedelta(days=1)

        cal_path = tmp_path / "data" / "meta" / "master" / "calendar_master.parquet"
        cal_path.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame({"timestamp": cal_dates}).write_parquet(cal_path)
        calendar = TradingCalendar(calendar_path=cal_path)

        # Create 4 securities (3 with valid ticks, 1 missing)
        date_strs = [d.strftime("%Y-%m-%d") for d in cal_dates]
        for sid, scale in [(1, 10.0), (2, 50.0), (3, 25.0)]:
            ticks_dir = tmp_path / "data" / "raw" / "ticks" / "daily" / str(sid)
            ticks_dir.mkdir(parents=True, exist_ok=True)
            pl.DataFrame({
                "timestamp": date_strs,
                "open": [100.0 * scale] * len(date_strs),
                "high": [105.0 * scale] * len(date_strs),
                "low": [95.0 * scale] * len(date_strs),
                "close": [100.0 * scale] * len(date_strs),
                "volume": [1000] * len(date_strs),
            }).write_parquet(ticks_dir / "ticks.parquet")

        um = UniverseManager.__new__(UniverseManager)
        um.logger = Mock(spec=logging.Logger)
        um.alpaca_fetcher = Mock()
        um.security_master = Mock()
        sid_map = {"AAA": 1, "BBB": 2, "CCC": 3, "MISSING": 99}
        um.security_master.get_security_id.side_effect = lambda sym, day: sid_map[sym]
        um.load_symbols_for_year = Mock(return_value=["AAA", "BBB", "CCC", "MISSING"])

        validator = Mock()
        # Month 1 already exists -> skipped; months 2, 3 pending; month 4 future -> skipped
        validator.top_3000_exists.side_effect = lambda y, m: (y == 2024 and m == 1)

        publishers = Mock()
        publishers.publish_top_3000.return_value = {"status": "success"}

        handler = Top3000Handler(
            data_publishers=publishers,
            data_collectors=Mock(),
            universe_manager=um,
            validator=validator,
            calendar=calendar,
            logger=Mock(spec=logging.Logger),
            alpaca_start_year=2025,
        )

        scan_counts = Counter()
        orig_scan = pl.scan_parquet

        def counting_scan(source, *args, **kwargs):
            p = str(source)
            if p.endswith("ticks.parquet"):
                scan_counts[p] += 1
            return orig_scan(source, *args, **kwargs)

        with patch.dict("os.environ", {"LOCAL_STORAGE_PATH": str(tmp_path)}):
            with patch("alphalab.data.universe.manager.pl.scan_parquet", side_effect=counting_scan):
                with patch("alphalab.data.master.handler.dt") as mock_dt:
                    mock_dt.date.today.return_value = dt.date(2024, 3, 31)
                    mock_dt.datetime = dt.datetime
                    result = handler.upload_year(2024, overwrite=False)

        # Months 2 and 3 published; month 1 existed, month 4 future, months 5-12 no calendar days
        assert result["success"] == 2
        assert result["skipped"] == 10
        assert result["failed"] == 0

        # Each existing ticks.parquet file must be scanned exactly once across both months
        assert len(scan_counts) == 3
        assert all(count == 1 for count in scan_counts.values())

        # Published in chronological order with expected rankings
        pub_calls = publishers.publish_top_3000.call_args_list
        assert len(pub_calls) == 2
        assert pub_calls[0].kwargs["month"] == 2
        assert pub_calls[1].kwargs["month"] == 3
        assert pub_calls[0].kwargs["symbols"] == ["BBB", "CCC", "AAA"]
        assert pub_calls[1].kwargs["symbols"] == ["BBB", "CCC", "AAA"]
        assert pub_calls[0].kwargs["source"] == "crsp"
        um.alpaca_fetcher.recent_daily_ticks.assert_not_called()

    def test_upload_range_preserves_alpaca_fallback_when_no_local_ticks(self, tmp_path):
        """Real UniverseManager falls back to Alpaca when local ticks are absent."""
        import polars as pl
        from alphalab.data.universe.manager import UniverseManager

        um = UniverseManager.__new__(UniverseManager)
        um.logger = Mock(spec=logging.Logger)
        um.security_master = Mock()
        um.alpaca_fetcher = Mock()
        um.alpaca_fetcher.recent_daily_ticks.return_value = {
            "AAPL": pl.DataFrame({"close": [200.0], "volume": [1000.0]}),
        }
        um.load_symbols_for_year = Mock(return_value=["AAPL"])

        calendar = Mock()
        calendar.load_trading_days.side_effect = lambda y, m: (
            [f"{y}-{m:02d}-28"] if m in (1, 2) else []
        )

        validator = Mock()
        validator.top_3000_exists.return_value = False

        publishers = Mock()
        publishers.publish_top_3000.return_value = {"status": "success"}

        handler = Top3000Handler(
            data_publishers=publishers,
            data_collectors=Mock(),
            universe_manager=um,
            validator=validator,
            calendar=calendar,
            logger=Mock(spec=logging.Logger),
            alpaca_start_year=2025,
        )

        with patch.dict("os.environ", {"LOCAL_STORAGE_PATH": str(tmp_path)}):
            with patch("alphalab.data.master.handler.dt") as mock_dt:
                mock_dt.date.today.return_value = dt.date(2025, 12, 31)
                mock_dt.datetime = dt.datetime
                result = handler.upload_year(2025)

        assert result["success"] == 2
        assert result["skipped"] == 10
        assert um.alpaca_fetcher.recent_daily_ticks.call_count == 2
        pub_calls = publishers.publish_top_3000.call_args_list
        assert [c.kwargs["month"] for c in pub_calls] == [1, 2]
        assert all(c.kwargs["symbols"] == ["AAPL"] for c in pub_calls)



def test_upload_range_alpaca_fallback_publishes_incrementally_before_later_error(tmp_path):
    """When local ticks are absent, each month publishes immediately instead of buffering all months."""
    import polars as pl
    from alphalab.data.universe.manager import UniverseManager

    um = UniverseManager.__new__(UniverseManager)
    um.logger = Mock(spec=logging.Logger)
    um.security_master = Mock()
    um.alpaca_fetcher = Mock()

    calls = 0

    def fetch_side_effect(symbols, end_day):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("rate limit")
        return {"AAPL": pl.DataFrame({"close": [200.0], "volume": [1000.0]})}

    um.alpaca_fetcher.recent_daily_ticks.side_effect = fetch_side_effect
    um.load_symbols_for_year = Mock(return_value=["AAPL"])

    calendar = Mock()
    calendar.load_trading_days.side_effect = lambda y, m: [f"{y}-{m:02d}-28"] if m in (1, 2) else []
    validator = Mock()
    validator.top_3000_exists.return_value = False
    publishers = Mock()
    publishers.publish_top_3000.return_value = {"status": "success"}

    handler = Top3000Handler(
        data_publishers=publishers,
        data_collectors=Mock(),
        universe_manager=um,
        validator=validator,
        calendar=calendar,
        logger=Mock(spec=logging.Logger),
        alpaca_start_year=2025,
    )

    with patch.dict("os.environ", {"LOCAL_STORAGE_PATH": str(tmp_path)}):
        with patch("alphalab.data.master.handler.dt") as mock_dt:
            mock_dt.date.today.return_value = dt.date(2025, 12, 31)
            mock_dt.datetime = dt.datetime
            with pytest.raises(RuntimeError, match="rate limit"):
                handler.upload_year(2025)

    # Month 1 was already published before month 2 failed
    assert publishers.publish_top_3000.call_count == 1
    assert publishers.publish_top_3000.call_args.kwargs["month"] == 1

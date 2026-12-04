"""
Unit tests for universe.historical module
Tests historical universe retrieval functionality
"""
import pytest
from unittest.mock import Mock, patch
import polars as pl
from datetime import date
from itertools import combinations_with_replacement


class TestGetHistUniverseLocal:
    """Test get_hist_universe_local function"""

    def test_with_security_master_instance(self):
        """Test using security_master kwarg."""
        from alphalab.data.universe.historical import get_hist_universe_local

        mock_sm = Mock()
        mock_sm.master_tb = pl.DataFrame({
            "symbol": ["AAPL", "MSFT"],
            "company": ["Apple", "Microsoft"],
            "start_date": [date(2020, 1, 1), date(2020, 1, 1)],
            "end_date": [date(2025, 12, 31), date(2025, 12, 31)],
        })

        result = get_hist_universe_local(2024, security_master=mock_sm)
        assert len(result) == 2
        assert "Ticker" in result.columns
        assert "Name" in result.columns

    def test_filters_by_year(self):
        """Test that securities are filtered by year."""
        from alphalab.data.universe.historical import get_hist_universe_local

        mock_sm = Mock()
        mock_sm.master_tb = pl.DataFrame({
            "symbol": ["AAPL", "MSFT", "OLDCO"],
            "company": ["Apple", "Microsoft", "Old Company"],
            "start_date": [date(2020, 1, 1), date(2020, 1, 1), date(2010, 1, 1)],
            "end_date": [date(2025, 12, 31), date(2025, 12, 31), date(2015, 12, 31)],
        })

        result = get_hist_universe_local(2024, security_master=mock_sm)
        assert len(result) == 2  # OLDCO excluded (ended 2015)

        result_2012 = get_hist_universe_local(2012, security_master=mock_sm)
        assert len(result_2012) == 1  # Only OLDCO active in 2012... wait, AAPL/MSFT started 2020
        # Actually OLDCO is active 2010-2015, so 2012 should return OLDCO
        tickers = result_2012["Ticker"].to_list()
        assert "OLDCO" in tickers

    @pytest.mark.parametrize("year", [2022, 2023, 2024, 2025])
    def test_year_membership_is_the_inclusive_lifetime_overlap(self, year):
        """A security can belong to a past universe even after it delists (2a96abb)."""
        from alphalab.data.universe.historical import get_hist_universe_local

        boundaries = [date(2022, 12, 31), date(2023, 1, 1), date(2023, 12, 31), date(2024, 1, 1)]
        lifetimes = list(combinations_with_replacement(boundaries, 2))
        tickers = [f"S{i}" for i in range(len(lifetimes))]
        master = Mock(master_tb=pl.DataFrame({
            "symbol": tickers, "company": tickers,
            "start_date": [start for start, _ in lifetimes], "end_date": [end for _, end in lifetimes],
        }))
        expected = {symbol for symbol, (start, end) in zip(tickers, lifetimes, strict=True) if start.year <= year <= end.year}
        assert set(get_hist_universe_local(year, security_master=master)["Ticker"]) == expected

    def test_deduplicates_tickers(self):
        """Test that duplicate tickers are removed."""
        from alphalab.data.universe.historical import get_hist_universe_local

        mock_sm = Mock()
        mock_sm.master_tb = pl.DataFrame({
            "symbol": ["AAPL", "AAPL"],
            "company": ["Apple Inc", "Apple Inc"],
            "start_date": [date(2020, 1, 1), date(2022, 1, 1)],
            "end_date": [date(2021, 12, 31), date(2025, 12, 31)],
        })

        result = get_hist_universe_local(2024, security_master=mock_sm)
        assert len(result) == 1

    def test_no_master_file_raises(self, tmp_path, monkeypatch):
        """Test error when no security master exists."""
        from alphalab.data.universe import historical
        monkeypatch.setattr(historical, "LOCAL_MASTER_PATH", tmp_path / "nonexistent.parquet")

        with pytest.raises(FileNotFoundError, match="No security master found"):
            historical.get_hist_universe_local(2024)

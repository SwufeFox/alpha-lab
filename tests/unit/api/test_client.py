"""Tests for AlphaLabClient."""

from datetime import date
from pathlib import Path
from unittest.mock import patch

import polars as pl
import pytest

from alphalab.api import AlphaLabClient
from alphalab.api.exceptions import ConfigurationError, DataNotFoundError


@pytest.fixture
def client(test_data_dir: Path) -> AlphaLabClient:
    """Create client with local test data."""
    return AlphaLabClient(data_path=str(test_data_dir))


class TestClientBasics:
    """Basic client tests."""

    def test_client_creation(self, test_data_dir: Path) -> None:
        """Test client can be created."""
        client = AlphaLabClient(data_path=str(test_data_dir))
        assert client is not None

    def test_client_context_manager(self, test_data_dir: Path) -> None:
        """Test client as context manager."""
        with AlphaLabClient(data_path=str(test_data_dir)) as client:
            assert client is not None

    def test_client_stores_max_concurrency(self, test_data_dir: Path) -> None:
        """Test client stores default and custom max_concurrency."""
        default_client = AlphaLabClient(data_path=str(test_data_dir))
        assert default_client._max_concurrency == 10

        custom_client = AlphaLabClient(data_path=str(test_data_dir), max_concurrency=4)
        assert custom_client._max_concurrency == 4

    @pytest.mark.parametrize("invalid_value", [0, -1, -10, False, True])
    def test_client_invalid_max_concurrency_raises(
        self, test_data_dir: Path, invalid_value: int | bool
    ) -> None:
        """Test invalid max_concurrency raises ConfigurationError."""
        with pytest.raises(ConfigurationError, match="max_concurrency"):
            AlphaLabClient(data_path=str(test_data_dir), max_concurrency=invalid_value)


class TestSecurityLookup:
    """Security lookup tests."""

    def test_lookup_symbol(self, client: AlphaLabClient) -> None:
        """Test looking up symbol."""
        info = client.lookup("AAPL")
        assert info is not None
        assert info.symbol == "AAPL"

    def test_lookup_missing(self, client: AlphaLabClient) -> None:
        """Test looking up missing symbol."""
        info = client.lookup("INVALID")
        assert info is None


class TestUniverse:
    """Universe loading tests."""

    def test_load_universe(self, client: AlphaLabClient) -> None:
        """Test loading universe."""
        symbols = client.universe("top3000")
        assert isinstance(symbols, list)
        assert len(symbols) > 0
        assert "AAPL" in symbols

    def test_invalid_universe(self, client: AlphaLabClient) -> None:
        """Test loading invalid universe."""
        with pytest.raises(DataNotFoundError):
            client.universe("invalid_universe")

    def test_universe_caches_and_projects_symbol_column(
        self, client: AlphaLabClient
    ) -> None:
        """Repeated universe() calls read storage once with columns=['symbol']."""
        with patch.object(
            client._storage, "read_parquet", wraps=client._storage.read_parquet
        ) as read_spy:
            first = client.universe("top3000")
            second = client.universe("top3000")

        assert first == ["AAPL", "MSFT", "GOOGL", "META"]
        assert second == first
        assert read_spy.call_count == 1
        read_spy.assert_called_once_with(
            "data/meta/universe/top3000.parquet", columns=["symbol"]
        )

    def test_universe_deduplicates_multi_date_rows_preserving_order(
        self, test_data_dir: Path, client: AlphaLabClient
    ) -> None:
        """Multi-date universe files deduplicate symbols in first-seen order."""
        uni_path = test_data_dir / "data" / "meta" / "universe" / "multi_date.parquet"
        pl.DataFrame({
            "date": [
                date(2024, 1, 2),
                date(2024, 1, 2),
                date(2024, 1, 3),
                date(2024, 1, 3),
                date(2024, 1, 4),
            ],
            "symbol": ["META", "AAPL", "MSFT", "META", "GOOGL"],
            "rank": [1, 2, 1, 2, 3],
        }).write_parquet(uni_path)

        assert client.universe("multi_date") == ["META", "AAPL", "MSFT", "GOOGL"]

    def test_universe_returns_isolated_list_copies(
        self, client: AlphaLabClient
    ) -> None:
        """Mutating the returned list does not corrupt cached universe symbols."""
        first = client.universe("top3000")
        first.append("MUTATED")
        first[0] = "CHANGED"

        second = client.universe("top3000")
        assert second == ["AAPL", "MSFT", "GOOGL", "META"]
        assert second is not first

    def test_universe_does_not_cache_errors(
        self, test_data_dir: Path, client: AlphaLabClient
    ) -> None:
        """Failed universe loads are not cached and succeed once file exists."""
        with pytest.raises(DataNotFoundError):
            client.universe("late_universe")
        assert "late_universe" not in client._universe_cache

        uni_path = test_data_dir / "data" / "meta" / "universe" / "late_universe.parquet"
        pl.DataFrame({"symbol": ["AAPL", "MSFT"]}).write_parquet(uni_path)

        assert client.universe("late_universe") == ["AAPL", "MSFT"]

    def test_close_clears_universe_caches(self, test_data_dir: Path) -> None:
        """close() and context manager exit clear universe and sid caches."""
        with AlphaLabClient(data_path=str(test_data_dir)) as c:
            c._resolve_sid_to_symbol(None, "top3000", as_of=date(2024, 1, 2))
            assert "top3000" in c._universe_cache
            assert ("top3000", date(2024, 1, 2)) in c._universe_sid_cache

        assert c._universe_cache == {}
        assert c._universe_sid_cache == {}

    def test_universe_cache_invalidates_on_file_rebuild_and_clear_cache(
        self, test_data_dir: Path, client: AlphaLabClient
    ) -> None:
        """Rewriting the universe parquet file invalidates both symbol and sid caches."""
        import os

        uni_path = test_data_dir / "data" / "meta" / "universe" / "top3000.parquet"
        assert client.universe("top3000") == ["AAPL", "MSFT", "GOOGL", "META"]
        sid_before = client._resolve_sid_to_symbol(None, "top3000", date(2024, 1, 2))
        assert sid_before is not None and "AAPL" in sid_before.values()

        pl.DataFrame({"symbol": ["AAPL", "MSFT"]}).write_parquet(uni_path)
        st = uni_path.stat()
        os.utime(uni_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))

        assert client.universe("top3000") == ["AAPL", "MSFT"]
        sid_after = client._resolve_sid_to_symbol(None, "top3000", date(2024, 1, 2))
        assert sid_after is not None and set(sid_after.values()) <= {"AAPL", "MSFT"}

        client.clear_cache()
        assert len(client._universe_cache) == 0
        assert len(client._universe_sid_cache) == 0

    def test_universe_sid_cache_is_bounded_lru(self, client: AlphaLabClient) -> None:
        """_universe_sid_cache evicts least-recently-used (universe, as_of) entries."""
        from datetime import timedelta
        from alphalab.api.client import _UNIVERSE_SID_CACHE_MAX

        base = date(2024, 1, 1)
        for i in range(_UNIVERSE_SID_CACHE_MAX + 5):
            client._resolve_sid_to_symbol(None, "top3000", base + timedelta(days=i))

        assert len(client._universe_sid_cache) == _UNIVERSE_SID_CACHE_MAX
        assert ("top3000", base) not in client._universe_sid_cache
        assert ("top3000", base + timedelta(days=_UNIVERSE_SID_CACHE_MAX + 4)) in client._universe_sid_cache

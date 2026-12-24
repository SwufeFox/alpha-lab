"""Tests for AlphaLabClient."""

from pathlib import Path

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

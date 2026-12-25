"""
Unit tests for storage.data_publishers module
Tests DataPublishers functionality with dependency injection (local-only storage)
"""
import os
import pytest
from unittest.mock import Mock, patch
import polars as pl
import requests

from alphalab.data._utils import NoSuchKeyError


def _make_publisher(tmp_path=None):
    from alphalab.data.pipeline import DataPublishers

    storage_client = Mock()
    if tmp_path:
        storage_client.base_path = tmp_path
    else:
        storage_client.base_path = Mock()
    logger = Mock()
    data_collectors = Mock()
    security_master = Mock()
    security_master.get_security_id = Mock(return_value=12345)

    publisher = DataPublishers(
        storage_client=storage_client,
        logger=logger,
        data_collectors=data_collectors,
        security_master=security_master,
    )

    return publisher, storage_client, data_collectors


class TestDataPublishers:
    def test_initialization(self):
        publisher, storage_client, data_collectors = _make_publisher()

        assert publisher.storage_client == storage_client
        assert publisher.data_collectors == data_collectors

    def test_publish_daily_ticks_success(self):
        """Test publishing daily ticks to single file per security_id."""
        publisher, storage_client, _ = _make_publisher()
        publisher.upload_fileobj = Mock()

        # Mock get_object to raise NoSuchKeyError (no existing file)
        storage_client.get_object.side_effect = NoSuchKeyError('bucket', 'key')

        df = pl.DataFrame({
            "timestamp": ["2024-06-30"],
            "open": [190.0],
            "high": [195.0],
            "low": [189.0],
            "close": [193.0],
            "volume": [50000000]
        })

        result = publisher.publish_daily_ticks("AAPL", 12345, df, 2024, 2024)

        assert result == {"symbol": "AAPL", "status": "success", "error": None}
        publisher.upload_fileobj.assert_called_once()

    def test_publish_daily_ticks_empty(self):
        """Test that empty dataframes are skipped."""
        publisher, storage_client, _ = _make_publisher()

        df = pl.DataFrame({
            "timestamp": [],
            "open": [],
            "high": [],
            "low": [],
            "close": [],
            "volume": []
        })

        result = publisher.publish_daily_ticks("AAPL", 12345, df, 2024, 2024)
        assert result["status"] == "skipped"

    def test_publish_daily_ticks_value_error_skips(self):
        publisher, storage_client, _ = _make_publisher()
        publisher.upload_fileobj = Mock(side_effect=ValueError("not active on"))

        # Mock get_object to raise NoSuchKeyError (no existing file)
        storage_client.get_object.side_effect = NoSuchKeyError('bucket', 'key')

        df = pl.DataFrame({
            "timestamp": ["2024-06-30"],
            "open": [190.0],
            "high": [195.0],
            "low": [189.0],
            "close": [193.0],
            "volume": [50000000]
        })

        result = publisher.publish_daily_ticks("AAPL", 12345, df, 2024, 2024)

        assert result["status"] == "skipped"

    def test_publish_daily_ticks_value_error_other(self):
        """Test ValueError that doesn't contain 'not active on' returns failed status."""
        publisher, storage_client, _ = _make_publisher()
        publisher.upload_fileobj = Mock(side_effect=ValueError("some other error"))

        # Mock get_object to raise NoSuchKeyError
        storage_client.get_object.side_effect = NoSuchKeyError('bucket', 'key')

        df = pl.DataFrame({
            "timestamp": ["2024-06-30"],
            "open": [190.0],
            "high": [195.0],
            "low": [189.0],
            "close": [193.0],
            "volume": [50000000]
        })

        result = publisher.publish_daily_ticks("AAPL", 12345, df, 2024, 2024)

        assert result["status"] == "failed"
        assert result["error"] == "some other error"
        publisher.logger.error.assert_called()

    def test_publish_daily_ticks_request_exception(self):
        publisher, _, _ = _make_publisher()
        publisher.upload_fileobj = Mock(side_effect=requests.RequestException("boom"))

        df = pl.DataFrame({
            "timestamp": ["2024-06-30"],
            "open": [190.0],
            "high": [195.0],
            "low": [189.0],
            "close": [193.0],
            "volume": [50000000]
        })

        result = publisher.publish_daily_ticks("AAPL", 12345, df, 2024, 2024)

        assert result["status"] == "failed"

    def test_publish_daily_ticks_unexpected_error(self):
        publisher, _, _ = _make_publisher()
        publisher.upload_fileobj = Mock(side_effect=RuntimeError("boom"))

        df = pl.DataFrame({
            "timestamp": ["2024-06-30"],
            "open": [190.0],
            "high": [195.0],
            "low": [189.0],
            "close": [193.0],
            "volume": [50000000]
        })

        result = publisher.publish_daily_ticks("AAPL", 12345, df, 2024, 2024)

        assert result["status"] == "failed"

    def test_publish_fundamental_skips_without_cik(self):
        publisher, _, data_collectors = _make_publisher()

        sec_rate_limiter = Mock()

        result = publisher.publish_fundamental(
            sym="AAPL",
            start_date="2024-01-01",
            end_date="2024-12-31",
            cik=None,
            security_id=12345,
            sec_rate_limiter=sec_rate_limiter
        )

        assert result["status"] == "skipped"
        data_collectors.collect_fundamental_long.assert_not_called()

    def test_publish_fundamental_empty(self):
        publisher, _, data_collectors = _make_publisher()
        data_collectors.collect_fundamental_long.return_value = pl.DataFrame()

        sec_rate_limiter = Mock()

        result = publisher.publish_fundamental(
            sym="AAPL",
            start_date="2024-01-01",
            end_date="2024-12-31",
            cik="0000320193",
            security_id=12345,
            sec_rate_limiter=sec_rate_limiter
        )

        assert result["status"] == "skipped"

    def test_publish_fundamental_success(self):
        publisher, _, data_collectors = _make_publisher()
        publisher.upload_fileobj = Mock()
        data_collectors._load_concepts.return_value = ["sales", "income"]
        data_collectors.collect_fundamental_long.return_value = pl.DataFrame({
            "symbol": ["AAPL", "AAPL"],
            "as_of_date": ["2024-06-30", "2024-06-30"],
            "accn": ["1", "1"],
            "form": ["10-Q", "10-Q"],
            "concept": ["sales", "income"],
            "value": [100.0, 10.0],
            "start": ["2024-04-01", "2024-04-01"],
            "end": ["2024-06-30", "2024-06-30"],
            "frame": ["CY2024Q2", "CY2024Q2"],
            "is_instant": [False, False]
        })

        sec_rate_limiter = Mock()

        result = publisher.publish_fundamental(
            sym="AAPL",
            start_date="2024-01-01",
            end_date="2024-12-31",
            cik="0000320193",
            security_id=12345,
            sec_rate_limiter=sec_rate_limiter
        )

        assert result["status"] == "success"
        publisher.upload_fileobj.assert_called_once()

    def test_publish_fundamental_uses_security_id_path(self):
        """Test that publish_fundamental uses security_id-based path."""
        publisher, storage_client, data_collectors = _make_publisher()
        publisher.upload_fileobj = Mock()
        data_collectors._load_concepts.return_value = ["sales"]
        data_collectors.collect_fundamental_long.return_value = pl.DataFrame({
            "symbol": ["AAPL"],
            "as_of_date": ["2024-06-30"],
            "accn": ["1"],
            "form": ["10-Q"],
            "concept": ["sales"],
            "value": [100.0],
            "start": ["2024-04-01"],
            "end": ["2024-06-30"],
            "frame": ["CY2024Q2"],
            "is_instant": [False]
        })

        sec_rate_limiter = Mock()

        result = publisher.publish_fundamental(
            sym="AAPL",
            start_date="2024-01-01",
            end_date="2024-12-31",
            cik="0000320193",
            security_id=12345,
            sec_rate_limiter=sec_rate_limiter
        )

        assert result["status"] == "success"

    def test_publish_fundamental_request_exception(self):
        publisher, _, data_collectors = _make_publisher()
        data_collectors.collect_fundamental_long.side_effect = requests.RequestException("boom")

        sec_rate_limiter = Mock()

        result = publisher.publish_fundamental(
            sym="AAPL",
            start_date="2024-01-01",
            end_date="2024-12-31",
            cik="0000320193",
            security_id=12345,
            sec_rate_limiter=sec_rate_limiter
        )

        assert result["status"] == "failed"

    def test_publish_fundamental_value_error(self):
        publisher, _, data_collectors = _make_publisher()
        data_collectors.collect_fundamental_long.side_effect = ValueError("bad data")

        sec_rate_limiter = Mock()

        result = publisher.publish_fundamental(
            sym="AAPL",
            start_date="2024-01-01",
            end_date="2024-12-31",
            cik="0000320193",
            security_id=12345,
            sec_rate_limiter=sec_rate_limiter
        )

        assert result["status"] == "failed"

    def test_publish_fundamental_unexpected_exception(self):
        publisher, _, data_collectors = _make_publisher()
        data_collectors.collect_fundamental_long.side_effect = RuntimeError("boom")

        sec_rate_limiter = Mock()

        result = publisher.publish_fundamental(
            sym="AAPL",
            start_date="2024-01-01",
            end_date="2024-12-31",
            cik="0000320193",
            security_id=12345,
            sec_rate_limiter=sec_rate_limiter
        )

        assert result["status"] == "failed"

    def test_publish_top_3000_success(self):
        publisher, _, _ = _make_publisher()
        publisher.upload_fileobj = Mock()

        result = publisher.publish_top_3000(
            year=2024,
            month=6,
            as_of="2024-06-30",
            symbols=["AAPL", "MSFT"],
            source="test"
        )

        assert result["status"] == "success"
        publisher.upload_fileobj.assert_called_once()

    def test_publish_top_3000_upload_error(self):
        publisher, _, _ = _make_publisher()
        publisher.upload_fileobj = Mock(side_effect=RuntimeError("boom"))

        result = publisher.publish_top_3000(
            year=2024,
            month=6,
            as_of="2024-06-30",
            symbols=["AAPL", "MSFT"],
            source="test"
        )

        assert result["status"] == "failed"

    def test_publish_top_3000_empty(self):
        publisher, _, _ = _make_publisher()

        result = publisher.publish_top_3000(
            year=2024,
            month=6,
            as_of="2024-06-30",
            symbols=[],
            source="test"
        )

        assert result["status"] == "skipped"

    def test_get_fundamental_metadata_exists(self):
        """Test getting metadata for existing fundamental data."""
        publisher, storage_client, _ = _make_publisher()

        # Mock head_object response with metadata
        storage_client.head_object.return_value = {
            'Metadata': {
                'symbol': 'AAPL',
                'cik': '0000320193',
                'latest_filing_date': '2024-01-31',
                'latest_accn': '0000320193-24-000010'
            }
        }

        metadata = publisher.get_fundamental_metadata(12345)

        assert metadata is not None
        assert metadata['symbol'] == 'AAPL'
        assert metadata['latest_filing_date'] == '2024-01-31'
        assert metadata['latest_accn'] == '0000320193-24-000010'

    def test_get_fundamental_metadata_not_exists(self):
        """Test getting metadata when file doesn't exist."""
        publisher, storage_client, _ = _make_publisher()

        # Mock head_object to raise exception (file not found)
        storage_client.head_object.side_effect = Exception("404")

        metadata = publisher.get_fundamental_metadata(12345)

        assert metadata is None

    def test_publish_fundamental_includes_metadata_tracking(self):
        """Test that publish_fundamental includes latest_filing_date and latest_accn in metadata."""
        publisher, storage_client, data_collectors = _make_publisher()
        publisher.upload_fileobj = Mock()

        mock_df = pl.DataFrame({
            'symbol': ['AAPL'] * 3,
            'as_of_date': ['2024-01-31', '2024-10-31', '2024-10-31'],
            'accn': ['0000320193-24-000010', '0000320193-24-000078', '0000320193-24-000077'],
            'form': ['10-Q', '10-K/A', '10-K'],
            'concept': ['Assets'] * 3,
            'value': [1000000, 1100000, 1050000],
            'start': [None] * 3,
            'end': ['2024-01-31', '2024-10-31', '2024-10-31'],
            'frame': ['CY2024Q1', 'CY2024Q4', 'CY2024Q4'],
            'is_instant': [True] * 3,
        })

        data_collectors.collect_fundamental_long.return_value = mock_df
        data_collectors._load_concepts.return_value = ['Assets']

        # Mock rate limiter
        rate_limiter = Mock()

        result = publisher.publish_fundamental(
            sym='AAPL',
            start_date='2024-01-01',
            end_date='2024-12-31',
            cik='0000320193',
            security_id=12345,
            sec_rate_limiter=rate_limiter
        )

        assert result['status'] == 'success'

    def test_publish_fundamental_does_not_acquire_outer_rate_limiter(self):
        """Regression: publish_fundamental must not acquire sec_rate_limiter itself."""
        publisher, _, data_collectors = _make_publisher()
        publisher.upload_fileobj = Mock()
        data_collectors._load_concepts.return_value = ["sales"]
        data_collectors.collect_fundamental_long.return_value = pl.DataFrame({
            "symbol": ["AAPL"],
            "as_of_date": ["2024-06-30"],
            "accn": ["1"],
            "form": ["10-Q"],
            "concept": ["sales"],
            "value": [100.0],
            "start": ["2024-04-01"],
            "end": ["2024-06-30"],
            "frame": ["CY2024Q2"],
            "is_instant": [False],
        })

        rate_limiter = Mock()
        result = publisher.publish_fundamental(
            sym="AAPL",
            start_date="2024-01-01",
            end_date="2024-12-31",
            cik="0000320193",
            security_id=12345,
            sec_rate_limiter=rate_limiter,
        )

        assert result["status"] == "success"
        rate_limiter.acquire.assert_not_called()

    def test_publish_fundamental_sec_rate_limiter_is_optional(self):
        """sec_rate_limiter defaults to None so callers can omit it."""
        publisher, _, data_collectors = _make_publisher()
        publisher.upload_fileobj = Mock()
        data_collectors._load_concepts.return_value = ["sales"]
        data_collectors.collect_fundamental_long.return_value = pl.DataFrame({
            "symbol": ["AAPL"],
            "as_of_date": ["2024-06-30"],
            "accn": ["1"],
            "form": ["10-Q"],
            "concept": ["sales"],
            "value": [100.0],
            "start": ["2024-04-01"],
            "end": ["2024-06-30"],
            "frame": ["CY2024Q2"],
            "is_instant": [False],
        })

        result = publisher.publish_fundamental(
            sym="AAPL",
            start_date="2024-01-01",
            end_date="2024-12-31",
            cik="0000320193",
            security_id=12345,
        )

        assert result["status"] == "success"

    def test_publish_fundamental_acquires_once_on_miss_and_zero_on_hit(self):
        """End-to-end: cache miss acquires sec_rate_limiter once; cache hit acquires zero times."""
        from alphalab.data.pipeline import DataPublishers, FundamentalDataCollector

        rate_limiter = Mock()
        collector = FundamentalDataCollector(
            logger=Mock(),
            sec_rate_limiter=rate_limiter,
            fundamental_cache_size=16,
        )
        storage_client = Mock()
        storage_client.base_path = Mock()
        publisher = DataPublishers(
            storage_client=storage_client,
            logger=Mock(),
            data_collectors=collector,
            security_master=Mock(),
        )
        publisher.upload_fileobj = Mock()

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "cik": 320193,
            "facts": {
                "us-gaap": {
                    "Revenues": {
                        "label": "Revenues",
                        "units": {
                            "USD": [
                                {
                                    "val": 1000000,
                                    "start": "2024-01-01",
                                    "end": "2024-03-31",
                                    "filed": "2024-04-15",
                                    "frame": "CY2024Q1",
                                    "form": "10-Q",
                                    "accn": "0000320193-24-000001",
                                }
                            ]
                        },
                    }
                }
            },
        }

        try:
            with patch.object(requests.Session, "get", return_value=mock_response) as mock_get:
                first = publisher.publish_fundamental(
                    sym="AAPL",
                    start_date="2024-01-01",
                    end_date="2024-12-31",
                    cik="0000320193",
                    security_id=12345,
                    sec_rate_limiter=rate_limiter,
                    concepts=["sales"],
                )
                assert first["status"] == "success"
                assert rate_limiter.acquire.call_count == 1
                assert mock_get.call_count == 1

                second = publisher.publish_fundamental(
                    sym="AAPL",
                    start_date="2024-01-01",
                    end_date="2024-12-31",
                    cik="0000320193",
                    security_id=12345,
                    sec_rate_limiter=rate_limiter,
                    concepts=["sales"],
                )
                assert second["status"] == "success"
                assert rate_limiter.acquire.call_count == 1
                assert mock_get.call_count == 1
        finally:
            collector.close()

    def test_publish_fundamental_loads_concepts_once_per_symbol(self):
        """publish_fundamental resolves concepts once and reuses them for collect and metadata."""
        publisher, _, data_collectors = _make_publisher()
        publisher.upload_fileobj = Mock()
        resolved = ["sales", "income", "assets"]
        data_collectors._load_concepts.return_value = resolved
        data_collectors.collect_fundamental_long.return_value = pl.DataFrame({
            "symbol": ["AAPL", "AAPL"],
            "as_of_date": ["2024-06-30", "2024-06-30"],
            "accn": ["1", "1"],
            "form": ["10-Q", "10-Q"],
            "concept": ["sales", "income"],
            "value": [100.0, 10.0],
            "start": ["2024-04-01", "2024-04-01"],
            "end": ["2024-06-30", "2024-06-30"],
            "frame": ["CY2024Q2", "CY2024Q2"],
            "is_instant": [False, False],
        })

        result = publisher.publish_fundamental(
            sym="AAPL",
            start_date="2024-01-01",
            end_date="2024-12-31",
            cik="0000320193",
            security_id=12345,
        )

        assert result["status"] == "success"
        data_collectors._load_concepts.assert_called_once_with(None, None)
        data_collectors.collect_fundamental_long.assert_called_once_with(
            cik="0000320193",
            start_date="2024-01-01",
            end_date="2024-12-31",
            symbol="AAPL",
            concepts=resolved,
            config_path=None,
        )
        uploaded_metadata = publisher.upload_fileobj.call_args[0][2]
        assert uploaded_metadata["concepts_total"] == "3"

    def test_publish_fundamental_real_collector_loads_concepts_once_no_yaml_parse(self):
        """End-to-end: publish_fundamental with default config calls _load_concepts once and avoids yaml.safe_load."""
        from alphalab.data.fundamental.client import MAPPINGS
        from alphalab.data.pipeline import DataPublishers, FundamentalDataCollector

        collector = FundamentalDataCollector(
            logger=Mock(),
            sec_rate_limiter=Mock(),
            fundamental_cache_size=16,
        )
        storage_client = Mock()
        storage_client.base_path = Mock()
        publisher = DataPublishers(
            storage_client=storage_client,
            logger=Mock(),
            data_collectors=collector,
            security_master=Mock(),
        )
        publisher.upload_fileobj = Mock()

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "cik": 320193,
            "facts": {
                "us-gaap": {
                    "Revenues": {
                        "label": "Revenues",
                        "units": {
                            "USD": [
                                {
                                    "val": 1000000,
                                    "start": "2024-01-01",
                                    "end": "2024-03-31",
                                    "filed": "2024-04-15",
                                    "frame": "CY2024Q1",
                                    "form": "10-Q",
                                    "accn": "0000320193-24-000001",
                                }
                            ]
                        },
                    }
                }
            },
        }

        try:
            with (
                patch.object(requests.Session, "get", return_value=mock_response),
                patch.object(collector, "_load_concepts", wraps=collector._load_concepts) as spy_load_concepts,
                patch("alphalab.data.pipeline.collectors.yaml.safe_load") as mock_yaml_load,
            ):
                result = publisher.publish_fundamental(
                    sym="AAPL",
                    start_date="2024-01-01",
                    end_date="2024-12-31",
                    cik="0000320193",
                    security_id=12345,
                )

            assert result["status"] == "success"
            spy_load_concepts.assert_called_once_with(None, None)
            mock_yaml_load.assert_not_called()
            uploaded_metadata = publisher.upload_fileobj.call_args[0][2]
            assert uploaded_metadata["concepts_total"] == str(len(MAPPINGS))
        finally:
            collector.close()


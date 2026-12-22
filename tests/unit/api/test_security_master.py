"""Tests for SecurityMaster."""

from datetime import date
from pathlib import Path

import polars as pl
import pytest

from alphalab.api.data.security_master import SecurityMaster
from alphalab.api.backend import StorageBackend


@pytest.fixture
def storage(test_data_dir: Path) -> StorageBackend:
    """Create storage backend with local test data."""
    return StorageBackend(data_path=test_data_dir)


@pytest.fixture
def security_master(storage: StorageBackend) -> SecurityMaster:
    """Create SecurityMaster."""
    return SecurityMaster(storage)


class TestResolve:
    """Symbol resolution tests."""

    def test_resolve_by_symbol(self, security_master: SecurityMaster) -> None:
        """Test resolving by symbol."""
        info = security_master.resolve("AAPL")
        assert info is not None
        assert info.symbol == "AAPL"
        assert info.security_id == "SEC001"
        assert info.company == "Apple Inc"

    def test_resolve_by_security_id(self, security_master: SecurityMaster) -> None:
        """Test resolving by security_id."""
        info = security_master.resolve("SEC002")
        assert info is not None
        assert info.symbol == "MSFT"

    def test_resolve_by_cik(self, security_master: SecurityMaster) -> None:
        """Test resolving by CIK."""
        info = security_master.resolve("0000789019")
        assert info is not None
        assert info.symbol == "MSFT"

    def test_resolve_missing(self, security_master: SecurityMaster) -> None:
        """Test resolving nonexistent symbol."""
        info = security_master.resolve("INVALID")
        assert info is None

    def test_resolve_point_in_time(self, security_master: SecurityMaster) -> None:
        """Test point-in-time resolution."""
        # GOOGL started 2004-08-19
        info_before = security_master.resolve("GOOGL", as_of=date(2004, 1, 1))
        assert info_before is None

        info_after = security_master.resolve("GOOGL", as_of=date(2005, 1, 1))
        assert info_after is not None
        assert info_after.symbol == "GOOGL"


class TestGetBySecurityId:
    """Tests for get_by_security_id method."""

    def test_get_by_security_id(self, security_master: SecurityMaster) -> None:
        """Test getting security by security_id."""
        info = security_master.get_by_security_id("SEC001")
        assert info is not None
        assert info.security_id == "SEC001"
        assert info.symbol == "AAPL"

    def test_get_by_security_id_not_found(self, security_master: SecurityMaster) -> None:
        """Test getting nonexistent security_id."""
        info = security_master.get_by_security_id("NONEXISTENT")
        assert info is None


class TestBatchResolve:
    """Batch resolution tests."""

    def test_resolve_batch(self, security_master: SecurityMaster) -> None:
        """Test batch symbol resolution."""
        result = security_master.resolve_batch(["AAPL", "MSFT", "INVALID"])

        assert "AAPL" in result
        assert "MSFT" in result
        assert "INVALID" in result

        assert result["AAPL"] is not None
        assert result["MSFT"] is not None
        assert result["INVALID"] is None


class TestSearch:
    """Search functionality tests."""

    def test_search_by_symbol(self, security_master: SecurityMaster) -> None:
        """Test searching by partial symbol."""
        results = security_master.search("AA")
        assert len(results) >= 1
        assert any(r.symbol == "AAPL" for r in results)

    def test_search_by_company(self, security_master: SecurityMaster) -> None:
        """Test searching by company name."""
        results = security_master.search("Microsoft")
        assert len(results) >= 1
        assert any(r.symbol == "MSFT" for r in results)

    def test_search_limit(self, security_master: SecurityMaster) -> None:
        """Test search result limit."""
        results = security_master.search("", limit=2)
        assert len(results) <= 2


class TestSymbolChanges:
    """Tests for symbol changes over time."""

    def test_symbol_change_history(self, test_data_dir: Path) -> None:
        """Test security with symbol change."""
        # Create security master with symbol change
        security_master_df = pl.DataFrame({
            "security_id": ["SEC100", "SEC100"],
            "symbol": ["OLD_SYM", "NEW_SYM"],
            "company": ["Test Company", "Test Company"],
            "cik": ["0001234567", "0001234567"],
            "start_date": [date(2020, 1, 1), date(2023, 1, 1)],
            "end_date": [date(2022, 12, 31), None],
        })

        # Write to test directory
        sm_path = test_data_dir / "data" / "meta" / "master" / "security_master.parquet"
        security_master_df.write_parquet(sm_path)

        # Create fresh security master
        storage = StorageBackend(data_path=test_data_dir)
        sm = SecurityMaster(storage)

        # Resolve at different points in time
        old_info = sm.resolve("OLD_SYM", as_of=date(2021, 6, 1))
        assert old_info is not None
        assert old_info.symbol == "OLD_SYM"

        new_info = sm.resolve("NEW_SYM", as_of=date(2024, 1, 1))
        assert new_info is not None
        assert new_info.symbol == "NEW_SYM"

        # Same security_id
        assert old_info.security_id == new_info.security_id


def _linear_resolve(
    sm: SecurityMaster,
    df: pl.DataFrame,
    identifier: str,
    as_of: date | None = None,
    today: date | None = None,
):
    """Reference linear-scan implementation matching original SecurityMaster.resolve."""
    from datetime import timedelta
    from alphalab.api.data.security_master import _active_on

    pit_filter = _active_on(as_of) if as_of is not None else None

    for col in ["symbol", "security_id", "cik"]:
        if col not in df.columns:
            continue
        matches = df.filter(pl.col(col).cast(pl.Utf8) == identifier)
        if len(matches) == 0:
            continue
        if len(matches) == 1 and as_of is None:
            return sm._to_security_info(matches.row(0, named=True))
        if pit_filter is None:
            ref_today = today or date.today()
            pit_filter = _active_on(ref_today - timedelta(days=1))
        pit = matches.filter(pit_filter)
        if len(pit) > 0:
            return sm._to_security_info(pit.row(0, named=True))

    return None


def _make_sm(tmp_path: Path, df: pl.DataFrame) -> SecurityMaster:
    sm_dir = tmp_path / "data" / "meta" / "master"
    sm_dir.mkdir(parents=True, exist_ok=True)
    df.write_parquet(sm_dir / "security_master.parquet")
    return SecurityMaster(StorageBackend(data_path=tmp_path))


class TestIndexedEquivalenceAndEdgeCases:
    """Point-in-time equivalence tests against original linear-scan semantics."""

    def test_pit_equivalence_across_boundaries_history_and_fallback(
        self, tmp_path: Path
    ) -> None:
        """Verify indexed resolve matches linear scan across all PIT cases."""
        df = pl.DataFrame({
            "security_id": [101, 102, 103, 103, 104, 105],
            "symbol": ["SINGLE", "REUSE", "REUSE", "REBRAND", "105", None],
            "company": [
                "Single Co",
                "Old Reuse Co",
                "New Reuse Co",
                "New Reuse Co",
                "Expired Sym Co",
                "Null Sym Co",
            ],
            "cik": ["0000000101", "0000000102", "0000000103", "0000000103", "0000000104", "0000000105"],
            "start_date": [
                date(2020, 1, 1),
                date(2015, 1, 1),
                date(2020, 1, 1),
                date(2023, 1, 1),
                date(2010, 1, 1),
                date(2020, 1, 1),
            ],
            "end_date": [
                date(2021, 12, 31),
                date(2019, 12, 31),
                date(2022, 12, 31),
                None,
                date(2018, 12, 31),
                None,
            ],
        })
        sm = _make_sm(tmp_path, df)

        identifiers = [
            "SINGLE",
            "REUSE",
            "REBRAND",
            "105",  # matches expired symbol on row 4, falls back to active security_id on row 5
            "103",  # multi-row security_id
            "0000000103",  # multi-row cik
            "0000000105",  # row with null symbol
            "None",  # must NOT match null symbol
            "MISSING",
        ]
        dates: list[date | None] = [
            None,
            date(2014, 12, 31),
            date(2015, 1, 1),
            date(2018, 12, 31),
            date(2019, 12, 31),
            date(2020, 1, 1),
            date(2021, 12, 31),
            date(2022, 1, 1),
            date(2022, 12, 31),
            date(2023, 1, 1),
            date(2025, 6, 1),
        ]

        for ident in identifiers:
            for as_of in dates:
                expected = _linear_resolve(sm, df, ident, as_of=as_of)
                actual = sm.resolve(ident, as_of=as_of)
                assert actual == expected, f"Mismatch for ident={ident!r}, as_of={as_of!r}"

        # Explicit check: fallback from inactive symbol "105" to active security_id "105"
        fallback = sm.resolve("105", as_of=date(2022, 6, 1))
        assert fallback is not None
        assert fallback.security_id == "105"
        assert fallback.company == "Null Sym Co"

        # Single-match with as_of=None returns even if end_date is in the past
        single_no_date = sm.resolve("SINGLE", as_of=None)
        assert single_no_date is not None
        assert single_no_date.security_id == "101"

        # get_by_security_id returns first matching row without date filtering (works with Int64)
        first_103 = sm.get_by_security_id("103")
        assert first_103 is not None
        assert first_103.symbol == "REUSE"

    def test_missing_optional_columns(self, tmp_path: Path) -> None:
        """Verify resolve and get_by_security_id handle missing cik or symbol columns."""
        # Missing cik column
        df_no_cik = pl.DataFrame({
            "security_id": ["SEC1"],
            "symbol": ["ABC"],
            "company": ["ABC Corp"],
            "start_date": [date(2020, 1, 1)],
            "end_date": [None],
        })
        sm_no_cik = _make_sm(tmp_path / "no_cik", df_no_cik)
        info = sm_no_cik.resolve("ABC")
        assert info is not None
        assert info.cik is None
        assert sm_no_cik.resolve("0000000001") is None

        # Missing symbol column
        df_no_sym = pl.DataFrame({
            "security_id": ["SEC2"],
            "company": ["No Sym Corp"],
            "cik": ["0000000002"],
            "start_date": [date(2020, 1, 1)],
            "end_date": [None],
        })
        sm_no_sym = _make_sm(tmp_path / "no_sym", df_no_sym)
        by_sid = sm_no_sym.resolve("SEC2")
        assert by_sid is not None
        assert by_sid.security_id == "SEC2"
        by_cik = sm_no_sym.resolve("0000000002")
        assert by_cik is not None
        assert by_cik.security_id == "SEC2"

    def test_lazy_index_build_on_first_lookup(self, test_data_dir: Path) -> None:
        """Constructing SecurityMaster does not load parquet or build indexes."""
        from unittest.mock import patch

        storage = StorageBackend(data_path=test_data_dir)
        with patch.object(storage, "read_parquet", wraps=storage.read_parquet) as spy:
            sm = SecurityMaster(storage)
            assert sm._df is None
            assert sm._indexes is None
            assert spy.call_count == 0

            # First lookup triggers load + index build once
            assert sm.resolve("AAPL") is not None
            assert spy.call_count == 1
            assert sm._indexes is not None

            # Subsequent lookups reuse cached indexes
            assert sm.resolve("MSFT") is not None
            assert sm.get_by_security_id("SEC001") is not None
            assert spy.call_count == 1

    def test_today_not_cached_across_calls(self, tmp_path: Path) -> None:
        """date.today() is evaluated fresh on every as_of=None PIT lookup."""
        from unittest.mock import patch
        import alphalab.api.data.security_master as sm_mod

        df = pl.DataFrame({
            "security_id": ["S1", "S2"],
            "symbol": ["DUP", "DUP"],
            "company": ["First Co", "Second Co"],
            "cik": ["0001", "0002"],
            "start_date": [date(2020, 1, 1), date(2024, 1, 1)],
            "end_date": [date(2023, 12, 31), None],
        })
        sm = _make_sm(tmp_path, df)

        class _FakeDate(date):
            _current = date(2023, 6, 2)

            @classmethod
            def today(cls) -> date:
                return cls._current

        with patch.object(sm_mod, "date", _FakeDate):
            first = sm.resolve("DUP")
            assert first is not None
            assert first.security_id == "S1"

            _FakeDate._current = date(2024, 6, 2)
            second = sm.resolve("DUP")
            assert second is not None
            assert second.security_id == "S2"


class TestPerformanceRegression:
    """Regression guard ensuring indexed batch resolution stays far below linear-scan latency."""

    def test_resolve_3000_symbols_fast_on_seed_master(self, tmp_path: Path) -> None:
        """Resolving 3,000 active symbols on the bundled seed master must stay well under 200 ms."""
        import time

        seed_path = (
            Path(__file__).resolve().parents[3]
            / "src"
            / "alphalab"
            / "data"
            / "_seed"
            / "security_master.parquet"
        )
        assert seed_path.exists(), f"Seed security master missing at {seed_path}"

        df = pl.read_parquet(seed_path)
        as_of = date(2024, 1, 2)
        active = df.filter(
            (pl.col("start_date") <= as_of)
            & (pl.col("end_date").is_null() | (pl.col("end_date") >= as_of))
        )
        symbols = active["symbol"].drop_nulls().unique(maintain_order=True).to_list()[:3000]
        assert len(symbols) == 3000

        sm = _make_sm(tmp_path, df)
        # Warm lazy load + index build once
        sm._load()

        t0 = time.perf_counter()
        resolved = sm.resolve_batch(symbols, as_of=as_of)
        elapsed = time.perf_counter() - t0

        assert sum(v is not None for v in resolved.values()) == 3000
        # Linear scan baseline is >2.3s; indexed lookup is ~5ms (allow generous 0.2s CI headroom)
        assert elapsed < 0.2, f"resolve_batch(3000) took {elapsed:.4f}s (expected < 0.2s)"

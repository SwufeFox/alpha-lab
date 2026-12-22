"""Security master lookup with point-in-time resolution."""

from datetime import date, timedelta

import polars as pl

from alphalab.api.backend import StorageBackend
from alphalab.api.types import SecurityInfo


def _active_on(as_of: date) -> pl.Expr:
    return (pl.col("start_date") <= as_of) & (
        pl.col("end_date").is_null() | (pl.col("end_date") >= as_of)
    )


_INDEX_COLUMNS = ("symbol", "security_id", "cik")


class SecurityMaster:
    """Point-in-time security master lookup.

    Resolves symbols, CIKs, or security IDs to SecurityInfo at a given date,
    handling symbol changes and corporate actions.
    """

    SECURITY_MASTER_PATH = "data/meta/master/security_master.parquet"

    def __init__(self, storage: StorageBackend) -> None:
        self._storage = storage
        self._df: pl.DataFrame | None = None
        self._indexes: dict[str, dict[str, list[SecurityInfo]]] | None = None

    def _load(self) -> pl.DataFrame:
        """Load security master with in-memory caching and lazy index build."""
        if self._df is None:
            self._df = self._storage.read_parquet(self.SECURITY_MASTER_PATH)
        if self._indexes is None:
            self._indexes = self._build_indexes(self._df)
        return self._df

    @staticmethod
    def _build_indexes(df: pl.DataFrame) -> dict[str, dict[str, list[SecurityInfo]]]:
        """Build in-memory hash indexes by symbol, security_id, and cik.

        Skips null keys and preserves original DataFrame row order for each key.
        """
        cols = set(df.columns)
        n = len(df)

        def _str_col(name: str) -> list[str | None]:
            if name not in cols:
                return [None] * n
            series = df[name]
            if series.dtype != pl.Utf8:
                series = series.cast(pl.Utf8)
            return series.to_list()

        has_sid = "security_id" in cols
        has_sym = "symbol" in cols
        has_company = "company" in cols
        has_cik = "cik" in cols

        sids = _str_col("security_id")
        syms = _str_col("symbol")
        companies = _str_col("company")
        ciks = _str_col("cik")
        start_dates = df["start_date"].to_list() if "start_date" in cols else [None] * n
        end_dates = df["end_date"].to_list() if "end_date" in cols else [None] * n
        exchanges = _str_col("exchange")
        sectors = _str_col("sector")
        industries = _str_col("industry")
        subindustries = _str_col("subindustry")

        indexes: dict[str, dict[str, list[SecurityInfo]]] = {}
        sym_idx: dict[str, list[SecurityInfo]] | None = {} if has_sym else None
        sid_idx: dict[str, list[SecurityInfo]] | None = {} if has_sid else None
        cik_idx: dict[str, list[SecurityInfo]] | None = {} if has_cik else None

        if sym_idx is not None:
            indexes["symbol"] = sym_idx
        if sid_idx is not None:
            indexes["security_id"] = sid_idx
        if cik_idx is not None:
            indexes["cik"] = cik_idx

        for sid, sym, company, cik, sd, ed, exch, sec, ind, sub in zip(
            sids,
            syms,
            companies,
            ciks,
            start_dates,
            end_dates,
            exchanges,
            sectors,
            industries,
            subindustries,
        ):
            info = SecurityInfo(
                security_id=sid if sid is not None else ("None" if has_sid else ""),
                symbol=sym if sym is not None else ("None" if has_sym else ""),
                company=company if company is not None else ("None" if has_company else ""),
                cik=cik,
                start_date=sd,  # type: ignore[arg-type]
                end_date=ed,  # type: ignore[arg-type]
                exchange=exch,
                sector=sec,
                industry=ind,
                subindustry=sub,
            )

            if sym_idx is not None and sym is not None:
                sym_idx.setdefault(sym, []).append(info)
            if sid_idx is not None and sid is not None:
                sid_idx.setdefault(sid, []).append(info)
            if cik_idx is not None and cik is not None:
                cik_idx.setdefault(cik, []).append(info)

        return indexes

    def _to_security_info(self, row: dict[str, object]) -> SecurityInfo:
        """Convert row dict to SecurityInfo."""
        return SecurityInfo(
            security_id=str(row["security_id"]),
            symbol=str(row["symbol"]),
            company=str(row["company"]),
            cik=str(row["cik"]) if row.get("cik") is not None else None,
            start_date=row["start_date"],  # type: ignore[arg-type]
            end_date=row["end_date"] if row.get("end_date") is not None else None,  # type: ignore[arg-type]
            exchange=str(row["exchange"]) if row.get("exchange") is not None else None,
            sector=str(row["sector"]) if row.get("sector") is not None else None,
            industry=str(row["industry"]) if row.get("industry") is not None else None,
            subindustry=str(row["subindustry"]) if row.get("subindustry") is not None else None,
        )

    def resolve(
        self,
        identifier: str,
        as_of: date | None = None,
    ) -> SecurityInfo | None:
        """Resolve identifier to SecurityInfo with smart date handling.

        If the identifier matches a single row, returns it immediately (no date needed).
        If multiple rows match, applies point-in-time filtering.

        Args:
            identifier: Symbol, CIK, or security_id
            as_of: Date for point-in-time lookup (default: yesterday)

        Returns:
            SecurityInfo if found, None otherwise
        """
        self._load()
        assert self._indexes is not None

        target_date: date | None = as_of

        for col in _INDEX_COLUMNS:
            index = self._indexes.get(col)
            if index is None:
                continue
            candidates = index.get(identifier)
            if not candidates:
                continue
            # Single row + no explicit as_of → skip PIT
            if len(candidates) == 1 and as_of is None:
                return candidates[0]
            # Apply point-in-time filter
            if target_date is None:
                target_date = date.today() - timedelta(days=1)
            for info in candidates:
                if (
                    info.start_date is not None
                    and info.start_date <= target_date
                    and (info.end_date is None or info.end_date >= target_date)
                ):
                    return info

        return None

    def resolve_batch(
        self,
        identifiers: list[str],
        as_of: date | None = None,
    ) -> dict[str, SecurityInfo | None]:
        """Resolve multiple identifiers.

        Args:
            identifiers: List of symbols, CIKs, etc.
            as_of: Date for point-in-time lookup

        Returns:
            Dict mapping identifier to SecurityInfo (or None if not found)
        """
        return {ident: self.resolve(ident, as_of) for ident in identifiers}

    def get_by_security_id(self, security_id: str) -> SecurityInfo | None:
        """Get security by internal ID (no date filtering)."""
        self._load()
        assert self._indexes is not None
        index = self._indexes.get("security_id")
        if index is None:
            return None
        candidates = index.get(str(security_id))
        if candidates:
            return candidates[0]
        return None

    def search(
        self,
        query: str,
        as_of: date | None = None,
        limit: int = 10,
    ) -> list[SecurityInfo]:
        """Search securities by partial match on symbol or company name.

        Args:
            query: Search string
            as_of: Date for point-in-time lookup
            limit: Max results to return

        Returns:
            List of matching SecurityInfo
        """
        df = self._load()
        as_of = as_of or date.today() - timedelta(days=1)

        query_lower = query.lower()

        result = df.filter(
            _active_on(as_of)
            & (
                pl.col("symbol").str.to_lowercase().str.contains(query_lower)
                | pl.col("company").str.to_lowercase().str.contains(query_lower)
            )
        ).head(limit)

        return [self._to_security_info(row) for row in result.iter_rows(named=True)]

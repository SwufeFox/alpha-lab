"""FINRA RegSHO CNMS daily short sale volume HTTP client and parser.

Public endpoint (no API key required):
    https://cdn.finra.org/equity/regsho/daily/CNMSshvolYYYYMMDD.txt

Each file is pipe-delimited with header:
    Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market
and a trailing integer line-count footer. Note that FINRA reports fractional
share volumes (e.g. ``73441.922870``), so volume fields are parsed as Float64.

Point-in-time alignment:
    FINRA publishes CNMS daily short volume after the close on trade date ``T``.
    Records align strictly on trade date ``T`` with no forward-fill.
"""

from __future__ import annotations

import datetime as dt
import logging
import math
from collections.abc import Collection, Iterable
from pathlib import Path

import polars as pl
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from alphalab.data._utils.rate_limiter import RateLimiter

FINRA_CNMS_URL_TEMPLATE = "https://cdn.finra.org/equity/regsho/daily/CNMSshvol{yyyymmdd}.txt"

SHORT_VOLUME_SCHEMA: dict[str, pl.DataType] = {
    "date": pl.Date,
    "symbol": pl.String,
    "short_vol": pl.Float64,
    "short_exempt_vol": pl.Float64,
    "total_vol": pl.Float64,
    "market": pl.String,
}


def empty_short_volume_df() -> pl.DataFrame:
    """Return an empty long-format DataFrame with canonical FINRA schema."""
    return pl.DataFrame(schema=SHORT_VOLUME_SCHEMA)


def _parse_yyyymmdd(raw: str) -> dt.date | None:
    s = raw.strip()
    if len(s) != 8 or not s.isdigit():
        return None
    try:
        return dt.date(int(s[:4]), int(s[4:6]), int(s[6:8]))
    except ValueError:
        return None


def _parse_nonneg_float(raw: str) -> float | None:
    try:
        val = float(raw)
    except ValueError:
        return None
    if not math.isfinite(val) or val < 0.0:
        return None
    return val


def parse_cnms_text(
    text: str,
    symbols: Collection[str] | None = None,
) -> pl.DataFrame:
    """Parse a raw FINRA CNMS daily short-volume file into a canonical DataFrame.

    Skips the header line, blank lines, and FINRA's trailing record-count footer.
    Aggregates duplicate ``(date, symbol)`` rows by summing volumes defensively.
    """
    symbol_filter = {s.strip().upper() for s in symbols} if symbols is not None else None
    rows: list[tuple[dt.date, str, float, float, float, str]] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or "|" not in line:
            continue
        parts = line.split("|")
        if len(parts) < 5:
            continue
        # Header line starts with "Date"
        if parts[0].strip().lower() == "date":
            continue
        trade_date = _parse_yyyymmdd(parts[0])
        if trade_date is None:
            continue
        symbol = parts[1].strip().upper()
        if not symbol:
            continue
        if symbol_filter is not None and symbol not in symbol_filter:
            continue

        short_vol = _parse_nonneg_float(parts[2])
        short_exempt_vol = _parse_nonneg_float(parts[3])
        total_vol = _parse_nonneg_float(parts[4])
        if short_vol is None or short_exempt_vol is None or total_vol is None:
            continue
        market = parts[5].strip() if len(parts) > 5 else ""
        rows.append((trade_date, symbol, short_vol, short_exempt_vol, total_vol, market))

    if not rows:
        return empty_short_volume_df()

    df = pl.DataFrame(
        rows,
        schema=SHORT_VOLUME_SCHEMA,
        orient="row",
    )
    # Defensively aggregate duplicate (date, symbol) rows if present
    return (
        df.group_by(["date", "symbol"])
        .agg(
            pl.col("short_vol").sum().cast(pl.Float64),
            pl.col("short_exempt_vol").sum().cast(pl.Float64),
            pl.col("total_vol").sum().cast(pl.Float64),
            pl.col("market").first(),
        )
        .sort(["date", "symbol"])
    )


class FinraShortVolumeClient:
    """HTTP client for FINRA RegSHO CNMS daily short-sale volume files."""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        rate_limiter: RateLimiter | None = None,
        max_rate: float = 5.0,
        timeout: tuple[float, float] = (10.0, 30.0),
        session: requests.Session | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.rate_limiter = rate_limiter if rate_limiter is not None else RateLimiter(max_rate=max_rate)
        self.timeout = timeout
        self.logger = logger or logging.getLogger(__name__)
        self._owns_session = session is None
        self.session = session if session is not None else self._create_session()

    @staticmethod
    def _create_session() -> requests.Session:
        session = requests.Session()
        retry = Retry(
            total=3,
            backoff_factor=1.5,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET"],
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=8, pool_maxsize=16)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        return session

    def close(self) -> None:
        if self._owns_session:
            self.session.close()

    def __enter__(self) -> FinraShortVolumeClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    @staticmethod
    def _coerce_date(day: dt.date | str) -> dt.date:
        if isinstance(day, dt.date) and not isinstance(day, dt.datetime):
            return day
        s = str(day).strip()
        if len(s) == 8 and s.isdigit():
            return dt.date(int(s[:4]), int(s[4:6]), int(s[6:8]))
        return dt.date.fromisoformat(s)

    def fetch_day_raw(self, day: dt.date | str) -> str | None:
        """Fetch raw FINRA CNMS text for a single date.

        Returns ``None`` on weekends, market holidays (HTTP 403/404), or empty responses.
        """
        trade_date = self._coerce_date(day)
        if trade_date.weekday() >= 5:
            return None

        yyyymmdd = trade_date.strftime("%Y%m%d")
        cache_path = (
            self.cache_dir / f"CNMSshvol{yyyymmdd}.txt"
            if self.cache_dir is not None
            else None
        )
        if cache_path is not None and cache_path.is_file():
            return cache_path.read_text(encoding="utf-8", errors="replace")

        url = FINRA_CNMS_URL_TEMPLATE.format(yyyymmdd=yyyymmdd)
        if self.rate_limiter is not None:
            self.rate_limiter.acquire()

        resp = self.session.get(url, timeout=self.timeout)
        if resp.status_code in (403, 404):
            self.logger.debug(f"FINRA CNMS file unavailable for {trade_date} (HTTP {resp.status_code})")
            return None
        resp.raise_for_status()
        text = resp.text
        if cache_path is not None and text:
            cache_path.write_text(text, encoding="utf-8")
        return text

    def fetch_day(
        self,
        day: dt.date | str,
        symbols: Collection[str] | None = None,
    ) -> pl.DataFrame:
        """Fetch and parse FINRA CNMS daily short-sale volume for one date."""
        text = self.fetch_day_raw(day)
        if not text:
            return empty_short_volume_df()
        return parse_cnms_text(text, symbols=symbols)

    def fetch_dates(
        self,
        dates: Iterable[dt.date | str],
        symbols: Collection[str] | None = None,
    ) -> pl.DataFrame:
        """Fetch and concatenate FINRA CNMS daily data across an iterable of dates."""
        frames: list[pl.DataFrame] = []
        for day in dates:
            df = self.fetch_day(day, symbols=symbols)
            if len(df) > 0:
                frames.append(df)
        if not frames:
            return empty_short_volume_df()
        return pl.concat(frames, how="vertical").sort(["date", "symbol"])

    def fetch_range(
        self,
        start_date: dt.date | str,
        end_date: dt.date | str,
        symbols: Collection[str] | None = None,
    ) -> pl.DataFrame:
        """Fetch FINRA CNMS daily data for all weekdays in ``[start_date, end_date]``."""
        start = self._coerce_date(start_date)
        end = self._coerce_date(end_date)
        if end < start:
            return empty_short_volume_df()
        days: list[dt.date] = []
        cur = start
        while cur <= end:
            if cur.weekday() < 5:
                days.append(cur)
            cur += dt.timedelta(days=1)
        return self.fetch_dates(days, symbols=symbols)

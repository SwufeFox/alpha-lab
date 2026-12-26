"""SEC EDGAR submissions client, Form 4 XML parser, and Form 8-K item extractor.

Endpoints (free public SEC EDGAR API, compliant User-Agent & <= 8 req/sec):
    - https://data.sec.gov/submissions/CIK{cik:010d}.json
    - https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accn_nodash}/{raw_xml}

Point-in-time discipline:
    EVERY Form 4 transaction and Form 8-K event is aligned strictly on SEC
    ``filingDate`` (never ``transactionDate`` or ``reportDate``), preventing
    reporting-delay look-ahead bias.
"""

from __future__ import annotations

import datetime as dt
import logging
import math
import os
import re
import xml.etree.ElementTree as ET
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from alphalab.data._utils.rate_limiter import RateLimiter

SEC_SUBMISSIONS_URL_TEMPLATE = "https://data.sec.gov/submissions/CIK{cik_padded}.json"
SEC_SUBMISSIONS_FILE_URL_TEMPLATE = "https://data.sec.gov/submissions/{filename}"
SEC_ARCHIVE_URL_TEMPLATE = "https://www.sec.gov/Archives/edgar/data/{cik_int}/{accn_nodash}/{doc}"

DEFAULT_SEC_USER_AGENT = "AlphaLabResearch research@alphalab.local"

_UNSAFE_XML_PATTERN = re.compile(r"<!\s*(DOCTYPE|ENTITY)\b", re.IGNORECASE)
_ITEM_SPLIT_PATTERN = re.compile(r"[\s,;]+")

FORM4_SCHEMA: dict[str, pl.DataType] = {
    "cik": pl.String,
    "symbol": pl.String,
    "security_id": pl.String,
    "filing_date": pl.Date,
    "transaction_date": pl.Date,
    "accn": pl.String,
    "owner_name": pl.String,
    "officer_title": pl.String,
    "is_officer": pl.Boolean,
    "is_director": pl.Boolean,
    "is_ten_percent_owner": pl.Boolean,
    "is_10b5_1": pl.Boolean,
    "transaction_code": pl.String,
    "acquired_disposed": pl.String,
    "shares": pl.Float64,
    "price": pl.Float64,
    "usd_value": pl.Float64,
}

FORM8K_SCHEMA: dict[str, pl.DataType] = {
    "cik": pl.String,
    "symbol": pl.String,
    "security_id": pl.String,
    "filing_date": pl.Date,
    "report_date": pl.Date,
    "accn": pl.String,
    "form": pl.String,
    "items": pl.String,
    "item_2_02": pl.Boolean,
    "item_1_01": pl.Boolean,
    "item_5_02": pl.Boolean,
    "item_2_05": pl.Boolean,
}


def empty_form4_df() -> pl.DataFrame:
    return pl.DataFrame(schema=FORM4_SCHEMA)


def empty_form8k_df() -> pl.DataFrame:
    return pl.DataFrame(schema=FORM8K_SCHEMA)


@dataclass(frozen=True, slots=True)
class Form4Transaction:
    cik: str
    symbol: str
    security_id: str
    filing_date: dt.date
    transaction_date: dt.date | None
    accn: str
    owner_name: str
    officer_title: str
    is_officer: bool
    is_director: bool
    is_ten_percent_owner: bool
    is_10b5_1: bool
    transaction_code: str
    acquired_disposed: str
    shares: float
    price: float
    usd_value: float


def _strip_ns(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _find_child(elem: ET.Element, name: str) -> ET.Element | None:
    for child in elem:
        if _strip_ns(child.tag) == name:
            return child
    return None


def _find_path_text(elem: ET.Element, *path: str) -> str:
    cur: ET.Element | None = elem
    for part in path:
        if cur is None:
            return ""
        cur = _find_child(cur, part)
    if cur is None or cur.text is None:
        return ""
    return cur.text.strip()


def _parse_bool(raw: str) -> bool:
    return raw.strip().lower() in ("1", "true", "yes")


def _parse_iso_date(raw: str) -> dt.date | None:
    s = raw.strip()
    if not s:
        return None
    # Some older SEC filings append timezone or time after YYYY-MM-DD
    s = s[:10]
    try:
        return dt.date.fromisoformat(s)
    except ValueError:
        return None


def _parse_pos_float(raw: str) -> float | None:
    s = raw.strip()
    if not s:
        return None
    try:
        val = float(s)
    except ValueError:
        return None
    if not math.isfinite(val) or val <= 0.0:
        return None
    return val


def resolve_raw_form4_url(cik: str | int, accn: str, primary_document: str) -> str:
    """Resolve the raw XML URL for a Form 4 filing.

    SEC submissions JSON frequently prefixes ``primaryDocument`` with an XSLT
    rendering directory such as ``xslF345X06/form4.xml``. Stripping that
    leading ``xsl.../`` prefix returns the raw machine-readable XML document.
    """
    cik_int = int(str(cik).strip())
    accn_nodash = accn.strip().replace("-", "")
    doc = primary_document.strip().lstrip("/")
    if "/" in doc:
        first, rest = doc.split("/", 1)
        if first.lower().startswith("xsl") and rest:
            doc = rest
    return SEC_ARCHIVE_URL_TEMPLATE.format(
        cik_int=cik_int,
        accn_nodash=accn_nodash,
        doc=doc,
    )


def parse_form4_xml(
    xml_text: str,
    filing_date: dt.date | str,
    accn: str,
    cik: str,
    symbol: str | None = None,
    security_id: str | None = None,
    allowed_codes: Collection[str] = ("P", "S"),
) -> list[Form4Transaction]:
    """Parse raw SEC Form 4 XML into structured open-market transaction records.

    Security:
        Rejects XML containing ``<!DOCTYPE`` or ``<!ENTITY`` declarations to
        prevent XXE and entity-expansion attacks.
    PIT alignment:
        ``filing_date`` (from SEC submissions metadata) is recorded as the
        canonical PIT date; ``transaction_date`` is metadata only.
    """
    if not xml_text or not xml_text.strip():
        return []
    if _UNSAFE_XML_PATTERN.search(xml_text):
        raise ValueError("Unsafe XML declaration (DOCTYPE/ENTITY) rejected in Form 4 XML")

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise ValueError(f"Malformed Form 4 XML for {accn}: {exc}") from exc

    f_date = (
        filing_date
        if isinstance(filing_date, dt.date) and not isinstance(filing_date, dt.datetime)
        else dt.date.fromisoformat(str(filing_date)[:10])
    )
    cik_padded = str(int(str(cik).strip())).zfill(10)

    issuer_symbol = _find_path_text(root, "issuer", "issuerTradingSymbol").upper()
    resolved_symbol = (symbol or issuer_symbol or "").strip().upper()
    resolved_sid = str(security_id) if security_id is not None else (resolved_symbol or cik_padded)

    is_officer = False
    is_director = False
    is_ten_pct = False
    owner_name = ""
    officer_title = ""

    for child in root:
        if _strip_ns(child.tag) != "reportingOwner":
            continue
        if not owner_name:
            owner_name = _find_path_text(child, "reportingOwnerId", "rptOwnerName")
        rel = _find_child(child, "reportingOwnerRelationship")
        if rel is not None:
            is_officer = is_officer or _parse_bool(_find_path_text(rel, "isOfficer"))
            is_director = is_director or _parse_bool(_find_path_text(rel, "isDirector"))
            is_ten_pct = is_ten_pct or _parse_bool(_find_path_text(rel, "isTenPercentOwner"))
            if not officer_title:
                officer_title = _find_path_text(rel, "officerTitle")

    is_10b5_1 = _parse_bool(_find_path_text(root, "aff10b5One"))
    allowed = {c.strip().upper() for c in allowed_codes}

    non_deriv_table = _find_child(root, "nonDerivativeTable")
    if non_deriv_table is None:
        return []

    records: list[Form4Transaction] = []
    for tx in non_deriv_table:
        if _strip_ns(tx.tag) != "nonDerivativeTransaction":
            continue
        code = _find_path_text(tx, "transactionCoding", "transactionCode").upper()
        if code not in allowed:
            continue

        shares = _parse_pos_float(_find_path_text(tx, "transactionAmounts", "transactionShares", "value"))
        price = _parse_pos_float(_find_path_text(tx, "transactionAmounts", "transactionPricePerShare", "value"))
        if shares is None or price is None:
            continue

        usd_value = shares * price
        if not math.isfinite(usd_value) or usd_value <= 0.0:
            continue

        tx_date = _parse_iso_date(_find_path_text(tx, "transactionDate", "value"))
        acq_disp = _find_path_text(tx, "transactionAmounts", "transactionAcquiredDisposedCode", "value").upper()

        records.append(
            Form4Transaction(
                cik=cik_padded,
                symbol=resolved_symbol,
                security_id=resolved_sid,
                filing_date=f_date,
                transaction_date=tx_date,
                accn=accn,
                owner_name=owner_name,
                officer_title=officer_title,
                is_officer=is_officer,
                is_director=is_director,
                is_ten_percent_owner=is_ten_pct,
                is_10b5_1=is_10b5_1,
                transaction_code=code,
                acquired_disposed=acq_disp,
                shares=shares,
                price=price,
                usd_value=usd_value,
            )
        )

    return records


def transactions_to_df(transactions: Iterable[Form4Transaction]) -> pl.DataFrame:
    """Convert Form4Transaction records to a canonical Polars DataFrame."""
    rows = [
        (
            tx.cik,
            tx.symbol,
            tx.security_id,
            tx.filing_date,
            tx.transaction_date,
            tx.accn,
            tx.owner_name,
            tx.officer_title,
            tx.is_officer,
            tx.is_director,
            tx.is_ten_percent_owner,
            tx.is_10b5_1,
            tx.transaction_code,
            tx.acquired_disposed,
            tx.shares,
            tx.price,
            tx.usd_value,
        )
        for tx in transactions
    ]
    if not rows:
        return empty_form4_df()
    return pl.DataFrame(rows, schema=FORM4_SCHEMA, orient="row").sort(
        ["filing_date", "security_id", "accn"]
    )


def parse_8k_items(raw_items: Any) -> set[str]:
    """Normalize SEC submissions ``items`` entry (string or list) into a set of item codes."""
    if raw_items is None:
        return set()
    if isinstance(raw_items, str):
        tokens = _ITEM_SPLIT_PATTERN.split(raw_items.strip())
    elif isinstance(raw_items, Iterable):
        tokens = []
        for entry in raw_items:
            if entry is not None:
                tokens.extend(_ITEM_SPLIT_PATTERN.split(str(entry).strip()))
    else:
        tokens = _ITEM_SPLIT_PATTERN.split(str(raw_items).strip())
    return {tok.strip() for tok in tokens if tok.strip()}


def _iter_submission_blocks(submissions_json: dict[str, Any]) -> list[dict[str, Any]]:
    """Return list of columnar filing blocks from a submissions JSON payload."""
    blocks: list[dict[str, Any]] = []
    if "filings" in submissions_json and isinstance(submissions_json["filings"], dict):
        recent = submissions_json["filings"].get("recent")
        if isinstance(recent, dict) and "form" in recent:
            blocks.append(recent)
        extra = submissions_json["filings"].get("_extra_blocks")
        if isinstance(extra, list):
            for block in extra:
                if isinstance(block, dict) and "form" in block:
                    blocks.append(block)
    elif "form" in submissions_json:
        blocks.append(submissions_json)
    return blocks


def extract_8k_events(
    submissions_json: dict[str, Any],
    cik: str,
    symbol: str | None = None,
    security_id: str | None = None,
    start_date: dt.date | str | None = None,
    end_date: dt.date | str | None = None,
    forms: Collection[str] = ("8-K", "8-K/A"),
) -> pl.DataFrame:
    """Extract Form 8-K corporate events from an SEC submissions JSON payload.

    Strictly indexed on ``filingDate``. Extracts indicator flags for:
    - ``2.02`` Earnings / Results of Operations
    - ``1.01`` Entry into a Material Definitive Agreement
    - ``5.02`` Departure / Election of Directors or Principal Officers
    - ``2.05`` Restructuring / Exit or Disposal Activities
    """
    cik_padded = str(int(str(cik).strip())).zfill(10)
    tickers = submissions_json.get("tickers") or []
    default_sym = str(tickers[0]).strip().upper() if tickers else ""
    resolved_symbol = (symbol or default_sym or "").strip().upper()
    resolved_sid = str(security_id) if security_id is not None else (resolved_symbol or cik_padded)

    start_dt = _parse_iso_date(str(start_date)) if start_date is not None else None
    end_dt = _parse_iso_date(str(end_date)) if end_date is not None else None
    allowed_forms = {f.strip().upper() for f in forms}

    rows: list[tuple[Any, ...]] = []
    seen_accn: set[str] = set()

    for block in _iter_submission_blocks(submissions_json):
        form_list = block.get("form") or []
        filing_dates = block.get("filingDate") or []
        report_dates = block.get("reportDate") or []
        accns = block.get("accessionNumber") or []
        items_list = block.get("items") or []

        n = min(len(form_list), len(filing_dates), len(accns))
        for i in range(n):
            form = str(form_list[i]).strip().upper()
            if form not in allowed_forms:
                continue
            accn = str(accns[i]).strip()
            if accn in seen_accn:
                continue
            f_date = _parse_iso_date(str(filing_dates[i]))
            if f_date is None:
                continue
            if start_dt is not None and f_date < start_dt:
                continue
            if end_dt is not None and f_date > end_dt:
                continue

            seen_accn.add(accn)
            r_date = _parse_iso_date(str(report_dates[i])) if i < len(report_dates) else None
            raw_items = items_list[i] if i < len(items_list) else ""
            item_set = parse_8k_items(raw_items)
            items_norm = ",".join(sorted(item_set))

            rows.append(
                (
                    cik_padded,
                    resolved_symbol,
                    resolved_sid,
                    f_date,
                    r_date,
                    accn,
                    form,
                    items_norm,
                    "2.02" in item_set,
                    "1.01" in item_set,
                    "5.02" in item_set,
                    "2.05" in item_set,
                )
            )

    if not rows:
        return empty_form8k_df()
    return pl.DataFrame(rows, schema=FORM8K_SCHEMA, orient="row").sort(
        ["filing_date", "security_id", "accn"]
    )


class EdgarSubmissionsClient:
    """Rate-limited SEC EDGAR client for submissions JSON, Form 4 XML, and Form 8-K events."""

    def __init__(
        self,
        user_agent: str | None = None,
        cache_dir: str | Path | None = None,
        rate_limiter: RateLimiter | None = None,
        max_rate: float = 8.0,
        timeout: tuple[float, float] = (10.0, 30.0),
        session: requests.Session | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        if max_rate > 8.0 and rate_limiter is None:
            raise ValueError("SEC EDGAR rate limit must not exceed 8.0 req/sec")
        ua = (user_agent or os.getenv("SEC_USER_AGENT") or DEFAULT_SEC_USER_AGENT).strip()
        self.headers = {"User-Agent": ua, "Accept-Encoding": "gzip, deflate"}
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            (self.cache_dir / "submissions").mkdir(parents=True, exist_ok=True)
            (self.cache_dir / "form4").mkdir(parents=True, exist_ok=True)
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
            backoff_factor=2.0,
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

    def __enter__(self) -> EdgarSubmissionsClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _get(self, url: str) -> requests.Response:
        if self.rate_limiter is not None:
            self.rate_limiter.acquire()
        resp = self.session.get(url, headers=self.headers, timeout=self.timeout)
        resp.raise_for_status()
        return resp

    def fetch_submissions(
        self,
        cik: str | int,
        start_date: dt.date | str | None = None,
    ) -> dict[str, Any]:
        """Fetch SEC submissions JSON for ``cik``, loading paginated archive files if needed."""
        cik_padded = str(int(str(cik).strip())).zfill(10)
        cache_path = (
            self.cache_dir / "submissions" / f"CIK{cik_padded}.json"
            if self.cache_dir is not None
            else None
        )
        if cache_path is not None and cache_path.is_file():
            import json
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
        else:
            url = SEC_SUBMISSIONS_URL_TEMPLATE.format(cik_padded=cik_padded)
            resp = self._get(url)
            payload = resp.json()
            if cache_path is not None:
                cache_path.write_text(resp.text, encoding="utf-8")

        if start_date is not None:
            start_dt = _parse_iso_date(str(start_date))
            files = payload.get("filings", {}).get("files") or []
            extra_blocks: list[dict[str, Any]] = []
            for file_meta in files:
                filing_to = _parse_iso_date(str(file_meta.get("filingTo", "")))
                fname = file_meta.get("name")
                if not fname or (start_dt is not None and filing_to is not None and filing_to < start_dt):
                    continue
                extra_cache = (
                    self.cache_dir / "submissions" / fname
                    if self.cache_dir is not None
                    else None
                )
                if extra_cache is not None and extra_cache.is_file():
                    import json
                    extra_blocks.append(json.loads(extra_cache.read_text(encoding="utf-8")))
                else:
                    extra_url = SEC_SUBMISSIONS_FILE_URL_TEMPLATE.format(filename=fname)
                    extra_resp = self._get(extra_url)
                    extra_blocks.append(extra_resp.json())
                    if extra_cache is not None:
                        extra_cache.write_text(extra_resp.text, encoding="utf-8")
            if extra_blocks:
                payload = dict(payload)
                payload["filings"] = dict(payload["filings"], _extra_blocks=extra_blocks)

        return payload

    def fetch_form4_xml(self, cik: str | int, accn: str, primary_document: str) -> str:
        """Fetch raw Form 4 XML text with optional local caching."""
        cik_padded = str(int(str(cik).strip())).zfill(10)
        accn_nodash = accn.strip().replace("-", "")
        cache_path = (
            self.cache_dir / "form4" / f"{cik_padded}_{accn_nodash}.xml"
            if self.cache_dir is not None
            else None
        )
        if cache_path is not None and cache_path.is_file():
            return cache_path.read_text(encoding="utf-8", errors="replace")

        url = resolve_raw_form4_url(cik_padded, accn, primary_document)
        resp = self._get(url)
        text = resp.text
        if cache_path is not None and text:
            cache_path.write_text(text, encoding="utf-8")
        return text

    def collect_form4_transactions(
        self,
        cik: str | int,
        symbol: str | None = None,
        security_id: str | None = None,
        start_date: dt.date | str | None = None,
        end_date: dt.date | str | None = None,
        max_filings: int | None = None,
        include_amendments: bool = False,
        submissions_json: dict[str, Any] | None = None,
    ) -> pl.DataFrame:
        """Collect PIT Form 4 open-market ``P``/``S`` transactions for a CIK."""
        payload = (
            submissions_json
            if submissions_json is not None
            else self.fetch_submissions(cik, start_date=start_date)
        )
        cik_padded = str(int(str(cik).strip())).zfill(10)
        tickers = payload.get("tickers") or []
        resolved_symbol = (symbol or (str(tickers[0]) if tickers else "")).strip().upper()
        resolved_sid = str(security_id) if security_id is not None else (resolved_symbol or cik_padded)

        start_dt = _parse_iso_date(str(start_date)) if start_date is not None else None
        end_dt = _parse_iso_date(str(end_date)) if end_date is not None else None
        target_forms = {"4", "4/A"} if include_amendments else {"4"}

        candidates: list[tuple[dt.date, str, str]] = []
        seen_accn: set[str] = set()
        for block in _iter_submission_blocks(payload):
            forms = block.get("form") or []
            filing_dates = block.get("filingDate") or []
            accns = block.get("accessionNumber") or []
            docs = block.get("primaryDocument") or []
            n = min(len(forms), len(filing_dates), len(accns), len(docs))
            for i in range(n):
                form = str(forms[i]).strip().upper()
                if form not in target_forms:
                    continue
                accn = str(accns[i]).strip()
                doc = str(docs[i]).strip()
                if not doc or accn in seen_accn:
                    continue
                f_date = _parse_iso_date(str(filing_dates[i]))
                if f_date is None:
                    continue
                if start_dt is not None and f_date < start_dt:
                    continue
                if end_dt is not None and f_date > end_dt:
                    continue
                seen_accn.add(accn)
                candidates.append((f_date, accn, doc))

        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        if max_filings is not None:
            candidates = candidates[:max_filings]

        all_txs: list[Form4Transaction] = []
        for f_date, accn, doc in candidates:
            try:
                xml_text = self.fetch_form4_xml(cik_padded, accn, doc)
                txs = parse_form4_xml(
                    xml_text=xml_text,
                    filing_date=f_date,
                    accn=accn,
                    cik=cik_padded,
                    symbol=resolved_symbol,
                    security_id=resolved_sid,
                )
                all_txs.extend(txs)
            except Exception as exc:
                self.logger.warning(f"Failed parsing Form 4 {accn} for CIK {cik_padded}: {exc}")

        return transactions_to_df(all_txs)

    def collect_8k_events(
        self,
        cik: str | int,
        symbol: str | None = None,
        security_id: str | None = None,
        start_date: dt.date | str | None = None,
        end_date: dt.date | str | None = None,
        submissions_json: dict[str, Any] | None = None,
    ) -> pl.DataFrame:
        """Collect PIT Form 8-K corporate events for a CIK."""
        payload = (
            submissions_json
            if submissions_json is not None
            else self.fetch_submissions(cik, start_date=start_date)
        )
        return extract_8k_events(
            submissions_json=payload,
            cik=str(cik),
            symbol=symbol,
            security_id=security_id,
            start_date=start_date,
            end_date=end_date,
        )

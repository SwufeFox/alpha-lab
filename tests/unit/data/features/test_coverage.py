from datetime import date, timedelta

import polars as pl

from alphalab.data.features.coverage import audit_coverage, audit_lake_coverage


def test_coverage_ranks_on_twenty_sessions_without_future_data(tmp_path):
    features = tmp_path / "data" / "features"
    features.mkdir(parents=True)
    symbols = [f"SID{i:03}" for i in range(801)]
    dates = [date(2025, 1, 1) + timedelta(days=i) for i in range(21)]
    # Last name has the lowest dollar volume despite trading the most shares.
    prices = {s: [10.0] * 21 for s in symbols}
    prices[symbols[-1]] = [0.01] * 20 + [100.0]
    prices["MISSING_BAR"] = [500.0] * 21
    pl.DataFrame({"Date": dates, **prices}).write_ipc(features / "close.arrow")
    volume = {s: [100.0] * 21 for s in symbols}
    volume[symbols[-1]] = [1000.0] * 21
    volume["MISSING_BAR"] = [None] + [1000.0] * 20
    pl.DataFrame({"Date": dates, **volume}).write_ipc(features / "volume.arrow")
    equity = {s: [1.0] for s in symbols[:-1]}
    equity[symbols[0]] = [float("nan")]
    pl.DataFrame({"Date": [dates[19]], **equity}).write_ipc(features / "equity.arrow")

    day, size, counts = audit_coverage(tmp_path, dates[19])

    assert (day, size) == (dates[19], 800)
    assert counts["close"] == 800
    assert counts["equity"] == 799
    assert counts["sector"] is None


def test_lake_coverage_uses_cross_year_equity_sessions_and_feature_rows(tmp_path):
    days = [date(2024, 12, 16) + timedelta(days=i) for i in range(21)]
    as_of = days[-2]
    panel = tmp_path / "panel" / "equity_daily"
    panel.mkdir(parents=True)
    (tmp_path / "master").mkdir()
    pl.DataFrame({"date": days}).write_parquet(tmp_path / "master" / "calendar.parquet")
    securities = range(1, 804)
    rows = [(day, sid, 10.0, 100 if sid < 801 else 10_000, "ADR" if sid == 801 else "COM")
            for day in days for sid in securities if not (sid == 803 and day == days[0])]
    prices = pl.DataFrame(rows, schema=["date", "sec_id", "close", "volume", "security_subtype"], orient="row")
    for year in (2024, 2025):
        prices.filter(pl.col("date").dt.year() == year).write_parquet(panel / f"year={year}.parquet")
    for field in ("close", "equity", "sector"):
        directory = tmp_path / "features" / field
        directory.mkdir(parents=True)
        data = {str(sid): [None if sid == 1 and field != "close" else 10.0] for sid in range(1, 801)}
        pl.DataFrame({"date": [as_of], **data}).write_parquet(directory / "year=2025.parquet")
    day, size, counts = audit_lake_coverage(tmp_path, as_of)
    assert (day, size) == (as_of, 800)
    # One high-turnover common share displaces the last tied common share.
    # The ADR is ineligible and the incomplete price history cannot rank.
    assert counts["close"] == 799
    assert counts["equity"] == counts["sector"] == 798
    assert counts["liabilities"] is None

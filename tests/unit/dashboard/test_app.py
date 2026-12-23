from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import date
import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from alphalab.brain.journal.models import Alpha, Version
from alphalab.brain.journal.repository import AlphaRepository
from alphalab.dashboard.app import create_app
from alphalab.dashboard.simulation import DashboardDataError
from alphalab.sim.settings import Conventions
from tests.unit.sim.conftest import put_matrix, put_universe, write_calendar

DAYS = [date.fromisoformat(day) for day in (
    "2023-12-28", "2023-12-29", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05",
)]
ORIGIN = "http://127.0.0.1:8888"
CONVENTIONS = Conventions(booksize=100.0, excluded_windows=(), price_adjustment="raw")
QUERY = {
    "expression": "signal = close * 2\nsignal",
    "universe": "TOP3000",
    "startDate": DAYS[0].isoformat(),
    "endDate": DAYS[-1].isoformat(),
}


@pytest.fixture
def storage(tmp_path):
    lake = tmp_path / "lake" / "alphalab"
    write_calendar(lake, DAYS + [date(2024, 1, 8)])
    put_universe(lake, "TOP3000", [(day, sec) for day in DAYS for sec in (1, 2)])
    put_matrix(lake, "close", DAYS, [[2.0, -1.0]] * len(DAYS), sec_ids=(1, 2))
    put_matrix(lake, "returns", DAYS, [[ret, 0.0] for ret in (.01, .02, -.03, .04, .01, .08)], sec_ids=(1, 2))
    return tmp_path


@pytest.fixture
def client(storage):
    with TestClient(create_app(storage, conventions=CONVENTIONS), base_url=ORIGIN) as browser:
        yield browser


def make_alpha(client, name):
    response = client.post("/api/alphas", json={"name": name, "category": "price", "tags": ["us"]})
    assert response.status_code == 201, response.text
    return response.json()


def test_evaluation_uses_local_market_data_and_raw_dsl_preview(client):
    assert client.get("/api/config").json() == {
        "startDate": QUERY["startDate"], "endDate": QUERY["endDate"], "universes": ["TOP3000"],
    }
    response = client.post("/api/evaluate", json=QUERY)
    assert response.status_code == 200, response.text
    data = response.json()
    assert [row["pnl"] for row in data["pnl"]] == pytest.approx([0, 0, -2, 8 / 3, 2 / 3, 16 / 3])
    assert data["pnl"][-1]["cumulative"] == pytest.approx(20 / 3)
    assert data["metrics"]["returns"] == pytest.approx((20 / 3) / 6 * 250 / 50)
    assert [row["year"] for row in data["yearly"]] == [2023, 2024]
    assert data["yearly"][-1]["returns"] == pytest.approx((20 / 3) / 4 * 250 / 50)
    assert data["preview"] == [{
        "name": "Expression output", "date": QUERY["endDate"],
        "instruments": [{"id": "1", "value": 4.0}, {"id": "2", "value": -2.0}],
    }, {
        "name": "signal", "date": QUERY["endDate"],
        "instruments": [{"id": "1", "value": 4.0}, {"id": "2", "value": -2.0}],
    }]
    assert data["correlations"] == []

    clipped = client.post("/api/evaluate", json={**QUERY, "expression": "signal = close * 2\ntruncate(signal, 0.25)"})
    assert clipped.status_code == 200, clipped.text
    assert clipped.json()["pnl"][-1]["cumulative"] == pytest.approx(2.5)
    assert clipped.json()["preview"] == data["preview"]


def test_versions_and_metadata_survive_reopening_and_concurrent_writes(client, storage):
    alpha = make_alpha(client, "Original")
    path = f"/api/alphas/{alpha['id']}"
    assert client.get(f"{path}/correlations").json() == []
    with ThreadPoolExecutor(max_workers=4) as executor:
        responses = list(executor.map(lambda _: client.post(f"{path}/versions", json=QUERY), range(8)))
    assert [response.status_code for response in responses] == [201] * 8
    assert sorted(response.json()["version"] for response in responses) == list(range(1, 9))
    updated = client.patch(path, json={"name": "Renamed", "category": None, "tags": []})
    assert updated.json() == {**alpha, "name": "Renamed", "category": None, "tags": []}

    with TestClient(create_app(storage, conventions=CONVENTIONS), base_url=ORIGIN) as reopened:
        assert reopened.get("/api/alphas").json() == [updated.json()]
        saved = reopened.get(f"{path}/versions").json()
        assert [row["version"] for row in saved] == list(range(8, 0, -1))
        assert all({key: row[key] for key in QUERY} == QUERY and row["created_at"] for row in saved)
        assert reopened.delete(path).status_code == 204
        assert reopened.get(f"{path}/versions").status_code == 404
        assert reopened.get("/api/alphas").json() == []


def test_local_submission_uses_saved_snapshot_and_blocks_duplicates(client, storage):
    alpha = make_alpha(client, "Submitted")
    path = f"/api/alphas/{alpha['id']}"
    version = client.post(f"{path}/versions", json=QUERY).json()
    assert client.post(f"{path}/submit").json() == {"passed": True, "correlations": []}
    assert client.post(f"{path}/versions", json={**QUERY, "expression": "-close"}).status_code == 201

    rival = make_alpha(client, "Duplicate")
    rival_path = f"/api/alphas/{rival['id']}"
    assert client.post(f"{rival_path}/versions", json=QUERY).status_code == 201
    checks = client.get(f"{rival_path}/correlations").json()
    assert checks == [{"id": version["id"], "name": "Submitted", "correlation": pytest.approx(1), "blocking": True}]
    attempt = client.post(f"{rival_path}/submit")
    assert attempt.status_code == 409
    assert attempt.json()["detail"]["correlations"] == checks

    with closing(AlphaRepository(storage / "alphas" / "alphas.db")) as repo:
        assert repo.get_alpha(rival["id"]).status == "draft"
        stored, = repo.get_submitted()
        assert stored.id == version["id"]
        assert [point["date"] for point in stored.pnl_data] == [day.isoformat() for day in DAYS]


def test_correlation_aligns_overlapping_dates_and_skips_undated_series(client, storage):
    pnl = client.post("/api/evaluate", json=QUERY).json()["pnl"]
    aligned = [{"date": point["date"], "ret": point["pnl"]} for point in reversed(pnl[2:])]
    with closing(AlphaRepository(storage / "alphas" / "alphas.db")) as repo:
        repo.create_alpha(Alpha(id="dated", name="Dated", status="submitted"))
        repo.create_version(Version("dated-v1", "dated", 1, "close", sharpe=100, pnl_data=aligned))
        repo.create_alpha(Alpha(id="undated", name="Old journal", status="submitted"))
        repo.create_version(Version("undated-v1", "undated", 1, "close", sharpe=100, pnl_data=[
            {"date": str(i), "ret": point["pnl"]} for i, point in enumerate(pnl)
        ]))
    data = client.post("/api/evaluate", json=QUERY).json()
    assert data["correlations"] == [
        {"id": "dated-v1", "name": "Dated", "correlation": pytest.approx(1), "blocking": True},
    ]


def test_migrates_legacy_journal_in_place(storage):
    old_path = storage / "alphas" / "alphas.db"
    old_path.parent.mkdir()
    with closing(sqlite3.connect(old_path)) as conn:
        conn.executescript("""
            CREATE TABLE alphas (id TEXT PRIMARY KEY, name TEXT NOT NULL, category TEXT, tags TEXT, status TEXT,
                                 created_at TIMESTAMP, updated_at TIMESTAMP);
            CREATE TABLE versions (id TEXT PRIMARY KEY, alpha_id TEXT NOT NULL REFERENCES alphas(id),
                                   version_num INTEGER NOT NULL, expression TEXT NOT NULL, sharpe REAL,
                                   turnover REAL, fitness REAL, returns REAL, drawdown REAL, pnl_data TEXT,
                                   created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, UNIQUE(alpha_id, version_num));
        """)
        conn.execute("INSERT INTO alphas (id, name, status, tags) VALUES (?, ?, ?, ?)",
                     ("old", "Old alpha", "submitted", json.dumps(["seed"])))
        conn.execute("INSERT INTO versions (id, alpha_id, version_num, expression, sharpe) VALUES (?, ?, ?, ?, ?)",
                     ("old-v4", "old", 4, "close", 2.0))
        conn.commit()
    with TestClient(create_app(storage, conventions=CONVENTIONS), base_url=ORIGIN) as client:
        assert client.get("/api/alphas").json()[0]["tags"] == ["seed"]
        old, = client.get("/api/alphas/old/versions").json()
        assert old["id"] == "old-v4"
        assert old["startDate"] is None
        assert client.post("/api/alphas/old/versions", json=QUERY).json()["version"] == 5


def test_static_and_origin_access(client):
    home = client.get("/")
    assert home.status_code == 200
    assert '<a class="skip-link" href="#main">Skip to main content</a>' in home.text
    assert '<main id="main" class="page-width" tabindex="-1">' in home.text
    assert client.get("/app.js").headers["Content-Type"].startswith("text/javascript")
    assert client.get("/styles.css").headers["Content-Type"].startswith("text/css")
    assert client.get("/api/alphas", headers={"Host": "external.example"}).status_code == 400
    assert client.get("/api/alphas", headers={"Origin": "https://external.example"}).status_code == 403
    assert client.post("/api/alphas", headers={"Origin": "http://127.0.0.1:9999"}, json={"name": "cross"}).status_code == 403
    assert client.post("/api/alphas", headers={"Origin": ORIGIN}, json={"name": "Local"}).status_code == 201
    assert client.get("/api/alphas").headers["Cache-Control"] == "no-store"


def test_dashboard_html_accessibility_semantics(client):
    html = client.get("/").text
    assert 'id="alpha-name" type="text" autocomplete="off" aria-required="true"' in html
    assert 'id="error" class="notice live-hidden" role="alert"></p>' in html
    assert 'id="submit-alpha" type="button" aria-describedby="submission-status" disabled' in html
    assert 'id="submission-status" class="submission-status live-hidden" role="status" aria-live="polite"></span>' in html
    assert 'id="stale-results" class="stale-results live-hidden" role="status" aria-live="polite"></p>' in html


def test_validation_and_missing_data(client, tmp_path):
    response = client.post("/api/evaluate", json={**QUERY, "endDate": "2020-01-01"})
    assert response.status_code == 422
    assert "startDate must be on or before endDate" in response.text
    assert client.post("/api/evaluate", json={**QUERY, "universe": "TOP1000"}).status_code == 422
    assert client.post("/api/evaluate", json={**QUERY, "expression": "missing_field"}).status_code == 422
    assert client.post("/api/evaluate", json={**QUERY, "expression": "truncate(close, 2)"}).status_code == 422
    with pytest.raises(DashboardDataError, match="missing simulator calendar"):
        create_app(tmp_path / "empty", conventions=CONVENTIONS)


@pytest.mark.parametrize(
    "expression",
    [
        "- " * 1200 + "close",
        "truncate(" + "- " * 1200 + "close, 0.25)",
        "x = 2**2**20\nclose",
        "x = power(2, power(2, 20))\nclose",
        "x = signed_power(2, signed_power(2, 20))\nclose",
        "x = (-2.0) ** 0.5\nclose",
        "x = power(-2, 0.5)\nclose",
    ],
)
def test_deep_expressions_and_unbounded_powers_return_422(client, expression):
    response = client.post("/api/evaluate", json={**QUERY, "expression": expression})
    assert response.status_code == 422, response.text


@pytest.mark.parametrize(
    "expression",
    [
        "close",
        "close ** 2",
        "power(2, 3) + close",
        "x = power(2, 3)\nclose * x",
    ],
)
def test_normal_power_expressions_succeed(client, expression):
    response = client.post("/api/evaluate", json={**QUERY, "expression": expression})
    assert response.status_code == 200, response.text


def test_submitted_alpha_correlations_reuses_stored_pnl_without_simulating(client, storage, monkeypatch):
    first = make_alpha(client, "First")
    first_path = f"/api/alphas/{first['id']}"
    assert client.post(f"{first_path}/versions", json=QUERY).status_code == 201
    assert client.post(f"{first_path}/submit").status_code == 200

    second = make_alpha(client, "Second")
    second_path = f"/api/alphas/{second['id']}"
    second_query = {**QUERY, "expression": "-close"}
    assert client.post(f"{second_path}/versions", json=second_query).status_code == 201
    # Compute expected correlations via full simulation before submission (draft has no stored pnl_data).
    expected = client.get(f"{second_path}/correlations").json()
    assert expected and expected[0]["name"] == "First"

    assert client.post(f"{second_path}/submit").status_code == 200

    run_calls = 0
    from alphalab.dashboard.simulation import DashboardSimulation

    orig_run = DashboardSimulation.run

    def counting_run(self, *args, **kwargs):
        nonlocal run_calls
        run_calls += 1
        return orig_run(self, *args, **kwargs)

    monkeypatch.setattr(DashboardSimulation, "run", counting_run)

    actual = client.get(f"{second_path}/correlations").json()
    assert run_calls == 0
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected, strict=True):
        assert got["id"] == want["id"]
        assert got["name"] == want["name"]
        assert got["blocking"] == want["blocking"]
        assert got["correlation"] == pytest.approx(want["correlation"])


def test_correlations_falls_back_to_simulation_for_draft_and_legacy_versions(client, storage, monkeypatch):
    from alphalab.dashboard.simulation import DashboardSimulation

    submitted = make_alpha(client, "Baseline")
    submitted_path = f"/api/alphas/{submitted['id']}"
    submitted_version = client.post(f"{submitted_path}/versions", json=QUERY).json()
    assert client.post(f"{submitted_path}/submit").status_code == 200

    # 1. Unsubmitted draft alpha (pnl_data is None, sharpe is None)
    draft = make_alpha(client, "Draft")
    draft_path = f"/api/alphas/{draft['id']}"
    assert client.post(f"{draft_path}/versions", json=QUERY).status_code == 201

    # 2. Legacy undated pnl_data version (non-ISO dates)
    with closing(AlphaRepository(storage / "alphas" / "alphas.db")) as repo:
        repo.create_alpha(Alpha(id="legacy-undated", name="Legacy Undated", status="submitted"))
        repo.create_version(Version(
            id="legacy-undated-v1",
            alpha_id="legacy-undated",
            version_num=1,
            expression=QUERY["expression"],
            sharpe=1.5,
            pnl_data=[{"date": "0", "ret": 0.01}, {"date": "1", "ret": 0.02}],
            universe=QUERY["universe"],
            start_date=QUERY["startDate"],
            end_date=QUERY["endDate"],
        ))
        # 3. Non-finite sharpe version
        repo.create_alpha(Alpha(id="nan-sharpe", name="NaN Sharpe", status="submitted"))
        repo.create_version(Version(
            id="nan-sharpe-v1",
            alpha_id="nan-sharpe",
            version_num=1,
            expression=QUERY["expression"],
            sharpe=float("nan"),
            pnl_data=[{"date": DAYS[0].isoformat(), "ret": 0.01}, {"date": DAYS[1].isoformat(), "ret": 0.02}],
            universe=QUERY["universe"],
            start_date=QUERY["startDate"],
            end_date=QUERY["endDate"],
        ))

    run_calls = 0
    orig_run = DashboardSimulation.run

    def counting_run(self, *args, **kwargs):
        nonlocal run_calls
        run_calls += 1
        return orig_run(self, *args, **kwargs)

    monkeypatch.setattr(DashboardSimulation, "run", counting_run)

    for target_id in (draft["id"], "legacy-undated", "nan-sharpe"):
        before = run_calls
        checks = client.get(f"/api/alphas/{target_id}/correlations").json()
        assert run_calls == before + 1
        assert checks == [
            {"id": submitted_version["id"], "name": "Baseline", "correlation": pytest.approx(1), "blocking": True},
        ]


def test_list_versions_skips_pnl_json_deserialization(client, storage, monkeypatch):
    import alphalab.brain.journal.repository as repo_module

    alpha = make_alpha(client, "Submitted")
    path = f"/api/alphas/{alpha['id']}"
    v1 = client.post(f"{path}/versions", json=QUERY).json()
    assert client.post(f"{path}/submit").status_code == 200
    v2 = client.post(f"{path}/versions", json={**QUERY, "expression": "-close"}).json()

    pnl_loads_calls = 0
    orig_loads = repo_module.json.loads

    def tracking_loads(raw, *args, **kwargs):
        nonlocal pnl_loads_calls
        if isinstance(raw, str) and '"ret"' in raw:
            pnl_loads_calls += 1
        return orig_loads(raw, *args, **kwargs)

    monkeypatch.setattr(repo_module.json, "loads", tracking_loads)

    response = client.get(f"{path}/versions")
    assert response.status_code == 200
    payload = response.json()
    assert pnl_loads_calls == 0
    assert [row["id"] for row in payload] == [v2["id"], v1["id"]]
    assert [row["version"] for row in payload] == [2, 1]
    assert payload[1] == v1
    assert payload[0] == v2


def test_dashboard_requests_skip_redundant_init_db_after_startup(storage, monkeypatch):
    import alphalab.brain.journal.repository as repo_module

    init_calls = 0
    orig_init_db = repo_module.init_db

    def counting_init_db(*args, **kwargs):
        nonlocal init_calls
        init_calls += 1
        return orig_init_db(*args, **kwargs)

    monkeypatch.setattr(repo_module, "init_db", counting_init_db)

    app = create_app(storage, conventions=CONVENTIONS)
    assert init_calls == 1

    with TestClient(app, base_url=ORIGIN) as browser:
        alpha = make_alpha(browser, "Fast")
        path = f"/api/alphas/{alpha['id']}"
        assert browser.get("/api/alphas").status_code == 200
        assert browser.post(f"{path}/versions", json=QUERY).status_code == 201
        assert browser.get(f"{path}/versions").status_code == 200
        assert browser.get(f"{path}/correlations").status_code == 200
        assert browser.patch(path, json={"name": "Faster"}).status_code == 200
        assert browser.delete(path).status_code == 204

    assert init_calls == 1


def test_warm_correlations_for_series_skips_submitted_pnl_json_loads(client, storage, monkeypatch):
    import polars as pl
    import alphalab.brain.journal.repository as repo_module
    from alphalab.dashboard.app import SubmittedCorrelationCache, _correlations_for_series

    alpha = make_alpha(client, "Submitted")
    path = f"/api/alphas/{alpha['id']}"
    assert client.post(f"{path}/versions", json=QUERY).status_code == 201
    assert client.post(f"{path}/submit").status_code == 200

    # First evaluate warms the app-level correlation cache
    first_eval = client.post("/api/evaluate", json=QUERY)
    assert first_eval.status_code == 200
    expected = first_eval.json()["correlations"]
    assert len(expected) == 1

    pnl_loads_calls = 0
    orig_loads = repo_module.json.loads

    def tracking_loads(raw, *args, **kwargs):
        nonlocal pnl_loads_calls
        if isinstance(raw, str) and '"ret"' in raw:
            pnl_loads_calls += 1
        return orig_loads(raw, *args, **kwargs)

    monkeypatch.setattr(repo_module.json, "loads", tracking_loads)

    # Warm HTTP /api/evaluate call does not parse submitted pnl_data JSON
    second_eval = client.post("/api/evaluate", json=QUERY)
    assert second_eval.status_code == 200
    assert second_eval.json()["correlations"] == expected
    assert pnl_loads_calls == 0

    # Direct warm calls to _correlations_for_series with a cache do not parse submitted pnl_data JSON
    cache = SubmittedCorrelationCache()
    series = pl.Series("pnl", [0.0, 0.0, -2.0, 8 / 3, 2 / 3, 16 / 3], dtype=pl.Float64)
    with closing(AlphaRepository(storage / "alphas" / "alphas.db", initialize=False)) as repo:
        _, cold_resp = _correlations_for_series(repo, series, 1.5, DAYS, cache=cache)
        assert pnl_loads_calls == 1
        _, warm_resp = _correlations_for_series(repo, series, 1.5, DAYS, cache=cache)
        assert pnl_loads_calls == 1
        assert warm_resp == cold_resp


def test_dashboard_correlation_cache_invalidates_on_submit_delete_and_external_write(client, storage):
    # Warm cache when no alphas are submitted yet
    assert client.post("/api/evaluate", json=QUERY).json()["correlations"] == []

    # 1. Submitting via dashboard invalidates cache
    first = make_alpha(client, "First")
    first_path = f"/api/alphas/{first['id']}"
    first_ver = client.post(f"{first_path}/versions", json=QUERY).json()
    assert client.post(f"{first_path}/submit").status_code == 200

    after_submit = client.post("/api/evaluate", json=QUERY).json()["correlations"]
    assert [item["id"] for item in after_submit] == [first_ver["id"]]

    # 2. External SQLite write (e.g. separate CLI process) invalidates cache on next request
    pnl = client.post("/api/evaluate", json=QUERY).json()["pnl"]
    ext_pnl = [{"date": pt["date"], "ret": -pt["pnl"]} for pt in pnl]
    with closing(AlphaRepository(storage / "alphas" / "alphas.db")) as external_repo:
        external_repo.create_alpha(Alpha(id="ext", name="External", status="submitted"))
        external_repo.create_version(Version(
            id="ext-v1", alpha_id="ext", version_num=1, expression="-close", sharpe=2.0, pnl_data=ext_pnl,
        ))

    after_external = client.post("/api/evaluate", json=QUERY).json()["correlations"]
    assert {item["id"] for item in after_external} == {first_ver["id"], "ext-v1"}

    # 3. Deleting a submitted alpha via dashboard invalidates cache
    assert client.delete(first_path).status_code == 204
    after_delete = client.post("/api/evaluate", json=QUERY).json()["correlations"]
    assert [item["id"] for item in after_delete] == ["ext-v1"]


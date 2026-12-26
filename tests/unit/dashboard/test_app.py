import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import date
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess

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
    from bs4 import BeautifulSoup

    html = client.get("/").text
    assert 'id="alpha-name" type="text" autocomplete="off" aria-required="true"' in html
    assert 'id="error" class="notice live-hidden" role="alert"></p>' in html
    assert 'id="submit-alpha" type="button" aria-describedby="submission-status" disabled' in html
    assert 'id="submission-status" class="submission-status live-hidden" role="status" aria-live="polite"></span>' in html
    assert 'id="stale-results" class="stale-results live-hidden" role="status" aria-live="polite"></p>' in html
    assert 'id="correlation-status" class="correlation-status live-hidden" role="status" aria-live="polite"></p>' in html

    soup = BeautifulSoup(html, "html.parser")
    correlation_section = soup.find("section", attrs={"aria-labelledby": "correlation-title"})
    assert correlation_section is not None
    correlation_context = correlation_section.find(id="correlation-context")
    correlation_status = correlation_section.find(id="correlation-status")
    correlation_results = correlation_section.find(id="correlation-results")
    assert correlation_context is not None
    assert correlation_status is not None
    assert correlation_results is not None
    assert correlation_results.find(id="correlation-empty") is not None
    assert correlation_results.find(id="correlations") is not None
    assert correlation_results.find(id="correlation-status") is None
    assert correlation_results.find(id="correlation-context") is None
    assert correlation_status.parent is correlation_section
    assert correlation_results.parent is correlation_section


def test_dashboard_correlation_live_region_and_cancellation_behavior():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is required to execute dashboard frontend behavior tests")

    app_js = Path(__file__).resolve().parents[3] / "src" / "alphalab" / "dashboard" / "static" / "app.js"
    harness = r"""
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");

class MockClassList {
  constructor(initial = []) {
    this._set = new Set(initial);
  }
  toggle(name, force) {
    if (force === undefined) {
      if (this._set.has(name)) { this._set.delete(name); return false; }
      this._set.add(name); return true;
    }
    if (force) { this._set.add(name); return true; }
    this._set.delete(name); return false;
  }
  contains(name) { return this._set.has(name); }
}

class MockElement {
  constructor(tag, id = "", classes = [], attrs = {}) {
    this.tagName = tag.toUpperCase();
    this.id = id;
    this.classList = new MockClassList(classes);
    this._attrs = new Map(Object.entries(attrs));
    this._listeners = new Map();
    this.children = [];
    this.parentElement = null;
    this.hidden = false;
    this.disabled = false;
    this.readOnly = false;
    this.value = "";
    this.textContent = "";
    this.options = [];
    this.min = "";
    this.max = "";
    this.scrollTop = 0;
    this.scrollLeft = 0;
    this.scrollWidth = 0;
    this.validationMessage = "";
  }
  get className() { return [...this.classList._set].join(" "); }
  set className(val) { this.classList = new MockClassList(String(val).split(/\s+/).filter(Boolean)); }
  get lastElementChild() { return this.children[this.children.length - 1] ?? null; }
  setAttribute(name, value) { this._attrs.set(name, String(value)); }
  getAttribute(name) { return this._attrs.has(name) ? this._attrs.get(name) : null; }
  hasAttribute(name) { return this._attrs.has(name); }
  removeAttribute(name) { this._attrs.delete(name); }
  addEventListener(type, fn) {
    if (!this._listeners.has(type)) this._listeners.set(type, []);
    this._listeners.get(type).push(fn);
  }
  dispatch(type, event = {}) {
    const fns = this._listeners.get(type) ?? [];
    return Promise.all(fns.map(fn => fn({target: this, preventDefault() {}, ...event})));
  }
  append(...nodes) {
    for (const node of nodes) {
      if (node && typeof node === "object") {
        if (node._isFragment) {
          this.append(...node.children);
        } else {
          node.parentElement = this;
          this.children.push(node);
        }
      }
    }
  }
  replaceChildren(...nodes) {
    this.children = [];
    this.options = [];
    this.append(...nodes);
    if (this.tagName === "SELECT") {
      this.options = this.children.filter(c => c.tagName === "OPTION");
    }
  }
  add(option) {
    option.parentElement = this;
    this.children.push(option);
    this.options.push(option);
  }
  insertCell() {
    const td = new MockElement("td");
    this.append(td);
    return td;
  }
  closest(selector) {
    const target = selector.toUpperCase();
    let cur = this;
    while (cur) {
      if (cur.tagName === target) return cur;
      cur = cur.parentElement;
    }
    return null;
  }
  checkValidity() { return true; }
  focus() {}
  matches() { return false; }
  getBoundingClientRect() { return {width: 0, height: 0, left: 0}; }
}

class MockOption extends MockElement {
  constructor(text = "", value = "") {
    super("option");
    this.textContent = text;
    this.value = String(value);
  }
}

const ids = [
  "main", "alpha-select", "new-alpha", "status", "save-version", "run", "shortcut", "error", "retry",
  "active-alpha", "editor-state", "highlight", "expression", "run-settings", "universe",
  "start-date", "end-date", "alpha-name", "category", "tags", "metadata", "save-details",
  "delete-alpha", "version-select", "version-date", "submit-alpha", "submission-status",
  "preview-empty", "preview", "preview-select", "preview-date", "preview-rows", "stale-results",
  "pnl-summary", "pnl-total", "pnl-chart", "chart-empty", "pnl-point", "point-controls",
  "point-date", "point-cumulative", "point-daily", "metrics-empty", "metrics", "overview-metrics",
  "yearly-rows", "correlation-context", "correlation-status", "correlation-results", "correlation-empty", "correlations", "correlation-rows",
];

const elements = new Map();
const selectIds = new Set(["alpha-select", "universe", "version-select", "preview-select"]);
for (const id of ids) {
  const tag = selectIds.has(id) ? "select" : id === "expression" ? "textarea" : "div";
  const classes = ["error", "submission-status", "stale-results", "correlation-status"].includes(id)
    ? [id, "live-hidden"] : [];
  elements.set(id, new MockElement(tag, id, classes));
}

const correlationSection = new MockElement("section", "correlation-section");
const correlationResults = elements.get("correlation-results");
for (const id of ["correlation-empty", "correlations"]) {
  correlationResults.append(elements.get(id));
}
for (const id of ["correlation-context", "correlation-status", "correlation-results"]) {
  correlationSection.append(elements.get(id));
}
elements.get("correlation-context").hidden = true;
elements.get("correlations").hidden = true;
elements.get("correlation-empty").textContent = "Run an expression to check correlation with saved alphas.";

const codeWrap = new MockElement("div");
codeWrap.append(elements.get("highlight"), elements.get("expression"));

const docListeners = new Map();
const document = {
  body: new MockElement("body"),
  documentElement: new MockElement("html"),
  activeElement: null,
  fonts: {ready: Promise.resolve()},
  getElementById(id) { return elements.get(id) ?? null; },
  createElement(tag) { return new MockElement(tag); },
  createDocumentFragment() { return {_isFragment: true, children: [], append(...n) { this.children.push(...n); }}; },
  addEventListener(type, fn) {
    if (!docListeners.has(type)) docListeners.set(type, []);
    docListeners.get(type).push(fn);
  },
};

function deferred() {
  let resolve, reject;
  const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
  return {promise, resolve, reject};
}

function jsonResponse(data, status = 200) {
  return {ok: status >= 200 && status < 300, status, json: async () => data};
}

const configData = {startDate: "2024-01-01", endDate: "2024-01-10", universes: ["TOP3000"]};
const alphaRows = [
  {id: "a1", name: "Alpha One", category: "price", tags: [], status: "draft"},
  {id: "a2", name: "Alpha Two", category: "price", tags: [], status: "draft"},
];
const versionByAlpha = {
  a1: [{id: "v1", version: 1, expression: "close", universe: "TOP3000", startDate: "2024-01-01", endDate: "2024-01-10", created_at: "2024-01-10T00:00:00Z"}],
  a2: [{id: "v2", version: 1, expression: "-close", universe: "TOP3000", startDate: "2024-01-01", endDate: "2024-01-10", created_at: "2024-01-10T00:00:00Z"}],
};

let pendingCorrelations = [];
let nextVersionNum = 2;

async function mockFetch(url, options = {}) {
  const method = options.method || "GET";
  if (url === "/api/config") return jsonResponse(configData);
  if (url === "/api/alphas" && method === "GET") return jsonResponse(alphaRows);
  const aMatch = url.match(/^\/api\/alphas\/([^/]+)$/);
  if (aMatch && method === "PATCH") {
    const body = JSON.parse(options.body);
    const existing = alphaRows.find(row => row.id === aMatch[1]);
    return jsonResponse({...existing, ...body});
  }
  const vMatch = url.match(/^\/api\/alphas\/([^/]+)\/versions$/);
  if (vMatch && method === "GET") return jsonResponse(versionByAlpha[vMatch[1]] ?? []);
  if (vMatch && method === "POST") {
    const body = JSON.parse(options.body);
    return jsonResponse({id: `v-new-${nextVersionNum}`, version: nextVersionNum++, created_at: "2024-01-11T00:00:00Z", ...body}, 201);
  }
  const cMatch = url.match(/^\/api\/alphas\/([^/]+)\/correlations$/);
  if (cMatch && method === "GET") {
    const gate = deferred();
    const record = {alphaId: cMatch[1], signal: options.signal, aborted: false, gate};
    if (options.signal) {
      options.signal.addEventListener("abort", () => {
        record.aborted = true;
        const err = new Error("Aborted");
        err.name = "AbortError";
        gate.reject(err);
      });
    }
    pendingCorrelations.push(record);
    return gate.promise;
  }
  if (url === "/api/evaluate" && method === "POST") {
    return jsonResponse({
      pnl: [],
      metrics: {sharpe: 1.5, turnover: 0.2, fitness: 1.1, returns: 0.1, drawdown: 0.05, margin_bps: 12},
      yearly: [],
      preview: [],
      correlations: [{id: "s1", name: "Submitted", correlation: 0.35, blocking: false}],
    });
  }
  throw new Error(`Unexpected fetch: ${method} ${url}`);
}

const flush = () => new Promise(resolve => setImmediate(resolve));

const sandbox = {
  window: {confirm: () => true, devicePixelRatio: 1},
  document,
  navigator: {platform: "Linux"},
  HTMLElement: MockElement,
  Option: MockOption,
  ResizeObserver: class { observe() {} },
  AbortController,
  fetch: mockFetch,
  getComputedStyle: () => ({getPropertyValue: () => "#6c7f93"}),
  Intl,
  console,
  setTimeout,
  clearTimeout,
};
sandbox.globalThis = sandbox;

const source = fs.readFileSync(process.argv[1], "utf8");
vm.runInNewContext(source, sandbox, {filename: "app.js"});

(async () => {
  await flush();
  await flush();

  const statusEl = elements.get("correlation-status");
  const contextEl = elements.get("correlation-context");
  const emptyEl = elements.get("correlation-empty");
  const tableWrap = elements.get("correlations");
  const errorEl = elements.get("error");
  const alphaSelect = elements.get("alpha-select");

  function assertBusyState(isBusy) {
    assert.equal(correlationResults.hasAttribute("aria-busy"), isBusy);
    assert.equal(correlationResults.getAttribute("aria-busy"), isBusy ? "true" : null);
    assert.equal(correlationSection.hasAttribute("aria-busy"), false);
    assert.equal(statusEl.hasAttribute("aria-busy"), false);
  }

  // 1. selectAlpha() triggers loading announcement, aria-busy on #correlation-results only, and non-stale empty text.
  alphaSelect.value = "a1";
  await alphaSelect.dispatch("change");
  await flush();

  assert.equal(pendingCorrelations.length, 1);
  assertBusyState(true);
  assert.equal(statusEl.textContent, "Checking correlations for latest saved version…");
  assert.equal(statusEl.classList.contains("live-hidden"), false);
  assert.equal(emptyEl.textContent, "Checking correlations for latest saved version…");
  assert.equal(emptyEl.hidden, true);

  // 2. Blocking correlation completion clears aria-busy and announces blocking summary.
  pendingCorrelations[0].gate.resolve(jsonResponse([
    {id: "sub-1", name: "Submitted A", correlation: 0.91, blocking: true},
    {id: "sub-2", name: "Submitted B", correlation: 0.25, blocking: false},
  ]));
  await flush();
  await flush();

  assertBusyState(false);
  assert.equal(statusEl.textContent, "Correlations loaded: 1 blocking submission");
  assert.equal(statusEl.classList.contains("live-hidden"), false);
  assert.equal(contextEl.hidden, false);
  assert.equal(contextEl.textContent, "Latest saved version (version 1)");
  assert.equal(tableWrap.hidden, false);

  // 3. Non-blocking correlation completion announces non-blocking summary.
  alphaSelect.value = "a2";
  await alphaSelect.dispatch("change");
  await flush();
  assert.equal(pendingCorrelations.length, 2);
  assertBusyState(true);
  assert.equal(statusEl.textContent, "Checking correlations for latest saved version…");

  pendingCorrelations[1].gate.resolve(jsonResponse([
    {id: "sub-1", name: "Submitted A", correlation: 0.21, blocking: false},
    {id: "sub-2", name: "Submitted B", correlation: 0.34, blocking: false},
  ]));
  await flush();
  await flush();

  assertBusyState(false);
  assert.equal(statusEl.textContent, "Correlations loaded: 2 checked, none blocking");
  assert.equal(statusEl.classList.contains("live-hidden"), false);

  // 4. Error handling clears aria-busy, hides #correlation-status, and surfaces #error alert.
  alphaSelect.value = "a1";
  await alphaSelect.dispatch("change");
  await flush();
  assert.equal(pendingCorrelations.length, 3);
  assertBusyState(true);
  pendingCorrelations[2].gate.resolve(jsonResponse({detail: "Correlation backend failed"}, 500));
  await flush();
  await flush();

  assertBusyState(false);
  assert.equal(statusEl.textContent, "");
  assert.equal(statusEl.classList.contains("live-hidden"), true);
  assert.equal(errorEl.textContent, "Correlation backend failed");
  assert.equal(errorEl.classList.contains("live-hidden"), false);
  assert.equal(emptyEl.hidden, false);
  assert.equal(emptyEl.textContent, "Run an expression to check correlation with saved alphas.");

  // 5. Second selectAlpha() aborts first in-flight correlation request silently.
  alphaSelect.value = "a2";
  await alphaSelect.dispatch("change");
  await flush();
  const reqA2 = pendingCorrelations[3];
  assert.equal(reqA2.alphaId, "a2");
  assertBusyState(true);

  alphaSelect.value = "a1";
  await alphaSelect.dispatch("change");
  await flush();
  assert.equal(reqA2.aborted, true);
  assert.equal(errorEl.textContent, "");
  assert.equal(pendingCorrelations.length, 5);
  assert.equal(pendingCorrelations[4].alphaId, "a1");
  assertBusyState(true);
  pendingCorrelations[4].gate.resolve(jsonResponse([]));
  await flush();
  await flush();
  assertBusyState(false);
  assert.equal(statusEl.textContent, "Correlations loaded: none available");
  assert.equal(emptyEl.hidden, false);
  assert.equal(emptyEl.textContent, "No correlations available for this check.");

  // 6. evaluate() aborts in-flight correlation request and clears live status.
  alphaSelect.value = "a2";
  await alphaSelect.dispatch("change");
  await flush();
  const reqBeforeEval = pendingCorrelations[5];
  assertBusyState(true);

  await elements.get("run").dispatch("click");
  await flush();
  await flush();
  assert.equal(reqBeforeEval.aborted, true);
  assertBusyState(false);
  assert.equal(statusEl.textContent, "");
  assert.equal(statusEl.classList.contains("live-hidden"), true);
  assert.equal(contextEl.textContent, "Last run");

  // 7. saveVersion() aborts in-flight correlation request silently.
  alphaSelect.value = "a1";
  await alphaSelect.dispatch("change");
  await flush();
  const reqBeforeSave = pendingCorrelations[6];
  assertBusyState(true);

  await elements.get("save-version").dispatch("click");
  await flush();
  await flush();
  assert.equal(reqBeforeSave.aborted, true);
  assertBusyState(false);
  assert.equal(statusEl.textContent, "");
  assert.equal(statusEl.classList.contains("live-hidden"), true);
  assert.equal(errorEl.textContent, "");

  // 8. resetDraft() via #new-alpha aborts in-flight correlation request silently.
  alphaSelect.value = "a2";
  await alphaSelect.dispatch("change");
  await flush();
  const reqBeforeReset = pendingCorrelations[7];
  assertBusyState(true);

  await elements.get("new-alpha").dispatch("click");
  await flush();
  await flush();
  assert.equal(reqBeforeReset.aborted, true);
  assertBusyState(false);
  assert.equal(statusEl.textContent, "");
  assert.equal(statusEl.classList.contains("live-hidden"), true);
  assert.equal(errorEl.textContent, "");
  assert.equal(emptyEl.hidden, false);
  assert.equal(emptyEl.textContent, "Run an expression to check correlation with saved alphas.");

  // 9. saveDetails() replacing activeAlpha object mid-flight does not wedge aria-busy.
  alphaSelect.value = "a1";
  await alphaSelect.dispatch("change");
  await flush();
  const reqDuringPatch = pendingCorrelations[8];
  assertBusyState(true);

  elements.get("alpha-name").value = "Alpha One Renamed";
  await elements.get("alpha-name").dispatch("input");
  await elements.get("save-details").dispatch("click");
  await flush();
  await flush();
  assert.equal(reqDuringPatch.aborted, false);
  assertBusyState(true);

  reqDuringPatch.gate.resolve(jsonResponse([
    {id: "sub-1", name: "Submitted A", correlation: 0.42, blocking: false},
  ]));
  await flush();
  await flush();
  assertBusyState(false);
  assert.equal(statusEl.textContent, "Correlations loaded: 1 checked, none blocking");
  assert.equal(tableWrap.hidden, false);

  // 10. Missing #correlation-results element in partial DOM fixture does not throw.
  const missingSandbox = {
    ...sandbox,
    document: {
      ...document,
      getElementById(id) { return id === "correlation-results" ? null : (elements.get(id) ?? null); },
    },
  };
  missingSandbox.globalThis = missingSandbox;
  vm.runInNewContext(source, missingSandbox, {filename: "app.js"});
  assert.doesNotThrow(() => missingSandbox.setCorrelationBusy(true));
  assert.doesNotThrow(() => missingSandbox.setCorrelationBusy(false));
  assert.equal(correlationSection.hasAttribute("aria-busy"), false);
  assert.equal(statusEl.hasAttribute("aria-busy"), false);
})().catch(err => {
  console.error(err);
  process.exit(1);
});
"""
    result = subprocess.run([node, "-e", harness, str(app_js)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, f"Frontend test failed:\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"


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
    from types import SimpleNamespace
    import alphalab.brain.journal.repository as repo_module

    alpha = make_alpha(client, "Submitted")
    path = f"/api/alphas/{alpha['id']}"
    v1 = client.post(f"{path}/versions", json=QUERY).json()
    assert client.post(f"{path}/submit").status_code == 200
    v2 = client.post(f"{path}/versions", json={**QUERY, "expression": "-close"}).json()

    pnl_loads_calls = 0
    orig_json = repo_module.json

    def tracking_loads(raw, *args, **kwargs):
        nonlocal pnl_loads_calls
        if isinstance(raw, str) and '"ret"' in raw:
            pnl_loads_calls += 1
        return orig_json.loads(raw, *args, **kwargs)

    monkeypatch.setattr(
        repo_module,
        "json",
        SimpleNamespace(loads=tracking_loads, dumps=orig_json.dumps),
    )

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


def test_dashboard_simulation_run_skips_weights(storage, monkeypatch):
    import alphalab.dashboard.simulation as sim_module

    orig_sim = sim_module.simulate
    seen: list[tuple[bool, list[str]]] = []

    def spy_sim(*args, **kwargs):
        res = orig_sim(*args, **kwargs)
        seen.append((kwargs.get("keep_weights", True), res.weights.columns))
        return res

    monkeypatch.setattr(sim_module, "simulate", spy_sim)
    sim = sim_module.DashboardSimulation(storage, CONVENTIONS)
    req = sim_module.EvaluationRequest(**QUERY)
    result, _ = sim.run(req, preview=False)
    assert seen == [(False, ["date"])]
    assert result.weights.columns == ["date"]


def test_warm_correlations_for_series_skips_submitted_pnl_json_loads(client, storage, monkeypatch):
    from types import SimpleNamespace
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
    orig_json = repo_module.json

    def tracking_loads(raw, *args, **kwargs):
        nonlocal pnl_loads_calls
        if isinstance(raw, str) and '"ret"' in raw:
            pnl_loads_calls += 1
        return orig_json.loads(raw, *args, **kwargs)

    monkeypatch.setattr(
        repo_module,
        "json",
        SimpleNamespace(loads=tracking_loads, dumps=orig_json.dumps),
    )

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


def test_metadata_rename_preserves_correlation_cache_and_avoids_list_alphas(client, storage, monkeypatch):
    import polars as pl
    from alphalab.dashboard.app import SubmittedCorrelationCache, _correlations_for_series

    alpha = make_alpha(client, "Original Name")
    path = f"/api/alphas/{alpha['id']}"
    assert client.post(f"{path}/versions", json=QUERY).status_code == 201
    assert client.post(f"{path}/submit").status_code == 200

    # Warm the app-level correlation cache
    first = client.post("/api/evaluate", json=QUERY)
    assert first.status_code == 200
    assert first.json()["correlations"][0]["name"] == "Original Name"

    # Track calls to get_submitted_pnl and forbid list_alphas during correlation lookup
    pnl_fetches = 0
    orig_get_submitted_pnl = AlphaRepository.get_submitted_pnl

    def counting_get_submitted_pnl(self):
        nonlocal pnl_fetches
        pnl_fetches += 1
        return orig_get_submitted_pnl(self)

    def forbid_list_alphas(self):
        raise AssertionError("list_alphas() should not be called by _correlations_for_series()")

    monkeypatch.setattr(AlphaRepository, "get_submitted_pnl", counting_get_submitted_pnl)
    monkeypatch.setattr(AlphaRepository, "list_alphas", forbid_list_alphas)

    # Renaming the submitted alpha via PATCH does not invalidate the cache
    patched = client.patch(path, json={"name": "Renamed Alpha", "tags": ["momentum"]})
    assert patched.status_code == 200

    second = client.post("/api/evaluate", json=QUERY)
    assert second.status_code == 200
    assert second.json()["correlations"][0]["name"] == "Renamed Alpha"
    assert pnl_fetches == 0

    # Direct _correlations_for_series check also skips list_alphas and reflects rename
    cache = SubmittedCorrelationCache()
    series = pl.Series("pnl", [0.0, 0.0, -2.0, 8 / 3, 2 / 3, 16 / 3], dtype=pl.Float64)
    with closing(AlphaRepository(storage / "alphas" / "alphas.db", initialize=False)) as repo:
        _, cold = _correlations_for_series(repo, series, 1.5, DAYS, cache=cache)
        assert pnl_fetches == 1
        assert cold[0].name == "Renamed Alpha"

        repo.update_metadata(alpha["id"], {"name": "Renamed Again"})
        _, warm = _correlations_for_series(repo, series, 1.5, DAYS, cache=cache)
        assert pnl_fetches == 1
        assert warm[0].name == "Renamed Again"


@pytest.mark.parametrize("expression", [
    "ts_regression(close, volume, 5, lag=-10000000)",
    "ts_regression(close, volume, 5, lag=-1)",
    "group_backfill(close, sector, -10000000)",
    "group_backfill(close, sector, 0)",
])
def test_invalid_numba_lag_and_window_bounds_return_422(storage, expression):
    lake = storage / "lake" / "alphalab"
    put_matrix(lake, "close", DAYS, [[2.0, None]] + [[2.0, -1.0]] * (len(DAYS) - 1), sec_ids=(1, 2))
    put_matrix(lake, "volume", DAYS, [[100.0, 200.0]] * len(DAYS), sec_ids=(1, 2))
    put_matrix(lake, "sector", DAYS, [[1.0, 1.0]] * len(DAYS), sec_ids=(1, 2))

    with TestClient(create_app(storage, conventions=CONVENTIONS), base_url=ORIGIN) as browser:
        response = browser.post("/api/evaluate", json={**QUERY, "expression": expression})
        assert response.status_code == 422, response.text
        assert response.json()["detail"]


def test_draft_authoring_workflow_simulates_once_and_preserves_preview(storage, monkeypatch):
    import alphalab.dashboard.simulation as sim_module

    sim_calls = 0
    orig_sim = sim_module.simulate

    def counting_sim(*args, **kwargs):
        nonlocal sim_calls
        sim_calls += 1
        return orig_sim(*args, **kwargs)

    monkeypatch.setattr(sim_module, "simulate", counting_sim)

    with TestClient(create_app(storage, conventions=CONVENTIONS), base_url=ORIGIN) as browser:
        baseline = make_alpha(browser, "Baseline")
        baseline_path = f"/api/alphas/{baseline['id']}"
        assert browser.post(f"{baseline_path}/versions", json=QUERY).status_code == 201
        assert browser.post(f"{baseline_path}/submit").status_code == 200

        sim_calls = 0
        draft = make_alpha(browser, "Draft")
        draft_path = f"/api/alphas/{draft['id']}"
        draft_query = {**QUERY, "expression": "signal = -close * 2\nsignal"}
        assert browser.post(f"{draft_path}/versions", json=draft_query).status_code == 201

        # 1. Select draft -> GET /correlations (preview=False) warms cache
        corr_first = browser.get(f"{draft_path}/correlations")
        assert corr_first.status_code == 200, corr_first.text
        assert sim_calls == 1

        # 2. Click Run -> POST /evaluate (preview=True) reuses cached simulation + preview
        eval_resp = browser.post("/api/evaluate", json=draft_query)
        assert eval_resp.status_code == 200, eval_resp.text
        eval_data = eval_resp.json()
        assert sim_calls == 1
        assert eval_data["preview"] == [{
            "name": "Expression output", "date": draft_query["endDate"],
            "instruments": [{"id": "1", "value": -4.0}, {"id": "2", "value": 2.0}],
        }, {
            "name": "signal", "date": draft_query["endDate"],
            "instruments": [{"id": "1", "value": -4.0}, {"id": "2", "value": 2.0}],
        }]
        assert eval_data["correlations"] == corr_first.json()

        # 3. Re-select draft -> GET /correlations hits cache
        corr_second = browser.get(f"{draft_path}/correlations")
        assert corr_second.status_code == 200
        assert corr_second.json() == corr_first.json()
        assert sim_calls == 1

        # 4. Submit draft -> POST /submit hits cache
        submit_resp = browser.post(f"{draft_path}/submit")
        assert submit_resp.status_code == 200, submit_resp.text
        assert submit_resp.json() == {"passed": True, "correlations": corr_first.json()}
        assert sim_calls == 1


def _signal_single_flight_waiters(monkeypatch, sim_module):
    """Return an Event set once a request blocks as a single-flight waiter (deterministic, no sleeps)."""
    from threading import Event

    waiting = Event()

    class _SignallingEvent(Event):
        def wait(self, timeout=None):
            waiting.set()
            return super().wait(timeout)

    class _SignallingFlight(sim_module._InFlight):
        __slots__ = ()

        def __init__(self) -> None:
            super().__init__()
            self.done = _SignallingEvent()

    monkeypatch.setattr(sim_module, "_InFlight", _SignallingFlight)
    return waiting


def test_concurrent_correlations_and_evaluate_coalesce_via_single_flight(storage, monkeypatch):
    from threading import Event
    import alphalab.dashboard.simulation as sim_module

    orig_sim = sim_module.simulate
    sim_calls = 0
    entered = Event()
    release = Event()

    def gated_sim(*args, **kwargs):
        nonlocal sim_calls
        sim_calls += 1
        entered.set()
        assert release.wait(timeout=5.0), "timed out waiting to release single-flight leader"
        return orig_sim(*args, **kwargs)

    with TestClient(create_app(storage, conventions=CONVENTIONS), base_url=ORIGIN) as browser:
        baseline = make_alpha(browser, "Baseline")
        baseline_path = f"/api/alphas/{baseline['id']}"
        assert browser.post(f"{baseline_path}/versions", json=QUERY).status_code == 201
        assert browser.post(f"{baseline_path}/submit").status_code == 200

        draft = make_alpha(browser, "Draft")
        draft_path = f"/api/alphas/{draft['id']}"
        draft_query = {**QUERY, "expression": "signal = -close * 2\nsignal"}
        assert browser.post(f"{draft_path}/versions", json=draft_query).status_code == 201

        monkeypatch.setattr(sim_module, "simulate", gated_sim)
        waiting = _signal_single_flight_waiters(monkeypatch, sim_module)

        with ThreadPoolExecutor(max_workers=2) as pool:
            corr_future = pool.submit(browser.get, f"{draft_path}/correlations")
            assert entered.wait(timeout=5.0)
            eval_future = pool.submit(browser.post, "/api/evaluate", json=draft_query)
            assert waiting.wait(timeout=5.0), "evaluate never joined the in-flight simulation"
            release.set()

            corr_resp = corr_future.result(timeout=5.0)
            eval_resp = eval_future.result(timeout=5.0)

        assert sim_calls == 1
        assert corr_resp.status_code == 200, corr_resp.text
        assert eval_resp.status_code == 200, eval_resp.text
        eval_data = eval_resp.json()
        assert eval_data["correlations"] == corr_resp.json()
        assert [row["name"] for row in eval_data["preview"]] == ["Expression output", "signal"]


def test_simulation_cache_hit_skips_global_lock_and_preserves_preview_contract(storage, monkeypatch):
    import alphalab.dashboard.simulation as sim_module

    captured: list[sim_module.DashboardSimulation] = []
    orig_init = sim_module.DashboardSimulation.__init__

    def capturing_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        captured.append(self)

    monkeypatch.setattr(sim_module.DashboardSimulation, "__init__", capturing_init)

    with TestClient(create_app(storage, conventions=CONVENTIONS), base_url=ORIGIN) as browser:
        sim = captured[-1]
        draft = make_alpha(browser, "Draft")
        draft_path = f"/api/alphas/{draft['id']}"
        assert browser.post(f"{draft_path}/versions", json=QUERY).status_code == 201

        # Warm the cache via preview=False
        req = sim_module.EvaluationRequest(**QUERY)
        res_cold, preview_cold = sim.run(req, preview=False)
        assert preview_cold == []

        # Holding sim._lock must NOT block cache hits (direct or via HTTP /correlations). Run the hits on a
        # daemon thread with a timeout so a regression fails instead of hanging CI.
        outcome: dict[str, object] = {}

        def hits() -> None:
            res_hit, preview_hit = sim.run(req, preview=True)
            outcome["same"] = res_hit is res_cold
            outcome["names"] = [row.name for row in preview_hit]
            # Mutating returned preview list must not corrupt the cached tuple
            preview_hit.clear()
            _, preview_again = sim.run(req, preview=True)
            outcome["names_again"] = [row.name for row in preview_again]
            corr_resp = browser.get(f"{draft_path}/correlations")
            outcome["corr"] = (corr_resp.status_code, corr_resp.json())

        with sim._lock:
            worker = threading.Thread(target=hits, daemon=True)
            worker.start()
            worker.join(timeout=30.0)
            assert not worker.is_alive(), "cache hit blocked on the global simulation lock"
        assert outcome["same"] is True
        assert outcome["names"] == outcome["names_again"] == ["Expression output", "signal"]
        assert outcome["corr"] == (200, [])


def test_single_flight_error_propagates_without_caching_or_deadlock(storage, monkeypatch):
    from threading import Event
    from alphalab.dsl import AlphaError
    import alphalab.dashboard.simulation as sim_module

    orig_sim = sim_module.simulate
    sim_calls = 0
    entered = Event()
    release = Event()

    def failing_once_sim(*args, **kwargs):
        nonlocal sim_calls
        sim_calls += 1
        if sim_calls == 1:
            entered.set()
            assert release.wait(timeout=5.0)
            raise AlphaError("simulated failure")
        return orig_sim(*args, **kwargs)

    monkeypatch.setattr(sim_module, "simulate", failing_once_sim)

    sim = sim_module.DashboardSimulation(storage, CONVENTIONS)
    req = sim_module.EvaluationRequest(**QUERY)
    waiting = _signal_single_flight_waiters(monkeypatch, sim_module)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(sim.run, req, preview=False)
        assert entered.wait(timeout=5.0)
        f2 = pool.submit(sim.run, req, preview=True)
        assert waiting.wait(timeout=5.0), "second run never joined the in-flight simulation"
        release.set()

        with pytest.raises(AlphaError, match="simulated failure"):
            f1.result(timeout=5.0)
        with pytest.raises(AlphaError, match="simulated failure"):
            f2.result(timeout=5.0)

    assert sim_calls == 1
    assert len(sim._cache) == 0
    assert len(sim._inflight) == 0

    # Subsequent retry executes cleanly and populates the cache
    result, preview = sim.run(req, preview=True)
    assert sim_calls == 2
    assert len(sim._cache) == 1
    assert result.dates == DAYS
    assert [row.name for row in preview] == ["Expression output", "signal"]


def test_simulation_cache_lru_eviction_by_entries_and_bytes(storage, monkeypatch):
    import alphalab.dashboard.simulation as sim_module

    orig_sim = sim_module.simulate
    sim_calls = 0

    def counting_sim(*args, **kwargs):
        nonlocal sim_calls
        sim_calls += 1
        return orig_sim(*args, **kwargs)

    monkeypatch.setattr(sim_module, "simulate", counting_sim)

    q_a = sim_module.EvaluationRequest(**{**QUERY, "expression": "close"})
    q_b = sim_module.EvaluationRequest(**{**QUERY, "expression": "-close"})
    q_c = sim_module.EvaluationRequest(**{**QUERY, "expression": "truncate(close, 0.25)"})
    q_d = sim_module.EvaluationRequest(**{**QUERY, "expression": "truncate(close, 0.5)"})

    sim = sim_module.DashboardSimulation(storage, CONVENTIONS, cache_max_entries=2)
    sim.run(q_a)
    sim.run(q_b)
    assert sim_calls == 2
    assert len(sim._cache) == 2

    # Touch q_a so q_b becomes LRU
    sim.run(q_a)
    assert sim_calls == 2

    # Inserting q_c evicts q_b
    sim.run(q_c)
    assert sim_calls == 3
    assert len(sim._cache) == 2
    assert sim._cache.evictions == 1

    # q_a is still cached; q_b was evicted; q_d differs from q_c by truncation
    sim.run(q_a)
    assert sim_calls == 3
    sim.run(q_d)
    assert sim_calls == 4
    assert len(sim._cache) == 2
    assert sim._cache.evictions == 2

    # Byte-bounded eviction
    single_size = sim._cache.bytes // len(sim._cache)
    byte_sim = sim_module.DashboardSimulation(
        storage, CONVENTIONS, cache_max_entries=32, cache_max_bytes=single_size + single_size // 2,
    )
    byte_sim.run(q_a)
    assert len(byte_sim._cache) == 1
    assert byte_sim._cache.evictions == 0
    byte_sim.run(q_b)
    assert len(byte_sim._cache) == 1
    assert byte_sim._cache.evictions == 1
    assert byte_sim._cache.bytes <= byte_sim._cache.max_bytes


def test_group_backfill_high_cardinality_returns_422_and_categorical_returns_200(tmp_path):
    from datetime import timedelta
    import numpy as np

    n_days, n_secs = 100, 50  # 5,000 distinct continuous values (> 4096 cap)
    days = [date(2023, 1, 2) + timedelta(days=i) for i in range(n_days)]
    sec_ids = tuple(range(1, n_secs + 1))
    rng = np.random.default_rng(123)
    close = (np.arange(n_days * n_secs, dtype=np.float64).reshape(n_days, n_secs) * 0.01 + 10.0).tolist()
    returns = (rng.standard_normal((n_days, n_secs)) * 0.01).tolist()
    sector = [[float(j % 5) for j in range(n_secs)] for _ in range(n_days)]

    lake = tmp_path / "lake" / "alphalab"
    write_calendar(lake, days + [days[-1] + timedelta(days=1)])
    put_universe(lake, "TOP3000", [(day, sec) for day in days for sec in sec_ids])
    put_matrix(lake, "close", days, close, sec_ids=sec_ids)
    put_matrix(lake, "returns", days, returns, sec_ids=sec_ids)
    put_matrix(lake, "sector", days, sector, sec_ids=sec_ids)

    base_query = {
        "universe": "TOP3000",
        "startDate": days[0].isoformat(),
        "endDate": days[-1].isoformat(),
    }
    with TestClient(create_app(tmp_path, conventions=CONVENTIONS), base_url=ORIGIN) as browser:
        ok = browser.post("/api/evaluate", json={**base_query, "expression": "group_backfill(returns, sector, 5)"})
        assert ok.status_code == 200, ok.text

        rejected = browser.post("/api/evaluate", json={**base_query, "expression": "group_backfill(returns, close, 5)"})
        assert rejected.status_code == 422, rejected.text
        assert "cardinality" in rejected.json()["detail"].lower()

        rowwise = browser.post("/api/evaluate", json={**base_query, "expression": "group_neutralize(returns, close)"})
        assert rowwise.status_code == 200, rowwise.text


def test_evaluate_rejects_unbounded_scalar_growth_and_oversized_ast(client):
    control = "x = 2 ** 65536\nclose"
    mult_expr = "x = 2\n" + "x = x * x\n" * 16 + "close"
    op_expr = "x = 2\n" + "x = multiply(x, x)\n" * 16 + "close"
    huge_literal = f"x = {'9' * 400}\nclose"
    too_many_stmts = "x = 1\n" * 101 + "close"
    too_many_nodes = "add(" + ", ".join(["close"] * 1200) + ")"

    for expr in (control, mult_expr, op_expr, huge_literal, too_many_stmts, too_many_nodes):
        resp = client.post("/api/evaluate", json={**QUERY, "expression": expr})
        assert resp.status_code == 422, f"expected 422 for {expr[:60]!r}, got {resp.status_code}: {resp.text}"

    # Normal expressions with integer arithmetic in window arguments still succeed
    ok = client.post("/api/evaluate", json={**QUERY, "expression": "ts_delta(close, 1 * 2)"})
    assert ok.status_code == 200, ok.text

def test_correlation_cache_single_flight_coalesces_concurrent_cold_misses(tmp_path, monkeypatch):
    from threading import Event
    import alphalab.dashboard.app as app_module

    db_path = tmp_path / "single_flight.db"
    with closing(AlphaRepository(db_path)) as repo:
        repo.create_alpha(Alpha(id="a", name="A", status="submitted"))
        repo.create_version(Version(
            "a-v1", "a", 1, "close", sharpe=1.2,
            pnl_data=[{"date": "2024-01-02", "ret": 0.01}, {"date": "2024-01-03", "ret": -0.02}],
        ))

    snapshot_calls = 0
    entered = Event()
    release = Event()
    orig_snapshot = AlphaRepository.get_submitted_snapshot

    def gated_snapshot(self, cached_fingerprint=None):
        nonlocal snapshot_calls
        snapshot_calls += 1
        entered.set()
        assert release.wait(timeout=5.0), "timed out waiting to release single-flight leader"
        return orig_snapshot(self, cached_fingerprint)

    waiters_joined = 0
    waiters_lock = threading.Lock()
    all_waiters_ready = Event()
    n_threads = 4

    class _SignallingEvent(Event):
        def wait(self, timeout=None):
            nonlocal waiters_joined
            with waiters_lock:
                waiters_joined += 1
                if waiters_joined >= n_threads - 1:
                    all_waiters_ready.set()
            return super().wait(timeout)

    class _SignallingFlight(app_module._CorrelationFlight):
        __slots__ = ()

        def __init__(self) -> None:
            super().__init__()
            self.done = _SignallingEvent()

    monkeypatch.setattr(AlphaRepository, "get_submitted_snapshot", gated_snapshot)
    monkeypatch.setattr(app_module, "_CorrelationFlight", _SignallingFlight)

    cache = app_module.SubmittedCorrelationCache()

    def worker():
        with closing(AlphaRepository(db_path, initialize=False)) as r:
            return cache.get(r)

    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        leader_future = pool.submit(worker)
        assert entered.wait(timeout=5.0)
        waiter_futures = [pool.submit(worker) for _ in range(n_threads - 1)]
        assert all_waiters_ready.wait(timeout=5.0), "waiters did not join the in-flight rebuild"
        release.set()

        results = [leader_future.result(timeout=5.0)] + [f.result(timeout=5.0) for f in waiter_futures]

    assert snapshot_calls == 1
    assert all(idx is results[0] for idx in results)
    assert results[0]._alpha_ids == ("a",)


def test_correlation_cache_single_flight_error_propagates_and_recovers(tmp_path, monkeypatch):
    from threading import Event
    import alphalab.dashboard.app as app_module

    db_path = tmp_path / "single_flight_err.db"
    with closing(AlphaRepository(db_path)) as repo:
        repo.create_alpha(Alpha(id="a", name="A", status="submitted"))
        repo.create_version(Version(
            "a-v1", "a", 1, "close", sharpe=1.2,
            pnl_data=[{"date": "2024-01-02", "ret": 0.01}, {"date": "2024-01-03", "ret": -0.02}],
        ))

    snapshot_calls = 0
    entered = Event()
    release = Event()
    waiter_joined = Event()
    orig_snapshot = AlphaRepository.get_submitted_snapshot

    def failing_once_snapshot(self, cached_fingerprint=None):
        nonlocal snapshot_calls
        snapshot_calls += 1
        if snapshot_calls == 1:
            entered.set()
            assert release.wait(timeout=5.0)
            raise RuntimeError("snapshot failure")
        return orig_snapshot(self, cached_fingerprint)

    class _SignallingEvent(Event):
        def wait(self, timeout=None):
            waiter_joined.set()
            return super().wait(timeout)

    class _SignallingFlight(app_module._CorrelationFlight):
        __slots__ = ()

        def __init__(self) -> None:
            super().__init__()
            self.done = _SignallingEvent()

    monkeypatch.setattr(AlphaRepository, "get_submitted_snapshot", failing_once_snapshot)
    monkeypatch.setattr(app_module, "_CorrelationFlight", _SignallingFlight)

    cache = app_module.SubmittedCorrelationCache()

    def worker():
        with closing(AlphaRepository(db_path, initialize=False)) as r:
            return cache.get(r)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(worker)
        assert entered.wait(timeout=5.0)
        f2 = pool.submit(worker)
        assert waiter_joined.wait(timeout=5.0)
        release.set()

        with pytest.raises(RuntimeError, match="snapshot failure"):
            f1.result(timeout=5.0)
        with pytest.raises(RuntimeError, match="snapshot failure"):
            f2.result(timeout=5.0)

    assert snapshot_calls == 1
    assert cache._inflight is None

    # Subsequent retry recovers cleanly
    recovered = worker()
    assert snapshot_calls == 2
    assert recovered._alpha_ids == ("a",)


def test_dashboard_incremental_cache_avoids_rebuild_on_submit_delete_and_rebuilds_on_external_write(
    client, storage, monkeypatch,
):
    # Warm cache on empty journal
    assert client.post("/api/evaluate", json=QUERY).json()["correlations"] == []

    snapshot_calls = 0
    orig_snapshot = AlphaRepository.get_submitted_snapshot

    def counting_snapshot(self, cached_fingerprint=None):
        nonlocal snapshot_calls
        snapshot_calls += 1
        return orig_snapshot(self, cached_fingerprint)

    monkeypatch.setattr(AlphaRepository, "get_submitted_snapshot", counting_snapshot)

    # 1. Submit first alpha -> incremental update, zero full snapshot rebuilds
    first = make_alpha(client, "First")
    first_path = f"/api/alphas/{first['id']}"
    first_ver = client.post(f"{first_path}/versions", json=QUERY).json()
    assert client.post(f"{first_path}/submit").status_code == 200

    after_first = client.post("/api/evaluate", json=QUERY).json()["correlations"]
    assert snapshot_calls == 0
    assert [item["id"] for item in after_first] == [first_ver["id"]]
    assert after_first[0]["correlation"] == pytest.approx(1.0)

    # 2. Submit second (uncorrelated/negative) alpha -> incremental update, zero full snapshot rebuilds
    second = make_alpha(client, "Second")
    second_path = f"/api/alphas/{second['id']}"
    second_ver = client.post(f"{second_path}/versions", json={**QUERY, "expression": "-close"}).json()
    assert client.post(f"{second_path}/submit").status_code == 200

    after_second = client.post("/api/evaluate", json=QUERY).json()["correlations"]
    assert snapshot_calls == 0
    assert {item["id"] for item in after_second} == {first_ver["id"], second_ver["id"]}

    # 3. Delete first alpha -> incremental update, zero full snapshot rebuilds
    assert client.delete(first_path).status_code == 204
    after_delete = client.post("/api/evaluate", json=QUERY).json()["correlations"]
    assert snapshot_calls == 0
    assert [item["id"] for item in after_delete] == [second_ver["id"]]

    # 4. Direct external SQLite write on a separate connection -> cache detects rev mismatch and rebuilds once
    pnl = client.post("/api/evaluate", json=QUERY).json()["pnl"]
    ext_pnl = [{"date": pt["date"], "ret": pt["pnl"]} for pt in pnl]
    with closing(sqlite3.connect(storage / "alphas" / "alphas.db")) as ext_conn:
        ext_conn.execute(
            "INSERT INTO alphas (id, name, status, submitted_version_id) VALUES (?, ?, 'submitted', ?)",
            ("ext", "External", "ext-v1"),
        )
        ext_conn.execute(
            "INSERT INTO versions (id, alpha_id, version_num, expression, sharpe, pnl_data) VALUES (?, ?, 1, 'close', ?, ?)",
            ("ext-v1", "ext", 2.0, json.dumps(ext_pnl)),
        )
        ext_conn.commit()

    after_external = client.post("/api/evaluate", json=QUERY).json()["correlations"]
    assert snapshot_calls == 1
    assert {item["id"] for item in after_external} == {second_ver["id"], "ext-v1"}

    # Subsequent evaluate hits the rebuilt warm cache
    again = client.post("/api/evaluate", json=QUERY).json()["correlations"]
    assert snapshot_calls == 1
    assert again == after_external


def test_submit_skips_pnl_json_deserialization_on_latest_version_lookups(client, storage, monkeypatch):
    from types import SimpleNamespace
    import alphalab.brain.journal.repository as repo_module

    # Create and submit an alpha so its latest version already has stored pnl_data JSON in SQLite
    alpha = make_alpha(client, "Submitted")
    path = f"/api/alphas/{alpha['id']}"
    assert client.post(f"{path}/versions", json=QUERY).status_code == 201
    assert client.post(f"{path}/submit").status_code == 200

    # Instrument json.loads and latest_version
    pnl_loads_calls = 0
    orig_json = repo_module.json

    def tracking_loads(raw, *args, **kwargs):
        nonlocal pnl_loads_calls
        if isinstance(raw, str) and '"ret"' in raw:
            pnl_loads_calls += 1
        return orig_json.loads(raw, *args, **kwargs)

    latest_version_calls: list[tuple[str, bool]] = []
    orig_latest_version = AlphaRepository.latest_version

    def spying_latest_version(self, alpha_id, include_pnl=True):
        latest_version_calls.append((alpha_id, include_pnl))
        return orig_latest_version(self, alpha_id, include_pnl=include_pnl)

    monkeypatch.setattr(
        repo_module,
        "json",
        SimpleNamespace(loads=tracking_loads, dumps=orig_json.dumps),
    )
    monkeypatch.setattr(AlphaRepository, "latest_version", spying_latest_version)

    # Re-submitting reads latest_version twice on a row that has stored pnl_data JSON
    resubmit = client.post(f"{path}/submit")
    assert resubmit.status_code == 200, resubmit.text
    assert pnl_loads_calls == 0
    assert latest_version_calls == [(alpha["id"], False), (alpha["id"], False)]




from datetime import date
from pathlib import Path
import socket
import threading
import time

import pytest
import uvicorn

from alphalab.dashboard.app import create_app
from alphalab.sim.settings import Conventions
from tests.unit.sim.conftest import put_matrix, put_universe, write_calendar

ROOT = Path(__file__).resolve().parents[3]
APP_JS = ROOT / "src" / "alphalab" / "dashboard" / "static" / "app.js"
DAYS = [date.fromisoformat(day) for day in (
    "2023-12-28", "2023-12-29", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05",
)]
CONVENTIONS = Conventions(booksize=100.0, excluded_windows=(), price_adjustment="raw")


@pytest.fixture
def dashboard_server(tmp_path):
    lake = tmp_path / "lake" / "alphalab"
    write_calendar(lake, DAYS + [date(2024, 1, 8)])
    put_universe(lake, "TOP3000", [(day, sec) for day in DAYS for sec in (1, 2)])
    put_matrix(lake, "close", DAYS, [[2.0, -1.0]] * len(DAYS), sec_ids=(1, 2))
    put_matrix(lake, "returns", DAYS, [[ret, 0.0] for ret in (.01, .02, -.03, .04, .01, .08)], sec_ids=(1, 2))

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    app = create_app(tmp_path, conventions=CONVENTIONS)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.monotonic() + 10.0
    while not server.started:
        assert time.monotonic() < deadline, "Dashboard server failed to start"
        time.sleep(0.02)

    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


@pytest.fixture
def browser_page():
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1280, "height": 900})
        page = context.new_page()
        try:
            yield page
        finally:
            context.close()
            browser.close()


def _active_element_info(page):
    return page.evaluate("() => ({tag: document.activeElement?.tagName, id: document.activeElement?.id})")


def test_focus_guard_and_fallbacks_wired_in_app_js():
    js = APP_JS.read_text(encoding="utf-8")
    assert '"main"' in js
    assert "function canFocus(element)" in js
    assert 'element.closest("[inert]")' in js
    assert 'element.hasAttribute("tabindex")' in js
    assert "async function perform(progress, operation, fallbackFocus = [])" in js
    assert "!canFocus(document.activeElement)" in js
    assert "focused !== document.body" in js
    assert "[ui.expression]" in js
    assert '[ui["alpha-name"], ui["alpha-select"]]' in js
    assert '[ui.expression, ui["new-alpha"]]' in js


def test_initial_load_leaves_focus_untouched(dashboard_server, browser_page):
    browser_page.goto(dashboard_server, wait_until="domcontentloaded")
    browser_page.locator("#status").filter(has_text="Ready").wait_for()
    assert _active_element_info(browser_page) == {"tag": "BODY", "id": ""}


def test_save_details_keyboard_moves_focus_to_alpha_name_and_returns_on_error(dashboard_server, browser_page):
    browser_page.goto(dashboard_server, wait_until="domcontentloaded")
    browser_page.locator("#status").filter(has_text="Ready").wait_for()

    browser_page.fill("#alpha-name", "Momentum Alpha")
    save_button = browser_page.locator("#save-details")
    assert save_button.is_enabled()

    fail_once = True

    def handle_create(route):
        nonlocal fail_once
        if route.request.method == "POST" and fail_once:
            fail_once = False
            route.fulfill(status=500, content_type="application/json", body='{"detail": "Save failed"}')
        else:
            route.continue_()

    browser_page.route("**/api/alphas", handle_create)

    save_button.focus()
    browser_page.keyboard.press("Enter")
    browser_page.locator("#status").filter(has_text="Action failed").wait_for()
    assert save_button.is_enabled()
    assert _active_element_info(browser_page) == {"tag": "BUTTON", "id": "save-details"}

    browser_page.keyboard.press("Enter")
    browser_page.locator("#status").filter(has_text="Details saved").wait_for()
    assert save_button.is_disabled()
    assert _active_element_info(browser_page) == {"tag": "INPUT", "id": "alpha-name"}


def test_delete_alpha_keyboard_moves_focus_to_expression_and_returns_on_error(dashboard_server, browser_page):
    browser_page.goto(dashboard_server, wait_until="domcontentloaded")
    browser_page.locator("#status").filter(has_text="Ready").wait_for()

    browser_page.fill("#alpha-name", "Disposable Alpha")
    browser_page.click("#save-details")
    browser_page.locator("#status").filter(has_text="Details saved").wait_for()

    delete_button = browser_page.locator("#delete-alpha")
    assert delete_button.is_enabled()

    browser_page.on("dialog", lambda dialog: dialog.accept())

    fail_once = True

    def handle_delete(route):
        nonlocal fail_once
        if route.request.method == "DELETE" and fail_once:
            fail_once = False
            route.fulfill(status=500, content_type="application/json", body='{"detail": "Delete failed"}')
        else:
            route.continue_()

    browser_page.route("**/api/alphas/*", handle_delete)

    delete_button.focus()
    browser_page.keyboard.press("Enter")
    browser_page.locator("#status").filter(has_text="Action failed").wait_for()
    assert delete_button.is_enabled()
    assert _active_element_info(browser_page) == {"tag": "BUTTON", "id": "delete-alpha"}

    browser_page.keyboard.press("Enter")
    browser_page.locator("#status").filter(has_text="Alpha deleted").wait_for()
    assert delete_button.is_disabled()
    assert _active_element_info(browser_page) == {"tag": "TEXTAREA", "id": "expression"}


def test_retry_keyboard_moves_focus_to_expression_and_returns_on_error(dashboard_server, browser_page):
    failures_remaining = 2

    def handle_alphas(route):
        nonlocal failures_remaining
        if route.request.method == "GET" and failures_remaining > 0:
            failures_remaining -= 1
            route.fulfill(status=500, content_type="application/json", body='{"detail": "Library unavailable"}')
        else:
            route.continue_()

    browser_page.route("**/api/alphas", handle_alphas)

    browser_page.goto(dashboard_server, wait_until="domcontentloaded")
    browser_page.locator("#status").filter(has_text="Action failed").wait_for()
    retry_button = browser_page.locator("#retry")
    retry_button.wait_for(state="visible")

    retry_button.focus()
    with browser_page.expect_response(lambda response: response.url.endswith("/api/alphas") and response.status == 500):
        browser_page.keyboard.press("Enter")
    browser_page.locator("#status").filter(has_text="Action failed").wait_for()
    assert retry_button.is_visible()
    assert retry_button.is_enabled()
    assert _active_element_info(browser_page) == {"tag": "BUTTON", "id": "retry"}

    browser_page.keyboard.press("Enter")
    browser_page.locator("#status").filter(has_text="Ready").wait_for()
    retry_button.wait_for(state="hidden")
    assert _active_element_info(browser_page) == {"tag": "TEXTAREA", "id": "expression"}


def test_delete_alpha_fast_microtask_response_restores_focus_to_expression(dashboard_server, browser_page):
    browser_page.goto(dashboard_server, wait_until="domcontentloaded")
    browser_page.locator("#status").filter(has_text="Ready").wait_for()

    browser_page.fill("#alpha-name", "Fast Delete Alpha")
    browser_page.click("#save-details")
    browser_page.locator("#status").filter(has_text="Details saved").wait_for()

    delete_button = browser_page.locator("#delete-alpha")
    assert delete_button.is_enabled()

    browser_page.on("dialog", lambda dialog: dialog.accept())
    browser_page.evaluate("""() => {
      const originalFetch = window.fetch.bind(window);
      window.fetch = (input, init) => {
        if ((init?.method || "GET").toUpperCase() === "DELETE") {
          return Promise.resolve(new Response(null, {status: 204}));
        }
        return originalFetch(input, init);
      };
    }""")

    delete_button.focus()
    browser_page.keyboard.press("Enter")
    browser_page.locator("#status").filter(has_text="Alpha deleted").wait_for()
    browser_page.evaluate(
        "() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))"
    )
    assert delete_button.is_disabled()
    assert _active_element_info(browser_page) == {"tag": "TEXTAREA", "id": "expression"}


def test_perform_preserves_user_focus_moved_while_busy(dashboard_server, browser_page):
    browser_page.goto(dashboard_server, wait_until="domcontentloaded")
    browser_page.locator("#status").filter(has_text="Ready").wait_for()

    browser_page.fill("#alpha-name", "Focus Preserved Alpha")
    save_button = browser_page.locator("#save-details")
    assert save_button.is_enabled()

    browser_page.evaluate("""() => {
      const originalFetch = window.fetch.bind(window);
      window.fetch = (input, init) => {
        const url = typeof input === "string" ? input : input.url;
        if ((init?.method || "GET").toUpperCase() === "POST" && url.endsWith("/api/alphas")) {
          return new Promise(resolve => {
            window.__resolvePendingSave = () => resolve(originalFetch(input, init));
          });
        }
        return originalFetch(input, init);
      };
    }""")

    save_button.focus()
    browser_page.keyboard.press("Enter")
    browser_page.locator("#status").filter(has_text="Saving details…").wait_for()

    browser_page.locator("#expression").focus()
    assert _active_element_info(browser_page) == {"tag": "TEXTAREA", "id": "expression"}

    browser_page.evaluate("() => window.__resolvePendingSave()")
    browser_page.locator("#status").filter(has_text="Details saved").wait_for()
    browser_page.evaluate(
        "() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))"
    )
    assert save_button.is_disabled()
    assert _active_element_info(browser_page) == {"tag": "TEXTAREA", "id": "expression"}

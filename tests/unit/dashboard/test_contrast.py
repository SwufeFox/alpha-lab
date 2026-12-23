from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[3]
DASHBOARD_CSS = ROOT / "src" / "alphalab" / "dashboard" / "static" / "styles.css"
DASHBOARD_HTML = ROOT / "src" / "alphalab" / "dashboard" / "static" / "index.html"
DASHBOARD_JS = ROOT / "src" / "alphalab" / "dashboard" / "static" / "app.js"
DOCS_CSS = ROOT / "pages" / "public" / "styles.css"


def _channel_luminance(value: int) -> float:
    srgb = value / 255.0
    return srgb / 12.92 if srgb <= 0.03928 else ((srgb + 0.055) / 1.055) ** 2.4


def _relative_luminance(hex_color: str) -> float:
    code = hex_color.lstrip("#")
    if len(code) == 3:
        code = "".join(ch * 2 for ch in code)
    r, g, b = (int(code[i : i + 2], 16) for i in (0, 2, 4))
    return 0.2126 * _channel_luminance(r) + 0.7152 * _channel_luminance(g) + 0.0722 * _channel_luminance(b)


def contrast_ratio(fg: str, bg: str) -> float:
    l1 = _relative_luminance(fg)
    l2 = _relative_luminance(bg)
    lighter, darker = max(l1, l2), min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


def parse_css_vars(css: str, selector: str) -> dict[str, str]:
    pattern = re.compile(rf"{re.escape(selector)}\s*\{{([^}}]*)\}}", re.MULTILINE)
    match = pattern.search(css)
    assert match, f"Selector {selector!r} not found"
    return dict(re.findall(r"(--[a-z0-9-]+)\s*:\s*([^;]+);", match.group(1)))


def test_dashboard_interactive_boundary_tokens_and_contrast():
    css = DASHBOARD_CSS.read_text(encoding="utf-8")
    tokens = parse_css_vars(css, ":root")

    assert tokens["--rule"] == "#d5dfe8"
    assert tokens["--control-border"] == "#6c7f93"
    assert tokens["--control-border-hover"] == "#52687e"
    assert tokens["--chart-zero-line"] == "#6c7f93"

    assert contrast_ratio(tokens["--control-border"], tokens["--surface"]) >= 3.0
    assert contrast_ratio(tokens["--control-border"], tokens["--paper"]) >= 3.0
    assert contrast_ratio(tokens["--control-border-hover"], "#edf3f8") >= 3.0
    assert contrast_ratio(tokens["--chart-zero-line"], tokens["--surface"]) >= 3.0
    assert contrast_ratio(tokens["--focus"], tokens["--surface"]) >= 3.0

    assert re.search(
        r'button,\s*select,\s*input:not\(\[type="range"\]\)\s*\{[^}]*border:\s*1px solid var\(--control-border\);',
        css,
    )
    assert "button:enabled:hover { border-color: var(--control-border-hover); background: #edf3f8; }" in css
    assert ":focus-visible" in css
    assert "@media (forced-colors: active)" in css


def test_dashboard_chart_reads_zero_line_token_with_fallback():
    js = DASHBOARD_JS.read_text(encoding="utf-8")
    assert 'getComputedStyle(document.documentElement).getPropertyValue("--chart-zero-line").trim() || "#6c7f93"' in js
    assert '"#a1b5c8"' not in js


def test_dashboard_form_instructions_and_placeholder_contrast():
    css = DASHBOARD_CSS.read_text(encoding="utf-8")
    html = DASHBOARD_HTML.read_text(encoding="utf-8")
    tokens = parse_css_vars(css, ":root")

    assert contrast_ratio(tokens["--muted"], tokens["--surface"]) >= 4.5
    assert re.search(
        r"input::placeholder\s*\{[^}]*color:\s*var\(--muted\);[^}]*opacity:\s*1;",
        css,
    )
    assert re.search(
        r"\.field-hint\s*\{[^}]*color:\s*var\(--muted\);[^}]*font-size:\s*var\(--text-sm\);[^}]*font-weight:\s*400;",
        css,
    )
    assert re.search(r"\.field-required\s*\{[^}]*font-weight:\s*400;", css)

    forced_colors = re.search(r"@media\s*\(forced-colors:\s*active\)\s*\{([\s\S]*?)\n\}", css)
    assert forced_colors, "@media (forced-colors: active) block not found"
    assert re.search(r"input::placeholder\s*\{[^}]*color:\s*CanvasText;", forced_colors.group(1))

    assert (
        '<label class="field"><span>Name <span class="field-required" aria-hidden="true">(required)</span></span>'
        '<input id="alpha-name" type="text" autocomplete="off" aria-required="true"></label>'
    ) in html
    assert '<label for="tags">Tags</label>' in html
    assert '<input id="tags" type="text" autocomplete="off" aria-describedby="tags-hint">' in html
    assert '<p id="tags-hint" class="field-hint">Separate tags with commas.</p>' in html


def test_docs_interactive_boundary_and_button_tokens_and_contrast():
    css = DOCS_CSS.read_text(encoding="utf-8")
    dark = parse_css_vars(css, ":root")
    light = {**dark, **parse_css_vars(css, ":root[data-theme='light']")}

    assert dark["--border"] == "#252b35"
    assert light["--border"] == "#dfe3e9"
    assert dark["--control-border"] == "#687385"
    assert light["--control-border"] == "#6e798a"

    for theme_name, tokens in (("dark", dark), ("light", light)):
        for surface in ("--bg", "--surface", "--raised"):
            assert contrast_ratio(tokens["--control-border"], tokens[surface]) >= 3.0, (
                f"{theme_name} --control-border on {surface} below 3:1"
            )
        assert contrast_ratio(tokens["--accent"], tokens["--bg"]) >= 3.0
        assert contrast_ratio(tokens["--button"], tokens["--bg"]) >= 3.0
        assert contrast_ratio(tokens["--button-ink"], tokens["--button"]) >= 4.5
        assert contrast_ratio(tokens["--button-ink"], tokens["--button-hover"]) >= 4.5
        assert contrast_ratio(tokens["--text"], tokens["--border"]) >= 4.5

    expected_rules = [
        r"\.main-links \[aria-current\]::after\s*\{[^}]*background:\s*var\(--accent\);",
        r"\.open-search\s*\{[^}]*border:\s*1px solid var\(--control-border\);",
        r"kbd\s*\{[^}]*border:\s*1px solid var\(--control-border\);",
        r"\.hero h1 span\s*\{[^}]*color:\s*var\(--accent\);",
        r"\.primary\s*\{[^}]*background:\s*var\(--button\);\s*color:\s*var\(--button-ink\);",
        r"\.primary:hover\s*\{[^}]*background:\s*var\(--button-hover\);",
        r"\.secondary\s*\{[^}]*border:\s*1px solid var\(--control-border\);",
        r"\.choices \[aria-pressed='true'\]::after\s*\{[^}]*background:\s*var\(--accent\);",
        r"#chart \.guide\s*\{[^}]*stroke:\s*var\(--control-border\);",
        r"\.routes > a\s*\{[^}]*border:\s*1px solid var\(--control-border\);",
        r"\.copy:hover\s*\{[^}]*background:\s*var\(--border\);",
        r"\.search-dialog\s*\{[^}]*border:\s*1px solid var\(--control-border\);",
        r"\.notice:not\(:empty\)\s*\{[^}]*border:\s*1px solid var\(--control-border\);",
    ]
    for pattern in expected_rules:
        assert re.search(pattern, css), f"Missing expected rule matching {pattern}"

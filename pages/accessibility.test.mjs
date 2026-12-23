import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readdirSync, readFileSync } from 'node:fs';
import { before, describe, it } from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const pagesDir = path.dirname(fileURLToPath(import.meta.url));
const distDir = path.join(pagesDir, 'dist');
const examplesModuleUrl = pathToFileURL(path.join(pagesDir, 'public', 'examples.js')).href;

function parseHexColor(hex) {
  const clean = hex.trim().replace(/^#/, '');
  const full = clean.length === 3 ? clean.split('').map(c => c + c).join('') : clean;
  assert.match(full, /^[0-9a-f]{6}$/i, `Expected hex color, got "${hex}"`);
  return [0, 2, 4].map(i => parseInt(full.slice(i, i + 2), 16));
}

function relativeLuminance(rgb) {
  const [r, g, b] = rgb.map(channel => {
    const s = channel / 255;
    return s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function contrastRatio(c1, c2) {
  const l1 = relativeLuminance(Array.isArray(c1) ? c1 : parseHexColor(c1));
  const l2 = relativeLuminance(Array.isArray(c2) ? c2 : parseHexColor(c2));
  return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
}

function alphaBlend(fgHex, bgHex, alpha) {
  const fg = parseHexColor(fgHex);
  const bg = parseHexColor(bgHex);
  return fg.map((channel, i) => channel * alpha + bg[i] * (1 - alpha));
}

function makeElement(attrs = {}, dataset = {}) {
  const attributes = new Map(Object.entries(attrs));
  const listeners = new Map();
  return {
    dataset,
    hidden: false,
    disabled: true,
    textContent: '',
    innerHTML: '',
    min: '',
    max: '',
    value: '',
    get valueAsNumber() {
      return Number(this.value);
    },
    setAttribute(name, value) {
      attributes.set(name, String(value));
    },
    getAttribute(name) {
      return attributes.get(name) ?? null;
    },
    removeAttribute(name) {
      attributes.delete(name);
    },
    addEventListener(type, handler) {
      listeners.set(type, handler);
    },
    click() {
      listeners.get('click')?.();
    },
    querySelector(selector) {
      if (selector === '.cursor' || selector === 'circle') {
        return makeElement();
      }
      return null;
    },
  };
}

async function mountExamples({ fetchImpl, caseName, initialUrl = 'http://127.0.0.1:4173/' }) {
  const choices = [
    makeElement({ 'aria-pressed': 'true' }, { example: 'ts_mean' }),
    makeElement({ 'aria-pressed': 'false' }, { example: 'ts_delta' }),
    makeElement({ 'aria-pressed': 'false' }, { example: 'ts_max' }),
  ];
  const panels = [
    makeElement({}, { op: 'ts_mean', days: '10' }),
    makeElement({}, { op: 'ts_delta', days: '5' }),
    makeElement({}, { op: 'ts_max', days: '20' }),
  ];
  const title = makeElement();
  const chart = makeElement({
    'aria-label': 'ts_mean(close, 10) chart on synthetic closing prices, loading',
  });
  const slider = makeElement();
  const description = makeElement();

  const saved = {
    document: globalThis.document,
    location: globalThis.location,
    history: globalThis.history,
    fetch: globalThis.fetch,
  };

  const loc = { href: initialUrl };
  globalThis.document = {
    querySelectorAll(selector) {
      if (selector === '[data-example]') return choices;
      if (selector === '[data-op]') return panels;
      return [];
    },
    querySelector(selector) {
      if (selector === '.series') return title;
      if (selector === '.inspect input') return slider;
      if (selector === '.plot-description') return description;
      return null;
    },
    getElementById(id) {
      return id === 'chart' ? chart : null;
    },
  };
  globalThis.location = loc;
  globalThis.history = {
    replaceState(_state, _title, url) {
      loc.href = String(url);
    },
  };
  globalThis.fetch = fetchImpl;

  const cleanup = () => {
    globalThis.document = saved.document;
    globalThis.location = saved.location;
    globalThis.history = saved.history;
    globalThis.fetch = saved.fetch;
  };

  try {
    await import(`${examplesModuleUrl}?case=${encodeURIComponent(caseName)}`);
    return { choices, panels, title, chart, slider, description, cleanup };
  } catch (error) {
    cleanup();
    throw error;
  }
}

describe('pages accessibility build and labels', () => {
  before(() => {
    execFileSync(process.execPath, ['build.mjs'], { cwd: pagesDir, stdio: 'pipe' });
  });

  it('renders DSL architecture diagram with figure, figcaption, aria-describedby, and full breakdown', () => {
    const html = readFileSync(path.join(distDir, 'docs/api/dsl/index.html'), 'utf8');

    assert.doesNotMatch(html, /<p>\s*<figure>/);
    const figureMatch = html.match(
      /<figure><img src="\/dsl-architecture\.svg" loading="lazy" alt="([^"]+)" aria-describedby="dsl-architecture-caption" width="900" height="600"><figcaption id="dsl-architecture-caption">([^<]+)<\/figcaption><\/figure>/,
    );
    assert.ok(figureMatch, 'Expected <figure> with <img>, aria-describedby, and <figcaption>');

    const [, altText, captionText] = figureMatch;
    assert.match(altText, /four layers/i);
    assert.match(altText, /below/i);
    assert.match(captionText, /Polars DataFrame/i);

    for (const expected of [
      'User Code',
      'Public API',
      'alphalab.api',
      'AlphaLabClient',
      'lookup()',
      'get()',
      'query()',
      'universe()',
      'compute()',
      'operators',
      'Internal Module',
      'SecurityMaster',
      'CalendarMaster',
      'StorageBackend',
      'parser._evaluate',
      'SafeEvaluator',
      'Core Classes',
      'Alpha',
      'Data Layer',
      '$LOCAL_STORAGE_PATH',
      'meta/master/',
      'security_master.parquet',
      'calendar_master.parquet',
      'prev_universe.json',
      'meta/universe/',
      'top3000.txt',
      'features/',
      'close.arrow',
      'volume.arrow',
      'raw/ticks/',
      'ticks.parquet',
      'raw/fundamental/',
      'fundamental.parquet',
      'pl.DataFrame',
      'Directional flows',
    ]) {
      assert.ok(html.includes(expected), `Expected DSL page to include "${expected}"`);
    }
  });

  it('includes title and desc metadata in dsl-architecture.svg', () => {
    const svg = readFileSync(path.join(distDir, 'dsl-architecture.svg'), 'utf8');
    assert.match(svg, /role="img"/);
    assert.match(svg, /aria-labelledby="dsl-architecture-title dsl-architecture-desc"/);
    assert.match(svg, /<title id="dsl-architecture-title">AlphaLab API Architecture<\/title>/);
    assert.match(svg, /<desc id="dsl-architecture-desc">[^<]+<\/desc>/);
  });

  it('meets WCAG 2.2 AA contrast for all text, strokes, and markers in dsl-architecture.svg', () => {
    const parseAttrs = tag => {
      const attrs = {};
      for (const [, name, value] of tag.matchAll(/([\w:-]+)="([^"]*)"/g)) {
        attrs[name] = value;
      }
      return attrs;
    };

    const svg = readFileSync(path.join(distDir, 'dsl-architecture.svg'), 'utf8');
    const white = '#ffffff';

    const rects = [...svg.matchAll(/<rect\b[^>]*>/g)].map(match => parseAttrs(match[0]));
    assert.ok(rects.length > 0, 'Expected <rect> elements in dsl-architecture.svg');

    for (const rect of rects) {
      if (rect.stroke && rect.stroke !== 'none') {
        const vsWhite = contrastRatio(rect.stroke, white);
        assert.ok(
          vsWhite >= 3.0,
          `Expected <rect> stroke ${rect.stroke} vs ${white} >= 3.0:1, got ${vsWhite.toFixed(2)}:1`,
        );
        if (rect.fill && rect.fill !== 'none') {
          const vsFill = contrastRatio(rect.stroke, rect.fill);
          assert.ok(
            vsFill >= 3.0,
            `Expected <rect> stroke ${rect.stroke} vs fill ${rect.fill} >= 3.0:1, got ${vsFill.toFixed(2)}:1`,
          );
        }
      }
    }

    const filledRects = rects
      .filter(rect => rect.fill && rect.fill !== 'none')
      .map(rect => ({
        x: Number(rect.x),
        y: Number(rect.y),
        width: Number(rect.width),
        height: Number(rect.height),
        fill: rect.fill,
      }));

    const paths = [...svg.matchAll(/<path\b[^>]*>/g)].map(match => parseAttrs(match[0]));
    assert.ok(paths.length > 0, 'Expected <path> elements in dsl-architecture.svg');
    for (const edge of paths) {
      if (edge.stroke && edge.stroke !== 'none') {
        const ratio = contrastRatio(edge.stroke, white);
        assert.ok(
          ratio >= 3.0,
          `Expected <path> stroke ${edge.stroke} vs ${white} >= 3.0:1, got ${ratio.toFixed(2)}:1`,
        );
      }
    }

    const markers = [...svg.matchAll(/<marker\b[^>]*>[\s\S]*?<\/marker>/g)];
    assert.ok(markers.length > 0, 'Expected <marker> elements in dsl-architecture.svg');
    for (const [markerBlock] of markers) {
      const polygonMatch = markerBlock.match(/<polygon\b[^>]*>/);
      assert.ok(polygonMatch, 'Expected <polygon> inside <marker>');
      const { fill } = parseAttrs(polygonMatch[0]);
      const ratio = contrastRatio(fill, white);
      assert.ok(
        ratio >= 3.0,
        `Expected <marker> polygon fill ${fill} vs ${white} >= 3.0:1, got ${ratio.toFixed(2)}:1`,
      );
    }

    const textMatches = [...svg.matchAll(/<text\b([^>]*)>([^<]*)<\/text>/g)];
    assert.ok(textMatches.length > 0, 'Expected <text> elements in dsl-architecture.svg');
    for (const [, attrStr, label] of textMatches) {
      const attrs = parseAttrs(attrStr);
      const x = Number(attrs.x);
      const y = Number(attrs.y);
      let bg = white;
      for (const rect of filledRects) {
        if (x >= rect.x && x <= rect.x + rect.width && y >= rect.y && y <= rect.y + rect.height) {
          bg = rect.fill;
        }
      }
      const ratio = contrastRatio(attrs.fill, bg);
      assert.ok(
        ratio >= 4.5,
        `Expected <text> "${label}" (${attrs.fill} on ${bg}) >= 4.5:1, got ${ratio.toFixed(2)}:1`,
      );
    }
  });

  it('meets WCAG 2.2 SC 1.4.11 non-text contrast for #chart .cursor in both dark and light themes', () => {
    const css = readFileSync(path.join(pagesDir, 'public', 'styles.css'), 'utf8');
    const darkBlock = css.match(/:root\s*\{([\s\S]*?)\}/)?.[1];
    const lightBlock = css.match(/:root\[data-theme='light'\]\s*\{([\s\S]*?)\}/)?.[1];
    const cursorRule = css.match(/#chart\s+\.cursor\s*\{([^}]+)\}/)?.[1];

    assert.ok(darkBlock, 'Expected :root theme block in styles.css');
    assert.ok(lightBlock, "Expected :root[data-theme='light'] theme block in styles.css");
    assert.ok(cursorRule, 'Expected #chart .cursor rule in styles.css');

    const readVar = (block, name) => {
      const match = block.match(new RegExp(`${name}:\\s*(#[0-9a-f]{3,6})\\s*;`, 'i'));
      assert.ok(match, `Expected CSS variable ${name} in theme block`);
      return match[1];
    };

    const opacityMatch = cursorRule.match(/opacity:\s*([0-9]*\.?[0-9]+)\s*;/);
    const opacity = opacityMatch ? Number(opacityMatch[1]) : 1;
    assert.match(cursorRule, /stroke:\s*var\(--accent\)/);
    assert.match(cursorRule, /stroke-dasharray:\s*3\s+3/);

    for (const [theme, block] of [
      ['dark', darkBlock],
      ['light', lightBlock],
    ]) {
      const bg = readVar(block, '--bg');
      const accent = readVar(block, '--accent');
      const blended = alphaBlend(accent, bg, opacity);
      const ratio = contrastRatio(blended, parseHexColor(bg));
      assert.ok(
        ratio >= 3.0,
        `Expected #chart .cursor in ${theme} theme (${accent} at opacity ${opacity} over ${bg}) >= 3.0:1, got ${ratio.toFixed(2)}:1`,
      );
    }
  });

  it('sets initial loading aria-label identifying ts_mean(close, 10) on home page #chart', () => {
    const html = readFileSync(path.join(distDir, 'index.html'), 'utf8');
    assert.match(
      html,
      /<svg id="chart" role="img" viewBox="0 0 440 190" aria-label="ts_mean\(close, 10\) chart on synthetic closing prices, loading"><\/svg>/,
    );
  });

  it('updates #chart aria-label across ts_mean, ts_delta, and ts_max and excludes warm-up days', async t => {
    const csv = readFileSync(path.join(distDir, 'prices.csv'), 'utf8');
    const prices = csv.trim().split('\n').slice(1).map(row => Number(row.split(',')[1]));
    const fmt = new Intl.NumberFormat('en-US', { maximumFractionDigits: 2, minimumFractionDigits: 2 });

    const { choices, chart, slider, cleanup } = await mountExamples({
      caseName: 'all-expressions',
      fetchImpl: async () => ({ ok: true, text: async () => csv }),
    });
    t.after(cleanup);

    // Default: ts_mean(close, 10)
    const meanSeries = prices.map((_, i) => {
      const slice = prices.slice(Math.max(0, i + 1 - 10), i + 1);
      return slice.reduce((a, b) => a + b, 0) / slice.length;
    });
    const meanLabel = chart.getAttribute('aria-label');
    assert.equal(
      meanLabel,
      `ts_mean(close, 10) signal over ${prices.length} days, ranging from ${fmt.format(Math.min(...meanSeries))} to ${fmt.format(Math.max(...meanSeries))}`,
    );

    // Switch to ts_delta(close, 5): first 5 days are warm-up (null) and excluded from low/high
    choices[1].click();
    const deltaPoints = prices.slice(5).map((value, idx) => value - prices[idx]);
    const deltaLabel = chart.getAttribute('aria-label');
    assert.equal(
      deltaLabel,
      `ts_delta(close, 5) signal over ${prices.length} days (5 warm-up days excluded), ranging from ${fmt.format(Math.min(...deltaPoints))} to ${fmt.format(Math.max(...deltaPoints))}`,
    );

    // Scrubbing slider updates aria-valuetext without mutating #chart aria-label
    slider.value = '3';
    slider.oninput();
    assert.equal(slider.getAttribute('aria-valuetext'), 'Day 3 · Awaiting history');
    assert.equal(chart.getAttribute('aria-label'), deltaLabel);

    // Switch to ts_max(close, 20)
    choices[2].click();
    const maxSeries = prices.map((_, i) => Math.max(...prices.slice(Math.max(0, i + 1 - 20), i + 1)));
    assert.equal(
      chart.getAttribute('aria-label'),
      `ts_max(close, 20) signal over ${prices.length} days, ranging from ${fmt.format(Math.min(...maxSeries))} to ${fmt.format(Math.max(...maxSeries))}`,
    );
  });

  it('sets #chart aria-label to unavailable state when /prices.csv fails to load', async () => {
    const httpFailure = await mountExamples({
      caseName: 'fetch-http-error',
      fetchImpl: async () => ({ ok: false, status: 500 }),
    });
    try {
      assert.equal(httpFailure.chart.getAttribute('aria-label'), 'Sample chart unavailable. Reload to retry.');
      assert.equal(httpFailure.description.textContent, 'Sample unavailable. Reload to retry.');

      // Clicking another expression after failure keeps the unavailable label intact
      httpFailure.choices[1].click();
      assert.equal(httpFailure.chart.getAttribute('aria-label'), 'Sample chart unavailable. Reload to retry.');
    } finally {
      httpFailure.cleanup();
    }

    const networkFailure = await mountExamples({
      caseName: 'fetch-network-error',
      fetchImpl: async () => {
        throw new Error('Network down');
      },
    });
    try {
      assert.equal(networkFailure.chart.getAttribute('aria-label'), 'Sample chart unavailable. Reload to retry.');
      assert.equal(networkFailure.description.textContent, 'Sample unavailable. Reload to retry.');
    } finally {
      networkFailure.cleanup();
    }
  });

  it('advertises only modifier search shortcuts (Control+k Meta+k) across every built HTML route', () => {
    const htmlFiles = [];
    const walk = dir => {
      for (const entry of readdirSync(dir, { withFileTypes: true })) {
        const full = path.join(dir, entry.name);
        if (entry.isDirectory()) walk(full);
        else if (entry.name.endsWith('.html')) htmlFiles.push(full);
      }
    };
    walk(distDir);
    assert.ok(htmlFiles.length >= 21, `Expected at least 21 built HTML files, found ${htmlFiles.length}`);

    for (const file of htmlFiles) {
      const html = readFileSync(file, 'utf8');
      assert.match(
        html,
        /<button type="button" class="open-search" aria-keyshortcuts="Control\+k Meta\+k" aria-haspopup="dialog">[\s\S]*?<span>Search docs…<\/span><kbd aria-hidden="true">Ctrl\+K<\/kbd><\/button>/,
        `Expected modifier-only search shortcut button with aria-hidden shortcut hint in ${path.relative(distDir, file)}`,
      );
      assert.doesNotMatch(
        html,
        /aria-keyshortcuts="[^"]*\//,
        `Unexpected slash shortcut in aria-keyshortcuts in ${path.relative(distDir, file)}`,
      );
    }
  });

  it('ignores unmodified slash and opens or refocuses search only on Ctrl+K / Meta+K / click', async () => {
    const appSource = readFileSync(path.join(pagesDir, 'public', 'app.js'), 'utf8');

    function mountApp({ platform = 'Linux x86_64', userAgentDataPlatform } = {}) {
      const docListeners = new Map();
      const kbd = makeElement({ 'aria-hidden': 'true' });
      kbd.textContent = 'Ctrl+K';
      const openSearchBtn = makeElement();
      openSearchBtn.querySelector = sel => (sel === 'kbd' ? kbd : null);

      const closeSearchBtn = makeElement();
      const searchInput = makeElement();
      let focusCount = 0;
      let selectCount = 0;
      searchInput.focus = () => { focusCount += 1; };
      searchInput.select = () => { selectCount += 1; };

      const statusText = makeElement();
      const results = makeElement();
      results.replaceChildren = () => {};
      results.scrollTop = 0;

      const dialog = makeElement();
      dialog.open = false;
      dialog.showModal = () => { dialog.open = true; };
      dialog.close = () => { dialog.open = false; };
      dialog.querySelector = sel => {
        if (sel === 'input') return searchInput;
        if (sel === '.search-status') return statusText;
        if (sel === '.results') return results;
        if (sel === '.close-search') return closeSearchBtn;
        return null;
      };

      const theme = makeElement();
      const metaTheme = { content: '' };
      const menuButton = makeElement();
      menuButton.focus = () => {};
      const menu = makeElement();
      menu.hidden = true;
      const notice = makeElement();

      const document = {
        documentElement: { dataset: { theme: 'dark' } },
        querySelector(sel) {
          if (sel === '.theme') return theme;
          if (sel === 'meta[name="theme-color"]') return metaTheme;
          if (sel === '.menu') return menuButton;
          if (sel === '#mobile-nav') return menu;
          if (sel === '.search-dialog') return dialog;
          if (sel === '.open-search') return openSearchBtn;
          if (sel === '.notice') return notice;
          if (sel === '.toc') return null;
          return null;
        },
        querySelectorAll: () => [],
        addEventListener(type, fn) {
          if (!docListeners.has(type)) docListeners.set(type, []);
          docListeners.get(type).push(fn);
        },
      };

      const context = {
        document,
        navigator: {
          platform,
          ...(userAgentDataPlatform ? { userAgentData: { platform: userAgentDataPlatform } } : {}),
        },
        matchMedia: () => ({ addEventListener: () => {} }),
        fetch: async () => ({ ok: true, json: async () => [] }),
        localStorage: { setItem: () => {} },
        setTimeout,
        clearTimeout,
      };

      vm.runInNewContext(appSource, context);

      const dispatchKeydown = init => {
        let prevented = false;
        const event = {
          key: '',
          ctrlKey: false,
          metaKey: false,
          target: { closest: () => null, matches: () => false },
          preventDefault() { prevented = true; },
          ...init,
        };
        for (const fn of docListeners.get('keydown') ?? []) fn(event);
        return { prevented };
      };

      return {
        kbd,
        dialog,
        openSearchBtn,
        dispatchKeydown,
        get focusCount() { return focusCount; },
        get selectCount() { return selectCount; },
      };
    }

    const linux = mountApp({ platform: 'Linux x86_64' });
    assert.equal(linux.kbd.textContent, 'Ctrl+K');
    assert.equal(linux.kbd.getAttribute('aria-hidden'), 'true');

    // Unmodified slash must not open search or preventDefault
    const slashEvent = linux.dispatchKeydown({ key: '/' });
    assert.equal(slashEvent.prevented, false);
    assert.equal(linux.dialog.open, false);
    assert.equal(linux.focusCount, 0);

    // Ctrl+K opens search and focuses/selects input
    const ctrlK = linux.dispatchKeydown({ key: 'k', ctrlKey: true });
    assert.equal(ctrlK.prevented, true);
    assert.equal(linux.dialog.open, true);
    assert.equal(linux.focusCount, 1);
    assert.equal(linux.selectCount, 1);

    // Meta+K while dialog is already open refocuses the input
    const metaKWhileOpen = linux.dispatchKeydown({ key: 'K', metaKey: true });
    assert.equal(metaKWhileOpen.prevented, true);
    assert.equal(linux.dialog.open, true);
    assert.equal(linux.focusCount, 2);

    // Closing dialog and clicking button opens search again
    linux.dialog.close();
    linux.openSearchBtn.click();
    assert.equal(linux.dialog.open, true);

    // Apple platforms display Cmd+K while preserving aria-hidden="true"
    const mac = mountApp({ platform: 'MacIntel', userAgentDataPlatform: 'macOS' });
    assert.equal(mac.kbd.textContent, 'Cmd+K');
    assert.equal(mac.kbd.getAttribute('aria-hidden'), 'true');
  });

  it('renders non-empty, unique, section-qualified <title> values across every built HTML route', () => {
    const htmlFiles = [];
    const walk = dir => {
      for (const entry of readdirSync(dir, { withFileTypes: true })) {
        const full = path.join(dir, entry.name);
        if (entry.isDirectory()) walk(full);
        else if (entry.name.endsWith('.html')) htmlFiles.push(full);
      }
    };
    walk(distDir);
    assert.ok(htmlFiles.length >= 21, `Expected at least 21 built HTML files, found ${htmlFiles.length}`);

    const titlesByRoute = new Map();
    const seenTitles = new Map();
    for (const file of htmlFiles) {
      const rel = path.relative(distDir, file).replaceAll(path.sep, '/');
      const html = readFileSync(file, 'utf8');
      const match = html.match(/<title>([^<]*)<\/title>/);
      assert.ok(match, `Expected <title> in ${rel}`);
      const title = match[1].trim();
      assert.ok(title.length > 0, `Expected non-empty <title> in ${rel}`);
      assert.equal(
        seenTitles.has(title),
        false,
        `Duplicate <title> "${title}" in ${rel} (already used by ${seenTitles.get(title)})`,
      );
      seenTitles.set(title, rel);
      titlesByRoute.set(rel, title);
    }

    assert.equal(titlesByRoute.get('docs/api/dsl/index.html'), 'Standalone DSL | API Reference | AlphaLab');
    assert.equal(
      titlesByRoute.get('docs/tutorials/04_standalone_dsl/index.html'),
      'Standalone DSL | Tutorials | AlphaLab',
    );
    assert.equal(titlesByRoute.get('docs/api/index.html'), 'API Reference | AlphaLab');
  });

  it('applies non-color left border and bold weight cues to active .chapters and #mobile-nav links', () => {
    const css = readFileSync(path.join(distDir, 'styles.css'), 'utf8');

    const mobileLinkRule = css.match(/#mobile-nav a\s*\{([^}]*)\}/);
    assert.ok(mobileLinkRule, 'Expected #mobile-nav a rule in styles.css');
    assert.match(mobileLinkRule[1], /border-left:\s*2px solid transparent/);
    assert.match(mobileLinkRule[1], /padding-left:\s*\d+px/);

    const mobileActiveRule = css.match(/#mobile-nav a\[aria-current\]\s*\{([^}]*)\}/);
    assert.ok(mobileActiveRule, 'Expected #mobile-nav a[aria-current] rule in styles.css');
    assert.match(mobileActiveRule[1], /border-left-color:\s*var\(--accent\)/);
    assert.match(mobileActiveRule[1], /font-weight:\s*700/);

    const sharedNavRule = css.match(/\.chapters a,\s*\.toc a,\s*#mobile-nav section a\s*\{([^}]*)\}/);
    assert.ok(sharedNavRule, 'Expected shared .chapters a, .toc a, #mobile-nav section a rule in styles.css');
    assert.match(sharedNavRule[1], /padding-block:\s*6px/);
    assert.doesNotMatch(sharedNavRule[1], /(?:^|;)\s*padding:\s*6px 0/);

    const chaptersLinkRule = css.match(/(?:^|\n)\.chapters a\s*\{([^}]*)\}/);
    assert.ok(chaptersLinkRule, 'Expected .chapters a rule in styles.css');
    assert.match(chaptersLinkRule[1], /border-left:\s*2px solid transparent/);
    assert.match(chaptersLinkRule[1], /padding-left:\s*\d+px/);

    const chaptersActiveRule = css.match(/(?:^|\n)\.chapters a\[aria-current\]\s*\{([^}]*)\}/);
    assert.ok(chaptersActiveRule, 'Expected .chapters a[aria-current] rule in styles.css');
    assert.match(chaptersActiveRule[1], /border-left-color:\s*var\(--accent\)/);
    assert.match(chaptersActiveRule[1], /font-weight:\s*700/);

    const tocActiveRule = css.match(/(?:^|\n)\.toc a\[aria-current\]\s*\{([^}]*)\}/);
    assert.ok(tocActiveRule, 'Expected .toc a[aria-current] rule in styles.css');
    assert.match(tocActiveRule[1], /border-left:\s*2px solid var\(--accent\)/);
    assert.match(tocActiveRule[1], /font-weight:\s*700/);

    const dslHtml = readFileSync(path.join(distDir, 'docs/api/dsl/index.html'), 'utf8');
    const chaptersMatch = dslHtml.match(/<nav class="chapters"[\s\S]*?<\/nav>/);
    assert.ok(chaptersMatch, 'Expected .chapters nav in /docs/api/dsl/');
    assert.match(
      chaptersMatch[0],
      /<a href="\/docs\/api\/dsl\/" aria-current="page">Standalone DSL<\/a>/,
      'Expected active chapter link to carry aria-current="page"',
    );

    const mobileNavMatch = dslHtml.match(/<nav aria-label="Mobile navigation" id="mobile-nav"[\s\S]*?<\/nav>/);
    assert.ok(mobileNavMatch, 'Expected #mobile-nav in /docs/api/dsl/');
    assert.match(
      mobileNavMatch[0],
      /<a href="\/docs\/getting-started\/installation\/" aria-current="location">Documentation<\/a>/,
      'Expected top-level Documentation link in #mobile-nav to carry aria-current="location"',
    );
    assert.match(
      mobileNavMatch[0],
      /<a href="\/docs\/api\/dsl\/" aria-current="page">Standalone DSL<\/a>/,
      'Expected active chapter link in #mobile-nav to carry aria-current="page"',
    );
  });

  it('keeps mobile .open-search label visually hidden instead of display:none and gives dsl-architecture.svg a white canvas', () => {
    const css = readFileSync(path.join(distDir, 'styles.css'), 'utf8');
    const mobileBlock = css.match(/@media\s*\(max-width:\s*960px\)\s*\{([\s\S]*?)\n\}/);
    assert.ok(mobileBlock, 'Expected @media (max-width: 960px) block in styles.css');
    assert.doesNotMatch(mobileBlock[1], /\.open-search\s+span[^{]*\{[^}]*display:\s*none/);
    assert.match(mobileBlock[1], /\.open-search\s+span\s*\{[^}]*clip-path:\s*inset\(50%\)/);

    const svg = readFileSync(path.join(distDir, 'dsl-architecture.svg'), 'utf8');
    assert.match(svg, /<rect\s+x="0"\s+y="0"\s+width="900"\s+height="600"\s+fill="#ffffff"\s*\/>/);
  });
});

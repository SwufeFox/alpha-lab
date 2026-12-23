import hljs from 'highlight.js/lib/core';
import python from 'highlight.js/lib/languages/python';
import bash from 'highlight.js/lib/languages/bash';
import { icon } from './icons.mjs';

hljs.registerLanguage('python', python);
hljs.registerLanguage('bash', bash);

export const escape = text => text.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
const brand = `<a class="brand" href="/" translate="no"><img src="/mark.svg" alt="" width="37" height="34">AlphaLab</a>`;
const install = '/docs/getting-started/installation/';
const links = [
  ['Overview', '/'], ['Documentation', install], ['Operators', '/docs/operators/'], ['Data fields', '/docs/fields/'],
];

export function codeBlock(text, language, name = '', context = '') {
  const html = hljs.getLanguage(language) ? hljs.highlight(text, { language }).value : escape(text);
  const label = name || ({ python: 'Python', bash: 'Shell' }[language] ?? 'Text');
  const regionLabel = context ? `${label} code: ${context}` : `${label} code`;
  const copyLabel = context ? `Copy ${label} code for ${context}` : `Copy ${label} code`;
  return `<div class="snippet">
    <div class="filebar"><span>${icon(language === 'bash' ? 'terminal' : 'code', 17)} ${escape(label)}</span>
      <button class="copy" type="button" aria-label="${escape(copyLabel)}">${icon('copy', 16)}${icon('check', 16)}<span>Copy</span></button>
    </div>
    <pre tabindex="0" role="region" aria-label="${escape(regionLabel)}"><code translate="no">${html}</code></pre>
  </div>`;
}

function chapterNav({ docs, sections }, current, prefix = 'chapters') {
  return sections.map(({ title }, index) => {
    const id = `${prefix}-group-${index}`;
    const items = docs
      .filter(doc => doc.section === title)
      .map(doc => `<li><a href="${doc.href}"${doc.href === current ? ' aria-current="page"' : ''}>${escape(doc.title)}</a></li>`)
      .join('');
    return `
    <section aria-labelledby="${id}"><p class="nav-group-title" id="${id}">${escape(title)}</p>
      <ul>${items}</ul>
    </section>`;
  }).join('');
}

function breadcrumb(current) {
  const sectionItem = current.section !== current.title ? `<li>${escape(current.section)}</li>` : '';
  return `<nav class="crumb" aria-label="Breadcrumb"><ol><li><a href="${install}">Docs</a></li>${sectionItem}<li aria-current="page">${escape(current.title)}</li></ol></nav>`;
}

export function layout(site, { title, href, main, body }) {
  const home = href === '/';
  const nav = links.map(([name, url]) => {
    const active = url === href || (url === install && href.startsWith('/docs/') && !links.some(([, link]) => link === href));
    return `<li><a href="${url}"${active ? ` aria-current="${url === href ? 'page' : 'location'}"` : ''}>${name}</a></li>`;
  }).join('');
  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>${escape(title)}</title>
  <meta name="description" content="Research US equities locally with AlphaLab. Write Python expressions, explore operators and data fields, and backtest signals with your own data.">
  <meta name="theme-color" content="#0b0e14">
  <link rel="icon" type="image/svg+xml" href="/mark.svg">
  <link rel="preload" href="/manrope.woff2" as="font" type="font/woff2" crossorigin>
  <script src="/theme.js"></script>
  <link rel="stylesheet" href="/styles.css">
  <script src="/app.js" defer></script>
  ${home ? '<script src="/surface.js" defer></script><script src="/examples.js" type="module"></script>' : ''}
</head>
<body>
  <a href="#main" class="skip">Skip to content</a>
  <header class="masthead">
    <div class="wrap header-content">
      ${brand}
      <nav aria-label="Main" class="main-links"><ul>${nav}</ul></nav>
      <div class="tools">
        <button type="button" class="open-search" aria-label="Search docs" aria-keyshortcuts="Control+k Meta+k" aria-haspopup="dialog">${icon('search', 17)}<span>Search docs…</span><kbd>Ctrl+K</kbd></button>
        <button type="button" class="round theme" aria-label="Toggle light theme">${icon('sun')}${icon('moon')}</button>
        <a class="round repo" href="${site.repo}/" aria-label="AlphaLab on GitHub">${icon('github', 21)}</a>
        <button class="round menu" type="button" aria-expanded="false" aria-controls="mobile-nav" aria-label="Navigation menu">${icon('menu', 23)}${icon('close', 23)}</button>
      </div>
    </div>
    <nav aria-label="Mobile navigation" id="mobile-nav" hidden><ul>${nav}</ul>${chapterNav(site, href, 'mobile')}</nav>
  </header>
  ${body ?? `<main id="main" tabindex="-1">${main}</main>`}
  <footer class="wrap">${brand}<nav aria-label="Footer"><ul><li><a href="${install}">Documentation</a></li><li><a href="/docs/api/">API reference</a></li><li><a href="${site.repo}/">GitHub ${icon('upRight', 15)}</a></li></ul></nav></footer>
  <dialog class="search-dialog" aria-label="Search documentation">
    <div class="search-box">${icon('search', 22)}<input type="search" name="q" autocomplete="off" autocapitalize="off" spellcheck="false" aria-label="Search documentation" placeholder="Search guides, operators and fields…"><button class="round close-search" type="button" aria-label="Close search">${icon('close')}</button></div>
    <p class="search-status" role="status"></p><div class="results"></div>
  </dialog>
  <div class="notice" role="status"></div>
</body>
</html>`;
}

const examples = [
  ['ts_mean', 'Moving average', 'Smooth the closing price over the last 10 sessions.', 10],
  ['ts_delta', 'Price change', 'Compare the closing price with its value five sessions earlier.', 5],
  ['ts_max', 'Rolling high', 'Track the highest closing price over the last 20 sessions.', 20],
];

function exampleSection() {
  return `<section class="wrap examples" id="examples" aria-labelledby="examples-title">
    <div class="section-heading"><h2 id="examples-title">Explore by example</h2><a class="text-link" href="/docs/guide/">Expression guide ${icon('arrow', 17)}</a></div>
    <div class="choices" role="group" aria-label="Choose an expression">${examples.map(([op, name], i) => `<button type="button" data-example="${op}" aria-pressed="${i === 0}">${name}</button>`).join('')}</div>
    <div class="demo">
      <div class="demo-code">${examples.map(([op, name, description, days], i) => `
        <div data-op="${op}" data-days="${days}"${i ? ' hidden' : ''}>
          ${codeBlock(`import polars as pl\nfrom alphalab.dsl import compute\n\nprices = pl.read_csv(\n    "prices.csv", try_parse_dates=True\n)\nsignal = compute(\n    "${op}(close, ${days})", close=prices\n)\nprint(signal.tail())`, 'python', 'signal.py', name)}
          <div class="code-caption">${description}</div>
        </div>`).join('')}
      </div>
      <div class="plot">
        <div class="plot-head"><span class="series"></span><a href="/prices.csv" download>${icon('download', 16)} Sample CSV</a></div>
        <div class="inspect">
          <svg id="chart" role="img" viewBox="0 0 440 190" aria-label="ts_mean(close, 10) chart on synthetic closing prices, loading"></svg>
          <input type="range" name="day" aria-label="Inspect sample day" disabled>
        </div>
        <p class="plot-description" aria-live="polite">Loading synthetic prices…</p>
      </div>
    </div>
  </section>`;
}

export function homePage(repo) {
  const stats = [
    ['function', '79', 'Operators', '/docs/operators/'], ['database', '68', 'Data fields', '/docs/fields/'],
    ['layers', '20k+', 'Securities', '/docs/reference/storage/'], ['chart', '101', 'Formulaic alphas', '/docs/reference/backtest/#alpha101-library'],
  ];
  return {
    href: '/', title: 'AlphaLab — Local-first alpha research',
    main: `<section class="hero" aria-labelledby="headline">
      <div class="wrap hero-body">
        <div class="hero-copy">
          <h1 id="headline">Local-first<br>alpha research<span>.</span></h1>
          <p>Build signals and backtest strategies for US&nbsp;equities with a Python toolkit that runs on your machine.</p>
          <div class="actions">
            <a class="button primary" href="${install}">Get started ${icon('arrow', 19)}</a>
            <a class="button secondary" href="${repo}/">${icon('github', 19)} View on GitHub</a>
          </div>
        </div>
        <figure class="surface" aria-label="Illustrative three-dimensional signal surface generated from a mathematical function">
          <canvas aria-hidden="true"></canvas>
        </figure>
      </div>
    </section>
    <section aria-label="Project coverage" class="numbers"><div class="wrap stat-list">
      ${stats.map(([glyph, number, label, url]) => `<a class="stat" href="${url}">${icon(glyph, 29)}<strong>${number}</strong><span>${label}</span></a>`).join('')}
    </div></section>
    ${exampleSection()}
    <section class="wrap routes" aria-label="Next steps">
      <a href="/docs/api/">${icon('code', 25)}<div><h2>Python API</h2><p>Load a field or supply your own Polars tables.</p></div>${icon('arrow')}</a>
      <a href="/docs/reference/dashboard/">${icon('terminal', 25)}<div><h2>Local dashboard</h2><p>Inspect PnL and compare saved versions.</p></div>${icon('arrow')}</a>
    </section>`,
  };
}

export function documentPage(site, index, { html, toc }) {
  const current = site.docs[index];
  const neighbour = (doc, label) => doc ? `<a href="${doc.href}"><span>${label}</span>${escape(doc.title)}</a>` : '<span></span>';
  const title = current.section && current.section !== current.title
    ? `${current.title} | ${current.section} | AlphaLab`
    : `${current.title} | AlphaLab`;
  return {
    href: current.href, title,
    body: `<div class="wrap docs">
      <nav class="chapters" aria-label="Documentation chapters">${chapterNav(site, current.href, 'chapters')}</nav>
      <main id="main" tabindex="-1">
        <article>
          ${breadcrumb(current)}
          <h1>${escape(current.title)}</h1>${html}
          <a class="source text-link" href="${site.repo}/blob/main/docs/${current.file}">${icon('github', 16)} View source ${icon('upRight', 14)}</a>
          <nav class="pager" aria-label="Adjacent chapters">${neighbour(site.docs[index - 1], 'Previous')}${neighbour(site.docs[index + 1], 'Next')}</nav>
        </article>
      </main>
      ${toc.length ? `<nav class="toc" aria-label="On this page"><h2>On this page</h2><ul>${toc.map(({ label, id }) => `<li><a href="#${id}">${escape(label)}</a></li>`).join('')}</ul></nav>` : ''}
    </div>`,
  };
}

export function missingPage() {
  return { href: '/404', title: 'Page not found | AlphaLab', main: `<div class="wrap missing"><h1>Page not found</h1><p>Search the documentation or return to AlphaLab.</p><a class="button primary" href="/">Back to overview ${icon('arrow')}</a></div>` };
}

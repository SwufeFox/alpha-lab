import { copyFileSync, cpSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import path from 'node:path/posix';
import { fileURLToPath } from 'node:url';
import { Marked, Renderer } from 'marked';
import { parse } from 'yaml';
import { codeBlock, documentPage, escape, homePage, layout, missingPage } from './views.mjs';

process.chdir(fileURLToPath(new URL('.', import.meta.url)));
const text = file => readFileSync(file, 'utf8').replaceAll('\r\n', '\n');
const { website } = parse(text('../docs/_quarto.yml'));
const repo = website.navbar.right.find(link => link.icon === 'github').href.replace(/\/$/, '');
const sections = website.sidebar;
const search = [];

// Only publish the chapters named in the documentation navigation. Never run Quarto cells.
const docs = sections.flatMap(({ title, contents }) => contents.map(file => {
  if (!/^(?:[\w-]+\/)*[\w-]+\.qmd$/.test(file)) throw new Error(`Invalid documentation path: ${file}`);
  const source = text(`../docs/${file}`);
  const [, metadata, body] = source.match(/^---\n([\s\S]*?)\n---\n([\s\S]*)$/);
  const href = '/docs/' + file.replace(/index\.qmd$/, '').replace(/\.qmd$/, '/');
  return { file, title: parse(metadata).title, section: title, body, href };
}));
const byFile = new Map(docs.map(doc => [doc.file, doc]));

function render(doc) {
  const anchors = new Set();
  const toc = [];
  function anchor(label) {
    const slug = label.toLowerCase().replace(/[^a-z0-9_]+/g, '-').replace(/^-|-$/g, '');
    let id = slug;
    for (let n = 2; anchors.has(id); n++) id = `${slug}-${n}`;
    anchors.add(id);
    search.push({ title: label, section: doc.title, href: `${doc.href}#${id}` });
    return id;
  }
  class Chapter extends Renderer {
    section = doc.title;
    tableCounts = new Map();
    codeCounts = new Map();
    heading({ depth, tokens, text }) {
      const label = text.replaceAll('`', '');
      const id = anchor(label);
      this.section = label;
      if (depth === 2) toc.push({ label, id });
      return `<h${depth} id="${id}">${this.parser.parseInline(tokens)}</h${depth}>\n`;
    }
    link(token) {
      let href = token.href;
      if (href.endsWith('.qmd')) {
        const target = byFile.get(path.join(path.dirname(doc.file), href));
        if (!target) throw new Error(`Broken documentation link in ${doc.file}: ${href}`);
        href = target.href;
      } else if (href === '../.env.example') {
        href = `${repo}/blob/main/.env.example`;
      }
      return super.link({ ...token, href });
    }
    paragraph(token) {
      if (token.tokens.length === 1 && token.tokens[0].type === 'image') {
        return `${this.image(token.tokens[0])}\n`;
      }
      return super.paragraph(token);
    }
    image(token) {
      const file = path.join(path.dirname(doc.file), token.href);
      if (file !== 'assets/image/dsl-architecture.svg') throw new Error(`Unexpected image: ${file}`);
      const captionId = 'dsl-architecture-caption';
      return `<figure><img src="/dsl-architecture.svg" loading="lazy" alt="${escape(token.text)}" aria-describedby="${captionId}" width="900" height="600"><figcaption id="${captionId}">AlphaLab API architecture connecting User Code through Public API, Internal Modules, Core Classes, and the Data Layer to a wide-format Polars DataFrame output. See the structured breakdown below for all components and flows.</figcaption></figure>`;
    }
    table(token) {
      if (doc.file === 'fields.qmd' || doc.file === 'cli.qmd') {
        for (const [first] of token.rows) {
          if (!first.text.startsWith('`')) continue;
          const id = anchor(first.text.replaceAll('`', ''));
          first.tokens.unshift({ type: 'html', text: `<span id="${id}"></span>` });
        }
      }
      const count = (this.tableCounts.get(this.section) ?? 0) + 1;
      this.tableCounts.set(this.section, count);
      const label = count > 1 ? `${this.section} table ${count}` : `${this.section} table`;
      return `<div class="table-wrapper" tabindex="0" role="region" aria-label="${escape(label)}">${super.table(token)}</div>`;
    }
    code({ text, lang = '' }) {
      const count = (this.codeCounts.get(this.section) ?? 0) + 1;
      this.codeCounts.set(this.section, count);
      const context = count > 1 ? `${this.section} (${count})` : this.section;
      return codeBlock(text.replace(/^#\| .*\n/gm, ''), lang.replace(/[{}]/g, ''), '', context);
    }
  }
  const markdown = new Marked().setOptions({ renderer: new Chapter() });
  const html = markdown.parse(doc.body.replace(/^<div class="table-wrapper">$|^<\/div>$/gm, ''));
  return { html, toc };
}

rmSync('dist', { recursive: true, force: true });
cpSync('public', 'dist', { recursive: true });
copyFileSync('../docs/assets/image/dsl-architecture.svg', 'dist/dsl-architecture.svg');
for (const [font, name, style] of [
  ['@fontsource-variable/manrope', 'manrope', 'wght'],
  ['@fontsource/ibm-plex-mono', 'ibm-plex-mono', '400'],
]) {
  copyFileSync(`node_modules/${font}/files/${name}-latin-${style}-normal.woff2`, `dist/${name}.woff2`);
  copyFileSync(`node_modules/${font}/LICENSE`, `dist/${name}-license.txt`);
}

// The plot and the downloadable example use exactly the same synthetic prices.
const prices = ['date,ABC'];
let price = 100, seed = 451;
for (let i = 0; i < 90; i++) {
  seed = (seed * 16807) % 2147483647;
  price += (seed / 2147483647 - .47) * 3 + .27 * Math.sin(i / 7);
  const day = new Date(Date.UTC(2025, 0, i + 1)).toISOString().slice(0, 10);
  prices.push(`${day},${price.toFixed(2)}`);
}
writeFileSync('dist/prices.csv', prices.join('\n') + '\n');

const site = { repo, sections, docs };
const write = (file, page) => {
  mkdirSync(path.dirname(`dist/${file}`), { recursive: true });
  writeFileSync(`dist/${file}`, layout(site, page));
};
write('index.html', homePage(repo));
write('404.html', missingPage());
for (const [index, doc] of docs.entries()) {
  search.push({ title: doc.title, section: doc.section, href: doc.href });
  write(`${doc.href.slice(1)}index.html`, documentPage(site, index, render(doc)));
}
writeFileSync('dist/search.json', JSON.stringify(search));
console.log(`Built AlphaLab with ${docs.length} chapters and ${search.length} search entries in pages/dist.`);

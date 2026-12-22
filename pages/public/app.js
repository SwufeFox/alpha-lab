const root = document.documentElement;
const theme = document.querySelector('.theme');
function syncTheme() {
  const light = root.dataset.theme === 'light';
  theme.setAttribute('aria-label', light ? 'Switch to dark theme' : 'Switch to light theme');
  document.querySelector('meta[name="theme-color"]').content = light ? '#fafbfc' : '#0b0e14';
}
syncTheme();
theme.addEventListener('click', () => {
  root.dataset.theme = root.dataset.theme === 'light' ? 'dark' : 'light';
  syncTheme();
  try { localStorage.setItem('alphalab-theme', root.dataset.theme); } catch { /* Session-only theme. */ }
});

const menuButton = document.querySelector('.menu');
const menu = document.querySelector('#mobile-nav');
function showMenu(open) {
  menuButton.setAttribute('aria-expanded', String(open));
  menu.hidden = !open;
}
menuButton.addEventListener('click', () => showMenu(menu.hidden));
menu.addEventListener('click', () => showMenu(false));
matchMedia('(min-width: 961px)').addEventListener('change', () => showMenu(false));
document.addEventListener('click', event => {
  if (!menu.hidden && !event.target.closest('.masthead')) showMenu(false);
});
document.addEventListener('focusin', event => {
  if (!menu.hidden && !event.target.closest('.masthead')) showMenu(false);
});

const dialog = document.querySelector('.search-dialog');
const search = dialog.querySelector('input');
const statusText = dialog.querySelector('.search-status');
const results = dialog.querySelector('.results');
let index;

function filter() {
  if (!index) return;
  const query = search.value.trim().toLowerCase();
  const hits = index.filter(item => !query ? !item.href.includes('#') : item.key.includes(query));
  if (query) hits.sort((a, b) => a.key.indexOf(query) - b.key.indexOf(query));
  statusText.textContent = !query ? 'Browse the documentation' : hits.length ?
    `${hits.length} result${hits.length === 1 ? '' : 's'}` : 'No results. Try “rank”, “close” or “setup”.';
  const links = hits.map(item => {
    const a = document.createElement('a');
    a.href = item.href;
    a.textContent = item.title;
    const label = document.createElement('small');
    label.textContent = item.section;
    a.append(label);
    return a;
  });
  results.replaceChildren(...links);
  results.scrollTop = 0;
}

async function openSearch() {
  showMenu(false);
  dialog.showModal();
  search.focus();
  search.select();
  if (!index) {
    statusText.textContent = 'Loading the index…';
    try {
      const response = await fetch('/search.json');
      if (!response.ok) throw new Error('Unavailable index');
      index = (await response.json()).map(item => ({ ...item, key: `${item.title} ${item.section}`.toLowerCase() }));
    } catch {
      statusText.textContent = 'Search unavailable. Reopen search to retry or browse the documentation.';
      return;
    }
  }
  filter();
}

const openSearchButton = document.querySelector('.open-search');
const shortcutHint = openSearchButton?.querySelector('kbd');
if (shortcutHint && /Mac|iPhone|iPad|iPod/i.test(navigator.userAgentData?.platform || navigator.platform || '')) {
  shortcutHint.textContent = 'Cmd+K';
}
openSearchButton.addEventListener('click', openSearch);
dialog.querySelector('.close-search').addEventListener('click', () => dialog.close());
results.addEventListener('click', event => {
  if (event.target.closest('a')) dialog.close();
});
dialog.addEventListener('click', event => {
  if (event.target === dialog) dialog.close();
});
search.addEventListener('input', filter);
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && !menu.hidden) {
    showMenu(false);
    menuButton.focus();
  }
  if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
    event.preventDefault();
    if (dialog.open) search.focus();
    else openSearch();
  }
  if (!dialog.open) return;
  if (event.key === 'Enter' && event.target === search) results.firstElementChild?.click();
  if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
    event.preventDefault();
    const next = event.key === 'ArrowDown' ? 'nextElementSibling' : 'previousElementSibling';
    const first = event.key === 'ArrowDown' ? results.firstElementChild : results.lastElementChild;
    const target = event.target.closest('.results a');
    (target ? target[next] || search : first)?.focus();
  }
});

const notice = document.querySelector('.notice');
let resetCopy;
document.addEventListener('click', async event => {
  const button = event.target.closest('.copy');
  if (!button) return;
  const code = button.closest('.snippet').querySelector('code');
  try {
    await navigator.clipboard.writeText(code.textContent);
    button.classList.add('done');
    notice.textContent = 'Code copied';
  } catch {
    const range = document.createRange();
    range.selectNodeContents(code);
    const selection = getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    notice.textContent = 'Code selected. Use your device’s copy command.';
  }
  clearTimeout(resetCopy);
  resetCopy = setTimeout(() => {
    notice.textContent = '';
    document.querySelectorAll('.copy.done').forEach(node => node.classList.remove('done'));
  }, 1800);
});

const toc = document.querySelector('.toc');
if (toc) {
  const items = [...toc.querySelectorAll('a')];
  const headings = items.map(link => document.getElementById(link.hash.slice(1)));
  let current;
  function updateChapter() {
    const active = headings.findLastIndex(h => h.getBoundingClientRect().top < 140);
    const item = items[Math.max(0, active)];
    if (current !== item) {
      current?.removeAttribute('aria-current');
      item.setAttribute('aria-current', 'location');
      current = item;
    }
  }
  updateChapter();
  document.addEventListener('scroll', updateChapter, { passive: true });
}

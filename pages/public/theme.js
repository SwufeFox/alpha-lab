try {
  if (localStorage.getItem('alphalab-theme') === 'light') document.documentElement.dataset.theme = 'light';
} catch {
  // Storage can be disabled in private browsing.
}

const shapes = {
  github: '<path fill="currentColor" stroke="none" d="M12 .7a11.5 11.5 0 0 0-3.64 22.41c.58.1.79-.25.79-.55v-2.14c-3.21.7-3.89-1.36-3.89-1.36-.52-1.34-1.28-1.69-1.28-1.69-1.05-.72.08-.7.08-.7 1.16.08 1.77 1.19 1.77 1.19 1.03 1.77 2.71 1.26 3.37.96.11-.75.4-1.26.73-1.55-2.56-.29-5.25-1.28-5.25-5.69 0-1.26.45-2.29 1.19-3.1-.12-.29-.51-1.46.11-3.05 0 0 .97-.31 3.17 1.18A11 11 0 0 1 12 6.22c.98 0 1.95.13 2.86.39 2.2-1.49 3.17-1.18 3.17-1.18.62 1.59.23 2.76.11 3.05.74.81 1.19 1.84 1.19 3.1 0 4.42-2.7 5.4-5.26 5.69.41.36.78 1.06.78 2.14v3.15c0 .3.21.66.79.55A11.5 11.5 0 0 0 12 .7Z"/>',
  search: '<circle cx="10.5" cy="10.5" r="6.9"/><path d="m16 16 5 5"/>',
  sun: '<circle cx="12" cy="12" r="4.3"/><path d="M12 1v2.5m0 17V23M1 12h2.5m17 0H23M4.2 4.2 6 6m12 12 1.8 1.8m0-15.6L18 6M6 18l-1.8 1.8"/>',
  moon: '<path d="M20.8 14A9.2 9.2 0 0 1 10 3.2 9.1 9.1 0 1 0 20.8 14Z"/>',
  arrow: '<path d="M4 12h16m-7-7 7 7-7 7"/>',
  upRight: '<path d="M5 19 19 5M6 5h13v13"/>',
  menu: '<path d="M3 6h18M3 12h18M3 18h18"/>',
  close: '<path d="M5 5l14 14M5 19 19 5"/>',
  function: '<path d="M15 4c-1-2-5-2-5.6 1.8L7 18.5C6.4 22 3 22 2 20m3-11h8m.8 4 7 7m0-7-7 7"/>',
  database: '<ellipse cx="12" cy="5.5" rx="8.3" ry="3.4"/><path d="M3.7 5.5v13a8.3 3.4 0 0 0 16.6 0v-13M3.7 12a8.3 3.4 0 0 0 16.6 0"/>',
  chart: '<path d="M3 20V9m6 11V4m6 16v-7m6 7V7" stroke-width="2.6"/>',
  layers: '<path d="m2 7 10-5 10 5-10 5zm0 5 10 5 10-5M2 17l10 5 10-5"/>',
  code: '<path d="m7 7-5 5 5 5m10-10 5 5-5 5m-3-14-4 18"/>',
  copy: '<rect x="8" y="8" width="12.5" height="13.5" rx="2.2"/><path d="M15.5 5V4.4A1.9 1.9 0 0 0 13.6 2.5H5a2 2 0 0 0-2 2V14a2 2 0 0 0 2 2h.4"/>',
  check: '<path d="m4 12 5 5L20 6"/>',
  download: '<path d="M12 2v13m-5-5 5 5 5-5M4 15v5h16v-5"/>',
  terminal: '<path d="M4 6l6 6-6 6m9 0h7"/>',
};

export function icon(name, size = 20) {
  return `<svg class="icon i-${name}" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${shapes[name]}</svg>`;
}

// An illustrative surface. Coordinates are normalized so the same ridges survive narrow viewports.
const surface = document.querySelector('.surface');
const canvas = surface.querySelector('canvas');
const ctx = canvas.getContext('2d');
const bell = (x, scale) => Math.exp(-.5 * (x / scale) ** 2);
const { sin, cos } = Math;

function sample(u, v) {
  const x = .5 + (u - .5) * (.86 + .38 * v) - .33 * (v - .42);
  const crest = .51 * bell(u - .6 - .045 * sin(8 * v - 2), .097) * bell(v - .42, .21);
  const shoulder = .27 * bell(u - .38 + .052 * sin(9 * v), .095) * bell(v - .62, .155);
  const ridge = .32 * bell(u - .91 + .04 * sin(12 * v), .12) * bell(v - .7, .2);
  const waves = .037 * sin(u * 15 - 5 * v) + .026 * cos(u * 22 + 6 * v) + .01 * sin(42 * u - v * 11);
  const y = .525 + .39 * v - .09 * (x - .5) - crest - shoulder - ridge + waves;
  return { x, y };
}

function drawSurface() {
  const w = surface.clientWidth;
  const h = surface.clientHeight;
  if (!w || !h) return;
  const ratio = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.ceil(w * ratio);
  canvas.height = Math.ceil(h * ratio);
  ctx.scale(ratio, ratio);
  const light = document.documentElement.dataset.theme === 'light';
  const bg = light ? '#fafbfc' : '#0b0e14';
  const mesh = light ? '#ce5518' : '#ff813b';
  const highlight = light ? '#bc3900' : '#ffbf81';
  const contrast = light ? '#4a6381' : '#abbbd3';
  const grid = Math.max(34, w / 16);
  const line = (x, y, a, b) => { ctx.moveTo(x, y); ctx.lineTo(a, b); };
  const point = (x, y, r) => {
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  };
  // Survey grid and a sparse field of samples beyond the drawn plane.
  ctx.lineWidth = .7;
  ctx.strokeStyle = contrast;
  ctx.globalAlpha = .1;
  ctx.beginPath();
  for (let x = 0; x < w; x += grid) line(x, 0, x, h);
  for (let y = 0; y < h; y += grid) line(0, y, w, y);
  ctx.stroke();
  ctx.globalAlpha = .48;
  ctx.beginPath();
  for (let x = grid; x < w; x += grid * 3) {
    for (let y = grid; y < h; y += grid * 2) {
      line(x - 3, y, x + 3, y);
      line(x, y - 3, x, y + 3);
    }
  }
  ctx.stroke();
  let seed = 117;
  function random() {
    seed = Math.imul(1664525, seed) + 1013904223 >>> 0;
    return seed / 2 ** 32;
  }
  for (let i = 0; i < w * .55; i++) {
    ctx.fillStyle = random() < .35 ? mesh : contrast;
    ctx.globalAlpha = random() * .57;
    point(random() * w, random() * h, random() * .9 + .28);
  }
  const glow = ctx.createRadialGradient(w * .61, h * .37, 0, w * .61, h * .37, w * .32);
  glow.addColorStop(0, light ? '#f797571c' : '#e964192a');
  glow.addColorStop(1, '#ef772300');
  ctx.globalAlpha = 1;
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, w, h);

  const threads = ctx.createLinearGradient(0, h * .12, 0, h * .92);
  threads.addColorStop(0, highlight);
  threads.addColorStop(.26, mesh);
  threads.addColorStop(.55, light ? '#e57940' : '#f96b23');
  threads.addColorStop(.82, light ? '#8d7263' : '#99411f');
  threads.addColorStop(1, bg);
  const rows = Math.min(104, Math.round(h / 4.6));
  const cols = Math.min(165, Math.round(w / 5.5));
  const markers = [];
  let last;
  // Paint back to front. Each ribbon occludes the traces on the far side of the ridge.
  for (let j = 0; j <= rows; j++) {
    const v = j / rows;
    const row = [];
    const path = new Path2D();
    for (let i = -Math.ceil(cols / 4); i <= cols * 1.25; i++) {
      const { x, y } = sample(i / cols, v);
      const px = x * w, py = y * h;
      path.lineTo(px, py);
      row.push([px, py]);
    }
    const shade = new Path2D(path);
    shade.lineTo(w * 1.5, h * 1.25);
    shade.lineTo(-w * .5, h * 1.25);
    ctx.fillStyle = bg;
    ctx.globalAlpha = .94;
    ctx.fill(shade);
    const intensity = Math.min(1, v * 4, (1 - v) * 5);
    ctx.strokeStyle = threads;
    ctx.globalAlpha = intensity * (j % 5 === 0 ? .95 : .71);
    ctx.lineWidth = j % 5 === 0 ? 1.03 : .73;
    ctx.stroke(path);
    if (last) {
      ctx.beginPath();
      ctx.globalAlpha = intensity * .65;
      ctx.lineWidth = .64;
      for (let i = 0; i < row.length; i++) line(...last[i], ...row[i]);
      ctx.stroke();
    }
    ctx.fillStyle = highlight;
    for (const [x, y] of row) {
      if (x < 0 || x > w || y > h || random() < .47) continue;
      const bright = random();
      ctx.globalAlpha = intensity * (.32 + .68 * bright);
      point(x, y, bright > .975 ? 1.38 : .76);
    }
    if (j === Math.round(rows * .42) || j === Math.round(rows * .63)) {
      const left = v > .5;
      const peak = row.filter(([x]) => x > w * (left ? .2 : .5) && x < w * (left ? .415 : .78))
        .reduce((top, p) => p[1] < top[1] ? p : top);
      markers.push(peak);
    }
    last = row;
  }

  // Fade the boundaries into the site background, leaving the crests bright.
  ctx.globalCompositeOperation = 'destination-in';
  ctx.globalAlpha = 1;
  for (const [dx, dy, start, end] of [[w, 0, .33, .9], [0, h, .16, .73]]) {
    const fade = ctx.createLinearGradient(0, 0, dx, dy);
    fade.addColorStop(0, 'transparent');
    fade.addColorStop(start, '#000');
    fade.addColorStop(end, '#000');
    fade.addColorStop(1, 'transparent');
    ctx.fillStyle = fade;
    ctx.fillRect(0, 0, w, h);
  }
  ctx.globalCompositeOperation = 'source-over';
  for (const [x, y] of markers) {
    const distance = Math.min(h * .093, y - 27);
    ctx.lineWidth = 1;
    ctx.setLineDash([2, 4]);
    ctx.strokeStyle = mesh;
    ctx.beginPath();
    line(x, y, x, y - distance);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = mesh;
    ctx.shadowColor = mesh;
    ctx.shadowBlur = 14;
    point(x, y, 5);
    ctx.shadowBlur = 0;
    ctx.fillStyle = light ? '#fff' : '#fff5db';
    point(x, y, 2.4);
    ctx.fillStyle = light ? '#914118' : '#ffb487';
    ctx.font = `${w < 520 ? 10 : 12}px "IBM Plex Mono", monospace`;
    ctx.textAlign = 'center';
    ctx.fillText(`+${((.58 - y / h) * 5).toFixed(2)}σ`, x, y - distance - 7);
  }
}

new ResizeObserver(drawSurface).observe(surface);
new MutationObserver(drawSurface).observe(document.documentElement, { attributeFilter: ['data-theme'] });
document.fonts.load('12px "IBM Plex Mono"').then(drawSurface);

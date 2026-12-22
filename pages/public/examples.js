const choices = [...document.querySelectorAll('[data-example]')];
const panels = [...document.querySelectorAll('[data-op]')];
const title = document.querySelector('.series');
const chart = document.getElementById('chart');
const slider = document.querySelector('.inspect input');
const description = document.querySelector('.plot-description');
const operations = {
  ts_mean: values => values.reduce((sum, value) => sum + value, 0) / values.length,
  ts_max: values => Math.max(...values),
  ts_delta: (values, previous) => previous == null ? null : values.at(-1) - previous,
};
const number = new Intl.NumberFormat('en-US', { maximumFractionDigits: 2, minimumFractionDigits: 2 });
let prices;
let failed = false;
function plot(op, days) {
  const series = prices.map((value, i) => operations[op](prices.slice(Math.max(0, i + 1 - days), i + 1), prices[i - days]));
  const points = series.filter(v => v != null);
  const low = Math.min(...points);
  const high = Math.max(...points);
  const x = i => 5 + 372 * i / (prices.length - 1);
  const y = value => 154 - 138 * (value - low) / (high - low);
  const guides = [high, (high + low) / 2, low].map(v =>
    `<line class="guide" x1="5" x2="380" y1="${y(v)}" y2="${y(v)}" stroke-dasharray="3 4"/><text x="438" y="${y(v) + 4}" text-anchor="end">${number.format(v)}</text>`).join('');
  const path = series.flatMap((v, i) => v == null ? [] : [`${x(i).toFixed(2)},${y(v).toFixed(2)}`]).join(' ');
  chart.innerHTML = `${guides}<polyline class="line" points="${path}"/>
    <line class="cursor" y1="10" y2="155"/><circle r="4"/>
    <text x="5" y="181">Day 1</text><text x="377" y="181" text-anchor="end">Day ${series.length}</text>`;
  const cursor = chart.querySelector('.cursor');
  const dot = chart.querySelector('circle');
  const first = series.length - points.length;
  const warmup = first > 0 ? ` (${first} warm-up days excluded)` : '';
  chart.setAttribute('aria-label', `${op}(close, ${days}) signal over ${series.length} days${warmup}, ranging from ${number.format(low)} to ${number.format(high)}`);
  slider.min = 1;
  slider.max = series.length;
  slider.value = series.length;
  slider.disabled = false;
  slider.oninput = () => {
    const i = slider.valueAsNumber - 1;
    cursor.setAttribute('x1', x(i));
    cursor.setAttribute('x2', x(i));
    dot.setAttribute('cx', x(i));
    dot.setAttribute('cy', i < first ? -20 : y(series[i]));
    const value = i < first ? 'Awaiting history' : number.format(series[i]);
    const reading = `Day ${i + 1} · ${value}`;
    slider.setAttribute('aria-valuetext', reading);
    description.textContent = `Synthetic prices · ${reading}`;
  };
  slider.oninput();
}

function selectExample() {
  const selected = new URL(location.href).searchParams.get('example');
  const panel = panels.find(node => node.dataset.op === selected) || panels[0];
  const { op, days } = panel.dataset;
  for (const choice of choices) choice.setAttribute('aria-pressed', String(choice.dataset.example === op));
  for (const node of panels) node.hidden = node !== panel;
  title.textContent = `${op}(close, ${days})`;
  if (prices) plot(op, Number(days));
  else if (!failed) chart.setAttribute('aria-label', `${op}(close, ${days}) chart on synthetic closing prices, loading`);
}
for (const choice of choices) {
  choice.addEventListener('click', () => {
    const url = new URL(location.href);
    url.searchParams.set('example', choice.dataset.example);
    url.hash = 'examples';
    history.replaceState(null, '', url);
    selectExample();
  });
}
selectExample();
try {
  const response = await fetch('/prices.csv');
  if (!response.ok) throw new Error('Unavailable example data');
  prices = (await response.text()).trim().split('\n').slice(1).map(row => Number(row.split(',')[1]));
  selectExample();
} catch {
  failed = true;
  chart.setAttribute('aria-label', 'Sample chart unavailable. Reload to retry.');
  description.textContent = 'Sample unavailable. Reload to retry.';
}

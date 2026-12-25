'use strict';

// Correction snippets and response excerpts. The HTML keeps all panels readable without JS.
const byId = id => document.getElementById(id);
for (const container of document.querySelectorAll('[data-tabs]')) {
  const list = container.querySelector('[role="tablist"]');
  const tabs = Array.from(list.querySelectorAll('[role="tab"]'));
  const panels = tabs.map(tab => byId(tab.getAttribute('aria-controls')));
  function show(index) {
    tabs.forEach((tab, i) => {
      tab.setAttribute('aria-selected', String(i === index));
      tab.tabIndex = i === index ? 0 : -1;
      panels[i].hidden = i !== index;
    });
    const copy = container.querySelector('.copy-code');
    if (copy) copy.textContent = 'Copy code';
  }
  tabs.forEach((tab, index) => {
    tab.addEventListener('click', () => show(index));
    tab.addEventListener('keydown', event => {
      const n = tabs.length;
      const key = { ArrowRight: (index+1)%n, ArrowLeft: (index+n-1)%n, Home: 0, End: n-1 };
      if (!Object.hasOwn(key, event.key)) return;
      event.preventDefault();
      show(key[event.key]);
      tabs[key[event.key]].focus();
    });
  });
  function openFragment() {
    const index = panels.findIndex(panel => '#' + panel.id === location.hash);
    if (index < 0) return;
    show(index);
    panels[index].scrollIntoView({ block: 'start' });
  }
  list.hidden = false;
  show(0);
  openFragment();
  window.addEventListener('hashchange', openFragment);
}

for (const button of document.querySelectorAll('[data-copy]')) {
  let timer;
  const original = button.textContent;
  button.hidden = false;
  button.addEventListener('click', async () => {
    clearTimeout(timer);
    const target = button.dataset.copy === 'active'
      ? button.closest('[data-tabs]').querySelector('[role="tabpanel"]:not([hidden]) pre code')
      : byId(button.dataset.copy);
    try {
      await navigator.clipboard.writeText(target.textContent.trim() + '\n');
      button.textContent = 'Copied';
    } catch {
      const range = document.createRange();
      range.selectNodeContents(target);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      button.textContent = 'Selected';
    }
    byId('status').textContent = button.textContent;
    timer = setTimeout(() => {
      button.textContent = original;
      byId('status').textContent = '';
    }, 2100);
  });
}

// Paper, Table 24. Each pair is [uniform interpolation, CFP] at the same distance.
// The final two rows have comparable measurements only at 50%.
const results = {
  25: [[12.2,0.0], [40.04,46.77], [70.66,72.02], [51.00,46.80], [60.63,67.14]],
  50: [[81.6,7.2], [22.95,43.33], [69.40,71.70], [54.40,52.30], [73.90,64.40], [11.18,21.54], [69.45,77.16]],
  75: [[97.6,71.1], [13.81,26.69], [66.90,70.72], [55.70,54.10], [70.47,71.99]]
};
const choices = byId('choices');
const rows = document.querySelectorAll('#scores .row');
function updateChart() {
  const distance = choices.querySelector('input:checked').value;
  const values = results[distance];
  rows.forEach((row, i) => {
    row.hidden = !values[i];
    if (row.hidden) return;
    const metric = row.querySelector('b').textContent.slice(0,-2);
    row.querySelectorAll('.bars > div').forEach((bar, j) => {
      const value = values[i][j].toFixed(i === 0 ? 1 : 2) + '%';
      bar.classList.toggle('inside', values[i][j] >= 65);
      bar.style.setProperty('--v', value);
      bar.querySelector('span').textContent = value;
      bar.setAttribute('role', 'img');
      bar.setAttribute('aria-label', (j ? 'CFP' : 'Uniform interpolation') + ', ' + metric + ' ' + value);
    });
  });
  function difference(pair) {
    const gap = pair[1] - pair[0];
    return Math.abs(gap).toFixed(2) + ' points ' + (gap > 0 ? 'higher' : 'lower');
  }
  byId('readout').textContent = 'At ' + distance + '% distance, CFP scores ' + difference(values[1]) +
    ' on IFEval and ' + difference(values[4]) + ' on MMLU than uniform interpolation.';
}
choices.hidden = false;
choices.addEventListener('change', updateChart);
updateChart();

// Constant proposal along a single coordinate, as in Figure 1b.
const strength = byId('strength');
const steps = byId('steps');
const plot = byId('plot');
function displacement(a, t) {
  const d = 0.1;
  return {
    stepwise: t * d / (1 + a),
    cfp: a === 0 ? t*d : -Math.expm1(-t * Math.log1p(a)) * d / a,
    limit: a === 0 ? Infinity : d / a
  };
}
function draw() {
  const a = Number(strength.value);
  const t = Number(steps.value);
  const {stepwise, cfp, limit} = displacement(a, t);
  const number = v => v.toFixed(v > 0 && v < 0.0999 ? 3 : 2);
  const bound = Number.isFinite(limit) ? number(limit) : '∞';
  byId('a-value').textContent = a.toFixed(2);
  byId('t-value').textContent = t;
  byId('step-value').textContent = number(stepwise);
  byId('cfp-value').textContent = number(cfp);
  byId('bound-value').textContent = bound;
  plot.setAttribute('aria-label', 'Displacement after ' + t + ' steps. Stepwise ' + number(stepwise) +
    ', CFP ' + number(cfp) + ', limiting CFP displacement ' + bound + '.');
  const w = Math.max(265, Math.round(plot.clientWidth || 680));
  const left = 47, right = w - 18, top = 17, base = 198;
  const high = limit <= stepwise * 1.5 ? Math.max(limit, stepwise) : stepwise;
  const X = i => left + (right - left) * i / t;
  const Y = d => base - (base - top) * d / high;
  plot.setAttribute('viewBox', '0 0 ' + w + ' 250');
  plot.replaceChildren();
  function add(name, attrs, label) {
    const item = document.createElementNS('http://www.w3.org/2000/svg', name);
    for (const [key, value] of Object.entries(attrs)) item.setAttribute(key, value);
    if (label !== undefined) item.textContent = label;
    plot.appendChild(item);
  }
  const ink = '#515b65', red = '#bd4322', blue = '#105ead';
  for (const fraction of [0,0.5,1]) {
    const y = Y(high * fraction);
    add('line', {x1:left, x2:right, y1:y, y2:y, stroke:fraction ? '#dfe4e9' : '#9eaab6'});
    add('text', {x:left-8,y:y+4, 'text-anchor':'end', fill:ink}, Number((high * fraction).toPrecision(3)));
  }
  for (const i of new Set([0,Math.floor(t/2),t])) {
    add('text', {x:X(i),y:218, 'text-anchor':'middle', fill:ink}, i);
  }
  add('text', {x:(left+right)/2,y:243, 'text-anchor':'middle', fill:ink}, 'Optimizer steps');
  if (limit <= high) {
    add('line', {x1:left,x2:right,y1:Y(limit),y2:Y(limit),stroke:blue,'stroke-dasharray':'4 4'});
  }
  add('line', {x1:left,y1:base,x2:right,y2:Y(stepwise),stroke:red,'stroke-width':3});
  const curve = [];
  for (let i = 0; i <= t; i++) curve.push(X(i) + ',' + Y(displacement(a,i).cfp));
  add('polyline', {points:curve.join(' '), fill:'none', stroke:blue, 'stroke-width':3,
    'stroke-linejoin':'round', 'stroke-dasharray':a === 0 || t === 1 ? '7 6' : 'none'});
  add('circle', {cx:right, cy:Y(stepwise), r:4, fill:red});
  add('circle', {cx:right, cy:Y(cfp), r:4, fill:blue});
}
document.querySelector('.sandbox').hidden = false;
strength.addEventListener('input', draw);
steps.addEventListener('input', draw);
byId('reset').addEventListener('click', () => {
  strength.value = strength.defaultValue;
  steps.value = steps.defaultValue;
  draw();
});
draw();
if (window.ResizeObserver) new ResizeObserver(draw).observe(plot.parentElement);
else window.addEventListener('resize', draw);
window.addEventListener('pageshow', () => { updateChart(); draw(); });

// The side index stays outside the reading column on wide screens.
const contents = document.querySelector('.contents');
const links = Array.from(contents.querySelectorAll('a'));
const sections = links.map(link => byId(link.hash.slice(1)));
function locate() {
  if (!contents.offsetWidth) return;
  let current = 0;
  sections.forEach((section, i) => {
    if (section.getBoundingClientRect().top <= window.innerHeight * 0.27) current = i;
  });
  if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 3) current = links.length - 1;
  links.forEach((link,i) => {
    if (current === i) link.setAttribute('aria-current','location');
    else link.removeAttribute('aria-current');
  });
}
window.addEventListener('scroll', locate, {passive: true});
window.addEventListener('resize', locate);
locate();

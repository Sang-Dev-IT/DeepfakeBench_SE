// Results page: pick one run in a dropdown. Six metric numbers act as tabs; the chosen one gets one big
// line chart (that metric over every test, the chosen test marked). Below: the ROC curve and the
// confusion bars, then the sample images. A toggle switches between the best test and the latest one.
// The page is built once; changing run, metric or test moves what is already there.
import {
  api, h, t, mountHeader, tween, num, pct, int, dec, query, setQuery, emptyState, sampleBanner, reducedMotion, modelName,
} from './common.js';
import { LineChart } from './chart.js';

mountHeader('results');
const main = document.getElementById('main');
const enc = encodeURIComponent;

// one tab per metric, in this order; the big chart never mixes two metrics
const TILES = [
  { key: 'auc', name: 'AUC', hint: 'results.hint.auc', color: 'var(--amber)', format: (v) => num(v), y: 'unit' },
  { key: 'acc', name: t('results.acc'), hint: 'results.hint.acc', color: 'var(--sky)', format: (v) => pct(v), y: 'unit' },
  { key: 'ap', name: t('results.ap'), hint: 'results.hint.ap', color: 'var(--violet)', format: (v) => num(v), y: 'unit' },
  // EER is an error rate: lower is better, and its values sit near 0, so its axis starts at 0
  { key: 'eer', name: t('results.eer'), hint: 'results.hint.eer', color: 'var(--fake)', format: (v) => num(v), y: 'auto0' },
  { key: 'acc_real', name: t('results.accReal'), hint: 'results.hint.accReal', color: 'var(--real)', format: (v) => pct(v), y: 'unit' },
  { key: 'acc_fake', name: t('results.accFake'), hint: 'results.hint.accFake', color: 'var(--fake)', format: (v) => pct(v), y: 'unit' },
];
const DRAW_MS = 900;
const SLIDE_MS = 700;

let rows = [];
let select;
let view;
let token = 0;
let current = null; // { row, tests, points }
let metricKey = TILES.some((m) => m.key === query().get('metric')) ? query().get('metric') : 'auc';
let pointKey = 'best';
const results = new Map(); // run id -> promise of /api/runs/{id}/results, fetched once

const fetchResults = (id) => {
  if (!results.has(id)) results.set(id, api(`/api/runs/${enc(id)}/results`));
  return results.get(id);
};
const testOf = (res, row) => { const e = res?.datasets[row.dataset]; return e ? e.best ?? e.latest : null; };
const testSize = (c) => (c ? c.tn + c.fp + c.fn + c.tp : null);
const metric = () => TILES.find((m) => m.key === metricKey);
const ease = (k) => 1 - Math.pow(1 - k, 3);
const pad = (n) => String(n).padStart(2, '0');
function day(ts) {
  const d = new Date(ts * 1000);
  return `${pad(d.getDate())}/${pad(d.getMonth() + 1)} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

async function init() {
  let runs;
  let compare;
  try {
    [runs, compare] = await Promise.all([api('/api/runs'), api('/api/results/compare')]);
  } catch (err) {
    main.replaceChildren(h('p', { class: 'empty' }, t('error.load', { msg: err.message })));
    return;
  }
  if (!runs.length) return emptyState(main);
  const runInfo = new Map(runs.map((r) => [r.id, r]));

  // The trainer's cross-dataset "avg" entry only matters when a run has nothing else.
  rows = compare.filter((r) => r.dataset !== 'avg' || !compare.some((o) => o.run_id === r.run_id && o.dataset !== 'avg'));
  if (!rows.length) {
    main.replaceChildren(h('section', { class: 'empty' }, h('h2', {}, t('results.title')), h('p', { class: 'muted' }, t('results.none'))));
    return;
  }
  // test sizes go into the option text, so a short trial run is visible before it is chosen
  const all = await Promise.all(rows.map((r) => fetchResults(r.run_id).catch(() => null)));
  rows = rows.map((r, i) => ({ ...r, info: runInfo.get(r.run_id) ?? {}, size: testSize(testOf(all[i], r)?.confusion) }));
  // a test far smaller than the others on the same set is a trial run; say so in its option
  const usual = new Map();
  for (const r of rows) usual.set(r.dataset, Math.max(usual.get(r.dataset) ?? 0, r.size ?? 0));

  select = h('select', { id: 'run-pick', onchange: () => choose(Number(select.value)) }, rows.map((r, i) => {
    const notes = [];
    if (r.info.status === 'live') notes.push(t('results.state.live').toLowerCase());
    if (r.size && r.size < usual.get(r.dataset) / 2) notes.push(t('results.optSmall', { n: int(r.size) }));
    const when = r.info.started_ts ? day(r.info.started_ts) : r.run_id;
    const text = `${modelName(r.model) ?? r.run_id} · ${r.dataset} · ${when} · AUC ${num(r.auc)}${notes.length ? ` (${notes.join(', ')})` : ''}`;
    return h('option', { value: i }, text);
  }));
  view = buildView();
  main.replaceChildren(
    h('div', { class: 'run-pick' },
      h('label', { for: 'run-pick' }, t('results.pick')),
      select,
      view.pointGroup),
    view.node);

  const q = query();
  let start = rows.findIndex((r) => r.run_id === q.get('run') && r.dataset === q.get('dataset'));
  if (start < 0) {
    const real = rows.filter((r) => !r.synthetic);
    const pool = real.length ? real : rows;
    start = rows.indexOf(pool.reduce((a, b) => ((b.auc ?? -1) > (a.auc ?? -1) ? b : a)));
  }
  choose(start);
}

function choose(i) {
  const row = rows[i];
  select.value = String(i);
  setQuery({ run: row.run_id, dataset: row.dataset });
  showDetail(row);
}

/** The page skeleton, made once: summary line, metric tabs, one big chart, ROC, confusion bars, samples. */
function buildView() {
  const banner = h('div');
  const keys = ['best', 'latest'];
  const chips = keys.map((key) => h('button', {
    class: 'chip', type: 'button', 'aria-pressed': String(key === pointKey),
    onclick: () => {
      pointKey = key;
      chips.forEach((c, k) => c.setAttribute('aria-pressed', String(keys[k] === key)));
      showPoint(true);
    },
  }, t(`results.point.${key}`)));
  const pointGroup = h('div', { class: 'filters', role: 'group', 'aria-label': t('results.points') }, chips);

  // metric tabs: number in big type; the chosen one is outlined by a frame that slides between tabs
  const glider = h('span', { class: 'kpi-glider', 'aria-hidden': 'true' });
  const tabs = TILES.map((m) => {
    const value = h('b', { class: 'kpi-value' }, '—');
    const btn = h('button', {
      class: 'kpi', type: 'button', role: 'tab', id: `kpi-${m.key}`, 'aria-controls': 'metric-panel',
      'aria-selected': 'false', tabindex: '-1', onclick: () => pickMetric(m.key, true),
    },
    h('span', { class: 'kpi-name' }, h('i', { class: 'tile-swatch', style: `background:${m.color}` }), m.name),
    value,
    h('span', { class: 'kpi-hint' }, t(m.hint)));
    return { m, btn, value };
  });
  const tablist = h('div', { class: 'kpi-row', role: 'tablist', 'aria-label': t('results.metrics') }, glider, ...tabs.map((x) => x.btn));
  tablist.addEventListener('keydown', (e) => {
    const at = TILES.findIndex((m) => m.key === metricKey);
    const to = { ArrowRight: at + 1, ArrowLeft: at - 1, Home: 0, End: TILES.length - 1 }[e.key];
    if (to == null) return;
    e.preventDefault();
    const next = TILES[(to + TILES.length) % TILES.length];
    pickMetric(next.key, true);
    tabs.find((x) => x.m.key === next.key).btn.focus();
  });
  new ResizeObserver(() => placeGlider()).observe(tablist);

  const panelTitle = h('h3', {});
  const bigHost = h('div', { class: 'chart big' });
  const panel = h('section', { class: 'metric-panel', id: 'metric-panel', role: 'tabpanel' },
    h('header', {}, panelTitle),
    h('p', { class: 'muted' }, t('results.hint.line')),
    bigHost);
  const chart = new LineChart(bigHost, {
    label: metric().name, yDomain: metric().y, head: false,
    xFormat: (v) => dec(Math.round(v)),
    colors: Object.fromEntries(TILES.map((m) => [m.key, m.color])),
  });

  const rocHost = h('div', { class: 'chart roc' });
  const roc = new LineChart(rocHost, {
    label: t('results.roc'), yDomain: [0, 1], head: false,
    yFormat: (v) => dec(v, 1), xFormat: (v) => dec(v, 1),
    colors: { roc: 'var(--amber)', chance: 'var(--muted)' },
  });
  roc.setXMax(1);
  roc.setPoints('chance', [{ x: 0, y: 0 }, { x: 1, y: 1 }], t('chance'), true);
  roc.series.get('chance').path.style.strokeDasharray = '6 6';

  const bars = [classRow('real'), classRow('fake')];
  const samples = h('section', { class: 'section' });

  const node = h('div', { class: 'run-detail' },
    banner,
    tablist,
    panel,
    h('div', { class: 'pair-grid' },
      h('section', { class: 'metric-tile' },
        h('header', {}, h('h3', {}, t('results.roc'))),
        h('p', { class: 'muted' }, t('results.rocAxes')),
        rocHost),
      h('section', { class: 'metric-tile' },
        h('header', {}, h('h3', {}, t('results.matrix'))),
        h('p', { class: 'muted' }, t('results.hint.matrix')),
        h('div', { class: 'class-bars' }, ...bars.map((b) => b.node)))),
    samples);

  function placeGlider() {
    const tab = tabs.find((x) => x.m.key === metricKey);
    if (!tab) return;
    const b = tab.btn;
    glider.style.width = `${b.offsetWidth}px`;
    glider.style.height = `${b.offsetHeight}px`;
    glider.style.transform = `translate(${b.offsetLeft}px, ${b.offsetTop}px)`;
    glider.style.borderColor = tab.m.color;
  }

  function markTabs() {
    for (const { m, btn } of tabs) {
      const on = m.key === metricKey;
      btn.setAttribute('aria-selected', String(on));
      btn.tabIndex = on ? 0 : -1;
    }
    panel.setAttribute('aria-labelledby', `kpi-${metricKey}`);
    const m = metric();
    panelTitle.replaceChildren(h('i', { class: 'tile-swatch', style: `background:${m.color}` }), t('results.over', { name: m.name }));
    placeGlider();
  }
  markTabs();

  return { node, banner, pointGroup, tabs, chart, bigHost, roc, rocHost, bars, samples, markTabs, marker: { x: null, raf: 0 }, swap: 0 };
}

function pickMetric(key, fromUser) {
  if (key === metricKey && fromUser) return;
  metricKey = key;
  setQuery({ metric: key });
  view.markTabs();
  drawMetric(fromUser);
}

async function showDetail(row) {
  const mine = ++token;
  let res;
  let metrics;
  try {
    [res, metrics] = await Promise.all([fetchResults(row.run_id), api(`/api/runs/${enc(row.run_id)}/metrics`)]);
  } catch (err) {
    if (mine === token) view.banner.replaceChildren(h('p', { class: 'empty' }, t('error.load', { msg: err.message })));
    return;
  }
  if (mine !== token) return;

  const entry = res.datasets[row.dataset];
  current = {
    row,
    tests: metrics.test.filter((p) => p.dataset === row.dataset && p.auc != null),
    points: { best: entry.best ?? entry.latest, latest: entry.latest ?? entry.best },
  };
  view.banner.replaceChildren(...(res.synthetic ? [sampleBanner()] : []));
  view.marker.x = null;
  showPoint(false);
  drawMetric(false);
  loadSamples(view.samples, row, mine);
}

/** Everything that depends on the chosen test: the six numbers, ROC, confusion bars, the dot. */
function showPoint(slide) {
  const test = current.points[pointKey];
  const c = test.confusion;
  for (const { m, value } of view.tabs) tween(value, test[m.key], m.format, 800);
  drawRoc(test.roc, test.eer);
  view.bars[0].show(c && { right: c.tn, wrong: c.fp, label: t('results.byClass.real', { n: int(c.tn + c.fp) }), wrongKey: 'results.byClass.asFake' });
  view.bars[1].show(c && { right: c.tp, wrong: c.fn, label: t('results.byClass.fake', { n: int(c.fn + c.tp) }), wrongKey: 'results.byClass.asReal' });
  if (slide) placeMarker(true);
}

/** The big chart: the chosen metric over every test. On a tab change the old line fades out first. */
function drawMetric(fade) {
  const swap = ++view.swap;
  const { chart, bigHost } = view;
  const apply = () => {
    if (swap !== view.swap) return;
    bigHost.classList.remove('fading');
    const m = metric();
    chart.clear();
    chart.opts.yDomain = m.y;
    chart.opts.yFormat = (v, exact) => (exact ? m.format(v) : dec(v, 2));
    chart.svg.setAttribute('aria-label', t('results.over', { name: m.name }));
    chart.setPoints(m.key, current.tests.map((p) => ({ x: p.step, y: p[m.key] })), m.name);
    view.marker.x = null;
    placeMarker(false);
    drawIn(chart, m.key, bigHost);
  };
  if (fade && !reducedMotion) {
    bigHost.classList.add('fading');
    setTimeout(apply, 160);
  } else apply();
}

/** The dot on the big line at the chosen test; it slides along the line when the test changes. */
function placeMarker(slide) {
  const m = metric();
  const { chart, marker } = view;
  cancelAnimationFrame(marker.raf);
  const pts = chart.series.get(m.key)?.points ?? [];
  const test = current.points[pointKey];
  const at = current.tests.find((p) => p.step === test.step);
  if (!at || at[m.key] == null || !pts.length) { chart.setMarkers([]); marker.x = null; return; }
  const label = `${m.name} ${m.format(at[m.key])}`;
  const set = (x) => chart.setMarkers([{ x, y: yAt(pts, x), label }]);
  const from = marker.x;
  marker.x = at.step;
  if (!slide || reducedMotion || from == null || from === at.step) { set(at.step); return; }
  const start = performance.now();
  const frame = (now) => {
    const k = Math.min(1, (now - start) / SLIDE_MS);
    set(from + (at.step - from) * ease(k));
    if (k < 1) marker.raf = requestAnimationFrame(frame);
  };
  marker.raf = requestAnimationFrame(frame);
}

/** The y of a polyline at x, so a sliding dot stays on the line. */
function yAt(pts, x) {
  if (x <= pts[0].x) return pts[0].y;
  for (let i = 1; i < pts.length; i++) {
    const a = pts[i - 1];
    const b = pts[i];
    if (x <= b.x) return a.y + ((b.y - a.y) * (x - a.x)) / (b.x - a.x || 1);
  }
  return pts.at(-1).y;
}

/** Draw a line from left to right with a stroke dash; markers wait until the line is there. */
function drawIn(chart, key, host) {
  if (reducedMotion) return;
  host.classList.add('drawing');
  requestAnimationFrame(() => requestAnimationFrame(() => {
    const path = chart.series.get(key)?.path;
    const len = path?.getTotalLength?.() ?? 0;
    if (!len) { host.classList.remove('drawing'); return; }
    path.style.transition = 'none';
    path.style.strokeDasharray = `${len} ${len}`;
    path.style.strokeDashoffset = String(len);
    path.getBoundingClientRect();
    path.style.transition = `stroke-dashoffset ${DRAW_MS}ms cubic-bezier(0.3, 0.7, 0.2, 1)`;
    path.style.strokeDashoffset = '0';
    const done = () => {
      path.style.transition = '';
      path.style.strokeDasharray = '';
      path.style.strokeDashoffset = '';
      host.classList.remove('drawing');
    };
    path.addEventListener('transitionend', done, { once: true });
    setTimeout(done, DRAW_MS + 200);
  }));
}

function drawRoc(rocData, eer) {
  const { roc, rocHost } = view;
  if (!rocData) {
    roc.setPoints('roc', [], 'ROC');
    roc.setMarkers([]);
    return;
  }
  const points = rocData.fpr.map((x, i) => ({ x, y: rocData.tpr[i] }));
  // the EER point: where the false-alarm rate equals the miss rate (fpr = 1 - tpr)
  const gap = (p) => Math.abs(p.x - (1 - p.y));
  const at = points.reduce((best, p) => (gap(p) < gap(best) ? p : best), points[0]);
  roc.setPoints('roc', points, 'ROC');
  roc.setMarkers(at && eer != null ? [{ x: at.x, y: at.y, label: `EER ${num(eer)}` }] : []);
  drawIn(roc, 'roc', rocHost);
}

/** One confusion bar (real or fake images): right part in the class colour, mistakes in amber. Counts tween. */
function classRow(kind) {
  const label = h('span', { class: 'cr-label' }, '—');
  const right = h('i', { class: kind });
  const wrong = h('i', { class: 'err' });
  const track = h('span', { class: 'cr-track' }, right, wrong);
  const rightText = h('b', {});
  const share = h('span', {});
  const wrongText = h('span', {});
  const node = h('div', { class: 'class-row' }, label, track, h('span', { class: 'cr-text' }, rightText, share, wrongText));
  return {
    node,
    show(d) {
      if (!d) { label.textContent = '—'; track.classList.remove('in'); return; }
      label.textContent = d.label;
      const total = d.right + d.wrong;
      tween(rightText, d.right, (v) => t('results.byClass.right', { n: int(v) }), 800);
      tween(share, total ? d.right / total : null, (v) => ` (${pct(v)}), `, 800);
      tween(wrongText, d.wrong, (v) => t(d.wrongKey, { n: int(v) }), 800);
      // set after a frame so the first fill grows from zero; later changes slide between runs
      requestAnimationFrame(() => requestAnimationFrame(() => {
        right.style.flexGrow = String(d.right);
        wrong.style.flexGrow = String(d.wrong);
        track.classList.add('in');
      }));
    },
  };
}

async function loadSamples(host, row, mine) {
  host.replaceChildren(h('h2', {}, t('results.samples')));
  let data;
  try {
    data = await api(`/api/runs/${enc(row.run_id)}/samples/${enc(row.dataset)}`);
  } catch {
    if (mine === token) host.append(h('p', { class: 'muted' }, t('sample.none')));
    return;
  }
  if (mine !== token) return;

  const filters = {
    all: () => true,
    correct: (s) => s.correct,
    wrong: (s) => !s.correct,
    real: (s) => s.label === 0,
    fake: (s) => s.label === 1,
  };
  const grid = h('div', { class: 'samples' });
  const chips = Object.keys(filters).map((key) => h('button', {
    class: 'chip', type: 'button', 'aria-pressed': String(key === 'all'),
    onclick: () => {
      chips.forEach((c) => c.setAttribute('aria-pressed', String(c === chips[Object.keys(filters).indexOf(key)])));
      paint(key);
    },
  }, t(`filter.${key}`)));

  function paint(key) {
    grid.replaceChildren(...data.samples.filter(filters[key]).map(tile));
    requestAnimationFrame(() => grid.querySelectorAll('.bar-fill').forEach((b) => { b.style.transform = `scaleX(${b.dataset.p})`; }));
  }
  host.append(h('div', { class: 'filters', role: 'group', 'aria-label': t('results.samples') }, chips), grid);
  paint('all');
}

function tile(s) {
  const truth = s.label === 1 ? 'fake' : 'real';
  const holder = h('div', { class: 'img' }, t('sample.noImage'));
  if (s.image_url) {
    const img = h('img', { src: s.image_url, alt: `${t(`sample.${truth}`)}, ${t('sample.pFake', { p: num(s.prob, 2) })}`, loading: 'lazy' });
    img.addEventListener('error', () => holder.replaceChildren(t('sample.noImage')));
    holder.replaceChildren(img);
  }
  return h('div', { class: `sample${s.correct ? '' : ' wrong'}` },
    holder,
    h('div', { class: 'meta' },
      h('div', { class: 'row' }, h('span', { class: `truth ${truth}` }, t(`sample.${truth}`)), h('span', {}, num(s.prob, 2))),
      h('div', { class: 'bar-track' }, h('div', { class: `bar-fill ${s.prob > 0.5 ? 'fake' : 'real'}`, 'data-p': String(s.prob) }))));
}

init();

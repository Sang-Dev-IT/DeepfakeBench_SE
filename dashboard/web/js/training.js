// Training page: one run, live or replayed over SSE. Four zones, each in its own panel:
// the run (status, counters, timeline), UCF's loss parts (3D), the loss curve, and evaluation.
import {
  api, h, t, mountHeader, num, pct, int, dec, query, setQuery,
  emptyState, pickRun, sampleBanner, modelName,
} from './common.js';
import { LineChart } from './chart.js';
import { BRANCHES, createForge, setLiveMode } from './train3d.js';

const RETRY_MS = 1500;
// An evaluation pass takes about 5 minutes with no records, so only longer silences count as a hang.
const STALL_SECONDS = 600;
const RATE_WINDOW = 30;
// A running trainer is silent while it evaluates, so silence means "waiting", not "stopped".
const QUIET_SECONDS = 45;
const SMOOTHING = 0.15;
// Past any real step: seeking here loads the whole run at once.
const END_STEP = 1e12;

mountHeader('training');
const main = document.getElementById('main');

const S = {
  run: null, mode: 'replay', speed: 10, es: null, retry: null,
  lastStep: -1, total: null, epochs: null, stepsPerEpoch: null,
  ended: false, evals: [], metrics: null, liveNote: 0, ema: {}, lastTs: null,
  model: null, startTs: null, tsHist: [], endGap: null, error: null,
  forge: null, forgeP: null, shares: null, forgeView: null, firstLoss: null,
};
// Only a run still being written to is followed live; anything else opens on its final state.
const defaultMode = (run) => (run.status === 'live' ? 'live' : 'replay');
const ui = {};
let lossChart;
let metricChart;

const metricLabel = (key) => (key === 'acc' ? t('metric.acc') : key === 'auc' ? t('metric.auc') : key);

/** Zone heading sits outside its panel: a short title, then one neutral lead sentence. */
function zone(cls, title, lead, ...body) {
  return h('section', { class: `zone ${cls}` },
    h('header', { class: 'zone-head' }, h('h2', {}, title), lead),
    ...body);
}

function buildUI(runs) {
  ui.runSel = h('select', { 'aria-label': t('run.label'), onchange: () => switchRun(ui.runSel.value) },
    runs.map((r) => h('option', { value: r.id }, `${r.id}${r.synthetic ? ` (${t('results.sample')})` : ''}`)));
  ui.status = h('span', { class: 'status', role: 'status' }, h('span', { class: 'dot' }), h('span', { class: 'text' }));
  ui.banner = h('div');

  ui.modelBadge = h('span', { class: 'model-badge', hidden: true });
  ui.stEpoch = h('b', {}, '—');
  ui.stStep = h('b', {}, '—');
  ui.stTime = h('b', {}, '—');
  ui.stRateLabel = h('span', {}, t('strip.rate'));
  ui.stRate = h('b', {}, '—');
  ui.stWarn = h('span', { class: 'chip warn', hidden: true, role: 'status' });
  const stat = (label, value) => h('div', { class: 'stat' }, typeof label === 'string' ? h('span', {}, label) : label, value);

  ui.alertText = h('p');
  ui.alertPre = h('pre');
  ui.alertDetails = h('details', {}, h('summary', {}, t('alert.details')), ui.alertPre);
  ui.alert = h('div', { class: 'run-alert', role: 'alert', hidden: true }, ui.alertText, ui.alertDetails);

  ui.fill = h('div', { class: 'fill' });
  ui.ticks = h('div');
  ui.epochMarks = h('div', { class: 'epoch-marks', 'aria-hidden': 'true' });
  ui.range = h('input', {
    type: 'range', min: 0, max: 1, step: 1, value: 0, 'aria-label': t('timeline.label'),
    oninput: () => previewSeek(Number(ui.range.value)),
    onchange: () => seek(Number(ui.range.value)),
  });
  const runZone = zone('zone-run', t('zone.run'), null,
    h('div', { class: 'panel run-panel' },
      h('div', { class: 'run-head' }, ui.modelBadge, ui.runSel, ui.stWarn, ui.status),
      ui.banner,
      h('div', { class: 'stats' },
        stat(t('strip.epoch'), ui.stEpoch),
        stat(t('strip.step'), ui.stStep),
        stat(t('strip.elapsed'), ui.stTime),
        stat(ui.stRateLabel, ui.stRate)),
      h('div', { class: 'timeline' }, h('div', { class: 'track' }, ui.fill), ui.ticks, ui.epochMarks, ui.range),
      ui.alert));

  ui.forgeHost = h('div', { class: 'gl-host forge-host' }, h('span', { class: 'visually-hidden' }, t('forge.aria')));
  ui.forgeRows = new Map();
  ui.forgeLegend = h('ol', { class: 'forge-legend' }, BRANCHES.map((b) => {
    const row = { pct: h('b', { class: 'pct' }, '—'), bar: h('i'), val: h('span', { class: 'val' }, '—') };
    ui.forgeRows.set(b.key, row);
    return h('li', { style: `--c:${b.color}` },
      h('i', { class: 'sw' }),
      h('span', { class: 'name' }, b.name, h('small', {}, b.sub)),
      row.pct,
      h('span', { class: 'bar' }, row.bar),
      row.val);
  }));
  ui.forgeSum = h('p', { class: 'forge-sum' }, t('forge.wait'));
  ui.forgeNews = h('ul', { class: 'forge-news' });
  ui.forgeSec = zone('zone-forge', t('zone.forge'), h('p', { class: 'lead' }, t('zone.forgeLead')),
    h('div', { class: 'panel forge-panel' },
      h('div', { class: 'forge-grid' },
        h('figure', { class: 'forge-fig' }, ui.forgeHost, h('figcaption', {}, t('forge.drag'))),
        h('div', { class: 'forge-side' }, ui.forgeLegend, ui.forgeSum)),
      h('div', { class: 'forge-news-box' },
        h('h3', {}, t('news.title'), h('span', { class: 'muted' }, ` · ${t('news.basis')}`)), ui.forgeNews)));
  ui.forgeSec.hidden = true;

  ui.lossLegend = h('div', { class: 'legend' });
  ui.lossHost = h('div', { class: 'chart tall' });
  const lossZone = zone('zone-loss', t('zone.loss'), h('p', { class: 'lead' }, t('zone.lossLead')),
    h('div', { class: 'panel' }, ui.lossLegend, ui.lossHost));

  ui.metricLegend = h('div', { class: 'legend' });
  ui.metricHost = h('div', { class: 'chart short' });
  ui.evalBody = h('div', { class: 'eval-body' }, h('span', { class: 'muted' }, t('eval.none')));
  const evalZone = zone('zone-eval', t('zone.eval'), h('p', { class: 'lead' }, t('zone.evalLead')),
    h('div', { class: 'panel eval-panel' },
      h('div', {}, ui.metricLegend, ui.metricHost),
      h('div', { class: 'eval-card' }, h('h3', {}, t('eval.title')), ui.evalBody)));

  ui.live = h('div', { class: 'visually-hidden', 'aria-live': 'polite' });
  main.replaceChildren(runZone, ui.forgeSec, lossZone, evalZone, ui.live);

  lossChart = new LineChart(ui.lossHost, {
    label: t('chart.loss'), yDomain: 'auto0', yFormat: (v, detail) => dec(v, detail ? 4 : 2),
    colors: { raw: 'var(--muted)', overall: 'var(--amber)' },
  });
  metricChart = new LineChart(ui.metricHost, {
    label: t('chart.metric'), yDomain: 'unit', yFormat: (v, detail) => dec(v, detail ? 4 : 2), head: false,
    colors: { acc: 'var(--sky)', auc: 'var(--violet)' },
  });
}

/* ---------- status ---------- */

function setStatus(state) {
  ui.status.dataset.state = state;
  ui.status.querySelector('.text').textContent = t(`status.${state}`);
  S.forge?.setFlowing(isFlowing());
}

const isFlowing = () => ['live', 'replay'].includes(ui.status.dataset.state);

function syncControls() {
  const live = S.mode === 'live';
  setLiveMode(live);
  ui.range.disabled = live;
  ui.range.title = live ? t('timeline.liveOnly') : t('timeline.hint');
}

function resetData() {
  clearTimeout(S.retry);
  lossChart.clear();
  metricChart.clear();
  Object.assign(S, {
    lastStep: -1, evals: [], ended: false, ema: {}, lastTs: null, tsHist: [], endGap: null, error: null,
    shares: null, forgeView: null, firstLoss: null,
  });
  S.forge?.reset();
  fillForge();
  paintStrip();
  paintAlert();
  ui.lossLegend.replaceChildren();
  ui.metricLegend.replaceChildren();
  ui.evalBody.replaceChildren(h('span', { class: 'muted' }, t('eval.none')));
  ui.ticks.replaceChildren();
  paintProgress(0);
}

function closeStream() {
  clearTimeout(S.retry);
  if (S.es) { S.es.close(); S.es = null; }
}

/* ---------- streaming ---------- */

function connect(from) {
  closeStream();
  S.ended = false;
  setStatus('connecting');
  syncControls();
  const params = new URLSearchParams({ mode: S.mode, speed: S.speed, from_step: Math.max(0, from) });
  const es = new EventSource(`/api/runs/${encodeURIComponent(S.run.id)}/stream?${params}`);
  S.es = es;
  es.addEventListener('open', () => setStatus(S.mode));
  es.addEventListener('run_start', (e) => onRunStart(JSON.parse(e.data)));
  es.addEventListener('train', (e) => onTrain(JSON.parse(e.data)));
  es.addEventListener('test', (e) => onTest(JSON.parse(e.data)));
  es.addEventListener('run_end', (e) => onRunEnd(JSON.parse(e.data)));
  es.addEventListener('replay_end', () => finish('done'));
  es.onerror = () => {
    if (es !== S.es) return;
    es.close();
    S.es = null;
    if (S.ended) return;
    setStatus('offline');
    S.retry = setTimeout(() => connect(S.lastStep + 1), RETRY_MS);
  };
}

/** run_end only says the process exited; "finished" is claimed only if training reached the end. */
function onRunEnd(ev) {
  // A process that hung before it died shows up as a long silence before run_end.
  if (ev.ts != null && S.lastTs != null && ev.ts - S.lastTs > STALL_SECONDS) S.endGap = ev.ts - S.lastTs;
  if (ev.status === 'failed') {
    S.error = ev.error || '';
    paintAlert();
    finish('failed');
    return;
  }
  paintAlert();
  const reached = Math.max(S.lastStep, ...S.evals.map((e) => e.step));
  const complete = S.total != null && reached >= S.total * 0.97 - 1;
  finish(ev.status !== 'interrupted' && complete ? 'finished' : 'stale');
}

function finish(state) {
  S.ended = true;
  closeStream();
  setStatus(state);
  syncControls();
}

function onRunStart(ev) {
  S.model = ev.model ?? S.model;
  S.startTs = ev.ts ?? S.startTs;
  syncModelViews();
  S.epochs = ev.epochs ?? null;
  S.stepsPerEpoch = ev.steps_per_epoch ?? null;
  S.total = S.epochs && S.stepsPerEpoch ? S.epochs * S.stepsPerEpoch : S.total;
  // Charts span the epochs reached so far; the timeline shows the whole run.
  if (S.lastStep < 0) setChartSpan(0);
  if (S.total) ui.range.max = S.total;
  // Records loaded before run_start may already run past its epoch count.
  const reached = S.stepsPerEpoch && S.lastStep >= 0 ? Math.floor(S.lastStep / S.stepsPerEpoch) + 1 : 0;
  if (S.epochs && reached > S.epochs) growEpochs(reached);
  drawMarks();
  paintLead();
  paintProgress(Math.max(0, S.lastStep));
  paintStrip(); // an opened-at-the-end run has its records before run_start's timestamp
  ui.banner.replaceChildren(...(ev.synthetic || S.run.synthetic ? [sampleBanner()] : []));
}

function paintLead() {
  const model = modelName(S.model ?? S.run?.model);
  ui.modelBadge.hidden = !model;
  ui.modelBadge.textContent = model ?? '';
}

function onTrain(ev) {
  addTrain(ev);
  showProgress(ev);
}

/** Logs written before the sink counted the repo's extra epoch under-report the total. */
function growEpochs(count) {
  S.epochs = count;
  if (S.stepsPerEpoch) S.total = count * S.stepsPerEpoch;
  if (S.total) ui.range.max = S.total;
  drawMarks();
  paintLead();
}

function showProgress(ev) {
  if (S.epochs && ev.epoch >= S.epochs) growEpochs(ev.epoch + 1);
  paintProgress(ev.step, ev.epoch);
  paintStrip();
  if (performance.now() - S.liveNote > 2500) {
    S.liveNote = performance.now();
    ui.live.textContent = `${t('strip.step')} ${ev.step}, ${t('readout.loss')} ${num(ev.loss?.overall)}`;
  }
}

function setChartSpan(step) {
  const spe = S.stepsPerEpoch;
  const end = spe ? Math.ceil((step + 1) / spe) * spe : null;
  lossChart.setXMax(end);
  metricChart.setXMax(end);
}

/** Exponential moving average per series: single batches are too noisy to read a trend from. */
function smooth(key, value) {
  const prev = S.ema[key];
  S.ema[key] = prev == null ? value : prev + SMOOTHING * (value - prev);
  return S.ema[key];
}

function addTrain(ev) {
  S.lastStep = ev.step;
  S.lastTs = ev.ts ?? S.lastTs;
  if (ev.ts != null) {
    S.tsHist.push({ step: ev.step, ts: ev.ts });
    if (S.tsHist.length > RATE_WINDOW) S.tsHist.shift();
  }
  setChartSpan(ev.step);
  const x = ev.step;
  const loss = ev.loss || {};
  if (loss.overall != null) {
    lossChart.push('raw', { x, y: loss.overall }, t('series.raw'), true);
    lossChart.series.get('raw').path.style.opacity = '0.4';
    lossChart.push('overall', { x, y: smooth('loss', loss.overall) }, t('series.trend'));
  }
  // Parts are tracked for the change summary; the forge draws them, the loss chart does not.
  for (const [key, value] of Object.entries(loss)) {
    if (key !== 'overall' && value != null) smooth(`loss.${key}`, value);
  }
  if (isUcf()) updateShares(ev);
  const metric = ev.metric || {};
  const headline = ['acc', 'auc'].filter((k) => k in metric);
  for (const key of headline.length ? headline : Object.keys(metric)) {
    if (metric[key] != null) metricChart.push(key, { x, y: smooth(`metric.${key}`, metric[key]) }, metricLabel(key));
  }
  scheduleLegends();
}

function refreshLiveStatus() {
  if (!S.es || S.mode !== 'live' || S.ended) return;
  const quiet = S.lastTs != null && Date.now() / 1000 - S.lastTs > QUIET_SECONDS;
  setStatus(quiet ? 'waiting' : 'live');
  paintStrip();
}
setInterval(refreshLiveStatus, 3000);

/* ---------- run zone: counters, alert, timeline ---------- */

function duration(sec) {
  if (sec == null || !Number.isFinite(sec) || sec < 0) return '—';
  if (sec < 60) return t('dur.s', { n: Math.round(sec) });
  const m = Math.round(sec / 60);
  if (m < 60) return t('dur.m', { n: m });
  return m % 60 ? t('dur.hm', { h: Math.floor(m / 60), m: m % 60 }) : t('dur.h', { h: m / 60 });
}

/** Seconds per step over the last records; evaluation pauses inside the window are included on purpose. */
function secondsPerStep() {
  const a = S.tsHist[0];
  const b = S.tsHist.at(-1);
  return a && b && b.step > a.step ? (b.ts - a.ts) / (b.step - a.step) : null;
}

function paintStrip() {
  if (!ui.stTime) return;
  ui.stTime.textContent = S.startTs != null && S.lastTs != null ? duration(S.lastTs - S.startTs) : '—';
  const rate = secondsPerStep();
  const step = S.tsHist.at(-1)?.step;
  const eta = S.mode === 'live' && rate && S.total && step != null;
  ui.stRateLabel.textContent = eta ? t('strip.eta') : t('strip.rate');
  ui.stRate.textContent = eta ? duration(rate * Math.max(0, S.total - step))
    : rate ? t('dur.perStep', { n: dec(rate, 1) }) : '—';
  const quiet = S.mode === 'live' && !S.ended && S.lastTs != null ? Date.now() / 1000 - S.lastTs : 0;
  ui.stWarn.hidden = quiet <= STALL_SECONDS;
  ui.stWarn.textContent = quiet > STALL_SECONDS ? t('strip.stall', { d: duration(quiet) }) : '';
}

/** One block for how a run ended badly: a short sentence, the raw error folded away. */
function paintAlert() {
  if (!ui.alert) return;
  const parts = [];
  if (S.error != null) parts.push(t('alert.failed', { step: int(Math.max(0, S.lastStep)) }));
  if (S.endGap) parts.push(t(S.error != null ? 'alert.gap' : 'alert.gapOnly', { d: duration(S.endGap) }));
  ui.alert.hidden = !parts.length;
  ui.alertText.textContent = parts.join(' ');
  ui.alertDetails.hidden = !S.error;
  ui.alertPre.textContent = S.error || '';
}

function drawMarks() {
  ui.ticks.replaceChildren();
  S.evals.forEach(addTick);
  const { total, epochs, stepsPerEpoch: spe } = S;
  ui.epochMarks.replaceChildren(...(total && epochs && spe ? Array.from({ length: epochs }, (_, i) =>
    h('span', { style: `left:${(i * spe / total) * 100}%;width:${(spe / total) * 100}%` }, t('epoch.short', { n: i + 1 })))
    : []));
}

function addTick(ev) {
  if (!S.total || ev.dataset === 'avg') return;
  ui.ticks.append(h('div', { class: 'tick', style: `left:${(ev.step / S.total) * 100}%`, title: `${ev.dataset}: AUC ${num(ev.auc)}` }));
}

function paintProgress(step, epoch) {
  const total = S.total || Math.max(step, 1);
  ui.fill.style.transform = `scaleX(${Math.min(1, step / total)})`;
  if (S.total && Number(ui.range.max) !== S.total) ui.range.max = S.total;
  if (document.activeElement !== ui.range) ui.range.value = step;
  const spe = S.stepsPerEpoch;
  const started = S.lastStep >= 0;
  const n = (epoch ?? (spe ? Math.floor(step / spe) : 0)) + 1;
  // "4 / 6": the part done in full weight, the total after it in small type.
  const ofTotal = (node, value, max) => node.replaceChildren(
    ...(started ? [value, ...(max ? [h('small', {}, ` / ${max}`)] : [])] : ['—']));
  ofTotal(ui.stEpoch, String(n), S.epochs);
  ofTotal(ui.stStep, int(step), S.total && int(S.total));
  [...ui.epochMarks.children].forEach((mark, i) => mark.classList.toggle('current', started && i === n - 1));
}

/* ---------- UCF loss parts ---------- */

const branchName = (key) => BRANCHES.find((b) => b.key === key)?.name ?? key;

function isUcf() {
  const model = S.model ?? S.run?.model;
  return model ? model.toLowerCase() === 'ucf' : /^ucf[_-]/i.test(S.run?.id ?? '');
}

/** The forge exists only for UCF runs, and is built the first time one is shown. */
function syncModelViews() {
  const ucf = isUcf();
  ui.forgeSec.hidden = !ucf;
  if (!ucf || S.forgeP) return;
  S.forgeP = createForge(ui.forgeHost).then((forge) => {
    S.forge = forge;
    if (!forge) {
      ui.forgeSec.classList.add('no-gl');
      return null;
    }
    forge.setShares(S.shares);
    forge.setFlowing(isFlowing());
    return forge;
  });
}

/**
 * Splits overall loss into its weighted parts for this batch. The 3D and the list show
 * the same numbers; the tubes ease between records instead of jumping.
 */
function updateShares(ev) {
  const loss = ev.loss || {};
  const parts = BRANCHES.map((b) => (loss[b.key] == null ? null : loss[b.key] * b.w));
  if (loss.overall == null || parts.includes(null)) return;
  const sum = parts.reduce((a, v) => a + v, 0);
  const ok = Math.abs(sum - loss.overall) <= 1e-3 * Math.max(1, Math.abs(loss.overall));
  S.forgeView = { step: ev.step, loss, parts, sum, ok };
  S.firstLoss ??= { ...loss };
  S.shares = ok && sum > 0 ? Object.fromEntries(BRANCHES.map((b, i) => [b.key, parts[i] / sum])) : null;
  S.forge?.setShares(S.shares);
}

function fillForge() {
  if (!ui.forgeSum) return;
  const f = S.forgeView;
  BRANCHES.forEach((b, i) => {
    const row = ui.forgeRows.get(b.key);
    const share = f?.ok && f.sum > 0 ? f.parts[i] / f.sum : null;
    row.pct.textContent = share == null ? '—' : pct(share);
    row.bar.style.transform = `scaleX(${share ?? 0})`;
    row.val.textContent = f ? `${num(f.loss[b.key])} × ${String(b.w).replace('.', ',')} = ${num(f.parts[i])}` : '—';
  });
  ui.forgeSum.textContent = !f ? t('forge.wait')
    : f.ok ? t('forge.sum', { sum: num(f.sum), step: int(f.step) })
      : t('forge.mismatch', { sum: num(f.sum), overall: num(f.loss.overall) });
  ui.forgeNews.replaceChildren(...forgeNews().map((line) => h('li', {}, line)));
}

/** A few plain sentences about what the numbers did, written from the data itself. */
function forgeNews() {
  const f = S.forgeView;
  if (!f) return [t('forge.wait')];
  const lines = [];
  if (f.ok && f.sum > 0) {
    const top = f.parts.indexOf(Math.max(...f.parts));
    lines.push(t('news.top', { name: BRANCHES[top].name, pct: pct(f.parts[top] / f.sum) }));
  }
  const trend = (name, from, to) => {
    if (from == null || to == null) return;
    lines.push(t(to <= from ? 'news.down' : 'news.up', { name, from: num(from), to: num(to) }));
  };
  trend(t('news.total'), S.firstLoss?.overall, S.ema.loss);
  trend(branchName('common'), S.firstLoss?.common, S.ema['loss.common']);
  return lines;
}

let legendQueued = false;
function scheduleLegends() {
  if (legendQueued) return;
  legendQueued = true;
  requestAnimationFrame(() => {
    legendQueued = false;
    fillLegend(ui.lossLegend, lossChart);
    fillLegend(ui.metricLegend, metricChart);
    fillForge();
  });
}

function fillLegend(host, chart) {
  host.replaceChildren(...[...chart.series.values()].map((s) => h('span', {},
    h('i', { style: `background:${s.color}` }), s.label, h('b', {}, s.points.length ? dec(s.points.at(-1).y, 3) : '—'))));
}

/* ---------- evaluation ---------- */

function onTest(ev) {
  S.lastTs = ev.ts ?? S.lastTs;
  addEval(ev);
  if (ev.dataset !== 'avg') S.forge?.pulse();
}

function addEval(ev) {
  S.evals.push(ev);
  addTick(ev);
  const scored = S.evals.filter((e) => e.dataset !== 'avg' && e.auc != null);
  if (ev.dataset !== 'avg' && ev.auc != null) {
    metricChart.setMarkers(scored.map((e) => ({ x: e.step, y: e.auc, label: `${e.dataset}: AUC ${num(e.auc)}` })));
  }
  const shown = [...S.evals].reverse().find((e) => e.dataset !== 'avg') || ev;
  const best = scored.reduce((a, e) => (!a || e.auc > a.auc ? e : a), null);
  ui.evalBody.replaceChildren(
    h('div', { class: 'big' }, `AUC ${num(shown.auc)}`),
    h('div', {}, `${t('metric.acc')} ${pct(shown.acc)}`),
    h('div', { class: 'muted' }, `${shown.dataset}, ${t('eval.at', { step: int(shown.step) })}`),
    ...(best ? [h('div', { class: 'eval-best' }, t('eval.best', { auc: num(best.auc), step: int(best.step) }))] : []));
}

/* ---------- timeline ---------- */

function previewSeek(step) {
  ui.fill.style.transform = `scaleX(${Math.min(1, step / (S.total || Math.max(step, 1)))})`;
}

async function getMetrics() {
  S.metrics ??= await api(`/api/runs/${encodeURIComponent(S.run.id)}/metrics?max_points=4000`);
  return S.metrics;
}

/** Loads everything before `step` at once, then replays from there. */
async function seek(step) {
  closeStream();
  resetData();
  try {
    const m = await getMetrics();
    m.train.filter((p) => p.step < step).forEach(addTrain);
    m.test.filter((p) => p.step < step).forEach(addEval);
    const last = m.train.filter((p) => p.step < step).at(-1);
    if (last) showProgress(last);
  } catch (err) {
    ui.live.textContent = t('error.load', { msg: err.message });
  }
  connect(step);
}

/** A finished run opens on its final state; a live one is followed from the start. */
function start() {
  if (S.mode === 'replay') return seek(END_STEP);
  resetData();
  return connect(0);
}

function switchRun(id) {
  closeStream();
  S.run = S.runs.find((r) => r.id === id);
  S.metrics = null;
  S.model = null;
  S.startTs = null;
  syncModelViews();
  setQuery({ run: id, mode: null });
  S.mode = defaultMode(S.run);
  S.speed = S.run.synthetic ? 1 : 10;
  ui.runSel.value = id;
  paintLead();
  document.title = `${S.run.id} | DeepfakeBench`;
  start();
}

/* ---------- start ---------- */

async function init() {
  let runs;
  try {
    runs = await api('/api/runs');
  } catch (err) {
    main.replaceChildren(h('p', { class: 'empty' }, t('error.load', { msg: err.message })));
    return;
  }
  if (!runs.length) return emptyState(main);
  S.runs = runs;
  buildUI(runs);
  const q = query();
  const run = pickRun(runs, q.get('run'));
  S.run = run;
  syncModelViews();
  S.mode = q.get('mode') === 'live' || q.get('mode') === 'replay' ? q.get('mode') : defaultMode(run);
  S.speed = run.synthetic ? 1 : 10;
  ui.runSel.value = run.id;
  document.title = `${run.id} | DeepfakeBench`;
  syncControls();
  start();
}

init();

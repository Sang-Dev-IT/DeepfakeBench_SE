// Demo page: score an image live through the sidecar, or show stored test results.
//
// Motion: `data-state` on the scan bed drives everything in CSS (idle -> scanning -> done | error).
// While scanning, the picture lies down as an isometric plate on a grid floor and a scan line
// crosses it; when the answer arrives the plate stands up again and the result plays as one
// sequence (verdict word, needle and count-up, heatmap, region boxes). Timings live in the
// --dx-* tokens in app.css; JS only switches states and starts the count-up.
import { api, h, t, mountHeader, tween, num, pct, int, sampleBanner, reducedMotion, modelName } from './common.js';
import { describePosition } from './regions.js';
import { createOverlay } from './overlay.js';
import { chooseRow } from './logic.js';
import { createStressPanel } from './stress.js';

const MAX_BYTES = 5 * 1024 * 1024;
const TYPES = ['image/jpeg', 'image/png', 'image/webp'];
// Long enough for the plate to lie down (--dx-scan-delay) and the scan line to cross it once (--dx-scan).
const SCAN_MS = reducedMotion ? 0 : 1300;
// Keep in step with app.css: --dx-t-num (count-up start), card stagger, and the end of the sequence.
const NUM_DELAY = reducedMotion ? 0 : 120;
const CARD_STEP = reducedMotion ? 0 : 60;
const COUNT_MS = 700;
const SETTLE_MS = reducedMotion ? 0 : 1100;

mountHeader('demo');
const main = document.getElementById('main');
const enc = encodeURIComponent;
const ui = {};
let models = []; // loaded in the sidecar: [{name, run}]
let rows = []; // evaluation results, to say how good each loaded model tested
let objectUrl = null;
let ticket = 0; // bumped by every new image; stale async work compares and gives up
let clock = 0;

/* ---------- scan bed state ---------- */

function setState(state) {
  ui.bed.dataset.state = state;
  delete ui.bed.dataset.settled;
}

function startClock() {
  cancelAnimationFrame(clock);
  const start = performance.now();
  const frame = (now) => {
    ui.counter.textContent = t('demo.elapsed', { ms: int(now - start) });
    clock = requestAnimationFrame(frame);
  };
  clock = requestAnimationFrame(frame);
}

const stopClock = () => cancelAnimationFrame(clock);

/** Start the result sequence once the new nodes are in the page; mark it finished afterwards. */
function reveal(mine) {
  // Two frames so the transitions start from the hidden state instead of jumping to the end.
  requestAnimationFrame(() => requestAnimationFrame(() => {
    if (mine === ticket) { ui.side.dataset.reveal = ''; ui.bed.dataset.reveal = ''; }
  }));
  // After the sequence, toggling layers or hovering a region reacts at once, without the reveal delays.
  setTimeout(() => { if (mine === ticket) ui.bed.dataset.settled = ''; }, SETTLE_MS);
}

function clearResults() {
  delete ui.side.dataset.reveal;
  delete ui.bed.dataset.reveal;
  tagImage(null);
  ui.verdicts.replaceChildren();
  ui.stress.hide();
  ui.overlayCtl.clear();
  ui.evidence.replaceChildren();
  ui.toggles.hidden = true;
}

/* ---------- where the model looked ---------- */

function showEvidence(result) {
  const regions = ui.overlayCtl.show(result);
  if (!regions) return;
  ui.toggles.hidden = false;
  const boxes = [...ui.overlayCtl.el.querySelectorAll('.region')];
  // Pointing at a line of the list picks out its box on the picture.
  const highlight = (n) => {
    ui.overlayCtl.el.classList.toggle('has-hot', n >= 0);
    boxes.forEach((box, i) => box.classList.toggle('is-hot', i === n));
  };
  ui.evidence.replaceChildren(
    h('h3', {}, t(`demo.evidence.${result.label}`, { model: modelName(result.model) })),
    regions.length
      ? h('ol', { class: 'dx-regions' }, regions.map((r, i) => h('li', {
        style: `--i:${i}`, onmouseenter: () => highlight(i), onmouseleave: () => highlight(-1),
      },
      h('span', { class: `dx-num ${result.label}`, 'aria-hidden': 'true' }, String(i + 1)),
      h('span', { class: 'visually-hidden' }, `${t('demo.region', { n: i + 1 })}: `),
      t('demo.regionAt', { where: t(`pos.${describePosition(r)}`), pct: pct(r.share, 0) }))))
      : h('p', { class: 'muted' }, t('demo.noRegions')),
    h('p', { class: 'legend-line' },
      h('span', { class: 'dx-key' }, h('i', { class: 'swatch fake' }), t('demo.legend.fake')),
      h('span', { class: 'dx-key' }, h('i', { class: 'swatch real' }), t('demo.legend.real'))),
    h('p', { class: 'note' }, t('demo.caveat')));
}

/* ---------- the verdict ---------- */
// One answer for all loaded models: a headline (the shared verdict, or "no agreement"), then one
// row per model on a shared 0-100% axis so the models compare at a glance, then small print.
// Numbers count up from the 50% boundary; screen readers get the final text instead.

const kindOf = (p) => (p > 0.5 ? 'fake' : 'real');

function countUp(node, to, k, mine) {
  node._v = 0.5;
  node.textContent = pct(0.5);
  setTimeout(() => { if (mine === ticket) tween(node, to, (v) => pct(v), COUNT_MS); }, NUM_DELAY + k * CARD_STEP);
  return node;
}

/** Model, test AUC and how the number was made, as one short line; the run id sits in its tooltip. */
function modelMeta(e) {
  const row = rows.find((r) => r.run_id === e.run && r.dataset !== 'avg');
  const parts = [e.name];
  if (row) parts.push(t('demo.testAuc', { auc: num(row.auc), dataset: row.dataset }));
  parts.push(e.how);
  return h('li', { title: `run ${e.run}` }, parts.join(', '));
}

/** Right or wrong against the true label, as a pill with words: a status never rests on colour. */
const hitMark = (right) => (right == null ? null
  : h('span', { class: `dx-hit ${right ? 'right' : 'wrong'}` }, t(right ? 'demo.hit.right' : 'demo.hit.wrong')));

function modelRow(e, k, mine) {
  const kind = kindOf(e.prob);
  const verdict = t(`demo.verdict.${kind}`);
  return h('li', { class: `dx-row ${kind}`, style: `--k:${k};--p:${e.prob}` },
    h('span', { class: 'visually-hidden' }, t('demo.rowSay', { model: e.name, verdict, pct: pct(e.prob) })),
    h('span', { class: 'dx-name', 'aria-hidden': 'true' }, e.name),
    h('div', { class: 'dx-track', 'aria-hidden': 'true' },
      h('i', { class: 'dx-mid' }), h('div', { class: 'dx-run' }, h('i', { class: 'dx-dot' }))),
    h('b', { class: 'dx-verdict', 'aria-hidden': 'true' }, verdict),
    countUp(h('span', { class: 'dx-val', 'aria-hidden': 'true' }), e.prob, k, mine),
    h('span', { class: `dx-mark${e.right == null ? '' : e.right ? ' right' : ' wrong'}` },
      e.right == null ? '' : t(e.right ? 'demo.mark.right' : 'demo.mark.wrong')));
}

/**
 * The true label from the test set, on a ribbon across the top right corner of the picture.
 * `truth`: 1 fake, 0 real, null when unknown (an uploaded picture): then there is no ribbon.
 */
function tagImage(truth) {
  const kind = truth == null ? '' : truth === 1 ? 'fake' : 'real';
  ui.ribbon.className = `dx-ribbon ${kind}`;
  ui.ribbon.textContent = kind ? t(`demo.verdict.${kind}`) : '';
}

/**
 * entries: [{name, run, prob, how, right}] in model order, the first one leads.
 * truth: the sample's label (0 real, 1 fake) when known. extra: a node placed under the small print.
 */
function verdictPanel(entries, mine, truth = null, extra = null) {
  const kinds = entries.map((e) => kindOf(e.prob));
  const agree = kinds.every((k) => k === kinds[0]);
  const lead = entries[0];
  const word = t(`demo.verdict.${kinds[0]}`);
  const one = entries.length === 1;
  const truthSay = truth == null ? '' : t('demo.truth', { label: t(truth === 1 ? 'sample.fake' : 'sample.real') });
  const head = agree
    ? h('div', { class: 'dx-head' },
      h('p', { class: 'visually-hidden' },
        `${t('demo.rowSay', { model: lead.name, verdict: word, pct: pct(lead.prob) })} ${one ? truthSay : ''}`),
      h('div', { class: `dx-word ${kinds[0]}`, 'aria-hidden': 'true' }, word),
      h('p', { class: 'dx-prob', 'aria-hidden': 'true' },
        countUp(h('b'), lead.prob, 0, mine),
        h('span', {}, one ? t('demo.heroOne') : t('demo.heroBy', { model: lead.name }))),
      one ? hitMark(lead.right) : null)
    : h('div', { class: 'dx-head' }, h('div', { class: 'dx-word split' }, t('demo.disagree')));
  tagImage(truth);
  // One model: the headline already says everything the chart would, and the ribbon shows the truth.
  if (one) {
    // The same 0-100% track as the multi-model chart, without the name and number the headline holds.
    const gauge = h('div', { class: `dx-gauge ${kinds[0]}`, style: `--k:0;--p:${lead.prob}`, 'aria-hidden': 'true' },
      h('div', { class: 'dx-track' }, h('i', { class: 'dx-mid' }), h('div', { class: 'dx-run' }, h('i', { class: 'dx-dot' }))),
      h('div', { class: 'dx-axis-labels' },
        h('span', {}, t('demo.verdict.real')), h('span', {}, '50%'), h('span', {}, t('demo.verdict.fake'))));
    return [head, gauge, h('ul', { class: 'dx-meta' }, modelMeta(lead)), extra].filter(Boolean);
  }
  const notes = [t(agree ? 'demo.agree' : 'demo.disagreeBody', { n: entries.length })];
  if (truth != null) notes.push(truthSay);
  return [
    head,
    h('p', { class: 'dx-summary' }, notes.join(' ')),
    h('div', { class: 'dx-chart' },
      h('div', { class: 'dx-axis', 'aria-hidden': 'true' },
        h('span'),
        h('div', { class: 'dx-axis-labels' },
          h('span', {}, t('demo.verdict.real')), h('span', {}, '50%'), h('span', {}, t('demo.verdict.fake')))),
      h('ol', { class: 'dx-rows' }, entries.map((e, k) => modelRow(e, k, mine)))),
    h('ul', { class: 'dx-meta' }, entries.map(modelMeta)),
    extra,
  ].filter(Boolean);
}

function showImage(src) {
  ui.preview.src = src;
  ui.preview.hidden = false;
  ui.hint.hidden = true;
}

function say(message, isError = false) {
  ui.message.textContent = message;
  ui.message.classList.toggle('error', isError);
}

function markThumb(button) {
  for (const b of ui.thumbs) b.setAttribute('aria-pressed', String(b === button));
}

/* ---------- scoring ---------- */

async function infer(model, blob, name = 'upload') {
  const form = new FormData();
  form.append('model', model);
  form.append('file', blob, name);
  const res = await fetch('/api/infer', { method: 'POST', body: form });
  const body = await res.json().catch(() => ({}));
  if (res.status === 503) { await refreshSidecar(); throw new Error(t('demo.down.title')); }
  if (!res.ok) throw new Error(body.error || `HTTP ${res.status}`);
  return body;
}

async function scoreLive(blob, sample = null) {
  const mine = ++ticket;
  clearResults();
  setState('scanning');
  startClock();
  say(t('demo.analyzing'));
  const started = performance.now();
  const results = [];
  try {
    for (const model of models) results.push(await infer(model.name, blob));
    await new Promise((r) => setTimeout(r, Math.max(0, SCAN_MS - (performance.now() - started))));
  } catch (err) {
    if (mine === ticket) { stopClock(); setState('error'); say(err.message, true); }
    return;
  }
  if (mine !== ticket) return;
  stopClock();
  setState('done');
  say('');
  const truth = sample ? sample.label : null;
  ui.verdicts.replaceChildren(...verdictPanel(results.map((r) => ({
    name: modelName(r.model),
    run: r.run,
    prob: r.prob_fake,
    how: t('demo.liveMeta', { s: num(r.latency_ms / 1000, 1), device: String(r.device).toUpperCase() }),
    right: truth == null ? null : (r.label === 'fake') === (truth === 1),
  })), mine, truth));
  const lead = results.find((r) => r.evidence);
  if (lead) showEvidence(lead);
  if (results.length) ui.stress.attach(blob, results[0].label, modelName(results[0].model));
  reveal(mine);
}

async function pickSample(sample, row, button) {
  markThumb(button);
  const model = row.model ?? 'model';
  if (!models.length || !sample.image_url) return showStored(sample, row.run_id, model);
  showImage(sample.image_url);
  try {
    scoreLive(await (await fetch(sample.image_url)).blob(), sample);
  } catch {
    showStored(sample, row.run_id, model);
  }
}

function useFile(file) {
  if (!file) return;
  if (!TYPES.includes(file.type) || file.size > MAX_BYTES) return say(t('demo.badType'), true);
  if (!models.length) return say(t('demo.down.title'), true);
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = URL.createObjectURL(file);
  markThumb(null);
  showImage(objectUrl);
  scoreLive(file);
}

function showStored(sample, runId, model) {
  const mine = ++ticket;
  stopClock();
  clearResults();
  setState('done');
  say('');
  if (sample.image_url) showImage(sample.image_url);
  const again = h('button', {
    class: 'btn primary', type: 'button', disabled: !models.length || !sample.image_url,
    onclick: async () => scoreLive(await (await fetch(sample.image_url)).blob(), sample),
  }, t('demo.runLive'));
  ui.verdicts.replaceChildren(...verdictPanel(
    [{ name: modelName(model), run: runId, prob: sample.prob, how: t('demo.storedMeta'), right: sample.correct }],
    mine, sample.label, h('div', { class: 'dx-again' }, again)));
  reveal(mine);
}

/* ---------- page ---------- */

async function loadGallery() {
  const row = chooseRow(rows, models.map((m) => m.run));
  if (!row) return;
  let data;
  try {
    data = await api(`/api/runs/${enc(row.run_id)}/samples/${enc(row.dataset)}`);
  } catch {
    return;
  }
  // Mix real and fake, right and wrong, so the gallery is not a highlight reel.
  const groups = [0, 1].flatMap((label) => [true, false].map((ok) =>
    data.samples.filter((s) => s.label === label && s.correct === ok && s.image_url).slice(0, 4)));
  const picked = [];
  for (let i = 0; i < 4; i += 1) for (const g of groups) if (g[i]) picked.push(g[i]);
  if (!picked.length) return;
  ui.thumbs = picked.map((s) => {
    const button = h('button', {
      type: 'button', class: 'dx-thumb', 'aria-pressed': 'false', onclick: () => pickSample(s, row, button),
    }, h('img', { src: s.image_url, alt: t(s.label === 1 ? 'sample.fake' : 'sample.real'), loading: 'lazy' }));
    return button;
  });
  ui.gallery.replaceChildren(h('h2', {}, t('demo.gallery', { dataset: row.dataset })), h('div', { class: 'dx-thumbs' }, ui.thumbs));
  if (row.synthetic) ui.gallery.prepend(sampleBanner());
}

async function refreshSidecar() {
  let sidecar = { up: false };
  try {
    sidecar = (await api('/api/health')).sidecar;
  } catch { /* treated as down */ }
  models = sidecar.up ? sidecar.models : [];
  ui.pick.disabled = !models.length;
  ui.bed.toggleAttribute('data-off', !models.length);
  ui.notice.replaceChildren();
  if (!models.length) {
    ui.notice.append(h('section', { class: 'banner-sample' },
      h('strong', {}, t('demo.down.title')), ' ', t('demo.down.body'), ' ',
      h('code', {}, t('demo.cmd')), ' ',
      h('button', { class: 'btn', type: 'button', onclick: () => refreshSidecar().then(loadGallery) }, t('demo.retry'))));
  }
}

function layerToggle(label, flag) {
  const button = h('button', {
    class: 'chip', type: 'button', 'aria-pressed': 'true',
    onclick: () => {
      const on = button.getAttribute('aria-pressed') !== 'true';
      ui.overlayCtl.set(flag, on);
      button.setAttribute('aria-pressed', String(on));
    },
  }, label);
  return button;
}

async function init() {
  ui.thumbs = [];
  ui.notice = h('div');
  ui.preview = h('img', { alt: '', hidden: true });
  ui.hint = h('div', { class: 'dx-hint' }, h('p', { class: 'dx-hint-title' }, t('demo.drop')), h('p', { class: 'muted' }, t('demo.dropTypes')));
  ui.overlayCtl = createOverlay(ui.preview);
  ui.counter = h('span', { class: 'dx-pill dx-counter', 'aria-hidden': 'true' });
  // The ribbon repeats the true label given in the panel, so screen readers hear it once, from the panel.
  ui.ribbon = h('div', { class: 'dx-ribbon', 'aria-hidden': 'true' });
  ui.bed = h('div', { class: 'dx-bed', 'data-state': 'idle' },
    h('div', { class: 'dx-floor', 'aria-hidden': 'true' }),
    h('div', { class: 'dx-plate' },
      h('div', { class: 'dx-face' }, ui.hint, ui.preview, ui.overlayCtl.el, ui.ribbon, h('div', { class: 'dx-scan', 'aria-hidden': 'true' }))),
    h('span', { class: 'dx-pill dx-status', 'aria-hidden': 'true' }, h('i'), t('demo.scanning')),
    ui.counter,
    h('span', { class: 'dx-pill dx-drop', 'aria-hidden': 'true' }, t('demo.dropNow')));

  ui.toggles = h('div', { class: 'filters dx-layers', hidden: true, role: 'group', 'aria-label': t('demo.layers') },
    layerToggle(t('demo.heat'), 'heat'), layerToggle(t('demo.boxes'), 'boxes'));
  const input = h('input', { type: 'file', accept: TYPES.join(','), class: 'visually-hidden', tabindex: -1,
    onchange: () => { useFile(input.files[0]); input.value = ''; } });
  ui.pick = h('button', { class: 'btn primary', type: 'button', onclick: () => input.click() }, t('demo.pick'));

  ui.message = h('p', { class: 'dx-message', role: 'status' }, t('demo.empty'));
  ui.verdicts = h('div', { class: 'dx-verdicts', 'aria-live': 'polite' });
  ui.evidence = h('section', { class: 'evidence dx-evidence', 'aria-live': 'polite' });
  ui.stress = createStressPanel({ infer: (blob) => infer(models[0]?.name ?? 'xception', blob, 'stress') });
  ui.side = h('section', { class: 'dx-side' }, ui.message, ui.verdicts, ui.evidence, ui.stress.el);
  ui.gallery = h('section', { class: 'section dx-gallery' });

  for (const type of ['dragenter', 'dragover']) {
    ui.bed.addEventListener(type, (e) => { e.preventDefault(); ui.bed.dataset.over = ''; });
  }
  for (const type of ['dragleave', 'drop']) {
    ui.bed.addEventListener(type, (e) => { e.preventDefault(); delete ui.bed.dataset.over; });
  }
  ui.bed.addEventListener('drop', (e) => useFile(e.dataTransfer.files[0]));

  main.replaceChildren(
    ui.notice,
    h('div', { class: 'dx-grid' },
      h('section', { class: 'dx-stage' },
        ui.bed,
        h('div', { class: 'dx-tools' }, ui.pick, input, ui.toggles),
        h('p', { class: 'muted dx-face-note' }, t('demo.faceNote'))),
      ui.side),
    ui.gallery);

  await refreshSidecar();
  try {
    rows = await api('/api/results/compare');
  } catch (err) {
    say(t('error.load', { msg: err.message }), true);
  }
  await loadGallery();
}

init();

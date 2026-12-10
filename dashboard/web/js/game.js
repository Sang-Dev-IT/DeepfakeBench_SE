// Game page: guess real or fake first, then see what the machine said and where it looked.
import { api, h, t, mountHeader, tween, int, pct, num, sampleBanner } from './common.js';
import { createOverlay } from './overlay.js';
import { describePosition, findRegions } from './regions.js';
import { chooseRow, pickRounds, scoreRounds } from './logic.js';

const ROUNDS = 10;

mountHeader('game', { n: ROUNDS });
const main = document.getElementById('main');
const enc = encodeURIComponent;
const S = { pool: [], row: null, model: 'xception', live: false, test: null, rounds: [], machine: [], log: [], i: 0, busy: false };
let ui = {};

const wordOf = (label) => t(label === 1 || label === 'fake' ? 'sample.fake' : 'sample.real');

/* ---------- loading ---------- */

async function load() {
  let rows;
  let health;
  try {
    [rows, health] = await Promise.all([api('/api/results/compare'), api('/api/health')]);
  } catch (err) {
    return say(t('error.load', { msg: err.message }));
  }
  const models = health.sidecar?.up ? health.sidecar.models : [];
  S.live = models.length > 0;
  S.model = models[0]?.name ?? 'xception';
  S.row = chooseRow(rows, models.map((m) => m.run));
  if (!S.row) return say(t('results.none'));
  try {
    const [samples, results] = await Promise.all([
      api(`/api/runs/${enc(S.row.run_id)}/samples/${enc(S.row.dataset)}`),
      api(`/api/runs/${enc(S.row.run_id)}/results`),
    ]);
    S.pool = samples.samples;
    const test = results.datasets[S.row.dataset];
    const best = test.best ?? test.latest;
    const c = best.confusion;
    S.test = { acc: best.acc, count: c ? c.tn + c.fp + c.fn + c.tp : null };
  } catch {
    return say(t('sample.none'));
  }
  if (pickRounds(S.pool, ROUNDS).length < 2) return say(t('sample.none'));
  intro();
}

function say(message) {
  main.replaceChildren(h('p', { class: 'empty' }, message));
}

/* ---------- the machine's answer ---------- */

async function machineAnswer(sample) {
  const stored = { label: sample.prob > 0.5 ? 'fake' : 'real', prob_fake: sample.prob, source: 'stored' };
  if (!S.live) return stored;
  try {
    const blob = await (await fetch(sample.image_url)).blob();
    const form = new FormData();
    form.append('model', S.model);
    form.append('file', blob, 'round');
    const res = await fetch('/api/infer', { method: 'POST', body: form });
    return res.ok ? { ...(await res.json()), source: 'live' } : stored;
  } catch {
    return stored;
  }
}

function prefetch(i) {
  if (i < S.rounds.length && !S.machine[i]) S.machine[i] = machineAnswer(S.rounds[i]);
}

/* ---------- screens ---------- */

function intro() {
  ui = {};
  main.replaceChildren(h('section', { class: 'game-intro' },
    ...(S.row.synthetic ? [sampleBanner()] : []),
    h('ul', { class: 'how' }, ['game.how1', 'game.how2', 'game.how3'].map((k) => h('li', {}, t(k)))),
    S.live ? null : h('p', { class: 'banner-sample' }, t('game.noLive')),
    h('button', { class: 'btn primary big', type: 'button', onclick: start }, t('game.start'))));
}

function start() {
  S.rounds = pickRounds(S.pool, ROUNDS);
  S.machine = [];
  S.log = [];
  S.i = 0;
  prefetch(0);
  prefetch(1);
  round();
}

function round() {
  const sample = S.rounds[S.i];
  prefetch(S.i + 1);
  S.busy = false;

  const preview = h('img', { alt: t('game.imageAlt', { n: S.i + 1 }), src: sample.image_url });
  const overlay = createOverlay(preview);
  const stage = h('div', { class: 'viewer solid' }, preview, overlay.el, h('div', { class: 'scanline', 'aria-hidden': 'true' }));
  const buttons = ['real', 'fake'].map((guess) => h('button', {
    class: `btn big guess ${guess}`, type: 'button', onclick: () => answer(guess),
  }, t(`sample.${guess}`).replace(/^./, (c) => c.toUpperCase()), h('kbd', {}, guess === 'real' ? 'R' : 'F')));
  const reveal = h('div', { class: 'reveal', 'aria-live': 'polite' });
  const you = h('b', {}, '0');
  const machine = h('b', {}, '0');
  you._v = 0; machine._v = 0;
  const score = scoreRounds(S.log);

  main.replaceChildren(h('div', { class: 'game-grid' },
    h('section', {}, stage),
    h('section', { class: 'game-side' },
      h('div', { class: 'progress' },
        h('span', {}, t('game.round', { n: S.i + 1, total: S.rounds.length })),
        h('span', { class: 'tally' }, t('game.you'), ' ', you, ' · ', t('game.machine'), ' ', machine)),
      h('h2', {}, t('game.question')),
      h('div', { class: 'guess-row' }, buttons),
      reveal)));
  tween(you, score.you, int, 300);
  tween(machine, score.machine, int, 300);
  ui = { stage, overlay, buttons, reveal, preview };
}

async function answer(guess) {
  if (S.busy) return;
  S.busy = true;
  const i = S.i;
  const sample = S.rounds[i];
  ui.buttons.forEach((b) => { b.disabled = true; });
  ui.buttons.find((b) => b.classList.contains(guess)).classList.add('chosen');
  ui.stage.classList.add('scanning');
  ui.reveal.replaceChildren(h('p', { class: 'muted' }, t('game.looking')));
  const machine = await S.machine[i];
  if (i !== S.i) return; // restarted while waiting
  ui.stage.classList.remove('scanning');
  S.log[i] = { label: sample.label, you: guess, machine: machine.label };

  const truth = sample.label === 1 ? 'fake' : 'real';
  const verdict = (who, label, extra = '') => {
    const right = label === truth;
    return h('div', { class: `verdict-row ${right ? 'right' : 'wrong'}` },
      h('span', { class: 'who' }, who),
      h('b', {}, wordOf(label)), extra,
      h('span', { class: 'mark' }, t(right ? 'game.right' : 'game.wrong')));
  };
  const regions = ui.overlay.show(machine) ?? [];
  const where = regions[0] && t('game.looked', { where: t(`pos.${describePosition(regions[0])}`) });
  const last = i === S.rounds.length - 1;
  const next = h('button', { class: 'btn primary', type: 'button', onclick: () => { S.i += 1; round(); } },
    t('game.next'));
  const finish = h('button', { class: 'btn primary', type: 'button', onclick: summary }, t('game.finish'));
  ui.reveal.replaceChildren(...[
    h('div', { class: `answer ${truth}` }, t('game.answer', { label: wordOf(truth) })),
    verdict(t('game.you'), guess),
    verdict(t('game.machine'), machine.label, h('span', { class: 'muted' }, ` ${pct(machine.prob_fake, 0)} ${t('game.pFake')}`)),
    where ? h('p', { class: 'muted' }, where) : null,
    machine.source === 'stored' ? h('p', { class: 'muted' }, t('game.stored')) : null,
    last ? finish : next].filter(Boolean));
  (last ? finish : next).focus();
  const score = scoreRounds(S.log);
  const tally = main.querySelectorAll('.tally b');
  tween(tally[0], score.you, int, 400);
  tween(tally[1], score.machine, int, 400);
}

function summary() {
  ui = {}; // the R / F keys do nothing outside a round
  const score = scoreRounds(S.log);
  const outcome = score.you > score.machine ? 'win' : score.you < score.machine ? 'lose' : 'draw';
  const youNum = h('span', { class: 'big-num' }, '0');
  const machineNum = h('span', { class: 'big-num' }, '0');
  youNum._v = 0; machineNum._v = 0;
  main.replaceChildren(h('section', { class: 'game-summary' },
    h('h2', {}, t(`game.${outcome}`)),
    h('div', { class: 'duel' },
      h('div', {}, h('div', { class: 'label' }, t('game.you')), h('div', {}, youNum, ` / ${score.total}`)),
      h('div', {}, h('div', { class: 'label' }, t('game.machine')), h('div', {}, machineNum, ` / ${score.total}`))),
    h('p', {}, t('game.breakdown', { both: score.both, you: score.onlyYou, machine: score.onlyMachine })),
    S.test?.count ? h('p', { class: 'muted' }, t('game.testNote', { acc: pct(S.test.acc, 1), n: S.test.count })) : null,
    h('p', { class: 'muted' }, t('game.pickNote')),
    h('div', { class: 'result-thumbs' }, S.rounds.map((sample, i) => {
      const log = S.log[i];
      const truth = sample.label === 1 ? 'fake' : 'real';
      return h('figure', {},
        h('img', { src: sample.image_url, alt: wordOf(truth), loading: 'lazy' }),
        h('figcaption', {},
          h('span', { class: log.you === truth ? 'right' : 'wrong' }, `${t('game.you')}: ${t(log.you === truth ? 'game.right' : 'game.wrong')}`),
          h('span', { class: log.machine === truth ? 'right' : 'wrong' }, `${t('game.machine')}: ${t(log.machine === truth ? 'game.right' : 'game.wrong')}`)));
    })),
    h('button', { class: 'btn primary big', type: 'button', onclick: start }, t('game.again'))));
  tween(youNum, score.you, int, 900);
  tween(machineNum, score.machine, int, 900);
}

document.addEventListener('keydown', (event) => {
  if (event.ctrlKey || event.metaKey || event.altKey || !ui.buttons || S.busy) return;
  const key = event.key.toLowerCase();
  if (key === 'r' || key === 'f') answer(key === 'r' ? 'real' : 'fake');
});

load();

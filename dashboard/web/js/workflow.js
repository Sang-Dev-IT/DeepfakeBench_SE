// Workflow page (UCF), four sections: whole process (four animated scenes, see story.js), one picture through five layers,
// how the model learns, the result. Pictures and the network's numbers come from
// tools/make_workflow_images.py (img/workflow/); faces and the test score come from the API.
import { api, mountHeader, reducedMotion, dec, int } from './common.js';
import { chooseRow } from './logic.js';
import { createStory } from './story.js';
import { createBanner } from './banner.js';
import { createArch } from './arch.js';

mountHeader('workflow');
// the page title sits on the banner (common.js puts it before <main>)
const bannerNode = document.querySelector('[data-banner]');
const pageHead = document.querySelector('.page-head');
if (pageHead) bannerNode.append(pageHead);
const banner = createBanner(bannerNode);
const enc = encodeURIComponent;
const STEP_MS = 6000;
const LOOP_MS = 2600;

const fill = (name, text) => document.querySelectorAll(`[data-live="${name}"]`).forEach((n) => { n.textContent = text; });
// floored, so a 99.96% answer is never shown as a certain 100%
const percent = (p) => `${dec(Math.floor(p * 1000) / 10, 1)}%`;
const signed = (v) => `${v < 0 ? '−' : ''}${dec(Math.abs(v), 2)}`;

/** Run `onChange(visible)` whenever `node` enters or leaves the screen. */
function whenVisible(node, threshold, onChange) {
  let seen = false;
  new IntersectionObserver(([entry]) => {
    if (entry.isIntersecting === seen) return;
    seen = entry.isIntersecting;
    onChange(seen);
  }, { threshold }).observe(node);
}

/* ---------- 1. whole process: four scenes that play in turn (story.js) ---------- */

const story = createStory(document.querySelector('[data-story]'));

/* ---------- architecture: the DeepfakeBench figure, drawn and animated by arch.js ---------- */

const archNode = document.querySelector('[data-arch]');
if (archNode) createArch(archNode);

/* ---------- 2. one picture through five layers ---------- */

const section = document.getElementById('one-image');
const buttons = [...section.querySelectorAll('.wf-layer')];
const panels = [...section.querySelectorAll('.wf-detail')];
const say = section.querySelector('.wf-say');
const rail = section.querySelector('.wf-rail');
const autoBtn = section.querySelector('[data-auto]');
let at = 0;
let auto = !reducedMotion;
let visible = false;
let timer = null;

function show(index) {
  at = (index + panels.length) % panels.length;
  panels.forEach((panel, i) => panel.classList.toggle('on', i === at));
  buttons.forEach((button, i) => {
    button.classList.toggle('done', i < at);
    if (i === at) button.setAttribute('aria-current', 'step');
    else button.removeAttribute('aria-current');
  });
  rail.style.setProperty('--at', at);
  rail.style.setProperty('--run', at / (panels.length - 1));
  say.textContent = panels[at].dataset.say;
}

function schedule() {
  clearInterval(timer);
  if (auto && visible) timer = setInterval(() => show(at + 1), STEP_MS);
  autoBtn.textContent = auto ? 'Tạm dừng' : 'Tự chạy';
  say.setAttribute('aria-live', auto ? 'off' : 'polite'); // do not read out an autoplay
}

/** A choice made by hand stops the autoplay. */
function choose(index) {
  auto = false;
  schedule();
  show(index);
}

buttons.forEach((button, i) => button.addEventListener('click', () => choose(i)));
section.querySelectorAll('[data-go]').forEach((button) => button.addEventListener('click', () => choose(at + Number(button.dataset.go))));
autoBtn.addEventListener('click', () => { auto = !auto; schedule(); });
section.addEventListener('keydown', (event) => {
  if (event.key === 'ArrowRight') choose(at + 1);
  else if (event.key === 'ArrowLeft') choose(at - 1);
});
whenVisible(section, 0.5, (now) => {
  visible = now;
  if (visible && auto) show(0); // arrive at the beginning of the story
  schedule();
});

show(0);
schedule();

/* ---------- 3. how it learns: the four steps light up in turn ---------- */

const loop = document.querySelector('.wf-loop');
const loopItems = [...loop.children];
let loopAt = 0;
let loopTimer = null;

function lightLoop() {
  loopItems.forEach((item, i) => item.classList.toggle('on', i === loopAt));
}

whenVisible(loop, 0.5, (now) => {
  clearInterval(loopTimer);
  if (!now || reducedMotion) return;
  loop.classList.add('cycling');
  lightLoop();
  loopTimer = setInterval(() => { loopAt = (loopAt + 1) % loopItems.length; lightLoop(); }, LOOP_MS);
});

/* ---------- 4. the result: the gauge fills when it comes into view ---------- */

const result = document.querySelector('.wf-result');
whenVisible(result, 0.4, (now) => { if (now) result.classList.add('seen'); });

/* ---------- numbers from the model and the run ---------- */

async function loadExample() {
  const info = await api('img/workflow/info.json');
  fill('prob', percent(info.prob_fake));
  story.setProb(info.prob_fake);
  ['r', 'g', 'b'].forEach((key, i) => fill(key, signed(info.pixel.rgb[i])));
  fill('score-real', signed(info.scores.real));
  fill('score-fake', signed(info.scores.fake));
  const pixel = section.querySelector('[data-pixel]');
  pixel.style.left = `${info.pixel.x * 100}%`;
  pixel.style.top = `${info.pixel.y * 100}%`;
  section.querySelector('[data-needle]').style.setProperty('--pf', info.prob_fake);
}

async function loadRun() {
  const rows = await api('/api/results/compare');
  const ucf = rows.filter((r) => r.model === 'ucf'); // this page tells UCF's story; any run if there is none
  const row = chooseRow(ucf.length ? ucf : rows, []);
  if (!row) return;
  const run = `/api/runs/${enc(row.run_id)}`;
  const [samples, results] = await Promise.all([api(`${run}/samples/${enc(row.dataset)}`), api(`${run}/results`)]);
  const faces = (label) => samples.samples.filter((s) => s.label === label && s.image_url).slice(0, 24).map((s) => s.image_url);
  story.setFaces({ real: faces(0), fake: faces(1) });
  banner.setFaces([...faces(0), ...faces(1)]);
  const test = results.datasets[row.dataset];
  const c = (test.best ?? test.latest).confusion;
  const total = c.tn + c.fp + c.fn + c.tp;
  const right = c.tn + c.tp;
  story.setScore(right, total);
  fill('right', int(right));
  fill('total', int(total));
  fill('tn', int(c.tn));
  fill('fp', int(c.fp));
  fill('fn', int(c.fn));
  fill('tp', int(c.tp));
  if (Number.isFinite(row.auc)) fill('auc', dec(row.auc, 3));
  result.querySelector('[data-gauge]').style.setProperty('--v', right / total);
}

// Each part stands on its own: a missing file or run leaves its "…" in place.
loadExample().catch(() => {});
loadRun().catch(() => {});

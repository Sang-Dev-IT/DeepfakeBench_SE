// Step-by-step page: pick an image and watch, in a large 3D scene, the five things UCF computes on
// the way to its answer. Every number shown comes from this image or from the model's code.
//
// Time: each step has a length; `clock` runs inside the current step and drives both the scene
// (steps3d.js renders it as a pure function of step and time) and the caption, whose lines appear
// at set moments. Autoplay moves to the next step at the end; steps 4-5 need the model's answer and
// the show waits for it. With reduced motion the scene shows each step's end state and only the
// caption lines arrive over time.
import { api, h, mountHeader, num, pct, dec, modelName, sampleBanner, reducedMotion } from './common.js';
import { chooseRow } from './logic.js';
import { createStage, LAYERS } from './steps3d.js';

const FEATURES = 512; // encoder_feat_dim in training/config/detector/ucf_140k.yaml
const HALF = FEATURES / 2; // block_spe / block_sha output, training/detectors/ucf_detector.py
const MEAN = 0.5; // mean and std in ucf_140k.yaml, applied by the sidecar's preprocess()
const STD = 0.5;
const PIXEL = { u: 0.38, v: 0.42 }; // the pixel the camera zooms on, as a share of width and height
const MAX_BYTES = 5 * 1024 * 1024;
const TYPES = ['image/jpeg', 'image/png', 'image/webp'];

const STEPS = [
  { id: 'prep', len: 7, needs: false, title: 'Chuẩn bị ảnh' },
  { id: 'read', len: 7.4, needs: false, title: 'Đọc dấu vết trên ảnh' },
  { id: 'split', len: 6.4, needs: false, title: 'Tách đặc trưng' },
  { id: 'score', len: 7.4, needs: true, title: 'Chấm từng ô' },
  { id: 'sum', len: 9, needs: true, title: 'Cộng điểm và kết luận' },
];

const S = {
  title: 'Các bước model chấm một ảnh',
  empty: 'Chọn một ảnh mẫu bên dưới hoặc tải ảnh lên để bắt đầu.',
  pick: 'Tải ảnh lên',
  badType: 'Chỉ nhận ảnh JPEG, PNG hoặc WebP, tối đa 5 MB.',
  gallery: 'Ảnh từ lượt test trên {dataset}',
  down: 'Model chưa chạy. Khởi động sidecar rồi tải lại trang.',
  failed: 'Không chấm được ảnh: {msg}',
  noGl: 'Trình duyệt không hiển thị được 3D. Phần chữ vẫn chạy theo từng bước.',
  wait: 'Đang chờ model chấm',
  drag: 'Kéo ngang để xoay',
  stepOf: 'Bước {n}/{total}',
  pause: 'Tạm dừng', play: 'Chạy tiếp', again: 'Xem lại',
  controls: 'Điều khiển trình chiếu', timeline: 'Các bước',
  verdict: { fake: 'Giả', real: 'Thật' },
  hit: { right: 'Đoán đúng', wrong: 'Đoán sai' },
  label: { fake: 'giả', real: 'thật' },
  truth: 'Nhãn thật: {label}',
  meta: '{model}, {s} giây trên {device}',
  probLine: '{pct} khả năng là ảnh giả',
};

const fill = (text, vars = {}) => text.replace(/\{(\w+)\}/g, (_, k) => (k in vars ? vars[k] : `{${k}}`));
const signed = (v) => (v > 0 ? `+${num(v, 2)}` : num(v, 2));
/** A number for the formulas, written the English way: decimal point, true minus sign. */
const en = (v, d = 2, plus = true) => `${v < 0 ? '−' : plus && v > 0 ? '+' : ''}${Math.abs(v).toFixed(d)}`;
/** One formula line inside a scene label (markup built here from numbers only). */
const eq = (text) => `<span class="eq">${text}</span>`;
/** d from p, for a result without per-cell scores (p = σ(d)). */
const logit = (p) => { const q = Math.min(1 - 1e-6, Math.max(1e-6, p)); return Math.log(q / (1 - q)); };
const enc = encodeURIComponent;

/** The caption lines of each step and when they appear (seconds into the step). */
function beats(id, c) {
  if (id === 'prep') {
    return [
      [0, `Ảnh gốc có ${c.w} × ${c.h} điểm ảnh.`],
      [1.0, `Ảnh được kéo giãn về ${c.res} × ${c.res}, đúng kích thước lúc huấn luyện. Ảnh không bị cắt.`],
      [2.6, 'Phóng to: mỗi ô vuông nhỏ là một điểm ảnh, gồm 3 số đỏ, xanh lá, xanh dương, từ 0 đến 255.'],
      [4.6, `Chuẩn hoá x̂: mỗi số chia 255, trừ ${num(MEAN, 1)} rồi chia ${num(STD, 1)}, nên nằm trong khoảng −1 đến 1.`],
    ];
  }
  if (id === 'read') {
    return [
      [0.2, 'Ảnh được đưa vào mạng Xception, gồm nhiều tầng tích chập xếp chồng.'],
      [1.5, 'Qua từng tầng, lưới thu nhỏ dần từ 125 × 125 xuống 16 × 16 rồi 8 × 8, còn số kênh tăng lên đến 2.048.'],
      [4.0, `Còn lại lưới ${c.g} × ${c.g} ô, mỗi ô đặt ở một vùng ${c.cellPx} × ${c.cellPx} điểm ảnh. Qua nhiều tầng, mỗi ô nhìn được rộng hơn vùng đó.`],
      [5.5, `Mỗi ô có ${FEATURES} số đặc trưng, gọi chung là F. Cột ở bước này chỉ minh hoạ, chưa phải điểm.`],
    ];
  }
  if (id === 'split') {
    return [
      [0.2, 'Đặc trưng của mỗi ô đi qua hai nhánh tích chập 1 × 1 riêng biệt.'],
      [1.7, `Nhánh riêng giữ ${HALF} số: dấu vết của từng kỹ thuật làm giả cụ thể.`],
      [3.0, `Nhánh chung giữ ${HALF} số: dấu vết mà mọi kiểu giả đều để lại.`],
      [4.3, 'Kết luận chỉ dùng nhánh chung. UCF thiết kế vậy để chấm được cả kiểu giả chưa gặp lúc huấn luyện.'],
    ];
  }
  if (id === 'score') {
    if (!c.ev) return [[0.2, 'Model không trả điểm từng ô cho ảnh này, nên bước này không có hình.']];
    return [
      [0.3, 'Lớp cuối chấm mỗi ô một điểm s. Cộng các điểm lại ra đúng kết quả của model.'],
      [1.8, 'Cột đỏ (s > 0) đẩy về "giả", cột xanh (s < 0) đẩy về "thật". Cột cao theo độ lớn của s, so với ô mạnh nhất của ảnh này.'],
      [3.4, `${c.toFake} ô nghiêng về giả, ${c.toReal} ô nghiêng về thật.`],
      [4.7, `Ô mạnh nhất ở hàng ${c.top.r}, cột ${c.top.c}, điểm ${signed(c.top.v)}.`],
    ];
  }
  const end = [
    [3.4, `Hàm sigmoid đổi d thành xác suất p: ${pct(c.prob)} khả năng ảnh là giả.`],
    [5.0, `Ranh giới là 50%. Kết luận: ${c.kind === 'fake' ? S.label.fake : S.label.real}.`],
  ];
  if (!c.ev) return end;
  return [
    [0.3, `Gộp ${c.cells} ô lại: tổng điểm là ${signed(c.sum)}.`],
    [2.0, `Cộng phần cố định c của ảnh này (${signed(c.ev.bias)}) được điểm tổng d = ${signed(c.ev.logit)}.`],
    ...end,
  ];
}

mountHeader('demo'); // this show is the image check page (demo.html) now
const main = document.getElementById('main');
const ui = {};
let stage = null;
let models = [];
let rows = [];
let objectUrl = null;
let ticket = 0; // bumped by every new image; stale async work compares and gives up

const run = {
  step: -1, // index into STEPS, -1 before the first image
  clock: 0, // seconds into the current step
  auto: true, // move on to the next step at the end of this one
  frozen: false, // time stands still (the pause button)
  waiting: false, // at the end of a step, the next one needs the model's answer
  result: null,
  error: null,
  sample: null,
  picture: null, // {w, h, rgb} of the current picture
  ctx: null, // numbers for captions and labels
  copy: null, // label texts for the scene
  beat: -1,
};

/* ---------- numbers for this image ---------- */

function buildContext() {
  const res = models[0]?.resolution ?? 256;
  const r = run.result;
  const ev = r?.evidence ?? null;
  const g = ev ? ev.grid.length : 8;
  const c = {
    ...run.picture, res, g, cellPx: Math.round(res / g), ev,
    prob: r?.prob_fake, kind: r && r.prob_fake > 0.5 ? 'fake' : 'real',
  };
  if (ev) {
    const flat = ev.grid.flat();
    let top = 0;
    flat.forEach((v, k) => { if (Math.abs(v) > Math.abs(flat[top])) top = k; });
    Object.assign(c, {
      cells: flat.length,
      sum: ev.logit - ev.bias,
      toFake: flat.filter((v) => v > 0).length,
      toReal: flat.filter((v) => v <= 0).length,
      top: { r: Math.floor(top / g) + 1, c: (top % g) + 1, v: flat[top] },
    });
  }
  run.ctx = c;
  const norm = (v) => signed((v / 255 - MEAN) / STD);
  const n = g * g;
  const cube = (ch) => `ℝ<sup>${ch}×${g}×${g}</sup>`;
  const xhat = 'x&#770;';
  const [R] = c.rgb;
  run.copy = {
    sizeFrom: `Ảnh gốc ${c.w} × ${c.h}`,
    sizeTo: `${res} × ${res} điểm ảnh`,
    rgb: `1 điểm ảnh: đỏ ${c.rgb[0]}, xanh lá ${c.rgb[1]}, xanh dương ${c.rgb[2]}`,
    norm: `Sau chuẩn hoá: ${norm(c.rgb[0])}, ${norm(c.rgb[1])}, ${norm(c.rgb[2])}`,
    // The formulas, in the scene next to what they compute. Symbols: x̂ the normalised image,
    // F the Xception map, f the shared branch, s a cell's score, d the fake-vs-real logit, p = σ(d).
    eqNorm: eq(`<i>${xhat}</i> = (<i>x</i> / 255 − ${en(MEAN, 1, false)}) / ${en(STD, 1, false)}`)
      + eq(`R: (${R} / 255 − ${en(MEAN, 1, false)}) / ${en(STD, 1, false)} = ${en((R / 255 - MEAN) / STD)}`),
    layers: LAYERS.map((l) => `${l.res} × ${l.res}, ${dec(l.ch)} kênh`),
    grid: `Lưới ${g} × ${g} ô`,
    column: `Mỗi cột: ${FEATURES} đặc trưng`
      + eq(`<i>F</i> = Xception(<i>${xhat}</i>) ∈ ${cube(FEATURES)}`),
    spe: `Nhánh riêng: ${HALF} đặc trưng` + eq(`<i>f</i><sub>spe</sub> = block_spe(<i>F</i>) ∈ ${cube(HALF)}`),
    speOff: 'Nhánh riêng: không dùng để kết luận' + eq(`<i>f</i><sub>spe</sub> = block_spe(<i>F</i>)`),
    sha: `Nhánh chung: ${HALF} đặc trưng` + eq(`<i>f</i> = block_sha(<i>F</i>) ∈ ${cube(HALF)}`),
    eqScore: eq(`<i>s<sub>ij</sub></i> = <i>w</i> · <i>f<sub>ij</sub></i> / ${n}`)
      + eq(`<i>w</i> = ∂<i>d</i> / ∂<i>f&#772;</i>,&nbsp; <i>d</i> = <i>z</i><sub>fake</sub> − <i>z</i><sub>real</sub>`),
    eqSign: eq(`<i>s</i> &gt; 0 → fake,&nbsp; <i>s</i> &lt; 0 → real`),
    top: ev ? `Ô mạnh nhất${eq(`<i>s</i><sub>${c.top.r},${c.top.c}</sub> = ${en(c.top.v)}`)}` : '',
    sumA: ev ? `Σ <i>s<sub>ij</sub></i> = ${en(c.sum)}` : '',
    sumB: ev ? `${en(c.sum)} + (${en(ev.bias)}) = ${en(ev.logit)}${eq(`<i>d</i> = Σ <i>s<sub>ij</sub></i> + <i>c</i>`)}` : '',
    real: S.verdict.real, mid: '50%', fake: S.verdict.fake,
    prob: r ? pct(r.prob_fake) : '',
    eqProb: r ? eq(`<i>p</i> = σ(<i>d</i>) = 1 / (1 + <i>e</i><sup>${en(-(ev?.logit ?? logit(r.prob_fake)), 2, false)}</sup>) = ${en(r.prob_fake, 3, false)}`) : '',
    eqRule: r ? eq(`<i>p</i> ${r.prob_fake > 0.5 ? '&gt;' : '≤'} 0.5 → ${r.prob_fake > 0.5 ? 'fake' : 'real'}`) : '',
  };
}

/* ---------- moving through the steps ---------- */

function canEnter(i) {
  return i >= 0 && i < STEPS.length && run.step >= 0 && (!STEPS[i].needs || Boolean(run.result));
}

function goTo(i) {
  if (!canEnter(i)) return;
  run.step = i;
  run.clock = 0;
  run.waiting = false;
  run.beat = -1;
  showStep();
}

function tick(dt) {
  if (run.step < 0 || run.frozen || run.waiting) return;
  const step = STEPS[run.step];
  run.clock = Math.min(step.len, run.clock + dt);
  if (run.clock < step.len || !run.auto || run.step === STEPS.length - 1) return;
  if (canEnter(run.step + 1)) goTo(run.step + 1);
  else { run.waiting = true; updateWaiting(); }
}

function setPlaying(on) {
  if (on && run.step === STEPS.length - 1 && run.clock >= STEPS[run.step].len) { restart(); return; }
  run.auto = on;
  run.frozen = !on;
  updateControls();
}

/** Moving by hand: the new step plays, and the show stops at its end. */
function manual(i) {
  if (!canEnter(i)) return;
  run.auto = false;
  run.frozen = false;
  goTo(i);
}

function restart() {
  if (!run.picture) return;
  run.auto = true;
  run.frozen = false;
  run.step = 0;
  run.clock = 0;
  run.beat = -1;
  run.waiting = false;
  showStep();
}

/* ---------- caption, timeline, verdict ---------- */

function showStep() {
  const step = STEPS[run.step];
  ui.kicker.textContent = fill(S.stepOf, { n: run.step + 1, total: STEPS.length });
  ui.title.textContent = step.title;
  ui.lines = beats(step.id, run.ctx).map(([at, text]) => ({ at, node: h('li', { class: 'next' }, text) }));
  ui.beats.replaceChildren(...ui.lines.map((l) => l.node));
  ui.theater.dataset.step = step.id;
  ui.verdictCard.replaceChildren(...(step.id === 'sum' ? verdict() : []));
  ui.tabs.forEach((tab, k) => {
    if (k === run.step) tab.setAttribute('aria-current', 'step');
    else tab.removeAttribute('aria-current');
    tab.classList.toggle('done', k < run.step);
  });
  updateWaiting();
  updateControls();
  fitInsets();
}

function verdict() {
  const r = run.result;
  const c = run.ctx;
  const truth = run.sample ? run.sample.label : null;
  const right = truth == null ? null : (c.kind === 'fake') === (truth === 1);
  return [
    h('b', { class: `st-word ${c.kind}` }, S.verdict[c.kind]),
    h('p', { class: 'st-prob' }, fill(S.probLine, { pct: pct(r.prob_fake) })),
    h('p', { class: 'st-tags' },
      right == null ? null : h('span', { class: `st-hit ${right ? 'right' : 'wrong'}` }, right ? S.hit.right : S.hit.wrong),
      truth == null ? null : h('span', {}, fill(S.truth, { label: truth === 1 ? S.label.fake : S.label.real }))),
    h('p', { class: 'st-meta' }, fill(S.meta, {
      model: modelName(r.model), s: num(r.latency_ms / 1000, 1), device: String(r.device).toUpperCase(),
    })),
  ];
}

/** Per frame: which caption lines are in, how far each step has run, whether the verdict is up. */
function updateFrame() {
  if (run.step < 0) return;
  const step = STEPS[run.step];
  let beat = -1;
  ui.lines.forEach((l, k) => { if (run.clock >= l.at) beat = k; });
  if (beat !== run.beat) {
    run.beat = beat;
    ui.lines.forEach((l, k) => { l.node.className = k < beat ? 'past' : k === beat ? 'now' : 'next'; });
  }
  ui.bars.forEach((bar, k) => {
    const v = k < run.step ? 1 : k === run.step ? run.clock / step.len : 0;
    bar.style.transform = `scaleX(${v.toFixed(3)})`;
  });
  ui.verdictCard.classList.toggle('on', step.id === 'sum' && run.clock >= 5);
  updateToggle();
}

function updateWaiting() {
  ui.waiting.hidden = !(run.waiting && !run.result);
  ui.waitText.textContent = run.error ? fill(S.failed, { msg: run.error }) : S.wait;
}

function ended() {
  return run.step === STEPS.length - 1 && run.clock >= STEPS[run.step].len;
}

/** The one button: pause while the show runs, play when it stands, replay at the very end. */
function updateToggle() {
  const playing = run.auto && !run.frozen;
  const text = ended() ? S.again : playing ? S.pause : S.play;
  if (ui.toggle.textContent !== text) ui.toggle.textContent = text;
  ui.toggle.setAttribute('aria-pressed', String(!playing && !ended()));
}

function updateControls() {
  ui.toggle.disabled = run.step < 0;
  updateToggle();
  ui.tabs.forEach((tab, k) => { tab.disabled = !canEnter(k); });
}

/* ---------- a new picture ---------- */

async function start(src, blob, sample) {
  const mine = ++ticket;
  Object.assign(run, { step: -1, clock: 0, result: null, error: null, sample, waiting: false, beat: -1, picture: null });
  ui.message.textContent = '';
  const img = new Image();
  img.src = src;
  try {
    await img.decode();
  } catch {
    ui.message.textContent = fill(S.failed, { msg: 'ảnh không đọc được' });
    return;
  }
  if (mine !== ticket) return;
  // The model's input: the picture stretched to a square, as cv2.resize does in the sidecar.
  const res = models[0]?.resolution ?? 256;
  const square = document.createElement('canvas');
  square.width = square.height = res;
  const g = square.getContext('2d', { willReadFrequently: true });
  g.imageSmoothingQuality = 'high';
  g.drawImage(img, 0, 0, res, res);
  const px = { x: Math.round(PIXEL.u * (res - 1)), y: Math.round(PIXEL.v * (res - 1)) };
  const rgb = [...g.getImageData(px.x, px.y, 1, 1).data.slice(0, 3)];
  const w = img.naturalWidth;
  const ht = img.naturalHeight;
  run.picture = { w, h: ht, rgb };
  buildContext();
  stage?.setPicture({ image: square, sx: w / Math.max(w, ht), sy: ht / Math.max(w, ht), pixel: px });
  ui.theater.classList.add('has-image');
  restart();
  score(blob, mine);
}

async function score(blob, mine) {
  const form = new FormData();
  form.append('model', models[0].name);
  form.append('file', blob, 'image');
  try {
    const res = await fetch('/api/infer', { method: 'POST', body: form });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.error || `HTTP ${res.status}`);
    if (mine !== ticket) return;
    run.result = body;
    buildContext();
    const ev = body.evidence;
    stage?.setScores(ev?.grid ?? null, { logit: ev?.logit ?? 0, bias: ev?.bias ?? 0, prob: body.prob_fake });
    if (run.waiting) { run.waiting = false; goTo(run.step + 1); }
  } catch (err) {
    if (mine !== ticket) return;
    run.error = err.message;
    updateWaiting();
  }
  updateControls();
}

async function pickSample(sample, button) {
  for (const b of ui.thumbs) b.setAttribute('aria-pressed', String(b === button));
  if (!models.length) return;
  try {
    const blob = await (await fetch(sample.image_url)).blob();
    ui.theater.scrollIntoView({ behavior: reducedMotion ? 'auto' : 'smooth', block: 'start' });
    start(sample.image_url, blob, sample);
  } catch (err) {
    ui.message.textContent = fill(S.failed, { msg: err.message });
  }
}

function useFile(file) {
  if (!file) return;
  if (!TYPES.includes(file.type) || file.size > MAX_BYTES) { ui.message.textContent = S.badType; return; }
  if (!models.length) return;
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = URL.createObjectURL(file);
  for (const b of ui.thumbs) b.setAttribute('aria-pressed', 'false');
  start(objectUrl, file, null);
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
  // Mix real and fake, right and wrong, the same way as the image check page.
  const groups = [0, 1].flatMap((label) => [true, false].map((ok) =>
    data.samples.filter((s) => s.label === label && s.correct === ok && s.image_url).slice(0, 4)));
  const picked = [];
  for (let i = 0; i < 4; i += 1) for (const g of groups) if (g[i]) picked.push(g[i]);
  ui.thumbs = picked.map((s) => {
    const button = h('button', {
      type: 'button', class: 'dx-thumb', 'aria-pressed': 'false', onclick: () => pickSample(s, button),
    }, h('img', { src: s.image_url, alt: s.label === 1 ? S.label.fake : S.label.real, loading: 'lazy' }));
    return button;
  });
  ui.gallery.replaceChildren(h('h2', {}, fill(S.gallery, { dataset: row.dataset })), h('div', { class: 'dx-thumbs' }, ui.thumbs));
  if (row.synthetic) ui.gallery.prepend(sampleBanner());
}

function theater() {
  ui.view = h('div', { class: 'st-view' });
  ui.kicker = h('p', { class: 'st-kicker' });
  ui.title = h('h2', { class: 'st-title' });
  ui.beats = h('ul', { class: 'st-beats' });
  ui.lines = [];
  ui.caption = h('aside', { class: 'st-caption', 'aria-live': 'polite' }, ui.kicker, ui.title, ui.beats);
  ui.verdictCard = h('div', { class: 'st-verdict', 'aria-live': 'polite' });
  ui.waitText = h('span');
  ui.waiting = h('p', { class: 'st-waiting', hidden: true }, h('i', { 'aria-hidden': 'true' }), ui.waitText);
  ui.empty = h('div', { class: 'st-empty' }, h('p', {}, S.empty));

  ui.bars = [];
  ui.tabs = STEPS.map((step, k) => {
    const bar = h('i', { class: 'st-tab-bar' });
    ui.bars.push(bar);
    return h('button', { type: 'button', class: 'st-tab', onclick: () => manual(k) },
      h('span', { class: 'st-tab-num', 'aria-hidden': 'true' }, String(k + 1)),
      h('span', { class: 'st-tab-name' }, step.title),
      h('span', { class: 'st-tab-track', 'aria-hidden': 'true' }, bar));
  });
  ui.toggle = h('button', { type: 'button', class: 'btn primary st-toggle', onclick: () => setPlaying(!(run.auto && !run.frozen)) }, S.pause);

  ui.theater = h('section', { class: 'st-theater', 'aria-label': S.title },
    ui.view, ui.empty, ui.caption, ui.verdictCard, ui.waiting,
    h('p', { class: 'st-drag', 'aria-hidden': 'true' }, S.drag),
    ui.bar = h('div', { class: 'st-bar' },
      h('nav', { class: 'st-tabs', 'aria-label': S.timeline }, ui.tabs),
      h('div', { class: 'st-controls', role: 'group', 'aria-label': S.controls }, ui.toggle)));
  return ui.theater;
}

/** Tell the scene which parts of it the caption and the step bar cover (side by side layout only). */
function fitInsets() {
  if (!stage) return;
  const wide = innerWidth > 900 && ui.theater.classList.contains('has-image');
  stage.setInsets(
    wide ? ui.caption.offsetLeft + ui.caption.offsetWidth : 0,
    wide ? ui.theater.clientHeight - ui.bar.offsetTop : 0,
  );
}

function loop() {
  let last = 0;
  const frame = (now) => {
    requestAnimationFrame(frame);
    const dt = last ? Math.min(0.1, (now - last) / 1000) : 0;
    last = now;
    if (document.hidden) return;
    tick(dt);
    updateFrame();
    if (!stage) return;
    stage.relax(dt);
    const step = STEPS[run.step];
    // Reduced motion: the scene shows where each step ends; the caption still arrives line by line.
    stage.render(run.step, step ? (reducedMotion ? step.len : run.clock) : 0, run.copy);
  };
  requestAnimationFrame(frame);
}

async function init() {
  ui.thumbs = [];
  ui.message = h('p', { class: 'st-message', role: 'status' });
  ui.gallery = h('section', { class: 'section dx-gallery' });
  ui.notice = h('div');
  const input = h('input', {
    type: 'file', accept: TYPES.join(','), class: 'visually-hidden', tabindex: -1,
    onchange: () => { useFile(input.files[0]); input.value = ''; },
  });
  ui.pick = h('button', { type: 'button', class: 'btn', onclick: () => input.click() }, S.pick);

  // The page's title and lead come from mountHeader('demo').
  main.replaceChildren(
    ui.notice, theater(),
    h('div', { class: 'st-tools' }, ui.pick, input, ui.message),
    ui.gallery);
  updateControls();

  try {
    stage = await createStage(ui.view);
  } catch {
    ui.theater.classList.add('no-gl');
    ui.view.append(h('p', { class: 'st-nogl' }, S.noGl));
  }
  loop();
  addEventListener('resize', fitInsets);
  // For checking the show frame by frame: demo.html?debug exposes a seek to (step, seconds).
  if (new URLSearchParams(location.search).has('debug')) {
    window.stepsDebug = {
      seek(k, t) { run.auto = false; run.frozen = true; run.step = k; run.clock = t; run.beat = -1; showStep(); },
      ready: () => Boolean(run.result),
    };
  }

  addEventListener('keydown', (e) => {
    if (run.step < 0 || e.target.closest('input, textarea, button')) return;
    if (e.key === 'ArrowRight') manual(run.step + 1);
    if (e.key === 'ArrowLeft') manual(run.step - 1);
    if (e.key === ' ') { e.preventDefault(); setPlaying(!(run.auto && !run.frozen)); }
  });

  try {
    const health = await api('/api/health');
    models = health.sidecar?.up ? health.sidecar.models : [];
  } catch { /* treated as down */ }
  if (!models.length) {
    ui.notice.append(h('section', { class: 'banner-sample' }, h('strong', {}, S.down)));
    ui.pick.disabled = true;
  }
  try {
    rows = await api('/api/results/compare');
  } catch { /* the gallery stays empty */ }
  await loadGallery();
}

init();

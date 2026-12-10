// DeepfakeBench architecture, drawn after the figure in the paper (Yan et al., NeurIPS 2023): three
// modules stacked with arrows going up (data processing -> training -> evaluation and analysis).
// Parts this project uses are lit and animated; parts it does not use are dimmed and still.
// Faces, predictions, the ROC curve and AP values come from the API; icons are drawn here.
import { api, h, dec, reducedMotion } from './common.js';

const enc = encodeURIComponent;
const CYCLE_MS = 2400;
const pct = (p) => `${dec(Math.floor(p * 1000) / 10, 1)}%`;
const DATASET = 'RealFake140k';
// RealFake140k as prepared for this project: per class 2.000 train, 500 val, 500 test
const SPLIT = [['Train', '4.000'], ['Test', '1.000'], ['Val', '1.000']];

const ICON = {
  clipboard: '<svg viewBox="0 0 48 48"><rect x="10" y="8" width="28" height="34" rx="3"/><rect x="18" y="4" width="12" height="7" rx="2"/><path d="M16 21h16M16 28h10"/><path d="M28 38l9-9 3 3-9 9h-3z"/></svg>',
  file: '<svg viewBox="0 0 48 48"><path d="M12 4h17l9 9v31H12z"/><path d="M29 4v9h9"/><path d="M18 22h14M18 28h14M18 34h9"/></svg>',
  camera: '<svg viewBox="0 0 48 48"><rect x="5" y="19" width="27" height="18" rx="3"/><path d="M32 25l11-6v18l-11-6"/><circle cx="12" cy="11" r="5.5"/><circle cx="25" cy="11" r="5.5"/></svg>',
  film: '<svg viewBox="0 0 30 48"><rect x="3" y="3" width="24" height="42" rx="2"/><path d="M9 3v42M21 3v42M3 10h6M3 17h6M3 24h6M3 31h6M3 38h6M21 10h6M21 17h6M21 24h6M21 31h6M21 38h6"/></svg>',
  db: '<svg viewBox="0 0 48 48"><ellipse cx="24" cy="9" rx="15" ry="5"/><path d="M9 9v29c0 3 7 5 15 5s15-2 15-5V9"/><path d="M9 19c0 3 7 5 15 5s15-2 15-5M9 29c0 3 7 5 15 5s15-2 15-5"/></svg>',
  bulb: '<svg viewBox="0 0 48 48"><path d="M24 6a13 13 0 0 0-8 23c2 2 3 4 3 7h10c0-3 1-5 3-7A13 13 0 0 0 24 6z"/><path d="M19 41h10M21 45h6"/><path d="M24 14v8M20 18h8"/></svg>',
  folder: '<svg viewBox="0 0 64 48"><path d="M4 8h20l5 6h31v30H4z"/><path d="M4 18h56"/></svg>',
};

/** A small neural network: three columns of nodes joined by edges; nodes light column by column. */
function net() {
  const cols = [[22, 48], [14, 35, 56], [22, 48]];
  const xs = [12, 45, 78];
  let edges = '';
  let nodes = '';
  cols.forEach((ys, c) => {
    ys.forEach((y) => {
      if (c < cols.length - 1) cols[c + 1].forEach((y2) => { edges += `<line x1="${xs[c]}" y1="${y}" x2="${xs[c + 1]}" y2="${y2}"/>`; });
      nodes += `<circle cx="${xs[c]}" cy="${y}" r="7" style="--c:${c}"/>`;
    });
  });
  return `<svg class="ax-net" viewBox="0 0 90 70" aria-hidden="true"><g class="e">${edges}</g><g class="n">${nodes}</g></svg>`;
}

const svgBox = (cls, inner) => {
  const node = h('span', { class: cls, 'aria-hidden': 'true' });
  node.innerHTML = inner;
  return node;
};
const fig = (cls, body, caption) => h('figure', { class: `ax-fig ${cls}` }, body, h('figcaption', {}, caption));
const arrow = (label, cls = '') => h('span', { class: `ax-arrow ${cls}` }, label ? h('small', {}, label) : null);
const tag = () => h('span', { class: 'ax-tag' }, 'Chưa dùng');

/** Face cards stacked; their images cycle through real sample images. */
function stack(n = 3) {
  const imgs = Array.from({ length: n }, (_, i) => h('img', { alt: '', style: `--k:${i}` }));
  return { node: h('span', { class: 'ax-stack' }, ...imgs), imgs };
}

/** Fake or real: lights the side the model chose for the sample on show, with its probability. */
function verdict() {
  const p = h('small', {}, '');
  const node = h('span', { class: 'ax-out' }, h('b', { class: 'f' }, 'Giả'), h('i', {}, 'hoặc'), h('b', { class: 'r' }, 'Thật'), p);
  return {
    node,
    show(s) {
      if (!s) return;
      const fake = s.prob > 0.5;
      node.classList.toggle('is-fake', fake);
      node.classList.toggle('is-real', !fake);
      p.textContent = `${fake ? 'Giả' : 'Thật'} ${pct(fake ? s.prob : 1 - s.prob)}`;
    },
  };
}

function detector(title, model, parts, dim) {
  return h('section', { class: `ax-box ax-det${dim ? ' dim' : ''}` },
    h('h4', {}, title, model ? h('em', {}, model) : null, dim ? tag() : null),
    h('div', { class: 'ax-flow' }, ...parts));
}

function rocSvg() {
  const node = svgBox('ax-chart', '<svg viewBox="0 0 100 70"><path class="g" d="M10 62H96M10 62V4"/><path class="chance" d="M10 62L96 4"/><path class="line roc" d=""/></svg>');
  return {
    node,
    set(roc) {
      const d = roc.fpr.map((x, i) => `${i ? 'L' : 'M'}${(10 + x * 86).toFixed(1)} ${(62 - roc.tpr[i] * 58).toFixed(1)}`).join('');
      const path = node.querySelector('.roc');
      path.setAttribute('d', d);
      path.style.setProperty('--len', path.getTotalLength());
    },
  };
}

function apBars() {
  const node = h('span', { class: 'ax-bars' });
  return {
    node,
    // axis from 0,90 to 1, so the gaps between runs are visible
    set(rows) {
      node.replaceChildren(...rows.map((r, i) => h('span', { class: `bar ${r.model}`, style: `--v:${Math.max(0.04, (r.ap - 0.9) / 0.1)};--k:${i}` },
        h('b', {}, dec(r.ap, 3)), h('i', {}), h('small', {}, r.label))));
    },
  };
}

const prCurve = () => svgBox('ax-chart', '<svg viewBox="0 0 100 70"><path class="g" d="M10 62H96M10 62V4"/><path class="line" d="M10 8C40 8 60 12 72 22S90 50 96 60"/><path class="line b" d="M10 12C34 14 52 20 64 32S86 54 96 62"/></svg>');
const radar = () => svgBox('ax-chart', '<svg viewBox="0 0 100 70"><polygon class="g" points="50,4 92,30 76,66 24,66 8,30"/><polygon class="g" points="50,20 76,34 66,56 34,56 24,34"/><polygon class="line fill" points="50,10 84,32 68,60 30,58 16,32"/></svg>');
const heatGrid = () => {
  const vals = [9, 5, 3, 4, 5, 9, 4, 2, 3, 4, 9, 5, 4, 2, 5, 9];
  return h('span', { class: 'ax-heat', 'aria-hidden': 'true' }, ...vals.map((v) => h('i', { style: `--v:${v / 9}` })));
};
const tsne = () => {
  let seed = 7;
  const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
  let dots = '';
  for (let i = 0; i < 60; i++) {
    const a = i % 2;
    const x = (a ? 64 : 34) + (rnd() - 0.5) * 34;
    const y = (a ? 28 : 44) + (rnd() - 0.5) * 30;
    dots += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="2.2" class="${a ? 'f' : 'r'}"/>`;
  }
  return svgBox('ax-chart', `<svg viewBox="0 0 100 70">${dots}</svg>`);
};

/** Build the diagram into `root`; it loads its own data. */
export function createArch(root) {
  /* ---- evaluation and analysis ---- */
  const roc = rocSvg();
  const ap = apBars();
  const xray = h('img', { alt: '' });
  const evaluation = h('section', { class: 'ax-box' },
    h('h4', {}, 'Đánh giá'),
    h('div', { class: 'ax-thumbs' },
      fig('', roc.node, 'ROC-AUC'),
      fig('dim', prCurve(), 'Precision-Recall'),
      fig('dim', radar(), 'Biểu đồ radar'),
      fig('', ap.node, 'AP, trục từ 0,90'),
      fig('dim', heatGrid(), 'Bản đồ nhiệt AUC')));
  const analysis = h('section', { class: 'ax-box' },
    h('h4', {}, 'Phân tích'),
    h('div', { class: 'ax-thumbs' },
      fig('', h('span', { class: 'ax-cam' }, h('img', { src: 'img/workflow/face.jpg', alt: '' }), h('img', { class: 'heat', src: 'img/workflow/heat.jpg', alt: '' })), 'Grad-CAM'),
      fig('dim', h('span', { class: 'ax-spec' }), 'Phổ tần số'),
      fig('dim', tsne(), 't-SNE'),
      fig('dim', h('span', { class: 'ax-xray' }, xray), 'Face X-ray')));

  /* ---- training ---- */
  const naive = stack();
  const spatial = stack();
  const freq = stack();
  const outNaive = verdict();
  const outSpatial = verdict();
  const training = [
    detector('Bộ phát hiện cơ bản', 'Xception', [
      fig('', naive.node, 'Ảnh huấn luyện'), arrow(), fig('', svgBox('', net()), 'CNN'), arrow('', 'dash'), outNaive.node,
    ]),
    detector('Bộ phát hiện theo không gian ảnh', 'UCF', [
      fig('', spatial.node, 'Ảnh huấn luyện'), arrow(), fig('', svgBox('', net()), 'CNN'), arrow(),
      fig('', svgBox('ax-icon', ICON.bulb), 'Thuật toán riêng'), arrow('', 'dash'), outSpatial.node,
    ]),
    detector('Bộ phát hiện theo tần số', null, [
      fig('', freq.node, 'Ảnh huấn luyện'), arrow('Biến đổi tần số'), fig('', h('span', { class: 'ax-spec' }), 'Dấu vết tần số'), arrow(),
      fig('', svgBox('', net()), 'CNN'), arrow('', 'dash'), h('span', { class: 'ax-out' }, h('b', { class: 'f' }, 'Giả'), h('i', {}, 'hoặc'), h('b', { class: 'r' }, 'Thật')),
    ], true),
  ];

  /* ---- data processing ---- */
  const frames = stack(4);
  const marks = h('img', { alt: '' });
  const crop = h('img', { alt: '' });
  // landmark positions are a sketch on an aligned face, not the stored landmark files
  const dots = '<svg viewBox="0 0 100 100"><g>'
    + [[36, 42], [64, 42], [50, 56], [40, 70], [60, 70], [50, 72], [24, 50], [76, 50], [30, 74], [70, 74], [50, 86]]
      .map(([x, y], i) => `<circle cx="${x}" cy="${y}" r="3.2" style="--k:${i}"/>`).join('')
    + '</g></svg>';
  const yaml = h('section', { class: 'ax-box ax-yaml' },
    fig('', svgBox('ax-icon', ICON.clipboard), 'Tham số tùy chỉnh'),
    arrow('', 'down'),
    fig('', svgBox('ax-icon', ICON.file), 'File YAML'));
  const prep = h('section', { class: 'ax-box ax-prep' },
    h('h4', {}, 'Tiền xử lý dữ liệu'),
    h('div', { class: 'ax-prep-grid' },
      h('div', { class: 'ax-src' },
        fig('', svgBox('ax-icon', ICON.camera), 'Một video'),
        h('div', { class: 'ax-set' }, svgBox('ax-icon film', ICON.film), h('span', {}, '…'), svgBox('ax-icon film', ICON.film), h('small', {}, 'Bộ dữ liệu Celeb-DF-v2'))),
      arrow('Tách khung hình'),
      fig('ax-frames-fig', frames.node, 'Khung hình'),
      h('div', { class: 'ax-branch' },
        h('div', { class: 'ax-br' }, arrow('Tìm điểm mốc'), fig('', h('span', { class: 'ax-face ax-marks' }, marks, svgBox('', dots)), 'Điểm mốc khuôn mặt')),
        h('div', { class: 'ax-br' }, arrow('Căn và cắt mặt'), fig('', h('span', { class: 'ax-face ax-crop' }, crop, h('i', {})), 'Mặt đã căn')),
        h('div', { class: 'ax-br dim' }, arrow('Tác giả cung cấp'), fig('', h('span', { class: 'ax-face ax-mask' }), 'Vùng bị làm giả'), tag()))));
  const arrange = h('section', { class: 'ax-box ax-arrange' },
    h('h4', {}, 'Sắp xếp dữ liệu'),
    h('div', { class: 'ax-split' },
      fig('', svgBox('ax-icon', ICON.db), 'Danh sách ảnh'),
      arrow('Chia'),
      h('div', { class: 'ax-cyls' }, ...SPLIT.map(([name, n], i) => h('span', { class: 'ax-cyl', style: `--k:${i}` }, h('i', {}), h('b', {}, name), h('small', {}, n))))),
    arrow('', 'down'),
    h('span', { class: 'ax-rearr' }, 'Sắp xếp lại'),
    arrow('', 'down'),
    fig('ax-json', svgBox('ax-icon', ICON.folder), 'File JSON'),
    h('small', { class: 'ax-note' }, `Số ảnh của ${DATASET}`));

  const up = () => h('div', { class: 'ax-up', 'aria-hidden': 'true' }, h('i', {}), h('i', {}), h('i', {}));
  root.replaceChildren(
    h('section', { class: 'ax-mod ax-m-eval' }, h('h3', {}, 'Đánh giá và phân tích'), h('div', { class: 'ax-row' }, evaluation, analysis)),
    up(),
    h('section', { class: 'ax-mod ax-m-train' }, h('h3', {}, 'Huấn luyện'), h('div', { class: 'ax-row' }, ...training)),
    up(),
    h('section', { class: 'ax-mod ax-m-data' }, h('h3', {}, 'Xử lý dữ liệu'), h('div', { class: 'ax-row' }, yaml, prep, arrange)));

  /* ---- data: faces and predictions from each model's best run, the ROC of UCF's best test, AP per run ---- */
  let pools = { xception: [], ucf: [], celeb: [] };
  let at = 0;
  let timer = null;

  function paint() {
    const pick = (list, k) => (list.length ? list[(at + k) % list.length] : null);
    const setStack = (imgs, list) => imgs.forEach((img, k) => { const s = pick(list, k); if (s) img.src = s.image_url; });
    const faces = pools.celeb.length ? pools.celeb : pools.ucf;
    setStack(naive.imgs, pools.xception);
    setStack(spatial.imgs, pools.ucf);
    setStack(freq.imgs, pools.ucf);
    setStack(frames.imgs, faces);
    const face = pick(faces, 0);
    if (face) { marks.src = face.image_url; crop.src = face.image_url; }
    // the sample on top of each stack is the one being judged
    outNaive.show(pick(pools.xception, 0));
    outSpatial.show(pick(pools.ucf, 0));
    // restart the one-shot animations that follow each new sample
    root.classList.remove('tick');
    void root.offsetWidth;
    root.classList.add('tick');
  }

  async function load() {
    const rows = (await api('/api/results/compare')).filter((r) => r.dataset !== 'avg' && !r.synthetic);
    const best = (model, dataset) => rows.filter((r) => r.model === model && r.dataset === dataset)
      .reduce((a, b) => (!a || (b.auc ?? -1) > (a.auc ?? -1) ? b : a), null);
    const runs = { xception: best('xception', DATASET), ucf: best('ucf', DATASET), celeb: best('ucf', 'Celeb-DF-v2') };
    const samples = async (r) => (r ? (await api(`/api/runs/${enc(r.run_id)}/samples/${enc(r.dataset)}`)).samples.filter((s) => s.image_url) : []);
    const [x, u, c] = await Promise.all([samples(runs.xception), samples(runs.ucf), samples(runs.celeb).catch(() => [])]);
    // alternate fake and real so both verdicts show up
    const mix = (list) => {
      const real = list.filter((s) => s.label === 0);
      const fake = list.filter((s) => s.label === 1);
      const out = [];
      for (let i = 0; i < Math.max(real.length, fake.length); i++) { if (fake[i]) out.push(fake[i]); if (real[i]) out.push(real[i]); }
      return out;
    };
    pools = { xception: mix(x), ucf: mix(u), celeb: c };
    xray.src = (pools.ucf.find((s) => s.label === 1) ?? pools.ucf[0])?.image_url ?? '';
    paint();

    ap.set([
      runs.xception && { model: 'xception', ap: runs.xception.ap, label: 'Xception' },
      runs.ucf && { model: 'ucf', ap: runs.ucf.ap, label: 'UCF' },
      runs.celeb && { model: 'ucf celeb', ap: runs.celeb.ap, label: 'UCF, CDF' },
    ].filter((r) => r && Number.isFinite(r.ap)));
    if (runs.ucf) {
      const res = await api(`/api/runs/${enc(runs.ucf.run_id)}/results`);
      const test = res.datasets[DATASET];
      const t = test?.best ?? test?.latest;
      if (t?.roc) roc.set(t.roc);
    }
  }

  // animate only while on screen; still under reduced motion
  if (!reducedMotion) {
    new IntersectionObserver(([entry]) => {
      root.classList.toggle('live', entry.isIntersecting);
      clearInterval(timer);
      if (entry.isIntersecting) timer = setInterval(() => { at += 1; paint(); }, CYCLE_MS);
    }, { threshold: 0.05 }).observe(root);
  }
  load().catch(() => {});
}

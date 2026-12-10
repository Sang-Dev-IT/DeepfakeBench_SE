// 3D views for the Training page, drawn with three.js (vendor/three.module.min.js, MIT).
// They only add a picture: every number drawn here is also on the page as text,
// and without WebGL the views stay hidden and the text remains.
import { reducedMotion, t, pct } from './common.js';

/** The four parts of UCF's loss, weights as in training/detectors/ucf_detector.py. */
export const BRANCHES = [
  { key: 'common', name: 'Chấm Thật/Giả', sub: 'nhánh chung', w: 1, color: '#ffc857' },
  { key: 'contrastive', name: 'Gom nhóm', sub: 'ảnh cùng loại xếp gần nhau', w: 0.05, color: '#c3e88d' },
  { key: 'specific', name: 'Đoán kiểu giả', sub: 'nhánh riêng', w: 0.1, color: '#b69cff' },
  { key: 'reconstruction', name: 'Ráp lại ảnh', sub: 'dựng lại ảnh từ đặc trưng', w: 0.3, color: '#7aa2ff' },
];

let threeP = null;
const loadThree = () => (threeP ??= import('../vendor/three.module.min.js'));
const webglAvailable = () => typeof window.WebGLRenderingContext !== 'undefined';
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

/* ---------- one frame loop for every view ---------- */

const views = new Set();
let liveMode = false;
let raf = 0;
let last = 0;

/** While a trainer shares the GPU: 30 fps and no supersampling. */
export function setLiveMode(on) {
  if (on === liveMode) return;
  liveMode = on;
  views.forEach((v) => v.resize());
}

function loop(now) {
  raf = views.size ? requestAnimationFrame(loop) : 0;
  if (document.hidden) { last = 0; return; }
  if (liveMode && last && now - last < 1000 / 30 - 1) return;
  const dt = last ? Math.min(0.1, (now - last) / 1000) : 0;
  last = now;
  for (const v of views) v.frame(now / 1000, dt);
}

function dotTexture(T) {
  const c = document.createElement('canvas');
  c.width = c.height = 64;
  const g = c.getContext('2d');
  const grad = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  grad.addColorStop(0, 'rgba(255,255,255,1)');
  grad.addColorStop(0.35, 'rgba(255,255,255,0.55)');
  grad.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = grad;
  g.fillRect(0, 0, 64, 64);
  return new T.CanvasTexture(c);
}

class View {
  constructor(T, host) {
    this.T = T;
    this.host = host;
    this.renderer = new T.WebGLRenderer({ antialias: false, alpha: true, powerPreference: 'low-power' });
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.domElement.setAttribute('aria-hidden', 'true');
    host.prepend(this.renderer.domElement);
    this.labelLayer = document.createElement('div');
    this.labelLayer.className = 'gl-labels';
    this.labelLayer.setAttribute('aria-hidden', 'true');
    host.append(this.labelLayer);
    this.labels = [];
    this.scene = new T.Scene();
    this.camera = new T.PerspectiveCamera(35, 1, 0.1, 200);
    this.root = new T.Group();
    this.scene.add(this.root);
    this.dot = dotTexture(T);
    this.v = new T.Vector3();
    this.drag = { x: 0, y: 0 };
    this.visible = false;
    this.dirty = true;
    this.w = 0;
    this.h = 0;
    this.io = new IntersectionObserver((entries) => {
      this.visible = entries.at(-1).isIntersecting;
      this.dirty = true;
    });
    this.io.observe(host);
    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(host);
    this.enableDrag();
    views.add(this);
    if (!raf) raf = requestAnimationFrame(loop);
  }

  resize() {
    const w = this.host.clientWidth;
    const h = this.host.clientHeight;
    if (!w || !h) return;
    this.w = w;
    this.h = h;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, liveMode ? 1 : 1.5));
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.fit(w / h);
    this.camera.updateProjectionMatrix();
    this.dirty = true;
  }

  fit() {}

  /** Horizontal drag turns the model; vertical drag tilts it a little. Vertical swipes still scroll on touch. */
  enableDrag() {
    let from = null;
    const host = this.host;
    host.addEventListener('pointerdown', (e) => {
      from = { x: e.clientX, y: e.clientY, dx: this.drag.x, dy: this.drag.y, moved: 0 };
      host.setPointerCapture(e.pointerId);
    });
    host.addEventListener('pointermove', (e) => {
      if (!from) return;
      from.moved = Math.max(from.moved, Math.abs(e.clientX - from.x) + Math.abs(e.clientY - from.y));
      this.drag.y = clamp(from.dy + (e.clientX - from.x) * 0.006, -1.1, 1.1);
      this.drag.x = clamp(from.dx + (e.clientY - from.y) * 0.004, -0.35, 0.35);
      this.dirty = true;
    });
    const end = (e) => {
      if (from && from.moved < 5 && e.type === 'pointerup') this.tap?.(e);
      from = null;
    };
    host.addEventListener('pointerup', end);
    host.addEventListener('pointercancel', end);
  }

  addLabel(obj, anchor, cls = '') {
    const node = document.createElement('div');
    node.className = `gl-label ${cls}`;
    this.labelLayer.append(node);
    const label = { node, obj, anchor, ax: cls.includes('end') ? '0%' : '-50%' };
    this.labels.push(label);
    return label;
  }

  placeLabels() {
    for (const l of this.labels) {
      this.v.copy(l.anchor).applyMatrix4(l.obj.matrixWorld).project(this.camera);
      const x = (this.v.x + 1) / 2 * this.w;
      const y = (1 - this.v.y) / 2 * this.h;
      l.node.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px) translate(${l.ax}, -50%)`;
      l.node.style.visibility = this.v.z < 1 ? 'visible' : 'hidden';
    }
  }

  frame(time, dt) {
    if (!this.visible || !this.w) return;
    if (reducedMotion && !this.dirty) return;
    this.update(reducedMotion ? 0 : time, reducedMotion ? 0 : dt);
    this.renderer.render(this.scene, this.camera);
    this.placeLabels();
    this.dirty = false;
  }

  update() {}

  /** Dots running along a curve, sampled once so each frame is a lookup. */
  makeFlow(curve, color, max, size = 0.26) {
    const T = this.T;
    const pos = new Float32Array(max * 3);
    const geo = new T.BufferGeometry();
    geo.setAttribute('position', new T.BufferAttribute(pos, 3));
    const points = new T.Points(geo, new T.PointsMaterial({
      color, size, map: this.dot, transparent: true, depthWrite: false,
      blending: T.AdditiveBlending, sizeAttenuation: true,
    }));
    points.frustumCulled = false;
    const phase = Float32Array.from({ length: max }, (_, i) => (i * 0.6180339887) % 1);
    return { points, pos, geo, samples: curve.getSpacedPoints(255), phase, max, count: max, offset: 0, speed: 0.1 };
  }

  stepFlow(f, dt) {
    f.offset = (f.offset + dt * f.speed) % 1;
    const n = f.samples.length - 1;
    for (let i = 0; i < f.count; i++) {
      const u = ((f.phase[i] + f.offset) % 1) * n;
      const k = Math.floor(u);
      const a = f.samples[k];
      const b = f.samples[Math.min(n, k + 1)];
      const r = u - k;
      f.pos[i * 3] = a.x + (b.x - a.x) * r;
      f.pos[i * 3 + 1] = a.y + (b.y - a.y) * r;
      f.pos[i * 3 + 2] = a.z + (b.z - a.z) * r;
    }
    f.geo.setDrawRange(0, f.count);
    f.geo.attributes.position.needsUpdate = true;
  }
}


/* ---------- shared look: grid floor, soft shadows, angled camera ---------- */

/** A grid that fades out towards its edges, like a lit table in a dark room. */
function floorTexture(T) {
  const c = document.createElement('canvas');
  c.width = c.height = 1024;
  const g = c.getContext('2d');
  g.strokeStyle = 'rgba(122, 162, 255, 0.22)';
  g.lineWidth = 2;
  for (let i = 0; i <= 1024; i += 32) {
    g.beginPath(); g.moveTo(i, 0); g.lineTo(i, 1024); g.stroke();
    g.beginPath(); g.moveTo(0, i); g.lineTo(1024, i); g.stroke();
  }
  g.globalCompositeOperation = 'destination-in';
  const fade = g.createRadialGradient(512, 512, 120, 512, 512, 512);
  fade.addColorStop(0, 'rgba(0,0,0,1)');
  fade.addColorStop(1, 'rgba(0,0,0,0)');
  g.fillStyle = fade;
  g.fillRect(0, 0, 1024, 1024);
  return new T.CanvasTexture(c);
}

class IsoView extends View {
  constructor(T, host, opts = {}) {
    super(T, host);
    this.camera = new T.OrthographicCamera(-1, 1, 1, -1, 0.1, 200);
    const az = opts.azimuth ?? 0.55;
    const el = opts.elevation ?? 0.6;
    this.camera.position.set(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el)).multiplyScalar(60);
    this.camera.lookAt(0, 0, 0);
    this.pad = { l: 16, r: 16, t: 16, b: 16, ...opts.pad };
    this.scene.add(new T.HemisphereLight(0xc9d4ff, 0x141833, 1.1));
    const key = new T.DirectionalLight(0xffffff, 1.5);
    key.position.set(-6, 12, 8);
    this.scene.add(key);
    this.content = new T.Group();
    this.root.add(this.content);
    const floor = new T.Mesh(new T.PlaneGeometry(34, 34), new T.MeshBasicMaterial({
      map: floorTexture(T), transparent: true, depthWrite: false,
    }));
    floor.rotation.x = -Math.PI / 2;
    floor.renderOrder = -2;
    this.root.add(floor);
    this.floor = floor;
  }

  /** A soft dark blot on the floor under an object. */
  shadow(x, z, sx, sz = sx) {
    const T = this.T;
    const m = new T.Mesh(new T.PlaneGeometry(sx, sz), new T.MeshBasicMaterial({
      map: this.dot, color: 0x000000, transparent: true, opacity: 0.55, depthWrite: false,
    }));
    m.rotation.x = -Math.PI / 2;
    m.position.set(x, 0.01, z);
    m.renderOrder = -1;
    m.userData.noFit = true;
    this.content.add(m);
    return m;
  }

  /** Frame every mesh in `content`, leaving pixel margins for labels and the counters. */
  fit() {
    const T = this.T;
    const cam = this.camera;
    this.scene.updateMatrixWorld(true);
    cam.updateMatrixWorld(true);
    const inv = cam.matrixWorldInverse;
    const box = new T.Box3();
    const p = new T.Vector3();
    let minX = Infinity; let maxX = -Infinity; let minY = Infinity; let maxY = -Infinity;
    this.content.traverse((o) => {
      if (!o.isMesh || !o.geometry || o.userData.noFit) return;
      if (!o.geometry.boundingBox) o.geometry.computeBoundingBox();
      box.copy(o.geometry.boundingBox);
      for (let i = 0; i < 8; i++) {
        p.set(i & 1 ? box.max.x : box.min.x, i & 2 ? box.max.y : box.min.y, i & 4 ? box.max.z : box.min.z)
          .applyMatrix4(o.matrixWorld).applyMatrix4(inv);
        minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x);
        minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y);
      }
    });
    if (!Number.isFinite(minX)) return;
    const pad = this.padFor?.() ?? this.pad;
    const sway = 1.06; // room for the slow turn
    const ex = (maxX - minX) * sway;
    const ey = (maxY - minY) * sway;
    const cx = (minX + maxX) / 2;
    const cy = (minY + maxY) / 2;
    const scale = Math.max(ex / Math.max(1, this.w - pad.l - pad.r), ey / Math.max(1, this.h - pad.t - pad.b));
    const left = cx - ex / 2 - pad.l * scale - (this.w * scale - ex - (pad.l + pad.r) * scale) / 2;
    const top = cy + ey / 2 + pad.t * scale + (this.h * scale - ey - (pad.t + pad.b) * scale) / 2;
    cam.left = left;
    cam.right = left + this.w * scale;
    cam.top = top;
    cam.bottom = top - this.h * scale;
  }
}

/* ---------- A: the UCF forge ---------- */

const LANE_A = -1.7; // far lane: the branch that looks for fake traces
const LANE_B = 1.9; // near lane: the branch that keeps the picture's content
const BEAM_Y = 1.0;
const STAGE_X = [-5.4, -4.0, -2.6, -1.2];
const STAGE_N = [63, 32, 16, 8]; // feature-map side per stage, from img/workflow/info.json
const SPLIT_X = 0.6;
const END_X = 6.4;
const END_Z = { common: -3.4, contrastive: -1.3, specific: 0.8, reconstruction: 2.9 };
const LIFT = { common: 1.0, contrastive: 0.5, specific: 0.8, reconstruction: 0.6 };
const MAX_DOTS = 64;

class Forge extends IsoView {
  constructor(T, host) {
    // A shallow turn keeps the long left-to-right pipeline wide rather than tall.
    super(T, host, { azimuth: 0.34, elevation: 0.52 });
    this.rate = 1;
    this.pulseK = 0;
    this.lastBuild = 0;
    const c = this.content;

    const loader = new T.TextureLoader();
    const tex = (name) => {
      const map = loader.load(`img/workflow/${name}.jpg`, () => { this.dirty = true; });
      map.colorSpace = T.SRGBColorSpace;
      return map;
    };
    const plinth = new T.MeshStandardMaterial({ color: 0x232a52, roughness: 0.7 });

    // Input picture standing on a round base.
    const face = new T.Mesh(new T.PlaneGeometry(2.3, 2.3), new T.MeshBasicMaterial({ map: tex('face'), side: T.DoubleSide }));
    face.position.set(-8.2, 1.4, 0);
    face.rotation.y = 0.35;
    const base = new T.Mesh(new T.CylinderGeometry(1.0, 1.1, 0.16, 40), plinth);
    base.position.set(-8.2, 0.08, 0);
    c.add(face, base);
    this.shadow(-8.2, 0, 2.8);
    this.addLabel(c, new T.Vector3(-8.2, -0.1, 0.9), 'pill minor').node.textContent = t('forge.input');

    const edge = new T.LineBasicMaterial({ color: 0x9aa6e0, transparent: true, opacity: 0.4 });
    const side = new T.MeshStandardMaterial({ color: 0x1d2243, roughness: 0.8 });
    const content = new T.MeshStandardMaterial({
      color: 0x7aa2ff, emissive: 0x2a3f8f, emissiveIntensity: 0.5, transparent: true, opacity: 0.6, roughness: 0.5,
    });
    STAGE_N.forEach((n, i) => {
      const size = 0.6 + 1.8 * Math.sqrt(n / 63);
      const geo = new T.BoxGeometry(0.14, size, size);
      const img = new T.MeshBasicMaterial({ map: tex(`stage${i + 1}`) });
      const slab = new T.Mesh(geo, [img, img, side, side, side, side]);
      slab.position.set(STAGE_X[i], size / 2 + 0.12, LANE_A);
      slab.add(new T.LineSegments(new T.EdgesGeometry(geo), edge));
      const bs = size * 0.72;
      const bgeo = new T.BoxGeometry(0.14, bs, bs);
      const b = new T.Mesh(bgeo, content);
      b.position.set(STAGE_X[i], bs / 2 + 0.12, LANE_B);
      b.add(new T.LineSegments(new T.EdgesGeometry(bgeo), edge));
      c.add(slab, b);
      this.shadow(STAGE_X[i], LANE_A, 0.9, size * 1.15);
      this.shadow(STAGE_X[i], LANE_B, 0.8, bs * 1.15);
    });
    this.addLabel(c, new T.Vector3(-3.3, 2.9, LANE_A), 'pill minor').node.textContent = t('forge.towerA');
    this.addLabel(c, new T.Vector3(-3.3, -0.1, LANE_B + 1.3), 'pill minor').node.textContent = t('forge.towerB');

    // Picture into both lanes: thin beams with a steady trickle of dots.
    const beamMat = new T.MeshBasicMaterial({ color: 0x5a6390, transparent: true, opacity: 0.7 });
    this.beams = [LANE_A, LANE_B].map((z) => {
      const curve = new T.CatmullRomCurve3([
        new T.Vector3(-7.1, 1.4, 0.2), new T.Vector3(-6.3, BEAM_Y, z * 0.8), new T.Vector3(-5.4, BEAM_Y, z), new T.Vector3(SPLIT_X, BEAM_Y, z),
      ], false, 'centripetal');
      c.add(new T.Mesh(new T.TubeGeometry(curve, 48, 0.03, 6), beamMat));
      const flow = this.makeFlow(curve, new T.Color(0xdfe4ff), 16, 0.2);
      c.add(flow.points);
      return flow;
    });

    const gem = (emissive, r) => new T.Mesh(new T.IcosahedronGeometry(r, 0), new T.MeshStandardMaterial({
      color: 0xffffff, emissive, emissiveIntensity: 0.9, flatShading: true,
    }));
    this.splitA = gem(0xffc857, 0.34);
    this.splitA.position.set(SPLIT_X, BEAM_Y, LANE_A);
    this.splitB = gem(0x7aa2ff, 0.28);
    this.splitB.position.set(SPLIT_X, BEAM_Y, LANE_B);
    this.ring = new T.Mesh(new T.TorusGeometry(0.5, 0.04, 8, 48), new T.MeshBasicMaterial({
      color: 0xffc857, transparent: true, opacity: 0, blending: T.AdditiveBlending, depthWrite: false,
    }));
    this.ring.userData.noFit = true;
    this.ring.position.copy(this.splitA.position);
    this.ring.rotation.x = -Math.PI / 2;
    c.add(this.splitA, this.splitB, this.ring);
    this.shadow(SPLIT_X, LANE_A, 1.0);
    this.shadow(SPLIT_X, LANE_B, 0.9);

    this.branches = BRANCHES.map((b) => {
      const color = new T.Color(b.color);
      const lane = b.key === 'reconstruction' ? LANE_B : LANE_A;
      const start = new T.Vector3(SPLIT_X, BEAM_Y, lane);
      const end = new T.Vector3(END_X, BEAM_Y, END_Z[b.key]);
      const curve = new T.CatmullRomCurve3([
        start,
        new T.Vector3(start.x + 1.3, BEAM_Y, lane),
        new T.Vector3((start.x + end.x) / 2 + 0.6, BEAM_Y + LIFT[b.key], (lane + end.z) / 2),
        new T.Vector3(end.x - 1.1, BEAM_Y, end.z),
        end,
      ], false, 'centripetal');
      const mat = new T.MeshStandardMaterial({
        color, emissive: color, emissiveIntensity: 0.6, roughness: 0.35, metalness: 0.05, transparent: true, opacity: 0.9,
      });
      const tube = new T.Mesh(new T.TubeGeometry(curve, 72, 0.06, 10), mat);
      tube.userData.noFit = true;
      const orb = new T.Mesh(new T.SphereGeometry(0.32, 24, 16), new T.MeshStandardMaterial({
        color, emissive: color, emissiveIntensity: 0.8, roughness: 0.3,
      }));
      orb.position.copy(end);
      const stand = new T.Mesh(new T.CylinderGeometry(0.55, 0.62, 0.16, 32), plinth);
      stand.position.set(end.x, 0.08, end.z);
      const rim = new T.Mesh(new T.TorusGeometry(0.58, 0.03, 6, 40), new T.MeshBasicMaterial({ color }));
      rim.rotation.x = -Math.PI / 2;
      rim.position.set(end.x, 0.17, end.z);
      const post = new T.Mesh(new T.CylinderGeometry(0.03, 0.03, BEAM_Y - 0.16, 8), new T.MeshBasicMaterial({ color: 0x5a6390 }));
      post.position.set(end.x, (BEAM_Y + 0.16) / 2, end.z);
      const halo = new T.Sprite(new T.SpriteMaterial({
        map: this.dot, color, transparent: true, depthWrite: false, blending: T.AdditiveBlending, opacity: 0.7,
      }));
      halo.position.copy(end);
      const flow = this.makeFlow(curve, color, MAX_DOTS);
      c.add(tube, orb, stand, rim, post, halo, flow.points);
      this.shadow(end.x, end.z, 1.6);
      const label = this.addLabel(c, end.clone().add(new T.Vector3(0.45, 0, 0)), 'pill end');
      label.node.style.setProperty('--c', b.color);
      const dot = document.createElement('i');
      label.node.append(dot, document.createTextNode(b.name), document.createElement('b'));
      return { ...b, curve, tube, mat, halo, flow, label, share: 0.25, target: null, built: 0.06 };
    });
  }

  /** Room on the right for the end labels; narrow frames drop the labels and use the full width. */
  padFor() {
    const compact = this.w < 560;
    this.host.classList.toggle('compact', compact);
    return compact ? { l: 10, r: 10, t: 14, b: 10 } : { l: 20, r: 150, t: 24, b: 18 };
  }

  setShares(shares) {
    for (const b of this.branches) {
      b.target = shares ? shares[b.key] ?? 0 : null;
      b.label.node.lastChild.textContent = shares ? pct(b.target) : '';
    }
    this.dirty = true;
  }

  setFlowing(on) {
    this.rate = on ? 1 : 0.25;
  }

  pulse() {
    if (reducedMotion) return;
    this.pulseK = 1;
  }

  reset() {
    this.setShares(null);
    this.pulseK = 0;
  }

  update(time, dt) {
    const T = this.T;
    this.root.rotation.y = 0.06 * Math.sin(time * 0.2) + this.drag.y * 0.5;
    this.splitA.rotation.set(time * 0.4, time * 0.6, 0);
    this.splitB.rotation.set(time * 0.5, -time * 0.4, 0);
    const k = (this.pulseK = Math.max(0, this.pulseK - dt * 0.7));
    this.ring.scale.setScalar(1 + (1 - k) * 4);
    this.ring.material.opacity = k * 0.9;

    const now = performance.now();
    const canBuild = reducedMotion || now - this.lastBuild > 200; // at most 5 tube rebuilds a second
    let built = false;
    for (const b of this.branches) {
      const target = b.target ?? 0.25;
      b.share += (target - b.share) * (reducedMotion ? 1 : Math.min(1, dt * 2.5));
      const g = Math.sqrt(Math.max(0, b.share));
      const radius = 0.035 + 0.2 * g;
      if (canBuild && Math.abs(radius - b.built) > 0.003) {
        b.tube.geometry.dispose();
        b.tube.geometry = new T.TubeGeometry(b.curve, 72, radius, 10);
        b.built = radius;
        built = true;
      }
      b.mat.emissiveIntensity = (0.25 + 1.4 * g) * (1 + 1.2 * k);
      b.mat.opacity = b.target == null ? 0.35 : 0.9;
      b.halo.scale.setScalar(0.9 + 2.2 * g + k * 1.2);
      b.flow.count = b.target == null ? 6 : Math.round(6 + (b.flow.max - 6) * g);
      b.flow.speed = (0.06 + 0.22 * g) * this.rate;
      this.stepFlow(b.flow, dt);
    }
    if (built) this.lastBuild = now;
    for (const f of this.beams) {
      f.speed = 0.12 * this.rate;
      this.stepFlow(f, dt);
    }
  }
}

/** Resolves to null when there is no WebGL; the page then keeps only its text. */
export async function createForge(host) {
  if (!webglAvailable()) return null;
  try {
    const T = await loadThree();
    return new Forge(T, host);
  } catch (err) {
    console.warn('3D view unavailable:', err);
    return null;
  }
}

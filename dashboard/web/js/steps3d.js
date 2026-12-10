// The 3D scene of the image check page (demo.html), drawn with three.js (vendor/three.module.min.js, MIT).
//
// The scene is a pure function of (step, time within the step): `render(k, t, copy)` puts every
// object, label and the camera where they belong at that moment. Pausing, going back or jumping to
// a step therefore needs no bookkeeping, and reduced motion simply asks for the end of each step.
//
// What is drawn and where it comes from:
// - the picture: the same 256 x 256 stretch the sidecar feeds the model (dashboard/sidecar/server.py);
// - the Xception stages: output sizes measured by running training/networks/xception.py on a 256 x 256
//   input (125x125x64, 16x16x728, 8x8x1024, 8x8x2048, then 8x8x512 after adjust_channel);
// - the split into two halves of 256: block_spe / block_sha in training/detectors/ucf_detector.py;
// - column heights and colours in steps 4-5: the per-cell scores the sidecar returns (`evidence`).

const loadThree = () => import('../vendor/three.module.min.js');

export const LAYERS = [
  { res: 125, ch: 64 }, { res: 16, ch: 728 }, { res: 8, ch: 1024 }, { res: 8, ch: 2048 }, { res: 8, ch: 512 },
];

const SIZE = 8; // side of the picture in world units
const PHOTO_Y = 4.4; // height of the picture's centre while it stands
const FLAT_Y = 0.06;
const COL_H = 1.9; // full column height in steps 2-3
const GAUGE = SIZE + 2; // length of the real-to-fake scale
const COLORS = {
  feature: 0x7aa2ff, spe: 0xb69cff, sha: 0xffc857, fake: 0xff6b81, real: 0x4fd8c4, amber: 0xffc857,
};

const clamp01 = (x) => Math.min(1, Math.max(0, x));
const span = (t, a, b) => clamp01((t - a) / (b - a));
const lerp = (a, b, k) => a + (b - a) * k;
const easeOut = (x) => 1 - (1 - clamp01(x)) ** 3;
const easeInOut = (x) => { const v = clamp01(x); return v < 0.5 ? 4 * v * v * v : 1 - (-2 * v + 2) ** 3 / 2; };
/** 0 before a, 1 between a + fade and b - fade, 0 after b. */
const window01 = (t, a, b, fade = 0.35) => Math.min(span(t, a, a + fade), 1 - span(t, b - fade, b));

export async function createStage(host) {
  const T = await loadThree();
  return new Stage(T, host);
}

function canvas(w, h, draw) {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  draw(c.getContext('2d'), w, h);
  return c;
}

class Stage {
  constructor(T, host) {
    this.T = T;
    this.host = host;
    const r = new T.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'low-power' });
    r.setClearColor(0x000000, 0);
    r.shadowMap.enabled = true;
    r.shadowMap.type = T.PCFSoftShadowMap;
    r.domElement.setAttribute('aria-hidden', 'true');
    host.prepend(r.domElement);
    this.renderer = r;
    this.labelLayer = document.createElement('div');
    this.labelLayer.className = 'st-labels';
    this.labelLayer.setAttribute('aria-hidden', 'true');
    host.append(this.labelLayer);
    this.labels = new Map();
    this.v = new T.Vector3();
    this.dummy = new T.Object3D();
    this.color = new T.Color();
    this.colorB = new T.Color();
    this.yaw = 0;
    this.dragging = false;
    this.fitK = 1;
    this.insets = { left: 0, bottom: 0 };
    this.cells = [];
    this.result = null;
    this.hasScores = false;
    this.n = 8;

    this.scene = new T.Scene();
    this.camera = new T.PerspectiveCamera(32, 1, 0.05, 200);
    this.buildWorld();
    this.enableDrag();
    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(host);
    this.resize();
  }

  /* ---------- building ---------- */

  buildWorld() {
    const { T, scene } = this;
    scene.add(new T.HemisphereLight(0xc8d4ff, 0x0e1120, 1.1));
    const sun = new T.DirectionalLight(0xffffff, 2.2);
    sun.position.set(7, 16, 9);
    sun.castShadow = true;
    Object.assign(sun.shadow.camera, { left: -12, right: 12, top: 12, bottom: -12, near: 1, far: 50 });
    sun.shadow.mapSize.set(2048, 2048);
    sun.shadow.bias = -0.0004;
    sun.shadow.radius = 4;
    scene.add(sun);

    // A grid floor that fades towards its edges; one floor square = one grid cell of the picture.
    const floorTex = new T.CanvasTexture(canvas(1024, 1024, (g, w) => {
      g.strokeStyle = 'rgba(122, 140, 200, 0.22)';
      g.lineWidth = 2;
      for (let i = 0; i <= w; i += 32) {
        g.beginPath(); g.moveTo(i, 0); g.lineTo(i, w); g.stroke();
        g.beginPath(); g.moveTo(0, i); g.lineTo(w, i); g.stroke();
      }
      g.globalCompositeOperation = 'destination-in';
      const fade = g.createRadialGradient(w / 2, w / 2, w * 0.12, w / 2, w / 2, w * 0.5);
      fade.addColorStop(0, 'rgba(0,0,0,1)');
      fade.addColorStop(1, 'rgba(0,0,0,0)');
      g.fillStyle = fade;
      g.fillRect(0, 0, w, w);
    }));
    floorTex.anisotropy = 4;
    const floor = new T.Mesh(new T.PlaneGeometry(32, 32), new T.MeshBasicMaterial({ map: floorTex, transparent: true, depthWrite: false }));
    floor.rotation.x = -Math.PI / 2;
    scene.add(floor);
    const shade = new T.Mesh(new T.PlaneGeometry(32, 32), new T.ShadowMaterial({ opacity: 0.45 }));
    shade.rotation.x = -Math.PI / 2;
    shade.position.y = 0.002;
    shade.receiveShadow = true;
    scene.add(shade);

    // The picture: a thin slab that stands, then lies down on the floor.
    this.rig = new T.Group();
    this.face = new T.Group();
    this.rig.add(this.face);
    this.photoMat = new T.MeshBasicMaterial({ color: 0xffffff });
    this.photo = new T.Mesh(new T.PlaneGeometry(SIZE, SIZE), this.photoMat);
    this.photo.position.z = 0.001;
    const slab = new T.Mesh(new T.BoxGeometry(SIZE + 0.2, SIZE + 0.2, 0.2), new T.MeshStandardMaterial({ color: 0x1d2243, roughness: 0.8 }));
    slab.position.z = -0.1;
    slab.castShadow = true;
    this.face.add(slab, this.photo);

    // One square per pixel, shown while the camera is close enough to see pixels.
    const pxTex = new T.CanvasTexture(canvas(16, 16, (g) => {
      g.strokeStyle = 'rgba(14, 17, 32, 0.7)';
      g.lineWidth = 1;
      g.strokeRect(0.5, 0.5, 16, 16);
    }));
    pxTex.wrapS = pxTex.wrapT = T.RepeatWrapping;
    pxTex.repeat.set(256, 256);
    this.pixelGrid = new T.Mesh(new T.PlaneGeometry(SIZE, SIZE), new T.MeshBasicMaterial({ map: pxTex, transparent: true, opacity: 0, depthWrite: false }));
    this.pixelGrid.position.z = 0.003;
    this.pixelMark = new T.LineLoop(
      new T.BufferGeometry().setFromPoints([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]].map(([x, y]) => new T.Vector3(x, y, 0))),
      new T.LineBasicMaterial({ color: COLORS.amber, transparent: true, opacity: 0 }),
    );
    this.pixelMark.scale.setScalar(SIZE / 256);
    this.pixelMark.position.z = 0.005;
    this.cellGridMat = new T.MeshBasicMaterial({ transparent: true, opacity: 0, depthWrite: false });
    this.cellGrid = new T.Mesh(new T.PlaneGeometry(SIZE, SIZE), this.cellGridMat);
    this.cellGrid.position.z = 0.004;
    this.face.add(this.pixelGrid, this.pixelMark, this.cellGrid);
    this.rig.visible = false;
    scene.add(this.rig);

    // Xception's stages, stacked above the flat picture.
    this.layers = LAYERS.map((layer) => {
      const tex = new T.CanvasTexture(canvas(512, 512, (g, w) => {
        g.fillStyle = 'rgba(122, 162, 255, 0.16)';
        g.fillRect(0, 0, w, w);
        g.strokeStyle = `rgba(190, 210, 255, ${layer.res > 32 ? 0.28 : 0.55})`;
        g.lineWidth = layer.res > 32 ? 1 : 2;
        for (let i = 1; i < layer.res; i += 1) {
          const p = Math.round((i * w) / layer.res) + 0.5;
          g.beginPath(); g.moveTo(p, 0); g.lineTo(p, w); g.stroke();
          g.beginPath(); g.moveTo(0, p); g.lineTo(w, p); g.stroke();
        }
        g.strokeStyle = 'rgba(190, 210, 255, 0.9)';
        g.lineWidth = 6;
        g.strokeRect(3, 3, w - 6, w - 6);
      }));
      const mesh = new T.Mesh(new T.PlaneGeometry(SIZE, SIZE), new T.MeshBasicMaterial({
        map: tex, transparent: true, opacity: 0, depthWrite: false, side: T.DoubleSide,
      }));
      mesh.rotation.x = -Math.PI / 2;
      mesh.visible = false;
      scene.add(mesh);
      return mesh;
    });

    // The scan beam that crosses the picture while the columns rise.
    const beamTex = new T.CanvasTexture(canvas(4, 128, (g, w, h) => {
      const grad = g.createLinearGradient(0, 0, 0, h);
      grad.addColorStop(0, 'rgba(255, 200, 87, 0)');
      grad.addColorStop(0.75, 'rgba(255, 200, 87, 0.85)');
      grad.addColorStop(1, 'rgba(255, 200, 87, 0.15)');
      g.fillStyle = grad;
      g.fillRect(0, 0, w, h);
    }));
    this.beam = new T.Mesh(new T.PlaneGeometry(SIZE + 0.8, 3), new T.MeshBasicMaterial({
      map: beamTex, transparent: true, opacity: 0, depthWrite: false, blending: T.AdditiveBlending, side: T.DoubleSide,
    }));
    this.beam.position.y = 1.5;
    this.beam.visible = false;
    scene.add(this.beam);

    // Columns: one per grid cell; the lower half is the shared part, the upper half the specific part.
    this.stripes = new T.CanvasTexture(canvas(32, 128, (g, w, h) => {
      g.fillStyle = '#ffffff';
      g.fillRect(0, 0, w, h);
      g.fillStyle = 'rgba(14, 17, 32, 0.22)';
      for (let y = 0; y < h; y += 8) g.fillRect(0, y, w, 2);
    }));
    this.boxGeo = new T.BoxGeometry(1, 1, 1).translate(0, 0.5, 0);

    // The total: one tower in the middle.
    this.towerMat = new T.MeshStandardMaterial({ color: COLORS.fake, roughness: 0.45, map: this.stripes });
    this.tower = new T.Mesh(this.boxGeo, this.towerMat);
    this.tower.castShadow = true;
    this.tower.visible = false;
    scene.add(this.tower);

    // The scale from "real" to "fake", in front of the picture.
    this.gauge = new T.Group();
    const gaugeTex = new T.CanvasTexture(canvas(256, 4, (g, w, h) => {
      const grad = g.createLinearGradient(0, 0, w, 0);
      grad.addColorStop(0, '#4fd8c4');
      grad.addColorStop(0.5, '#3a4166');
      grad.addColorStop(1, '#ff6b81');
      g.fillStyle = grad;
      g.fillRect(0, 0, w, h);
    }));
    gaugeTex.colorSpace = T.SRGBColorSpace;
    const track = new T.Mesh(new T.BoxGeometry(GAUGE, 0.16, 0.22), new T.MeshBasicMaterial({ map: gaugeTex }));
    const mid = new T.Mesh(new T.BoxGeometry(0.06, 0.9, 0.06), new T.MeshBasicMaterial({ color: 0xa9b1cf }));
    mid.position.y = 0.3;
    this.markerMat = new T.MeshStandardMaterial({ color: COLORS.fake, emissive: COLORS.fake, emissiveIntensity: 0.5, roughness: 0.3 });
    this.marker = new T.Mesh(new T.SphereGeometry(0.34, 32, 16), this.markerMat);
    this.marker.castShadow = true;
    this.marker.position.y = 0.36;
    this.gauge.add(track, mid, this.marker);
    this.gauge.position.set(0, 0.12, SIZE / 2 + 1.9);
    this.gauge.visible = false;
    scene.add(this.gauge);
  }

  /** The picture as the model sees it: a 256 x 256 canvas, the shape it had before, one pixel to zoom on. */
  setPicture({ image, sx, sy, pixel }) {
    const T = this.T;
    this.photoMat.map?.dispose();
    const tex = new T.CanvasTexture(image);
    tex.colorSpace = T.SRGBColorSpace;
    tex.magFilter = T.NearestFilter; // close up, pixels stay square
    tex.anisotropy = 4;
    this.photoMat.map = tex;
    this.photoMat.needsUpdate = true;
    this.shape = { sx, sy };
    this.pixel = pixel;
    const k = SIZE / 256;
    this.pixelMark.position.x = -SIZE / 2 + (pixel.x + 0.5) * k;
    this.pixelMark.position.y = SIZE / 2 - (pixel.y + 0.5) * k;
    this.rig.visible = true;
    this.setScores(null, null);
  }

  /** Per-cell scores (null before they arrive) and the model's answer {logit, bias, prob}. */
  setScores(grid, result) {
    const T = this.T;
    this.result = result;
    const n = grid ? grid.length : 8;
    this.n = n;
    const cs = SIZE / n;
    let peak = 0;
    if (grid) for (const row of grid) for (const v of row) peak = Math.max(peak, Math.abs(v));
    this.cells = [];
    for (let r = 0; r < n; r += 1) {
      for (let c = 0; c < n; c += 1) {
        const v = grid ? grid[r][c] : 0;
        const a = peak ? Math.abs(v) / peak : 0;
        this.cells.push({
          r, c, v, a,
          x: -SIZE / 2 + (c + 0.5) * cs,
          z: -SIZE / 2 + (r + 0.5) * cs,
          h: 0.1 + 2.9 * a ** 1.2,
          color: v > 0 ? COLORS.fake : COLORS.real,
        });
      }
    }
    this.top = grid ? this.cells.reduce((best, cell) => (cell.a > best.a ? cell : best), this.cells[0]) : null;
    this.hasScores = Boolean(grid);

    for (const mesh of [this.sha, this.spe]) {
      if (!mesh) continue;
      this.scene.remove(mesh);
      mesh.material.dispose();
      mesh.dispose();
    }
    const make = (transparent) => {
      const mesh = new T.InstancedMesh(this.boxGeo, new T.MeshStandardMaterial({
        map: this.stripes, roughness: 0.5, metalness: 0.05, transparent, opacity: 1,
      }), n * n);
      mesh.castShadow = true;
      mesh.instanceMatrix.setUsage(T.DynamicDrawUsage);
      mesh.frustumCulled = false;
      for (let i = 0; i < n * n; i += 1) mesh.setColorAt(i, this.color.set(COLORS.feature));
      mesh.visible = false;
      this.scene.add(mesh);
      return mesh;
    };
    this.sha = make(false);
    this.spe = make(true);

    this.cellGridMat.map?.dispose();
    this.cellGridMat.map = new T.CanvasTexture(canvas(512, 512, (g, w) => {
      g.strokeStyle = 'rgba(241, 243, 251, 0.7)';
      g.lineWidth = 3;
      for (let i = 0; i <= n; i += 1) {
        const p = Math.min(w - 1.5, Math.max(1.5, (i * w) / n));
        g.beginPath(); g.moveTo(p, 0); g.lineTo(p, w); g.stroke();
        g.beginPath(); g.moveTo(0, p); g.lineTo(w, p); g.stroke();
      }
    }));
    this.cellGridMat.needsUpdate = true;
    if (result) {
      const kind = result.prob > 0.5 ? COLORS.fake : COLORS.real;
      this.towerMat.color.set(result.logit > 0 ? COLORS.fake : COLORS.real);
      this.markerMat.color.set(kind);
      this.markerMat.emissive.set(kind);
    }
  }

  /* ---------- camera ---------- */

  /** Camera keys of step k as [time, {pos, tgt}]; each step starts where the one before ended. */
  cameraKeys(k) {
    const px = this.pixel ? -SIZE / 2 + ((this.pixel.x + 0.5) * SIZE) / 256 : 0;
    const py = this.pixel ? PHOTO_Y + SIZE / 2 - ((this.pixel.y + 0.5) * SIZE) / 256 : PHOTO_Y;
    const front = { pos: [0, 4.9, 18], tgt: [0, PHOTO_Y, 0] };
    const zoom = { pos: [px + 0.35, py + 0.2, 1.45], tgt: [px, py, 0] };
    const iso = { pos: [12, 11.5, 15], tgt: [0, 1.4, 0.4] };
    const side = { pos: [15.5, 10, 10.5], tgt: [0, 1.9, 0] };
    const orbitA = { pos: [13.5, 11.5, 11], tgt: [0, 0.9, 0.3] };
    const orbitB = { pos: [4, 13, 17], tgt: [0, 0.9, 0.3] };
    const towerView = { pos: [8.5, 10, 15], tgt: [0, 1.6, 0.8] };
    const finalView = { pos: [0, 9, 18.5], tgt: [0, 1.3, 2.4] };
    return [
      [[0, front], [1.9, front], [3.2, zoom], [5.8, zoom], [6.8, front]],
      [[0, front], [1.5, iso], [7.2, iso]],
      [[0, iso], [1.3, side], [6.2, side]],
      [[0, side], [1.3, orbitA], [7.2, orbitB]],
      [[0, orbitB], [2.6, towerView], [4.3, finalView], [9, finalView]],
    ][k];
  }

  placeCamera(k, t) {
    const keys = this.cameraKeys(k);
    let a = keys[0];
    let b = keys[0];
    for (let i = 0; i < keys.length - 1; i += 1) {
      if (t >= keys[i][0]) { a = keys[i]; b = keys[i + 1]; }
    }
    const m = a === b ? 0 : easeInOut(span(t, a[0], b[0]));
    const tgt = a[1].tgt.map((v, i) => lerp(v, b[1].tgt[i], m));
    const pos = a[1].pos.map((v, i) => lerp(v, b[1].pos[i], m));
    // Narrow screens step back; a drag turns the view around the target. Not while close to a pixel.
    const close = Math.hypot(pos[0] - tgt[0], pos[1] - tgt[1], pos[2] - tgt[2]) < 4;
    const fit = close ? 1 : this.fitK;
    let dx = (pos[0] - tgt[0]) * fit;
    const dy = (pos[1] - tgt[1]) * fit;
    let dz = (pos[2] - tgt[2]) * fit;
    const yaw = close ? 0 : this.yaw;
    const cos = Math.cos(yaw);
    const sin = Math.sin(yaw);
    [dx, dz] = [dx * cos + dz * sin, -dx * sin + dz * cos];
    this.camera.position.set(tgt[0] + dx, tgt[1] + dy, tgt[2] + dz);
    this.camera.lookAt(tgt[0], tgt[1], tgt[2]);
  }

  /* ---------- labels ---------- */

  /**
   * Show label `id` at world point (x, y, z) with this text and opacity, for this frame. Text may
   * carry the formula markup steps.js builds from numbers (<i>, <sub>, <sup>, <span class="eq">).
   */
  tag(id, text, x, y, z, opacity, cls = '') {
    let l = this.labels.get(id);
    if (!l) {
      const node = document.createElement('div');
      node.className = `st-label ${cls}`;
      this.labelLayer.append(node);
      l = { node, pos: new this.T.Vector3(), text: '' };
      this.labels.set(id, l);
    }
    if (l.text !== text) { l.node.innerHTML = text; l.text = text; }
    l.pos.set(x, y, z);
    l.opacity = opacity;
    l.used = true;
  }

  placeLabels() {
    const { w, h } = this;
    for (const l of this.labels.values()) {
      if (!l.used || l.opacity <= 0.01) { l.node.style.visibility = 'hidden'; continue; }
      this.v.copy(l.pos).project(this.camera);
      const x = ((this.v.x + 1) / 2) * w;
      const y = ((1 - this.v.y) / 2) * h;
      l.node.style.visibility = this.v.z < 1 ? 'visible' : 'hidden';
      l.node.style.opacity = l.opacity.toFixed(2);
      l.node.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px) translate(-50%, -50%)`;
    }
  }

  /* ---------- the scene at step k, time t ---------- */

  render(k, t, copy) {
    for (const l of this.labels.values()) l.used = false;
    if (!this.w) return;
    if (!this.rig.visible || k < 0) {
      this.camera.position.set(11, 10.5, 13.5);
      this.camera.lookAt(0, 1, 0);
      this.renderer.render(this.scene, this.camera);
      this.placeLabels();
      return;
    }
    this.placeCamera(k, t);

    // The picture: its own shape, then the model's square; standing until step 2 lays it down.
    const square = k > 0 ? 1 : easeInOut(span(t, 0.9, 1.9));
    this.face.scale.set(lerp(this.shape.sx, 1, square), lerp(this.shape.sy, 1, square), 1);
    const lie = k === 0 ? 0 : k === 1 ? easeInOut(span(t, 0.2, 1.4)) : 1;
    this.rig.rotation.x = (-Math.PI / 2) * lie;
    this.rig.position.y = lerp(PHOTO_Y, FLAT_Y, lie);

    const zoomed = k === 0 ? window01(t, 2.7, 6.2, 0.5) : 0;
    this.pixelGrid.material.opacity = zoomed;
    this.pixelMark.material.opacity = zoomed;
    let grid = 0;
    if (k === 1) grid = span(t, 4.0, 4.6) * 0.8;
    if (k === 2) grid = 0.8;
    if (k === 3) grid = 0.8 - 0.5 * span(t, 0.4, 1.4);
    this.cellGridMat.opacity = grid;
    const dim = k === 3 ? span(t, 0.3, 1.2) : k === 4 ? 1 : 0;
    this.photoMat.color.setScalar(lerp(1, 0.38, dim));

    this.poseLayers(k, t);
    this.poseBeam(k, t);
    this.poseColumns(k, t);
    this.poseTotal(k, t);
    this.poseLabels(k, t, copy);

    this.renderer.render(this.scene, this.camera);
    this.placeLabels();
  }

  poseLayers(k, t) {
    this.layers.forEach((mesh, j) => {
      if (k !== 1) { mesh.visible = false; return; }
      const show = span(t, 1.5 + 0.32 * j, 1.85 + 0.32 * j);
      const fold = easeInOut(span(t, 3.6, 4.4));
      mesh.visible = show > 0 && fold < 1;
      mesh.material.opacity = show * (1 - fold) * 0.95;
      mesh.position.y = lerp(0.8 + 0.72 * j, FLAT_Y + 0.02, fold) - (1 - easeOut(show)) * 0.4;
    });
  }

  beamZ(t) {
    return lerp(-SIZE / 2 - 0.9, SIZE / 2 + 0.9, span(t, 4.4, 6.3));
  }

  poseBeam(k, t) {
    const on = k === 1 ? window01(t, 4.3, 6.5, 0.3) : 0;
    this.beam.visible = on > 0;
    this.beam.material.opacity = on;
    this.beam.position.z = this.beamZ(t);
  }

  poseColumns(k, t) {
    const { sha, spe, dummy, cells } = this;
    const show = k >= 1;
    sha.visible = show;
    spe.visible = show && k <= 2;
    if (!show) return;
    const foot = (SIZE / this.n) * 0.74;
    const half = COL_H / 2;
    const tint = k === 2 ? span(t, 1.0, 2.0) : k > 2 ? 1 : 0;
    const lift = k === 2 ? easeInOut(span(t, 1.3, 2.7)) * 2.6 : 0;
    spe.material.opacity = k === 2 ? 1 - 0.82 * span(t, 4.2, 5.2) : 1;
    const beam = this.beamZ(t);

    cells.forEach((cell, i) => {
      // Step 2: a row rises once the beam has passed over it.
      const rise = k === 1 ? easeOut((beam - cell.z + 0.4) / 1.1) : 1;
      let h1 = half * rise;
      let x = cell.x;
      let z = cell.z;
      let f = foot;
      // Step 4: the shared half takes its score as height and colour, in reading order.
      const grow = this.hasScores ? (k === 3 ? easeOut(span(t, 0.5 + i * 0.022, 1.4 + i * 0.022)) : k > 3 ? 1 : 0) : 0;
      if (grow > 0) h1 = lerp(half, cell.h, grow);
      // Step 5: the cells gather into the middle and become the total.
      if (k === 4 && this.hasScores) {
        const g = easeInOut(span(t, 0.3 + i * 0.012, 1.3 + i * 0.012));
        x = lerp(x, 0, g);
        z = lerp(z, 0, g);
        f = lerp(foot, 0.05, g);
        h1 = lerp(h1, 0.05, g);
      }
      const on = rise > 0.001 && f > 0.06;
      dummy.position.set(x, FLAT_Y + 0.02, z);
      dummy.scale.set(on ? f : 0, on ? Math.max(0.001, h1) : 0, on ? f : 0);
      dummy.updateMatrix();
      sha.setMatrixAt(i, dummy.matrix);
      this.color.set(COLORS.feature).lerp(this.colorB.set(COLORS.sha), tint);
      if (grow > 0) {
        this.colorB.set(cell.color).multiplyScalar(0.35 + 0.65 * cell.a ** 0.7);
        this.color.lerp(this.colorB, grow);
      }
      sha.setColorAt(i, this.color);

      dummy.position.set(cell.x, FLAT_Y + 0.04 + h1 + lift, cell.z);
      dummy.scale.set(rise > 0.001 ? foot : 0, Math.max(0.001, half * rise), rise > 0.001 ? foot : 0);
      dummy.updateMatrix();
      spe.setMatrixAt(i, dummy.matrix);
      spe.setColorAt(i, this.color.set(COLORS.feature).lerp(this.colorB.set(COLORS.spe), tint));
    });
    for (const mesh of [sha, spe]) {
      mesh.instanceMatrix.needsUpdate = true;
      mesh.instanceColor.needsUpdate = true;
    }
  }

  poseTotal(k, t) {
    const r = this.result;
    const towerOn = k === 4 && r && this.hasScores;
    const th = towerOn ? Math.min(7, Math.max(0.35, Math.abs(r.logit) * 0.85)) * easeOut(span(t, 1.1, 2.5)) : 0;
    this.tower.visible = th > 0.01;
    this.tower.scale.set(1.3, Math.max(0.001, th), 1.3);
    this.tower.position.set(0, FLAT_Y + 0.02, 0);
    this.towerHeight = th;

    const g = k === 4 && r ? easeOut(span(t, 3.1, 3.8)) : 0;
    this.gauge.visible = g > 0;
    this.gauge.scale.setScalar(Math.max(0.001, g));
    if (r) this.marker.position.x = lerp(0, -GAUGE / 2 + GAUGE * r.prob, easeInOut(span(t, 3.8, 5.1)));
  }

  poseLabels(k, t, copy) {
    if (k === 0) {
      const sx = lerp(this.shape.sx, 1, easeInOut(span(t, 0.9, 1.9)));
      const sy = lerp(this.shape.sy, 1, easeInOut(span(t, 0.9, 1.9)));
      const size = t < 1.45 ? copy.sizeFrom : copy.sizeTo;
      this.tag('size', size, (-SIZE / 2) * sx + 1.4, PHOTO_Y + (SIZE / 2) * sy + 0.5, 0, window01(t, 0.2, 2.6), 'pill');
      const px = this.pixelMark.position.x;
      const py = PHOTO_Y + this.pixelMark.position.y;
      this.tag('pixel', t < 4.6 ? copy.rgb : copy.norm, px, py + 0.17, 0.02, window01(t, 3.3, 5.9, 0.3), 'pill small');
      this.tag('eqNorm', copy.eqNorm, px, py - 0.2, 0.02, window01(t, 4.6, 6.1, 0.3), 'pill formula');
    }
    if (k === 1) {
      this.layers.forEach((mesh, j) => {
        if (!mesh.visible) return;
        this.tag(`layer${j}`, copy.layers[j], SIZE / 2 + 0.2, mesh.position.y, SIZE / 2, mesh.material.opacity, 'pill small');
      });
      this.tag('grid', copy.grid, -SIZE / 2 + 1, FLAT_Y, SIZE / 2 + 0.8, span(t, 4.2, 4.6), 'pill');
      const last = this.cells.at(-1);
      this.tag('column', copy.column, last.x, COL_H + 0.6, last.z, span(t, 5.6, 6.0), 'pill');
    }
    if (k === 2) {
      this.tag('spe', t < 4.3 ? copy.spe : copy.speOff, 0, COL_H + 3.4, -SIZE / 2, span(t, 1.9, 2.3), 'pill spe');
      this.tag('sha', copy.sha, SIZE / 2 + 0.4, COL_H / 2, SIZE / 2 + 0.4, span(t, 3.1, 3.5), 'pill sha');
    }
    if (k === 3 && this.top) {
      this.tag('eqScore', copy.eqScore, 0, 3.9, -SIZE / 2, span(t, 0.4, 0.8), 'pill formula');
      this.tag('eqSign', copy.eqSign, 0, 0, SIZE / 2 + 1.4, span(t, 1.9, 2.3), 'pill formula');
      this.tag('top', copy.top, this.top.x, this.top.h + 0.7, this.top.z, span(t, 4.7, 5.1), 'pill');
    }
    if (k === 4 && this.result) {
      if (this.hasScores) {
        this.tag('sum', t < 2.0 ? copy.sumA : copy.sumB, 0, (this.towerHeight || 0) + 0.8, 0, span(t, 1.4, 1.8), 'pill big formula');
      }
      const gOp = span(t, 3.4, 3.8);
      const gz = SIZE / 2 + 1.9;
      this.tag('real', copy.real, -GAUGE / 2, 0.15, gz + 0.7, gOp, 'small');
      this.tag('mid', copy.mid, 0, 1.05, gz, gOp, 'small');
      this.tag('fake', copy.fake, GAUGE / 2, 0.15, gz + 0.7, gOp, 'small');
      this.tag('prob', copy.prob, this.marker.position.x, 1.15, gz, span(t, 5.0, 5.4), 'pill');
      this.tag('eqProb', t < 5.0 ? copy.eqProb : copy.eqProb + copy.eqRule, 0, 0.1, gz + 1.7, span(t, 3.9, 4.3), 'pill formula');
    }
  }

  /* ---------- size and drag ---------- */

  resize() {
    const w = this.host.clientWidth;
    const h = this.host.clientHeight;
    if (!w || !h) return;
    this.w = w;
    this.h = h;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    // The caption covers the left and the step bar the bottom: centre the scene in what is left.
    const free = (w - this.insets.left) / w;
    this.fitK = Math.max(1, Math.min(1.9, 1.45 / ((w * free) / h)));
    this.camera.setViewOffset(w, h, -this.insets.left / 2, this.insets.bottom / 2, w, h);
    this.camera.updateProjectionMatrix();
  }

  /** Space taken by overlays, in pixels: the caption on the left, the step bar at the bottom. */
  setInsets(left, bottom) {
    if (left === this.insets.left && bottom === this.insets.bottom) return;
    this.insets = { left, bottom };
    this.resize();
  }

  /** Dragging sideways turns the scene around the point the camera looks at. */
  enableDrag() {
    let from = null;
    const host = this.host;
    host.addEventListener('pointerdown', (e) => {
      if (e.button !== 0 || e.target.closest('button')) return;
      from = { x: e.clientX, yaw: this.yaw };
      this.dragging = true;
      host.setPointerCapture(e.pointerId);
    });
    host.addEventListener('pointermove', (e) => {
      if (!from) return;
      this.yaw = Math.max(-1.2, Math.min(1.2, from.yaw - (e.clientX - from.x) * 0.006));
    });
    const end = () => { from = null; this.dragging = false; };
    host.addEventListener('pointerup', end);
    host.addEventListener('pointercancel', end);
  }

  /** Every frame: once let go, a turned view drifts slowly back to the planned camera. */
  relax(dt) {
    if (!this.dragging) this.yaw *= Math.max(0, 1 - dt * 0.6);
  }
}

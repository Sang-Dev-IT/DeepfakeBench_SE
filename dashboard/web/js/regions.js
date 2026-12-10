// Turn the model's 8x8 evidence map into boxes around the areas that decided the verdict.
// Pure functions, no DOM: tested with `node --test dashboard/tools/regions.test.mjs`.

const MAX_REGIONS = 3;
const LEVEL = 0.4;      // a cell belongs to a region above this fraction of the strongest evidence
const MIN_SHARE = 0.08; // ignore specks holding less than this part of the evidence

/** Bilinear resample of a rows x cols grid to n x n (cell centres, edges clamped). */
export function upsample(grid, n) {
  const rows = grid.length;
  const cols = grid[0].length;
  const out = new Float32Array(n * n);
  const at = (i, j) => grid[Math.min(rows - 1, Math.max(0, i))][Math.min(cols - 1, Math.max(0, j))];
  for (let y = 0; y < n; y += 1) {
    const v = Math.min(rows - 1, Math.max(0, ((y + 0.5) / n) * rows - 0.5));
    const i = Math.floor(v);
    const fy = v - i;
    for (let x = 0; x < n; x += 1) {
      const u = Math.min(cols - 1, Math.max(0, ((x + 0.5) / n) * cols - 0.5));
      const j = Math.floor(u);
      const fx = u - j;
      out[y * n + x] = at(i, j) * (1 - fy) * (1 - fx) + at(i, j + 1) * (1 - fy) * fx
        + at(i + 1, j) * fy * (1 - fx) + at(i + 1, j + 1) * fy * fx;
    }
  }
  return out;
}

/**
 * Areas whose evidence points towards `verdict` ('fake' or 'real'), strongest first.
 * Coordinates are fractions of the image (0..1). `share` is the part of all the evidence
 * for that verdict which the region holds.
 */
export function findRegions(grid, verdict, n = 48) {
  const sign = verdict === 'fake' ? 1 : -1;
  const towards = grid.map((row) => row.map((v) => Math.max(0, sign * v)));
  const field = upsample(towards, n);
  let peak = 0;
  let total = 0;
  for (const v of field) { peak = Math.max(peak, v); total += v; }
  if (peak <= 0) return [];

  const hot = field.map((v) => v >= LEVEL * peak);
  const seen = new Uint8Array(n * n);
  const regions = [];
  for (let start = 0; start < n * n; start += 1) {
    if (!hot[start] || seen[start]) continue;
    const stack = [start];
    seen[start] = 1;
    let sum = 0;
    let [x0, y0, x1, y1] = [n, n, -1, -1];
    while (stack.length) {
      const cell = stack.pop();
      const x = cell % n;
      const y = (cell - x) / n;
      sum += field[cell];
      x0 = Math.min(x0, x); x1 = Math.max(x1, x);
      y0 = Math.min(y0, y); y1 = Math.max(y1, y);
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        const nx = x + dx;
        const ny = y + dy;
        if (nx < 0 || ny < 0 || nx >= n || ny >= n) continue;
        const next = ny * n + nx;
        if (hot[next] && !seen[next]) { seen[next] = 1; stack.push(next); }
      }
    }
    const region = { x0: x0 / n, y0: y0 / n, x1: (x1 + 1) / n, y1: (y1 + 1) / n, share: sum / total };
    region.cx = (region.x0 + region.x1) / 2;
    region.cy = (region.y0 + region.y1) / 2;
    if (region.share >= MIN_SHARE) regions.push(region);
  }
  return regions.sort((a, b) => b.share - a.share).slice(0, MAX_REGIONS);
}

const ROW = ['top', 'center', 'bottom'];
const COL = ['left', '', 'right'];

/** 'top-left', 'top', 'center', 'bottom-right'... on a 3x3 grid over the image. */
export function describePosition({ cx, cy }) {
  const col = cx < 1 / 3 ? 0 : cx < 2 / 3 ? 1 : 2;
  const row = cy < 1 / 3 ? 0 : cy < 2 / 3 ? 1 : 2;
  if (row === 1) return COL[col] || 'center';
  return [ROW[row], COL[col]].filter(Boolean).join('-');
}

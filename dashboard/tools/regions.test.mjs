// node --test dashboard/tools/regions.test.mjs
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { describePosition, findRegions, upsample } from '../web/js/regions.js';

const blank = () => Array.from({ length: 8 }, () => Array(8).fill(0));

test('upsample keeps the corners and stays inside the data range', () => {
  const grid = blank();
  grid[0][0] = 1;
  const big = upsample(grid, 32);
  assert.equal(big.length, 32 * 32);
  assert.ok(big[0] > 0.9);
  assert.ok(big.every((v) => v >= 0 && v <= 1));
});

test('a hot spot in the top-left corner is boxed in the top-left', () => {
  const grid = blank();
  grid[0][0] = 2; grid[0][1] = 1.5; grid[1][0] = 1.5;
  const [region, ...rest] = findRegions(grid, 'fake');
  assert.equal(rest.length, 0);
  assert.ok(region.x0 < 0.05 && region.y0 < 0.05);
  assert.ok(region.x1 < 0.45 && region.y1 < 0.45);
  assert.ok(region.share > 0.6 && region.share <= 1, `share ${region.share}`);
  assert.equal(describePosition(region), 'top-left');
});

test('for a "real" verdict the regions are the ones pointing towards real', () => {
  const grid = blank();
  grid[6][6] = 3;   // towards fake
  grid[1][6] = -2;  // towards real
  const [region] = findRegions(grid, 'real');
  assert.ok(region.y1 < 0.5 && region.x0 > 0.5, JSON.stringify(region));
});

test('nothing points the verdict\'s way: no regions, no invented ones', () => {
  const grid = blank();
  grid[3][3] = -1;
  assert.deepEqual(findRegions(grid, 'fake'), []);
  assert.deepEqual(findRegions(blank(), 'fake'), []);
});

test('separate blobs come back strongest first, shares add up to at most 1', () => {
  const grid = blank();
  grid[1][1] = 1.5; grid[6][6] = 3;
  const regions = findRegions(grid, 'fake');
  assert.equal(regions.length, 2);
  assert.ok(regions[0].share > regions[1].share);
  assert.ok(regions[0].cx > 0.7, 'the stronger blob is bottom-right');
  assert.ok(regions.reduce((s, r) => s + r.share, 0) <= 1.0001);
});

test('at most three regions are reported', () => {
  const grid = blank();
  for (const [i, j] of [[0, 0], [0, 7], [7, 0], [7, 7], [3, 3]]) grid[i][j] = 1;
  assert.equal(findRegions(grid, 'fake').length, 3);
});

test('positions are named on a 3x3 face grid', () => {
  assert.equal(describePosition({ cx: 0.5, cy: 0.5 }), 'center');
  assert.equal(describePosition({ cx: 0.5, cy: 0.1 }), 'top');
  assert.equal(describePosition({ cx: 0.9, cy: 0.9 }), 'bottom-right');
  assert.equal(describePosition({ cx: 0.1, cy: 0.5 }), 'left');
});

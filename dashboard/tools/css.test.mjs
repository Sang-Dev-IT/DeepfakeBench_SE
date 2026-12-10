// node --test "dashboard/tools/*.test.mjs"
// Class names are global: a chart helper once reused `.bar`, the header's class, and made the
// header disappear on every page. These tests keep generic names from being hijacked again.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

const css = readFileSync(new URL('../web/css/app.css', import.meta.url), 'utf8');
const js = (name) => readFileSync(new URL(`../web/js/${name}`, import.meta.url), 'utf8');

/** Every rule whose selector list contains `.name` as a whole class (not `.name-x`). */
function rulesFor(name) {
  const whole = new RegExp(`\\.${name}(?![\\w-])`);
  return [...css.matchAll(/([^{}]+)\{([^{}]*)\}/g)]
    .map(([, selector, body]) => ({ selector: selector.trim(), body }))
    .filter((r) => r.selector.split(',').some((s) => whole.test(s)));
}

test('the header class `.bar` is styled only as a header, never hidden or collapsed', () => {
  for (const { selector, body } of rulesFor('bar')) {
    assert.ok(!/transform\s*:/.test(body), `"${selector}" must not transform the header`);
    assert.ok(!/position\s*:\s*absolute/.test(body), `"${selector}" must not take the header out of the flow`);
    assert.ok(!/display\s*:\s*none/.test(body), `"${selector}" must not hide the header`);
  }
});

test('pages keep their controls out of the header, so it stays one line', () => {
  for (const file of ['workflow.js', 'training.js', 'results.js', 'demo.js', 'game.js']) {
    assert.ok(!/querySelector\(\s*['"`]\.bar\b/.test(js(file)), `${file} must not add things to the header`);
  }
});

test('the header element is the only thing that carries the `bar` class', () => {
  for (const file of ['stress.js', 'game.js', 'demo.js', 'results.js', 'training.js']) {
    assert.ok(!/class:\s*['"`]bar[\s'"`]/.test(js(file)), `${file} must not use the header class`);
    assert.ok(!/className\s*=\s*`bar[\s`$]/.test(js(file)), `${file} must not assign the header class`);
  }
});

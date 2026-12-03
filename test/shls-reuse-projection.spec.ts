// A still camera reuses last frame's projection and sort (renderer.ts
// sameAsLastProjection). On an Intel UHD 620 that pair costs ~36 ms over ~10M
// splats on la-sarraz; skipping it while the player stands and looks is what
// keeps the frame-rate loop from cutting the budget, which is what turned the
// far field soft past a few metres.

import { test, expect } from '@playwright/test';
import { sameAsLastProjection } from '../src/render/renderer';

const frame = () => {
  const f = new Float32Array(60);
  for (let k = 0; k < 48; k++) f[k] = (k % 5) - 2 + k * 0.01;
  f[48] = 1920; f[49] = 1080; f[50] = 2607; f[51] = 0.75; f[52] = 2; f[53] = 1 / 255; f[54] = -4.6; f[55] = 0.1;
  return f;
};
const view = (f: Float32Array | null, gen = 3, lastGen = 3, prepared = true) =>
  ({ prepared, lastFrame: f, intervalsGen: gen, lastIntervals: lastGen });

test('an identical frame is reused', () => {
  expect(sameAsLastProjection(view(frame()), frame())).toBe(true);
});

test('a camera settling on a spring, far under a pixel, is reused', () => {
  const g = frame(); g[12] += 1e-6; g[5] *= 1 + 5e-6;
  expect(sameAsLastProjection(view(frame()), g)).toBe(true);
});

test('a real move is not', () => {
  const g = frame(); g[12] += 0.01;
  expect(sameAsLastProjection(view(frame()), g)).toBe(false);
});

test('any change to the viewport, a cull, the clip, the sort range or the count is not', () => {
  for (let k = 48; k < 60; k++) {
    const g = frame(); g[k] += 1;
    expect(sameAsLastProjection(view(frame()), g), `field ${k}`).toBe(false);
  }
});

test('a rebuilt interval list is not, even in the same buffer', () => {
  expect(sameAsLastProjection(view(frame(), 4, 3), frame())).toBe(false);
});

test('a view never projected is not', () => {
  expect(sameAsLastProjection(view(null), frame())).toBe(false);
  expect(sameAsLastProjection(view(frame(), 3, 3, false), frame())).toBe(false);
});

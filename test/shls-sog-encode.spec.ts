// Logic regression: SHLS's own SOG writer (shls/src/sog/encode.ts) against its
// own reader. decode.ts is already pinned attribute for attribute against the
// engine's CPU reader by shls-sog-decode.spec.ts, so a round trip that lands
// back on the input is a round trip through the real format, not through a
// private pair of conventions that happen to agree with each other.
//
// What these guard, in order of what would actually break:
//   1. ORDER. The writer exists because splat-transform's PLY path Morton-sorts
//      (`if (asset.data.reorder ?? true) data.reorderData()`) and a streamed
//      ladder addresses splats by [offset, offset + count) inside a file. A
//      permutation silently repoints every node at other nodes' splats.
//   2. The worst case, not the mean. A codebook placed purely by density left
//      lourmarin's shell with one splat 11.6x the wrong size while the mean
//      error read 3.4e-3.
//   3. The quaternion mode byte, which has four branches and a sign flip.

import { test, expect } from '@playwright/test';
import { decodeSog } from '../src/sog/decode';
import { buildCodebook, encodeSog, nearest, sogLayout, type EncodeInput } from '../src/sog/encode';

function rng(seed: number) {
  let s = seed >>> 0;
  return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 2 ** 32; };
}

/** A scene of `n` splats with a deliberately awkward spread. */
function scene(n: number, seed = 7): EncodeInput {
  const r = rng(seed);
  const position = new Float32Array(n * 3);
  const rotation = new Float32Array(n * 4);
  const logScale = new Float32Array(n * 3);
  const color = new Float32Array(n * 4);
  for (let i = 0; i < n; i++) {
    for (let a = 0; a < 3; a++) position[i * 3 + a] = (r() - 0.5) * 400;
    // Unnormalised on purpose: the writer must normalise.
    for (let k = 0; k < 4; k++) rotation[i * 4 + k] = (r() - 0.5) * 2;
    // A dense body plus a thin wide tail, which is the shape that broke the
    // density-only codebook on real captures.
    for (let k = 0; k < 3; k++) logScale[i * 3 + k] = r() < 0.98 ? -4 + r() * 0.5 : -12 + r() * 15;
    for (let k = 0; k < 3; k++) color[i * 4 + k] = r();
    color[i * 4 + 3] = r();
  }
  return { count: n, position, rotation, logScale, color };
}

const roundTrip = (input: EncodeInput) => {
  const enc = encodeSog(input);
  return decodeSog(enc.meta, enc.images as never);
};

test('the splat at index i decodes back at index i', () => {
  // THE WHOLE REASON THIS MODULE EXISTS. Checked per splat rather than by
  // distribution: identical bounds and identical quantiles is exactly what a
  // permuted file looks like, and that is how the first shell bake passed a
  // bounds check while being wrong.
  const input = scene(900);
  const out = roundTrip(input);
  expect(out.count).toBe(900);
  let worst = 0;
  for (let i = 0; i < 900 * 3; i++) worst = Math.max(worst, Math.abs(input.position[i] - out.position[i]));
  // 16 bits an axis over a 400-unit log-compressed range.
  expect(worst).toBeLessThan(0.05);
});

test('a permutation would be caught, so prove the check can fail', () => {
  // A guard that cannot fail is not a guard. Swapping two splats must break the
  // per-index comparison above while leaving the multiset untouched.
  const input = scene(900);
  const swapped = { ...input, position: input.position.slice() };
  for (let a = 0; a < 3; a++) {
    const t = swapped.position[a];
    swapped.position[a] = swapped.position[500 * 3 + a];
    swapped.position[500 * 3 + a] = t;
  }
  const out = roundTrip(input);
  let worst = 0;
  for (let i = 0; i < 900 * 3; i++) worst = Math.max(worst, Math.abs(swapped.position[i] - out.position[i]));
  expect(worst).toBeGreaterThan(1);
});

test('rotation survives as a rotation, through all four mode bytes', () => {
  const input = scene(600, 11);
  const out = roundTrip(input);
  let worstDeg = 0;
  for (let i = 0; i < 600; i++) {
    let dot = 0, len = 0;
    for (let k = 0; k < 4; k++) {
      dot += input.rotation[i * 4 + k] * out.rotation[i * 4 + k];
      len += input.rotation[i * 4 + k] ** 2;
    }
    // q and -q are the same rotation, so the angle is what must be preserved.
    const c = Math.min(1, Math.abs(dot) / Math.sqrt(len));
    worstDeg = Math.max(worstDeg, (2 * Math.acos(c) * 180) / Math.PI);
  }
  expect(worstDeg).toBeLessThan(1.5);
  // Across 600 random quaternions every branch of the switch should be taken.
  const allModes = new Set(Array.from(encodeSog(input).images.quats.data.filter((_, i) => i % 4 === 3)));
  expect([...allModes].every((m) => m >= 252 && m <= 255)).toBe(true);
  expect(allModes.size).toBe(4);
});

test('opacity and colour come back where they started', () => {
  const input = scene(800, 3);
  const out = roundTrip(input);
  let worstA = 0, worstRgb = 0;
  for (let i = 0; i < 800; i++) {
    worstA = Math.max(worstA, Math.abs(input.color[i * 4 + 3] - out.color[i * 4 + 3]));
    for (let k = 0; k < 3; k++) worstRgb = Math.max(worstRgb, Math.abs(input.color[i * 4 + k] - out.color[i * 4 + k]));
  }
  // Opacity is one byte, so half a step is the floor.
  expect(worstA).toBeLessThanOrEqual(1 / 255);
  expect(worstRgb).toBeLessThan(0.02);
});

test('a long tail cannot strand one value far from every level', () => {
  // The lourmarin lesson, as a property. 98% of the data in a narrow band and
  // 2% spread over fifteen log units: a codebook placed only by density serves
  // the band beautifully and the tail not at all.
  const n = 20000;
  const r = rng(5);
  const v = new Float32Array(n);
  for (let i = 0; i < n; i++) v[i] = r() < 0.98 ? -4 + r() * 0.5 : -12 + r() * 15;
  const cb = buildCodebook(v);
  let worst = 0;
  for (let i = 0; i < n; i++) worst = Math.max(worst, Math.abs(v[i] - cb[nearest(cb, v[i])]));
  // The reserved evenly-spaced levels bound this at half their spacing, which
  // over a 15-unit range with 32 levels is about 0.24.
  expect(worst).toBeLessThan(0.3);
});

test('the codebook never leaves the range of its input', () => {
  // THE BUG THIS EXISTS FOR. An earlier version nudged duplicate entries apart
  // by 1e-7 to make the table strictly ascending. That put the top entry just
  // above the largest value in the data, so the encoder could emit a splat
  // fractionally bigger than anything the capture held. la-filature's largest
  // real splat sits exactly on the 20 m ceiling the renderer clamps to, and the
  // shell came back at 20.000000677601832 m. splat-scale-clamp.spec.ts caught
  // it; this spec did not, because it was asserting the wrong invariant.
  for (const seed of [1, 2, 3]) {
    const r = rng(seed);
    const v = new Float32Array(5000);
    for (let i = 0; i < v.length; i++) v[i] = Math.round(r() * 4) / 4;  // heavy duplicates
    const cb = buildCodebook(v);
    const lo = Math.min(...v), hi = Math.max(...v);
    expect(cb.length).toBe(256);
    expect(Math.min(...cb)).toBeGreaterThanOrEqual(lo);
    expect(Math.max(...cb)).toBeLessThanOrEqual(hi);
    // Non-decreasing is the real invariant `nearest` needs; duplicates are
    // allowed and cost one wasted level each.
    for (let i = 1; i < cb.length; i++) expect(cb[i]).toBeGreaterThanOrEqual(cb[i - 1]);
  }
});

test('no encoded scale is larger than the largest scale handed in', () => {
  // THE CONTRACT THE ENCODER ACTUALLY OWNS, and the line between it and the
  // bug next door. A capture pruned to a 20 m ceiling carries exactly ln(20) as
  // a float64 in its codebook; `decodeSog` returns Float32Array and ln(20)
  // rounds UP in float32, so `Math.exp(Math.fround(Math.log(20)))` is
  // 20.000000677601832. That inflation happens BEFORE the encoder and no
  // encoder can undo it, which is why bake-shls-shell.mjs clamps its output
  // back to the range its source metas declare in float64.
  //
  // What IS the encoder's job is never to widen the range it was given. That is
  // what this checks, on data whose maximum repeats often enough to land on a
  // codebook level.
  const n = 4000;
  const r = rng(13);
  const top = Math.fround(Math.log(20));
  const logScale = new Float32Array(n * 3);
  for (let i = 0; i < n * 3; i++) logScale[i] = r() < 0.99 ? -4 + r() * 2 : top;
  const input = {
    count: n,
    position: Float32Array.from({ length: n * 3 }, () => (r() - 0.5) * 100),
    rotation: Float32Array.from({ length: n * 4 }, (_, i) => (i % 4 === 3 ? 1 : 0)),
    logScale,
    color: new Float32Array(n * 4).fill(0.5),
  };
  const enc = encodeSog(input);
  const cb = enc.meta.scales.codebook as number[];
  expect(Math.max(...cb)).toBeLessThanOrEqual(top);
  const out = roundTrip(input);
  for (let i = 0; i < n * 3; i++) expect(out.logScale[i]).toBeLessThanOrEqual(top);
});

test('nearest really returns the nearest, not merely a close one', () => {
  const cb = buildCodebook(Float32Array.from({ length: 4000 }, (_, i) => Math.sin(i) * 10));
  const r = rng(9);
  for (let t = 0; t < 400; t++) {
    const x = (r() - 0.5) * 30;
    const got = nearest(cb, x);
    let best = 0;
    for (let i = 1; i < cb.length; i++) if (Math.abs(cb[i] - x) < Math.abs(cb[best] - x)) best = i;
    expect(Math.abs(cb[got] - x)).toBeCloseTo(Math.abs(cb[best] - x), 10);
  }
});

test('fewer values than levels encodes them exactly', () => {
  const v = Float32Array.from([-3, -1, 0, 2.5, 7]);
  const cb = buildCodebook(v);
  for (const x of v) expect(cb[nearest(cb, x)]).toBeCloseTo(x, 6);
});

test('the texel grid holds every splat', () => {
  for (const n of [1, 2, 255, 256, 257, 254102]) {
    const { width, height } = sogLayout(n);
    expect(width * height).toBeGreaterThanOrEqual(n);
    // Near-square, so no single dimension runs past a texture limit early.
    expect(Math.abs(width - height)).toBeLessThanOrEqual(2);
  }
});

test('a scene with no extent at all does not decode to NaN', () => {
  // Every splat at the same point: the position range has zero width, and
  // dividing by it would strand the whole file at whatever 0/0 produced.
  const n = 16;
  const input: EncodeInput = {
    count: n,
    position: new Float32Array(n * 3).fill(3),
    rotation: Float32Array.from({ length: n * 4 }, (_, i) => (i % 4 === 3 ? 1 : 0)),
    logScale: new Float32Array(n * 3).fill(-2),
    color: new Float32Array(n * 4).fill(0.5),
  };
  const out = roundTrip(input);
  for (let i = 0; i < n * 3; i++) {
    expect(Number.isFinite(out.position[i])).toBe(true);
    expect(out.position[i]).toBeCloseTo(3, 3);
  }
});

test('the written meta declares v2 and names the five images it writes', () => {
  // A reader picks its dequantisation rules off `version`; a v2 file that
  // forgot to say so would be read with v1 ranges and come out wrong.
  const enc = encodeSog(scene(32));
  expect(enc.meta.version).toBe(2);
  expect(enc.meta.means.files).toEqual(['means_l.webp', 'means_u.webp']);
  expect(enc.meta.scales.codebook).toHaveLength(256);
  expect(enc.meta.sh0.codebook).toHaveLength(256);
  expect(enc.meta.count).toBe(32);
  // No null first entry: decode.ts patches those by extrapolation, and a
  // writer that relies on being patched is a writer with a hidden rule.
  expect(enc.meta.scales.codebook?.[0]).not.toBeNull();
  expect(enc.meta.sh0.codebook?.[0]).not.toBeNull();
});

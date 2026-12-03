// Logic regression: the CPU side of the SHLS splat renderer (shls/src/render):
// slices to pool intervals, frustum culling of node boxes, and the pool's
// 8-u32 splat layout. The GPU side (projection, sort, raster) is checked
// against PlayCanvas's picture on real WebGPU by
// shls/bench/renderer/compare.entry.ts, not here.

import { test, expect } from '@playwright/test';
import { slicesToIntervals, frustumPlanesOf, boxInFrustum } from '../src/render/intervals';
import { packForPool } from '../src/render/pack-pool';
import type { DecodedSplats } from '../src/sog/decode';

test('slices become page runs, crossing page boundaries', () => {
  const files = new Map([[7, { pages: [5, 2], count: 150 }]]);
  // Pages of 100: file 7's splats 0-99 in pool page 5, 100-149 in page 2.
  const { pairs, total } = slicesToIntervals([{ file: 7, offset: 80, count: 40 }, { file: 9, offset: 0, count: 10 }], (f) => files.get(f), 100);
  expect(total).toBe(40);
  expect(pairs).toEqual([0, 580, 20, 200]);
});

test('a slice is clipped to its file', () => {
  const files = new Map([[1, { pages: [0], count: 50 }]]);
  expect(slicesToIntervals([{ file: 1, offset: 40, count: 30 }], (f) => files.get(f), 100)).toEqual({ pairs: [0, 40], total: 10 });
});

/** Column-major perspective (fov 90, aspect 1, near 1, far 100, depth 0..1), camera at origin looking -z. */
function proj(): number[] {
  const n = 1, f = 100;
  return [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, f / (n - f), -1, 0, 0, (n * f) / (n - f), 0];
}

test('boxes in front are kept, behind and beside are culled', () => {
  const planes = frustumPlanesOf(proj());
  expect(boxInFrustum(planes, [-1, -1, -11, 1, 1, -9])).toBe(true);    // straight ahead
  expect(boxInFrustum(planes, [-1, -1, 9, 1, 1, 11])).toBe(false);     // behind
  expect(boxInFrustum(planes, [50, -1, -11, 52, 1, -9])).toBe(false);  // far to the right at 10 m
  expect(boxInFrustum(planes, [8, -1, -11, 12, 1, -9])).toBe(true);    // straddling the right edge
  expect(boxInFrustum(planes, [-1, -1, -300, 1, 1, -200])).toBe(false); // beyond far
});

test('pool layout: centre, colour, linear scale, rotation xyz with w >= 0', () => {
  const d: DecodedSplats = {
    count: 1, shBands: 0, sh: null,
    position: Float32Array.from([1.5, -2, 3]),
    rotation: Float32Array.from([0.1, 0.2, 0.3, -0.927]),  // w < 0: stored negated
    logScale: Float32Array.from([0, Math.log(2), Math.log(0.5)]),
    color: Float32Array.from([0.25, 0.5, 0.75, 1]),
  };
  const u = packForPool(d);
  const f = new Float32Array(u.buffer);
  expect([f[0], f[1], f[2]]).toEqual([1.5, -2, 3]);
  const half = (h: number) => { const e = (h >> 10) & 31, m = h & 1023, s = h & 0x8000 ? -1 : 1; return e === 0 ? s * m * 2 ** -24 : s * (1 + m / 1024) * 2 ** (e - 15); };
  const lo = (x: number) => half(x & 0xffff), hi = (x: number) => half(x >>> 16);
  expect([lo(u[3]), hi(u[3]), lo(u[4]), hi(u[4])]).toEqual([0.25, 0.5, 0.75, 1]);
  expect([lo(u[5]), hi(u[5]), lo(u[6])]).toEqual([1, 2, 0.5]);
  expect(hi(u[6])).toBeCloseTo(-0.1, 3);
  expect(lo(u[7])).toBeCloseTo(-0.2, 3);
  expect(hi(u[7])).toBeCloseTo(-0.3, 3);
});

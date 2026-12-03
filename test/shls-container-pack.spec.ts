// Logic regression: packing SHLS-decoded splats for PlayCanvas's default
// GSplatContainer format (shls/src/adapters/pack.ts).
//
// Pinned here: the float -> half conversion (exact values, rounding to
// nearest even, overflow to infinity, tiny values to subnormals / zero);
// rotation stored w first (the order the engine's quatToMat3 reads, verified
// on real WebGPU by shls/bench/runtime-sim/container-check.entry.ts: 58.7 dB
// against the engine's own SOG loader, 19.9 dB in the docs' xyzw order);
// scale stored linear; slices copied four values a splat.

import { test, expect } from '@playwright/test';
import { toHalf, packForContainer, copySlice } from '../src/adapters/pack';
import type { DecodedSplats } from '../src/sog/decode';

/** Half -> float, the reference. */
function fromHalf(h: number): number {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const m = h & 0x3ff;
  if (e === 0) return s * m * 2 ** -24;
  if (e === 31) return m ? NaN : s * Infinity;
  return s * (1 + m / 1024) * 2 ** (e - 15);
}

test('half conversion: exact values, rounding, range', () => {
  for (const v of [0, 1, -1, 0.5, 2, 1024, -0.25, 65504]) expect(fromHalf(toHalf(v))).toBe(v);
  expect(toHalf(2 ** -24)).toBe(1);            // smallest subnormal
  expect(toHalf(1e-9)).toBe(0);                  // underflows to zero
  expect(fromHalf(toHalf(70000))).toBe(Infinity); // overflow
  expect(fromHalf(toHalf(1 + 1 / 2048))).toBe(1);             // tie rounds to even
  expect(fromHalf(toHalf(1 + 3 / 2048))).toBe(1 + 2 / 1024);
  for (let i = 0; i < 1000; i++) {
    const v = (Math.random() - 0.5) * 200;
    expect(Math.abs(fromHalf(toHalf(v)) - v)).toBeLessThanOrEqual(Math.abs(v) * 2 ** -11 + 1e-7);
  }
});

test('packing: rotation w first, scale linear, colour straight', () => {
  const d: DecodedSplats = {
    count: 1, shBands: 0, sh: null,
    position: Float32Array.from([1, 2, 3]),
    rotation: Float32Array.from([0.1, 0.2, 0.3, 0.9]), // x, y, z, w
    logScale: Float32Array.from([0, Math.log(2), Math.log(0.5)]),
    color: Float32Array.from([0.25, 0.5, 0.75, 1]),
  };
  const p = packForContainer(d);
  expect(Array.from(p.center)).toEqual([1, 2, 3, 0]);
  expect(Array.from(p.rotation).map(fromHalf).map((v) => +v.toFixed(3))).toEqual([0.9, 0.1, 0.2, 0.3]);
  expect(Array.from(p.scale).map(fromHalf)).toEqual([1, 2, 0.5, 0]);
  expect(Array.from(p.color).map(fromHalf)).toEqual([0.25, 0.5, 0.75, 1]);
});

test('slices copy four values a splat', () => {
  const src = { count: 3, center: Float32Array.from({ length: 12 }, (_, i) => i), color: new Uint16Array(12).map((_, i) => i), scale: new Uint16Array(12), rotation: new Uint16Array(12) };
  const dst = { count: 2, center: new Float32Array(8), color: new Uint16Array(8), scale: new Uint16Array(8), rotation: new Uint16Array(8) };
  copySlice(src, 1, 2, dst, 0);
  expect(Array.from(dst.center)).toEqual([4, 5, 6, 7, 8, 9, 10, 11]);
});

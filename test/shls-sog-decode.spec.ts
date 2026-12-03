// Logic regression: SHLS's own SOG decoder (shls/src/sog/decode.ts) against
// the engine's CPU reader, GSplatSogIterator in playcanvas 2.21.4 (reached
// through the exported GSplatSogData's createIter, fed the same raw bytes).
//
// Random bytes for every image, both format versions, with and without SH, a
// codebook with a null first entry: every attribute must match the engine's
// to float precision. If an engine upgrade changes the format, this is where
// it shows.

import { test, expect } from '@playwright/test';
import * as pc from 'playcanvas';
import { decodeSog, decodeSogPositions, sogImageFiles, type SogImages, type SogMeta } from '../src/sog/decode';

function rng(seed: number) {
  let s = seed >>> 0;
  return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 2 ** 32; };
}
function image(r: () => number, width: number, height: number, fix?: (px: Uint8Array, i: number) => void) {
  const data = new Uint8Array(width * height * 4);
  for (let i = 0; i < data.length; i++) data[i] = Math.floor(r() * 256);
  if (fix) for (let i = 0; i < width * height; i++) fix(data, i);
  return { data, width, height };
}
function codebook(r: () => number, nullFirst: boolean): Array<number | null> {
  const cb: Array<number | null> = [];
  for (let i = 0; i < 256; i++) cb.push(-3 + r() * 6);
  if (nullFirst) cb[0] = null;
  return cb;
}

function makeCase(seed: number, version: 1 | 2, shBands: 0 | 1 | 2 | 3) {
  const r = rng(seed);
  const w = 16, h = 8, count = 120;
  const meta: SogMeta = {
    version, count,
    means: { mins: [-4, -2, -6], maxs: [5, 3, 4], files: ['means_l.webp', 'means_u.webp'] },
    scales: version === 2 ? { codebook: codebook(r, true), files: ['scales.webp'] } : { mins: [-7, -6, -8], maxs: [1, 0.5, 2], files: ['scales.webp'] },
    quats: { files: ['quats.webp'] },
    sh0: version === 2 ? { codebook: codebook(r, false), files: ['sh0.webp'] } : { mins: [-2, -2, -2, -5], maxs: [2, 2, 2, 5], files: ['sh0.webp'] },
  };
  const img: SogImages = {
    means_l: image(r, w, h), means_u: image(r, w, h),
    // The alpha byte is 252 + which component was dropped.
    quats: image(r, w, h, (px, i) => { px[i * 4 + 3] = 252 + (i % 4); }),
    scales: image(r, w, h), sh0: image(r, w, h),
  };
  if (shBands > 0) {
    const cw = ({ 1: 192, 2: 512, 3: 960 } as Record<number, number>)[shBands] as number;
    meta.shN = version === 2 ? { codebook: codebook(r, true), files: ['shN_centroids.webp', 'shN_labels.webp'] } : { mins: -1.5, maxs: 1.5, files: ['shN_centroids.webp', 'shN_labels.webp'] };
    img.sh_centroids = image(r, cw, 4);
    // Labels index 64 palettes per centroid row, 4 rows.
    img.sh_labels = image(r, w, h, (px, i) => { const n = Math.floor(r() * 256); px[i * 4] = n & 255; px[i * 4 + 1] = n >> 8; });
  }
  return { meta, img, shBands };
}

/** The engine's own reader over the same bytes. */
function engineRead(meta: SogMeta, img: SogImages, shBands: number) {
  const data = Object.create((pc as unknown as { GSplatSogData: { prototype: object } }).GSplatSogData.prototype) as Record<string, unknown>;
  data.meta = JSON.parse(JSON.stringify(meta));
  data.shBands = shBands;
  const tex = (i?: { data: Uint8Array | Uint8ClampedArray; width: number }) => (i ? { _levels: [i.data], width: i.width } : undefined);
  data.means_l = tex(img.means_l); data.means_u = tex(img.means_u); data.quats = tex(img.quats);
  data.scales = tex(img.scales); data.sh0 = tex(img.sh0);
  data.sh_labels = tex(img.sh_labels); data.sh_centroids = tex(img.sh_centroids);
  (data as { _patchCodebooks(): void })._patchCodebooks();
  const p = new pc.Vec3(), q = new pc.Quat(), s = new pc.Vec3(), c = new pc.Vec4();
  const sh = shBands > 0 ? new Float32Array(45) : null;
  const iter = (data as { createIter(...a: unknown[]): { read(i: number): void } }).createIter(p, q, s, c, sh);
  return { read: (i: number) => { iter.read(i); return { p, q, s, c, sh }; } };
}

const close = (a: number, b: number) => Math.abs(a - b) <= 1e-5 * Math.max(1, Math.abs(b));

for (const version of [1, 2] as const) {
  for (const bands of [0, 1, 3] as const) {
    test(`v${version}, ${bands} SH bands: every attribute matches the engine`, () => {
      const { meta, img, shBands } = makeCase(version * 10 + bands, version, bands);
      const ours = decodeSog(meta, img);
      expect(ours.shBands).toBe(shBands);
      const ref = engineRead(meta, img, shBands);
      let bad = 0;
      for (let i = 0; i < meta.count; i++) {
        const e = ref.read(i);
        const want = [e.p.x, e.p.y, e.p.z, e.q.x, e.q.y, e.q.z, e.q.w, e.s.x, e.s.y, e.s.z, e.c.x, e.c.y, e.c.z, e.c.w];
        const got = [...ours.position.slice(i * 3, i * 3 + 3), ...ours.rotation.slice(i * 4, i * 4 + 4),
          ...ours.logScale.slice(i * 3, i * 3 + 3), ...ours.color.slice(i * 4, i * 4 + 4)];
        want.forEach((v, k) => { if (!close(got[k], v)) bad++; });
        if (e.sh) for (let k = 0; k < 45; k++) if (!close(ours.sh![i * 45 + k], e.sh[k])) bad++;
      }
      expect(bad).toBe(0);
    });
  }
}

test('positions alone decode the same as the full decode', () => {
  const { meta, img } = makeCase(7, 2, 0);
  expect(Array.from(decodeSogPositions(meta, img.means_l, img.means_u))).toEqual(Array.from(decodeSog(meta, img).position));
});

test('the images a meta.json names, by role', () => {
  const { meta } = makeCase(9, 2, 1);
  expect(sogImageFiles(meta)).toEqual({
    means_l: 'means_l.webp', means_u: 'means_u.webp', quats: 'quats.webp', scales: 'scales.webp',
    sh0: 'sh0.webp', sh_centroids: 'shN_centroids.webp', sh_labels: 'shN_labels.webp',
  });
});

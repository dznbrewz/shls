// SOG v2 written by SHLS itself: per-splat attributes in, meta.json plus the
// raw RGBA bytes of its images out. The exact inverse of decode.ts, and checked
// against it.
//
// WHY OWN IT. Reading SOG was stage 1; writing it is what stage 4 (our own
// format and bake) needs, and the first thing that needed it was the level-pure
// shell. The obvious shortcut was to hand the splats to splat-transform as a
// PLY and let it encode, but its PLY path runs
//
//     if (asset.data.reorder ?? true) { data.reorderData(); }
//     reorderData() { this.reorder(this.calcMortonOrder()); }
//
// so a plain PLY comes back Morton-sorted with no CLI flag to stop it. A
// streamed ladder addresses splats by [offset, offset + count) inside a file,
// so a permutation we cannot predict destroys every slice boundary. Encoding it
// here keeps the order the caller chose, which is the whole point.
//
// THE RULES ARE decode.ts's, RUN BACKWARDS. They are not restated here beyond
// what the code shows, because two prose copies of a format drift; decode.ts is
// the one with a spec against the engine's own reader, and
// shls-sog-encode.spec.ts closes the loop by encoding, decoding and comparing.
//
// WHAT IS LOST. Position is 16 bits an axis over the range of the data given,
// so a tighter input range quantises FINER than the file it came from. Scale
// and colour go through 256-entry codebooks built from the data's own
// quantiles. Rotation drops its largest component and stores three bytes. None
// of that is free, which is why encodeSog reports the ranges it chose and the
// bake verifies the round trip instead of assuming it.

import { SH_C0, type SogImage, type SogImages, type SogMeta } from './decode';

export interface EncodeInput {
  count: number;
  /** x, y, z per splat. */
  position: Float32Array;
  /** x, y, z, w per splat; normalised here, so it need not arrive unit. */
  rotation: Float32Array;
  /** Log scale x, y, z per splat. */
  logScale: Float32Array;
  /** r, g, b (0.5 + SH_C0 * dc) and opacity 0..1 per splat. */
  color: Float32Array;
}

export interface EncodedSog {
  meta: SogMeta;
  images: Pick<SogImages, 'means_l' | 'means_u' | 'quats' | 'scales' | 'sh0'>;
  width: number;
  height: number;
}

/** Texel grid for a count: near-square, as the format's readers assume. */
export function sogLayout(count: number): { width: number; height: number } {
  const width = Math.max(1, Math.ceil(Math.sqrt(count)));
  return { width, height: Math.max(1, Math.ceil(count / width)) };
}

const log1pSigned = (p: number) => Math.sign(p) * Math.log(Math.abs(p) + 1);

/**
 * A 256-entry non-decreasing codebook over `values`: quantiles, then Lloyd.
 *
 * QUANTILES ALONE ARE NOT ENOUGH, measured. Seeding by quantile puts every
 * level where the data is dense, which minimises mean error and leaves a long
 * tail badly served: on la-sarraz's shell that was a mean log-scale error of
 * 5e-3 but a worst splat off by 0.996, a 171% size error. This project already
 * fights captures carrying 644 m and 974 m splats, so one mis-sized giant is a
 * visible blob, not a rounding detail.
 *
 * So the quantile seed is refined by Lloyd iterations (1-D k-means), which
 * moves levels into the sparse tail and trades a little mean for a much better
 * worst case. It is run on the sorted values with the cell boundaries at
 * centroid midpoints, so each pass is a single walk rather than a search per
 * value. Deterministic, and it stops early once nothing moves.
 */
export function buildCodebook(
  values: Float32Array | Float64Array | number[], n = 256, passes = 8, uniform = 32,
): number[] {
  const v = Float64Array.from(
    Array.from(values as ArrayLike<number>).filter((x) => Number.isFinite(x)),
  ).sort();
  if (!v.length) return new Array(n).fill(0);
  if (v.length <= n) {
    // Fewer values than levels: the codebook can be exact, so it is.
    // Padded by REPEATING the last value, not by stepping past it. A codebook
    // entry above every input is a value the encoder can emit that the capture
    // never contained; see the note on `nearest`.
    const out = Array.from(v);
    while (out.length < n) out.push(out[out.length - 1]);
    return out;
  }

  // LLOYD ALONE STILL HAS NO WORST-CASE BOUND, measured. Both quantiles and
  // Lloyd place levels by density, so a value sitting alone in a sparse stretch
  // is served by whatever level is nearest, however far that is: lourmarin's
  // shell came out with a worst log-scale error of 2.45, an 11.6x size error on
  // one splat's axis. Mean error said 3.4e-3 and hid it completely.
  //
  // So a slice of the table is spent on levels spaced EVENLY across the whole
  // range. That caps the worst case at half the even spacing no matter how the
  // data is distributed, and costs only the density those levels would have
  // bought. It is the same bargain a mip pyramid makes: give up a little where
  // the data is dense to stop being badly wrong where it is thin.
  const k = Math.max(2, Math.min(n - 2, uniform));
  const lo = v[0], hi = v[v.length - 1];
  let cb = new Float64Array(n - k);
  for (let i = 0; i < cb.length; i++) cb[i] = v[Math.round((i / (cb.length - 1)) * (v.length - 1))];

  const m = cb.length;
  for (let pass = 0; pass < passes; pass++) {
    const sum = new Float64Array(m);
    const cnt = new Float64Array(m);
    // Walk the sorted values once, advancing the cell whenever the value
    // crosses the midpoint between this centroid and the next.
    let c = 0;
    for (let i = 0; i < v.length; i++) {
      while (c < m - 1 && v[i] > (cb[c] + cb[c + 1]) / 2) c++;
      sum[c] += v[i];
      cnt[c]++;
    }
    const next = new Float64Array(m);
    let moved = 0;
    for (let i = 0; i < m; i++) {
      // An empty cell keeps its level rather than collapsing onto a neighbour;
      // collapsing would silently shrink the codebook pass after pass.
      next[i] = cnt[i] > 0 ? sum[i] / cnt[i] : cb[i];
      moved = Math.max(moved, Math.abs(next[i] - cb[i]));
    }
    cb = next;
    if (moved < 1e-9) break;
  }

  const out = Array.from(cb);
  for (let i = 0; i < k; i++) out.push(lo + ((hi - lo) * i) / (k - 1));
  out.sort((a, b) => a - b);
  return out;
}

/**
 * Index of the codebook entry nearest `x`; `cb` must be non-decreasing.
 *
 * NON-DECREASING, NOT STRICTLY ASCENDING, and the difference cost a real
 * regression. An earlier version nudged duplicate entries apart by 1e-7 to make
 * the table strictly ascending, on the belief that the binary search needed it.
 * It does not: with equal neighbours the search still lands on one of them and
 * both are equally near. What the nudge DID do was push the top entry above the
 * largest value in the data, so the encoder could emit a splat very slightly
 * bigger than anything the capture held. la-filature's largest real splat sits
 * at exactly the 20 m ceiling the renderer clamps to, and the shell came back at
 * 20.000000677601832 m, which `splat-scale-clamp.spec.ts` caught.
 *
 * So: duplicates are allowed, they cost one wasted level, and no entry is ever
 * outside [min, max] of the input.
 */
export function nearest(cb: number[], x: number): number {
  let lo = 0, hi = cb.length - 1;
  if (x <= cb[0]) return 0;
  if (x >= cb[hi]) return hi;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (cb[mid] <= x) lo = mid; else hi = mid;
  }
  return x - cb[lo] <= cb[hi] - x ? lo : hi;
}

const img = (width: number, height: number): SogImage =>
  ({ data: new Uint8Array(width * height * 4), width, height });

export function encodeSog(input: EncodeInput): EncodedSog {
  const { count, position, rotation, logScale, color } = input;
  const { width, height } = sogLayout(count);
  const means_l = img(width, height);
  const means_u = img(width, height);
  const quats = img(width, height);
  const scales = img(width, height);
  const sh0 = img(width, height);

  // ── position: log-compressed, then 16 bits an axis over the data's range ──
  const mins = [Infinity, Infinity, Infinity];
  const maxs = [-Infinity, -Infinity, -Infinity];
  const lg = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    for (let a = 0; a < 3; a++) {
      const v = log1pSigned(position[i * 3 + a]);
      lg[i * 3 + a] = v;
      if (v < mins[a]) mins[a] = v;
      if (v > maxs[a]) maxs[a] = v;
    }
  }
  for (let a = 0; a < 3; a++) {
    if (!Number.isFinite(mins[a])) { mins[a] = 0; maxs[a] = 0; }
    // A zero-width axis would divide by zero on the way in and strand every
    // splat at whatever 0/0 produced; widen it so the axis decodes to mins.
    if (maxs[a] === mins[a]) maxs[a] = mins[a] + 1e-6;
  }
  for (let i = 0; i < count; i++) {
    for (let a = 0; a < 3; a++) {
      const n = (lg[i * 3 + a] - mins[a]) / (maxs[a] - mins[a]);
      const q = Math.max(0, Math.min(65535, Math.round(n * 65535)));
      means_l.data[i * 4 + a] = q & 255;
      means_u.data[i * 4 + a] = q >> 8;
    }
    means_l.data[i * 4 + 3] = 255;
    means_u.data[i * 4 + 3] = 255;
  }

  // ── rotation: drop the largest component, which the reader rebuilds ──
  // The reader rebuilds it as a positive square root, so the quaternion is
  // negated when its largest component is negative. q and -q are the same
  // rotation, so nothing is lost by that.
  for (let i = 0; i < count; i++) {
    let x = rotation[i * 4], y = rotation[i * 4 + 1], z = rotation[i * 4 + 2], w = rotation[i * 4 + 3];
    const len = Math.hypot(x, y, z, w) || 1;
    x /= len; y /= len; z /= len; w /= len;
    // decode.ts indexes the dropped component as 0=w, 1=x, 2=y, 3=z.
    const wxyz = [w, x, y, z];
    let k = 0;
    for (let j = 1; j < 4; j++) if (Math.abs(wxyz[j]) > Math.abs(wxyz[k])) k = j;
    if (wxyz[k] < 0) for (let j = 0; j < 4; j++) wxyz[j] = -wxyz[j];
    const keep = wxyz.filter((_, j) => j !== k);
    for (let j = 0; j < 3; j++) {
      const b = Math.round((keep[j] / Math.SQRT2 + 0.5) * 255);
      quats.data[i * 4 + j] = Math.max(0, Math.min(255, b));
    }
    quats.data[i * 4 + 3] = 252 + k;
  }

  // ── scale and colour: one codebook each, from the data's own quantiles ──
  const scaleCb = buildCodebook(logScale.subarray(0, count * 3));
  const dc = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    for (let k = 0; k < 3; k++) dc[i * 3 + k] = (color[i * 4 + k] - 0.5) / SH_C0;
  }
  const sh0Cb = buildCodebook(dc);
  for (let i = 0; i < count; i++) {
    for (let k = 0; k < 3; k++) {
      scales.data[i * 4 + k] = nearest(scaleCb, logScale[i * 3 + k]);
      sh0.data[i * 4 + k] = nearest(sh0Cb, dc[i * 3 + k]);
    }
    scales.data[i * 4 + 3] = 255;
    // v2 opacity is the raw alpha byte, not a logit.
    sh0.data[i * 4 + 3] = Math.max(0, Math.min(255, Math.round(color[i * 4 + 3] * 255)));
  }

  const meta: SogMeta = {
    version: 2,
    count,
    means: { mins, maxs, files: ['means_l.webp', 'means_u.webp'] },
    scales: { codebook: scaleCb, files: ['scales.webp'] },
    quats: { files: ['quats.webp'] },
    sh0: { codebook: sh0Cb, files: ['sh0.webp'] },
  };
  return { meta, images: { means_l, means_u, quats, scales, sh0 }, width, height };
}

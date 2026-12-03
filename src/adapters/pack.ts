// Decoded splats (shls/src/sog/decode.ts) packed into the four streams of
// PlayCanvas's default GSplatContainer format (GSplatFormat.createDefaultFormat):
//
//   dataCenter   RGBA32F  x, y, z, 0
//   dataColor    RGBA16F  r, g, b, opacity   (0.5 + SH_C0 * f_dc; final colour)
//   dataScale    RGBA16F  sx, sy, sz, 0      (LINEAR axis lengths: exp(log))
//   dataRotation RGBA16F  w, x, y, z
//
// ROTATION ORDER. The format's docs say "xyzw", but its read code hands the
// texel straight to getRotation(), and the engine's quatToMat3 reads w from
// the FIRST component (its uncompressed format swizzles .wxyz for that
// reason; its SOG shader builds (d, a, b, c)). So w goes first. Checked by
// rendering one real file through the engine's own SOG loader and through
// this path on the Dawn rig (shls/bench/runtime-sim/container-check.entry.ts).
//
// Only public PlayCanvas API is used by the adapter that calls this; this
// file needs no engine at all.

import type { DecodedSplats } from '../sog/decode';

const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);

/** IEEE half from a float, round to nearest even. */
export function toHalf(v: number): number {
  f32[0] = v;
  const x = u32[0];
  const sign = (x >>> 16) & 0x8000;
  let exp = (x >>> 23) & 0xff;
  let mant = x & 0x7fffff;
  if (exp === 0xff) return sign | 0x7c00 | (mant ? 0x200 : 0);
  exp = exp - 127 + 15;
  if (exp >= 0x1f) return sign | 0x7c00;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant |= 0x800000;
    const shift = 14 - exp;
    let half = mant >> shift;
    const rem = mant & ((1 << shift) - 1);
    const mid = 1 << (shift - 1);
    if (rem > mid || (rem === mid && (half & 1))) half++;
    return sign | half;
  }
  let half = sign | (exp << 10) | (mant >> 13);
  const rem = mant & 0x1fff;
  if (rem > 0x1000 || (rem === 0x1000 && (half & 1))) half++;
  return half;
}

export interface PackedSplats {
  count: number;
  center: Float32Array;   // 4 per splat
  color: Uint16Array;     // 4 halves per splat
  scale: Uint16Array;
  rotation: Uint16Array;
}

export function packForContainer(d: DecodedSplats): PackedSplats {
  const n = d.count;
  const center = new Float32Array(n * 4);
  const color = new Uint16Array(n * 4);
  const scale = new Uint16Array(n * 4);
  const rotation = new Uint16Array(n * 4);
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    center[o] = d.position[i * 3]; center[o + 1] = d.position[i * 3 + 1]; center[o + 2] = d.position[i * 3 + 2];
    for (let k = 0; k < 4; k++) color[o + k] = toHalf(d.color[o + k]);
    for (let k = 0; k < 3; k++) scale[o + k] = toHalf(Math.exp(d.logScale[i * 3 + k]));
    rotation[o] = toHalf(d.rotation[o + 3]);
    rotation[o + 1] = toHalf(d.rotation[o]);
    rotation[o + 2] = toHalf(d.rotation[o + 1]);
    rotation[o + 3] = toHalf(d.rotation[o + 2]);
  }
  return { count: n, center, color, scale, rotation };
}

/** Copy splats [from, from + count) of `src` to `dst` starting at `at`. */
export function copySlice(src: PackedSplats, from: number, count: number, dst: PackedSplats, at: number): void {
  dst.center.set(src.center.subarray(from * 4, (from + count) * 4), at * 4);
  dst.color.set(src.color.subarray(from * 4, (from + count) * 4), at * 4);
  dst.scale.set(src.scale.subarray(from * 4, (from + count) * 4), at * 4);
  dst.rotation.set(src.rotation.subarray(from * 4, (from + count) * 4), at * 4);
}

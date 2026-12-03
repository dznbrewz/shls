// Decoded splats (shls/src/sog/decode.ts) in the SHLS renderer's pool layout,
// 8 u32 a splat (see shaders.ts):
//   0-2 centre xyz (f32)   3 colour r,g (f16)   4 colour b, opacity (f16)
//   5 scale x,y (f16)      6 scale z, rot x      7 rot y, rot z
// Scale is linear (exp of the log scale). The rotation is stored as xyz of the
// unit quaternion with w >= 0 (q and -q are the same rotation); the shader
// rebuilds w = sqrt(1 - |xyz|^2).

import type { DecodedSplats } from '../sog/decode';
import { toHalf } from '../adapters/pack';

export function packForPool(d: DecodedSplats): Uint32Array<ArrayBuffer> {
  const n = d.count;
  const out = new Uint32Array(n * 8);
  const f = new Float32Array(out.buffer);
  const h2 = (a: number, b: number) => (toHalf(a) | (toHalf(b) << 16)) >>> 0;
  for (let i = 0; i < n; i++) {
    const o = i * 8;
    f[o] = d.position[i * 3]; f[o + 1] = d.position[i * 3 + 1]; f[o + 2] = d.position[i * 3 + 2];
    out[o + 3] = h2(d.color[i * 4], d.color[i * 4 + 1]);
    out[o + 4] = h2(d.color[i * 4 + 2], d.color[i * 4 + 3]);
    const sx = Math.exp(d.logScale[i * 3]), sy = Math.exp(d.logScale[i * 3 + 1]), sz = Math.exp(d.logScale[i * 3 + 2]);
    let qx = d.rotation[i * 4], qy = d.rotation[i * 4 + 1], qz = d.rotation[i * 4 + 2];
    if (d.rotation[i * 4 + 3] < 0) { qx = -qx; qy = -qy; qz = -qz; }
    out[o + 5] = h2(sx, sy);
    out[o + 6] = h2(sz, qx);
    out[o + 7] = h2(qy, qz);
  }
  return out;
}

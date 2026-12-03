// SOG (v1 and v2) decoded by SHLS itself: meta.json plus the raw RGBA bytes of
// its images in, per-splat attributes out. No renderer, no image decoder, no
// PlayCanvas.
//
// WHY OWN IT. SOG is the format every streamed town ships in, and until now
// only the engine could read it, on the GPU, inside its own loader. Every
// SHLS decision that needs splat data (bounds, LOD error, what is worth
// fetching, our own renderer) needs it on our side. The format is open (a
// PlayCanvas spec, MIT); this is a transcription of its rules, checked number
// for number against the engine's own CPU reader (GSplatSogIterator in
// playcanvas 2.21.4) by tests/visual/shls-sog-decode.spec.ts.
//
// THE RULES, per splat i (texel i, row-major):
//   position  16 bits per axis, low byte in means_l, high in means_u:
//             n = (u << 8 | l) / 65535, v = mix(mins, maxs, n),
//             p = sign(v) * (exp(|v|) - 1)          (a log-compressed range)
//   rotation  quats.rgb = three components in [-1/sqrt2, 1/sqrt2] as bytes,
//             quats.a - 252 = which component was largest and dropped; it is
//             rebuilt as sqrt(1 - |abc|^2)
//   scale     log scale; v2: codebook[byte], v1: mix(mins, maxs, byte/255)
//   colour    DC colour 0.5 + SH_C0 * f_dc; v2: codebook[byte] and alpha =
//             sh0.a / 255; v1: mix(mins, maxs) and alpha = sigmoid(logit)
//   SH        label = sh_labels.r | sh_labels.g << 8 picks a row of 64
//             palettes in sh_centroids; v2 values via the shN codebook
// A v2 codebook whose first entry is null is patched by extrapolation, as
// the engine does (_patchCodebooks).
//
// The images must be decoded EXACTLY: 8 bits per channel, no colour
// management, no premultiplied alpha (sh0.a is opacity). A 2D canvas
// premultiplies and loses low alphas; decode with an image library, or upload
// straight to a GPU texture.

export interface SogImage {
  /** RGBA, 4 bytes a texel, row-major. */
  data: Uint8Array | Uint8ClampedArray;
  width: number;
  height: number;
}

interface Range { mins: number[]; maxs: number[] }
export interface SogMeta {
  version?: number;
  count: number;
  means: Range & { files: string[] };
  scales: Partial<Range> & { codebook?: Array<number | null>; files: string[] };
  quats: { files: string[] };
  sh0: Partial<Range> & { codebook?: Array<number | null>; files: string[] };
  /** v1 stores one scalar range for every SH value. */
  shN?: { mins?: number | number[]; maxs?: number | number[]; codebook?: Array<number | null>; files: string[]; bands?: number; count?: number };
}

export interface SogImages {
  means_l: SogImage;
  means_u: SogImage;
  quats: SogImage;
  scales: SogImage;
  sh0: SogImage;
  sh_labels?: SogImage;
  sh_centroids?: SogImage;
}

export interface DecodedSplats {
  count: number;
  /** x, y, z per splat. */
  position: Float32Array;
  /** x, y, z, w per splat (unit quaternion). */
  rotation: Float32Array;
  /** Log scale x, y, z per splat (exp for the axis lengths). */
  logScale: Float32Array;
  /** r, g, b (DC colour, 0.5 + SH_C0 * f_dc) and opacity per splat. */
  color: Float32Array;
  /** SH bands carried (0 to 3). */
  shBands: number;
  /** 45 floats per splat (15 coefficients x 3 channels, channel-major), or null. */
  sh: Float32Array | null;
}

export const SH_C0 = 0.28209479177387814;

/** The images a SOG file names, by role, from its meta.json. */
export function sogImageFiles(meta: SogMeta): Record<keyof SogImages, string | undefined> {
  return {
    means_l: meta.means.files[0],
    means_u: meta.means.files[1],
    quats: meta.quats.files[0],
    scales: meta.scales.files[0],
    sh0: meta.sh0.files[0],
    sh_centroids: meta.shN?.files[0],
    sh_labels: meta.shN?.files[1],
  };
}

/** SH bands from the centroids image width (64 palettes x coefficients). */
export function sogShBands(centroidsWidth: number): number {
  return ({ 192: 1, 512: 2, 960: 3 } as Record<number, number>)[centroidsWidth] ?? 0;
}

/** A v2 codebook, with a null first entry extrapolated as the engine does. */
function codebook(cb: Array<number | null> | undefined): Float64Array {
  const out = new Float64Array(256);
  if (!cb) return out;
  for (let i = 0; i < 256; i++) out[i] = cb[i] ?? 0;
  if (cb[0] === null) out[0] = out[1] + (out[1] - out[255]) / 255;
  return out;
}

const lerp = (a: number, b: number, t: number) => a * (1 - t) + b * t;
const unlog = (v: number) => Math.sign(v) * (Math.exp(Math.abs(v)) - 1);

/** Positions only: all LOD and culling need, at a fraction of the work. */
export function decodeSogPositions(meta: SogMeta, means_l: SogImage, means_u: SogImage, count = meta.count): Float32Array {
  const out = new Float32Array(count * 3);
  const { mins, maxs } = meta.means;
  const l = means_l.data;
  const u = means_u.data;
  for (let i = 0; i < count; i++) {
    for (let a = 0; a < 3; a++) {
      const n = ((u[i * 4 + a] << 8) + l[i * 4 + a]) / 65535;
      out[i * 3 + a] = unlog(lerp(mins[a], maxs[a], n));
    }
  }
  return out;
}

export function decodeSog(meta: SogMeta, img: SogImages): DecodedSplats {
  const count = meta.count;
  const v2 = meta.version === 2;
  const position = decodeSogPositions(meta, img.means_l, img.means_u, count);
  const rotation = new Float32Array(count * 4);
  const logScale = new Float32Array(count * 3);
  const color = new Float32Array(count * 4);

  const scaleCb = v2 ? codebook(meta.scales.codebook) : null;
  const sh0Cb = v2 ? codebook(meta.sh0.codebook) : null;
  const q = img.quats.data;
  const s = img.scales.data;
  const c = img.sh0.data;
  const norm = Math.SQRT2;
  for (let i = 0; i < count; i++) {
    const a = (q[i * 4] / 255 - 0.5) * norm;
    const b = (q[i * 4 + 1] / 255 - 0.5) * norm;
    const cc = (q[i * 4 + 2] / 255 - 0.5) * norm;
    const d = Math.sqrt(Math.max(0, 1 - (a * a + b * b + cc * cc)));
    const o = i * 4;
    // x, y, z, w; the dropped (largest) component goes where the mode says.
    switch (q[i * 4 + 3] - 252) {
      case 0: rotation[o] = a; rotation[o + 1] = b; rotation[o + 2] = cc; rotation[o + 3] = d; break;
      case 1: rotation[o] = d; rotation[o + 1] = b; rotation[o + 2] = cc; rotation[o + 3] = a; break;
      case 2: rotation[o] = b; rotation[o + 1] = d; rotation[o + 2] = cc; rotation[o + 3] = a; break;
      case 3: rotation[o] = b; rotation[o + 1] = cc; rotation[o + 2] = d; rotation[o + 3] = a; break;
      default: rotation[o + 3] = 1;
    }
    for (let k = 0; k < 3; k++) {
      logScale[i * 3 + k] = scaleCb
        ? scaleCb[s[i * 4 + k]]
        : lerp(meta.scales.mins![k], meta.scales.maxs![k], s[i * 4 + k] / 255);
      const dc = sh0Cb ? sh0Cb[c[i * 4 + k]] : lerp(meta.sh0.mins![k], meta.sh0.maxs![k], c[i * 4 + k] / 255);
      color[o + k] = 0.5 + dc * SH_C0;
    }
    color[o + 3] = v2
      ? c[i * 4 + 3] / 255
      : 1 / (1 + Math.exp(-lerp(meta.sh0.mins![3], meta.sh0.maxs![3], c[i * 4 + 3] / 255)));
  }

  let sh: Float32Array | null = null;
  const shBands = img.sh_centroids ? sogShBands(img.sh_centroids.width) : 0;
  if (shBands > 0 && img.sh_labels && img.sh_centroids && meta.shN) {
    const coeffs = ({ 1: 3, 2: 8, 3: 15 } as Record<number, number>)[shBands];
    const shCb = v2 ? codebook(meta.shN.codebook) : null;
    const labels = img.sh_labels.data;
    const cent = img.sh_centroids.data;
    const rowStride = img.sh_centroids.width * 4;
    const scalar = (v: number | number[] | undefined) => (Array.isArray(v) ? v[0] : v ?? 0);
    const lo = scalar(meta.shN.mins);
    const hi = scalar(meta.shN.maxs);
    sh = new Float32Array(count * 45);
    for (let i = 0; i < count; i++) {
      const n = labels[i * 4] + (labels[i * 4 + 1] << 8);
      const u = (n % 64) * coeffs;
      const row = Math.floor(n / 64);
      for (let j = 0; j < 3; j++) {
        for (let k = 0; k < coeffs; k++) {
          const byte = cent[(u + k) * 4 + j + row * rowStride];
          sh[i * 45 + j * 15 + k] = shCb ? shCb[byte] : lerp(lo, hi, byte / 255);
        }
      }
    }
  }
  return { count, position, rotation, logScale, color, shBands, sh };
}

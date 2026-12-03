/// <reference types="@webgpu/types" />
// SOG decoded ON THE GPU, straight into the SHLS renderer's pool. The same
// rules as shls/src/sog/decode.ts (checked against PlayCanvas's own reader),
// in a compute shader: the file's images go up as textures, the splats come
// out as pool entries (pack-pool.ts layout), and no CPU copy of the splats
// ever exists.
//
// WHY. In a browser the images must be decoded exactly (8 bits, no colour
// management, no premultiplied alpha: sh0.a is opacity). A 2D canvas
// premultiplies and loses low opacities; createImageBitmap(blob,
// { premultiplyAlpha: 'none', colorSpaceConversion: 'none' }) into
// copyExternalImageToTexture keeps the bytes, and the GPU does the rest. It
// also retires the CPU-side decoded copy (40 bytes a splat, over 1 GB on
// la-sarraz in stage 2).
//
// Spherical harmonics are not decoded here: the shipped towns carry none
// (splat-transform -H 0). A file with shN is refused by the caller.

import type { SogMeta } from '../sog/decode';

const WG = 256;

const decodeWGSL = /* wgsl */ `
struct Params {
  count: u32,
  width: u32,
  version: u32,
  page: u32,
  meansMin: vec4f,
  meansMax: vec4f,
  scalesMin: vec4f,     // v1
  scalesMax: vec4f,
  sh0Min: vec4f,        // v1, w = opacity logit
  sh0Max: vec4f,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var meansL: texture_2d<f32>;
@group(0) @binding(2) var meansU: texture_2d<f32>;
@group(0) @binding(3) var quats: texture_2d<f32>;
@group(0) @binding(4) var scales: texture_2d<f32>;
@group(0) @binding(5) var sh0: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> codebooks: array<f32>;   // [0..255] scales, [256..511] sh0
@group(0) @binding(7) var<storage, read> pages: array<u32>;
@group(0) @binding(8) var<storage, read_write> pool: array<u32>;

const SH_C0: f32 = 0.28209479177387814;

fn bytes(t: texture_2d<f32>, uv: vec2i) -> vec4u {
  return vec4u(round(textureLoad(t, uv, 0) * 255.0));
}
fn unlog(v: vec3f) -> vec3f { return sign(v) * (exp(abs(v)) - 1.0); }

@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let i = gid.x + gid.y * nwg.x * ${WG}u;
  if (i >= p.count) { return; }
  let uv = vec2i(i32(i % p.width), i32(i / p.width));
  let l = bytes(meansL, uv);
  let u = bytes(meansU, uv);
  let n = vec3f(f32((u.x << 8u) + l.x), f32((u.y << 8u) + l.y), f32((u.z << 8u) + l.z)) / 65535.0;
  let centre = unlog(mix(p.meansMin.xyz, p.meansMax.xyz, n));

  let q = bytes(quats, uv);
  let abc = (vec3f(q.xyz) / 255.0 - 0.5) * 1.41421356;
  let d = sqrt(max(0.0, 1.0 - dot(abc, abc)));
  var xyzw: vec4f;
  switch (q.w - 252u) {
    case 0u: { xyzw = vec4f(abc.x, abc.y, abc.z, d); }
    case 1u: { xyzw = vec4f(d, abc.y, abc.z, abc.x); }
    case 2u: { xyzw = vec4f(abc.y, d, abc.z, abc.x); }
    case 3u: { xyzw = vec4f(abc.y, abc.z, d, abc.x); }
    default: { xyzw = vec4f(0.0, 0.0, 0.0, 1.0); }
  }
  if (xyzw.w < 0.0) { xyzw = -xyzw; }

  let s = bytes(scales, uv);
  let c = bytes(sh0, uv);
  var logScale: vec3f;
  var dc: vec3f;
  var opacity: f32;
  if (p.version == 2u) {
    logScale = vec3f(codebooks[s.x], codebooks[s.y], codebooks[s.z]);
    dc = vec3f(codebooks[256u + c.x], codebooks[256u + c.y], codebooks[256u + c.z]);
    opacity = f32(c.w) / 255.0;
  } else {
    logScale = mix(p.scalesMin.xyz, p.scalesMax.xyz, vec3f(s.xyz) / 255.0);
    dc = mix(p.sh0Min.xyz, p.sh0Max.xyz, vec3f(c.xyz) / 255.0);
    opacity = 1.0 / (1.0 + exp(-mix(p.sh0Min.w, p.sh0Max.w, f32(c.w) / 255.0)));
  }
  let color = 0.5 + dc * SH_C0;
  let scale = exp(logScale);

  let o = (pages[i / p.page] * p.page + (i % p.page)) * 8u;
  pool[o] = bitcast<u32>(centre.x);
  pool[o + 1u] = bitcast<u32>(centre.y);
  pool[o + 2u] = bitcast<u32>(centre.z);
  pool[o + 3u] = pack2x16float(color.xy);
  pool[o + 4u] = pack2x16float(vec2f(color.z, opacity));
  pool[o + 5u] = pack2x16float(scale.xy);
  pool[o + 6u] = pack2x16float(vec2f(scale.z, xyzw.x));
  pool[o + 7u] = pack2x16float(xyzw.yz);
}
`;

/** A v2 codebook, with a null first entry extrapolated as the engine does. */
function codebook(cb: Array<number | null> | undefined): Float32Array {
  const out = new Float32Array(256);
  if (!cb) return out;
  for (let i = 0; i < 256; i++) out[i] = cb[i] ?? 0;
  if (cb[0] === null) out[0] = out[1] + (out[1] - out[255]) / 255;
  return out;
}

export interface SogTextures {
  means_l: GPUTexture; means_u: GPUTexture; quats: GPUTexture; scales: GPUTexture; sh0: GPUTexture;
}

export class GpuSogDecoder {
  private device: GPUDevice;
  private pipe: GPUComputePipeline;
  constructor(device: GPUDevice) {
    this.device = device;
    this.pipe = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: decodeWGSL }), entryPoint: 'main' },
    });
  }

  /**
   * Record the decode of one SOG file into `pool` at `pages` (page size
   * `page`). The textures are rgba8unorm, uploaded without premultiplication.
   * Returns buffers to destroy once the work is submitted. `timestampWrites`
   * times the decode pass (gpu-timer.ts).
   */
  encode(enc: GPUCommandEncoder, meta: SogMeta, tex: SogTextures, pool: GPUBuffer, pages: number[], page: number,
    timestampWrites?: GPUComputePassTimestampWrites): GPUBuffer[] {
    const d = this.device;
    if (meta.shN) throw new Error('SHLS GPU decode: spherical harmonics are not supported (bake with -H 0)');
    const params = new ArrayBuffer(16 + 16 * 6);
    const u = new Uint32Array(params);
    const f = new Float32Array(params);
    u[0] = meta.count; u[1] = tex.means_l.width; u[2] = meta.version === 2 ? 2 : 1; u[3] = page;
    f.set(meta.means.mins, 4); f.set(meta.means.maxs, 8);
    if (meta.version !== 2) {
      f.set(meta.scales.mins ?? [0, 0, 0], 12); f.set(meta.scales.maxs ?? [0, 0, 0], 16);
      f.set(meta.sh0.mins ?? [0, 0, 0, 0], 20); f.set(meta.sh0.maxs ?? [0, 0, 0, 0], 24);
    }
    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    const pBuf = d.createBuffer({ size: params.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    d.queue.writeBuffer(pBuf, 0, params);
    const cb = new Float32Array(512);
    if (meta.version === 2) { cb.set(codebook(meta.scales.codebook), 0); cb.set(codebook(meta.sh0.codebook), 256); }
    const cBuf = d.createBuffer({ size: cb.byteLength, usage: S });
    d.queue.writeBuffer(cBuf, 0, cb);
    const pg = Uint32Array.from(pages);
    const pgBuf = d.createBuffer({ size: Math.max(16, pg.byteLength), usage: S });
    d.queue.writeBuffer(pgBuf, 0, pg);
    const bind = d.createBindGroup({
      layout: this.pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: pBuf } },
        { binding: 1, resource: tex.means_l.createView() },
        { binding: 2, resource: tex.means_u.createView() },
        { binding: 3, resource: tex.quats.createView() },
        { binding: 4, resource: tex.scales.createView() },
        { binding: 5, resource: tex.sh0.createView() },
        { binding: 6, resource: { buffer: cBuf } },
        { binding: 7, resource: { buffer: pgBuf } },
        { binding: 8, resource: { buffer: pool } },
      ],
    });
    const pass = enc.beginComputePass({ timestampWrites });
    pass.setPipeline(this.pipe);
    pass.setBindGroup(0, bind);
    const groups = Math.ceil(meta.count / WG);
    const gx = Math.min(groups, 65535);
    pass.dispatchWorkgroups(gx, Math.ceil(groups / gx));
    pass.end();
    return [pBuf, cBuf, pgBuf];
  }
}

/// <reference types="@webgpu/types" />
// The SHLS splat renderer on raw WebGPU: SHLS's own buffers, projection, sort
// and raster. No engine.
//
// WHY. Drawing through PlayCanvas's public containers (stage 2) matched its
// smoothness on a small town but not on la-sarraz: its renderer sizes GPU
// buffers to exact counts and reallocates them as a streamed town grows (the
// projector cache, the radix sort), up to seconds a frame on the Dawn bench,
// and a level switch meant copying slices into a new container. Here:
//   - one splat POOL, sized once (`capacity`), in pages of `PAGE` splats. A
//     resident file is uploaded once; switching a node's level only changes
//     the INTERVAL list (virtual start, pool start), a few KB;
//   - every per-frame buffer (projected splats, keys, values, block sums) is
//     sized once from `capacityVisible`; nothing is reallocated while playing;
//   - the visible count never leaves the GPU: projection counts it, one
//     thread turns it into indirect dispatch and draw arguments.
//
// Per frame: project (cull, 2D covariance, compact, key) -> args -> 5 x
// (histogram, scan, stable scatter) on 20-bit log-distance keys -> draw
// instanced quads back to front, premultiplied. See shaders.ts for the maths.
//
// VIEWS. The main view is the camera the picture is for: sorted, drawn in
// colour, optionally SHADED (a host WGSL stage with its own bind group, for
// light and shadow; the projection then also writes each splat's world centre
// and surface normal). COLOUR views are the same thing for any OTHER camera
// that wants the picture (a rear-view mirror, a sub-viewport): their own
// sorted projection from their own pose, drawn with the same pipelines and
// the same shading group, sized by the caller (a mirror sees a short way, so
// a view a fraction of the main one's size is enough). DEPTH views are for
// passes that only want depth (a lamp's shadow map): projected, never sorted
// (the nearest surviving splat wins by depth test), drawn with depthDrawWGSL.
// Each view owns its interval list, per-frame buffers and draw bind groups,
// so several can be prepared in one submit and drawn in one frame.

import { boxInFrustum, frustumPlanesOf, slicesToIntervals } from './intervals';
import {
  argsWGSL, depthDrawWGSL, drawWGSLFor, histWGSL, projectWGSLFor, reorderWGSL, scanWGSL,
  SCAN_BLOCK, SORT_BITS, SORT_WG_ELEMS, WG,
} from './shaders';
import type { ShlsTimingBatch } from './gpu-timer';

export const PAGE = 1 << 16;
const SPLAT_U32 = 8;
/** Timing span names: the main view's, and an extra colour view's, kept
 *  apart so a rear-view mirror's projection never lands in the main number. */
const MAIN_SPANS = { project: 'ShlsProject', sort: 'ShlsSort' };
const EXTRA_SPANS = { project: 'ShlsExtraProject', sort: 'ShlsExtraSort' };
/** Bytes one splat occupies in the pool. Exported so pool-plan.ts sizes the
 *  pool against the same number the guard below rejects it by. */
export const SPLAT_BYTES = SPLAT_U32 * 4;
/**
 * The SCENE's splat alpha clip, which governs two things: the opacity under
 * which the PROJECTION drops a splat, and the clip a DEPTH draw (a prepass, a
 * lamp's map) renders with. One number because an engine spends one scene-level
 * uniform on both, and 0.3 is that uniform's default.
 *
 * 0.3 RATHER THAN THE FORWARD NUMBER BELOW IS MEASURED, not inherited. The two
 * are an order of magnitude apart and the low one is the one that looks safe:
 * it keeps more of every Gaussian's faint tail, and in a shader that sizes a
 * splat by `log(opacity / clip)` it also inflates the drawn skirt until it pins
 * to the size clamp — about 3.3x the screen area, all of it transparent fringe.
 * Overlapping fringes integrate to a milky veil, thickest wherever coarse-LOD
 * splats are large on screen, which is a whole-scene haze with no single cause
 * visible in the picture. A viewer orbiting one capture never sees it (its
 * splats stay small); standing at eye level inside a streamed town does.
 */
export const DEPTH_ALPHA_CLIP = 0.3;
/**
 * The FORWARD colour draw's own clip, deliberately NOT the number above.
 *
 * An engine keeps these separate (its `alphaClipForward` defaults to 1/255) and
 * the split is the right one: the projection and the depth passes decide which
 * splats EXIST, where dropping a faint tail is a saving; the colour pass
 * decides what the picture looks like, where discarding everything under 0.3
 * would crop every Gaussian at a hard contour and show its quad. So the cull
 * is strict and the picture is not.
 */
export const FORWARD_ALPHA_CLIP = 1 / 255;

/** A host shading stage: WGSL defining shlsShade (see drawWGSLFor) and the
 *  entries of its bind group (group 1), visible to the fragment stage.
 *  `surface: false` when nothing reads the splat's normal (the sun's shadow
 *  alone): the projection then skips the 16 B-per-splat surface buffer and
 *  the draw recovers the centre from its clip position. Default true. */
export interface ShadingStage {
  wgsl: string;
  entries: GPUBindGroupLayoutEntry[];
  surface?: boolean;
}

export interface RendererOpts {
  /** Splats the pool holds (resident, not drawn). */
  capacity: number;
  /** Splats that can be visible in one frame after culling. */
  capacityVisible: number;
  /** Colour target format. */
  format: GPUTextureFormat;
  /** Depth target format to test against, if any. */
  depthFormat?: GPUTextureFormat;
  shading?: ShadingStage;
  /**
   * Per-axis ceiling on a Gaussian's world radius, in metres. 0 or absent for
   * none. Baked into the projection shader, so it is fixed for the renderer's
   * life — see scaleClampWGSL in shaders.ts for what it is worth and why.
   */
  scaleClampM?: number;
}

export interface FrameCamera {
  /** Column-major 4x4: model (the scene's placement), view, projection. */
  model: Float32Array;
  view: Float32Array;
  proj: Float32Array;
  width: number;
  height: number;
  /** Nearest and farthest distance a splat can be at, for the sort keys. */
  minDist: number;
  maxDist: number;
  minPixelSize?: number;
  minContribution?: number;
  /** The DEPTH views' opacity cull (lamps, the prepass). Defaults to
   *  DEPTH_ALPHA_CLIP, the scene number; a host with its own scene value
   *  should pass it. A colour view's projection does not use it. */
  alphaClip?: number;
  /** The colour draw's clip, AND the colour view's projection cull. Defaults
   *  to FORWARD_ALPHA_CLIP — read the note there. */
  alphaClipForward?: number;
  /** Decode gamma colour to linear (the host renders linear / tonemaps). */
  decodeGamma?: boolean;
}

export interface Slice {
  file: number; offset: number; count: number;
  /** min xyz, max xyz in the scene's local frame. With it, a slice whose box
   *  is outside the frustum is left out of the frame before projection (the
   *  bounds test PlayCanvas's renderer does per node; without it every shown
   *  splat is projected, 97% of them for nothing on la-sarraz level 2). */
  bounds?: ArrayLike<number>;
}

export interface PassLayout { colors: GPUTextureFormat[]; depth?: GPUTextureFormat; samples: number }

/** Column-major 4x4 inverse (identity if singular). */
function invert4(m: Float32Array): Float32Array<ArrayBuffer> {
  const o = new Float32Array(16);
  const [a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33] = m;
  const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10;
  const b03 = a01 * a12 - a02 * a11, b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30, b08 = a20 * a33 - a23 * a30;
  const b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
  const det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (!det) { o[0] = o[5] = o[10] = o[15] = 1; return o; }
  const k = 1 / det;
  o[0] = (a11 * b11 - a12 * b10 + a13 * b09) * k;
  o[1] = (a02 * b10 - a01 * b11 - a03 * b09) * k;
  o[2] = (a31 * b05 - a32 * b04 + a33 * b03) * k;
  o[3] = (a22 * b04 - a21 * b05 - a23 * b03) * k;
  o[4] = (a12 * b08 - a10 * b11 - a13 * b07) * k;
  o[5] = (a00 * b11 - a02 * b08 + a03 * b07) * k;
  o[6] = (a32 * b02 - a30 * b05 - a33 * b01) * k;
  o[7] = (a20 * b05 - a22 * b02 + a23 * b01) * k;
  o[8] = (a10 * b10 - a11 * b08 + a13 * b06) * k;
  o[9] = (a01 * b08 - a00 * b10 - a03 * b06) * k;
  o[10] = (a30 * b04 - a31 * b02 + a33 * b00) * k;
  o[11] = (a21 * b02 - a20 * b04 - a23 * b00) * k;
  o[12] = (a11 * b07 - a10 * b09 - a12 * b06) * k;
  o[13] = (a00 * b09 - a01 * b07 + a02 * b06) * k;
  o[14] = (a31 * b01 - a30 * b03 - a32 * b00) * k;
  o[15] = (a20 * b03 - a21 * b01 + a22 * b00) * k;
  return o;
}

function mul(a: Float32Array, b: Float32Array): Float32Array {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    let s = 0;
    for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
    o[c * 4 + r] = s;
  }
  return o;
}

/** One camera's per-frame buffers. */
class View {
  readonly frame: GPUBuffer;
  readonly draw: GPUBuffer;
  readonly cap: GPUBuffer;
  intervals: GPUBuffer;
  intervalCap = 0;
  intervalCount = 0;
  totalActive = 0;
  visibleKey = '';
  culled = 0;
  readonly projected: GPUBuffer;
  readonly surface: GPUBuffer | null;
  readonly keysA: GPUBuffer | null; readonly keysB: GPUBuffer | null;
  readonly valsA: GPUBuffer | null; readonly valsB: GPUBuffer | null;
  readonly blockSums: GPUBuffer | null;
  readonly totals: GPUBuffer | null;
  readonly counter: GPUBuffer;
  readonly args: GPUBuffer;
  groups: Record<string, GPUBindGroup> = {};
  groupsFor: GPUBuffer | null = null;
  /** Sorted order after the last prepare (which ping-pong buffer holds it). */
  sortedVals: GPUBuffer | null = null;
  prepared = false;
  /** The colour draw's bind group per pipeline, valid while sortedVals is
   *  the buffer they were built on (drawGroupsFor). */
  drawGroups = new Map<GPURenderPipeline, GPUBindGroup>();
  drawGroupsFor: GPUBuffer | null = null;
  /** What the draw uniform currently says about gamma decode: prepare()'s
   *  answer, or a host's per-pass override (see drawInPass). */
  decodeGamma = false;
  /** The frame uniform the last projection ran with, and the interval list it
   *  read. See sameAsLastProjection. */
  lastFrame: Float32Array | null = null;
  /** Bumped on every interval rebuild, which usually rewrites the SAME buffer
   *  in place, so the buffer's identity cannot say the content moved. */
  intervalsGen = 0;
  lastIntervals = -1;

  constructor(device: GPUDevice, readonly capacityVisible: number, readonly sorted: boolean, surface: boolean) {
    const S = GPUBufferUsage.STORAGE, CD = GPUBufferUsage.COPY_DST, CS = GPUBufferUsage.COPY_SRC;
    const buf = (size: number, usage: number) => device.createBuffer({ size: Math.max(16, size), usage });
    const V = capacityVisible;
    this.frame = buf(240, GPUBufferUsage.UNIFORM | CD);
    // 48 B of viewport/clip/gamma, then the view's inverse view-projection.
    this.draw = buf(112, GPUBufferUsage.UNIFORM | CD);
    this.cap = buf(16, GPUBufferUsage.UNIFORM | CD);
    device.queue.writeBuffer(this.cap, 0, new Uint32Array([V, 0, 0, 0]));
    this.intervals = buf(16, S | CD);
    this.projected = buf(V * 32, S);
    this.surface = surface ? buf(V * 16, S) : null;
    const maxWgs = Math.ceil(V / SORT_WG_ELEMS);
    this.keysA = sorted ? buf(V * 4, S) : null; this.keysB = sorted ? buf(V * 4, S) : null;
    this.valsA = sorted ? buf(V * 4, S) : null; this.valsB = sorted ? buf(V * 4, S) : null;
    this.blockSums = sorted ? buf(maxWgs * 16 * 4, S) : null;
    this.totals = sorted ? buf(Math.ceil((maxWgs * 16) / SCAN_BLOCK) * 4 + 4, S) : null;
    this.counter = buf(16, S | CD | CS);
    this.args = buf(64, S | GPUBufferUsage.INDIRECT | CS);
  }

  destroy(): void {
    for (const b of [this.frame, this.draw, this.cap, this.intervals, this.projected, this.surface, this.keysA, this.keysB,
      this.valsA, this.valsB, this.blockSums, this.totals, this.counter, this.args]) b?.destroy();
  }
}

/** A depth-only view (see VIEWS above). Opaque to callers. */
export interface ShlsDepthView { readonly capacityVisible: number }
/** A colour view for a camera other than the main one (see VIEWS above).
 *  Opaque to callers. */
export interface ShlsColourView { readonly capacityVisible: number }

/**
 * Is this frame's projection uniform the one the view's buffers were last
 * computed from, closely enough that the picture cannot tell?
 *
 * Matrices within 1e-5 of each other (relative, floor 1): a follow camera
 * settling on a spring never lands bit-for-bit, and at that size the largest
 * shift is far under a hundredth of a pixel. Everything else — viewport,
 * focal, the two culls, the clip, the sort range, the splat count, the
 * interval list itself — must match exactly. A view that has never been
 * projected never matches.
 */
export function sameAsLastProjection(
  v: { prepared: boolean; lastFrame: Float32Array | null; lastIntervals: number; intervalsGen: number },
  f: Float32Array,
): boolean {
  const last = v.lastFrame;
  if (!v.prepared || !last || last.length !== f.length || v.lastIntervals !== v.intervalsGen) return false;
  for (let k = 0; k < 48; k++) {
    if (Math.abs(f[k] - last[k]) > 1e-5 * Math.max(1, Math.abs(last[k]))) return false;
  }
  for (let k = 48; k < f.length; k++) {
    if (f[k] !== last[k] && !(Number.isNaN(f[k]) && Number.isNaN(last[k]))) return false;
  }
  return true;
}

export class ShlsSplatRenderer {
  /** Frames whose projection and sort were reused (see sameAsLastProjection). */
  reusedFrames = 0;
  readonly capacity: number;
  readonly capacityVisible: number;
  private device: GPUDevice;
  private pool: GPUBuffer;
  private freePages: number[] = [];
  private files = new Map<number, { pages: number[]; count: number }>();
  private slices: Slice[] = [];
  private main: View;
  private depthViews = new Set<View>();
  private colourViews = new Set<View>();
  /** Splats in shown slices / in slices inside the frustum, last frame. */
  shownSplats = 0;
  culledSplats = 0;
  private shiftUniforms: GPUBuffer[] = [];
  private pipes: Record<string, GPUComputePipeline> = {};
  private drawPipe: GPURenderPipeline;
  private readonly shading: ShadingStage | null;
  /** Shaded AND something reads the per-splat surface (lamps). */
  private readonly surfaceOn: boolean;
  /** Group 1 of the shaded draw, for the host to build its bind group. */
  readonly shadingLayout: GPUBindGroupLayout | null = null;
  private drawGroup0Layout: GPUBindGroupLayout | null = null;
  /** Visible splats last frame, if read back (see stats). */
  lastVisible = 0;

  constructor(device: GPUDevice, o: RendererOpts) {
    this.device = device;
    this.capacity = Math.ceil(o.capacity / PAGE) * PAGE;
    this.capacityVisible = Math.min(o.capacityVisible, this.capacity);
    const limit = device.limits.maxStorageBufferBindingSize;
    const poolBytes = this.capacity * SPLAT_U32 * 4;
    if (poolBytes > limit || this.capacityVisible * 32 > limit) {
      throw new Error(`SHLS renderer: pool ${poolBytes} B or projected ${this.capacityVisible * 32} B exceeds this device's storage binding limit ${limit} B`);
    }
    this.shading = o.shading ?? null;
    this.surfaceOn = !!this.shading && this.shading.surface !== false;
    this.pool = device.createBuffer({ size: Math.max(16, poolBytes), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    for (let p = this.capacity / PAGE - 1; p >= 0; p--) this.freePages.push(p);
    for (let s = 0; s < SORT_BITS; s += 4) {
      const u = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(u, 0, new Uint32Array([s, s === 0 ? 1 : 0, 0, 0]));
      this.shiftUniforms.push(u);
    }
    this.main = new View(device, this.capacityVisible, true, this.surfaceOn);

    const comp = (code: string, entryPoint = 'main') =>
      device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint } });
    // BOTH VIEWS GET THE SAME SIZE CEILING: a depth prepass projected from
    // unclamped splats writes depth for geometry the colour pass no longer
    // draws, which is an occluder nothing can be seen through.
    const scaleClampM = o.scaleClampM ?? 0;
    this.pipes.project = comp(projectWGSLFor({ keys: true, surface: this.surfaceOn, scaleClampM }));
    this.pipes.projectDepth = comp(projectWGSLFor({ keys: false, surface: false, scaleClampM }));
    this.pipes.args = comp(argsWGSL);
    this.pipes.hist = comp(histWGSL);
    this.pipes.blockScan = comp(scanWGSL, 'blockScan');
    this.pipes.totalsScan = comp(scanWGSL, 'totalsScan');
    this.pipes.addTotals = comp(scanWGSL, 'addTotals');
    this.pipes.reorder = comp(reorderWGSL);
    if (this.shading) {
      const V = GPUShaderStage.VERTEX, F = GPUShaderStage.FRAGMENT;
      const ro = { type: 'read-only-storage' as const };
      this.drawGroup0Layout = device.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: V | F, buffer: { type: 'uniform' } },
          { binding: 1, visibility: V, buffer: ro },
          { binding: 2, visibility: V, buffer: ro },
          ...(this.surfaceOn ? [{ binding: 3, visibility: V, buffer: ro }] : []),
        ],
      });
      this.shadingLayout = device.createBindGroupLayout({ entries: this.shading.entries });
    }
    this.drawPipe = this.colourPipeline({ colors: [o.format], depth: o.depthFormat, samples: 1 });
  }

  /** Upload a file's splats (packed, 8 u32 each, see pack-pool.ts) once. */
  uploadFile(file: number, packed: Uint32Array<ArrayBuffer>): boolean {
    this.freeFile(file);
    const count = packed.length / SPLAT_U32;
    const need = Math.ceil(count / PAGE);
    if (need > this.freePages.length) return false;
    const pages = this.freePages.splice(this.freePages.length - need, need);
    for (let k = 0; k < need; k++) {
      const from = k * PAGE * SPLAT_U32;
      const to = Math.min(packed.length, from + PAGE * SPLAT_U32);
      this.device.queue.writeBuffer(this.pool, pages[k] * PAGE * SPLAT_U32 * 4, packed, from, to - from);
    }
    this.files.set(file, { pages, count });
    return true;
  }

  /** Pages for a file the caller fills itself (GPU decode, gpu-decode.ts).
   *  Returns the page list, or null if the pool is full. */
  allocateFile(file: number, count: number): number[] | null {
    this.freeFile(file);
    const need = Math.ceil(count / PAGE);
    if (need > this.freePages.length) return null;
    const pages = this.freePages.splice(this.freePages.length - need, need);
    this.files.set(file, { pages, count });
    return pages;
  }

  get poolBuffer(): GPUBuffer { return this.pool; }

  freeFile(file: number): void {
    const f = this.files.get(file);
    if (!f) return;
    this.freePages.push(...f.pages);
    this.files.delete(file);
  }

  hasFile(file: number): boolean { return this.files.has(file); }
  get residentSplats(): number { let n = 0; for (const f of this.files.values()) n += f.count; return n; }
  get freeSplats(): number { return this.freePages.length * PAGE; }

  /** What to draw: slices of resident files. Only the interval lists change. */
  setShown(slices: Slice[]): void {
    this.slices = slices;
    let n = 0;
    for (const s2 of slices) n += s2.count;
    this.shownSplats = n;
    this.main.visibleKey = '\u0000';
    for (const v of this.depthViews) v.visibleKey = '\u0000';
    for (const v of this.colourViews) v.visibleKey = '\u0000';
  }

  /** Splats shown (before the frustum cull). */
  get activeSplats(): number { return this.shownSplats; }

  private buildIntervals(view: View, slices: Slice[]): void {
    const { pairs: iv, total } = slicesToIntervals(slices, (f) => this.files.get(f), PAGE);
    view.intervalsGen++;
    view.intervalCount = iv.length / 2;
    view.totalActive = total;
    if (view.intervalCount > view.intervalCap) {
      view.intervals.destroy();
      view.intervalCap = Math.max(view.intervalCount, view.intervalCap * 2, 256);
      view.intervals = this.device.createBuffer({ size: view.intervalCap * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    }
    if (iv.length) this.device.queue.writeBuffer(view.intervals, 0, new Uint32Array(iv));
  }

  /** Slices whose bounds meet the frustum of clip = mvp * local, into the view's intervals. */
  private cull(view: View, mvp: Float32Array): void {
    const planes = frustumPlanesOf(mvp);
    const keep: Slice[] = [];
    const bits: string[] = [];
    let n = 0;
    for (let k = 0; k < this.slices.length; k++) {
      const s2 = this.slices[k];
      const b = s2.bounds;
      if (!b || boxInFrustum(planes, b)) { keep.push(s2); n += s2.count; bits.push(String(k)); }
    }
    view.culled = this.shownSplats - n;
    const key = bits.join(',');
    if (key !== view.visibleKey) {
      view.visibleKey = key;
      this.buildIntervals(view, keep);
    }
  }

  /** Record one frame on its own: prepare, then draw into `target`. With
   *  `timing`, the draw is a span of its own ('ShlsDraw'), which only this
   *  standalone path can have: a draw into a host's pass is inside its number. */
  encode(enc: GPUCommandEncoder, target: GPUTextureView, cam: FrameCamera, depth?: GPUTextureView, timing?: ShlsTimingBatch | null): void {
    this.prepare(enc, cam, timing);
    const rp = enc.beginRenderPass({
      colorAttachments: [{ view: target, loadOp: 'load', storeOp: 'store' }],
      depthStencilAttachment: depth ? { view: depth, depthReadOnly: true } : undefined,
      timestampWrites: timing?.span('ShlsDraw'),
    });
    this.drawWith(rp, this.drawPipe, null);
    rp.end();
  }

  private hostPipes = new Map<string, GPURenderPipeline>();
  private depthPipes = new Map<string, GPURenderPipeline>();
  private drawModule: GPUShaderModule | null = null;
  private depthModule: GPUShaderModule | null = null;

  private colourPipeline(layout: PassLayout): GPURenderPipeline {
    this.drawModule ??= this.device.createShaderModule({ code: drawWGSLFor(this.shading?.wgsl, this.surfaceOn) });
    const pipelineLayout: GPUPipelineLayout | 'auto' = this.shading
      ? this.device.createPipelineLayout({ bindGroupLayouts: [this.drawGroup0Layout!, this.shadingLayout!] })
      : 'auto';
    return this.device.createRenderPipeline({
      layout: pipelineLayout,
      vertex: { module: this.drawModule, entryPoint: 'vs' },
      fragment: {
        module: this.drawModule, entryPoint: 'fs',
        targets: layout.colors.map((format, k) => (k === 0 ? {
          format,
          blend: {
            color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
          },
        } : { format, writeMask: 0 })),
      },
      primitive: { topology: 'triangle-strip' },
      depthStencil: layout.depth ? { format: layout.depth, depthWriteEnabled: false, depthCompare: 'less-equal' } : undefined,
      multisample: { count: layout.samples },
    });
  }

  /**
   * Draw into a render pass someone else has open (a host engine's frame),
   * after prepare() ran for the same camera. `layout` describes that pass's
   * attachments; a pipeline is built once per layout. Splats go to the first
   * colour target, depth-tested but not written. `decodeGamma`, when given,
   * overrides prepare()'s: a host may only know the pass's colour space once
   * the pass is open (PlayCanvas swaps it per pass). The write lands before
   * the host submits the pass, so it applies to this draw. A shaded renderer
   * needs `shadingGroup` (built on shadingLayout); without one it draws
   * nothing. `view` selects a colour view prepared with prepareColour(); the
   * default is the main view.
   */
  drawInPass(pass: GPURenderPassEncoder, layout: PassLayout & { decodeGamma?: boolean }, shadingGroup?: GPUBindGroup | null, view?: ShlsColourView): void {
    if (this.shading && !shadingGroup) return;
    const v = (view as View | undefined) ?? this.main;
    if (layout.decodeGamma !== undefined && layout.decodeGamma !== v.decodeGamma) {
      v.decodeGamma = layout.decodeGamma;
      this.device.queue.writeBuffer(v.draw, 20, new Float32Array([v.decodeGamma ? 1 : 0]));
    }
    const key = `${layout.colors.join('+')}|${layout.depth ?? '-'}|${layout.samples}`;
    let pipe = this.hostPipes.get(key);
    if (!pipe) {
      pipe = this.colourPipeline(layout);
      this.hostPipes.set(key, pipe);
    }
    this.drawWith(pass, pipe, shadingGroup ?? null, v);
  }

  private drawWith(pass: GPURenderPassEncoder, pipe: GPURenderPipeline, shadingGroup: GPUBindGroup | null, v: View = this.main): void {
    if (!v.sortedVals || !v.prepared) return;
    if (v.drawGroupsFor !== v.sortedVals) { v.drawGroups.clear(); v.drawGroupsFor = v.sortedVals; }
    let g = v.drawGroups.get(pipe);
    if (!g) {
      const entries: GPUBindGroupEntry[] = [
        { binding: 0, resource: { buffer: v.draw } },
        { binding: 1, resource: { buffer: v.projected } },
        { binding: 2, resource: { buffer: v.sortedVals } },
      ];
      if (v.surface) entries.push({ binding: 3, resource: { buffer: v.surface } });
      g = this.device.createBindGroup({ layout: this.drawGroup0Layout ?? pipe.getBindGroupLayout(0), entries });
      v.drawGroups.set(pipe, g);
    }
    pass.setPipeline(pipe);
    pass.setBindGroup(0, g);
    if (shadingGroup) pass.setBindGroup(1, shadingGroup);
    pass.drawIndirect(v.args, 16);
  }

  // ── colour views (other cameras that want the picture) ──

  /** A sorted colour view with room for `capacityVisible` projected splats,
   *  shaded iff this renderer is. Costs what the main view costs per splat
   *  (projected + keys + values, ~48 B), so size it for what its camera can
   *  see, not for the whole budget. */
  createColourView(capacityVisible: number): ShlsColourView {
    const v = new View(this.device, Math.min(capacityVisible, this.capacityVisible), true, this.surfaceOn);
    this.colourViews.add(v);
    return v;
  }

  destroyColourView(view: ShlsColourView): void {
    const v = view as View;
    if (!this.colourViews.delete(v)) return;
    v.destroy();
  }

  /** Project and sort for a colour view's camera. Outside any render pass.
   *  With `timing`: spans 'ShlsExtraProject' and 'ShlsExtraSort', so the main
   *  view's numbers stay its own. */
  prepareColour(enc: GPUCommandEncoder, view: ShlsColourView, cam: FrameCamera, timing?: ShlsTimingBatch | null): void {
    this.prepareView(enc, view as View, cam, timing, EXTRA_SPANS);
  }

  // ── depth views ──

  /** A depth-only view with room for `capacityVisible` projected splats. */
  createDepthView(capacityVisible: number): ShlsDepthView {
    const v = new View(this.device, Math.min(capacityVisible, this.capacityVisible), false, false);
    this.depthViews.add(v);
    return v;
  }

  destroyDepthView(view: ShlsDepthView): void {
    const v = view as View;
    if (!this.depthViews.delete(v)) return;
    v.destroy();
  }

  /** Project for a depth view (no sort). Outside any render pass. */
  prepareDepth(enc: GPUCommandEncoder, view: ShlsDepthView, cam: FrameCamera, timing?: ShlsTimingBatch | null): void {
    this.prepareView(enc, view as View, cam, timing);
  }

  /**
   * Draw a view's splats as depth into an open pass whose colour 0 holds
   * linear view depth (an engine prepass, a lamp's shadow map), depth-tested
   * and written. `view` null = the main view (its own camera's prepass).
   */
  drawDepthInPass(pass: GPURenderPassEncoder, view: ShlsDepthView | null, layout: PassLayout): void {
    const v = (view as View | null) ?? this.main;
    if (!v.prepared) return;
    const key = `${layout.colors.join('+')}|${layout.depth ?? '-'}|${layout.samples}`;
    let pipe = this.depthPipes.get(key);
    if (!pipe) {
      this.depthModule ??= this.device.createShaderModule({ code: depthDrawWGSL });
      pipe = this.device.createRenderPipeline({
        layout: 'auto',
        vertex: { module: this.depthModule, entryPoint: 'vs' },
        fragment: {
          module: this.depthModule, entryPoint: 'fs',
          targets: layout.colors.map((format, k) => (k === 0 ? { format } : { format, writeMask: 0 })),
        },
        primitive: { topology: 'triangle-strip' },
        depthStencil: layout.depth ? { format: layout.depth, depthWriteEnabled: true, depthCompare: 'less-equal' } : undefined,
        multisample: { count: layout.samples },
      });
      this.depthPipes.set(key, pipe);
    }
    const gkey = `depthDraw:${key}`;
    let g = v.groups[gkey];
    if (!g) {
      g = this.device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: v.draw } }, { binding: 1, resource: { buffer: v.projected } }],
      });
      v.groups[gkey] = g;
    }
    pass.setPipeline(pipe);
    pass.setBindGroup(0, g);
    pass.drawIndirect(v.args, 16);
  }

  /** Project and sort for this camera. Must run outside any render pass.
   *  With `timing`: spans 'ShlsProject' and 'ShlsSort' (a depth view's
   *  projection is 'ShlsLampProject', a colour view's 'ShlsExtraProject' and
   *  'ShlsExtraSort'). */
  prepare(enc: GPUCommandEncoder, cam: FrameCamera, timing?: ShlsTimingBatch | null): void {
    this.prepareView(enc, this.main, cam, timing, MAIN_SPANS);
    this.culledSplats = this.main.culled;
  }

  private prepareView(enc: GPUCommandEncoder, v: View, cam: FrameCamera, timing: ShlsTimingBatch | null | undefined, spans: { project: string; sort: string } = MAIN_SPANS): void {
    const d = this.device;
    const modelView = mul(cam.view, cam.model);
    const viewProj = mul(cam.proj, cam.view);
    this.cull(v, mul(viewProj, cam.model));
    // The draw's way back from a splat's clip position to its world centre
    // (drawWGSLFor without the surface buffer). Every frame, still camera too.
    d.queue.writeBuffer(v.draw, 48, invert4(viewProj));
    const u = new ArrayBuffer(240);
    const f = new Float32Array(u);
    const i = new Uint32Array(u);
    f.set(modelView, 0); f.set(viewProj, 16); f.set(cam.model, 32);
    f[48] = cam.width; f[49] = cam.height;
    f[50] = cam.width * cam.proj[0];
    f[51] = cam.minPixelSize ?? 2;
    f[52] = cam.minContribution ?? 2;
    // THE PROJECTION'S CULL IS PER VIEW. A colour view keeps every splat the
    // picture can show (the forward clip, 1/255); a depth view (a lamp, a
    // prepass) drops the faint tail (the scene clip, 0.3). That is the engine's
    // own split, read from 2.21.4: sortAndProjectForCamera is handed
    // max(1/255, params.alphaClipForward) for the camera's picture and
    // max(1/255, pickParams.alphaClip) for picking and depth. One number for
    // both here cost 16.5% of la-sarraz's splats in every colour frame (the
    // share under 0.3 opacity) — the captured sky among them, which is how it
    // was noticed: the engine path drew the sky, this path drew the clear
    // colour. Quad size is NOT what this changes: the draw bounds its quad by
    // clipK (see drawWGSLFor), so a faint splat gets a smaller quad, never the
    // 8-sigma skirt the engine's radius factor hands out at 1/255.
    f[53] = v.sorted ? (cam.alphaClipForward ?? FORWARD_ALPHA_CLIP) : (cam.alphaClip ?? DEPTH_ALPHA_CLIP);
    const lmin = Math.log(Math.max(cam.minDist, 1e-3));
    const lmax = Math.log(Math.max(cam.maxDist, cam.minDist * 1.001, 1e-3));
    f[54] = lmin; f[55] = 1 / (lmax - lmin);
    i[56] = v.totalActive; i[57] = Math.max(1, v.intervalCount); i[58] = v.capacityVisible; i[59] = 0;
    // A STILL CAMERA DOES NOT NEED A NEW PROJECTION. Projection and sort run
    // over every active splat — ~10M on la-sarraz at its budget, measured at
    // ~21 ms + ~15-20 ms a frame on an Intel UHD 620 — and both are a pure
    // function of this uniform, the pool and the interval list. When none of
    // them moved, last frame's projected, sorted buffers are still exactly
    // right, so the frame is the draw alone. That is what keeps the frame-rate
    // loop from cutting the budget while a player stands and looks, which is
    // when a soft far field is most visible. The pool only changes under a
    // new interval list (files are decoded into pages nothing references
    // until setShown rebuilds the list), so the list's identity covers it.
    if (sameAsLastProjection(v, f)) {
      v.decodeGamma = !!cam.decodeGamma;
      d.queue.writeBuffer(v.draw, 0, new Float32Array([
        cam.width, cam.height, 1 / cam.width, 1 / cam.height,
        cam.alphaClipForward ?? FORWARD_ALPHA_CLIP, cam.decodeGamma ? 1 : 0, DEPTH_ALPHA_CLIP, 0, 0, 0, 0, 0,
      ]));
      this.reusedFrames++;
      return;
    }
    v.lastFrame = new Float32Array(f);
    v.lastIntervals = v.intervalsGen;
    d.queue.writeBuffer(v.frame, 0, u);
    v.decodeGamma = !!cam.decodeGamma;
    d.queue.writeBuffer(v.draw, 0, new Float32Array([
      cam.width, cam.height, 1 / cam.width, 1 / cam.height,
      cam.alphaClipForward ?? FORWARD_ALPHA_CLIP, cam.decodeGamma ? 1 : 0, DEPTH_ALPHA_CLIP, 0, 0, 0, 0, 0,
    ]));
    enc.clearBuffer(v.counter);

    // 'auto' layouts drop bindings an entry point does not use, so a null
    // leaves that binding out (totalsScan reads only totals and args).
    // Cached: rebuilding ~30 bind groups a frame was measurable CPU time.
    if (v.groupsFor !== v.intervals) {
      for (const k of Object.keys(v.groups)) if (!k.startsWith('depthDraw:')) delete v.groups[k];
      v.groupsFor = v.intervals;
    }
    const bind = (pipe: GPUComputePipeline, entries: Array<GPUBuffer | null>, key: string) => {
      const hit = v.groups[key];
      if (hit) return hit;
      const g = d.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: entries.flatMap((buffer, binding) => (buffer ? [{ binding, resource: { buffer } }] : [])),
      });
      v.groups[key] = g;
      return g;
    };
    // Two passes, so projection and sort each have a time of their own.
    let pass = enc.beginComputePass({ timestampWrites: timing?.span(v.sorted ? spans.project : 'ShlsLampProject') });
    if (v.totalActive > 0 && v.intervalCount > 0) {
      const pipe = v.sorted ? this.pipes.project : this.pipes.projectDepth;
      pass.setPipeline(pipe);
      pass.setBindGroup(0, bind(pipe, [v.frame, this.pool, v.intervals, v.projected, v.keysA, v.counter, v.surface], 'project'));
      const groups = Math.ceil(v.totalActive / WG);
      const gx = Math.min(groups, 65535);
      pass.dispatchWorkgroups(gx, Math.ceil(groups / gx));
    }
    pass.setPipeline(this.pipes.args);
    pass.setBindGroup(0, bind(this.pipes.args, [v.counter, v.args, v.cap], 'args'));
    pass.dispatchWorkgroups(1);
    if (v.sorted) {
      pass.end();
      pass = enc.beginComputePass({ timestampWrites: timing?.span(spans.sort) });
      let kin = v.keysA!, kout = v.keysB!, vin = v.valsA!, vout = v.valsB!;
      for (let p = 0; p < this.shiftUniforms.length; p++) {
        pass.setPipeline(this.pipes.hist);
        pass.setBindGroup(0, bind(this.pipes.hist, [kin, v.blockSums, v.args, this.shiftUniforms[p]], 'hist' + p));
        pass.dispatchWorkgroupsIndirect(v.args, 0);
        pass.setPipeline(this.pipes.blockScan);
        pass.setBindGroup(0, bind(this.pipes.blockScan, [v.blockSums, v.totals, v.args], 'blockScan'));
        pass.dispatchWorkgroupsIndirect(v.args, 32);
        pass.setPipeline(this.pipes.totalsScan);
        pass.setBindGroup(0, bind(this.pipes.totalsScan, [null, v.totals, v.args], 'totalsScan'));
        pass.dispatchWorkgroups(1);
        pass.setPipeline(this.pipes.addTotals);
        pass.setBindGroup(0, bind(this.pipes.addTotals, [v.blockSums, v.totals, v.args], 'addTotals'));
        pass.dispatchWorkgroupsIndirect(v.args, 32);
        pass.setPipeline(this.pipes.reorder);
        pass.setBindGroup(0, bind(this.pipes.reorder, [kin, kout, v.blockSums, vin, vout, v.args, this.shiftUniforms[p]], 'reorder' + p));
        pass.dispatchWorkgroupsIndirect(v.args, 0);
        [kin, kout] = [kout, kin];
        [vin, vout] = [vout, vin];
      }
      // After the last swap, the sorted values are in `vin`.
      v.sortedVals = vin;
    }
    pass.end();
    v.prepared = true;
  }

  /** Copies the visible count out, for stats (costs a readback). */
  async readVisible(view?: ShlsDepthView | ShlsColourView): Promise<number> {
    const v = (view as View | undefined) ?? this.main;
    const rb = this.device.createBuffer({ size: 64, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(v.args, 0, rb, 0, 64);
    this.device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const n = new Uint32Array(rb.getMappedRange())[12];
    rb.unmap();
    rb.destroy();
    if (v === this.main) this.lastVisible = n;
    return n;
  }

  destroy(): void {
    this.main.destroy();
    for (const v of this.depthViews) v.destroy();
    this.depthViews.clear();
    for (const v of this.colourViews) v.destroy();
    this.colourViews.clear();
    for (const b of [this.pool, ...this.shiftUniforms]) b.destroy();
  }
}

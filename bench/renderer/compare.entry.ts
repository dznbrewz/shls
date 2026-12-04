// The SHLS renderer against PlayCanvas: same splats, same camera, same GPU.
//
//   RC_FILE=7_0 node bench/probe/run.mjs bench/renderer/compare.entry.ts
//   RC_LEVEL=2 RC_POWER=low-power ...    every file of one level, on the iGPU
//
// PlayCanvas draws each file through its own SOG loader (the game's path);
// SHLS draws the same splats from its own decode into its own pool, with its
// own projection, sort and raster, into its own texture on the same GPUDevice.
// Pictures are compared by PSNR and saved; each renderer's time is taken over
// RC_FRAMES frames, wall time to GPU completion (Dawn: compare, never quote).

import fs from 'node:fs';
import path from 'node:path';
import * as pc from 'playcanvas';
import { enableImageDecode, frames, type WebGpuProbeContext } from '../probe/context';
import { applyGsplatPerfSettings, applyGsplatRenderer } from '../engine-loop/engine-settings';
import { decodeSog, sogImageFiles, type SogImages, type SogMeta } from '../../src/sog/decode';
import { packForPool } from '../../src/render/pack-pool';
import { ShlsSplatRenderer, PAGE } from '../../src/render/renderer';
import { treeFromLodMeta, type LodMeta } from '../../src/runtime/tree';
import { SCENES, VIEW } from '../capture/paths.mjs';

const PUBLIC = path.join(process.cwd(), 'public');

function psnr(a: Uint8Array, b: Uint8Array): number {
  let s = 0, n = 0;
  for (let i = 0; i < a.length; i += 4) for (let k = 0; k < 3; k++) { const d = a[i + k] - b[i + k]; s += d * d; n++; }
  return s === 0 ? Infinity : 10 * Math.log10((255 * 255 * n) / s);
}

async function readTexture(device: GPUDevice, tex: GPUTexture, w: number, h: number): Promise<Uint8Array> {
  const bpr = Math.ceil((w * 4) / 256) * 256;
  const buf = device.createBuffer({ size: bpr * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer({ texture: tex }, { buffer: buf, bytesPerRow: bpr }, [w, h]);
  device.queue.submit([enc.finish()]);
  await buf.mapAsync(GPUMapMode.READ);
  const src = new Uint8Array(buf.getMappedRange());
  const out = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) out.set(src.subarray(y * bpr, y * bpr + w * 4), y * w * 4);
  buf.unmap();
  buf.destroy();
  return out;
}

export default async function compare(ctx: WebGpuProbeContext) {
  const scene = SCENES['la-sarraz'];
  const bundleDir = path.dirname(scene.bundle);
  let fileDirs = [`${bundleDir}/${process.env.RC_FILE ?? '7_0'}`];
  const tree = treeFromLodMeta(JSON.parse(fs.readFileSync(path.join(PUBLIC, scene.bundle), 'utf8')) as LodMeta);
  let fileIds: number[] = [tree.fileUrls.indexOf(`${process.env.RC_FILE ?? '7_0'}/meta.json`)];
  // File mode: the level the file is stored at (2026-12-03: it is no longer
  // the finest level, and a level with no node for the file shows nothing).
  const fileLevel = (): number => {
    for (let k = tree.levels - 1; k >= 0; k--) for (let i = 0; i < tree.nodeCount; i++) if (tree.file[i * tree.levels + k] === fileIds[0]) return k;
    throw new Error('file not in the tree');
  };
  const lvl = process.env.RC_LEVEL ? Number(process.env.RC_LEVEL) : fileLevel();
  if (process.env.RC_LEVEL) {
    const set = new Set<number>();
    for (let i = 0; i < tree.nodeCount; i++) { const f = tree.file[i * tree.levels + lvl]; if (f >= 0) set.add(f); }
    fileIds = [...set];
    fileDirs = fileIds.map((f) => `${bundleDir}/${path.dirname(tree.fileUrls[f])}`);
  }
  // RC_CULL=0: whole files, no bounds (every splat projected).
  const cullOn = process.env.RC_CULL !== '0';
  const W = Number(process.env.RC_W ?? 640), H = Math.round((W * VIEW.height) / VIEW.width);
  const power = (process.env.RC_POWER ?? 'high-performance') as 'high-performance' | 'low-power';

  const canvas = ctx.makeCanvas(W, H);
  const device = await pc.createGraphicsDevice(canvas, { deviceTypes: ['webgpu'], antialias: false, powerPreference: power } as never);
  const app = new pc.AppBase(canvas);
  const opts = new pc.AppOptions();
  opts.graphicsDevice = device;
  opts.componentSystems = [pc.RenderComponentSystem, pc.CameraComponentSystem, pc.GSplatComponentSystem];
  opts.resourceHandlers = [pc.TextureHandler, pc.GSplatHandler];
  app.init(opts);
  app.setCanvasResolution(pc.RESOLUTION_FIXED, W, H);
  const gpu = (device as unknown as { wgpu: GPUDevice }).wgpu;
  enableImageDecode(app, ctx);
  (pc.http as unknown as { get: (u: string, a?: unknown, b?: unknown) => void }).get = (url, a, b) => {
    const cb = (typeof a === 'function' ? a : b) as (e: unknown, r?: unknown) => void;
    try { cb(null, JSON.parse(fs.readFileSync(path.join(PUBLIC, new URL(url, 'http://x').pathname), 'utf8'))); } catch (e) { cb(String(e)); }
  };
  const tex = app.loader.getHandler('texture') as unknown as { imgParser: { load(u: { load: string } | string, cb: (e: string | null, d?: unknown) => void): void } };
  tex.imgParser.load = (u, cb) => {
    const p = new URL(typeof u === 'string' ? u : u.load, 'http://x').pathname;
    ctx.decodeImage(new Uint8Array(fs.readFileSync(path.join(PUBLIC, p)))).then((d) => cb(null, d), (e) => cb(String(e)));
  };
  applyGsplatRenderer(app, pc);
  (app.scene as unknown as { gsplat: { renderer: number } }).gsplat.renderer = pc.GSPLAT_RENDERER_RASTER_GPU_SORT;
  applyGsplatPerfSettings(app, 40_000_000, false);
  const g = (app.scene as unknown as { gsplat: Record<string, number> }).gsplat;

  const camera = new pc.Entity('camera');
  camera.addComponent('camera', { clearColor: new pc.Color(0, 0, 0), fov: VIEW.fovYDeg, nearClip: 0.3, farClip: 2000 });
  app.root.addChild(camera);
  const parent = new pc.Entity('placed');
  parent.setLocalEulerAngles(scene.rotation[0], scene.rotation[1], scene.rotation[2]);
  app.root.addChild(parent);
  const eye = [scene.spawn[0], scene.spawn[1] + 1.2, scene.spawn[2]];
  const yaw = (scene.yaw * Math.PI) / 180;
  camera.setPosition(eye[0], eye[1], eye[2]);
  camera.lookAt(eye[0] + Math.sin(yaw), eye[1], eye[2] + Math.cos(yaw));
  app.start();

  // PlayCanvas: each file as its own gsplat asset, unified.
  for (const dir of fileDirs) {
    const asset = new pc.Asset(dir, 'gsplat', { url: `${dir}/meta.json` });
    app.assets.add(asset);
    await new Promise<void>((resolve, reject) => { asset.ready(() => resolve()); asset.once('error', reject); app.assets.load(asset); });
    const ref = new pc.Entity(dir);
    ref.addComponent('gsplat', { asset, unified: true });
    parent.addChild(ref);
  }
  await frames(app, 30);

  // RC_COUNTS=1 (added 2026-12-05, paper 07): how many splats the engine
  // projects and sorts on this frame, read from its own buffers. 2.23.3's
  // GSplatHybridRenderer.sortAndProjectForCamera culls intervals against the
  // frustum and compacts the surviving splat ids (their count lands in
  // intervalCompaction.sortElementCountBuffer), projects those, and writes the
  // number that survive projection back into the same buffer, which is the
  // number it sorts. Its compute passes are encoded in order on one command
  // encoder, so a copy queued right after the compaction writes its count
  // (intervalCompaction.writeIndirectArgs) reads the projected
  // count, and a copy after the frame reads the sorted count. The key width it
  // passes to the sorter is recorded too.
  let engineCounts: Record<string, number> | null = null;
  if (process.env.RC_COUNTS === '1') {
    // Find the hybrid renderer in the director's object graph (not exported).
    type Hybrid = {
      intervalCompaction: { writeIndirectArgs: (...a: unknown[]) => void; sortElementCountBuffer: unknown };
      gpuSorter: { radixBits: number; sortIndirect: (...a: unknown[]) => unknown };
    };
    const seen = new Set<unknown>();
    const queue: unknown[] = [(app as unknown as { renderer?: { gsplatDirector?: unknown } }).renderer?.gsplatDirector];
    let hr: Hybrid | null = null;
    while (queue.length && !hr) {
      const o = queue.shift();
      if (!o || typeof o !== 'object' || seen.has(o) || ArrayBuffer.isView(o)) continue;
      seen.add(o);
      if ('intervalCompaction' in o && 'gpuSorter' in o && (o as { gpuSorter: unknown }).gpuSorter) { hr = o as Hybrid; break; }
      for (const v of (o instanceof Map ? [...o.values()] : Object.values(o))) if (v && typeof v === 'object') queue.push(v);
    }
    if (!hr) throw new Error('RC_COUNTS: no GSplatHybridRenderer found');
    // why: readStorageBuffer is a documented device method missing from the public types
    const dev = device as unknown as { readStorageBuffer(b: unknown, o: number, s: number, d?: null, immediate?: boolean): Promise<Uint8Array> };
    const ic = hr.intervalCompaction, sorter = hr.gpuSorter;
    const origCompact = ic.writeIndirectArgs, origSort = sorter.sortIndirect;
    let compacted: Promise<Uint8Array> | null = null;
    let elements = 0, bits = 0;
    ic.writeIndirectArgs = (...a: unknown[]) => { origCompact.apply(ic, a); compacted ??= dev.readStorageBuffer((ic.sortElementCountBuffer as { impl: unknown }).impl, 0, 4); };
    sorter.sortIndirect = (...a: unknown[]) => { elements = a[1] as number; bits = a[2] as number; return origSort.apply(sorter, a); };
    await frames(app, 1);
    const sorted = await dev.readStorageBuffer((ic.sortElementCountBuffer as { impl: unknown }).impl, 0, 4, null, true);
    const proj = await (compacted as Promise<Uint8Array> | null);
    ic.writeIndirectArgs = origCompact;
    sorter.sortIndirect = origSort;
    engineCounts = {
      activeSplats: elements, keyBits: bits, radixBits: sorter.radixBits,
      projected: proj ? new Uint32Array(proj.slice().buffer)[0] : -1,
      sorted: new Uint32Array(sorted.slice().buffer)[0],
    };
  }
  const pcShot = new Uint8Array(await ctx.readback(device));
  const tag = `${process.env.RC_LEVEL ? `l${process.env.RC_LEVEL}` : 'f'}-${power}`;
  ctx.savePng(`shls-renderer-pc-${tag}`, pcShot, W, H);

  // SHLS: the same files, its own decode and pool.
  const packedFiles: Uint32Array<ArrayBuffer>[] = [];
  const decodedPos: Float32Array[] = [];
  for (const dir of fileDirs) {
    const meta = JSON.parse(fs.readFileSync(path.join(PUBLIC, dir, 'meta.json'), 'utf8')) as SogMeta;
    const img: Partial<SogImages> = {};
    for (const [role, f] of Object.entries(sogImageFiles(meta))) {
      if (!f) continue;
      const d = await ctx.decodeImage(new Uint8Array(fs.readFileSync(path.join(PUBLIC, dir, f))));
      (img as Record<string, unknown>)[role] = { data: d.rgba, width: d.width, height: d.height };
    }
    const dec = decodeSog(meta, img as SogImages);
    if (process.env.RC_KEYS === '1') decodedPos.push(dec.position);
    packedFiles.push(packForPool(dec));
  }
  const total = packedFiles.reduce((s2, p2) => s2 + p2.length / 8, 0);
  const r = new ShlsSplatRenderer(gpu, { capacity: total + packedFiles.length * PAGE, capacityVisible: total, format: 'rgba8unorm' });
  packedFiles.forEach((p2, k) => r.uploadFile(k, p2));
  if (cullOn) {
    // One slice per node at this level, with its bounds, as the runtime shows them.
    const slices = [];
    for (let i = 0; i < tree.nodeCount; i++) {
      const k = i * tree.levels + lvl;
      const at = fileIds.indexOf(tree.file[k]);
      if (at < 0) continue;
      slices.push({ file: at, offset: tree.offset[k], count: tree.count[k], bounds: tree.bounds.subarray(i * 6, i * 6 + 6) });
    }
    r.setShown(slices);
  } else {
    r.setShown(packedFiles.map((p2, k) => ({ file: k, offset: 0, count: p2.length / 8 })));
  }
  const target = gpu.createTexture({ size: [W, H], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  const view = target.createView();
  const cam = camera.camera!;
  const frameCam = {
    model: new Float32Array(parent.getWorldTransform().data),
    view: new Float32Array(cam.viewMatrix.data),
    proj: new Float32Array(cam.projectionMatrix.data),
    width: W, height: H, minDist: 0.3, maxDist: 2000,
    minPixelSize: g.minPixelSize ?? 2, minContribution: g.minContribution ?? 2, alphaClip: 1 / 255,
  };
  const drawOnce = () => {
    const enc = gpu.createCommandEncoder();
    enc.beginRenderPass({ colorAttachments: [{ view, loadOp: 'clear', clearValue: { r: 0, g: 0, b: 0, a: 1 }, storeOp: 'store' }] }).end();
    r.encode(enc, view, frameCam);
    gpu.queue.submit([enc.finish()]);
  };
  drawOnce();
  await gpu.queue.onSubmittedWorkDone();
  const visible = await r.readVisible();
  const shlsShot = await readTexture(gpu, target, W, H);
  ctx.savePng(`shls-renderer-shls-${tag}`, shlsShot, W, H);

  // RC_KEYS=1 (added 2026-12-04, paper 07): the two sort keys on this frame,
  // computed on the CPU from the decoded centres, for the splats whose centre is
  // inside the view frustum. SHLS: 20 bits of log radial distance over
  // [minDist, maxDist] (shls/src/render/shaders.ts). Engine (2.21.4 and 2.23.3,
  // gsplat-projector + gsplat-sort-bin-weights): radial distance over [0, the
  // farthest corner of any placed splat's bounding box], 32 bins with the bin at
  // the camera weighted 40, its neighbours 20/8/3, the rest 1, keys spread over
  // 2^bits where bits = clamp(round(log2(n/4)), 10, 20) rounded UP to the
  // sorter's digit: 8 bits for OneSweep (subgroups and an NVIDIA adapter), 4
  // for the portable multipass sort. The box here is each file's decoded
  // extent, the engine's own per-splat AABB. Reported: the share of in-view
  // splats that share their key with another in-view splat (a tie, left in
  // input order by both stable sorts), and metres per key step at 10/100/1000 m.
  let keys: Record<string, unknown> | null = null;
  if (process.env.RC_KEYS === '1') {
    const model = parent.getWorldTransform();
    const vp = new pc.Mat4().mul2(cam.projectionMatrix, cam.viewMatrix);
    const camPos = camera.getPosition();
    const wp = new pc.Vec3(), lp = new pc.Vec3(), clip = new pc.Vec4();
    const dists: number[] = [];
    let farCorner = 0;
    for (const pos of decodedPos) {
      const mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
      for (let i = 0; i < pos.length; i += 3) for (let a = 0; a < 3; a++) { mn[a] = Math.min(mn[a], pos[i + a]); mx[a] = Math.max(mx[a], pos[i + a]); }
      for (let c = 0; c < 8; c++) {
        lp.set(c & 1 ? mx[0] : mn[0], c & 2 ? mx[1] : mn[1], c & 4 ? mx[2] : mn[2]);
        model.transformPoint(lp, wp);
        farCorner = Math.max(farCorner, wp.distance(camPos));
      }
      for (let i = 0; i < pos.length; i += 3) {
        lp.set(pos[i], pos[i + 1], pos[i + 2]);
        model.transformPoint(lp, wp);
        vp.transformVec4(clip.set(wp.x, wp.y, wp.z, 1), clip);
        if (clip.w <= 0 || Math.abs(clip.x) > clip.w || Math.abs(clip.y) > clip.w || clip.z < 0 || clip.z > clip.w) continue;
        dists.push(wp.distance(camPos));
      }
    }
    const n = dists.length;
    const shlsKey = (d: number) => {
      const lmin = Math.log(frameCam.minDist), lmax = Math.log(frameCam.maxDist);
      const t = Math.min(1, Math.max(0, (Math.log(Math.max(d, 1e-4)) - lmin) / (lmax - lmin)));
      return Math.floor((1 - t) * ((1 << 20) - 1));
    };
    // The engine's bin weights for a radial sort (camera bin = 31).
    const engineKeyFor = (bits: number) => {
      const NB = 32, bucketCount = 2 ** bits;
      const w = (dist: number) => (dist <= 0 ? 40 : dist <= 2 ? 20 : dist <= 5 ? 8 : dist <= 10 ? 3 : 1);
      const per = Array.from({ length: NB }, (_, i) => w(Math.abs(i - (NB - 1))));
      const tot = per.reduce((a, b) => a + b, 0);
      const base: number[] = [], div: number[] = [];
      let acc = 0;
      for (let i = 0; i < NB; i++) { const dv = Math.max(1, Math.floor((per[i] / tot) * bucketCount)); base.push(acc); div.push(dv); acc += dv; }
      return (d: number) => {
        const dist = farCorner - d; // radial: (1 / invRange) - radialDist - minDist, minDist 0
        const binF = Math.min(NB - 0.001, Math.max(0, (dist / farCorner) * NB));
        const bin = Math.floor(binF);
        return Math.floor(base[bin] + div[bin] * (binF - bin));
      };
    };
    const ties = (key: (d: number) => number) => {
      const k = dists.map(key).sort((a, b) => a - b);
      let tied = 0;
      for (let i = 0; i < k.length; i++) if ((i > 0 && k[i] === k[i - 1]) || (i + 1 < k.length && k[i] === k[i + 1])) tied++;
      return +(tied / Math.max(1, k.length)).toFixed(4);
    };
    const step = (key: (d: number) => number, d: number) => {
      // metres between consecutive key values around d
      const k0 = key(d);
      let lo = d, hi = d * 1.5 + 1;
      for (let it = 0; it < 60; it++) { const m = (lo + hi) / 2; if (key(m) === k0) lo = m; else hi = m; }
      let lo2 = d * 0.5, hi2 = d;
      for (let it = 0; it < 60; it++) { const m = (lo2 + hi2) / 2; if (key(m) === k0) hi2 = m; else lo2 = m; }
      return +(hi - lo2).toExponential(2);
    };
    const engBits = Math.max(10, Math.min(20, Math.round(Math.log2(n / 4))));
    const e20 = engineKeyFor(Math.ceil(engBits / 4) * 4), e24 = engineKeyFor(Math.ceil(engBits / 8) * 8);
    const sup = (device as unknown as { supportsSubgroups?: boolean }).supportsSubgroups ?? null;
    keys = {
      inViewSplats: n, farCornerM: +farCorner.toFixed(1), engineBitsBeforeRounding: engBits,
      deviceSupportsSubgroups: sup,
      engineSortForThisAdapter: sup && /nvidia/i.test(String((gpu as unknown as { adapterInfo?: { vendor?: string } }).adapterInfo?.vendor ?? '')) ? 'onesweep-8bit' : 'multipass-4bit',
      tieShare: { shls20: ties(shlsKey), engineMultipass: ties(e20), engineOneSweep: ties(e24) },
      metresPerKeyStep: Object.fromEntries([10, 100, 1000].map((d) => [`${d}m`, { shls20: step(shlsKey, d), engineMultipass: step(e20, d), engineOneSweep: step(e24, d) }])),
    };
  }

  const N = Number(process.env.RC_FRAMES ?? 60);
  let t0 = performance.now();
  for (let k = 0; k < N; k++) drawOnce();
  await gpu.queue.onSubmittedWorkDone();
  const shlsMs = (performance.now() - t0) / N;
  t0 = performance.now();
  await frames(app, N);
  await gpu.queue.onSubmittedWorkDone();
  const pcMs = (performance.now() - t0) / N;

  // RC_PERFRAME=1 (added 2026-12-03, paper 07): time every frame on its own,
  // draw then wait for the GPU, so a distribution can be reported instead of
  // one mean. Wall time to GPU completion on Dawn, as above. The engine frame
  // is app.tick through frames(); SHLS's is drawOnce.
  let perFrame: { shls: number[]; playcanvas: number[] } | null = null;
  if (process.env.RC_PERFRAME === '1') {
    perFrame = { shls: [], playcanvas: [] };
    for (let k = 0; k < N; k++) {
      const a = performance.now(); drawOnce(); await gpu.queue.onSubmittedWorkDone(); perFrame.shls.push(performance.now() - a);
      const b = performance.now(); await frames(app, 1); await gpu.queue.onSubmittedWorkDone(); perFrame.playcanvas.push(performance.now() - b);
    }
  }

  r.destroy();
  app.destroy();
  // Which adapter Dawn actually picked for RC_POWER (GPUDevice.adapterInfo).
  const ai = (gpu as unknown as { adapterInfo?: { vendor?: string; architecture?: string; description?: string; device?: string } }).adapterInfo;
  return {
    adapter: ai ? { vendor: ai.vendor, architecture: ai.architecture, device: ai.device, description: ai.description } : null,
    perFrame,
    keys,
    engineCounts,
    engineVersion: (pc as unknown as { version?: string }).version ?? null,
    files: fileDirs.length, level: process.env.RC_LEVEL ?? null, power, cull: cullOn, splats: total,
    projected: r.shownSplats - r.culledSplats, visible,
    psnrShlsVsPlayCanvas: +psnr(shlsShot, pcShot).toFixed(2),
    msPerFrame: { shls: +shlsMs.toFixed(2), playcanvas: +pcMs.toFixed(2) },
  };
}

// The whole SHLS stack streaming a town, no PlayCanvas: SHLS runtime decides,
// SHLS decoder decodes, SHLS renderer draws (shls/src/render). Same world as
// engine-loop, runtime-sim and runtime-draw (paths, view, budget, link, score),
// so all four compare.
//
//   ST_SCENE=la-sarraz ST_PATH=drive ST_NET=cold:100:20 \
//     node bench/probe/run.mjs bench/renderer/stream.entry.ts
//
// A landed file is decoded and packed between frames, off the clock (a
// worker), then UPLOADED ONCE into the pool on the next frame; a node changing
// level only rewrites the interval list. Frame cost = the frame's main-thread
// work (runtime tick, shown slices, uploads, command encoding and submit),
// what engine-loop's step time counts; GPU time to completion is reported
// separately. ST_POWER=low-power for the Intel iGPU.

import fs from 'node:fs';
import path from 'node:path';
import * as pc from 'playcanvas';
import type { WebGpuProbeContext } from '../probe/context';
import { treeFromLodMeta, type LodMeta } from '../../src/runtime/tree';
import { createShlsRuntime } from '../../src/runtime/runtime';
import { nodeCoverage } from '../../src/runtime/select';
import { shlsVisibility, rowHas, type ShlsVisibilityHeader } from '../../src/runtime/visibility';
import { screenError } from '../../src/runtime/metrics';
import { decodeSog, sogImageFiles, type SogImages, type SogMeta } from '../../src/sog/decode';
import { packForPool } from '../../src/render/pack-pool';
import { ShlsSplatRenderer, type Slice } from '../../src/render/renderer';
import { ShlsGpuTimer } from '../../src/render/gpu-timer';
import { localFrame, scoreRun } from '../runtime-sim/score';
import { SCENES, PATHS, VIEW, pose } from '../capture/paths.mjs';

const STEP_S = 1 / 60;
const REPO = process.cwd();
const PUBLIC = path.join(REPO, 'public');

type SceneDef = { id: string; bundle: string; rotation: [number, number, number]; scale: number; streamedBudget: number; spawn: [number, number, number]; yaw: number };

export default async function stream(ctx: WebGpuProbeContext) {
  const sceneId = process.env.ST_SCENE ?? 'la-sarraz';
  const pathId = process.env.ST_PATH ?? 'static';
  const netId = process.env.ST_NET ?? 'cold:100:20';
  const power = (process.env.ST_POWER ?? 'high-performance') as 'high-performance' | 'low-power';
  const scene = (SCENES as Record<string, SceneDef>)[sceneId];
  const pathDef = (PATHS as Record<string, { durationS: number }>)[pathId];
  const [kind, a, b] = netId.split(':');
  const mbps = kind === 'cold' ? Number(a) : Infinity;
  const rttS = kind === 'cold' ? Number(b) / 1000 : 0;
  const num = (k: string) => (process.env[k] != null ? Number(process.env[k]) : undefined);
  const budget = num('ST_BUDGET') ?? scene.streamedBudget;
  // IMAGE QUALITY (paper 07, added 2026-12-03), off by default:
  //   ST_CAPTURE=0.5,1,2  save the frame at those path times (s)
  //   ST_CAPTURE_DIR=sub  under rendering/probe/webgpu/out/
  const captureTimes = (process.env.ST_CAPTURE ?? '').split(',').filter(Boolean).map(Number);
  const captureDir = process.env.ST_CAPTURE_DIR ?? 'iq';
  const captures: Array<{ t: number; png: string; err: number }> = [];
  if (captureTimes.length) fs.mkdirSync(path.join(REPO, 'bench', 'probe', 'out', captureDir), { recursive: true });

  const bundleDir = path.join(PUBLIC, path.dirname(scene.bundle));
  const tree = treeFromLodMeta(JSON.parse(fs.readFileSync(path.join(PUBLIC, scene.bundle), 'utf8')) as LodMeta);
  const fileBytes = tree.fileUrls.map((u) => {
    const m = path.join(bundleDir, u);
    let bytes = fs.statSync(m).size;
    const j = JSON.parse(fs.readFileSync(m, 'utf8')) as Record<string, { files?: string[] }>;
    for (const v of Object.values(j)) for (const f of v?.files ?? []) bytes += fs.statSync(path.join(path.dirname(m), f)).size;
    return bytes;
  });
  // ST_OCC=1: cull nodes the collision mesh hides from where the camera is
  // standing (shls/src/runtime/visibility.ts, baked by
  // scripts/bake-node-visibility.mjs). DEFAULT OFF so every result already on
  // disk stays reproducible; the A/B is two runs.
  //
  // DRAW SIDE ONLY, deliberately. The score reads the level the RUNTIME chose
  // (screenError over st.shown), and metrics.ts charges a node showing nothing
  // error[coarsest] + 1 — so masking the runtime's choice would report a
  // collapse in error-seconds at an identical picture. Masking only what is
  // handed to the renderer measures the frame-time win at a picture the score
  // agrees is unchanged, which is the only clean experiment available here.
  const occOn = process.env.ST_OCC === '1';
  // ST_OCCSEL=1: hand the bake's row to SELECTION, as the deployed stack does
  // (added 2026-12-03 for paper 07's ablation). Independent of ST_OCC (draw).
  const occSel = process.env.ST_OCCSEL === '1';
  let vis: ReturnType<typeof shlsVisibility> | null = null;
  if (occOn || occSel) {
    const hp = path.join(bundleDir, 'visibility.json');
    const bp = path.join(bundleDir, 'visibility.bin');
    if (!fs.existsSync(hp) || !fs.existsSync(bp)) {
      throw new Error(`ST_OCC=1 but no bake in ${bundleDir}; run: node scripts/bake-node-visibility.mjs`);
    }
    vis = shlsVisibility(
      JSON.parse(fs.readFileSync(hp, 'utf8')) as ShlsVisibilityHeader,
      new Uint8Array(fs.readFileSync(bp)),
      tree.nodeCount,
    );
  }

  const gz = path.join(PUBLIC, scene.bundle + '.gz');
  const indexBytes = fs.statSync(fs.existsSync(gz) ? gz : path.join(PUBLIC, scene.bundle)).size;

  // ── the link (as the other benches) ──
  let t = 0;
  let bytesIn = 0;
  const active: Array<{ bytes: number; sent: number; firstAt: number; done: () => void }> = [];
  const send = (bytes: number) => new Promise<void>((resolve) => { active.push({ bytes, sent: 0, firstAt: t + rttS, done: resolve }); });
  const advance = () => {
    let budgetB = Number.isFinite(mbps) ? (mbps * 1e6 / 8) * STEP_S : Infinity;
    let open = active.filter((x) => x.firstAt <= t && x.sent < x.bytes);
    while (budgetB > 1 && open.length) {
      const share = budgetB / open.length;
      const next: typeof open = [];
      for (const x of open) { const n = Math.min(x.bytes - x.sent, share); x.sent += n; budgetB -= n; bytesIn += n; if (x.sent < x.bytes) next.push(x); }
      if (next.length === open.length) break;
      open = next;
    }
    for (let i = active.length - 1; i >= 0; i--) { const x = active[i]; if (x.firstAt <= t && x.sent >= x.bytes) { active.splice(i, 1); x.done(); } }
  };

  // ── the GPU: a device only (PlayCanvas creates it; nothing else of it is used) ──
  // IQ_W: render width (default 384, the size every earlier result used).
  const W = Number(process.env.IQ_W ?? 384);
  const H = Math.round((W * VIEW.height) / VIEW.width);
  const pcDevice = await pc.createGraphicsDevice(ctx.makeCanvas(W, H), { deviceTypes: ['webgpu'], antialias: false, powerPreference: power } as never);
  const gpu = (pcDevice as unknown as { wgpu: GPUDevice }).wgpu;
  const renderer = new ShlsSplatRenderer(gpu, {
    capacity: Math.ceil(budget * 1.5) + 8 * 65536,
    capacityVisible: num('ST_VISIBLE_CAP') ?? Math.min(budget, 8_000_000),
    format: 'rgba8unorm',
  });
  const target = gpu.createTexture({ size: [W, H], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  const view = target.createView();

  // Decoded, packed files waiting for their upload (next frame).
  const ready = new Map<number, Uint32Array<ArrayBuffer>>();
  const decoding = new Set<Promise<void>>();
  let decodeMs = 0;
  const decodeFile = async (f: number) => {
    const m = path.join(bundleDir, tree.fileUrls[f]);
    const meta = JSON.parse(fs.readFileSync(m, 'utf8')) as SogMeta;
    const img: Partial<SogImages> = {};
    for (const [role, name] of Object.entries(sogImageFiles(meta))) {
      if (!name) continue;
      const d = await ctx.decodeImage(new Uint8Array(fs.readFileSync(path.join(path.dirname(m), name))));
      (img as Record<string, unknown>)[role] = { data: d.rgba, width: d.width, height: d.height };
    }
    const t0 = performance.now();
    ready.set(f, packForPool(decodeSog(meta, img as SogImages)));
    decodeMs += performance.now() - t0;
  };
  let indexIn = false;
  void send(indexBytes).then(() => { indexIn = true; });
  const rt = createShlsRuntime({
    tree, budget,
    fetchFile: (f) => send(fileBytes[f]).then(() => {
      const p = decodeFile(f);
      decoding.add(p);
      return p.finally(() => decoding.delete(p));
    }),
    onEvict: (f) => { renderer.freeFile(f); ready.delete(f); },
    occlusionRowFor: occSel && vis ? (pos) => vis!.rowFor(pos) : undefined,
  });

  // GPU MILLISECONDS, which is the only thing that can see an occlusion win.
  // This bench's `ms` is main-thread work by design (see the header), and
  // drawing fewer splats saves GPU work, not main-thread work. Dawn's wall
  // time to completion is not trusted (own-renderer-2026-09-24.md), so the
  // answer has to come from timestamp queries. Null without the feature.
  const timer = ShlsGpuTimer.create(gpu);
  const gpuSpans = new Map<string, number[]>();
  const toLocal = localFrame(scene);
  const blank = new Int8Array(tree.nodeCount).fill(-1);
  const model = new pc.Mat4().setTRS(new pc.Vec3(), new pc.Quat().setFromEulerAngles(scene.rotation[0], scene.rotation[1], scene.rotation[2]), new pc.Vec3(scene.scale, scene.scale, scene.scale));
  const projM = new pc.Mat4().setPerspective(VIEW.fovYDeg, W / H, 0.3, 4000);
  const frames: Array<{ t: number; err: number; ms: number; gpuMs: number; uploads: number; shownSplats: number; drawnSplats: number }> = [];
  let coverT: number | null = null;
  let shownNow: Int8Array = blank;
  // What the renderer was last GIVEN, compared exactly and without allocating.
  // The string key this replaces built one template string per drawn node per
  // frame and joined them: measured at +0.8 ms a frame of main-thread work on
  // la-sarraz, which showed up as an occlusion "regression" that was really
  // the key. Two preallocated arrays and an O(nodes) compare cost nothing.
  const given = new Int8Array(tree.nodeCount).fill(-1);
  const lastGiven = new Int8Array(tree.nodeCount).fill(-2);
  // Splats the runtime asked for, and splats actually handed to the renderer.
  // Equal with ST_OCC off; the gap between them IS the occlusion win.
  let shownSplatsF = 0;
  let drawnSplatsF = 0;
  const steps = Math.round(pathDef.durationS / STEP_S);
  async function readTarget(): Promise<Uint8Array> {
    const bpr = Math.ceil((W * 4) / 256) * 256;
    const rb = gpu.createBuffer({ size: bpr * H, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const e = gpu.createCommandEncoder();
    e.copyTextureToBuffer({ texture: target }, { buffer: rb, bytesPerRow: bpr }, [W, H]);
    gpu.queue.submit([e.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const src = new Uint8Array(rb.getMappedRange());
    const out = new Uint8Array(W * H * 4);
    for (let y = 0; y < H; y++) out.set(src.subarray(y * bpr, y * bpr + W * 4), y * W * 4);
    rb.unmap();
    rb.destroy();
    return out;
  }
  for (let k = 0; k < steps; k++) {
    t = k * STEP_S;
    advance();
    await new Promise((r) => setImmediate(r));
    while (decoding.size) await Promise.all([...decoding]);
    const { pos, fwd } = pose(scene, pathId, t);
    const localView = toLocal(pos, fwd);
    const t0 = performance.now();
    let uploads = 0;
    shownSplatsF = 0;
    drawnSplatsF = 0;
    if (indexIn) {
      // Files decoded since the last frame go into the pool, once.
      for (const [f, packed] of ready) { if (renderer.uploadFile(f, packed)) uploads++; ready.delete(f); }
      const st = rt.tick(localView, t * 1000);
      if (coverT == null && st.viewReady) coverT = t;
      if (coverT != null) {
        // Only what is RESIDENT in the pool can be drawn: the runtime's shown
        // level if uploaded, else nothing for that node this frame.
        const slices: Slice[] = [];
        const drawn = new Int8Array(tree.nodeCount).fill(-1);
        const L = tree.levels;
        // One row lookup a frame, not one a node. Null means the bake has no
        // opinion about this spot, which means draw everything.
        const occRow = vis && occOn ? vis.rowFor(localView.pos) : null;
        // COMPARE WHAT THE RENDERER IS GIVEN, not what the runtime chose.
        // Against drawn[] alone, a camera crossing into a cell that hides a
        // different set of nodes would keep the previous frame's slice list,
        // because the runtime's levels had not moved. That is a stale-draw bug
        // that only appears once occlusion is on.
        given.fill(-1);
        for (let n = 0; n < tree.nodeCount; n++) {
          const s = st.shown[n];
          if (s < 0) continue;
          const kk = n * L + s;
          if (!renderer.hasFile(tree.file[kk])) continue;
          // `drawn` records the runtime's choice either way: the score must see
          // the picture the runtime asked for, not the subset we drew.
          drawn[n] = s;
          shownSplatsF += tree.count[kk];
          if (occRow && !rowHas(occRow, n)) continue;
          slices.push({ file: tree.file[kk], offset: tree.offset[kk], count: tree.count[kk], bounds: tree.bounds.subarray(n * 6, n * 6 + 6) });
          given[n] = s;
          drawnSplatsF += tree.count[kk];
        }
        let moved = false;
        for (let n = 0; n < tree.nodeCount; n++) if (given[n] !== lastGiven[n]) { moved = true; break; }
        if (moved) { renderer.setShown(slices); lastGiven.set(given); }
        shownNow = drawn;
      }
    }
    const camView = new pc.Mat4().setLookAt(new pc.Vec3(pos[0], pos[1], pos[2]), new pc.Vec3(pos[0] + fwd[0], pos[1] + fwd[1], pos[2] + fwd[2]), pc.Vec3.UP).invert();
    const enc = gpu.createCommandEncoder();
    enc.beginRenderPass({ colorAttachments: [{ view, loadOp: 'clear', clearValue: { r: 0, g: 0, b: 0, a: 1 }, storeOp: 'store' }] }).end();
    const tb = coverT != null ? (timer?.batch() ?? null) : null;
    if (coverT != null) {
      renderer.encode(enc, view, {
        model: new Float32Array(model.data), view: new Float32Array(camView.data), proj: new Float32Array(projM.data),
        width: W, height: H, minDist: 0.3, maxDist: 4000, minPixelSize: 2, minContribution: 2, alphaClip: 1 / 255,
      }, undefined, tb);
    }
    // resolve goes on this encoder before finish; collect after the submit.
    tb?.resolve(enc);
    gpu.queue.submit([enc.finish()]);
    tb?.collect();
    // Readback lands a frame or two later and a frame with no free batch goes
    // untimed, so there are fewer samples than frames. Percentiles over what
    // arrived, which is what the pool is for.
    if (timer && coverT != null) {
      for (const [name, msSpan] of timer.take()) {
        const arr = gpuSpans.get(name) ?? [];
        arr.push(msSpan);
        gpuSpans.set(name, arr);
      }
    }
    const ms = performance.now() - t0;
    await gpu.queue.onSubmittedWorkDone();
    const gpuMs = performance.now() - t0;
    const err = screenError(tree, nodeCoverage(tree, localView), coverT == null ? blank : shownNow);
    for (const ct of captureTimes) {
      if (Math.abs(t - ct) >= STEP_S / 2) continue;
      const name = `${captureDir}/t${ct.toFixed(2).padStart(6, '0')}`;
      ctx.savePng(name, await readTarget(), W, H);
      captures.push({ t: ct, png: `${name}.png`, err });
    }
    frames.push({ t, err, ms, gpuMs, uploads, shownSplats: shownSplatsF, drawnSplats: drawnSplatsF });
  }
  // The last picture, for a look.
  const shot = await readTarget();
  ctx.savePng(`shls-stream-${sceneId}-${pathId}-${power}`, shot, W, H);
  renderer.destroy();
  timer?.destroy();

  const after = frames.filter((f) => coverT != null && f.t > coverT);
  const q = (arr: number[], p: number) => { const s = [...arr].sort((x, y) => x - y); return s.length ? +s[Math.floor(p * (s.length - 1))].toFixed(1) : 0; };
  const ms = after.map((f) => f.ms);
  const gms = after.map((f) => f.gpuMs);
  const st = rt.state();
  const out = {
    contender: 'shls-own-renderer', scene: sceneId, path: pathId, net: netId, power, budget,
    knobs: { occlusion: occOn, occlusionSelect: occSel, occlusionCells: vis?.cellCount ?? 0 },
    coverT, ...scoreRun(frames, STEP_S), mb: +(bytesIn / 1e6).toFixed(1), fetched: st.fetched, evicted: st.evicted,
    afterCover: {
      over50ms: ms.filter((x) => x > 50).length, over100ms: ms.filter((x) => x > 100).length,
      p50: q(ms, 0.5), p99: q(ms, 0.99), max: q(ms, 1), totalMs: Math.round(ms.reduce((s, x) => s + x, 0)),
      uploads: after.reduce((s, f) => s + f.uploads, 0),
      // The picture the runtime asked for vs what the renderer was given.
      shownSplatsP50: q(after.map((f) => f.shownSplats), 0.5),
      drawnSplatsP50: q(after.map((f) => f.drawnSplats), 0.5),
      drawCutP50: (() => {
        const cuts = after.filter((f) => f.shownSplats > 0).map((f) => 1 - f.drawnSplats / f.shownSplats);
        return cuts.length ? +(100 * q(cuts, 0.5)).toFixed(1) : 0;
      })(),
    },
    gpuToCompletion: { p50: q(gms, 0.5), p99: q(gms, 0.99), max: q(gms, 1) },
    gpuPasses: timer
      ? Object.fromEntries([...gpuSpans].map(([name, arr]) => [name, {
          n: arr.length, p50: q(arr, 0.5), p99: q(arr, 0.99), max: q(arr, 1),
          totalMs: +arr.reduce((x, y) => x + y, 0).toFixed(1),
        }]))
      : 'no timestamp-query',
    decodeMsTotal: Math.round(decodeMs),
    captures: captures.length ? captures : undefined,
  };
  const dir = path.join(REPO, 'bench', 'results', 'own-renderer');
  fs.mkdirSync(dir, { recursive: true });
  const tag = [sceneId, pathId, netId.replace(/:/g, '-'), power === 'low-power' ? 'igpu' : '', occOn ? 'occ' : '', occSel ? 'occsel' : '', process.env.ST_TAG ?? ''].filter(Boolean).join('.');
  fs.writeFileSync(path.join(dir, `${tag}.json`), JSON.stringify({ ...out, frames }));
  return out;
}

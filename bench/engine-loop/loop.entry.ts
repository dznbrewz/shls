// Engine-in-the-loop streaming bench: the REAL PlayCanvas streamed-SOG mount,
// fed through a modelled network in sim time, measuring what a player sees.
//
//   SHLS_SCENE=aix SHLS_PATH=static SHLS_NET=warm \
//     node bench/probe/run.mjs bench/engine-loop/loop.entry.ts
//
// WHY A SECOND BENCH. The delivery bench (bench/run.mjs) replays captured
// demand in a real browser, so it measures bytes and arrival times honestly,
// but it has no renderer: it cannot see a node drawn as NOTHING while its file
// loads (the blank patches), and it cannot see the frame the engine spends
// absorbing a burst of files (the frame-rate collapse a warm cache caused).
// Both are engine behaviour, so this bench runs the engine.
//
// THE NETWORK (SHLS_NET), advanced once per 60 Hz sim frame:
//   cold:<mbps>:<rttMs>  one shared bottleneck, one round trip before each
//                        first byte (the delivery bench's model)
//   warm                 every request answered the next frame (a warm cache
//                        with nothing pacing it: the flood)
//   paced:<MBps>         warm, but released at a fixed byte rate with no round
//                        trip (a warm cache that paces itself)
//
// ENGINE KNOBS: SHLS_UNDERFILL (lodUnderfillLimit, live 2), SHLS_UNDERFILL_BOOT
// (a different limit until reveal + 5 s, then SHLS_UNDERFILL), SHLS_ADD_CAP
// (at most N files join the scene per frame; an instance wrapper, the engine
// adds every completed file in the same frame), SHLS_COOLDOWN, SHLS_BUDGET.
//
// PER FRAME: engine step wall time plus the synchronous time inside the load
// callbacks the network released that frame (both main-thread work in a
// browser; image DECODE is excluded, as a browser does it off-thread), files
// completed, and splats the renderer wants but draws as nothing ("blank") or
// draws coarser than it wants ("coarse"), both counted only for octree nodes
// inside the camera frustum. Timings are floors from Dawn in Node, not browser
// numbers: compare policies against each other, never quote them as fps.

import fs from 'node:fs';
import path from 'node:path';
import * as pc from 'playcanvas';
import { createProbeApp, holdFrames, type WebGpuProbeContext } from '../probe/context';
import { mountStreamedSog, bootBudgetFor, sogBudgetForTier, SOG_LOD_BASE_DISTANCE, planRevealFloor, readResidentSplats, HOST_MOUNT_AVAILABLE } from './host-mount';
import { createLoadOrderer, type LoadOrderer, type InstanceLike } from '../../src/delivery/demand-order';
import { installOwnAllocator, type AllocInstanceLike, type BalancerOwnerLike, type OwnAllocatorHandle } from '../../src/delivery/own-allocator';
import { installSkipRefine } from '../../src/delivery/refine-skip';
import { installArrivalBatch, type ArrivalBatch } from '../../src/delivery/arrival-batch';
import { presizeAllocator } from '../../src/delivery/alloc-presize';
import { createGpuHeadroom, type GpuHeadroom } from '../../src/delivery/gpu-headroom';
import { SwModel } from './sw-model';
import { mountEngine, ENGINE_LOD_BASE_DISTANCE } from './engine-mount';
import { treeFromLodMeta, type LodMeta } from '../../src/runtime/tree';
import { nodeCoverage } from '../../src/runtime/select';
import { screenError } from '../../src/runtime/metrics';
import { localFrame, scoreRun } from '../runtime-sim/score';
import { SCENES, PATHS, VIEW, pose } from '../capture/paths.mjs';

const STEP_S = 1 / 60;
const SIM_TIMER_MIN_MS = 1000;
const REPO = process.cwd();
const PUBLIC = path.join(REPO, 'public');

type Net =
  | { kind: 'cold'; mbps: number; rttMs: number }
  | { kind: 'warm' }
  | { kind: 'paced'; mbps: number };

function parseNet(s: string): Net {
  const [k, a, b] = s.split(':');
  if (k === 'cold') return { kind: 'cold', mbps: Number(a ?? 25), rttMs: Number(b ?? 130) };
  if (k === 'paced') return { kind: 'paced', mbps: Number(a ?? 50) * 8 };
  return { kind: 'warm' };
}

interface Transfer {
  bytes: number;
  sent: number;
  firstByteAt: number;
  deliver: () => void;
  firstByte?: () => void;
}

// The engine's internals this bench reads. None of it is public API; the
// shapes are from playcanvas 2.21.4 (see gsplat-world-read.ts for the path).
interface NodeInfoLike { currentLod: number; optimalLod: number }
interface OctreeNodeLike { lods: Array<{ fileIndex: number; count: number }> ; bounds?: unknown }
interface OctreeInstanceLike {
  nodeInfos: NodeInfoLike[];
  octree: { nodes: OctreeNodeLike[]; nodeBoundsMinMax: Float32Array; fileResources: Map<number, unknown> };
  addFilePlacement(fileIndex: number): boolean;
}

export default async function engineLoop(ctx: WebGpuProbeContext) {
  const sceneId = process.env.SHLS_SCENE ?? 'aix';
  const pathId = process.env.SHLS_PATH ?? 'static';
  const scene = SCENES[sceneId];
  if (!scene) throw new Error(`unknown scene ${sceneId}`);
  const pathDef = (PATHS as Record<string, { durationS: number } | undefined>)[pathId];
  if (!pathDef) throw new Error(`unknown path ${pathId}`);
  const net = parseNet(process.env.SHLS_NET ?? 'warm');
  const env = (k: string) => (process.env[k] != null ? Number(process.env[k]) : null);
  // IMAGE QUALITY (paper 07, added 2026-12-03). All off by default, so every
  // result already on disk reproduces unchanged.
  //   SHLS_CAPTURE=0.5,1,2   save the engine's frame at those path times (s)
  //   SHLS_CAPTURE_DIR=sub   under rendering/probe/webgpu/out/
  //   SHLS_T0=s              hold the camera at the path's first pose for s
  //                          seconds before the path starts (a reference run
  //                          settles first); captures shift with it
  //   SHLS_LODBASE=d         lodBaseDistance for the mount (a huge value asks
  //                          every node for its finest level: the reference)
  const captureTimes = (process.env.SHLS_CAPTURE ?? '').split(',').filter(Boolean).map(Number);
  const captureDir = process.env.SHLS_CAPTURE_DIR ?? 'iq';
  const t0Settle = Number(process.env.SHLS_T0 ?? 0);
  const pathT = (simT: number) => Math.max(0, simT - t0Settle);
  const captures: Array<{ t: number; png: string; errRaw: number }> = [];
  if (captureTimes.length) fs.mkdirSync(path.join(REPO, 'bench', 'probe', 'out', captureDir), { recursive: true });
  const underfill = env('SHLS_UNDERFILL');
  const underfillBoot = env('SHLS_UNDERFILL_BOOT');
  const addCap = env('SHLS_ADD_CAP');
  const cooldown = env('SHLS_COOLDOWN');
  const budgetOverride = env('SHLS_BUDGET');
  /** SHLS_ORDER=1: re-sort the engine's load queue by what the camera sees
   *  (shls/src/delivery/demand-order.ts). SHLS_CONC: the loader's files in flight. */
  const dispatchN = env('SHLS_DISPATCH');
  const orderOn = env('SHLS_ORDER') === 1 || dispatchN != null;
  const rank = process.env.SHLS_RANK === 'gain' ? 'gain' as const : 'distance' as const;
  /** SHLS_REFINE=skip: shls/src/delivery/refine-skip.ts on the instance. */
  const skipRefine = process.env.SHLS_REFINE === 'skip';
  let skipInstalled = false;
  const conc = env('SHLS_CONC');
  /** SHLS_BATCH=1: shls/src/delivery/arrival-batch.ts on the instance
   *  (SHLS_BATCH_HOLD ms, SHLS_BATCH_MAX files). */
  const batchOn = env('SHLS_BATCH') === 1;
  let batch: ArrivalBatch | null = null;
  const batchTrace: Array<{ t: number; w: string; fi: number; d?: unknown }> = [];
  /** SHLS_ALLOC_TRACE=1: every allocator grow and forced full compaction in the
   *  engine's GSplatWorld (BlockAllocator: capacity starts at budget x 1.15 and
   *  grows by 1.15; a block that does not fit forces defrag(0) + full rebuild). */
  const allocTrace: Array<{ t: number; w: string; cap: number; used?: number }> = [];
  let allocWrapped = false;
  /** SHLS_PRESIZE=1: shls/src/delivery/alloc-presize.ts once a frame. */
  const presizeOn = env('SHLS_PRESIZE') === 1;
  const presizeLog: Array<{ t: number; r: string }> = [];
  /** The shared on-screen error score (see the block after measure()). */
  const shlsTree = treeFromLodMeta(JSON.parse(fs.readFileSync(path.join(PUBLIC, scene.bundle), 'utf8')) as LodMeta);
  const toTreeLocal = localFrame(scene as unknown as { rotation: [number, number, number]; scale: number });
  const shlsBlank = new Int8Array(shlsTree.nodeCount).fill(-1);
  const engineShown = new Int8Array(shlsTree.nodeCount);
  let engineToTree: Int32Array | null = null;
  let ownAlloc: OwnAllocatorHandle | null | 'pending' = process.env.SHLS_ALLOC === 'own' ? 'pending' : null;
  let ownLast: { total: number; b: number } | null = null;
  const scoreFrames: Array<{ t: number; err: number }> = [];
  // The same score with the app's loading cover ignored: what the engine has
  // on its nodes from the first frame, whether or not the mount has lifted the
  // cover. Added 2026-11-07 for paper 07: the cover is our app's gate, not the
  // engine's, and it can hold for a 20 s timeout the engine is not to blame for.
  const scoreFramesNoCover: Array<{ t: number; err: number }> = [];
  /** SHLS_HEADROOM=1: shls/src/delivery/gpu-headroom.ts (SHLS_HEADROOM_F, default 1.5). */
  const headroomOn = env('SHLS_HEADROOM') === 1;
  let headroom: GpuHeadroom | null = null;
  /** SHLS_PROFILE=1: every method of the engine's gsplat classes timed
   *  (inclusive), kept for frames over 200 ms. The classes are not exported,
   *  so live instances are found through the director and their prototypes
   *  wrapped. */
  const profileOn = env('SHLS_PROFILE') === 1;
  const methodMs = new Map<string, number>();
  const wrappedProtos = new Set<object>();
  const slowFrames: Array<{ t: number; ms: number; meth: Record<string, number> }> = [];
  const wrapProto = (obj: unknown, label: string) => {
    if (!obj || typeof obj !== 'object') return;
    const proto = Object.getPrototypeOf(obj) as Record<string, unknown> | null;
    if (!proto || wrappedProtos.has(proto)) return;
    wrappedProtos.add(proto);
    for (const k of Object.getOwnPropertyNames(proto)) {
      if (k === 'constructor') continue;
      const d = Object.getOwnPropertyDescriptor(proto, k);
      if (!d || typeof d.value !== 'function') continue;
      const fn = d.value as (...a: unknown[]) => unknown;
      const key = `${label}.${k}`;
      proto[k] = function (this: unknown, ...a: unknown[]) {
        const t = performance.now();
        try { return fn.apply(this, a); } finally { methodMs.set(key, (methodMs.get(key) ?? 0) + performance.now() - t); }
      };
    }
  };
  type AnyRec = Record<string, any>; // eslint-disable-line @typescript-eslint/no-explicit-any
  const discoverProfiled = () => {
    const dir = (app as unknown as { renderer: AnyRec }).renderer.gsplatDirector as AnyRec | null;
    if (!dir) return;
    wrapProto(dir, 'Director');
    for (const cam of (dir.camerasMap as Map<unknown, AnyRec>).values()) {
      for (const ld of (cam.layersMap as Map<unknown, AnyRec>).values()) {
        const m = ld.gsplatManager as AnyRec | undefined;
        if (!m) continue;
        wrapProto(m, 'Manager'); wrapProto(m.world, 'World'); wrapProto(m.renderer, 'Renderer');
        wrapProto(m.world?._allocator, 'Allocator'); wrapProto(m.world?._workBuffer, 'WorkBuffer');
        wrapProto(m.renderer?.projector, 'Projector'); wrapProto(m.renderer?.gpuSorter, 'RadixSort');
        for (const inst of ((m.world?._octreeInstances as Map<unknown, AnyRec>) ?? new Map()).values()) {
          wrapProto(inst, 'OctreeInst'); wrapProto(inst.octree, 'Octree'); wrapProto(inst.octree?.assetLoader, 'Loader');
          for (const r of ((inst.octree?.fileResources as Map<unknown, AnyRec>) ?? new Map()).values()) {
            wrapProto(r, 'SogResource'); wrapProto(r?.gsplatData, 'SogData');
          }
        }
      }
    }
  };

  let simT = 0;

  // ── sim-time timers (the reveal gate's fallbacks), as in the capture ─────
  const realSetTimeout = globalThis.setTimeout;
  const realClearTimeout = globalThis.clearTimeout;
  const simTimers = new Map<number, { due: number; fn: (...a: unknown[]) => void; args: unknown[] }>();
  let simTimerSeq = 0;
  (globalThis as unknown as { setTimeout: unknown }).setTimeout = ((fn: (...a: unknown[]) => void, ms?: number, ...args: unknown[]) => {
    if (typeof fn === 'function' && (ms ?? 0) >= SIM_TIMER_MIN_MS) {
      const id = ++simTimerSeq;
      simTimers.set(id, { due: simT + (ms as number) / 1000, fn, args });
      return { simTimer: id } as unknown as ReturnType<typeof setTimeout>;
    }
    return realSetTimeout(fn, ms, ...args);
  }) as unknown;
  (globalThis as unknown as { clearTimeout: unknown }).clearTimeout = ((h: unknown) => {
    const id = (h as { simTimer?: number } | null)?.simTimer;
    if (id != null) { simTimers.delete(id); return; }
    realClearTimeout(h as ReturnType<typeof setTimeout>);
  }) as unknown;
  const fireDueTimers = () => {
    for (const [id, tm] of [...simTimers.entries()].sort((a, b) => a[1].due - b[1].due)) {
      if (tm.due > simT + 1e-9) continue;
      simTimers.delete(id);
      tm.fn(...tm.args);
    }
  };
  const tick = () => new Promise<void>((r) => realSetTimeout(r, 1));
  const realWarn = console.warn.bind(console);
  console.warn = (...a: unknown[]) => { if (!String(a[0]).startsWith('[reveal]')) realWarn(...a); };

  // ── the network ─────────────────────────────────────────────────────────
  const active: Transfer[] = [];
  /** Deliveries released this frame; their callbacks run after the step. */
  let due: Array<() => void> = [];
  let bytesServed = 0;
  let requests = 0;
  const enqueue = (bytes: number, deliver: () => void, firstByte?: () => void) => {
    requests++;
    bytesServed += bytes;
    if (net.kind === 'warm') { firstByte?.(); due.push(deliver); return; }
    const rtt = net.kind === 'cold' ? net.rttMs / 1000 : 0;
    active.push({ bytes, sent: 0, firstByteAt: simT + rtt, deliver, firstByte });
  };
  /** Processor sharing over one frame of sim time, like server.mjs does in
   *  wall time. */
  const advanceNetwork = () => {
    if (net.kind === 'warm') return;
    let budgetB = (net.mbps * 1e6 / 8) * STEP_S;
    for (const t of active) {
      if (t.firstByte && t.firstByteAt <= simT) { t.firstByte(); t.firstByte = undefined; }
    }
    let open = active.filter((t) => t.firstByteAt <= simT && t.sent < t.bytes);
    while (budgetB > 1 && open.length) {
      const share = budgetB / open.length;
      const next: Transfer[] = [];
      for (const t of open) {
        const n = Math.min(t.bytes - t.sent, share);
        t.sent += n;
        budgetB -= n;
        if (t.sent < t.bytes) next.push(t);
      }
      if (next.length === open.length) break;
      open = next;
    }
    for (let i = active.length - 1; i >= 0; i--) {
      const t = active[i];
      if (t.firstByteAt <= simT && t.sent >= t.bytes) {
        due.push(t.deliver);
        active.splice(i, 1);
      }
    }
  };

  // ── SHLS_SW=cold|warm: the SHLS service worker between engine and link ────
  const swMode = process.env.SHLS_SW ?? null;
  let sw: SwModel | null = null;
  if (swMode === 'cold' || swMode === 'warm') {
    const manifestPath = scene.bundle.replace(/lod-meta\.json$/, 'manifest.shls.json');
    const disk = path.join(PUBLIC, manifestPath);
    sw = new SwModel(JSON.parse(fs.readFileSync(disk, 'utf8')), manifestPath, {
      send: (bytes, done, firstByte) => enqueue(bytes, done, firstByte),
      nextFrame: (fn) => { due.push(fn); },
      now: () => simT * 1000,
    }, swMode === 'warm', process.env.SHLS_SW_NETC === 'adapt' ? 'adapt' : env('SHLS_SW_NETC') ?? undefined);
    sw.attach(fs.statSync(disk).size);
  }

  // ── seams: serve from disk through the network model ─────────────────────
  const urlPath = (u: string): string => {
    let p = u;
    if (p.startsWith('file://') || /^https?:\/\//.test(p)) p = new URL(p).pathname;
    return decodeURIComponent(p.split('?')[0].split('#')[0]);
  };
  const pending = new Set<Promise<unknown>>();
  const track = <T>(p: Promise<T>): Promise<T> => {
    pending.add(p);
    p.finally(() => pending.delete(p)).catch(() => undefined);
    return p;
  };
  let callbackMs = 0;
  /** A callback that throws is logged, never called a second time: calling a
   *  loader back twice is its own bug, and would hide the first one. */
  const cbErrors: string[] = [];
  const timed = (fn: () => void, what: string) => {
    const t0 = performance.now();
    try { fn(); } catch (e) { cbErrors.push(`${what}: ${String((e as Error)?.stack ?? e).slice(0, 300)}`); }
    callbackMs += performance.now() - t0;
  };

  type HttpCb = (err: string | Error | null, res?: unknown) => void;
  const http = pc.http as unknown as { get: (u: string, a?: unknown, b?: unknown) => unknown };
  // SHLS_INDEX=<file>: answer the bundle's lod-meta.json request with this file
  // instead (same URL, so the engine resolves every file name inside the bundle
  // as usual). Added 2026-12-04 for paper 07's step table: the original layout
  // of a rebaked bundle is its index in .bake-backups/<bundle>/lod-meta.json,
  // and the shell bake leaves the original files in place. The score keeps
  // using the bundle's own tree: the two indexes hold the same nodes, bounds,
  // counts and levels, and differ only in which file a coarsest level is in.
  const indexOverride = process.env.SHLS_INDEX ? path.resolve(process.env.SHLS_INDEX) : null;
  http.get = (url: string, a?: unknown, b?: unknown) => {
    const cb = (typeof a === 'function' ? a : b) as HttpCb;
    const disk = indexOverride && urlPath(url) === scene.bundle ? indexOverride : path.join(PUBLIC, urlPath(url));
    const bytes = fs.existsSync(disk) ? fs.statSync(disk).size : 0;
    const via = (deliver: () => void) => { if (!sw?.request(urlPath(url), deliver)) enqueue(bytes, deliver); };
    via(() => {
      track((async () => {
        let json: unknown;
        try {
          json = JSON.parse(await fs.promises.readFile(disk, 'utf8'));
        } catch (e) {
          timed(() => cb(String(e)), `read ${disk}`);
          return;
        }
        timed(() => cb(null, json), `json ${url}`);
      })());
    });
    return null;
  };

  // IQ_W: render width (default 384, the size every earlier result used).
  const W = Number(process.env.IQ_W ?? 384);
  const H = Math.round((W * VIEW.height) / VIEW.width);
  const { app, camera } = await createProbeApp(ctx, W, H);
  type Decoded = { width: number; height: number; rgba: Uint8Array };
  const texHandler = app.loader.getHandler('texture') as unknown as {
    imgParser: {
      load(url: { load: string } | string, cb: (err: string | null, data?: Decoded) => void): void;
      open(url: string, data: Decoded, device: pc.GraphicsDevice, options?: Record<string, unknown>): pc.Texture;
    };
  };
  texHandler.imgParser.load = (url, cb) => {
    const p = urlPath(typeof url === 'string' ? url : url.load);
    const disk = path.join(PUBLIC, p);
    const bytes = fs.existsSync(disk) ? fs.statSync(disk).size : 0;
    const via = (deliver: () => void) => { if (!sw?.request(p, deliver)) enqueue(bytes, deliver); };
    via(() => {
      track((async () => {
        // Decoded before the callback and outside the timing: a browser
        // decodes an ImageBitmap off the main thread.
        let img: Decoded;
        try {
          img = await ctx.decodeImage(new Uint8Array(await fs.promises.readFile(disk)));
        } catch (e) {
          timed(() => cb(String(e)), `decode ${disk}`);
          return;
        }
        timed(() => cb(null, img), `img ${disk}`);
      })());
    });
  };
  texHandler.imgParser.open = (url, data, device, options = {}) =>
    new pc.Texture(device, { name: url, width: data.width, height: data.height, format: pc.PIXELFORMAT_RGBA8, mipmaps: false, levels: [data.rgba], ...options });

  camera.camera!.fov = VIEW.fovYDeg;
  camera.camera!.nearClip = 0.3;
  camera.camera!.farClip = 4000;
  const placeCamera = (t: number) => {
    const { pos, fwd } = pose(scene, pathId, t);
    camera.setPosition(pos[0], pos[1], pos[2]);
    camera.lookAt(pos[0] + fwd[0], pos[1] + fwd[1], pos[2] + fwd[2]);
  };
  placeCamera(0);
  const clock = holdFrames();
  app.start();

  // ── the live mount ──────────────────────────────────────────────────────
  const tier = 'discrete' as const;
  let budget = budgetOverride ?? sogBudgetForTier(tier, null);
  let coarseT: number | null = null;
  let refinedT: number | null = null;
  let revealWhy: string | null = null;
  // SHLS_LODMUL: with SHLS_BUDGET, the only dials the SHIPPED path has over the
  // engine's allocator. Added 2026-10-11 to test the balancer bail from here,
  // after `finalResident / budget` turned out to answer the question a browser
  // reading was supposed to. See `residentPct` in the result.
  const lodMul = process.env.SHLS_LODMUL != null ? Number(process.env.SHLS_LODMUL) : undefined;
  // SHLS_MOUNT=standalone: engine-mount.ts instead of the host application's
  // mount (added 2026-12-04 so the engine side can be published). Its budget is
  // the town's streamedBudget, which is what bootBudgetFor returns for these
  // four towns on the discrete tier (recorded as knobs.budget in every run).
  const standalone = process.env.SHLS_MOUNT === 'standalone' || !HOST_MOUNT_AVAILABLE;
  const handleP = standalone ? mountEngine({
    app, pc, url: scene.bundle, splatBudget: budgetOverride ?? scene.streamedBudget,
    lodBaseDistance: process.env.SHLS_LODBASE != null ? Number(process.env.SHLS_LODBASE) : ENGINE_LOD_BASE_DISTANCE, lodMultiplier: lodMul,
    rotation: scene.rotation as [number, number, number], scale: scene.scale,
    onCoarseComplete: () => { coarseT = simT; },
  }) : mountStreamedSog({
    app, pc, url: scene.bundle, splatBudget: budget, deviceTier: tier, handheld: false,
    lodBaseDistance: process.env.SHLS_LODBASE != null ? Number(process.env.SHLS_LODBASE) : SOG_LOD_BASE_DISTANCE, lodMultiplier: lodMul,
    rotation: scene.rotation, scale: scene.scale,
    onCoarseComplete: () => { coarseT = simT; },
    onRefined: (why?: string) => { refinedT = simT; revealWhy = why ?? null; },
    revealFloorSplats: (shell) => planRevealFloor({ coarseShell: shell, budget, arenaFloorSplats: undefined }).floorSplats,
  });
  // The index request is in the network model now, so the mount only
  // resolves once sim frames advance it.
  let handle: Awaited<typeof handleP> | null = null;
  void handleP.then((h) => { handle = h; });
  const g = (app.scene as unknown as { gsplat: Record<string, unknown> }).gsplat;
  // SHLS_LODMODE=error: PlayCanvas 2.22's error-driven allocation (spend the
  // budget on the upgrades that remove the most error per splat). The engine
  // defaults to 'distance'; 2.21 has no such setting, and 2.23 removed it.
  // Added 2026-11-07 for paper 07, so the comparison meets the engine at its best.
  if (process.env.SHLS_LODMODE) g.lodMode = process.env.SHLS_LODMODE;

  /** The octree instance, once the manager has made one. */
  const instance = (): OctreeInstanceLike | null => {
    const director = (app as unknown as { renderer?: { gsplatDirector?: { camerasMap?: Map<unknown, { layersMap?: Map<unknown, { gsplatManager?: { world?: { _octreeInstances?: Map<unknown, OctreeInstanceLike> } } }> }> } } }).renderer?.gsplatDirector;
    let found: OctreeInstanceLike | null = null;
    director?.camerasMap?.forEach((c) => c.layersMap?.forEach((l) => {
      l.gsplatManager?.world?._octreeInstances?.forEach((inst) => { found ??= inst; });
    }));
    return found;
  };

  // SHLS_ADD_CAP: at most N files join the scene per frame. The engine's
  // update() adds every completed file at once; pretending the (N+1)th is not
  // ready yet keeps it pending for the next frame. Instance-level wrapper.
  let addsThisFrame = 0;
  let wrapped = false;
  const wrapAdds = (inst: OctreeInstanceLike) => {
    if (wrapped || addCap == null) return;
    wrapped = true;
    const orig = inst.addFilePlacement.bind(inst);
    inst.addFilePlacement = (fi: number) => {
      if (addsThisFrame >= addCap && inst.octree.fileResources.has(fi)) return false;
      const ok = orig(fi);
      if (ok) addsThisFrame++;
      return ok;
    };
  };

  // ── per-frame measurement ───────────────────────────────────────────────
  const frustum = new pc.Frustum();
  const sphere = new pc.BoundingSphere();
  const worldOf = new pc.Mat4();
  const tmp = new pc.Vec3();
  const measure = (inst: OctreeInstanceLike) => {
    const cam = camera.camera!;
    frustum.setFromMat4(new pc.Mat4().mul2(cam.projectionMatrix, cam.viewMatrix));
    worldOf.copy(handle ? handle.entity.getWorldTransform() : pc.Mat4.IDENTITY);
    const b = inst.octree.nodeBoundsMinMax;
    let want = 0; let blank = 0; let coarse = 0; let drawn = 0; let behind = 0; let areaW = 0; let areaD = 0;
    const camPos = camera.getPosition();
    for (let n = 0; n < inst.nodeInfos.length; n++) {
      const info = inst.nodeInfos[n];
      if (info.optimalLod < 0) continue;
      const lods = inst.octree.nodes[n].lods;
      const lod = lods[info.optimalLod];
      if (!lod || lod.count <= 0) continue;
      const o = n * 6;
      tmp.set((b[o] + b[o + 3]) / 2, (b[o + 1] + b[o + 4]) / 2, (b[o + 2] + b[o + 5]) / 2);
      worldOf.transformPoint(tmp, sphere.center);
      sphere.radius = Math.hypot(b[o + 3] - b[o], b[o + 4] - b[o + 1], b[o + 5] - b[o + 2]) / 2;
      if (!frustum.containsSphere(sphere)) continue;
      want += lod.count;
      // Screen-size weight: the node's bounding sphere as a share of the
      // view, roughly (r/d)^2, capped at 1 when the camera is inside it.
      const dc = Math.max(sphere.radius, sphere.center.distance(camPos));
      const w = (sphere.radius / dc) ** 2;
      areaW += w;
      if (info.currentLod >= 0) areaD += w * Math.min(1, (lods[info.currentLod]?.count ?? 0) / lod.count);
      if (info.currentLod < 0) blank += lod.count;
      else {
        if (info.currentLod > info.optimalLod) {
          coarse += lod.count;
          behind += lod.count * (info.currentLod - info.optimalLod);
        }
        // DETAIL: the splats this node draws, as a share of the ones it
        // wants. Each level halves the count, so a node one level short
        // scores about 1/2 and three short about 1/8. "coarse" above is a
        // yes/no per node; this is how FAR short, which is what separates a
        // policy that gets every node close from one that finishes a few.
        drawn += Math.min(lods[info.currentLod]?.count ?? 0, lod.count);
      }
    }
    return { want, blank, coarse, drawn, behind, area: areaW > 0 ? areaD / areaW : 1 };
  };

  // The knobs are ENFORCED every frame, not set once: the mount's
  // applyGsplatPerfSettings writes lodUnderfillLimit = 2 when it runs (after
  // the index arrives, inside the loop) and again on every budget change, so
  // a value set here once was silently overwritten. Until 2026-09-22 every
  // underfill run on this bench measured the live 2, whatever it said.
  const bootUnderfill = underfillBoot ?? underfill;
  let underfillNow: number | null = bootUnderfill;
  let underfillRestored = underfillBoot == null;
  const enforceKnobs = () => {
    if (cooldown != null) g.cooldownTicks = cooldown;
    if (underfillNow != null) g.lodUnderfillLimit = underfillNow;
  };

  const frames: Array<{ t: number; ms: number; files: number; blank: number; coarse: number; want: number; drawn: number; behind: number; area: number; err: number }> = [];
  /** SHLS_TRACE_FRAMES=N: loader state for the first N frames, for debugging. */
  const traceFrames = env('SHLS_TRACE_FRAMES') ?? 0;
  const debug: Array<Record<string, unknown>> = [];
  const nSteps = Math.round((pathDef.durationS + t0Settle) / STEP_S);
  let lastResources = 0;
  let budgetSet = false;
  let orderer: LoadOrderer | null = null;
  for (let k = 0; k <= nSteps; k++) {
    simT = k * STEP_S;
    placeCamera(pathT(simT));
    fireDueTimers();
    if (handle && !budgetSet) {
      budgetSet = true;
      if (budgetOverride == null && standalone) {
        budget = scene.streamedBudget;
        (handle as { setSplatBudget(n: number): void }).setSplatBudget(budget);
      } else if (budgetOverride == null) {
        budget = bootBudgetFor(tier, null, (handle as { coarseShell: number }).coarseShell, scene.streamedBudget, false, false);
        (handle as { setSplatBudget(n: number): void }).setSplatBudget(budget);
      }
    }
    if (!underfillRestored && refinedT != null && simT >= refinedT + 5) {
      underfillRestored = true;
      underfillNow = underfill ?? 2;
    }
    enforceKnobs();
    advanceNetwork();
    const released = due;
    due = [];
    callbackMs = 0;
    addsThisFrame = 0;
    if (profileOn) { discoverProfiled(); methodMs.clear(); }
    for (const d of released) d();
    // Let this frame's releases read from disk, decode and call back, so what
    // the network finished this frame is in the engine's hands before it steps.
    while (pending.size) await tick();
    const inst = instance();
    if (inst) wrapAdds(inst);
    if (inst && conc != null) {
      const ld = (inst.octree as unknown as { assetLoader?: { maxConcurrentLoads: number } }).assetLoader;
      if (ld) ld.maxConcurrentLoads = conc;
    }
    if (skipRefine && inst && !skipInstalled) {
      skipInstalled = installSkipRefine(inst as unknown as InstanceLike);
      if (!skipInstalled) throw new Error('skip refine: engine methods not found');
    }
    if (orderOn && handle && !orderer) {
      orderer = createLoadOrderer({
        app, pc, camera, entity: (handle as { entity: pc.Entity }).entity, dispatch: dispatchN ?? undefined, rank,
        fallbackLevels: skipRefine ? 16 : undefined,
      });
    }
    if (batchOn && inst && handle && !batch) {
      batch = installArrivalBatch(inst, {
        pc, camera, entity: (handle as { entity: pc.Entity }).entity, now: () => simT * 1000,
        armed: () => refinedT != null,
        holdMs: env('SHLS_BATCH_HOLD') ?? undefined, maxHeld: env('SHLS_BATCH_MAX') ?? undefined,
        onEvent: process.env.SHLS_BATCH_TRACE ? (w, fi, d) => { if (batchTrace.length < 400) batchTrace.push({ t: +simT.toFixed(3), w, fi, d }); } : undefined,
      });
      if (!batch) throw new Error('arrival batch: engine methods not found');
    }
    // SHLS_ALLOC=own: OUR level allocator, the engine's loader and renderer.
    // See shls/src/delivery/own-allocator.ts for why allocation alone is the
    // thing worth injecting.
    if (ownAlloc === 'pending') {
      const i2 = instance() as unknown as AllocInstanceLike | null;
      const world = (app as unknown as { renderer?: { gsplatDirector?: { camerasMap?: Map<unknown, { layersMap?: Map<unknown, { gsplatManager?: { world?: BalancerOwnerLike } }> }> } } })
        .renderer?.gsplatDirector?.camerasMap?.values().next().value?.layersMap?.values().next().value?.gsplatManager?.world ?? null;
      if (i2) {
        ownAlloc = installOwnAllocator(i2, world, {
          tree: shlsTree,
          budget: () => budget,
          camera: () => ({ fovY: (VIEW.fovYDeg * Math.PI) / 180, aspect: VIEW.width / VIEW.height, heightPx: VIEW.height }),
          offscreenWeight: env('SHLS_OFF') ?? undefined,
          onEvaluate: (total, b) => { ownLast = { total, b }; },
        });
        if (!ownAlloc) throw new Error('own allocator: engine methods or node match not found');
      }
    }
    if (process.env.SHLS_ALLOC_TRACE && !allocWrapped) {
      const world = (app as unknown as { renderer?: { gsplatDirector?: { camerasMap?: Map<unknown, { layersMap?: Map<unknown, { gsplatManager?: { world?: { _allocator?: Record<string, unknown> } } }> }> } } })
        .renderer?.gsplatDirector?.camerasMap?.values().next().value?.layersMap?.values().next().value?.gsplatManager?.world;
      const al = world?._allocator as { grow: (c: number) => void; updateAllocation: (a: unknown[], b: unknown[]) => boolean; capacity: number; _usedSize: number } | undefined;
      if (al) {
        allocWrapped = true;
        allocTrace.push({ t: +simT.toFixed(3), w: 'start', cap: al.capacity, used: al._usedSize });
        const grow = al.grow.bind(al);
        al.grow = (c: number) => { allocTrace.push({ t: +simT.toFixed(3), w: 'grow', cap: c, used: al._usedSize }); grow(c); };
        const upd = al.updateAllocation.bind(al);
        al.updateAllocation = (a: unknown[], b: unknown[]) => { const full = upd(a, b); if (full) allocTrace.push({ t: +simT.toFixed(3), w: 'full', cap: al.capacity, used: al._usedSize }); return full; };
      }
    }
    enforceKnobs();
    const t0 = performance.now();
    if (presizeOn) {
      const r = presizeAllocator(app);
      if (r !== presizeLog[presizeLog.length - 1]?.r) presizeLog.push({ t: +simT.toFixed(3), r });
    }
    orderer?.update(STEP_S);
    batch?.frame();
    if (headroomOn && !headroom) headroom = createGpuHeadroom(app, { factor: env('SHLS_HEADROOM_F') ?? undefined, coverUp: env('SHLS_COVER_PRESIZE') === 1 ? () => refinedT == null : undefined });
    headroom?.frame();
    await clock.step(1);
    const stepMs = performance.now() - t0;
    // One real turn of the event loop per frame, as a browser has between
    // animation frames. Without it the held frame loop runs back to back on
    // microtasks alone, and Dawn's buffer-map callbacks (the engine's per-file
    // GPU readback) never get to run: a file then sits "loading" until some
    // unrelated delivery happens to yield, which read as a 15 s coarse stall
    // that no browser would have.
    await tick();
    const res = inst ? inst.octree.fileResources.size : 0;
    const m = inst ? measure(inst) : { want: 0, blank: 0, coarse: 0, drawn: 0, behind: 0, area: 1 };
    // THE SHARED SCORE (runtime-sim/score.ts): the on-screen error of what the
    // engine shows (its currentLod per node), the cover counted as blank, so
    // this run and the SHLS runtime's are judged by the same code.
    {
      const { pos, fwd } = pose(scene, pathId, pathT(simT));
      const cov = nodeCoverage(shlsTree, toTreeLocal(pos, fwd));
      let shownNow = shlsBlank;
      if (refinedT != null && inst) {
        if (!engineToTree) {
          const key = (a: ArrayLike<number>, o: number) => Array.from({ length: 6 }, (_, k) => Math.round(a[o + k] * 1000)).join(',');
          const byKey = new Map<string, number>();
          for (let i = 0; i < shlsTree.nodeCount; i++) byKey.set(key(shlsTree.bounds, i * 6), i);
          engineToTree = new Int32Array(inst.nodeInfos.length).map((_, n) => byKey.get(key(inst.octree.nodeBoundsMinMax, n * 6)) ?? -1);
        }
        engineShown.fill(-1);
        for (let n = 0; n < engineToTree.length; n++) {
          const k = engineToTree[n];
          if (k >= 0) engineShown[k] = inst.nodeInfos[n].currentLod;
        }
        shownNow = engineShown;
      }
      scoreFrames.push({ t: simT, err: screenError(shlsTree, cov, shownNow) });
      if (inst) {
        if (!engineToTree) {
          const key = (a: ArrayLike<number>, o: number) => Array.from({ length: 6 }, (_, k) => Math.round(a[o + k] * 1000)).join(',');
          const byKey = new Map<string, number>();
          for (let i = 0; i < shlsTree.nodeCount; i++) byKey.set(key(shlsTree.bounds, i * 6), i);
          engineToTree = new Int32Array(inst.nodeInfos.length).map((_, n) => byKey.get(key(inst.octree.nodeBoundsMinMax, n * 6)) ?? -1);
        }
        const raw = new Int32Array(engineShown.length).fill(-1);
        for (let n = 0; n < engineToTree.length; n++) {
          const k = engineToTree[n];
          if (k >= 0) raw[k] = inst.nodeInfos[n].currentLod;
        }
        scoreFramesNoCover.push({ t: simT, err: screenError(shlsTree, cov, raw) });
      } else {
        scoreFramesNoCover.push({ t: simT, err: screenError(shlsTree, cov, shlsBlank) });
      }
    }
    // The frame the engine just presented, at a fixed path time. errRaw is the
    // same frame's no-cover score, so a reference can be checked for being at
    // full detail (0) rather than assumed to be.
    for (const ct of captureTimes) {
      if (Math.abs(pathT(simT) - ct) >= STEP_S / 2 || simT < t0Settle - 1e-9) continue;
      const shot = await ctx.readback(app.graphicsDevice);
      const name = `${captureDir}/t${ct.toFixed(2).padStart(6, '0')}`;
      ctx.savePng(name, shot, W, H);
      captures.push({ t: ct, png: `${name}.png`, errRaw: scoreFramesNoCover[scoreFramesNoCover.length - 1]?.err ?? -1 });
    }
    if (traceFrames > 0 && k < traceFrames) {
      const ld = (inst?.octree as unknown as { assetLoader?: { _currentlyLoading: Set<string>; _loadQueue: string[] } } | undefined)?.assetLoader;
      debug.push({
        t: Math.round(simT * 1000) / 1000, released: released.length, inFlight: active.length, nextDue: due.length,
        loading: ld?._currentlyLoading.size ?? -1, queued: ld?._loadQueue.length ?? -1,
        loadingUrls: ld ? [...ld._currentlyLoading].slice(0, 4) : [],
        pendingPlacements: (inst as unknown as { pending?: Set<number> } | null)?.pending?.size ?? -1,
        resources: res,
      });
    }
    const diagAt = env('SHLS_DIAG_AT');
    if (inst && diagAt != null && Math.abs(simT - diagAt) < STEP_S / 2) {
      const ld = (inst.octree as unknown as { assetLoader?: { _currentlyLoading: Set<string>; _loadQueue: string[]; _failed: Set<string>; maxConcurrentLoads: number } }).assetLoader;
      const files = (inst.octree as unknown as { files: Array<{ url: string }> }).files;
      const cam = camera.camera!;
      frustum.setFromMat4(new pc.Mat4().mul2(cam.projectionMatrix, cam.viewMatrix));
      worldOf.copy(handle ? (handle as { entity: pc.Entity }).entity.getWorldTransform() : pc.Mat4.IDENTITY);
      const bb = inst.octree.nodeBoundsMinMax;
      const rows: Array<Record<string, unknown>> = [];
      const stateOf = (fi: number) => {
        if (fi < 0) return 'none';
        const u = files[fi]?.url;
        if (inst.octree.fileResources.has(fi)) return 'res';
        if (ld?._currentlyLoading.has(u)) return 'loading';
        if (ld?._loadQueue.includes(u)) return `q${ld._loadQueue.indexOf(u)}`;
        if (ld?._failed.has(u)) return 'FAILED';
        return 'idle';
      };
      for (let n = 0; n < inst.nodeInfos.length; n++) {
        const info = inst.nodeInfos[n] as NodeInfoLike & { worldDistance?: number };
        if (info.optimalLod < 0) continue;
        const o = n * 6;
        tmp.set((bb[o] + bb[o + 3]) / 2, (bb[o + 1] + bb[o + 4]) / 2, (bb[o + 2] + bb[o + 5]) / 2);
        worldOf.transformPoint(tmp, sphere.center);
        sphere.radius = Math.hypot(bb[o + 3] - bb[o], bb[o + 4] - bb[o + 1], bb[o + 5] - bb[o + 2]) / 2;
        if (!frustum.containsSphere(sphere)) continue;
        const lods = inst.octree.nodes[n].lods;
        rows.push({ n, d: Math.round(info.worldDistance ?? -1), opt: info.optimalLod, cur: info.currentLod,
          files: lods.map((l, i) => `${i}:${l.fileIndex}:${stateOf(l.fileIndex)}`).join(' ') });
      }
      rows.sort((a, b2) => (a.d as number) - (b2.d as number));
      debug.push({ diagAt: simT, conc: ld?.maxConcurrentLoads, loading: ld ? [...ld._currentlyLoading] : [], queue: ld?._loadQueue.slice(0, 40), queueLen: ld?._loadQueue.length, failed: ld ? [...ld._failed] : [], inView: rows.slice(0, 40), inViewCount: rows.length });
    }
    frames.push({
      t: Math.round(simT * 1000) / 1000, ms: Math.round((stepMs + callbackMs) * 100) / 100,
      files: Math.max(0, res - lastResources), blank: m.blank, coarse: m.coarse, want: m.want,
      drawn: m.drawn, behind: m.behind, area: Math.round(m.area * 1000) / 1000,
      // The no-cover score of this frame (added 2026-12-03 for paper 07's curves).
      err: Math.round((scoreFramesNoCover[scoreFramesNoCover.length - 1]?.err ?? -1) * 10000) / 10000,
    });
    lastResources = res;
    if (profileOn && stepMs + callbackMs > 200) {
      const meth: Record<string, number> = {};
      methodMs.forEach((v, k) => { if (v >= 5) meth[k] = Math.round(v); });
      slowFrames.push({ t: Math.round(simT * 1000) / 1000, ms: Math.round(stepMs + callbackMs), meth });
    }
  }
  clock.release();

  // ── summary ─────────────────────────────────────────────────────────────
  const ms = frames.map((f) => f.ms).sort((a, b) => a - b);
  const q = (p: number) => ms[Math.min(ms.length - 1, Math.floor(p * (ms.length - 1)))];
  const after = (t0: number | null) => frames.filter((f) => t0 != null && f.t >= t0);
  const play = after(refinedT);
  const blankS = play.reduce((s, f) => s + (f.want > 0 ? f.blank / f.want : 0), 0) * STEP_S;
  const coarseS = play.reduce((s, f) => s + (f.want > 0 ? f.coarse / f.want : 0), 0) * STEP_S;
  const worstFrames = [...frames].sort((a, b) => b.ms - a.ms).slice(0, 5);
  const detailOf = (f: { want: number; drawn: number }) => (f.want > 0 ? f.drawn / f.want : 1);
  // Over a FIXED window, from the first complete coarse picture to the end,
  // with the loading cover counted as nothing shown: a policy that lifts the
  // cover later must not score better for having fewer frames to judge.
  const fromOpen = after(coarseT);
  const shownDetail = (f: { t: number; want: number; drawn: number }) => (refinedT != null && f.t >= refinedT ? detailOf(f) : 0);
  const detailDeficitS = fromOpen.reduce((s, f) => s + (1 - shownDetail(f)), 0) * STEP_S;
  const areaDeficitS = fromOpen.reduce((s, f) => s + (1 - (refinedT != null && f.t >= refinedT ? f.area : 0)), 0) * STEP_S;
  const levelsBehind = play.length ? play.reduce((s, f) => s + (f.want > 0 ? f.behind / f.want : 0), 0) / play.length : 0;
  /** First sim time the in-view detail reached x, after the cover lifted. */
  const firstAt = (x: number) => play.find((f) => detailOf(f) >= x)?.t ?? null;
  const perSecond: number[] = [];
  for (let s = 0; s < Math.ceil(pathDef.durationS); s++) {
    const w = frames.filter((f) => f.t >= s && f.t < s + 1);
    perSecond.push(w.length ? Math.round((w.reduce((a, f) => a + detailOf(f), 0) / w.length) * 1000) / 1000 : 0);
  }
  const areaPerSecond: number[] = [];
  for (let s = 0; s < Math.ceil(pathDef.durationS); s++) {
    const w = frames.filter((f) => f.t >= s && f.t < s + 1);
    areaPerSecond.push(w.length ? Math.round((w.reduce((a, f) => a + f.area, 0) / w.length) * 1000) / 1000 : 0);
  }
  const out = {
    scene: sceneId, path: pathId, net: process.env.SHLS_NET ?? 'warm',
    knobs: { underfill, underfillBoot, addCap, cooldown, budget, lodMul: lodMul ?? null, alloc: process.env.SHLS_ALLOC ?? 'engine', order: orderOn, dispatch: dispatchN, rank, skipRefine, conc, batch: batchOn },
    ownAlloc: ownAlloc && ownAlloc !== 'pending' ? { mapped: ownAlloc.mapped, last: ownLast } : null,
    batch: batch ? batch.stats() : null,
    batchTrace: batchTrace.length ? batchTrace : undefined,
    allocTrace: allocTrace.length ? allocTrace : undefined,
    presize: presizeOn ? presizeLog : undefined,
    slowFrames: profileOn ? slowFrames : undefined,
    shlsScoreNoCover: scoreRun(scoreFramesNoCover, STEP_S),
    shlsScore: { ...scoreRun(scoreFrames, STEP_S), mapped: engineToTree ? Array.from(engineToTree).filter((k) => k >= 0).length : 0, treeNodes: shlsTree.nodeCount },
    headroom: headroom ? headroom.stats() : undefined,
    coarseT, refinedT, requests, mb: Math.round(bytesServed / 1e5) / 10,
    frameMs: { p50: q(0.5), p95: q(0.95), p99: q(0.99), max: ms[ms.length - 1] },
    over50ms: frames.filter((f) => f.ms > 50).length,
    over100ms: frames.filter((f) => f.ms > 100).length,
    /** Seconds (after the cover lifts) of in-view detail drawn as nothing /
     *  drawn coarser than wanted, as a fraction of wanted splats. */
    blankS: Math.round(blankS * 100) / 100,
    coarseS: Math.round(coarseS * 100) / 100,
    revealWhy,
    sw: sw ? { ...sw.stats, wire: sw.wireSnapshot() } : null,
    /** Seconds of in-view detail missing from the coarse gate's opening to
     *  the end, cover counted as nothing, where detail = splats drawn /
     *  splats wanted (see measure()). Lower is better. */
    detailDeficitS: Math.round(detailDeficitS * 100) / 100,
    /** The same, each node weighted by its size on screen instead of by its
     *  splat count: near nodes still count most, but not by their density. */
    areaDeficitS: Math.round(areaDeficitS * 100) / 100,
    /** Mean LOD levels short, per wanted splat, after the cover lifts. */
    levelsBehind: Math.round(levelsBehind * 100) / 100,
    detailAt: { d50: firstAt(0.5), d80: firstAt(0.8), d95: firstAt(0.95) },
    detailPerSecond: perSecond,
    areaPerSecond,
    maxFilesInAFrame: Math.max(...frames.map((f) => f.files)),
    worstFrames,
    finalResident: readResidentSplats(app),
    /**
     * Resident splats as a share of the budget they were allowed.
     *
     * THE ONE NUMBER THAT SEPARATES TWO CAUSES OF A BLURRY FAR FIELD, and it
     * was sitting one division away for weeks. Well under 100 beside a coarse
     * picture means the balancer left budget unspent, which is the bail in
     * 2.21.4's GSplatBudgetBalancer.balance(). At or near 100 means the
     * distance bands spent it all and the fix is a different one. Measured
     * 2026-10-11: la-sarraz static 62.0% with levelsBehind 1, aix static 99.1%
     * with levelsBehind 0.05. Two different problems in two towns.
     */
    residentPct: budget > 0 ? Math.round((readResidentSplats(app) / budget) * 1000) / 10 : 0,
    callbackErrors: cbErrors.slice(0, 5),
    captures: captures.length ? captures : undefined,
    engineVersion: (pc as unknown as { version?: string }).version ?? null,
    lodBase: process.env.SHLS_LODBASE ?? null, t0Settle,
    index: indexOverride ? path.relative(REPO, indexOverride).split(path.sep).join('/') : scene.bundle,
    lodMode: process.env.SHLS_LODMODE ?? null,
    underfillEnforced: underfill,
    mount: standalone ? 'standalone' : 'host',
  };
  const dir = path.join(REPO, 'bench', 'results', 'engine-loop');
  fs.mkdirSync(dir, { recursive: true });
  const tag = [sceneId, pathId, (process.env.SHLS_NET ?? 'warm').replace(/:/g, '-'),
    underfill != null ? `u${underfill}` : '', underfillBoot != null ? `ub${underfillBoot}` : '',
    addCap != null ? `cap${addCap}` : '', orderOn ? (dispatchN != null ? `d${dispatchN}` : 'ord') : '', orderOn && rank === 'gain' ? 'g' : '', skipRefine ? 'skip' : '', swMode ? `sw${swMode}` : '', process.env.SHLS_SW_NETC ? `n${process.env.SHLS_SW_NETC}` : '', conc != null ? `k${conc}` : '', batchOn ? `b${env('SHLS_BATCH_MAX') ?? 6}-${env('SHLS_BATCH_HOLD') ?? 3000}` : '', presizeOn ? 'pre' : '', headroom ? `hr${env('SHLS_HEADROOM_F') ?? 1.5}` : '', env('SHLS_COVER_PRESIZE') === 1 ? 'cp' : '', cooldown != null ? `c${cooldown}` : '', process.env.SHLS_TAG ?? ''].filter(Boolean).join('.');
  fs.writeFileSync(path.join(dir, `${tag}.json`), JSON.stringify({ ...out, cbErrors, frames, debug }));
  return out;
}

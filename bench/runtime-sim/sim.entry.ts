// The SHLS runtime (shls/src/runtime) on the engine-in-the-loop bench's world:
// same camera paths, view, scene placement, splat budget and modelled link,
// scored with the same on-screen error the engine run now reports. No GPU:
// this compares DECISIONS (what to want, fetch, keep, show), not drawing.
//
//   SIM_SCENE=la-sarraz SIM_PATH=static SIM_NET=cold:100:20 \
//     node bench/probe/run.mjs bench/runtime-sim/sim.entry.ts
//
// A file costs one round trip, then all its bytes (meta.json and every image)
// share the link with whatever else is on it: the SHLS worker starts a file's
// images with its meta.json (AHEAD), so this is how the engine bench's worker
// model moves them too. SIM_INFLIGHT (default 2), SIM_OFF (off-screen weight,
// default 0.1), SIM_BUDGET override the runtime's knobs.

// The renderer's page size: the pool is allocated in pages of this many splats.
const POOL_PAGE = 1 << 16;
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { treeFromLodMeta, type LodMeta } from '../../src/runtime/tree';
import { createShlsRuntime } from '../../src/runtime/runtime';
import { screenError } from '../../src/runtime/metrics';
import { nodeCoverage } from '../../src/runtime/select';
import { shlsVisibility, type ShlsVisibilityHeader } from '../../src/runtime/visibility';
import { localFrame, scoreRun } from './score';
import { repackShell } from './shell-repack';
import { SCENES, PATHS, pose } from '../capture/paths.mjs';

const STEP_S = 1 / 60;
const REPO = process.cwd();
const PUBLIC = path.join(REPO, 'public');

type SceneDef = { id: string; bundle: string; rotation: [number, number, number]; scale: number; streamedBudget: number; spawn: [number, number, number]; yaw: number };

export default async function sim() {
  const sceneId = process.env.SIM_SCENE ?? 'la-sarraz';
  const pathId = process.env.SIM_PATH ?? 'static';
  const scene = (SCENES as Record<string, SceneDef>)[sceneId];
  const pathDef = (PATHS as Record<string, { durationS: number }>)[pathId];
  const [kind, a, b] = (process.env.SIM_NET ?? 'cold:100:20').split(':');
  const mbps = kind === 'cold' ? Number(a) : Infinity;
  const rttS = kind === 'cold' ? Number(b) / 1000 : 0;
  const num = (k: string) => (process.env[k] != null ? Number(process.env[k]) : undefined);
  const budget = num('SIM_BUDGET') ?? scene.streamedBudget;

  const bundleDir = path.join(PUBLIC, path.dirname(scene.bundle));
  // SIM_INDEX=<file>: read this lod-meta.json instead of the bundle's own, with
  // its file names still resolved inside the bundle. Added 2026-12-04 for paper
  // 07's step table: the shell bake keeps the original index in
  // .bake-backups/<bundle>/lod-meta.json and leaves the original files in place,
  // so the original layout can be streamed without copying the bundle.
  const indexFile = process.env.SIM_INDEX ? path.resolve(process.env.SIM_INDEX) : path.join(PUBLIC, scene.bundle);
  const meta = JSON.parse(fs.readFileSync(indexFile, 'utf8')) as LodMeta;
  let tree = treeFromLodMeta(meta);
  // Bytes per file: its meta.json and every image it names. Kept apart too, for
  // SIM_GRAN=split below.
  const metaBytes: number[] = [];
  const imageBytes: number[][] = [];
  let fileBytes = tree.fileUrls.map((u, f) => {
    const m = path.join(bundleDir, u);
    metaBytes[f] = fs.statSync(m).size;
    imageBytes[f] = [];
    const j = JSON.parse(fs.readFileSync(m, 'utf8')) as Record<string, { files?: string[] }>;
    for (const v of Object.values(j)) for (const x of v?.files ?? []) imageBytes[f].push(fs.statSync(path.join(path.dirname(m), x)).size);
    return metaBytes[f] + imageBytes[f].reduce((a, b) => a + b, 0);
  });
  // The index as the SHLS worker fetches it: its gzipped copy when the bundle
  // has one (the engine bench's worker model does the same). An override is
  // gzipped here, so both layouts pay for their index the same way.
  const gz = path.join(PUBLIC, scene.bundle + '.gz');
  const indexBytes = process.env.SIM_INDEX
    ? zlib.gzipSync(fs.readFileSync(indexFile), { level: 9 }).length
    : fs.statSync(fs.existsSync(gz) ? gz : path.join(PUBLIC, scene.bundle)).size;

  // ── the link: processor sharing, one round trip before each first byte ──
  let t = 0;
  let bytesIn = 0;
  const active: Array<{ bytes: number; sent: number; firstAt: number; done: () => void }> = [];
  const send = (bytes: number) => new Promise<void>((resolve) => {
    if (!Number.isFinite(mbps)) { bytesIn += bytes; resolve(); return; }
    active.push({ bytes, sent: 0, firstAt: t + rttS, done: resolve });
  });
  const advance = () => {
    let budgetB = (mbps * 1e6 / 8) * STEP_S;
    let open = active.filter((x) => x.firstAt <= t && x.sent < x.bytes);
    while (budgetB > 1 && open.length) {
      const share = budgetB / open.length;
      const next: typeof open = [];
      for (const x of open) {
        const n = Math.min(x.bytes - x.sent, share);
        x.sent += n; budgetB -= n; bytesIn += n;
        if (x.sent < x.bytes) next.push(x);
      }
      if (next.length === open.length) break;
      open = next;
    }
    for (let i = active.length - 1; i >= 0; i--) {
      const x = active[i];
      if (x.firstAt <= t && x.sent >= x.bytes) { active.splice(i, 1); x.done(); }
    }
  };

  // The index crosses the link first, as the mount waits for it.
  let indexIn = false;
  void send(indexBytes).then(() => { indexIn = true; });

  // SIM_SHELL=sidecar prices the pinned shell as one level-pure file instead of
  // the whole of every file that happens to carry a coarsest level. See
  // shell-repack.ts: the runtime is unchanged, only the layout is.
  const repack = process.env.SIM_SHELL === 'sidecar' ? repackShell(tree, fileBytes) : null;
  if (repack) {
    tree = repack.tree;
    fileBytes = repack.fileBytes;
    console.log(`[shell] ${repack.beforeFiles} files / ${(repack.beforeBytes / 1e6).toFixed(1)} MB -> 1 file / ${(repack.shellBytes / 1e6).toFixed(2)} MB for ${repack.shellSplats.toLocaleString()} splats`);
  }

  // SIM_OCC=1: hand the occlusion bake's row to selection, as the deployed
  // stack does (its occlusionRowFor). Added
  // 2026-12-03 for paper 07's ablation; off by default, so every result on
  // disk reproduces. SIM_OCCW: the weight of a hidden node (default 0).
  let occlusionRowFor: ((pos: readonly [number, number, number]) => Uint8Array | null) | undefined;
  if (process.env.SIM_OCC === '1') {
    const dir = path.join(PUBLIC, path.dirname(scene.bundle));
    const vis = shlsVisibility(
      JSON.parse(fs.readFileSync(path.join(dir, 'visibility.json'), 'utf8')) as ShlsVisibilityHeader,
      new Uint8Array(fs.readFileSync(path.join(dir, 'visibility.bin'))),
      tree.nodeCount,
    );
    occlusionRowFor = (pos) => vis.rowFor(pos);
  }
  // SIM_GRAN=split: a file's meta.json crosses the link first, then each of its
  // images as its own request, every request after its own round trip. This is
  // how the engine bench (engine-loop/loop.entry.ts) moves the engine's files:
  // pc.http.get for the meta.json, then the texture loader once per image.
  // Default `file`: one round trip, then all the file's bytes (SHLS's worker).
  // Added 2026-12-04 for paper 07's step table.
  const split = process.env.SIM_GRAN === 'split';
  if (split && repack) throw new Error('SIM_GRAN=split is not defined for SIM_SHELL=sidecar');
  const rt = createShlsRuntime({
    tree, budget,
    fetchFile: (f) => (split
      ? send(metaBytes[f]).then(() => Promise.all(imageBytes[f].map((b) => send(b)))).then(() => undefined)
      : send(fileBytes[f])),
    inFlight: num('SIM_INFLIGHT'),
    offscreenWeight: num('SIM_OFF'),
    occlusionRowFor,
    occludedWeight: num('SIM_OCCW'),
    // SIM_ALLOC=scale runs the engine's current algorithm instead of ours.
    allocator: process.env.SIM_ALLOC === 'scale' ? 'scale' : 'heap',
    scaleBaseDistance: num('SIM_LODBASE'),
    scaleMultiplier: num('SIM_LODMUL'),
    // SIM_ORDER=engine: fetch in PlayCanvas 2.23's order (coarser files
    // first, scene-wide) instead of by on-screen error removed per splat.
    fetchOrder: process.env.SIM_ORDER === 'engine' ? 'engine' : 'value',
    // SIM_POOL=<x>: a hard GPU pool of x times the budget plus 8 pages, files
    // costed in whole pages, as the viewer (www/viewer.ts) and the deployed
    // renderer allocate it. Unset: no pool limit, as every result before
    // 2026-12-04 was run (the resident cap then only lets go of unwanted files).
    ...(num('SIM_POOL') ? {
      residentLimit: Math.ceil(budget * num('SIM_POOL')!) + 8 * POOL_PAGE,
      fileCost: (f: number) => Math.ceil(tree.fileSplats[f] / POOL_PAGE) * POOL_PAGE,
    } : {}),
  });
  const toLocal = localFrame(scene);
  const blank = new Int8Array(tree.nodeCount).fill(-1);

  const frames: Array<{ t: number; err: number; shown: number; resident: number }> = [];
  let coverT: number | null = null;
  const steps = Math.round(pathDef.durationS / STEP_S);
  for (let k = 0; k < steps; k++) {
    t = k * STEP_S;
    advance();
    // Let resolved fetches land before the tick, as a frame's callbacks do.
    await new Promise((r) => setImmediate(r));
    const { pos, fwd } = pose(scene, pathId, t);
    const view = toLocal(pos, fwd);
    if (!indexIn) { frames.push({ t, err: screenError(tree, nodeCoverage(tree, view), blank), shown: 0, resident: 0 }); continue; }
    const st = rt.tick(view, t * 1000);
    if (coverT == null && st.viewReady) coverT = t;
    // Under the cover nothing is seen: scored as every node blank.
    const err = screenError(tree, st.selection!, coverT == null ? blank : st.shown);
    frames.push({ t, err, shown: st.shownSplats, resident: st.residentSplats });
  }

  const st = rt.state();
  const out = {
    contender: process.env.SIM_ALLOC === 'scale' ? 'shls-runtime-scale' : 'shls-runtime',
    shell: process.env.SIM_SHELL ?? 'coarsest',
    occlusion: occlusionRowFor ? { weight: num('SIM_OCCW') ?? 0 } : null,
    knobs: { pool: num('SIM_POOL') ?? null, off: num('SIM_OFF') ?? 0.1, inFlight: num('SIM_INFLIGHT') ?? 2, alloc: process.env.SIM_ALLOC ?? 'heap', gran: split ? 'split' : 'file', order: process.env.SIM_ORDER ?? 'value' },
    index: process.env.SIM_INDEX ? path.relative(REPO, indexFile).split(path.sep).join('/') : scene.bundle,
    indexBytes,
    shellBytes: repack ? repack.shellBytes : null,
    shellBytesBefore: repack ? repack.beforeBytes : null,
    scene: sceneId, path: pathId, net: process.env.SIM_NET ?? 'cold:100:20', budget,
    nodes: tree.nodeCount, files: tree.fileUrls.length, finestTotal: tree.finestTotal,
    coverT, ...scoreRun(frames, STEP_S),
    mb: +(bytesIn / 1e6).toFixed(1), fetched: st.fetched, evicted: st.evicted,
    shownEnd: st.shownSplats, residentEnd: st.residentSplats,
  };
  const dir = path.join(REPO, 'bench', 'results', 'runtime-sim');
  fs.mkdirSync(dir, { recursive: true });
  const tag = [sceneId, pathId, (process.env.SIM_NET ?? 'cold:100:20').replace(/:/g, '-'), process.env.SIM_TAG ?? ''].filter(Boolean).join('.');
  fs.writeFileSync(path.join(dir, `${tag}.json`), JSON.stringify({ ...out, frames }));
  return out;
}

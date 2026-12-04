// Occlusion correctness grid (paper 07): does skipping the nodes the occlusion
// table marks hidden change the picture?
//
// For one town, the finest level of every node is uploaded once (as in
// shls-ref.entry.ts). At OG_CELLS standing cells spread over the bake, at a
// seeded random point inside each cell (never the baked eye point itself), at
// each height in OG_HEIGHTS metres above that cell's standing surface and each
// of OG_YAWS headings, the frame is drawn twice: every node, and only the nodes
// the deployed rule (src/runtime/visibility-height.ts, 1.6 m and 6 m bakes,
// 0.5 m margin) keeps. Both frames are read back and compared here.
//
//   OG_SCENE=muggia node bench/probe/run.mjs bench/image-quality/occ-grid.entry.ts
//
// Writes, per pose: table used (low / union / none), nodes skipped, pixels that
// differ by more than 8/255 in any channel, max difference, PSNR. Frame pairs
// are saved only where any pixel differs by more than 8/255.

import fs from 'node:fs';
import path from 'node:path';
import * as pc from 'playcanvas';
import type { WebGpuProbeContext } from '../probe/context';
import { treeFromLodMeta, type LodMeta } from '../../src/runtime/tree';
import { decodeSog, sogImageFiles, type SogImages, type SogMeta } from '../../src/sog/decode';
import { packForPool } from '../../src/render/pack-pool';
import { ShlsSplatRenderer, type Slice } from '../../src/render/renderer';
import { shlsVisibility, type ShlsVisibilityHeader } from '../../src/runtime/visibility';
import { heightAwareVisibility } from '../../src/runtime/visibility-height';
import { SCENES, VIEW } from '../capture/paths.mjs';

const REPO = process.cwd();
const PUBLIC = path.join(REPO, 'public');
type SceneDef = { id: string; bundle: string; rotation: [number, number, number]; scale: number; streamedBudget: number; spawn: [number, number, number]; yaw: number };

// Seeded so the grid is the same on every run.
function rng(seed: number) {
  let s = seed >>> 0;
  return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
}

export default async function occGrid(ctx: WebGpuProbeContext) {
  const sceneId = process.env.OG_SCENE ?? 'muggia';
  const scene = (SCENES as Record<string, SceneDef>)[sceneId];
  const nCells = Number(process.env.OG_CELLS ?? 30);
  const heights = (process.env.OG_HEIGHTS ?? '1.2,1.6,3,4.5,6,8,12').split(',').map(Number);
  const nYaw = Number(process.env.OG_YAWS ?? 4);
  const W = Number(process.env.IQ_W ?? 960);
  const H = Math.round((W * VIEW.height) / VIEW.width);
  const outDir = `iq/occ-grid/${sceneId}`;
  fs.mkdirSync(path.join(REPO, 'bench', 'probe', 'out', outDir), { recursive: true });

  const bundleDir = path.join(PUBLIC, path.dirname(scene.bundle));
  const tree = treeFromLodMeta(JSON.parse(fs.readFileSync(path.join(PUBLIC, scene.bundle), 'utf8')) as LodMeta);
  const L = tree.levels;

  const readJ = (n: string) => JSON.parse(fs.readFileSync(path.join(bundleDir, n), 'utf8'));
  const readB = (n: string) => new Uint8Array(fs.readFileSync(path.join(bundleDir, n)));
  const lowH = readJ('visibility.json') as ShlsVisibilityHeader & { eyeM?: number };
  const highH = readJ('visibility-high.json') as ShlsVisibilityHeader & { eyeM?: number; eyeY?: number[] };
  const low = shlsVisibility(lowH, readB('visibility.bin'), tree.nodeCount);
  const high = shlsVisibility(highH, readB('visibility-high.bin'), tree.nodeCount);
  const vis = heightAwareVisibility(low, high, lowH.eyeM ?? 1.6, highH.eyeM ?? 6, highH.eyeY!);
  if (!vis) throw new Error('height-aware visibility refused the two bakes');
  const highEyeM = highH.eyeM ?? 6;

  // Standing cells in row order; ground Y from the raised bake's eye (up is -Y).
  const cellList = Object.entries(highH.cells).map(([k, row]) => {
    const [i, j] = k.split(',').map(Number);
    return { i, j, row, groundY: highH.eyeY![row] + highEyeM };
  }).sort((a, b) => a.row - b.row);
  const pick = Array.from({ length: Math.min(nCells, cellList.length) }, (_, k) => cellList[Math.floor((k + 0.5) * cellList.length / Math.min(nCells, cellList.length))]);

  // Every node's finest slice, uploaded once.
  const sliceOf: (Slice | null)[] = new Array(tree.nodeCount).fill(null);
  const files = new Set<number>();
  let finestSplats = 0;
  for (let n = 0; n < tree.nodeCount; n++) {
    const k = n * L;
    if (tree.file[k] < 0 || tree.count[k] <= 0) continue;
    sliceOf[n] = { file: tree.file[k], offset: tree.offset[k], count: tree.count[k], bounds: tree.bounds.subarray(n * 6, n * 6 + 6) };
    files.add(tree.file[k]);
    finestSplats += tree.count[k];
  }
  const all = sliceOf.filter((s): s is Slice => !!s);
  const decoded = new Map<number, Uint32Array<ArrayBuffer>>();
  let poolSplats = 0;
  for (const f of files) {
    const m = path.join(bundleDir, tree.fileUrls[f]);
    const meta = JSON.parse(fs.readFileSync(m, 'utf8')) as SogMeta;
    const img: Partial<SogImages> = {};
    for (const [role, name] of Object.entries(sogImageFiles(meta))) {
      if (!name) continue;
      const d = await ctx.decodeImage(new Uint8Array(fs.readFileSync(path.join(path.dirname(m), name))));
      (img as Record<string, unknown>)[role] = { data: d.rgba, width: d.width, height: d.height };
    }
    const packed = packForPool(decodeSog(meta, img as SogImages));
    decoded.set(f, packed);
    poolSplats += packed.length / 8;
  }

  const pcDevice = await pc.createGraphicsDevice(ctx.makeCanvas(W, H), { deviceTypes: ['webgpu'], antialias: false, powerPreference: 'high-performance' } as never);
  const gpu = (pcDevice as unknown as { wgpu: GPUDevice }).wgpu;
  const renderer = new ShlsSplatRenderer(gpu, { capacity: poolSplats + files.size * 65536, capacityVisible: finestSplats, format: 'rgba8unorm' });
  for (const [f, packed] of decoded) if (!renderer.uploadFile(f, packed)) throw new Error(`upload failed for file ${f}`);
  decoded.clear();

  const target = gpu.createTexture({ size: [W, H], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  const view = target.createView();
  const model = new pc.Mat4().setTRS(new pc.Vec3(), new pc.Quat().setFromEulerAngles(scene.rotation[0], scene.rotation[1], scene.rotation[2]), new pc.Vec3(scene.scale, scene.scale, scene.scale));
  const projM = new pc.Mat4().setPerspective(VIEW.fovYDeg, W / H, 0.3, 4000);
  const bpr = Math.ceil((W * 4) / 256) * 256;
  const rb = gpu.createBuffer({ size: bpr * H, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

  const draw = async (shown: Slice[], camView: pc.Mat4): Promise<{ px: Uint8Array; visible: number }> => {
    renderer.setShown(shown);
    const enc = gpu.createCommandEncoder();
    enc.beginRenderPass({ colorAttachments: [{ view, loadOp: 'clear', clearValue: { r: 0, g: 0, b: 0, a: 1 }, storeOp: 'store' }] }).end();
    renderer.encode(enc, view, {
      model: new Float32Array(model.data), view: new Float32Array(camView.data), proj: new Float32Array(projM.data),
      width: W, height: H, minDist: 0.3, maxDist: 4000, minPixelSize: 2, minContribution: 2, alphaClip: 1 / 255,
    });
    enc.copyTextureToBuffer({ texture: target }, { buffer: rb, bytesPerRow: bpr }, [W, H]);
    gpu.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const src = new Uint8Array(rb.getMappedRange());
    const px = new Uint8Array(W * H * 4);
    for (let y = 0; y < H; y++) px.set(src.subarray(y * bpr, y * bpr + W * 4), y * W * 4);
    rb.unmap();
    const visible = await renderer.readVisible();
    if (visible >= renderer.capacityVisible) throw new Error(`truncated: ${visible} visible, capacity ${renderer.capacityVisible}`);
    return { px, visible };
  };

  const rand = rng(0x5a17 + sceneId.length);
  const poses: Array<Record<string, unknown>> = [];
  const t0 = Date.now();
  for (const c of pick) {
    const lx = (c.i + 0.1 + 0.8 * rand()) * highH.cellM;
    const lz = (c.j + 0.1 + 0.8 * rand()) * highH.cellM;
    for (const h of heights) {
      const local: [number, number, number] = [lx, c.groundY - h, lz];
      const row = vis.rowFor(local);
      const table = !row ? 'none' : (row === low.rowFor(local) ? 'low' : 'union');
      const keep = (n: number) => !row || row[n >> 3] === undefined || (row[n >> 3] & (1 << (n & 7))) !== 0;
      const kept = sliceOf.filter((s, n): s is Slice => !!s && keep(n));
      const skipped = all.length - kept.length;
      const w = model.transformPoint(new pc.Vec3(local[0], local[1], local[2]), new pc.Vec3());
      for (let y = 0; y < nYaw; y++) {
        const a = (2 * Math.PI * y) / nYaw;
        const fwd = [Math.sin(a), 0, Math.cos(a)];
        const camView = new pc.Mat4().setLookAt(w, new pc.Vec3(w.x + fwd[0], w.y + fwd[1], w.z + fwd[2]), pc.Vec3.UP).invert();
        const rec: Record<string, unknown> = { cell: `${c.i},${c.j}`, heightM: h, yawDeg: (360 * y) / nYaw, table, nodesSkipped: skipped };
        // OG_SURVEY=1: a street-level look-around for choosing places (the 4D
        // bartender demo), not a measurement: every pose drawn once and saved.
        if (process.env.OG_SURVEY === '1') {
          const A = await draw(all, camView);
          const name = `${outDir}/survey_c${c.i}_${c.j}_y${(360 * y) / nYaw}`;
          ctx.savePng(name, A.px, W, H);
          Object.assign(rec, { frames: name, local, world: [w.x, w.y, w.z] }); poses.push(rec); continue;
        }
        if (skipped === 0) { Object.assign(rec, { changedPx: 0, maxDiff: 0, psnr: null, identical: 'by construction' }); poses.push(rec); continue; }
        const A = await draw(all, camView);
        const B = await draw(kept, camView);
        let changed = 0, maxDiff = 0, se = 0;
        for (let p = 0; p < W * H; p++) {
          let pm = 0;
          for (let ch = 0; ch < 3; ch++) {
            const d = Math.abs(A.px[p * 4 + ch] - B.px[p * 4 + ch]);
            se += d * d; if (d > pm) pm = d;
          }
          if (pm > 8) changed++;
          if (pm > maxDiff) maxDiff = pm;
        }
        const mse = se / (W * H * 3);
        Object.assign(rec, { changedPx: changed, changedFrac: changed / (W * H), maxDiff, psnr: mse === 0 ? null : +(10 * Math.log10((255 * 255) / mse)).toFixed(2), visibleAll: A.visible, visibleKept: B.visible });
        if (changed > 0) {
          const name = `${outDir}/c${c.i}_${c.j}_h${h}_y${(360 * y) / nYaw}`;
          ctx.savePng(`${name}_all`, A.px, W, H);
          ctx.savePng(`${name}_kept`, B.px, W, H);
          rec.frames = name;
        }
        poses.push(rec);
      }
    }
    console.log(`[occ-grid] ${sceneId} cell ${poses.length / (heights.length * nYaw)}/${pick.length} ${((Date.now() - t0) / 1000).toFixed(0)} s`);
  }
  rb.destroy();
  renderer.destroy();
  const res = { scene: sceneId, width: W, height: H, cells: pick.length, heights, yaws: nYaw, finestSplats, nodes: tree.nodeCount, marginM: 0.5, poses };
  const dir = path.join(REPO, 'bench', 'results', 'occ-grid');
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, `${sceneId}${process.env.OG_SURVEY === '1' ? '.survey' : ''}.json`), JSON.stringify(res));
  return { scene: sceneId, poses: poses.length };
}

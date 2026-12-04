// Points and node state of one town for paper 07's point-cloud figures. No GPU work.
//
//   DP_SCENE=muggia DP_LEVEL=3 DP_PATH=static DP_T=29.98 \
//     node bench/probe/run.mjs bench/image-quality/dump-points.entry.ts
//
// Writes bench/results/image-quality/points/<scene>-L<level>.{json,f32,i32}
//   .f32  per splat: x y z r g b opacity   (tree-local frame, as decoded)
//   .i32  per splat: the node it belongs to
//   .json camera pose (local), per node: bounds, selected level (SHLS selector at
//         the town's budget, from the camera pose, with and without the occlusion
//         row), in view, visible from the camera's cell; per standing cell: the
//         share of the town's nodes its row marks hidden.
// Everything is in the tree's local frame, the frame the visibility bake and the
// selector use, so nothing is re-projected for the figure.

import fs from 'node:fs';
import path from 'node:path';
import type { WebGpuProbeContext } from '../probe/context';
import { treeFromLodMeta, type LodMeta } from '../../src/runtime/tree';
import { selectLevels, nodeCoverage } from '../../src/runtime/select';
import { shlsVisibility, rowHas, type ShlsVisibilityHeader } from '../../src/runtime/visibility';
import { decodeSog, sogImageFiles, type SogImages, type SogMeta } from '../../src/sog/decode';
import { localFrame } from '../runtime-sim/score';
import { SCENES, pose } from '../capture/paths.mjs';

const REPO = process.cwd();
const PUBLIC = path.join(REPO, 'public');
type SceneDef = { id: string; bundle: string; rotation: [number, number, number]; scale: number; streamedBudget: number; spawn: [number, number, number]; yaw: number };

export default async function dumpPoints(ctx: WebGpuProbeContext) {
  const sceneId = process.env.DP_SCENE ?? 'muggia';
  const level = Number(process.env.DP_LEVEL ?? 3);
  const pathId = process.env.DP_PATH ?? 'static';
  const t = Number(process.env.DP_T ?? 29.98);
  const scene = (SCENES as Record<string, SceneDef>)[sceneId];
  const bundleDir = path.join(PUBLIC, path.dirname(scene.bundle));
  const tree = treeFromLodMeta(JSON.parse(fs.readFileSync(path.join(PUBLIC, scene.bundle), 'utf8')) as LodMeta);
  const L = tree.levels;

  // Splats of `level`, file by file, each tagged with its node.
  const byFile = new Map<number, Array<{ node: number; offset: number; count: number }>>();
  for (let n = 0; n < tree.nodeCount; n++) {
    const k = n * L + level;
    if (tree.file[k] < 0 || tree.count[k] <= 0) continue;
    const a = byFile.get(tree.file[k]) ?? [];
    a.push({ node: n, offset: tree.offset[k], count: tree.count[k] });
    byFile.set(tree.file[k], a);
  }
  const f32: Float32Array[] = [];
  const i32: Int32Array[] = [];
  let total = 0;
  for (const [f, parts] of byFile) {
    const m = path.join(bundleDir, tree.fileUrls[f]);
    const meta = JSON.parse(fs.readFileSync(m, 'utf8')) as SogMeta;
    const img: Partial<SogImages> = {};
    for (const [role, name] of Object.entries(sogImageFiles(meta))) {
      if (!name) continue;
      const d = await ctx.decodeImage(new Uint8Array(fs.readFileSync(path.join(path.dirname(m), name))));
      (img as Record<string, unknown>)[role] = { data: d.rgba, width: d.width, height: d.height };
    }
    const s = decodeSog(meta, img as SogImages);
    for (const p of parts) {
      const out = new Float32Array(p.count * 7);
      const ids = new Int32Array(p.count).fill(p.node);
      for (let i = 0; i < p.count; i++) {
        const j = p.offset + i;
        out.set(s.position.subarray(j * 3, j * 3 + 3), i * 7);
        out.set(s.color.subarray(j * 4, j * 4 + 4), i * 7 + 3);
      }
      f32.push(out); i32.push(ids); total += p.count;
    }
  }

  // The camera, the selector's choice, and the occlusion bake, all local.
  const { pos, fwd } = pose(scene, pathId, t);
  const view = localFrame(scene)(pos, fwd);
  const cov = nodeCoverage(tree, view);
  const sel = selectLevels(tree, view, { budget: scene.streamedBudget });
  const hp = path.join(bundleDir, 'visibility.json');
  const header = JSON.parse(fs.readFileSync(hp, 'utf8')) as ShlsVisibilityHeader;
  const vis = shlsVisibility(header, new Uint8Array(fs.readFileSync(path.join(bundleDir, 'visibility.bin'))), tree.nodeCount);
  const row = vis.rowFor(view.pos);
  const selOcc = selectLevels(tree, view, { budget: scene.streamedBudget, occlusionRow: row });
  const nodes = [];
  for (let n = 0; n < tree.nodeCount; n++) {
    nodes.push({
      n, bounds: Array.from(tree.bounds.subarray(n * 6, n * 6 + 6)),
      level: sel.level[n], levelOcc: selOcc.level[n], inView: cov.inView[n] === 1, pixels: cov.pixels[n],
      visibleFromCell: row ? rowHas(row, n) : null,
    });
  }
  const cells: Array<{ i: number; j: number; hiddenShare: number }> = [];
  for (const [key] of Object.entries(header.cells)) {
    const [i, j] = key.split(',').map(Number);
    const r = vis.rowFor([(i + 0.5) * header.cellM, 0, (j + 0.5) * header.cellM]);
    if (!r) continue;
    let hidden = 0;
    for (let n = 0; n < tree.nodeCount; n++) if (!rowHas(r, n)) hidden++;
    cells.push({ i, j, hiddenShare: hidden / tree.nodeCount });
  }

  const dir = path.join(REPO, 'bench', 'results', 'image-quality', 'points');
  fs.mkdirSync(dir, { recursive: true });
  const base = path.join(dir, `${sceneId}-L${level}`);
  const fAll = new Float32Array(total * 7); let o = 0; for (const a of f32) { fAll.set(a, o); o += a.length; }
  const iAll = new Int32Array(total); o = 0; for (const a of i32) { iAll.set(a, o); o += a.length; }
  fs.writeFileSync(`${base}.f32`, Buffer.from(fAll.buffer));
  fs.writeFileSync(`${base}.i32`, Buffer.from(iAll.buffer));
  fs.writeFileSync(`${base}.json`, JSON.stringify({
    scene: sceneId, level, path: pathId, t, splats: total, levels: L, nodeCount: tree.nodeCount,
    camera: { pos: view.pos, forward: view.forward, fovY: view.fovY, aspect: view.aspect },
    cellM: header.cellM, cameraCellKnown: row != null,
    selectedSplats: sel.total ?? null, nodes, cells,
  }));
  return { scene: sceneId, level, splats: total, files: byFile.size, cells: cells.length, cameraCellKnown: row != null };
}

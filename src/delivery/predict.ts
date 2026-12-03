// Which octree files the renderer is about to ask for, from a camera pose.
//
// WHY A PORT AND NOT A HEURISTIC. A prefetch is only worth its bytes if the
// renderer then requests exactly those bytes, and the renderer here is
// PlayCanvas 2.21's streamed-SOG octree. So this is the engine's own choice,
// transcribed: GSplatOctreeInstance.evaluateNodeLods (distance to each node's
// box, the behind-the-camera penalty, the field-of-view scale, geometric LOD
// thresholds), the per-frame budgetScale correction in GSplatManager
// _enforceBudget, and GSplatBudgetBalancer.balance (64 distance buckets,
// degrade the farthest first until the splat budget fits). Line references
// are to node_modules/playcanvas/build/playcanvas.mjs 2.21.4. If the engine
// changes its rule, the prediction goes stale quietly and the bench's
// prefetch-used ratio is what drops; that ratio is the thing to watch after
// an engine bump.
//
// Not ported: lodUnderfillLimit (it changes what is DRAWN while a file loads,
// not what is requested), texture padding in the budget (a few percent), and
// the coarse gate (the delivery client handles boot separately by pinning).

import type { RendererLodParams } from './types';

const NUM_BUCKETS = 64;                               // playcanvas.mjs:83550
const REF_TAN_HALF_FOV = Math.tan((22.5 * Math.PI) / 180); // :83557

export interface OctreeLeaf {
  /** min x,y,z, max x,y,z in the octree's local frame. */
  bounds: Float64Array;
  /** Per level: file index (-1 = none) and splat count. */
  file: Int32Array;
  count: Float64Array;
}

export interface ParsedOctree {
  lodLevels: number;
  leaves: OctreeLeaf[];
  /** The root box, for the engine's global max distance. */
  root: Float64Array;
}

interface LodMetaNode {
  bound?: { min: number[]; max: number[] };
  children?: LodMetaNode[];
  lods?: Record<string, { file: number; offset?: number; count?: number }>;
}

/** Flatten lod-meta.json into the leaves the engine iterates. */
export function parseLodMeta(lodMeta: { lodLevels: number; tree: LodMetaNode }): ParsedOctree {
  const L = lodMeta.lodLevels;
  const leaves: OctreeLeaf[] = [];
  const stack: LodMetaNode[] = [lodMeta.tree];
  while (stack.length) {
    const n = stack.pop() as LodMetaNode;
    if (n.children) stack.push(...n.children);
    if (!n.lods || !n.bound) continue;
    const file = new Int32Array(L).fill(-1);
    const count = new Float64Array(L);
    for (const [k, v] of Object.entries(n.lods)) {
      const lvl = Number(k);
      if (lvl >= 0 && lvl < L) {
        file[lvl] = v.file;
        count[lvl] = v.count ?? 0;
      }
    }
    leaves.push({ bounds: Float64Array.from([...n.bound.min, ...n.bound.max]), file, count });
  }
  const rb = lodMeta.tree.bound ?? { min: [0, 0, 0], max: [0, 0, 0] };
  return { lodLevels: L, leaves, root: Float64Array.from([...rb.min, ...rb.max]) };
}

function transformPoint(m: number[], p: readonly number[]): [number, number, number] {
  return [
    m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
    m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
    m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
  ];
}

function transformDir(m: number[], d: readonly number[]): [number, number, number] {
  const v: [number, number, number] = [
    m[0] * d[0] + m[4] * d[1] + m[8] * d[2],
    m[1] * d[0] + m[5] * d[1] + m[9] * d[2],
    m[2] * d[0] + m[6] * d[1] + m[10] * d[2],
  ];
  const len = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / len, v[1] / len, v[2] / len];
}

/** Mutable state the engine carries between frames: its budget correction. */
export interface PredictorState {
  budgetScale: number;
}

export function makePredictorState(): PredictorState {
  return { budgetScale: 1 };
}

export interface WantedFile {
  file: number;
  level: number;
  /** Nearest fov-adjusted distance of any node that wants this file. */
  distance: number;
}

/**
 * The files the engine would hold resident at this pose, nearest first.
 *
 * `settleBudget` runs the budgetScale correction to its dead zone instead of
 * one step, because a prediction is a statement about where the engine will
 * be once it has caught up, not about its next frame.
 */
export function predictFiles(
  tree: ParsedOctree,
  params: RendererLodParams,
  pos: readonly number[],
  fwd: readonly number[],
  state: PredictorState,
  settleBudget = true,
): WantedFile[] {
  const maxLod = tree.lodLevels - 1;
  const n = tree.leaves.length;
  const optimal = new Int32Array(n);
  const worldDist = new Float64Array(n);
  const lp = transformPoint(params.worldToLocal, pos);
  const lf = transformDir(params.worldToLocal, fwd);

  // :83758-83764
  const tanHalfV = Math.tan((params.fovYDeg * 0.5 * Math.PI) / 180);
  const tanHalfH = tanHalfV * params.aspect;
  const fovScale = Math.min(tanHalfV, tanHalfH) / REF_TAN_HALF_FOV;

  // computeGlobalMaxDistance :85240-85247 (rigid transform + uniform scale, so
  // it can be measured in the local frame and scaled).
  const r = tree.root;
  const cx = (r[0] + r[3]) / 2; const cy = (r[1] + r[4]) / 2; const cz = (r[2] + r[5]) / 2;
  const half = Math.hypot(r[3] - r[0], r[4] - r[1], r[5] - r[2]) / 2;
  const globalMax = Math.max(1, (Math.hypot(lp[0] - cx, lp[1] - cy, lp[2] - cz) + half) * params.scale);
  const bucketScale = NUM_BUCKETS / Math.sqrt(globalMax);

  const evaluate = (base: number, mult: number): number => {
    // _ensureLodMinDistThresholds :83741
    const minDist = new Float64Array(maxLod + 1);
    let t = base;
    if (maxLod >= 1) minDist[1] = t;
    for (let k = 2; k <= maxLod; k++) { t *= mult; minDist[k] = t; }
    let total = 0;
    for (let i = 0; i < n; i++) {
      const b = tree.leaves[i].bounds;
      const qx = Math.min(Math.max(lp[0], b[0]), b[3]);
      const qy = Math.min(Math.max(lp[1], b[1]), b[4]);
      const qz = Math.min(Math.max(lp[2], b[2]), b[5]);
      const dx = qx - lp[0]; const dy = qy - lp[1]; const dz = qz - lp[2];
      const actual = Math.sqrt(dx * dx + dy * dy + dz * dz);
      let penalized = actual;
      // :83809-83816
      if (params.lodBehindPenalty > 1 && actual > 0.01) {
        const dot = (lf[0] * dx + lf[1] * dy + lf[2] * dz) / actual;
        if (dot < 0) penalized = actual * (1 + -dot * (params.lodBehindPenalty - 1));
      }
      const adj = penalized * fovScale;
      let lod: number;
      if (maxLod === 0 || adj < base) lod = 0;
      else {
        lod = maxLod;
        while (lod > 1 && adj < minDist[lod]) lod--;
      }
      optimal[i] = lod;
      worldDist[i] = adj * params.scale;
      total += tree.leaves[i].count[lod];
    }
    return total;
  };

  // _enforceBudget :85261-85282. The engine takes one blended step per LOD
  // update; settle it here.
  const budget = Math.max(1, params.splatBudget);
  let total = 0;
  for (let iter = 0; iter < (settleBudget ? 40 : 1); iter++) {
    const s = state.budgetScale;
    total = evaluate(params.lodBaseDistance * s, Math.max(1.2, params.lodMultiplier * Math.pow(s, -0.2)));
    if (total <= 0) break;
    const ratio = total / budget;
    if (ratio <= 1.4 && ratio >= 0.6) break;
    state.budgetScale *= 1 + (1 / Math.sqrt(ratio) - 1) * 0.3;
    state.budgetScale = Math.max(0.01, Math.min(state.budgetScale, 100));
  }

  // GSplatBudgetBalancer.balance :84563-84637
  const buckets: number[][] = Array.from({ length: NUM_BUCKETS }, () => []);
  for (let i = 0; i < n; i++) {
    const bk = Math.floor(Math.sqrt(worldDist[i]) * bucketScale);
    buckets[bk < NUM_BUCKETS ? bk : NUM_BUCKETS - 1].push(i);
  }
  let current = total;
  if (current !== budget) {
    const over = current > budget;
    let done = false;
    while (!done && (over ? current > budget : current < budget)) {
      let modified = false;
      if (over) {
        for (let b = NUM_BUCKETS - 1; b >= 0 && !done; b--) {
          for (const i of buckets[b]) {
            if (optimal[i] < maxLod) {
              const c = tree.leaves[i].count;
              current -= c[optimal[i]] - c[optimal[i] + 1];
              optimal[i]++;
              modified = true;
              if (current <= budget) { done = true; break; }
            }
          }
        }
      } else {
        for (let b = 0; b < NUM_BUCKETS && !done; b++) {
          for (const i of buckets[b]) {
            if (optimal[i] > 0) {
              const c = tree.leaves[i].count;
              const added = c[optimal[i] - 1] - c[optimal[i]];
              if (current + added <= budget) {
                optimal[i]--;
                current += added;
                modified = true;
                if (current >= budget) { done = true; break; }
              } else { done = true; break; }
            }
          }
        }
      }
      if (!modified) break;
    }
  }

  const byFile = new Map<number, WantedFile>();
  for (let i = 0; i < n; i++) {
    const f = tree.leaves[i].file[optimal[i]];
    if (f < 0) continue;
    const d = worldDist[i];
    const prev = byFile.get(f);
    if (!prev) byFile.set(f, { file: f, level: optimal[i], distance: d });
    else if (d < prev.distance) prev.distance = d;
  }
  return [...byFile.values()].sort((a, b) => a.distance - b.distance);
}

/**
 * Poses along the current motion, for a prefetch horizon. Straight-line
 * extrapolation of position; heading held. Dumb on purpose: the renderer's
 * own residency changes slowly with distance, so the cost of being wrong
 * about a curve is a few coarse files, and the cost of a clever model is a
 * second thing to be wrong.
 */
export function horizonPoses(
  pos: readonly number[], fwd: readonly number[], vel: readonly number[], horizonsS: readonly number[],
): Array<{ t: number; pos: [number, number, number]; fwd: [number, number, number] }> {
  return horizonsS.map((t) => ({
    t,
    pos: [pos[0] + vel[0] * t, pos[1] + vel[1] * t, pos[2] + vel[2] * t],
    fwd: [fwd[0], fwd[1], fwd[2]],
  }));
}

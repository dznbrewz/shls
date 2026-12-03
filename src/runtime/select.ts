// SHLS level-of-detail selection: which level every node should show, for one
// camera, under one splat budget. Pure; no engine.
//
// THE RULE. Every node starts at its coarsest level. An upgrade (one level
// finer) is worth the error it removes times the pixels the node covers, and
// costs the splats it adds; upgrades are bought best value per splat first
// until the budget is spent (a greedy knapsack). A node outside the frustum
// counts at `offscreenWeight` of its pixels, so what is behind the camera
// keeps some detail for a turn instead of none.
//
// Why not the engine's distance bands: bands spend the budget by distance
// alone, so a big near wall and a thin far pole of equal distance get the same
// level. Error x coverage spends it where the picture changes most, which is
// the rule tile streamers use (Cesium's screen-space error, Nanite's cluster
// error); PlayCanvas 2.22 moved to the same idea (#9233).

import type { ShlsTree } from './tree';
import { rowHas } from './visibility';

export interface ShlsView {
  /** Camera in the tree's local frame. */
  pos: [number, number, number];
  /** Unit forward and up, local frame. */
  forward: [number, number, number];
  up: [number, number, number];
  /** Vertical field of view, radians. */
  fovY: number;
  aspect: number;
  /** Viewport height in pixels (coverage is in pixels). */
  heightPx: number;
}

export interface SelectOpts {
  budget: number;
  /** Pixel weight of a node outside the frustum. Default 0.1. */
  offscreenWeight?: number;
  /**
   * The occlusion row for this view's cell — `ShlsVisibility.rowFor(view.pos)`,
   * in the CAPTURE frame, the same frame as the node bounds.
   *
   * null or absent means the bake has no opinion here, and nothing is treated
   * as hidden. That is the safe direction the bake is designed around: an
   * unvisited cell draws everything.
   */
  occlusionRow?: Uint8Array | null;
  /**
   * Pixel weight of a node the bake says is hidden. Default 0.
   *
   * Zero is safe BECAUSE IT ONLY REMOVES UPGRADES. A node's level never goes
   * below `tree.coarsest[i]`, which is pinned, fetched first and never let go,
   * so a hidden node still renders — it renders at the level the shell already
   * paid for. A wrong bake therefore costs sharpness in a patch, never
   * geometry, which is the failure mode the per-splat Hi-Z cull did not have.
   *
   * Above zero re-admits hidden nodes to the auction at a discount, which is
   * the knob to reach for if a bake turns out to be too aggressive in motion.
   */
  occludedWeight?: number;
}

export interface Selection {
  /** Target level per node (-1: the node has no levels). */
  level: Int8Array;
  /** Splats with every node at its target level. */
  total: number;
  /** Per node: 1 if inside the frustum. */
  inView: Uint8Array;
  /** Per node: pixels it covers (unweighted), capped at the screen. */
  pixels: Float32Array;
  /** Per node: 1 when the occlusion bake says it is visible from this cell, or
   *  there is no bake / no opinion. Separate from `inView` on purpose — that
   *  one is a frustum claim and shls-node-visibility.spec checks it as one. */
  unoccluded: Uint8Array;
  /**
   * The weight selection actually spent the budget by.
   *
   * Published so the runtime's fetch ranking reads the same number instead of
   * recomputing `pixels * (inView ? 1 : off)` beside it. Two places deriving
   * one weight is how a node gets left at its coarsest level and then has its
   * finer file queued anyway.
   */
  weight: Float64Array;
}

/** A binary max-heap of (value, node) pairs in parallel arrays. */
class Heap {
  v: Float64Array; n: Int32Array; size = 0;
  constructor(cap: number) { this.v = new Float64Array(cap); this.n = new Int32Array(cap); }
  push(value: number, node: number) {
    let i = this.size++;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (this.v[p] >= value) break;
      this.v[i] = this.v[p]; this.n[i] = this.n[p]; i = p;
    }
    this.v[i] = value; this.n[i] = node;
  }
  pop(): number {
    const top = this.n[0];
    const lastV = this.v[--this.size]; const lastN = this.n[this.size];
    let i = 0;
    for (;;) {
      let c = 2 * i + 1;
      if (c >= this.size) break;
      if (c + 1 < this.size && this.v[c + 1] > this.v[c]) c++;
      if (this.v[c] <= lastV) break;
      this.v[i] = this.v[c]; this.n[i] = this.n[c]; i = c;
    }
    this.v[i] = lastV; this.n[i] = lastN;
    return top;
  }
}

/** Frustum planes (inward normal, d) from a view: left, right, bottom, top, near. */
export function frustumPlanes(v: ShlsView): Float64Array {
  const [fx, fy, fz] = v.forward;
  const [ux, uy, uz] = v.up;
  // right = forward x up
  const rx = fy * uz - fz * uy, ry = fz * ux - fx * uz, rz = fx * uy - fy * ux;
  const th = Math.tan(v.fovY / 2), tw = th * v.aspect;
  const planes = new Float64Array(20);
  const set = (k: number, nx: number, ny: number, nz: number) => {
    const len = Math.hypot(nx, ny, nz) || 1;
    nx /= len; ny /= len; nz /= len;
    planes.set([nx, ny, nz, -(nx * v.pos[0] + ny * v.pos[1] + nz * v.pos[2])], k * 4);
  };
  // A side plane's inward normal: forward * tan - side, for the side's axis.
  set(0, fx * tw + rx, fy * tw + ry, fz * tw + rz); // left
  set(1, fx * tw - rx, fy * tw - ry, fz * tw - rz); // right
  set(2, fx * th + ux, fy * th + uy, fz * th + uz); // bottom
  set(3, fx * th - ux, fy * th - uy, fz * th - uz); // top
  set(4, fx, fy, fz); // near, through the eye
  return planes;
}

/** Per node: inside the frustum, and the pixels its bounding sphere covers
 *  (capped at the screen), measured to the nearest point of its box as the
 *  engine measures distance. Shared by selection and by the bench's score, so
 *  both judge coverage identically. */
export function nodeCoverage(
  tree: ShlsTree,
  view: ShlsView,
  occlusionRow?: Uint8Array | null,
): { inView: Uint8Array; pixels: Float32Array; unoccluded: Uint8Array; dist: Float32Array } {
  const N = tree.nodeCount;
  const inView = new Uint8Array(N);
  const pixels = new Float32Array(N);
  // RETURNED RATHER THAN RECOMPUTED. This closest-point-on-AABB distance was
  // always measured here and thrown away; select-scale.ts needs the same
  // number, and a second copy of the formula is a second thing to drift. It is
  // the same measure PlayCanvas's own LOD uses, so the two stay comparable.
  const dist = new Float32Array(N);
  // Filled, not computed, when there is no row: "no opinion" is "visible", and
  // every caller can then read the field without checking whether a bake exists.
  const unoccluded = new Uint8Array(N).fill(1);
  const planes = frustumPlanes(view);
  const focalPx = view.heightPx / 2 / Math.tan(view.fovY / 2);
  const screen = view.heightPx * view.heightPx * view.aspect;
  const [px, py, pz] = view.pos;
  const b = tree.bounds;
  for (let i = 0; i < N; i++) {
    const j = i * 6;
    const cx = (b[j] + b[j + 3]) / 2, cy = (b[j + 1] + b[j + 4]) / 2, cz = (b[j + 2] + b[j + 5]) / 2;
    const r = Math.hypot(b[j + 3] - b[j], b[j + 4] - b[j + 1], b[j + 5] - b[j + 2]) / 2;
    const qx = Math.min(Math.max(px, b[j]), b[j + 3]);
    const qy = Math.min(Math.max(py, b[j + 1]), b[j + 4]);
    const qz = Math.min(Math.max(pz, b[j + 2]), b[j + 5]);
    const d = Math.max(Math.hypot(qx - px, qy - py, qz - pz), r * 0.05, 1e-3);
    dist[i] = d;
    const rp = (r / d) * focalPx;
    pixels[i] = Math.min(screen, Math.PI * rp * rp);
    let inside = true;
    for (let p = 0; p < 5; p++) {
      const q = p * 4;
      if (planes[q] * cx + planes[q + 1] * cy + planes[q + 2] * cz + planes[q + 3] < -r) { inside = false; break; }
    }
    inView[i] = inside ? 1 : 0;
    if (occlusionRow && !rowHas(occlusionRow, i)) unoccluded[i] = 0;
  }
  return { inView, pixels, unoccluded, dist };
}

export function selectLevels(tree: ShlsTree, view: ShlsView, o: SelectOpts): Selection {
  const N = tree.nodeCount, L = tree.levels;
  const level = new Int8Array(N).fill(-1);
  const { inView, pixels, unoccluded } = nodeCoverage(tree, view, o.occlusionRow);
  const weight = new Float64Array(N);
  const occW = o.occludedWeight ?? 0;
  /** The level each node's pending upgrade goes to. */
  const next = new Int8Array(N).fill(-1);
  const off = o.offscreenWeight ?? 0.1;
  let total = 0;
  const heap = new Heap(N);

  // The next upgrade is the nearest finer level that removes error. Levels
  // with the same count as the current one (a plateau, common near the coarse
  // end: 2 splats at levels 6 and 7) remove none; stopping at one froze a node
  // at its coarse level for good, 12 of 135 in view on la-sarraz, the near
  // big ones among them. They are stepped over and bought in one jump.
  const pushUpgrade = (i: number) => {
    const cur = level[i];
    next[i] = -1;
    for (let l = cur - 1; l >= 0; l--) {
      const k = i * L + l;
      if (tree.file[k] < 0) continue;
      const gain = weight[i] * (tree.error[i * L + cur] - tree.error[k]);
      if (gain <= 0) continue;
      const cost = tree.count[k] - tree.count[i * L + cur];
      next[i] = l;
      heap.push(gain / Math.max(1, cost), i);
      return;
    }
  };

  for (let i = 0; i < N; i++) {
    const c = tree.coarsest[i];
    if (c < 0) continue;
    level[i] = c;
    total += tree.count[i * L + c];
    // A HIDDEN NODE EARNS NOTHING, so pushUpgrade's `gain <= 0` guard refuses
    // every level and it stays at `c` — which is where it already is, and which
    // is pinned. See SelectOpts.occludedWeight for why zero is the safe value.
    weight[i] = pixels[i] * (inView[i] ? 1 : off) * (unoccluded[i] ? 1 : occW);
    pushUpgrade(i);
  }

  while (heap.size > 0) {
    const i = heap.pop();
    const cur = level[i];
    const to = next[i];
    if (to < 0) continue;
    const cost = tree.count[i * L + to] - tree.count[i * L + cur];
    if (total + cost > o.budget) continue;
    level[i] = to;
    total += cost;
    pushUpgrade(i);
  }
  return { level, total, inView, pixels, unoccluded, weight };
}

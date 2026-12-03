// SHLS's level allocator driving PlayCanvas's own streamed octree: ours decides
// which level every node should show, the engine still loads and draws it.
//
// WHY THIS EXISTS RATHER THAN THE WHOLE OWN STACK. Measured 2026-10-11 on the
// engine-in-the-loop bench, same scene, path, budget and link, final on-screen
// error (`errEnd`, 0 is every in-view node at full detail):
//
//   scene / path          2.21.4   2.23.2   ours
//   la-sarraz static       0.586    0.108   0
//   la-sarraz turn         0.584    0.547   0.052
//   aix static             0.035    0.448   0
//   aix turn               0.504    0.786   0.001
//   la-filature static     0.687    1.289   0.004
//
// The engine cannot win both ways and the upgrade does not rescue it: 2.23.2
// repairs la-sarraz (its balancer bail is gone) and regresses aix 13x and
// la-filature 1.9x, because #9584 made LOD distance-only. Allocation is where
// the difference lives, and allocation is a few hundred lines we already own
// and already score better with. So this injects JUST that, and leaves the
// engine's loader, its renderer and every integration that already works
// alone. It is a far smaller change than mounting our own renderer.
//
// WHAT THE GRAFT ITSELF THEN MEASURED, same day, same bench and link, `errEnd`
// again, with the engine's loader underneath and with the SHLS demand order
// laid over it:
//
//   scene / path (budget)      engine   ours    engine+order   ours+order
//   la-sarraz static (24M)      0.586   0.586       0            0
//   la-sarraz turn   (24M)      0.584     -         0.214        0.194
//   la-filature static (9M)     0.687   0.185       0.693        0.005
//
// Two residuals, two different causes, and each needs its own piece. On
// la-sarraz the engine's final error is the load QUEUE (node-index order on a
// saturated link): reordering it alone reaches zero and the allocation changes
// nothing. On la-filature it is the ALLOCATION: reordering alone moves nothing,
// 0.687 to 0.693, while ours reaches 0.185 by itself and 0.005 with the order.
// So this belongs WITH the demand order rather than instead of it, and on its
// own it can cost: la-sarraz static at an 8M budget is 0 for the engine and
// 0.586 for us until the order is there, after which both are 0.
//
// The cost is bytes. A per-node choice is spatially scattered and the bundle's
// files are shared between nodes (la-sarraz: 120 files for 1091 nodes over 8
// levels, 56 of them at level 0, so about 20 nodes to a level-0 file), so some
// of every file paid for goes undrawn: 373 MB against the engine's 313 on
// la-filature, level at 385 against 394 on la-sarraz. On a link that is
// saturated for the whole run that is the thing to improve next, and the place
// to improve it is the fetch ranking, which is already file-aware here.
//
// WHERE IT HOOKS, AND WHY THAT POINT. `GSplatOctreeInstance.evaluateOptimalLods`
// writes `nodeInfo.optimalLod` per node, and everything downstream (what to
// show, what to prefetch) reads that. Then `GSplatBudgetBalancer.balance()`
// adjusts those values toward the budget, and its under-budget branch is the
// bail: on the first node whose next step does not fit the remaining budget it
// does `done = true; break`, abandoning every remaining bucket. Its first lines
// are
//
//     let currentSplats = totalOptimalSplats;
//     if (currentSplats === budget) return;
//
// so it only leaves an allocation alone on exact equality, which is not
// something to engineer for. Our allocation already fits the budget by
// construction, so `balance` is replaced with a no-op instead: there is nothing
// left for it to do, and anything it did do would be undoing us.
//
// THE ORIGINAL STILL RUNS, AND WE OVERWRITE ITS ANSWER. That one method
// publishes more than `optimalLod`: the placement's LOD range onto the
// instance, a view distance per node (what the spherical-harmonic colour
// refresh thresholds against) and a budget bucket. Replacing it outright left
// all of that stale or zero, and re-deriving it here would be a second copy of
// engine arithmetic to keep in step through every upgrade. One more pass over
// the nodes costs less than that.
//
// AND THE LOD RANGE IS NOT OURS TO OVERRULE. The streamed mount pins that range
// to the coarsest level until the whole place is resident, and lifts the loading
// cover off that completing, which is the engine-side equivalent of this
// runtime pinning every node's coarsest level first. Writing levels through
// the clamp spent a cold link on fine files instead, so the shell never
// completed, the cover came down on its 15 s timeout rather than at 0.6 s, and
// the reveal missed the end of a 30 s path (measured 2026-10-11, la-sarraz
// static, 100 Mbit cold). While the range leaves one legal level there is
// nothing to allocate, so the engine's own answer stands untouched.
//
// PATCHED ON THE INSTANCE, NEVER THE CLASS, the same discipline as
// refine-skip.ts: two objects get a new method, every other scene in the
// process is untouched, and a missing field means nothing is installed at all
// and the engine's own rule stands. Read against 2.21.4; the bench
// (SHLS_ALLOC=own) is the regression test after any engine bump.

import { selectLevels, type ShlsView } from '../runtime/select';
import type { ShlsTree } from '../runtime/tree';

/** The engine's per-node LOD state, as much of it as we touch. */
interface NodeInfoLike {
  optimalLod: number;
}

/** The one octree instance we patch. */
export interface AllocInstanceLike {
  nodeInfos: NodeInfoLike[];
  rangeMin?: number;
  rangeMax?: number;
  octree: {
    lodLevels: number;
    nodes: Array<{ lods: Array<{ count: number }> }>;
    nodeBoundsMinMax: Float32Array | number[];
  };
  placement?: { node?: { getWorldTransform(): { data: ArrayLike<number> } } };
  evaluateOptimalLods?: (...args: unknown[]) => number;
}

/** The object holding `_budgetBalancer`, i.e. the gsplat world/manager. */
export interface BalancerOwnerLike {
  _budgetBalancer?: { balance?: (...args: unknown[]) => void };
}

export interface OwnAllocatorOpts {
  tree: ShlsTree;
  /** Splats the selection may use, read every evaluation (it moves in play). */
  budget: () => number;
  /**
   * Field of view and viewport, which a camera NODE does not carry.
   *
   * Position, forward and up come from the `cameraNode` the engine passes in,
   * so a scene with several cameras (the reverse view, a lamp's depth pass)
   * gets the right answer for each instead of whichever one the caller
   * happened to capture.
   */
  camera: () => { fovY: number; aspect: number; heightPx: number } | null;
  offscreenWeight?: number;
  occlusionRowFor?: (pos: readonly [number, number, number]) => Uint8Array | null;
  occludedWeight?: number;
  /** Called with each evaluation's chosen total, for the bench and the probe. */
  onEvaluate?: (totalSplats: number, budget: number) => void;
}

export interface OwnAllocatorHandle {
  /** Put the engine's own methods back. */
  uninstall(): void;
  /** Engine nodes matched to tree nodes, and how many matched. */
  mapped: number;
}

/**
 * Match the engine's nodes to ours by their bounds.
 *
 * The two trees are built from the same `lod-meta.json` by different readers,
 * so there is no shared index to rely on and the bounds are the only thing both
 * sides agree on exactly. Keyed on the rounded min/max rather than compared
 * pairwise: the engine stores them as float32 and our reader does too, so they
 * are bit-identical in practice, and rounding costs nothing while protecting
 * against a future reader that normalises differently.
 */
function matchNodes(tree: ShlsTree, inst: AllocInstanceLike): Int32Array {
  const q = (v: number) => Math.round(v * 1024) / 1024;
  const key = (b: ArrayLike<number>, o: number) =>
    `${q(b[o])},${q(b[o + 1])},${q(b[o + 2])},${q(b[o + 3])},${q(b[o + 4])},${q(b[o + 5])}`;
  const byKey = new Map<string, number>();
  for (let i = 0; i < tree.nodeCount; i++) byKey.set(key(tree.bounds, i * 6), i);
  const bb = inst.octree.nodeBoundsMinMax;
  const out = new Int32Array(inst.nodeInfos.length).fill(-1);
  for (let n = 0; n < out.length; n++) out[n] = byKey.get(key(bb, n * 6)) ?? -1;
  return out;
}

/** World-space row-major column vectors out of a PlayCanvas Mat4's data. */
function viewFromNode(
  node: { getWorldTransform(): { data: ArrayLike<number> } },
  cam: { fovY: number; aspect: number; heightPx: number },
  toLocal: ((p: [number, number, number]) => [number, number, number]) | null,
  rotLocal: ((v: [number, number, number]) => [number, number, number]) | null,
): ShlsView {
  const m = node.getWorldTransform().data;
  // PlayCanvas Mat4 is column-major: x axis at 0..2, y at 4..6, z at 8..10,
  // translation at 12..14. A camera looks down its NEGATIVE z.
  const pos: [number, number, number] = [m[12], m[13], m[14]];
  const fwd: [number, number, number] = [-m[8], -m[9], -m[10]];
  const up: [number, number, number] = [m[4], m[5], m[6]];
  return {
    pos: toLocal ? toLocal(pos) : pos,
    forward: rotLocal ? rotLocal(fwd) : fwd,
    up: rotLocal ? rotLocal(up) : up,
    fovY: cam.fovY,
    aspect: cam.aspect,
    heightPx: cam.heightPx,
  };
}

/**
 * Invert the placement transform, so a world camera can be asked about a tree
 * whose bounds are in the capture's own frame.
 *
 * Built once per evaluation from the placement node. A scene placed with a
 * rotation and a uniform scale (which is what every arena uses) inverts
 * exactly; a non-uniform scale would not, and is not something any bundle does.
 */
function localizers(inst: AllocInstanceLike) {
  const node = inst.placement?.node;
  if (!node) return { toLocal: null, rotLocal: null };
  const d = node.getWorldTransform().data;
  // Column-major basis vectors and their lengths (the uniform scale).
  const bx = [d[0], d[1], d[2]], by = [d[4], d[5], d[6]], bz = [d[8], d[9], d[10]];
  const sx = Math.hypot(bx[0], bx[1], bx[2]) || 1;
  const sy = Math.hypot(by[0], by[1], by[2]) || 1;
  const sz = Math.hypot(bz[0], bz[1], bz[2]) || 1;
  const t = [d[12], d[13], d[14]];
  // R^T applied to a world vector gives the local direction; dividing by the
  // scale again gives the local position.
  const rot = (v: readonly [number, number, number]): [number, number, number] => {
    const x = (v[0] * bx[0] + v[1] * bx[1] + v[2] * bx[2]) / sx;
    const y = (v[0] * by[0] + v[1] * by[1] + v[2] * by[2]) / sy;
    const z = (v[0] * bz[0] + v[1] * bz[1] + v[2] * bz[2]) / sz;
    const len = Math.hypot(x, y, z) || 1;
    return [x / len, y / len, z / len];
  };
  const toLocal = (p: readonly [number, number, number]): [number, number, number] => {
    const w: [number, number, number] = [p[0] - t[0], p[1] - t[1], p[2] - t[2]];
    return [
      (w[0] * bx[0] + w[1] * bx[1] + w[2] * bx[2]) / (sx * sx),
      (w[0] * by[0] + w[1] * by[1] + w[2] * by[2]) / (sy * sy),
      (w[0] * bz[0] + w[1] * bz[1] + w[2] * bz[2]) / (sz * sz),
    ];
  };
  return { toLocal, rotLocal: rot };
}

export function installOwnAllocator(
  inst: AllocInstanceLike,
  owner: BalancerOwnerLike | null,
  opts: OwnAllocatorOpts,
): OwnAllocatorHandle | null {
  // NOTHING IS INSTALLED IF ANYTHING IS MISSING. An engine upgrade that renames
  // either method should cost this optimisation, not the scene, exactly as
  // refine-skip.ts is written.
  const original = inst.evaluateOptimalLods;
  if (typeof original !== 'function') return null;
  const balancer = owner?._budgetBalancer;
  const originalBalance = balancer?.balance;
  if (balancer && typeof originalBalance !== 'function') return null;

  const map = matchNodes(opts.tree, inst);
  let mapped = 0;
  for (let i = 0; i < map.length; i++) if (map[i] >= 0) mapped++;
  // A PARTIAL MATCH IS A WRONG TREE, not a degraded one: the nodes we could not
  // match would keep whatever level the last engine evaluation left on them
  // while we drove all the others, which is a picture neither allocator chose.
  if (mapped !== map.length || mapped === 0) return null;

  const { tree } = opts;

  inst.evaluateOptimalLods = function patched(this: AllocInstanceLike, ...args: unknown[]): number {
    // First, for its side effects and for the LOD range it resolves. See the
    // header: everything else this method publishes is still the engine's.
    const engineTotal = original.apply(this, args) as number;
    const maxLod = this.octree.lodLevels - 1;
    const rangeMin = this.rangeMin ?? 0;
    const rangeMax = this.rangeMax ?? maxLod;
    // One legal level means the mount is holding its coarse shell, and that pin
    // is not ours to overrule: the engine's own answer IS the shell.
    if (rangeMin >= rangeMax) return engineTotal;

    const cameraNode = args[0] as { getWorldTransform(): { data: ArrayLike<number> } } | null;
    const cam = opts.camera();
    // Without a camera or a viewport there is nothing to measure coverage
    // against, so the engine's own distance rule is better than a guess.
    if (!cameraNode || !cam) return engineTotal;

    const { toLocal, rotLocal } = localizers(this);
    const view = viewFromNode(cameraNode, cam, toLocal, rotLocal);
    const budget = opts.budget();
    const sel = selectLevels(tree, view, {
      budget,
      offscreenWeight: opts.offscreenWeight,
      occlusionRow: opts.occlusionRowFor?.(view.pos) ?? null,
      occludedWeight: opts.occludedWeight,
    });

    let total = 0;
    const nodes = this.octree.nodes;
    const infos = this.nodeInfos;
    for (let n = 0; n < infos.length; n++) {
      const lvl = sel.level[map[n]];
      // A NODE WITH NO LEVELS GETS THE COARSEST ALLOWED ONE, NOT -1. Our
      // selector marks it -1 and the engine never does: its own evaluation
      // always lands inside the range, and the display pick indexes
      // `node.lods[optimalLod]` with no guard, so a negative there is a
      // TypeError inside the engine's own frame rather than a blank node.
      // Coarsest-allowed costs nothing: every level of such a node has no file,
      // so nothing is asked for and nothing is drawn, which is the engine's
      // behaviour for it anyway.
      const clamped = lvl < 0 ? rangeMax : Math.max(rangeMin, Math.min(rangeMax, lvl));
      infos[n].optimalLod = clamped;
      total += nodes[n].lods[clamped]?.count ?? 0;
    }
    opts.onEvaluate?.(total, budget);
    return total;
  } as AllocInstanceLike['evaluateOptimalLods'];

  // Our allocation already fits the budget, so there is nothing for the
  // balancer to balance; letting it run would only let its bail coarsen a
  // choice that was made under the same budget it is checking against.
  if (balancer) balancer.balance = () => {};

  return {
    mapped,
    uninstall() {
      inst.evaluateOptimalLods = original;
      if (balancer && originalBalance) balancer.balance = originalBalance;
    },
  };
}

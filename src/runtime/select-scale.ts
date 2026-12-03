// One scene-wide scale, every node decided from it.
//
// WHERE THIS COMES FROM, AND WHY IT IS WORTH HAVING A SECOND ALLOCATOR.
//
// PlayCanvas 2.21.4 — the version this project ships — allocates its splat
// budget in `GSplatBudgetBalancer.balance()` by walking 64 sqrt-distance
// buckets. Over budget it coarsens, farthest bucket first, until the target is
// met. Under budget it refines, nearest bucket first, and on the first node
// whose next step does not fit the remaining budget it does:
//
//     } else { done = true; break; }
//
// which abandons every remaining bucket. Near geometry refines, the far field
// keeps whatever distance handed it, and budget that would have paid for the
// cheaper far upgrades is never offered to them. Splat counts double per LOD
// step, so on a deep capture one near node asking to go 1 -> 0 can want ~16.5M
// splats and trip the bail on the first iteration.
//
// The engine's current `gsplat-budget-balancer.js` threw that algorithm out and
// replaced it with this one: a single scene-wide scale `s` multiplying every
// node's base distance, found by sweeping a log-scale histogram, after which
// every node's level is a closed-form function of its own distance and `s`:
//
//     band = 1 + log_m(d / (s * b))     floored, clamped to the node's range
//
// No buckets, no per-node bail, and no way for one node's price to decide
// another node's detail.
//
// WHAT THIS IS NOT. It is not a replacement for `selectLevels`. Ours ranks
// upgrades by on-screen error per splat, which is a different and strictly
// more informed objective than distance — and it already has no bail (it
// `continue`s past an upgrade that does not fit, so one expensive node cannot
// stop the rest). This exists to be MEASURED against ours on the seven
// scenarios in shls/bench/runtime-sim, because the two buy different things:
//
//   ours    maximal spend, ranked by what the error actually costs the picture
//   this    a uniform dial: equal distance always means equal detail, and the
//           result cannot depend on the order nodes sit in an array
//
// THE TRADE IS REAL AND IT IS NOT FREE. A single `s` will refuse an upgrade it
// could afford, when taking it would split two equidistant nodes across levels.
// That is the uniformity being bought, and it is why `nextStepSplats` is
// reported: a caller can see what was left on the table rather than guess.

import { nodeCoverage, type Selection, type ShlsView } from './select';
import type { ShlsTree } from './tree';

export interface ScaleSelectOpts {
  /** Splats the selection may use. */
  budget: number;
  /**
   * The radius inside which a node takes its finest level at `s = 1`.
   *
   * 12 IS THE ENGINE'S OWN DEFAULT, kept so a bench run compares the algorithm
   * rather than a different dial setting.
   *
   * ⚠ AND IT IS MATHEMATICALLY INERT HERE, measured: swept 4, 8, 12, 24, 48 and
   * 96 at two multipliers, all twelve runs identical to the last decimal. The
   * sweep below picks its cut by the ORDER of the `d / (b * m^l)` thresholds,
   * and scaling `b` uniformly rescales every threshold without reordering any
   * of them, so the chosen assignment cannot change. Any budget-fitted
   * global-scale allocator has this property. Only `multiplier` is a dial.
   */
  baseDistance?: number;
  /** Geometric ratio between successive level thresholds. 3 is the engine's. */
  multiplier?: number;
  /** Occlusion bake row for this view's cell; see select.ts SelectOpts. */
  occlusionRow?: Uint8Array | null;
  /**
   * Distance multiplier for a node outside the frustum.
   *
   * THE DISTANCE ANALOGUE OF `offscreenWeight`, not a copy of it. Ours weights
   * an off-screen node's pixels down so it earns less; a distance allocator has
   * no weights, so the same intent has to be spent as distance. 5 is the value
   * the engine's own `lodBehindPenalty` is set to on the comparison path, which
   * is what keeps the two allocators seeing the same scene.
   */
  offscreenPenalty?: number;
}

export interface ScaleSelection extends Selection {
  /**
   * Splats the next whole step up would have cost, or 0 when everything
   * reachable is already at its finest.
   *
   * `total + nextStepSplats > budget` is the proof that `s` was maximal. It is
   * also the number that says whether a budget is tight or merely unspendable:
   * on a doubling ladder the refused step can be most of the budget.
   */
  nextStepSplats: number;
}

/** One node's move from its current level to a finer one, at the scale it happens. */
interface Step {
  node: number;
  /** The level the node lands on. */
  to: number;
  /** Splats this step adds. */
  cost: number;
  /** The scale at which the node reaches `to`: d / (b * m^to). */
  at: number;
}

export function selectLevelsByScale(
  tree: ShlsTree,
  view: ShlsView,
  o: ScaleSelectOpts,
): ScaleSelection {
  const N = tree.nodeCount;
  const L = tree.levels;
  const b = o.baseDistance ?? 12;
  const m = Math.max(1.2, o.multiplier ?? 3);
  const offPenalty = o.offscreenPenalty ?? 5;
  const { inView, pixels, unoccluded, dist } = nodeCoverage(tree, view, o.occlusionRow);

  const level = new Int8Array(N).fill(-1);
  const weight = new Float64Array(N);
  let total = 0;

  // EVERY NODE STARTS AT ITS COARSEST, which is the level that is always
  // wanted: a node showing nothing is a hole, and the coarsest level is the
  // cheapest thing that is not a hole. The scale only ever buys finer.
  const steps: Step[] = [];
  for (let i = 0; i < N; i++) {
    const c = tree.coarsest[i];
    if (c < 0) continue;
    level[i] = c;
    total += tree.count[i * L + c];
    weight[i] = pixels[i] * (inView[i] ? 1 : 1 / offPenalty) * (unoccluded[i] ? 1 : 0);

    // A HIDDEN NODE BUYS NOTHING AND IS NOT OFFERED ANY STEPS. Same contract as
    // our own selector's occludedWeight = 0: the bake says the walls hide this
    // from here, so budget spent on it is budget spent on nothing.
    if (!unoccluded[i]) continue;

    const d = dist[i] * (inView[i] ? 1 : offPenalty);
    // Walk the node's available levels from its coarsest toward its finest. The
    // threshold d/(b*m^to) RISES as `to` gets finer, so a node's own steps come
    // out of this loop already in scale order and the global sort below cannot
    // interleave them wrongly.
    let from = c;
    for (let to = c - 1; to >= 0; to--) {
      if (tree.file[i * L + to] < 0) continue;
      const cost = tree.count[i * L + to] - tree.count[i * L + from];
      if (cost <= 0) { from = to; continue; }
      steps.push({ node: i, to, cost, at: d / (b * m ** to) });
      from = to;
    }
  }

  // ONE CUT ON `s`, AND TIES ARE ATOMIC.
  //
  // Walking the steps in scale order and stopping at the first that does not
  // fit IS choosing the largest `s` that fits. The tie group matters: two nodes
  // the same distance away reach a level at the same scale, so a single `s`
  // either buys both or neither. Taking one and not the other would be a
  // cheaper picture that no scale can produce, and it is exactly how detail
  // starts depending on array order.
  steps.sort((x, y) => x.at - y.at);
  let nextStepSplats = 0;
  for (let i = 0; i < steps.length;) {
    const at = steps[i].at;
    let j = i, groupCost = 0;
    while (j < steps.length && steps[j].at === at) { groupCost += steps[j].cost; j++; }
    if (total + groupCost > o.budget) { nextStepSplats = groupCost; break; }
    for (let k = i; k < j; k++) {
      level[steps[k].node] = steps[k].to;
      // A later step for the same node supersedes an earlier one, and its cost
      // was computed against the level it came from, so the running total is
      // correct without re-reading the node.
    }
    total += groupCost;
    i = j;
  }

  return { level, total, inView, pixels, unoccluded, weight, nextStepSplats };
}

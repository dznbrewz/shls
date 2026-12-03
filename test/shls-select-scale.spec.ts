// The scene-wide-scale allocator: one global dial, every node decided from it.
//
// WHERE IT COMES FROM. PlayCanvas shipped a budget balancer that walked 64
// sqrt-distance buckets nearest-first and, when UNDER budget, abandoned the
// entire remaining spend on the first node whose refinement did not fit
// (`done = true; break`). Near geometry refined, the far field kept whatever
// distance gave it, and the leftover budget was never offered to the cheaper
// far upgrades that would have fitted. 2.21.4 is the version this project
// ships, and it has that code.
//
// The current engine replaced it outright: one scene-wide scale `s` on every
// node's base distance, found by sweeping a log-scale histogram, then every
// node assigned independently in closed form, `band = 1 + log_m(d / (s * b))`.
// Monotone in `s`, so the largest `s` that fits the budget is findable, and no
// node's cost can stop another node from being refined.
//
// WHAT THIS FILE IS FOR. It is a second opinion against our own selector, not
// a replacement for it: ours ranks upgrades by on-screen error per splat and
// the bench scores on-screen error, so ours is expected to win that score. The
// question worth answering is whether a global monotone dial avoids a
// pathology the greedy has, and what it costs. These tests pin the properties
// that make the comparison meaningful; shls/bench/runtime-sim decides which is
// better on the seven scenarios.
//
// THE LOAD-BEARING TEST HERE IS "it spends what it is given". That is the exact
// property the engine version we ship lacks, and the reason any of this exists.

import { test, expect } from '@playwright/test';
import { treeFromLodMeta, type LodMeta } from '../src/runtime/tree';
import { selectLevelsByScale } from '../src/runtime/select-scale';
import { nodeCoverage, type ShlsView } from '../src/runtime/select';

/**
 * A synthetic octree: `n` leaves in a row along +X, each a 2 m cube, every one
 * carrying all `levels` levels with counts doubling toward the finest.
 *
 * SYNTHETIC ON PURPOSE. A real bundle's node layout is the thing the bench
 * measures; what these tests need is a case where the right answer is known by
 * construction, so a failure points at the allocator rather than at the data.
 */
function rowTree(n: number, levels: number, finest = 1_000_000): ReturnType<typeof treeFromLodMeta> {
  const children = [];
  for (let i = 0; i < n; i++) {
    const lods: Record<string, { file: number; offset: number; count: number }> = {};
    for (let l = 0; l < levels; l++) {
      lods[String(l)] = { file: l, offset: 0, count: Math.round(finest / 2 ** l) };
    }
    children.push({ bound: { min: [i * 10, -1, -1], max: [i * 10 + 2, 1, 1] }, lods });
  }
  const meta: LodMeta = {
    lodLevels: levels,
    filenames: Array.from({ length: levels }, (_, l) => `L${l}.bin`),
    tree: { bound: { min: [0, -1, -1], max: [n * 10, 1, 1] }, children },
  };
  return treeFromLodMeta(meta);
}

/** Camera at the origin looking down +X, so node 0 is nearest. */
const view = (): ShlsView => ({
  pos: [0, 0, 0],
  forward: [1, 0, 0],
  up: [0, 1, 0],
  fovY: 1.0,
  aspect: 16 / 9,
  heightPx: 1080,
});

const sum = (tree: ReturnType<typeof treeFromLodMeta>, level: Int8Array) => {
  let t = 0;
  for (let i = 0; i < tree.nodeCount; i++) {
    const l = level[i];
    if (l >= 0) t += tree.count[i * tree.levels + l];
  }
  return t;
};

test('it stays inside the budget, or at the coarsest shell it cannot go under', () => {
  // THE FLOOR IS NOT THE BUDGET, IT IS THE SHELL. Every node has to be
  // somewhere, and its coarsest level is the cheapest thing that is not a hole.
  // When the whole coarse shell costs more than the budget there is nothing to
  // give back, and showing holes to respect a number would be the wrong trade.
  // 24 nodes at level 7 of this ladder is ~187k, so a 100k budget is exactly
  // that case. PlayCanvas does the same thing: `if (total >= budget) {
  // _assignChainEnd(..., false); return; }` assigns every node its coarsest and
  // returns over budget rather than dropping geometry.
  //
  // This test caught the contract being unstated rather than a defect.
  const tree = rowTree(24, 8);
  for (const budget of [1e5, 1e6, 5e6, 2e7]) {
    const sel = selectLevelsByScale(tree, view(), { budget });
    expect(sel.total, 'the reported total must be the real one').toBe(sum(tree, sel.level));
    if (sel.total > budget) {
      expect(sel.total, `over budget at ${budget}, so it must be the bare shell and nothing more`)
        .toBe(tree.coarsestTotal);
    }
  }
});

test('the coarse shell is never partly dropped to hit a number', () => {
  // The other half of the rule above: under an impossible budget every node is
  // still placed. A selector that left nodes at -1 to fit would be trading a
  // blurry district for holes in it.
  const tree = rowTree(24, 8);
  const sel = selectLevelsByScale(tree, view(), { budget: 1 });
  for (let i = 0; i < tree.nodeCount; i++) {
    expect(sel.level[i], `node ${i} was dropped rather than shown coarse`).toBe(tree.coarsest[i]);
  }
  expect(sel.total).toBe(tree.coarsestTotal);
});

test('the chosen scale is maximal: the next step up does not fit', () => {
  // THE CORRECT ANTI-BAIL PROPERTY FOR A GLOBAL DIAL, and it is not the same as
  // "spend every last splat". A single scene-wide `s` deliberately refuses an
  // affordable upgrade when taking it would mean two equidistant nodes
  // disagreeing — uniformity is the thing being bought. So what must hold is
  // that `s` could not have been any larger: the cheapest step not taken is
  // one that does not fit.
  //
  // This is still exactly what PlayCanvas 2.21.4 violates. Its bail stops on
  // the first node that does not fit and leaves EVERY later bucket untouched,
  // including steps that cost less than the remaining budget, so its cut is
  // not maximal in any ordering at all.
  const tree = rowTree(24, 8);
  const budget = 6_000_000;
  const sel = selectLevelsByScale(tree, view(), { budget });
  expect(sel.total).toBeLessThanOrEqual(budget);
  expect(sel.nextStepSplats, 'the allocator must report the step it refused')
    .toBeGreaterThan(0);
  expect(
    sel.total + sel.nextStepSplats,
    `s was not maximal: the next step costs ${sel.nextStepSplats} and ${budget - sel.total} was left`,
  ).toBeGreaterThan(budget);
});

test('it reports the headroom it could not use, so a caller can tell why', () => {
  // A budget that cannot be spent is worth surfacing rather than hiding: on a
  // doubling ladder the last unaffordable step can be most of the budget, and
  // a caller seeing 40% unspent should know whether that is a tight dial or a
  // broken one. Our own selector has no equivalent, which is why the engine
  // path needed a probe added to answer the same question.
  const tree = rowTree(24, 8);
  const sel = selectLevelsByScale(tree, view(), { budget: 6_000_000 });
  expect(sel.total + sel.nextStepSplats).toBeGreaterThan(6_000_000);
  expect(sel.nextStepSplats).toBeGreaterThan(0);
});

test('more budget is never less detail', () => {
  // Monotonicity is what makes "the largest s that fits" well defined, and it
  // is also the user-visible contract: raising the budget must not take detail
  // away anywhere. A greedy that re-ranks can violate this; a global dial
  // cannot.
  const tree = rowTree(16, 8);
  let prev: Int8Array | null = null;
  for (const budget of [5e5, 1e6, 2e6, 4e6, 8e6, 1.6e7]) {
    const sel = selectLevelsByScale(tree, view(), { budget });
    if (prev) {
      for (let i = 0; i < tree.nodeCount; i++) {
        expect(sel.level[i], `node ${i} coarsened when the budget rose to ${budget}`)
          .toBeLessThanOrEqual(prev[i]);
      }
    }
    prev = sel.level;
  }
});

test('detail falls off with distance, and never the other way', () => {
  // The row is ordered by distance by construction, so levels must be
  // non-decreasing (coarser) along it. The bucket walk could not promise this:
  // two nodes in the same bucket were refined in array order, and the bail
  // could stop mid-bucket, leaving a nearer node coarser than a farther one.
  const tree = rowTree(24, 8);
  const sel = selectLevelsByScale(tree, view(), { budget: 4_000_000 });
  for (let i = 1; i < tree.nodeCount; i++) {
    expect(sel.level[i], `node ${i} is finer than the nearer node ${i - 1}`)
      .toBeGreaterThanOrEqual(sel.level[i - 1]);
  }
});

test('equal distance gets equal detail', () => {
  // Two nodes the same distance away must land on the same level whatever the
  // budget, or the picture is asymmetric for no reason a viewer can see. Order
  // in the nodes array must not be able to decide detail.
  const meta: LodMeta = {
    lodLevels: 6,
    filenames: ['a', 'b', 'c', 'd', 'e', 'f'],
    tree: {
      bound: { min: [-30, -30, -1], max: [30, 30, 1] },
      children: [-1, 1].flatMap((sx) => [-1, 1].map((sy) => ({
        bound: { min: [sx * 20 - 1, sy * 20 - 1, -1], max: [sx * 20 + 1, sy * 20 + 1, 1] },
        lods: Object.fromEntries(
          Array.from({ length: 6 }, (_, l) => [String(l), { file: l, offset: 0, count: Math.round(1e6 / 2 ** l) }]),
        ),
      }))),
    },
  };
  const tree = treeFromLodMeta(meta);
  const v: ShlsView = { ...view(), fovY: 1.4 };
  for (const budget of [3e5, 1e6, 3e6]) {
    const sel = selectLevelsByScale(tree, v, { budget });
    const levels = new Set(Array.from(sel.level));
    expect(levels.size, `four equidistant nodes split across levels at budget ${budget}`).toBe(1);
  }
});

test('a hidden node is pinned coarsest and never buys detail', () => {
  // Same contract as our own selector's occludedWeight = 0: an occluded node
  // earns nothing. The bake is indexed by node, so a 0 bit means "the walls
  // hide this from here" and spending budget on it is spending it on nothing.
  const tree = rowTree(12, 8);
  const row = new Uint8Array(Math.ceil(tree.nodeCount / 8));
  // Only node 0 visible.
  row[0] = 1;
  const sel = selectLevelsByScale(tree, view(), { budget: 1e7, occlusionRow: row });
  for (let i = 1; i < tree.nodeCount; i++) {
    expect(sel.level[i], `hidden node ${i} was refined`).toBe(tree.coarsest[i]);
  }
  expect(sel.level[0], 'the one visible node should have taken the budget').toBeLessThan(tree.coarsest[0]);
});

test('it returns the same shape our selector does, so the runtime cannot tell', () => {
  // The runtime reads `level`, `total`, `inView`, `pixels`, `unoccluded` and
  // `weight`. A variant that omits one is a variant the runtime silently
  // mis-reads rather than one that fails loudly.
  const tree = rowTree(8, 6);
  const sel = selectLevelsByScale(tree, view(), { budget: 2e6 });
  const cov = nodeCoverage(tree, view());
  expect(sel.level.length).toBe(tree.nodeCount);
  expect(sel.inView.length).toBe(tree.nodeCount);
  expect(sel.pixels.length).toBe(tree.nodeCount);
  expect(sel.unoccluded.length).toBe(tree.nodeCount);
  expect(sel.weight.length).toBe(tree.nodeCount);
  expect(Array.from(sel.inView), 'inView must agree with nodeCoverage').toEqual(Array.from(cov.inView));
});

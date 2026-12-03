// Occlusion-aware FETCH: the budget, and therefore the download, stops being
// spent on nodes the walls hide.
//
// WHAT WAS ALREADY THERE, AND WHY IT DID NOT HELP THE LOAD. fd48e0b9 baked
// (camera cell -> visible node) bitsets for eleven bundles and applied them in
// the host's town mount, but DRAW-SIDE ONLY: the mask filters the slice list
// handed to renderer.setShown and deliberately leaves the runtime's own choice
// alone ("Occlusion must not make the loading cover lift early or late"). That
// buys GPU time, measured at -49% on ShlsProject p50. It buys no bytes, because
// the runtime still selects a fine level for a hidden node, still marks that
// level's file wanted, and still downloads it.
//
// WHERE THE HOOK IS. selectLevels scores an upgrade as
// `weight[i] * error-removed / splats-added`, where
// `weight[i] = pixels[i] * (inView[i] ? 1 : offscreenWeight)`. Zero the weight
// of a hidden node and pushUpgrade's `if (gain <= 0) continue` refuses every
// upgrade, so the node stays at `tree.coarsest[i]`.
//
// WHY MASKING THE WEIGHT CANNOT PUNCH A HOLE, which is the whole reason to do
// it here rather than at the draw. The level never goes below coarsest, and
// coarsest is pinned, fetched first and never let go, so a hidden node still
// RENDERS — it just renders at the level the shell already paid for. If the
// bake is wrong the worst case is a patch that stays coarse, which is how the
// per-splat Hi-Z cull should have failed instead of punching gaps.
//
// `inView` is deliberately NOT touched: tests/visual/shls-node-visibility.spec
// asserts the bake's own frustum test agrees with nodeCoverage's, and that is a
// frustum claim. Occlusion gets its own `unoccluded` channel.

import { test, expect } from '@playwright/test';
import { treeFromLodMeta, type LodMeta } from '../src/runtime/tree';
import { selectLevels, nodeCoverage, type ShlsView } from '../src/runtime/select';
import { createShlsRuntime } from '../src/runtime/runtime';

/** Nodes at the given z centres, 1 m boxes, 3 levels: 400 / 200 / 100 splats,
 *  level l of node i in file (l * 10 + i). Same shape as shls-runtime.spec. */
function meta(zs: number[]): LodMeta {
  const children = zs.map((z, i) => {
    const lods: Record<string, { file: number; offset: number; count: number }> = {};
    [400, 200, 100].forEach((c, l) => {
      lods[String(l)] = { file: l * 10 + i, offset: 0, count: c };
    });
    return { bound: { min: [-0.5, -0.5, z - 0.5], max: [0.5, 0.5, z + 0.5] }, lods };
  });
  const filenames = Array.from({ length: 30 }, (_, f) => `${f}/meta.json`);
  return { lodLevels: 3, filenames, tree: { bound: { min: [-1, -1, -1], max: [1, 1, 100] }, children } };
}

const view = (): ShlsView => ({
  pos: [0, 0, 0], forward: [0, 0, 1], up: [0, 1, 0], fovY: Math.PI / 3, aspect: 1, heightPx: 1000,
});

/** A visibility row: bit n set means node n is visible from this cell. */
function row(visible: boolean[]): Uint8Array {
  const r = new Uint8Array(Math.ceil(visible.length / 8));
  visible.forEach((v, i) => { if (v) r[i >> 3] |= 1 << (i & 7); });
  return r;
}

test.describe('occlusion: nodeCoverage reports it without disturbing the frustum', () => {
  test('no row means no opinion: every node counts as unoccluded', () => {
    const t = treeFromLodMeta(meta([5, 5]));
    const cov = nodeCoverage(t, view());
    expect(Array.from(cov.unoccluded)).toEqual([1, 1]);
  });

  test('a row marks the hidden node and leaves inView alone', () => {
    const t = treeFromLodMeta(meta([5, 5]));
    const cov = nodeCoverage(t, view(), row([true, false]));
    expect(Array.from(cov.unoccluded)).toEqual([1, 0]);
    // Both are in front of the camera. Occlusion must not pretend otherwise:
    // shls-node-visibility.spec compares this field against the bake's own
    // frustum test.
    expect(Array.from(cov.inView)).toEqual([1, 1]);
  });
});

test.describe('occlusion: the budget stops buying hidden detail', () => {
  test('a hidden node stays at its coarsest level with budget to spare', () => {
    const t = treeFromLodMeta(meta([5, 5]));
    // Both nodes sit at the same distance, so pixels are equal and occlusion is
    // the only thing that can separate them. 500 is enough to take one node all
    // the way to level 0 (100 -> 200 -> 400) and nothing left over.
    const s = selectLevels(t, view(), { budget: 500, occlusionRow: row([true, false]) });
    expect(s.level[1]).toBe(t.coarsest[1]);
    expect(s.total).toBeLessThanOrEqual(500);
  });

  test('the freed budget goes to the node you can actually see', () => {
    const t = treeFromLodMeta(meta([5, 5]));
    const s = selectLevels(t, view(), { budget: 500, occlusionRow: row([true, false]) });
    expect(s.level[0]).toBe(0);
  });

  test('a hidden node still RENDERS — the level never goes below coarsest', () => {
    // The no-holes guarantee. A wrong bake costs sharpness, never geometry.
    const t = treeFromLodMeta(meta([5, 5, 5]));
    const s = selectLevels(t, view(), { budget: 10_000, occlusionRow: row([false, false, false]) });
    for (let i = 0; i < 3; i++) {
      expect(s.level[i]).toBe(t.coarsest[i]);
      expect(s.level[i]).toBeGreaterThanOrEqual(0);
    }
  });

  test('occludedWeight is the escape hatch: above zero, hidden nodes refine again', () => {
    const t = treeFromLodMeta(meta([5, 5]));
    const s = selectLevels(t, view(), {
      budget: 10_000, occlusionRow: row([true, false]), occludedWeight: 1,
    });
    expect(s.level[1]).toBe(0);
  });

  test('without a row the selection is exactly what it was before', () => {
    const t = treeFromLodMeta(meta([3, 40]));
    const before = selectLevels(t, view(), { budget: 500 });
    const after = selectLevels(t, view(), { budget: 500, occlusionRow: null });
    expect(after.level).toEqual(before.level);
    expect(after.total).toBe(before.total);
  });

  test('selection publishes the weight it used, so fetch cannot disagree', () => {
    const t = treeFromLodMeta(meta([5, 5]));
    const s = selectLevels(t, view(), { budget: 500, occlusionRow: row([true, false]) });
    expect(s.weight[0]).toBeGreaterThan(0);
    expect(s.weight[1]).toBe(0);
  });
});

test.describe('occlusion: the download stops too', () => {
  test('a hidden node never fetches a file beyond its pinned coarsest', async () => {
    // THE POINT OF THE WHOLE CHANGE. Node 1's finer levels live in files 11
    // (level 1) and 1 (level 0). Hidden, they must never be asked for; its
    // coarsest (file 21) is pinned and still must be.
    const t = treeFromLodMeta(meta([5, 5]));
    const asked: number[] = [];
    const rt = createShlsRuntime({
      tree: t,
      budget: 500,
      fetchFile: (f) => { asked.push(f); return Promise.resolve(); },
      inFlight: 8,
      occlusionRowFor: () => row([true, false]),
    });
    for (let i = 0; i < 40; i++) rt.tick(view(), i * 250);
    expect(asked).toContain(20); // node 0 coarsest, pinned
    expect(asked).toContain(21); // node 1 coarsest, pinned — still fetched
    expect(asked).not.toContain(11); // node 1 level 1 — hidden, never wanted
    expect(asked).not.toContain(1); // node 1 level 0 — hidden, never wanted
  });

  test('with no bake the same runtime fetches the finer files as before', async () => {
    const t = treeFromLodMeta(meta([5, 5]));
    const asked: number[] = [];
    const rt = createShlsRuntime({
      tree: t,
      budget: 500,
      fetchFile: (f) => { asked.push(f); return Promise.resolve(); },
      inFlight: 8,
    });
    for (let i = 0; i < 40; i++) rt.tick(view(), i * 250);
    // Not asserting WHICH finer file wins, only that refinement still happens:
    // the regression this guards is occlusion leaking into the no-bake path.
    expect(asked.some((f) => f !== 20 && f !== 21)).toBe(true);
  });
});

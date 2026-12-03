// Logic regression: the SHLS runtime (shls/src/runtime): tree, selection,
// showing, fetching and letting go. Engine-free, so it runs anywhere.
//
// Pinned here:
//   - tree: leaves only, error = ln(finest / level), missing levels marked;
//   - select: the budget is never exceeded; a node filling the view gets
//     detail before a small one; off-screen nodes get less than on-screen;
//   - runtime: the coarsest level is fetched first and never let go; a node
//     shows the finest resident level at or coarser than its target; fetches
//     go to the file removing the most on-screen error per splat; unwanted
//     files are let go past the cap, least recently wanted first.
// The measured effect lives on shls/bench/runtime-sim, not here.

import { test, expect } from '@playwright/test';
import { treeFromLodMeta, type LodMeta } from '../src/runtime/tree';
import { selectLevels, nodeCoverage, type ShlsView } from '../src/runtime/select';
import { createShlsRuntime } from '../src/runtime/runtime';
import { screenError } from '../src/runtime/metrics';

/** Nodes along +z at the given centres, 1 m boxes, 3 levels: 400 / 200 / 100
 *  splats, level l of node i in file (l * 10 + i). */
function meta(zs: number[], missing?: [number, number]): LodMeta {
  const children = zs.map((z, i) => {
    const lods: Record<string, { file: number; offset: number; count: number }> = {};
    [400, 200, 100].forEach((c, l) => {
      if (missing && missing[0] === i && missing[1] === l) return;
      lods[String(l)] = { file: l * 10 + i, offset: 0, count: c };
    });
    return { bound: { min: [-0.5, -0.5, z - 0.5], max: [0.5, 0.5, z + 0.5] }, lods };
  });
  const filenames = Array.from({ length: 30 }, (_, f) => `${f}/meta.json`);
  return { lodLevels: 3, filenames, tree: { bound: { min: [-1, -1, -1], max: [1, 1, 100] }, children } };
}
const view = (fwdZ = 1): ShlsView => ({ pos: [0, 0, 0], forward: [0, 0, fwdZ], up: [0, 1, 0], fovY: Math.PI / 3, aspect: 1, heightPx: 1000 });

test.describe('tree', () => {
  test('leaves, errors, a missing level', () => {
    const t = treeFromLodMeta(meta([5, 20], [1, 1]));
    expect(t.nodeCount).toBe(2);
    expect(t.error[0]).toBe(0);
    expect(t.error[1]).toBeCloseTo(Math.log(2));
    expect(t.error[2]).toBeCloseTo(Math.log(4));
    expect(t.file[1 * 3 + 1]).toBe(-1);
    expect(t.coarsest[0]).toBe(2);
    expect(t.finestTotal).toBe(800);
    expect(t.coarsestTotal).toBe(200);
  });
});

test.describe('select', () => {
  test('never over budget; the near node before the far one', () => {
    const t = treeFromLodMeta(meta([3, 40]));
    const s = selectLevels(t, view(), { budget: 500 });
    expect(s.total).toBeLessThanOrEqual(500);
    expect(s.level[0]).toBe(0);
    expect(s.level[1]).toBe(2);
    expect(selectLevels(t, view(), { budget: 10_000 }).level).toEqual(new Int8Array([0, 0]));
  });

  test('off screen gets less than on screen at the same distance', () => {
    const t = treeFromLodMeta(meta([5, -5]));
    const s = selectLevels(t, view(), { budget: 500, offscreenWeight: 0.1 });
    expect(s.inView[0]).toBe(1);
    expect(s.inView[1]).toBe(0);
    expect(s.level[0]).toBeLessThan(s.level[1]);
  });
});

test.describe('runtime', () => {
  test('pinned first, fallback shown, best-value fetch, pinned never let go', async () => {
    const t = treeFromLodMeta(meta([3, 40]));
    const asked: number[] = [];
    const pending = new Map<number, () => void>();
    const rt = createShlsRuntime({
      // Off-screen weight 0: once turned away, node 0 wants only its coarsest level.
      tree: t, budget: 500, inFlight: 2, residentCap: 450, offscreenWeight: 0,
      fetchFile: (f) => { asked.push(f); return new Promise<void>((r) => pending.set(f, r)); },
    });
    const land = async (f: number) => { pending.get(f)!(); pending.delete(f); await Promise.resolve(); await Promise.resolve(); };
    let st = rt.tick(view(), 0);
    expect(asked.sort()).toEqual([20, 21]);
    expect(st.pinnedComplete).toBe(false);
    await land(20); await land(21);
    st = rt.tick(view(), 16);
    expect(st.pinnedComplete).toBe(true);
    expect(Array.from(st.shown)).toEqual([2, 2]);
    // Node 0 wants level 0 (file 0): it is the fetch, the node shows level 2 meanwhile.
    expect(asked).toContain(0);
    await land(0);
    st = rt.tick(view(), 32);
    expect(st.shown[0]).toBe(0);
    // Turn round: node 0 is no longer wanted at level 0. Past the cap it goes, pinned stay.
    for (let k = 0; k < 3; k++) st = rt.tick(view(-1), 400 + k * 250);
    expect(st.evicted).toBeGreaterThanOrEqual(1);
    expect(st.shown[0]).toBe(2);
  });

  test('a failed fetch waits before it is tried again', async () => {
    const t = treeFromLodMeta(meta([3]));
    const asked: number[] = [];
    const rt = createShlsRuntime({
      tree: t, budget: 500, inFlight: 1,
      fetchFile: (f) => { asked.push(f); return Promise.reject(new Error('pool full')); },
    });
    const settle = async () => { for (let k = 0; k < 4; k++) await Promise.resolve(); };
    // Every fetch fails here; count how often the pinned file 20 is asked for.
    const tries = () => asked.filter((f) => f === 20).length;
    rt.tick(view(), 0);
    await settle();
    expect(tries()).toBe(1);
    // The next frames do not fetch it again (it used to: every tick).
    for (let k = 1; k <= 30; k++) { rt.tick(view(), k * 16); await settle(); }
    expect(tries()).toBe(1);
    rt.tick(view(), 1001);
    await settle();
    expect(tries()).toBe(2);
    // then twice as long
    rt.tick(view(), 2500); await settle();
    expect(tries()).toBe(2);
    rt.tick(view(), 3002); await settle();
    expect(tries()).toBe(3);
  });

  test('the pool limit: page-rounded cost, idle files go first, or the fetch waits', async () => {
    // Two nodes ahead, one behind; pinned files 20, 21, 22.
    const t = treeFromLodMeta(meta([3, 40, -40]));
    const asked: number[] = [];
    const evicted: number[] = [];
    const pending = new Map<number, () => void>();
    // Every file costs a whole 1000-splat page; the pool holds four.
    const rt = createShlsRuntime({
      tree: t, budget: 10_000, inFlight: 1, offscreenWeight: 0,
      fileCost: () => 1000, residentLimit: 4000,
      fetchFile: (f) => { asked.push(f); return new Promise<void>((r) => pending.set(f, r)); },
      onEvict: (f) => evicted.push(f),
    });
    const land = async (f: number) => { pending.get(f)!(); pending.delete(f); for (let k = 0; k < 3; k++) await Promise.resolve(); };
    rt.tick(view(), 0); await land(asked[0]);
    rt.tick(view(), 16); await land(asked[1]);
    rt.tick(view(), 32); await land(asked[2]);
    rt.tick(view(), 48); await land(asked[3]);
    // Four resident, all wanted (three pinned, one detail ahead), and the
    // other node ahead still wants detail: the pool is full, so it waits.
    rt.tick(view(), 64);
    expect(asked.length).toBe(4);
    expect(evicted).toEqual([]);
    // Turn round: the detail ahead is idle now and gives its page to the node
    // behind, which is fetched in the same tick.
    const detailAhead = asked[3];
    rt.tick(view(-1), 400);
    expect(evicted).toEqual([detailAhead]);
    expect(asked.length).toBe(5);
    expect(asked[4] % 10).toBe(2);
  });

  test('score: 0 at full detail, blank worst', () => {
    const t = treeFromLodMeta(meta([3]));
    const cov = nodeCoverage(t, view());
    expect(screenError(t, cov, [0])).toBe(0);
    expect(screenError(t, cov, [1])).toBeCloseTo(Math.log(2));
    expect(screenError(t, cov, [-1])).toBeCloseTo(Math.log(4) + 1);
  });
});

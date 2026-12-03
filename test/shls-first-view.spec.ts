// Logic regression: the first-view warm (shls/src/delivery/first-view.ts).
// The start screens pull these files into the cache before Start; the plan
// must put the whole shell first and the detail nearest the spawn, facing
// side first, within its budget.

import { test, expect } from '@playwright/test';
import { treeFromLodMeta, type LodMeta } from '../src/runtime/tree';
import { planFirstView, worldToTree } from '../src/delivery/first-view';

/** A row of 6 nodes along +Z (and one behind, at -Z), each 10 m long; level 0
 *  file per node (100k splats), level 1 one shared shell file. */
function town(): ReturnType<typeof treeFromLodMeta> {
  const zs = [-20, 0, 10, 20, 30, 40, 80];
  const filenames = ['shell/meta.json', ...zs.map((_, i) => `n${i}/meta.json`)];
  const children = zs.map((z, i) => ({
    bound: { min: [-5, 0, z], max: [5, 5, z + 10] },
    lods: { 0: { file: i + 1, count: 100_000 }, 1: { file: 0, offset: i * 1000, count: 1000 } },
  }));
  return treeFromLodMeta({ lodLevels: 2, filenames, tree: { children } } as unknown as LodMeta);
}

test('the shell comes first, then the nearest detail, facing side before behind', () => {
  const t = town();
  const plan = planFirstView(t, { eye: [0, 1.6, 5], forward: [0, 1], detailSplats: 250_000 });
  expect(plan[0]).toBe(0); // the shared shell file, once
  expect(plan.filter((f) => f === 0).length).toBe(1);
  // Standing in node 1 (z 0..10), facing +Z: node 1, then node 2 (ahead) before node 0 (behind).
  expect(plan.slice(1)).toEqual([2, 3]);
});

test('no facing: the nearest detail either side; the budget and the far limit hold', () => {
  const t = town();
  const plan = planFirstView(t, { eye: [0, 1.6, 5], detailSplats: 10_000_000 });
  // Within 25 m: the finest level. 25..60 m: one level coarser, which in this
  // two-level town is the shell. Past 60 m: the shell only.
  expect(plan).toEqual([0, 2, 3, 1, 4, 5]);
  expect(plan).not.toContain(6);
  expect(plan).not.toContain(7);
  expect(planFirstView(t, { eye: [0, 1.6, 5], detailSplats: 0 })).toEqual([0]);
});

test('world to tree undoes the town placement', () => {
  expect(worldToTree([1, 2, 3])).toEqual([1, 2, 3]);
  const flip = worldToTree([1, 2, 3], [180, 0, 0]);
  expect(flip[0]).toBeCloseTo(1); expect(flip[1]).toBeCloseTo(-2); expect(flip[2]).toBeCloseTo(-3);
  const yaw = worldToTree([1, 0, 0], [0, 90, 0]);
  // A +90 deg turn about Y took local +Z to world +X, so world +X is local +Z.
  expect(yaw[0]).toBeCloseTo(0); expect(yaw[2]).toBeCloseTo(1);
  const scaled = worldToTree([2, 4, 6], undefined, 2);
  expect(scaled).toEqual([1, 2, 3]);
});

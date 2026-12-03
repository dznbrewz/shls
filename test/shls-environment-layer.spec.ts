// The bundle's environment layer (the captured sky and far field) as one more
// SHLS node. The engine path always drew it; SHLS read only the octree's
// leaves and drew the clear colour where the sky should be (2026-10-13).

import { test, expect } from '@playwright/test';
import { treeFromLodMeta, withEnvironment, type LodMeta } from '../src/runtime/tree';
import { createShlsRuntime } from '../src/runtime/runtime';

const META: LodMeta = {
  lodLevels: 2,
  filenames: ['0_0/meta.json', '1_0/meta.json'],
  environment: 'env/meta.json',
  tree: {
    children: [
      { bound: { min: [0, 0, 0], max: [1, 1, 1] }, lods: { 0: { file: 0, offset: 0, count: 100 }, 1: { file: 1, offset: 0, count: 10 } } },
      { bound: { min: [5, 0, 0], max: [6, 1, 1] }, lods: { 0: { file: 0, offset: 100, count: 80 }, 1: { file: 1, offset: 10, count: 8 } } },
    ],
  },
};
const BOX = [-3000, -3000, -3000, 3000, 3000, 3000];

test('the layer is appended LAST, so a leaf-indexed occlusion bake still lines up', () => {
  const leaves = treeFromLodMeta(META);
  const t = withEnvironment(leaves, 'env/meta.json', 35_047, BOX);
  expect(t.nodeCount).toBe(leaves.nodeCount + 1);
  for (let n = 0; n < leaves.nodeCount; n++) {
    expect(Array.from(t.bounds.subarray(n * 6, n * 6 + 6))).toEqual(Array.from(leaves.bounds.subarray(n * 6, n * 6 + 6)));
    expect(t.coarsest[n]).toBe(leaves.coarsest[n]);
  }
  const e = leaves.nodeCount, L = t.levels;
  expect(t.fileUrls[t.file[e * L]]).toBe('env/meta.json');
  expect(t.count[e * L]).toBe(35_047);
  expect(t.error[e * L]).toBe(0);
  expect(t.coarsest[e]).toBe(0);
  expect(t.file[e * L + 1]).toBe(-1); // one level: nothing to upgrade to
  expect(t.coarsestTotal).toBe(leaves.coarsestTotal + 35_047);
});

test('the runtime pins the layer: fetched first and shown, whatever the budget', async () => {
  const t = withEnvironment(treeFromLodMeta(META), 'env/meta.json', 35_047, BOX);
  const fetched: number[] = [];
  const rt = createShlsRuntime({ tree: t, budget: 1, inFlight: 8, fetchFile: async (f) => { fetched.push(f); } });
  const view = { pos: [0.5, 0.5, -10] as [number, number, number], forward: [0, 0, 1] as [number, number, number], up: [0, 1, 0] as [number, number, number], fovY: 1, aspect: 1, heightPx: 100 };
  rt.tick(view, 0);
  await new Promise((r) => setTimeout(r, 0));
  const st = rt.tick(view, 1);
  const envFile = t.fileUrls.indexOf('env/meta.json');
  expect(fetched).toContain(envFile);
  expect(st.shown[t.nodeCount - 1]).toBe(0);
});

test('no layer, or a broken one, leaves the tree exactly as it was', () => {
  const leaves = treeFromLodMeta(META);
  expect(withEnvironment(leaves, 'env/meta.json', 0, BOX)).toBe(leaves);
  expect(withEnvironment(leaves, 'env/meta.json', 10, [1, 2, 3])).toBe(leaves);
});

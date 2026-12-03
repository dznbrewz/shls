// Logic regression: the node-visibility bake (scripts/bake-node-visibility.mjs),
// which culls octree nodes that the collision mesh hides from where a player
// can stand. Engine-free and GPU-free, so it runs anywhere.
//
// Pinned here, in order of how badly it breaks if it drifts:
//   1. NODE ORDER matches shls/src/runtime/tree.ts treeFromLodMeta. The bake
//      emits a bitset indexed by node, so a traversal that disagrees masks the
//      WRONG nodes and the scene silently loses parts of itself with no error
//      anywhere. Checked against both a synthetic tree and a real bundle.
//   2. The frustum test agrees with select.ts nodeCoverage, so "the margin over
//      frustum culling" is a margin over what the runtime actually culls and
//      not over a second, slightly different frustum.
//   3. The march reports a wall between eye and target, reports a clear line as
//      clear, and does not count either endpoint's own voxel (the eye stands on
//      the collider and a node box contains the geometry it describes, so
//      counting them would report everything occluded by itself).
//   4. Standing cells sit ABOVE the lowest near-horizontal surface, which in
//      the capture frame means more negative Y. Getting this backwards puts the
//      eye underground and reports everything occluded.
//
// The measured effect lives in shls/bench/results/node-visibility-2026-10-04.md,
// not here.

import { test, expect } from '@playwright/test';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { treeFromLodMeta, type LodMeta } from '../src/runtime/tree';
import { shlsVisibility, rowHas, type ShlsVisibilityHeader } from '../src/runtime/visibility';
import { nodeCoverage, type ShlsView } from '../src/runtime/select';
import {
  bake,
  dilate,
  packRows,
  readLeaves,
  voxelise,
  standingCells,
  blocked,
  visibleFrom,
  inFrustum,
  PROBE_FOV_Y,
  PROBE_ASPECT,
  EYE_M,
  type VoxelGrid,
} from '../scripts/bake-node-visibility.mjs';

/** A tree with inner nodes and uneven level coverage, so the traversal has
 *  something to get wrong: leaves at two depths, one leaf missing its finest
 *  level, one inner node carrying no lods at all. */
function meta(): LodMeta {
  const leaf = (x: number, counts: Array<number | null>) => ({
    bound: { min: [x, 0, 0], max: [x + 1, 1, 1] },
    lods: counts.reduce<Record<string, { file: number; offset: number; count: number }>>(
      (acc, c, l) => {
        if (c != null) acc[String(l)] = { file: l, offset: 0, count: c };
        return acc;
      },
      {},
    ),
  });
  return {
    lodLevels: 3,
    filenames: ['a', 'b', 'c'],
    tree: {
      bound: { min: [0, 0, 0], max: [5, 1, 1] },
      children: [
        leaf(0, [400, 200, 100]),
        {
          bound: { min: [1, 0, 0], max: [3, 1, 1] },
          children: [leaf(1, [null, 200, 100]), leaf(2, [400, 200, 100])],
        },
        leaf(3, [400, null, 100]),
      ],
    },
  } as LodMeta;
}

/** A solid wall of occupancy on the plane x = wallX, spanning y and z. */
function wallGrid(wallX: number): { occ: Uint8Array; grid: VoxelGrid } {
  const grid: VoxelGrid = { min: [0, 0, 0], dim: [10, 10, 10], cell: 1 };
  const occ = new Uint8Array(10 * 10 * 10);
  for (let j = 0; j < 10; j++) {
    for (let k = 0; k < 10; k++) occ[(wallX * 10 + j) * 10 + k] = 1;
  }
  return { occ, grid };
}

test.describe('node-visibility bake', () => {
  test('node order and bounds match treeFromLodMeta', () => {
    const m = meta();
    const tree = treeFromLodMeta(m);
    const leaves = readLeaves(m);

    expect(leaves.length).toBe(tree.nodeCount);
    for (let i = 0; i < tree.nodeCount; i++) {
      expect(leaves[i].min).toEqual([
        tree.bounds[i * 6],
        tree.bounds[i * 6 + 1],
        tree.bounds[i * 6 + 2],
      ]);
      expect(leaves[i].max).toEqual([
        tree.bounds[i * 6 + 3],
        tree.bounds[i * 6 + 4],
        tree.bounds[i * 6 + 5],
      ]);
    }
  });

  test('finestCount is the splats at the finest level present', () => {
    const leaves = readLeaves(meta());
    // Leaf order is depth-first, children in order: x=0, x=1, x=2, x=3.
    expect(leaves.map((l) => l.finestCount)).toEqual([400, 200, 400, 400]);
  });

  test('node order matches treeFromLodMeta on a real bundle', () => {
    const p = join(process.cwd(), 'public/arena/la-sarraz-sog/lod-meta.json');
    // Gitignored binaries are stripped in some checkouts; the index is tracked,
    // but skip rather than fail where the bundle is genuinely absent.
    test.skip(!existsSync(p), 'la-sarraz bundle index not present');
    const m = JSON.parse(readFileSync(p, 'utf8')) as LodMeta;
    const tree = treeFromLodMeta(m);
    const leaves = readLeaves(m);

    expect(leaves.length).toBe(tree.nodeCount);
    expect(leaves.length).toBeGreaterThan(100);
    for (let i = 0; i < tree.nodeCount; i++) {
      expect(leaves[i].min[0]).toBeCloseTo(tree.bounds[i * 6], 3);
      expect(leaves[i].max[2]).toBeCloseTo(tree.bounds[i * 6 + 5], 3);
    }
  });

  test('the frustum test agrees with select.ts nodeCoverage', () => {
    const m = JSON.parse(
      JSON.stringify({
        lodLevels: 1,
        filenames: ['a'],
        tree: {
          bound: { min: [-50, -5, -50], max: [50, 5, 50] },
          // A ring of small boxes, so some fall inside the frustum and some do not.
          children: Array.from({ length: 24 }, (_, i) => {
            const a = (i / 24) * Math.PI * 2;
            const x = Math.cos(a) * 30;
            const z = Math.sin(a) * 30;
            return {
              bound: { min: [x - 1, -1, z - 1], max: [x + 1, 1, z + 1] },
              lods: { 0: { file: 0, offset: 0, count: 10 } },
            };
          }),
        },
      }),
    ) as LodMeta;
    const tree = treeFromLodMeta(m);
    const leaves = readLeaves(m);
    const eye = { x: 0, y: 0, z: 0 };

    for (const yaw of [0, 0.7, Math.PI / 2, 2.5, Math.PI, 4.2, 5.9]) {
      const forward: [number, number, number] = [Math.sin(yaw), 0, Math.cos(yaw)];
      const view: ShlsView = {
        pos: [eye.x, eye.y, eye.z],
        forward,
        // Up is -Y in the capture frame; the bake uses the same.
        up: [0, -1, 0],
        fovY: PROBE_FOV_Y,
        aspect: PROBE_ASPECT,
        heightPx: 1080,
      };
      const mine = inFrustum(leaves, eye, yaw);
      const theirs = nodeCoverage(tree, view).inView;
      expect([...mine]).toEqual([...theirs]);
    }
    // The ring must actually straddle the frustum, or this proves nothing.
    const counted = [...inFrustum(leaves, eye, 0)].reduce((a, b) => a + b, 0);
    expect(counted).toBeGreaterThan(0);
    expect(counted).toBeLessThan(leaves.length);
  });

  test('the march sees a wall and clear air', () => {
    const { occ, grid } = wallGrid(5);
    const eye = { x: 1.5, y: 5.5, z: 5.5 };
    // Straight through the wall at x = 5.
    expect(blocked(occ, grid, eye, 8.5, 5.5, 5.5)).toBe(true);
    // Stopping short of it.
    expect(blocked(occ, grid, eye, 4.5, 5.5, 5.5)).toBe(false);
    // Along the wall's own side, never crossing it.
    expect(blocked(occ, grid, eye, 1.5, 9.5, 9.5)).toBe(false);
  });

  test('the march ignores occupancy at either endpoint', () => {
    const grid: VoxelGrid = { min: [0, 0, 0], dim: [10, 10, 10], cell: 1 };
    const occ = new Uint8Array(10 * 10 * 10);
    const at = (i: number, j: number, k: number) => (i * 10 + j) * 10 + k;
    // The eye's own voxel and the target's own voxel are solid, nothing between.
    occ[at(1, 5, 5)] = 1;
    occ[at(8, 5, 5)] = 1;
    expect(blocked(occ, grid, { x: 1.5, y: 5.5, z: 5.5 }, 8.5, 5.5, 5.5)).toBe(false);
    // One voxel in the middle, and it is seen.
    occ[at(5, 5, 5)] = 1;
    expect(blocked(occ, grid, { x: 1.5, y: 5.5, z: 5.5 }, 8.5, 5.5, 5.5)).toBe(true);
  });

  test('a node is visible if any one corner is reachable', () => {
    const { occ, grid } = wallGrid(5);
    const eye = { x: 1.5, y: 5.5, z: 5.5 };
    // Entirely behind the wall: every sample crosses x = 5.
    const hidden = [{ min: [7, 5, 5], max: [8, 6, 6], finestCount: 10 }];
    expect(visibleFrom(occ, grid, hidden, eye)[0]).toBe(0);
    // Straddling it: the near corners are reachable.
    const straddling = [{ min: [2, 5, 5], max: [8, 6, 6], finestCount: 10 }];
    expect(visibleFrom(occ, grid, straddling, eye)[0]).toBe(1);
  });

  test('a node is not hidden by the geometry inside its own box', () => {
    // The la-sarraz grass strip (2026-10-13): a GROUND node, whose box holds
    // the ground slab it describes. Up is -Y, so the eye at y = 3.5 stands
    // 1.5 m over a slab filling y = 5. Every ray to a far sample skims the
    // slab and crossed a solid voxel just short of the target, so the node
    // hid itself and the runtime punched a hole where the grass was.
    const grid: VoxelGrid = { min: [0, 0, 0], dim: [30, 10, 10], cell: 1 };
    const occ = new Uint8Array(30 * 10 * 10);
    const at = (i: number, j: number, k: number) => (i * 10 + j) * 10 + k;
    for (let i = 0; i < 30; i++) for (let k = 0; k < 10; k++) occ[at(i, 5, k)] = 1;
    const eye = { x: 1.5, y: 3.5, z: 5.5 };
    // The splats sit INSIDE the collider's ground layer, not on top of it.
    const ground = [{ min: [15, 5.3, 2], max: [25, 5.7, 8], finestCount: 10 }];
    expect(visibleFrom(occ, grid, ground, eye)[0]).toBe(1);
    // Geometry BETWEEN the eye and a box still hides it: a wall at x = 10
    // standing up out of the slab blocks the same node.
    for (let j = 0; j < 5; j++) for (let k = 0; k < 10; k++) occ[at(10, j, k)] = 1;
    expect(visibleFrom(occ, grid, ground, eye)[0]).toBe(0);
  });

  test('standing cells sit above the lowest surface, which is -Y here', () => {
    // Two near-horizontal quads in the same cell: a street at y = 4 and a roof
    // at y = -6. Up is -Y, so the roof is the HIGHER one and the street wins.
    const positions: number[] = [];
    const indices: number[] = [];
    const quad = (y: number) => {
      const b = positions.length / 3;
      positions.push(0, y, 0, 4, y, 0, 4, y, 4, 0, y, 4);
      indices.push(b, b + 1, b + 2, b, b + 2, b + 3);
    };
    quad(-6);
    quad(4);
    const cells = standingCells(positions, indices, 8);
    expect(cells.length).toBe(1);
    // Street at y = 4, eye 1.6 above it, and above means more negative.
    expect(cells[0].y).toBeCloseTo(4 - EYE_M, 5);
  });

  test('a vertical wall is never a standing surface', () => {
    const positions = [0, 0, 0, 0, 4, 0, 0, 4, 4, 0, 0, 4];
    const indices = [0, 1, 2, 0, 2, 3];
    expect(standingCells(positions, indices, 8)).toEqual([]);
  });

  test('voxelise marks every cell a triangle crosses', () => {
    const grid: VoxelGrid = { min: [0, 0, 0], dim: [8, 8, 8], cell: 1 };
    // A triangle spanning x = 0.5 .. 6.5 at y = z = 0.5.
    const positions = [0.5, 0.5, 0.5, 6.5, 0.5, 0.5, 6.5, 0.5, 1.5];
    const occ = voxelise(positions, [0, 1, 2], grid);
    for (let i = 0; i <= 6; i++) expect(occ[(i * 8 + 0) * 8 + 0]).toBe(1);
    // Nothing marked well away from it.
    expect(occ[(7 * 8 + 7) * 8 + 7]).toBe(0);
  });
});

// The runtime side. Everything here is about the SAFE DIRECTION: a bake that
// is absent, stale, truncated or undilated must degrade to "draw everything",
// never to "hide something the camera can see". A hole in the scene is how the
// per-splat Hi-Z cull failed and got switched off.
test.describe('shlsVisibility', () => {
  /** 3 nodes, 2 cells: cell "0,0" sees nodes 0 and 2, cell "1,0" sees node 1. */
  function bake(): { header: ShlsVisibilityHeader; bin: Uint8Array } {
    const rowBytes = 1;
    const bin = new Uint8Array(2 * rowBytes);
    bin[0] = 0b101;
    bin[1] = 0b010;
    return {
      header: { version: 1, cellM: 8, nodeCount: 3, rowBytes, cells: { '0,0': 0, '1,0': 1 }, dilated: true },
      bin,
    };
  }

  test('reads the bit for the cell the position falls in', () => {
    const { header, bin } = bake();
    const v = shlsVisibility(header, bin, 3);
    // x in [0,8) -> i = 0; z in [0,8) -> j = 0.
    expect([0, 1, 2].map((n) => v.visible([4, 0, 4], n))).toEqual([true, false, true]);
    // x in [8,16) -> i = 1.
    expect([0, 1, 2].map((n) => v.visible([12, 0, 4], n))).toEqual([false, true, false]);
    // Y is ignored: these arenas are 2.5D towns and the bake is keyed on x, z.
    expect(v.visible([4, -999, 4], 0)).toBe(true);
  });

  test('negative coordinates floor, they do not truncate', () => {
    const { header, bin } = bake();
    const v = shlsVisibility({ ...header, cells: { '-1,0': 0, '0,0': 1 } }, bin, 3);
    // -4 / 8 = -0.5, which floors to -1. Truncation would give 0 and read the
    // wrong row, which is the unsafe direction.
    expect(v.visible([-4, 0, 4], 0)).toBe(true);
    expect(v.visible([-4, 0, 4], 1)).toBe(false);
  });

  test('a position outside the bake has no opinion, so everything is visible', () => {
    const { header, bin } = bake();
    const v = shlsVisibility(header, bin, 3);
    expect(v.rowFor([900, 0, 900])).toBeNull();
    for (const n of [0, 1, 2]) expect(v.visible([900, 0, 900], n)).toBe(true);
  });

  test('rowFor and visible agree, and rowHas reads the same bits', () => {
    const { header, bin } = bake();
    const v = shlsVisibility(header, bin, 3);
    const row = v.rowFor([4, 0, 4]);
    expect(row).not.toBeNull();
    for (const n of [0, 1, 2]) expect(rowHas(row as Uint8Array, n)).toBe(v.visible([4, 0, 4], n));
  });

  test('a node the bake never saw is visible, not hidden', () => {
    // The environment layer (captured sky + far field) is appended to the tree
    // AFTER the bake's leaves, so its index is nodeCount. That bit lands in a
    // row's zero padding, or past the row, and read as HIDDEN: the sky was
    // auctioned at the occluded weight and ?shlsoccdraw=1 dropped it outright.
    const { header, bin } = bake();
    const v = shlsVisibility(header, bin, 3);
    const row = v.rowFor([12, 0, 4]) as Uint8Array; // sees node 1 only
    expect(rowHas(row, 0)).toBe(false);
    expect(rowHas(row, 3)).toBe(true);   // padding bit of the last byte
    expect(rowHas(row, 8)).toBe(true);   // past the row entirely
    expect(v.visible([12, 0, 4], 3)).toBe(true);
    expect(v.visible([12, 0, 4], 8)).toBe(true);
    // The caller's buffer is not written to.
    expect([...bin]).toEqual([0b101, 0b010]);
  });

  test('refuses a bake built for a different node count', () => {
    const { header, bin } = bake();
    // The bitset is indexed BY NODE, so a bake from another build of the
    // bundle masks the WRONG nodes with no error anywhere downstream.
    expect(() => shlsVisibility(header, bin, 4)).toThrow(/3 nodes, tree has 4/);
  });

  test('refuses an undilated bake', () => {
    const { header, bin } = bake();
    expect(() => shlsVisibility({ ...header, dilated: false }, bin, 3)).toThrow(/undilated/);
  });

  test('refuses a truncated bitset', () => {
    const { header } = bake();
    expect(() => shlsVisibility(header, new Uint8Array(1), 3)).toThrow(/needs 2B/);
  });

  test('a row read from a real bake is a superset of the undilated row', () => {
    // Dilation is what makes a row safe for a camera anywhere in the cell, so
    // the shipped row can only ever have MORE bits set than the raw one.
    const nodes = 3;
    const raw = [new Uint8Array([0b001]), new Uint8Array([0b010])];
    const dilatedBin = new Uint8Array([0b011, 0b011]);
    const header: ShlsVisibilityHeader = {
      version: 1, cellM: 8, nodeCount: nodes, rowBytes: 1,
      cells: { '0,0': 0, '1,0': 1 }, dilated: true,
    };
    const v = shlsVisibility(header, dilatedBin, nodes);
    for (const [cell, pos] of [[0, [4, 0, 4]], [1, [12, 0, 4]]] as Array<[number, number[]]>) {
      for (let n = 0; n < nodes; n++) {
        if (rowHas(raw[cell], n)) expect(v.visible(pos as [number, number, number], n)).toBe(true);
      }
    }
  });
});

// THE BAKE-TO-RUNTIME CONTRACT, on real shipped bytes.
//
// Each side is unit-tested above, but the thing that actually breaks in
// practice is the SEAM: a bitset written by one node ordering and read by
// another, or a shipped file that no longer matches the inputs it claims to
// come from. Nothing downstream can detect either — the scene just loses
// pieces. So this rebakes la-sarraz from the committed index and collider and
// asserts the result is byte-identical to the file in the tree, then reads
// that file back through the runtime and checks it agrees node for node.
test.describe('the shipped bake round-trips', () => {
  const BUNDLE = 'public/arena/la-sarraz-sog';
  const COLLIDER = 'public/arena/la-sarraz.collision-phone.glb';

  test('visibility.bin is reproducible from the committed index and collider', () => {
    const root = process.cwd();
    const meta = join(root, BUNDLE, 'lod-meta.json');
    const coll = join(root, COLLIDER);
    const binPath = join(root, BUNDLE, 'visibility.bin');
    const hdrPath = join(root, BUNDLE, 'visibility.json');
    // The collider is a gitignored binary; skip rather than fail where a
    // checkout genuinely does not have it.
    test.skip(
      ![meta, coll, binPath, hdrPath].every((f) => existsSync(f)),
      'la-sarraz bundle, collider or bake not present',
    );
    test.setTimeout(120_000);

    const header = JSON.parse(readFileSync(hdrPath, 'utf8')) as ShlsVisibilityHeader;
    const shipped = new Uint8Array(readFileSync(binPath));

    const r = bake({ lodMetaPath: meta, colliderPath: coll, cellM: header.cellM });
    const rebuilt = packRows(dilate(r.rows, r.cells, r.nodes.length), r.nodes.length);

    // Same shape as the header claims...
    expect(r.nodes.length).toBe(header.nodeCount);
    expect(rebuilt.rowBytes).toBe(header.rowBytes);
    expect(r.cells.length).toBe(Object.keys(header.cells).length);
    // ...and the same bytes, which is what makes the shipped file auditable.
    expect(Buffer.from(rebuilt.buf).equals(Buffer.from(shipped))).toBe(true);
  });

  test('the runtime reads the shipped file as the bake wrote it', () => {
    const root = process.cwd();
    const binPath = join(root, BUNDLE, 'visibility.bin');
    const hdrPath = join(root, BUNDLE, 'visibility.json');
    const metaPath = join(root, BUNDLE, 'lod-meta.json');
    test.skip(
      ![binPath, hdrPath, metaPath].every((f) => existsSync(f)),
      'la-sarraz bundle or bake not present',
    );

    const header = JSON.parse(readFileSync(hdrPath, 'utf8')) as ShlsVisibilityHeader;
    const bin = new Uint8Array(readFileSync(binPath));
    // The node count the RUNTIME derives, from the same index the game reads.
    const tree = treeFromLodMeta(JSON.parse(readFileSync(metaPath, 'utf8')) as LodMeta);
    const v = shlsVisibility(header, bin, tree.nodeCount);

    expect(v.cellM).toBe(header.cellM);
    expect(v.cellCount).toBe(Object.keys(header.cells).length);

    // For every baked cell, a capture-frame position inside it must resolve to
    // that cell's row. This is the lookup the game does every frame, and the
    // arithmetic it depends on (floor, not truncate) is where a negative
    // coordinate would silently read a neighbour.
    let checked = 0;
    let anyMasked = false;
    for (const [key, idx] of Object.entries(header.cells)) {
      const [i, j] = key.split(',').map(Number);
      // Mid-cell, so the floor is unambiguous.
      const pos: [number, number, number] = [(i + 0.5) * header.cellM, 0, (j + 0.5) * header.cellM];
      const row = v.rowFor(pos);
      expect(row).not.toBeNull();
      // Node for node, not byte for byte: the runtime sets the padding bits
      // past nodeCount, so a node the bake never saw reads as visible.
      const expected = bin.subarray(idx * header.rowBytes, (idx + 1) * header.rowBytes);
      for (let n = 0; n < header.nodeCount; n++) {
        if (rowHas(row as Uint8Array, n) !== rowHas(expected, n)) {
          throw new Error(`cell ${key}: node ${n} reads differently from the file`);
        }
      }
      // And the row must actually mask something, or the bake is inert.
      for (let n = 0; n < tree.nodeCount; n++) {
        if (!rowHas(row as Uint8Array, n)) { anyMasked = true; break; }
      }
      checked++;
    }
    expect(checked).toBeGreaterThan(100);
    expect(anyMasked).toBe(true);
  });
});

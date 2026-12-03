// Logic regression: SHLS's GPU buffer sizing for PlayCanvas 2.21.4's
// streamed octree (shls/src/delivery/alloc-presize.ts, gpu-headroom.ts).
//
// Pinned here, against fakes shaped like the engine's director / world /
// allocator / projector / scratch:
//   - the allocator is grown to budget x 1.15 while little is resident, with
//     the world told to rebuild; late, or already big enough, it is left alone;
//   - the projector cache and compaction scratch grow by the factor, never past
//     the allocator's capacity, never below what is asked for;
//   - while the cover is up both are sized once to min(budget, finest total);
//   - an engine without the internals is left alone.
// The measured effect lives on the engine-in-the-loop bench, not here.

import { test, expect } from '@playwright/test';
import { presizeAllocator } from '../src/delivery/alloc-presize';
import { createGpuHeadroom } from '../src/delivery/gpu-headroom';

function fakeApp(o: { budget: number; capacity: number; used: number; finestPerNode?: number[] }) {
  const invalidations: unknown[] = [];
  const allocator = {
    capacity: o.capacity,
    _usedSize: o.used,
    grow(c: number) { if (c > this.capacity) this.capacity = c; },
  };
  const projectorAllocs: number[] = [];
  const projector = {
    _allocatedCacheCount: 0,
    _ensureCapacity(n: number) { if (n > this._allocatedCacheCount) { this._allocatedCacheCount = n; projectorAllocs.push(n); } },
  };
  const scratch = {
    _allocatedCompacted: 0,
    ensureCompactedSplatIds(n: number) { if (n > this._allocatedCompacted) this._allocatedCompacted = n; return null; },
  };
  const world = {
    _allocator: allocator,
    invalidate: (x: unknown) => invalidations.push(x),
    _octreeInstances: new Map([[1, { octree: { nodes: (o.finestPerNode ?? []).map((c) => ({ lods: [{ count: c }, { count: 1 }] })) } }]]),
  };
  const manager = { world, renderer: { projector, intervalCompaction: { _scratch: scratch } } };
  const app = {
    scene: { gsplat: { splatBudget: o.budget } },
    renderer: { gsplatDirector: { camerasMap: new Map([[1, { layersMap: new Map([[1, { gsplatManager: manager }]]) }]]) } },
  };
  return { app, allocator, projector, scratch, invalidations, projectorAllocs };
}

test.describe('allocator presize', () => {
  test('grows to budget x 1.15 early, and asks the world to rebuild', () => {
    const f = fakeApp({ budget: 24e6, capacity: 13.8e6, used: 1e6 });
    expect(presizeAllocator(f.app)).toBe('grown');
    expect(f.allocator.capacity).toBe(Math.ceil(24e6 * 1.15));
    expect(f.invalidations).toEqual([{ worldState: true, workBuffer: true }]);
    expect(presizeAllocator(f.app)).toBe('fits');
  });

  test('late (much already resident): left to the engine', () => {
    const f = fakeApp({ budget: 24e6, capacity: 13.8e6, used: 12e6 });
    expect(presizeAllocator(f.app)).toBe('late');
    expect(f.allocator.capacity).toBe(13.8e6);
    expect(f.invalidations).toEqual([]);
  });

  test('no engine internals: unavailable', () => {
    expect(presizeAllocator({ scene: { gsplat: { splatBudget: 1e6 } } })).toBe('unavailable');
  });
});

test.describe('GPU headroom', () => {
  test('grows by the factor, capped at the allocator, never below the ask', () => {
    const f = fakeApp({ budget: 24e6, capacity: 10e6, used: 0 });
    const h = createGpuHeadroom(f.app, { factor: 1.5 });
    h.frame();
    f.projector._ensureCapacity(2e6);
    expect(f.projector._allocatedCacheCount).toBe(3e6);
    f.projector._ensureCapacity(2.9e6);
    expect(f.projectorAllocs).toEqual([3e6]);
    f.projector._ensureCapacity(8e6);
    expect(f.projector._allocatedCacheCount).toBe(10e6);
    f.projector._ensureCapacity(11e6);
    expect(f.projector._allocatedCacheCount).toBe(11e6);
    f.scratch.ensureCompactedSplatIds(4e6);
    expect(f.scratch._allocatedCompacted).toBe(6e6);
  });

  test('under the cover: sized once to min(budget, finest total)', () => {
    let cover = true;
    const f = fakeApp({ budget: 24e6, capacity: 27.6e6, used: 0, finestPerNode: [1e6, 1.5e6, 0.8e6] });
    const h = createGpuHeadroom(f.app, { coverUp: () => cover });
    h.frame();
    expect(f.projector._allocatedCacheCount).toBe(3.3e6);
    expect(f.scratch._allocatedCompacted).toBe(3.3e6);
    h.frame();
    expect(h.stats().presized).toBe(1);
    cover = false;
    f.projector._ensureCapacity(3e6);
    expect(f.projectorAllocs).toEqual([3.3e6]);
  });

  test('no director: nothing happens', () => {
    const h = createGpuHeadroom({});
    h.frame();
    expect(h.stats()).toEqual({ grows: 0, wrapped: 0, presized: 0 });
  });
});

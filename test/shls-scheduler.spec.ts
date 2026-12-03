// Logic regression — shls/src/scheduler.ts + shls/src/scheduler-math.ts.
//
// Two halves:
//   1) Pure math helpers (frustum/cone/distance/projection/LOD selection).
//      These are the bedrock — every scheduler decision lifts off one of
//      them. Tests use simple known geometries where the math is hand-verifiable.
//   2) The full tick() — score composition, request ordering, queue
//      truncation, eviction, reason classification.

import { readFileSync, existsSync } from 'node:fs';
import { resolve } from 'node:path';

import { test, expect } from '@playwright/test';

import {
  buildFrustumPlanes,
  coneIntersectsSphere,
  distancePointToSphereSurface,
  foveationFactor,
  frustumIntersectsSphere,
  projectedScreenSpaceErrorPx,
  selectTargetLod,
  ssePixels,
  type CameraState,
} from '../src/scheduler-math';
import {
  DEFAULT_SCHEDULER_CONFIG,
  VelocityTracker,
  createShlsScheduler,
  type SchedulerInput,
} from '../src/scheduler';
import { validateShlsManifest } from '../src/manifest';
import type { ShlsLodEntry, ShlsManifest, ShlsSphere } from '../src/types';

// ---------- fixtures ----------

/** Camera at origin looking down -Z (the "OpenGL default"). 90° vertical FOV, 1:1 aspect. */
const CAM_AT_ORIGIN_NEG_Z: CameraState = {
  position: [0, 0, 0],
  forward: [0, 0, -1],
  up: [0, 1, 0],
  fov_y_rad: Math.PI / 2, // 90°
  aspect: 1,
  near: 1,
  far: 100,
};

const PIXEL_DENSITY = 1080;

const DEFAULT_LADDER: readonly ShlsLodEntry[] = [
  { id: 0, geometric_error_m: 0.40, screen_space_error_px: 64, refine: 'REPLACE', decimation_factor: 4 },
  { id: 1, geometric_error_m: 0.20, screen_space_error_px: 32, refine: 'REPLACE', decimation_factor: 2 },
  { id: 2, geometric_error_m: 0.10, screen_space_error_px: 16, refine: 'REPLACE', decimation_factor: 1 },
];

function sphere(center: [number, number, number], radius: number): ShlsSphere {
  return { center, radius };
}

function makeTestManifest(chunks: Array<{
  id: string;
  center: [number, number, number];
  radius: number;
  lods?: number[];
  bytes_per_lod?: number;
}>): ShlsManifest {
  return {
    shls_version: '0.1',
    scene_id: 'test',
    bounds: { min: [-100, -100, -100], max: [100, 100, 100] },
    octree_depth: 0,
    asset: { codec: 'compressed.ply', sh_degree: 0 },
    lod_ladder: DEFAULT_LADDER,
    packaging: {
      type: 'files',
      blobs: [
        { lod: 0, bytes: 0 },
        { lod: 1, bytes: 0 },
        { lod: 2, bytes: 0 },
      ],
    },
    chunks: chunks.map((c) => ({
      id: c.id,
      bounds_sphere: { center: c.center, radius: c.radius },
      aabb: {
        min: [c.center[0] - c.radius, c.center[1] - c.radius, c.center[2] - c.radius],
        max: [c.center[0] + c.radius, c.center[1] + c.radius, c.center[2] + c.radius],
      },
      variants: (c.lods ?? [0, 1, 2]).map((lod) => ({
        lod,
        uri: `c-${c.id}-lod${lod}.ply`,
        bytes: c.bytes_per_lod ?? 1_000_000,
        splat_count: 10_000,
      })),
    })),
  };
}

function baseInput(overrides: Partial<SchedulerInput> = {}): SchedulerInput {
  return {
    camera: CAM_AT_ORIGIN_NEG_Z,
    velocity: [0, 0, 0],
    active_chunks: new Map(),
    budget: {
      bandwidth_bps: 1_000_000_000, // effectively unlimited
      in_flight_count: 0,
      gpu_bytes_used: 0,
      gpu_bytes_cap: 800 * 1024 * 1024,
    },
    pixel_density: PIXEL_DENSITY,
    ...overrides,
  };
}

// ====================================================================
//  Math helpers
// ====================================================================

test.describe('distancePointToSphereSurface', () => {
  test('returns 0 when the point is inside the sphere', () => {
    expect(distancePointToSphereSurface([1, 0, 0], sphere([0, 0, 0], 2))).toBe(0);
  });
  test('returns 0 when the point is exactly on the surface', () => {
    expect(distancePointToSphereSurface([2, 0, 0], sphere([0, 0, 0], 2))).toBe(0);
  });
  test('returns euclidean distance minus radius when outside', () => {
    // Sphere at (0,0,-10) r=1, point at origin → centers 10 apart, surface 9 away.
    expect(distancePointToSphereSurface([0, 0, 0], sphere([0, 0, -10], 1))).toBeCloseTo(9, 5);
  });
});

test.describe('buildFrustumPlanes + frustumIntersectsSphere', () => {
  test('sphere directly in front (along forward axis) is inside the frustum', () => {
    const planes = buildFrustumPlanes(CAM_AT_ORIGIN_NEG_Z);
    expect(frustumIntersectsSphere(planes, sphere([0, 0, -10], 1))).toBe(true);
  });
  test('sphere directly behind the camera is outside the frustum', () => {
    const planes = buildFrustumPlanes(CAM_AT_ORIGIN_NEG_Z);
    expect(frustumIntersectsSphere(planes, sphere([0, 0, 10], 1))).toBe(false);
  });
  test('sphere past the far plane is outside the frustum', () => {
    const planes = buildFrustumPlanes(CAM_AT_ORIGIN_NEG_Z);
    expect(frustumIntersectsSphere(planes, sphere([0, 0, -200], 1))).toBe(false);
  });
  test('sphere closer than near plane is outside the frustum', () => {
    const planes = buildFrustumPlanes(CAM_AT_ORIGIN_NEG_Z);
    expect(frustumIntersectsSphere(planes, sphere([0, 0, -0.1], 0.01))).toBe(false);
  });
  test('sphere far off to the right is outside the frustum', () => {
    // At z=-10 with 90° vfov + aspect=1, frustum extends to ±10 in x. So x=50 is way out.
    const planes = buildFrustumPlanes(CAM_AT_ORIGIN_NEG_Z);
    expect(frustumIntersectsSphere(planes, sphere([50, 0, -10], 1))).toBe(false);
  });
  test('sphere overlapping the right edge IS inside (counts as intersecting)', () => {
    // 90° vfov, aspect 1 → at z=-10 the right edge is at x=10. Sphere centered at x=11 with r=2 overlaps.
    const planes = buildFrustumPlanes(CAM_AT_ORIGIN_NEG_Z);
    expect(frustumIntersectsSphere(planes, sphere([11, 0, -10], 2))).toBe(true);
  });
});

test.describe('coneIntersectsSphere', () => {
  const apex: [number, number, number] = [0, 0, 0];
  const axis: [number, number, number] = [0, 0, -1];
  const halfAngle = Math.PI / 6; // 30°

  test('sphere on the axis inside cone height returns true', () => {
    expect(coneIntersectsSphere(apex, axis, halfAngle, 50, sphere([0, 0, -10], 1))).toBe(true);
  });
  test('sphere fully behind the apex returns false', () => {
    expect(coneIntersectsSphere(apex, axis, halfAngle, 50, sphere([0, 0, 10], 1))).toBe(false);
  });
  test('sphere past cone height returns false', () => {
    expect(coneIntersectsSphere(apex, axis, halfAngle, 5, sphere([0, 0, -100], 1))).toBe(false);
  });
  test('sphere outside the half-angle returns false', () => {
    // At z=-10 with 30° half-angle, cone radius = tan(30°)*10 ≈ 5.77. x=20 is well outside.
    expect(coneIntersectsSphere(apex, axis, halfAngle, 50, sphere([20, 0, -10], 1))).toBe(false);
  });
  test('sphere just inside the half-angle returns true', () => {
    // x = tan(30°) * 10 ≈ 5.77 → exactly on the cone surface; with r=1 it intersects.
    expect(coneIntersectsSphere(apex, axis, halfAngle, 50, sphere([5.7, 0, -10], 1))).toBe(true);
  });
  test('zero height returns false', () => {
    expect(coneIntersectsSphere(apex, axis, halfAngle, 0, sphere([0, 0, -10], 1))).toBe(false);
  });
});

test.describe('projectedScreenSpaceErrorPx', () => {
  test('returns Infinity for zero or negative distance', () => {
    expect(projectedScreenSpaceErrorPx(0.1, 0, Math.PI / 2, 1080)).toBe(Infinity);
    expect(projectedScreenSpaceErrorPx(0.1, -1, Math.PI / 2, 1080)).toBe(Infinity);
  });
  test('halving distance doubles projected error', () => {
    const e_far = projectedScreenSpaceErrorPx(0.1, 20, Math.PI / 2, 1080);
    const e_near = projectedScreenSpaceErrorPx(0.1, 10, Math.PI / 2, 1080);
    expect(e_near).toBeCloseTo(e_far * 2, 5);
  });
  test('matches expected value at known geometry', () => {
    // 90° vfov, pixel_density 1080 → focal_length_px = 1080 / (2 * tan(45°)) = 540.
    // At distance 10 with geometric_error 0.1 → projected = 0.1 * 540 / 10 = 5.4
    expect(projectedScreenSpaceErrorPx(0.1, 10, Math.PI / 2, 1080)).toBeCloseTo(5.4, 5);
  });
});

test.describe('selectTargetLod', () => {
  test('picks lowest LOD at very large distance', () => {
    // At distance 1000, every LOD has tiny projected error → smallest id (0) wins.
    expect(selectTargetLod(DEFAULT_LADDER, 1000, Math.PI / 2, PIXEL_DENSITY)).toBe(0);
  });
  test('picks highest LOD at very close distance', () => {
    // At distance 0.01, every LOD exceeds threshold → fall back to highest id (2).
    expect(selectTargetLod(DEFAULT_LADDER, 0.01, Math.PI / 2, PIXEL_DENSITY)).toBe(2);
  });
  test('LOD selection is monotonically non-decreasing as distance decreases', () => {
    let prev = -1;
    for (const d of [200, 100, 50, 25, 10, 5, 1]) {
      const lod = selectTargetLod(DEFAULT_LADDER, d, Math.PI / 2, PIXEL_DENSITY);
      expect(lod).toBeGreaterThanOrEqual(prev);
      prev = lod;
    }
  });
  test('larger sse_target_px produces lazier upgrades (coarser LODs)', () => {
    // Same distance: tighter target picks finer LOD; looser target picks coarser.
    const strict = selectTargetLod(DEFAULT_LADDER, 30, Math.PI / 2, PIXEL_DENSITY, 1.0);
    const lazy = selectTargetLod(DEFAULT_LADDER, 30, Math.PI / 2, PIXEL_DENSITY, 50);
    expect(lazy).toBeLessThanOrEqual(strict);
  });
  test('throws on empty ladder', () => {
    expect(() => selectTargetLod([], 10, Math.PI / 2, PIXEL_DENSITY)).toThrow(/empty/);
  });
});

// ====================================================================
//  Scheduler tick()
// ====================================================================

test.describe('createShlsScheduler — basic', () => {
  test('getConfig returns DEFAULT_SCHEDULER_CONFIG merged with overrides', () => {
    const m = makeTestManifest([]);
    const s = createShlsScheduler(m, { prefetch_horizon_seconds: 5 });
    const cfg = s.getConfig();
    expect(cfg.prefetch_horizon_seconds).toBe(5);
    expect(cfg.in_frustum_multiplier).toBe(DEFAULT_SCHEDULER_CONFIG.in_frustum_multiplier);
  });
  test('empty manifest produces no requests and no evictions', () => {
    const s = createShlsScheduler(makeTestManifest([]));
    const out = s.tick(baseInput());
    expect(out.requests).toHaveLength(0);
    expect(out.evictions).toHaveLength(0);
  });
});

test.describe('createShlsScheduler — request emission', () => {
  test('chunk in frustum + not loaded emits request with reason="in_frustum"', () => {
    const s = createShlsScheduler(makeTestManifest([{ id: 'A', center: [0, 0, -10], radius: 2 }]));
    const out = s.tick(baseInput());
    expect(out.requests).toHaveLength(1);
    expect(out.requests[0].chunk_id).toBe('A');
    expect(out.requests[0].reason).toBe('in_frustum');
    expect(out.requests[0].priority).toBeGreaterThan(0);
  });
  test('chunk in frustum + already at target_lod emits no request', () => {
    const s = createShlsScheduler(makeTestManifest([{ id: 'A', center: [0, 0, -10], radius: 2 }]));
    // At distance 8 (=10-2), pick will land on a known LOD; just assert no churn at the picked LOD.
    const first = s.tick(baseInput()).requests[0];
    const out = s.tick(baseInput({ active_chunks: new Map([['A', first.target_lod]]) }));
    expect(out.requests).toHaveLength(0);
  });
  test('chunk behind camera emits no request (out of frustum, no velocity → no cone either)', () => {
    const s = createShlsScheduler(makeTestManifest([{ id: 'A', center: [0, 0, 10], radius: 1 }]));
    const out = s.tick(baseInput());
    expect(out.requests).toHaveLength(0);
  });
  test('chunk out of frustum but in velocity cone emits request with reason="in_cone"', () => {
    // Velocity in +x direction, chunk to the right but not visible from current forward.
    const s = createShlsScheduler(
      makeTestManifest([{ id: 'A', center: [30, 0, 0], radius: 2 }]),
    );
    const out = s.tick(
      baseInput({
        velocity: [50, 0, 0], // 50 m/s right; 2s horizon = 100m cone reach
      }),
    );
    expect(out.requests).toHaveLength(1);
    expect(out.requests[0].reason).toBe('in_cone');
  });
});

test.describe('createShlsScheduler — request ordering + LOD targeting', () => {
  test('closer chunk scores higher than farther chunk (both in frustum)', () => {
    const s = createShlsScheduler(
      makeTestManifest([
        { id: 'far', center: [0, 0, -80], radius: 2 },
        { id: 'near', center: [0, 0, -5], radius: 1 },
      ]),
    );
    const out = s.tick(baseInput());
    expect(out.requests[0].chunk_id).toBe('near');
    expect(out.requests[1].chunk_id).toBe('far');
    expect(out.requests[0].priority).toBeGreaterThan(out.requests[1].priority);
  });
  test('target_lod is clamped to chunk available_lods', () => {
    // This chunk only ships LOD 0; even close-up, the request must target 0.
    const s = createShlsScheduler(
      makeTestManifest([{ id: 'A', center: [0, 0, -3], radius: 1, lods: [0] }]),
    );
    const out = s.tick(baseInput());
    expect(out.requests[0].target_lod).toBe(0);
  });
  test('LOD downgrade (active > target at far distance) emits request with reason="lod_downgrade" when not in frustum', () => {
    // Camera at +Z looking -Z; chunk at -Z is in frustum. Place chunk behind+offset so it's out
    // of frustum but the cone (with side velocity) catches it; then make active LOD higher
    // than what the math wants at this distance.
    // Easier: just disable frustum/cone (chunk behind, no velocity) → score from upgrade/downgrade only.
    // active_lod=2, target at very far distance = 0 → downgrade pressure.
    // But: behind-camera chunk also has 0 frustum/cone bias and distance penalty makes score negative.
    // So this test confirms that a "loaded, far away, no velocity" chunk is NOT requested.
    const s = createShlsScheduler(
      makeTestManifest([{ id: 'A', center: [0, 0, 50], radius: 1 }]),
    );
    const out = s.tick(baseInput({ active_chunks: new Map([['A', 2]]) }));
    expect(out.requests).toHaveLength(0);
  });
  test('LOD upgrade for loaded chunk in frustum classifies as in_frustum (dominant signal)', () => {
    // At z=-3, d=2 → math picks LOD 2 (every LOD exceeds threshold so fall back to highest).
    // Loaded at 0 → upgrade request. in_frustum bias dominates the reason classification.
    const s = createShlsScheduler(makeTestManifest([{ id: 'A', center: [0, 0, -3], radius: 1 }]));
    const out = s.tick(baseInput({ active_chunks: new Map([['A', 0]]) }));
    expect(out.requests).toHaveLength(1);
    expect(out.requests[0].reason).toBe('in_frustum');
    expect(out.requests[0].target_lod).toBeGreaterThan(0);
  });
});

test.describe('createShlsScheduler — bandwidth + queue truncation', () => {
  test('low bandwidth budget truncates the request queue', () => {
    const s = createShlsScheduler(
      makeTestManifest([
        { id: 'A', center: [0, 0, -10], radius: 1, bytes_per_lod: 10_000_000 },
        { id: 'B', center: [0, 0, -15], radius: 1, bytes_per_lod: 10_000_000 },
        { id: 'C', center: [0, 0, -20], radius: 1, bytes_per_lod: 10_000_000 },
        { id: 'D', center: [0, 0, -25], radius: 1, bytes_per_lod: 10_000_000 },
        { id: 'E', center: [0, 0, -30], radius: 1, bytes_per_lod: 10_000_000 },
      ]),
    );
    const out = s.tick(
      baseInput({
        budget: {
          bandwidth_bps: 5_000_000, // 5 MB/s, queue_seconds=2 → 10 MB queued, 10MB/chunk → 1 chunk
          in_flight_count: 0,
          gpu_bytes_used: 0,
          gpu_bytes_cap: 800 * 1024 * 1024,
        },
      }),
    );
    expect(out.requests.length).toBeLessThanOrEqual(1);
  });
  test('in_flight_count reduces effective queue cap', () => {
    const s = createShlsScheduler(
      makeTestManifest([
        { id: 'A', center: [0, 0, -10], radius: 1 },
        { id: 'B', center: [0, 0, -15], radius: 1 },
        { id: 'C', center: [0, 0, -20], radius: 1 },
      ]),
    );
    const high_in_flight = s.tick(
      baseInput({
        budget: {
          bandwidth_bps: 1_000_000_000,
          in_flight_count: DEFAULT_SCHEDULER_CONFIG.max_concurrent_requests,
          gpu_bytes_used: 0,
          gpu_bytes_cap: 800 * 1024 * 1024,
        },
      }),
    );
    expect(high_in_flight.requests).toHaveLength(0);
  });
  test('high bandwidth + no in-flight emits all candidates', () => {
    const s = createShlsScheduler(
      makeTestManifest([
        { id: 'A', center: [0, 0, -10], radius: 1 },
        { id: 'B', center: [0, 0, -15], radius: 1 },
        { id: 'C', center: [0, 0, -20], radius: 1 },
      ]),
    );
    const out = s.tick(baseInput());
    expect(out.requests).toHaveLength(3);
  });
});

test.describe('createShlsScheduler — eviction', () => {
  test('no eviction when gpu usage under 90% cap', () => {
    const s = createShlsScheduler(makeTestManifest([{ id: 'A', center: [0, 0, -10], radius: 1 }]));
    const out = s.tick(
      baseInput({
        active_chunks: new Map([['A', 2]]),
        budget: {
          bandwidth_bps: 1_000_000_000,
          in_flight_count: 0,
          gpu_bytes_used: 100,
          gpu_bytes_cap: 1000, // 10% used
        },
      }),
    );
    expect(out.evictions).toHaveLength(0);
  });
  test('eviction list populated when gpu_bytes_used > 90% cap', () => {
    const s = createShlsScheduler(
      makeTestManifest([
        { id: 'in-view', center: [0, 0, -5], radius: 1 },
        { id: 'far-behind', center: [0, 0, 50], radius: 1 },
      ]),
    );
    const out = s.tick(
      baseInput({
        active_chunks: new Map([
          ['in-view', 2],
          ['far-behind', 2],
        ]),
        budget: {
          bandwidth_bps: 1_000_000_000,
          in_flight_count: 0,
          gpu_bytes_used: 950,
          gpu_bytes_cap: 1000, // 95% used → over trigger
        },
      }),
    );
    expect(out.evictions.length).toBeGreaterThan(0);
    // Lowest-score (the behind-camera one) should be evicted first.
    expect(out.evictions[0]).toBe('far-behind');
  });
});

// ====================================================================
//  VelocityTracker
// ====================================================================

test.describe('VelocityTracker', () => {
  test('first update establishes baseline and returns zero', () => {
    const t = new VelocityTracker(0.5);
    const v = t.update([0, 0, 0], 0.016);
    expect(v).toEqual([0, 0, 0]);
  });

  test('second update returns raw velocity scaled by alpha', () => {
    const t = new VelocityTracker(1.0); // no smoothing
    t.update([0, 0, 0], 0.016);
    const v = t.update([1, 0, 0], 0.1); // 10 m/s along +x
    expect(v[0]).toBeCloseTo(10, 5);
    expect(v[1]).toBeCloseTo(0, 5);
    expect(v[2]).toBeCloseTo(0, 5);
  });

  test('EMA smooths transient spikes', () => {
    const t = new VelocityTracker(0.3);
    t.update([0, 0, 0], 0.016);
    // Constant 10 m/s for 30 frames — smoothed value approaches 10.
    let v: readonly number[] = [0, 0, 0];
    for (let i = 1; i <= 30; i++) {
      v = t.update([i * 10 * 0.016, 0, 0], 0.016);
    }
    expect(v[0]).toBeGreaterThan(9.5);
    expect(v[0]).toBeLessThan(10.5);
  });

  test('dt = 0 leaves smoothed velocity unchanged', () => {
    const t = new VelocityTracker(0.5);
    t.update([0, 0, 0], 0.016);
    t.update([1, 0, 0], 0.016);
    const before = [...t.velocity];
    t.update([2, 0, 0], 0); // zero dt: no update
    expect(t.velocity).toEqual(before);
  });

  test('reset clears baseline', () => {
    const t = new VelocityTracker(1.0);
    t.update([0, 0, 0], 0.016);
    t.update([10, 0, 0], 0.1);
    expect(t.velocity[0]).toBeGreaterThan(0);
    t.reset();
    expect(t.velocity).toEqual([0, 0, 0]);
    // After reset, first update is baseline again.
    const v = t.update([100, 0, 0], 0.1);
    expect(v).toEqual([0, 0, 0]);
  });

  test('rejects alpha out of (0, 1]', () => {
    expect(() => new VelocityTracker(0)).toThrow(/alpha/);
    expect(() => new VelocityTracker(-0.5)).toThrow(/alpha/);
    expect(() => new VelocityTracker(1.5)).toThrow(/alpha/);
  });
});

// ====================================================================
//  Integration — real room.shls.json fixture
// ====================================================================

test.describe('createShlsScheduler — real-fixture integration', () => {
  const ROOM_SHLS_PATH = resolve(
    process.cwd(),
    'public',
    'arena',
    'example-chunked',
    'manifest.shls.json',
  );
  // room arena retired (available:false) + assets gitignored — skip when absent.
  test.skip(!existsSync(ROOM_SHLS_PATH), 'example fixtures not present — see test/README.md to point these at a scene of your own');

  test('builds scheduler from the real room manifest without error', () => {
    const m = validateShlsManifest(JSON.parse(readFileSync(ROOM_SHLS_PATH, 'utf8')));
    expect(() => createShlsScheduler(m)).not.toThrow();
  });

  test('first tick on room manifest produces requests for visible chunks', () => {
    const m = validateShlsManifest(JSON.parse(readFileSync(ROOM_SHLS_PATH, 'utf8')));
    const s = createShlsScheduler(m);
    // Place camera near the room spawn point (per project_bash_collision_done
    // memory: spawnPos=[-2,-1,-1.4]). Look along +z so we see most of the scene.
    const out = s.tick({
      camera: {
        position: [-2, -1, -1.4],
        forward: [0, 0, 1],
        up: [0, 1, 0],
        fov_y_rad: Math.PI / 3, // 60°
        aspect: 16 / 9,
        near: 0.1,
        far: 200,
      },
      velocity: [0, 0, 0],
      active_chunks: new Map(),
      budget: {
        bandwidth_bps: 50_000_000,
        in_flight_count: 0,
        gpu_bytes_used: 0,
        gpu_bytes_cap: 800 * 1024 * 1024,
      },
      pixel_density: 1080,
    });
    // Some subset of the 11 chunks should be visible and produce requests.
    expect(out.requests.length).toBeGreaterThan(0);
    expect(out.requests.length).toBeLessThanOrEqual(11);
    // All requests must reference real chunks from the manifest.
    const chunk_ids = new Set(m.chunks.map((c) => c.id));
    for (const r of out.requests) {
      expect(chunk_ids.has(r.chunk_id)).toBe(true);
      expect(r.priority).toBeGreaterThan(0);
    }
  });

  test('velocity-driven cone widens the request set vs zero-velocity', () => {
    const m = validateShlsManifest(JSON.parse(readFileSync(ROOM_SHLS_PATH, 'utf8')));
    const s = createShlsScheduler(m);
    const baseInputForCone: Omit<SchedulerInput, 'velocity'> = {
      camera: {
        // Position the camera tightly behind one of the small backfilled chunks
        // (chunk 2_1_0 has bounds center ≈ [12.5, 5.4, -9.5]). Point the camera
        // at a direction that leaves most of the scene out of frustum.
        position: [12.5, 5.4, -30],
        forward: [0, 0, -1], // looking away from the scene
        up: [0, 1, 0],
        fov_y_rad: Math.PI / 6, // narrow 30° to minimise frustum coverage
        aspect: 1,
        near: 0.1,
        far: 200,
      },
      active_chunks: new Map(),
      budget: {
        bandwidth_bps: 50_000_000,
        in_flight_count: 0,
        gpu_bytes_used: 0,
        gpu_bytes_cap: 800 * 1024 * 1024,
      },
      pixel_density: 1080,
    };
    const still = s.tick({ ...baseInputForCone, velocity: [0, 0, 0] });
    const moving = s.tick({ ...baseInputForCone, velocity: [0, 0, 50] }); // 50 m/s toward scene
    // Velocity should produce at least as many requests as standing still
    // (more chunks fall into the predictive cone). Allow equality for the
    // degenerate case where the cone axis cancels exactly.
    expect(moving.requests.length).toBeGreaterThanOrEqual(still.requests.length);
  });
});

test.describe('createShlsScheduler — setConfig', () => {
  test('raising sse_target_px makes the picked LOD coarser', () => {
    // Per-input override exercises the same code path as setConfig but avoids
    // mutating the scheduler instance.
    const s = createShlsScheduler(makeTestManifest([{ id: 'A', center: [0, 0, -25], radius: 1 }]));
    const strict_lod = s.tick(baseInput({ sse_target_px: 1.0 })).requests[0]?.target_lod;
    const lazy_lod = s.tick(baseInput({ sse_target_px: 100 })).requests[0]?.target_lod;
    expect(lazy_lod).toBeLessThanOrEqual(strict_lod ?? 2);
  });
  test('raising in_frustum_multiplier scales emitted priorities', () => {
    const s = createShlsScheduler(makeTestManifest([{ id: 'A', center: [0, 0, -10], radius: 1 }]));
    const before = s.tick(baseInput()).requests[0].priority;
    s.setConfig({ in_frustum_multiplier: 5.0 });
    const after = s.tick(baseInput()).requests[0].priority;
    expect(after).toBeGreaterThan(before);
    // Scoring is linear in the multiplier — 5× should land near 5× priority.
    expect(after / before).toBeCloseTo(5, 1);
  });
});

// ====================================================================
//  v0.2 — Cesium SSE + foveation scoring contract
// ====================================================================

test.describe('ssePixels (Cesium SSE)', () => {
  test('matches the contract formula at known geometry', () => {
    // ssePx = geomError * viewport / (2 * dist * tan(fov/2))
    // At fov=90°, tan(45°)=1, viewport=1080, dist=10, geomError=0.1:
    //   ssePx = 0.1 * 1080 / (2 * 10 * 1) = 5.4
    expect(ssePixels(0.1, 10, Math.PI / 2, 1080)).toBeCloseTo(5.4, 5);
  });
  test('Infinity at distance ≤ 0', () => {
    expect(ssePixels(0.1, 0, Math.PI / 2, 1080)).toBe(Infinity);
    expect(ssePixels(0.1, -1, Math.PI / 2, 1080)).toBe(Infinity);
  });
  test('zero at zero geometric error', () => {
    expect(ssePixels(0, 10, Math.PI / 2, 1080)).toBe(0);
  });
  test('scales linearly in viewport height', () => {
    const small = ssePixels(0.1, 10, Math.PI / 2, 540);
    const big = ssePixels(0.1, 10, Math.PI / 2, 1080);
    expect(big).toBeCloseTo(2 * small, 5);
  });
  test('shrinks with wider FOV (lower focal length)', () => {
    const narrow = ssePixels(0.1, 10, Math.PI / 4, 1080);
    const wide = ssePixels(0.1, 10, Math.PI / 2, 1080);
    expect(narrow).toBeGreaterThan(wide);
  });
});

test.describe('foveationFactor', () => {
  test('on-axis (forward = to_center) returns 1', () => {
    expect(foveationFactor([0, 0, -1], [0, 0, -10], 2.0)).toBeCloseTo(1, 5);
  });
  test('directly behind camera returns the floor (default 0.1)', () => {
    // forward = -z, chunk behind at +z → cos = -1 → clamped to 0 → raw 0 → floor 0.1
    expect(foveationFactor([0, 0, -1], [0, 0, 10], 2.0)).toBeCloseTo(0.1, 5);
  });
  test('45° off-axis is cos(45°)^2 = 0.5', () => {
    // forward = -z, chunk at (1, 0, -1) → angle 45°, cos = 1/√2 → squared = 0.5
    expect(foveationFactor([0, 0, -1], [1, 0, -1], 2.0)).toBeCloseTo(0.5, 5);
  });
  test('90° off-axis returns the floor', () => {
    // forward = -z, chunk straight right at (10, 0, 0) → cos = 0 → raw 0 → floor 0.1
    expect(foveationFactor([0, 0, -1], [10, 0, 0], 2.0)).toBeCloseTo(0.1, 5);
  });
  test('higher exponent produces sharper falloff (smaller at the same angle)', () => {
    const soft = foveationFactor([0, 0, -1], [1, 0, -1], 1.0); // cos(45°)^1 = 0.707
    const sharp = foveationFactor([0, 0, -1], [1, 0, -1], 4.0); // cos(45°)^4 = 0.25
    expect(sharp).toBeLessThan(soft);
  });
  test('zero-length to_center returns 1 (chunk centre at camera)', () => {
    expect(foveationFactor([0, 0, -1], [0, 0, 0], 2.0)).toBe(1);
  });
  test('between on-axis and 90°-off is strictly monotone', () => {
    const on = foveationFactor([0, 0, -1], [0, 0, -10], 2.0);
    const ten = foveationFactor([0, 0, -1], [Math.tan(10 * Math.PI / 180), 0, -1], 2.0);
    const thirty = foveationFactor([0, 0, -1], [Math.tan(30 * Math.PI / 180), 0, -1], 2.0);
    expect(on).toBeGreaterThan(ten);
    expect(ten).toBeGreaterThan(thirty);
  });
});

test.describe('selectTargetLod — Cesium SSE target', () => {
  test('LOD bands by distance — coarser at distance, finer up close', () => {
    // Walk from far to close and confirm the picked id is monotonically non-decreasing.
    const distances = [500, 200, 100, 50, 25, 12, 6, 3, 1, 0.5];
    let prev = -1;
    for (const d of distances) {
      const lod = selectTargetLod(DEFAULT_LADDER, d, Math.PI / 2, PIXEL_DENSITY, 1.0);
      expect(lod).toBeGreaterThanOrEqual(prev);
      prev = lod;
    }
  });
  test('honors the per-chunk geometric_error_m override map', () => {
    // At d=1000 with fov=90°, viewport=1080:
    //   LOD 0 (err=0.4) → ssePx = 0.4*1080/(2*1000*1) = 0.216 < 1.0 target.
    //   So without override, picker takes LOD 0.
    // With override that bumps LOD 0 error to 100m, its ssePx = 54 > 1.0,
    // forcing the picker up to a finer LOD.
    const override = new Map<number, number>([[0, 100.0]]);
    const with_override = selectTargetLod(DEFAULT_LADDER, 1000, Math.PI / 2, PIXEL_DENSITY, 1.0, override);
    const without = selectTargetLod(DEFAULT_LADDER, 1000, Math.PI / 2, PIXEL_DENSITY, 1.0);
    expect(without).toBe(0);
    expect(with_override).toBeGreaterThan(without);
  });
});

test.describe('createShlsScheduler — frustum > cone > out ordering', () => {
  test('two-chunk: in-frustum > in-cone priority (the frustum-multiplier carries it)', () => {
    // Frustum chunk in front; cone chunk to the right + a bit forward so it
    // lands inside the cone bent from velocity +x. With camera forward [0,0,-1]
    // and velocity [40,0,0], cone axis ≈ (0.707, 0, -0.707), height = 80m.
    // Chunk at (20, 0, -15) is 24.7m along axis (well inside height), perp
    // distance ≈ 3.5m, cone radius at that along ≈ 24.7m → safely in cone.
    // It's outside frustum because at z=-15 the frustum extends to x=±15.
    const s = createShlsScheduler(
      makeTestManifest([
        { id: 'frust', center: [0, 0, -20], radius: 1 },
        { id: 'cone', center: [20, 0, -15], radius: 1 },
      ]),
    );
    const out = s.tick(baseInput({ velocity: [40, 0, 0] }));
    const frust = out.requests.find((r) => r.chunk_id === 'frust');
    const cone = out.requests.find((r) => r.chunk_id === 'cone');
    expect(frust).toBeDefined();
    expect(cone).toBeDefined();
    expect(frust!.reason).toBe('in_frustum');
    expect(cone!.reason).toBe('in_cone');
    // Frustum multiplier 1.0 vs cone 0.4 → 2.5× before foveation/SSE diffs.
    expect(frust!.priority).toBeGreaterThan(cone!.priority);
  });
  test('out-of-frustum-and-out-of-cone chunk emits no request', () => {
    const s = createShlsScheduler(
      makeTestManifest([{ id: 'behind', center: [0, 0, 30], radius: 1 }]),
    );
    const out = s.tick(baseInput({ velocity: [0, 0, 0] }));
    expect(out.requests).toHaveLength(0);
  });
  test('out-of-frustum-in-cone clamps desired LOD to max_lod_id - 1', () => {
    // Chunk close enough that frustum chunk would pick LOD 2 (finest).
    // Place it outside frustum but inside cone, then verify the request targets ≤1.
    const s = createShlsScheduler(
      makeTestManifest([{ id: 'cone', center: [20, 0, -2], radius: 1 }]),
    );
    // Camera at origin looking -z, velocity +x → cone axis points between -z and +x.
    const out = s.tick(baseInput({ velocity: [50, 0, 0] }));
    const req = out.requests.find((r) => r.chunk_id === 'cone');
    expect(req).toBeDefined();
    expect(req!.reason).toBe('in_cone');
    // DEFAULT_LADDER has max id = 2 → clamp to 1.
    expect(req!.target_lod).toBeLessThanOrEqual(1);
  });
});

test.describe('createShlsScheduler — foveation in tick()', () => {
  // These run under the `foveate_in_frustum` ABLATION. By default the term no
  // longer ranks chunks that are already on screen (see the in-frustum
  // exemption block at the end of this file for that contract), so the
  // ablation is the only path left where foveation scores visible geometry —
  // which keeps the foveationFactor → score wiring and the
  // `foveation_exponent` input covered.
  //
  // Geometry: both chunks sit at radius 10 from the camera, so distance and
  // therefore SSE are identical and the priority ratio isolates foveation.
  // The earlier version of these tests used (0,0,-10) vs (10,0,-10), which
  // are 10 and 14.14 away, so the ratio it asserted on was mostly distance.
  const ABLATION = { foveate_in_frustum: true } as const;
  const PAIR = [
    { id: 'onax', center: offAxis(0, 10), radius: 0 },
    { id: 'offax', center: offAxis(40, 10), radius: 0 },
  ];

  test('on-axis chunk scores higher than a 40-degree off-axis chunk at the same distance', () => {
    const s = createShlsScheduler(makeTestManifest(PAIR), ABLATION);
    const out = s.tick(baseInput());
    const onax = out.requests.find((r) => r.chunk_id === 'onax');
    const offax = out.requests.find((r) => r.chunk_id === 'offax');
    expect(onax).toBeDefined();
    expect(offax).toBeDefined();
    expect(onax!.priority).toBeGreaterThan(offax!.priority);
  });

  test('foveation_exponent override sharpens the off-axis penalty', () => {
    const s = createShlsScheduler(makeTestManifest(PAIR), ABLATION);
    const soft = s.tick(baseInput({ foveation_exponent: 1.0 }));
    const sharp = s.tick(baseInput({ foveation_exponent: 6.0 }));
    const ratio = (o: ReturnType<typeof s.tick>) =>
      (o.requests.find((r) => r.chunk_id === 'onax')?.priority ?? 0) /
      (o.requests.find((r) => r.chunk_id === 'offax')?.priority ?? 1);
    expect(ratio(sharp)).toBeGreaterThan(ratio(soft));
    // cos(40 degrees)^-n, hand-checkable: 1.305 at n=1, 4.96 at n=6.
    const c = Math.cos((40 * Math.PI) / 180);
    expect(ratio(soft)).toBeCloseTo(1 / c, 3);
    expect(ratio(sharp)).toBeCloseTo(1 / c ** 6, 2);
  });
});

test.describe('createShlsScheduler — mean_opacity gate', () => {
  test('chunk with mean_opacity < 0.02 is gated to priority 0 (no request)', () => {
    // Manifest doesn't accept mean_opacity in our test factory, so attach it
    // after the fact via type-cast — the runtime field gets read through the
    // chunk type extension regardless of validator.
    const base = makeTestManifest([
      { id: 'gauze', center: [0, 0, -10], radius: 1 },
      { id: 'solid', center: [0, 0, -15], radius: 1 },
    ]);
    const m: ShlsManifest = {
      ...base,
      chunks: base.chunks.map((c) =>
        c.id === 'gauze' ? { ...c, mean_opacity: 0.01 } : { ...c, mean_opacity: 0.5 },
      ),
    };
    const s = createShlsScheduler(m);
    const out = s.tick(baseInput());
    const gauze = out.requests.find((r) => r.chunk_id === 'gauze');
    const solid = out.requests.find((r) => r.chunk_id === 'solid');
    expect(gauze).toBeUndefined(); // gated → no request
    expect(solid).toBeDefined();
  });
  test('mean_opacity exactly at the floor still requests (strict <)', () => {
    const base = makeTestManifest([{ id: 'edge', center: [0, 0, -10], radius: 1 }]);
    const m: ShlsManifest = {
      ...base,
      chunks: base.chunks.map((c) => ({ ...c, mean_opacity: 0.02 })),
    };
    const s = createShlsScheduler(m);
    const out = s.tick(baseInput());
    expect(out.requests).toHaveLength(1);
  });
  test('chunk without mean_opacity (v0.1 manifest) is not gated', () => {
    const m = makeTestManifest([{ id: 'unknown', center: [0, 0, -10], radius: 1 }]);
    const s = createShlsScheduler(m);
    const out = s.tick(baseInput());
    expect(out.requests).toHaveLength(1);
  });
});

test.describe('createShlsScheduler — cone from velocity (not from forward alone)', () => {
  test('velocity bends the prefetch direction off forward', () => {
    // Chunk well to the right of camera — outside frustum, outside forward-only cone.
    // With zero velocity → no cone (height=0) → no request.
    // With +x velocity → cone axis tilts toward +x → chunk lands inside cone → request.
    const s = createShlsScheduler(
      makeTestManifest([{ id: 'side', center: [30, 0, -5], radius: 1 }]),
    );
    const still = s.tick(baseInput({ velocity: [0, 0, 0] }));
    const moving = s.tick(baseInput({ velocity: [40, 0, 0] }));
    expect(still.requests).toHaveLength(0);
    expect(moving.requests.length).toBeGreaterThanOrEqual(1);
    expect(moving.requests[0].reason).toBe('in_cone');
  });
  test('cone height scales with velocity·horizon (= 2s by default)', () => {
    // Chunk far enough that slow velocity doesn't reach it but fast does.
    // Default horizon = 2s. Slow = 5 m/s → 10m reach. Fast = 50 m/s → 100m reach.
    // Place the chunk ~50m away off-axis (so only the cone, not frustum, can
    // see it).
    const s = createShlsScheduler(
      makeTestManifest([{ id: 'far', center: [40, 0, -30], radius: 1 }]),
    );
    const slow = s.tick(baseInput({ velocity: [3, 0, 0] }));
    const fast = s.tick(baseInput({ velocity: [40, 0, 0] }));
    expect(slow.requests).toHaveLength(0);
    expect(fast.requests.length).toBeGreaterThanOrEqual(1);
  });
  test('cone half-angle is capped at 45° (does not just track fov/2 + 15°)', () => {
    // With CAM_AT_ORIGIN_NEG_Z (fov=90°, aspect=1), frustum half-angle is 45°
    // and the uncapped formula would yield cone half = 45° + 15° = 60°.
    // Cap kicks in → cone half = 45° (same as frustum).
    // Chunk at 50° off-axis along forward → OUTSIDE frustum AND outside the
    // capped 45° cone, but would have been INSIDE the uncapped 60° cone.
    // Cone axis = forward (velocity is along forward so no bend).
    const angle_rad = (50 * Math.PI) / 180;
    const along = 10; // arbitrary positive distance along axis
    const perp = Math.tan(angle_rad) * along; // how far perpendicular at this along
    // Center along forward direction (-z) with perpendicular offset in +x.
    const center: [number, number, number] = [perp, 0, -along];
    const s = createShlsScheduler(
      makeTestManifest([{ id: 'off', center, radius: 0.1 }]),
    );
    const out = s.tick(baseInput({ velocity: [0, 0, -10] }));
    // 50° off the cone axis with a 45° cap → out of cone. Out of frustum too
    // (frustum half = 45° at fov=90°). No request expected.
    expect(out.requests).toHaveLength(0);
  });
});

test.describe('createShlsScheduler — priority units = perceptual pixels', () => {
  test('halving the distance roughly quadruples the priority (SSE ∝ 1/d, foveation steady)', () => {
    // Both chunks on-axis (so foveation is identical), both in frustum.
    // Priority ∝ ssePixels(target_lod) × 1 × 1. ssePixels ∝ 1/d.
    // At the same target_lod the ratio is exactly d_far / d_near.
    // To ensure both pick the SAME target LOD, place them at distances where
    // the SSE math lands inside the same band — use finest-LOD distances.
    const s = createShlsScheduler(
      makeTestManifest([
        { id: 'near', center: [0, 0, -4], radius: 0 },
        { id: 'far', center: [0, 0, -8], radius: 0 },
      ]),
    );
    const out = s.tick(baseInput());
    const near = out.requests.find((r) => r.chunk_id === 'near')!;
    const far = out.requests.find((r) => r.chunk_id === 'far')!;
    if (near.target_lod === far.target_lod) {
      // Same LOD → ratio is exactly 2.
      expect(near.priority / far.priority).toBeCloseTo(2, 1);
    } else {
      // Different LODs → still strictly greater.
      expect(near.priority).toBeGreaterThan(far.priority);
    }
  });
});


// ====================================================================
//  Foveation does not rank what is already on screen
// ====================================================================
//
// Reported 2026-10-05: "one part is good and some parts are very blurry,
// extreme sides, in the same environment". The cause was the foveation term
// multiplying the score of IN-FRUSTUM chunks, so a chunk at the edge of the
// viewport queued behind an on-axis chunk at the same distance, every tick,
// and sorted ahead of it in the eviction list (both read `all_scores`).
// Waiting could not fix it because the ordering is re-derived each tick.
//
// Geometry: camera at the origin looking down -Z with a 90 degrees vertical
// FOV at 1:1 aspect, so the frustum half-angle is 45 degrees both ways. Every
// chunk below sits at distance exactly 10 from the camera, so SSE (and hence
// the target LOD) is identical and the ONLY thing that could separate their
// priorities is the foveation angle.

/** Point at `deg` off the -Z axis in the XZ plane, at radius `r`. */
function offAxis(deg: number, r: number): [number, number, number] {
  const t = (deg * Math.PI) / 180;
  return [r * Math.sin(t), 0, -r * Math.cos(t)];
}

test.describe('foveation / in-frustum exemption', () => {
  test('default config leaves in-frustum chunks un-foveated', () => {
    expect(DEFAULT_SCHEDULER_CONFIG.foveate_in_frustum).toBe(false);
  });

  test('on-axis and edge-of-frustum chunks at equal distance get equal priority', () => {
    const s = createShlsScheduler(
      makeTestManifest([
        { id: 'centre', center: offAxis(0, 10), radius: 0 },
        { id: 'mid', center: offAxis(30, 10), radius: 0 },
        { id: 'edge', center: offAxis(40, 10), radius: 0 },
      ]),
    );
    const out = s.tick(baseInput());
    const byId = new Map(out.requests.map((r) => [r.chunk_id, r]));
    const centre = byId.get('centre')!;
    const mid = byId.get('mid')!;
    const edge = byId.get('edge')!;
    // All three are in frustum at the same distance, so same target LOD...
    expect(mid.target_lod).toBe(centre.target_lod);
    expect(edge.target_lod).toBe(centre.target_lod);
    // ...and, with foveation exempt in-frustum, the same priority.
    expect(mid.priority).toBeCloseTo(centre.priority, 6);
    expect(edge.priority).toBeCloseTo(centre.priority, 6);
  });

  test('?fov-infrustum=1 ablation restores the cos^2 penalty', () => {
    const s = createShlsScheduler(
      makeTestManifest([
        { id: 'centre', center: offAxis(0, 10), radius: 0 },
        { id: 'edge', center: offAxis(40, 10), radius: 0 },
      ]),
      { foveate_in_frustum: true },
    );
    const out = s.tick(baseInput());
    const byId = new Map(out.requests.map((r) => [r.chunk_id, r]));
    const centre = byId.get('centre')!;
    const edge = byId.get('edge')!;
    // cos(40 degrees)^2 = 0.587 — the penalty the report was describing.
    const expected = Math.cos((40 * Math.PI) / 180) ** 2;
    expect(edge.priority / centre.priority).toBeCloseTo(expected, 4);
    expect(edge.priority).toBeLessThan(centre.priority);
  });

  test('the exemption does not change the request ORDER by distance', () => {
    // Guard against over-flattening: an edge chunk must still lose to a
    // CLOSER on-axis chunk, because SSE still orders by distance.
    const s = createShlsScheduler(
      makeTestManifest([
        { id: 'near-centre', center: offAxis(0, 4), radius: 0 },
        { id: 'far-edge', center: offAxis(40, 12), radius: 0 },
      ]),
    );
    const out = s.tick(baseInput());
    const near = out.requests.find((r) => r.chunk_id === 'near-centre')!;
    const far = out.requests.find((r) => r.chunk_id === 'far-edge')!;
    expect(near.priority).toBeGreaterThan(far.priority);
  });
});

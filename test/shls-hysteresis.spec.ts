// Logic regression — shls/src/scheduler-math.ts `selectTargetLodHysteretic`
// + shls/src/scheduler.ts hysteresis plumbing.
//
// The hysteretic selector replaces the chunk-manager's 500 ms LOD-change
// cooldown with proper asymmetric thresholds:
//   • Upgrade when ssePixels(current) > sse_target × upgrade_ratio  (default 1.5×)
//   • Downgrade when ssePixels(current) < sse_target × downgrade_ratio (default 0.5×)
//   • Otherwise stay put.
//
// Truth table (a quick gut-check; the fixtures below exercise each row):
//
//   sse_at_current vs sse_target | current LOD position  | expected target
//   -----------------------------|-----------------------|----------------
//   > 1.5× (way too coarse)      | not the finest        | finer LOD (upgrade)
//   > 1.5× (way too coarse)      | already finest        | current (no upgrade past ladder)
//   between 0.5× and 1.5×        | any                   | current (dead band)
//   < 0.5× (overkill)            | not the coarsest      | coarser LOD (downgrade)
//   < 0.5× (overkill)            | already coarsest      | current (no downgrade past ladder)
//
// Cold start (`current_lod === null/undefined`) falls back to the standard
// non-hysteretic `selectTargetLod`.

import { test, expect } from '@playwright/test';

import {
  selectTargetLod,
  selectTargetLodHysteretic,
  ssePixels,
} from '../src/scheduler-math';
import {
  DEFAULT_SCHEDULER_CONFIG,
  createShlsScheduler,
  type SchedulerInput,
} from '../src/scheduler';
import type {
  ShlsLodEntry,
  ShlsManifest,
  ShlsSphere,
} from '../src/types';

// ---------- fixtures ----------

/** Three-rung ladder with 4× / 2× / 1× geometric error. SSE at a given
 *  distance follows the ratio: ge=0.40 produces 4× the SSE of ge=0.10. */
const LADDER: readonly ShlsLodEntry[] = [
  { id: 0, geometric_error_m: 0.40, screen_space_error_px: 64, refine: 'REPLACE', decimation_factor: 4 },
  { id: 1, geometric_error_m: 0.20, screen_space_error_px: 32, refine: 'REPLACE', decimation_factor: 2 },
  { id: 2, geometric_error_m: 0.10, screen_space_error_px: 16, refine: 'REPLACE', decimation_factor: 1 },
];

const FOV_Y = Math.PI / 2; // 90°
const VIEWPORT_H = 1080;
const SSE_TARGET = 1.0;

/** distance such that ssePixels(ge=0.10, d, 90°, 1080) = `sse_target` × `factor`.
 *
 *  ssePixels = ge * H / (2 * d * tan(fov/2))
 *  at fov_y = π/2: tan(fov/2) = 1 → ssePixels = ge * H / (2 * d)
 *  → d = ge * H / (2 * sse).
 */
function distanceFor(ge_m: number, target_sse: number): number {
  return (ge_m * VIEWPORT_H) / (2 * target_sse);
}

// ---------- 1) Dead band — SSE in [0.5×, 1.5×] holds current ----------

test('hysteretic: SSE inside dead band → keeps current LOD', () => {
  // Sit at a distance where ge=0.10 → sse=1.0 (right at target). Current at
  // L2 (ge=0.10). Ratio = 1.0 — straight inside the [0.5, 1.5] dead band.
  const d = distanceFor(0.10, 1.0);
  const sse = ssePixels(0.10, d, FOV_Y, VIEWPORT_H);
  expect(sse).toBeCloseTo(1.0, 5);

  const result = selectTargetLodHysteretic(
    LADDER,
    d,
    FOV_Y,
    VIEWPORT_H,
    SSE_TARGET,
    /* current */ 2,
  );
  expect(result).toBe(2);
});

test('hysteretic: SSE at 1.49× (just under upgrade) → keeps current', () => {
  // Place the camera so the *current* LOD's SSE is 1.49 × target. ge=0.10.
  // → d = (0.10 * 1080) / (2 * 1.49) ≈ 36.24
  const d = distanceFor(0.10, 1.49);
  const sse_at_current = ssePixels(0.10, d, FOV_Y, VIEWPORT_H);
  expect(sse_at_current).toBeCloseTo(1.49, 2);

  const result = selectTargetLodHysteretic(
    LADDER,
    d,
    FOV_Y,
    VIEWPORT_H,
    SSE_TARGET,
    2,
  );
  expect(result).toBe(2);
});

test('hysteretic: SSE at 0.51× (just over downgrade) → keeps current', () => {
  // ge=0.10 at distance s.t. sse=0.51 → d = (0.10 * 1080) / (2 * 0.51)
  const d = distanceFor(0.10, 0.51);
  const sse_at_current = ssePixels(0.10, d, FOV_Y, VIEWPORT_H);
  expect(sse_at_current).toBeCloseTo(0.51, 2);

  const result = selectTargetLodHysteretic(
    LADDER,
    d,
    FOV_Y,
    VIEWPORT_H,
    SSE_TARGET,
    2,
  );
  expect(result).toBe(2);
});

// ---------- 2) Upgrade — SSE > 1.5× target ----------

test('hysteretic: SSE at 2.0× target with current=L0 → upgrade', () => {
  // ge=0.40 at distance where sse(L0)=2.0. d = (0.40 * 1080) / (2 * 2.0) = 108.
  // At the same distance, sse(L2) = 0.5, sse(L1) = 1.0.
  // Standard ideal picks the coarsest LOD with sse < 1.0 — that's L1 (sse=1.0
  // is NOT < target; only L2 (sse=0.5) qualifies).
  // Wait — selectTargetLod uses strict `<`, so sse=1.0 doesn't pass. Verify:
  const d = 108;
  const sse_at_l0 = ssePixels(0.40, d, FOV_Y, VIEWPORT_H);
  const sse_at_l1 = ssePixels(0.20, d, FOV_Y, VIEWPORT_H);
  const sse_at_l2 = ssePixels(0.10, d, FOV_Y, VIEWPORT_H);
  expect(sse_at_l0).toBeCloseTo(2.0, 5);
  expect(sse_at_l1).toBeCloseTo(1.0, 5);
  expect(sse_at_l2).toBeCloseTo(0.5, 5);

  // sse_at_current = 2.0 > 1.5 × target → upgrade. Non-hysteretic ideal = L2.
  const result = selectTargetLodHysteretic(
    LADDER,
    d,
    FOV_Y,
    VIEWPORT_H,
    SSE_TARGET,
    /* current */ 0,
  );
  expect(result).toBe(2);
});

test('hysteretic: SSE > 1.5× but current is already finest → stays put', () => {
  // Camera up close — sse(L2) > target. ge=0.10 at d=20.25 (≈ 0.10*1080/(2*2.66)).
  // Pick d so sse(L2) = 5.0 (way over upgrade threshold). d = (0.10 * 1080) / 10 = 10.8.
  const d = 10.8;
  const sse_at_l2 = ssePixels(0.10, d, FOV_Y, VIEWPORT_H);
  expect(sse_at_l2).toBeCloseTo(5.0, 5);

  const result = selectTargetLodHysteretic(
    LADDER,
    d,
    FOV_Y,
    VIEWPORT_H,
    SSE_TARGET,
    /* current */ 2, // already finest
  );
  expect(result).toBe(2);
});

// ---------- 3) Downgrade — SSE < 0.5× target ----------

test('hysteretic: SSE at 0.25× target with current=L2 → downgrade by 1', () => {
  // ge=0.10 at distance s.t. sse(L2)=0.25 → d = (0.10 * 1080) / (2 * 0.25) = 216.
  const d = 216;
  const sse_at_l2 = ssePixels(0.10, d, FOV_Y, VIEWPORT_H);
  expect(sse_at_l2).toBeCloseTo(0.25, 5);

  const result = selectTargetLodHysteretic(
    LADDER,
    d,
    FOV_Y,
    VIEWPORT_H,
    SSE_TARGET,
    /* current */ 2,
  );
  expect(result).toBe(1);
});

test('hysteretic: SSE < 0.5× but current is already coarsest → stays put', () => {
  // ge=0.40 at distance s.t. sse(L0)=0.25 → d = (0.40 * 1080) / 0.5 = 864.
  const d = 864;
  const sse_at_l0 = ssePixels(0.40, d, FOV_Y, VIEWPORT_H);
  expect(sse_at_l0).toBeCloseTo(0.25, 5);

  const result = selectTargetLodHysteretic(
    LADDER,
    d,
    FOV_Y,
    VIEWPORT_H,
    SSE_TARGET,
    /* current */ 0, // already coarsest
  );
  expect(result).toBe(0);
});

// ---------- 4) Edge — current_lod missing → fallback to non-hysteretic ----------

test('hysteretic: null current → falls back to selectTargetLod', () => {
  const d = 108;
  const ideal = selectTargetLod(LADDER, d, FOV_Y, VIEWPORT_H, SSE_TARGET);
  const hys = selectTargetLodHysteretic(
    LADDER,
    d,
    FOV_Y,
    VIEWPORT_H,
    SSE_TARGET,
    null,
  );
  expect(hys).toBe(ideal);
});

test('hysteretic: undefined current → falls back to selectTargetLod', () => {
  const d = 50;
  const ideal = selectTargetLod(LADDER, d, FOV_Y, VIEWPORT_H, SSE_TARGET);
  const hys = selectTargetLodHysteretic(
    LADDER,
    d,
    FOV_Y,
    VIEWPORT_H,
    SSE_TARGET,
    undefined,
  );
  expect(hys).toBe(ideal);
});

test('hysteretic: current LOD not in ladder → falls back to selectTargetLod', () => {
  // current=99 isn't in the ladder. The selector should treat that as "no
  // anchor for hysteresis" and fall through to the standard ideal.
  const d = 50;
  const ideal = selectTargetLod(LADDER, d, FOV_Y, VIEWPORT_H, SSE_TARGET);
  const hys = selectTargetLodHysteretic(
    LADDER,
    d,
    FOV_Y,
    VIEWPORT_H,
    SSE_TARGET,
    99,
  );
  expect(hys).toBe(ideal);
});

// ---------- 5) Custom ratios honoured ----------

test('hysteretic: custom upgrade_ratio=2.0 widens the dead band', () => {
  // Want a case where default (1.5×) upgrades but wide (2.0×) holds.
  // Pick d so sse(L1, ge=0.20) = 1.70. Then:
  //   • default 1.5×: 1.70 > 1.5 → upgrade. Non-hys ideal: sse(L2)=0.85
  //     (passes target 1.0) → upgrade to L2.
  //   • wide 2.0×:   1.70 < 2.0 → stay at L1.
  const d = distanceFor(0.20, 1.70);
  const sse_at_l1 = ssePixels(0.20, d, FOV_Y, VIEWPORT_H);
  const sse_at_l2 = ssePixels(0.10, d, FOV_Y, VIEWPORT_H);
  expect(sse_at_l1).toBeCloseTo(1.70, 2);
  expect(sse_at_l2).toBeCloseTo(0.85, 2);

  const default_pick = selectTargetLodHysteretic(
    LADDER,
    d,
    FOV_Y,
    VIEWPORT_H,
    SSE_TARGET,
    1, // current = middle LOD
  );
  expect(default_pick).toBe(2); // default upgrades

  const wide_pick = selectTargetLodHysteretic(
    LADDER,
    d,
    FOV_Y,
    VIEWPORT_H,
    SSE_TARGET,
    1,
    undefined,
    2.0,  // upgrade_ratio
    0.5,  // downgrade_ratio
  );
  expect(wide_pick).toBe(1); // stays
});

// ---------- 6) Scheduler integration — tick() uses hysteresis ----------

function makeOneChunkManifest(opts: {
  center: [number, number, number];
  radius: number;
}): ShlsManifest {
  // Minimum-viable v0.1 manifest with the 3-LOD ladder above. Shape matches
  // tests/visual/shls-scheduler.spec.ts `makeTestManifest`.
  return {
    shls_version: '0.1',
    scene_id: 'hys-test',
    bounds: {
      min: [opts.center[0] - opts.radius, opts.center[1] - opts.radius, opts.center[2] - opts.radius],
      max: [opts.center[0] + opts.radius, opts.center[1] + opts.radius, opts.center[2] + opts.radius],
    },
    octree_depth: 0,
    asset: { codec: 'compressed.ply', sh_degree: 0 },
    lod_ladder: [...LADDER],
    packaging: {
      type: 'files',
      blobs: [
        { lod: 0, bytes: 0 },
        { lod: 1, bytes: 0 },
        { lod: 2, bytes: 0 },
      ],
    },
    chunks: [
      {
        id: 'C0',
        bounds_sphere: { center: opts.center, radius: opts.radius },
        aabb: {
          min: [opts.center[0] - opts.radius, opts.center[1] - opts.radius, opts.center[2] - opts.radius],
          max: [opts.center[0] + opts.radius, opts.center[1] + opts.radius, opts.center[2] + opts.radius],
        },
        variants: [
          { lod: 0, uri: 'c0.l0.ply', bytes: 1000, splat_count: 1_000 },
          { lod: 1, uri: 'c0.l1.ply', bytes: 2000, splat_count: 2_000 },
          { lod: 2, uri: 'c0.l2.ply', bytes: 4000, splat_count: 4_000 },
        ],
      },
    ],
  } as ShlsManifest;
}

function makeInput(distance: number, active_lod: number | null): SchedulerInput {
  const chunk_center: [number, number, number] = [0, 0, -distance];
  const camera = {
    position: [0, 0, 0] as [number, number, number],
    forward: [0, 0, -1] as [number, number, number],
    up: [0, 1, 0] as [number, number, number],
    fov_y_rad: FOV_Y,
    aspect: 1,
    near: 1,
    far: 10000,
  };
  const active = new Map<string, number>();
  if (active_lod !== null) active.set('C0', active_lod);
  return {
    camera,
    velocity: [0, 0, 0],
    active_chunks: active,
    budget: {
      bandwidth_bps: 100_000_000, // generous — don't let bandwidth gate the request
      in_flight_count: 0,
      gpu_bytes_used: 0,
      gpu_bytes_cap: 1_000_000_000,
    },
    pixel_density: VIEWPORT_H,
    viewport_height_px: VIEWPORT_H,
    fov_y_rad: FOV_Y,
    sse_target_px: SSE_TARGET,
  };
}

test('scheduler.tick uses hysteresis: dead band → no request', () => {
  const manifest = makeOneChunkManifest({ center: [0, 0, -54], radius: 1 });
  const sched = createShlsScheduler(manifest);
  // Distance from origin to sphere surface ≈ 53. ssePixels(L2=0.10, 53, ...)
  // ≈ 0.10*1080/(2*53) ≈ 1.02 — inside the dead band when current = L2.
  const input = makeInput(54, /* active */ 2);
  const out = sched.tick(input);
  // Current LOD (L2) matches the hysteretic pick (L2) → no upgrade/downgrade request.
  expect(out.requests.length).toBe(0);
});

test('scheduler.tick uses hysteresis: cold start (no active LOD) still requests', () => {
  const manifest = makeOneChunkManifest({ center: [0, 0, -54], radius: 1 });
  const sched = createShlsScheduler(manifest);
  // active_chunks empty → cold start → fall back to non-hysteretic ideal.
  const input = makeInput(54, /* active */ null);
  const out = sched.tick(input);
  expect(out.requests.length).toBe(1);
  // At this distance the non-hysteretic ideal is the coarsest LOD whose SSE < 1.0.
  // ge=0.10 → sse ≈ 1.02 (NOT under target); ge=0.20 → sse ≈ 2.04; ge=0.40 → 4.08.
  // selectTargetLod walks coarsest-first and only returns a LOD if its SSE < target;
  // none qualify → returns the finest (L2).
  expect(out.requests[0]?.target_lod).toBe(2);
});

test('scheduler.tick uses hysteresis: configured ratios flow through', () => {
  // Sanity: setConfig({hysteresis_upgrade_ratio: 2.0}) widens the dead band
  // and suppresses an upgrade that would have fired with the default 1.5×.
  const manifest = makeOneChunkManifest({ center: [0, 0, -50], radius: 1 });
  const sched = createShlsScheduler(manifest);
  // ge=0.10 → sse(L2) ≈ 1.10 (just under default upgrade threshold of 1.5).
  // ge=0.20 → sse(L1) ≈ 2.20 → > 1.5, < 2.0. So current=L1 default → upgrade
  // to L2, wide → stays.
  const input = makeInput(49, /* active */ 1);
  const default_out = sched.tick(input);
  expect(default_out.requests.length).toBe(1);
  expect(default_out.requests[0]?.target_lod).toBe(2);

  sched.setConfig({ hysteresis_upgrade_ratio: 3.0 });
  const wide_out = sched.tick(input);
  expect(wide_out.requests.length).toBe(0);
});

test('default scheduler config exposes hysteresis ratios', () => {
  expect(DEFAULT_SCHEDULER_CONFIG.hysteresis_upgrade_ratio).toBeCloseTo(1.5, 5);
  expect(DEFAULT_SCHEDULER_CONFIG.hysteresis_downgrade_ratio).toBeCloseTo(0.5, 5);
});

// Logic regression — per-LOD streaming horizon (MAX_FETCH_DISTANCE).
// Spec: scheduler.ts.SchedulerConfig.max_fetch_distance_by_lod /
//       max_fetch_distance_default; manifest.ts.validateManifestConfig.
//
// At km-scale, the streaming pipeline previously considered every chunk
// in the manifest regardless of distance — sub-pixel-SSE candidates
// would crowd the 6-slot concurrency cap and starve genuinely close
// chunks. The horizon gate rejects chunks whose camera-to-surface
// distance exceeds the per-LOD horizon BEFORE they enter `candidates`,
// so they never compete for bandwidth.
//
// Coverage:
//   1) Back-compat: default config (Infinity horizon) requests every chunk.
//   2) Per-LOD gate: chunks past LOD0=600 / LOD1=250 / LOD2=80 are absent.
//   3) horizon_rejected counter matches the visible drop.
//   4) Manifest `config` block is honoured by the factory.
//   5) Mixed-depth interaction: a LOD2-only leaf at 100m IS rejected
//      under the LOD2=80 horizon (matches the mixed-depth manifest plan).

import { test, expect } from '@playwright/test';

import {
  DEFAULT_SCHEDULER_CONFIG,
  createShlsScheduler,
  type SchedulerInput,
} from '../src/scheduler';
import type {
  ShlsLodEntry,
  ShlsManifest,
  ShlsManifestConfig,
} from '../src/types';

// ---------- fixtures ----------

const CAM_AT_ORIGIN_NEG_Z = {
  position: [0, 0, 0] as const,
  forward: [0, 0, -1] as const,
  up: [0, 1, 0] as const,
  fov_y_rad: Math.PI / 2,
  aspect: 1,
  // Far clip is large so chunks at km-scale still pass the frustum test —
  // the horizon gate is the only mechanism we're isolating in this spec.
  near: 1,
  far: 10_000,
} satisfies SchedulerInput['camera'];

const PIXEL_DENSITY = 1080;

const DEFAULT_LADDER: readonly ShlsLodEntry[] = [
  { id: 0, geometric_error_m: 0.40, screen_space_error_px: 64, refine: 'REPLACE', decimation_factor: 4 },
  { id: 1, geometric_error_m: 0.20, screen_space_error_px: 32, refine: 'REPLACE', decimation_factor: 2 },
  { id: 2, geometric_error_m: 0.10, screen_space_error_px: 16, refine: 'REPLACE', decimation_factor: 1 },
];

interface ChunkSpec {
  id: string;
  center: [number, number, number];
  radius: number;
  lods?: number[];
}

function makeTestManifest(
  chunks: ChunkSpec[],
  config?: ShlsManifestConfig,
): ShlsManifest {
  return {
    shls_version: '0.2',
    scene_id: 'test-horizon',
    bounds: { min: [-2000, -100, -2000], max: [2000, 100, 2000] },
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
      parent_chunk_id: null,
      bounds_sphere: { center: c.center, radius: c.radius },
      aabb: {
        min: [c.center[0] - c.radius, c.center[1] - c.radius, c.center[2] - c.radius],
        max: [c.center[0] + c.radius, c.center[1] + c.radius, c.center[2] + c.radius],
      },
      variants: (c.lods ?? [0, 1, 2]).map((lod) => ({
        lod,
        uri: `c-${c.id}-lod${lod}.ply`,
        bytes: 1_000_000,
        splat_count: 10_000,
      })),
    })),
    config,
  };
}

function baseInput(overrides: Partial<SchedulerInput> = {}): SchedulerInput {
  return {
    camera: CAM_AT_ORIGIN_NEG_Z,
    velocity: [0, 0, 0],
    active_chunks: new Map(),
    budget: {
      bandwidth_bps: 1_000_000_000, // unlimited
      // Drop the in-flight cap so the bandwidth-budget queue truncation
      // doesn't mask the horizon gate — we want to see every chunk that
      // passes the gate, not whichever 6 the bandwidth budget admits.
      in_flight_count: 0,
      gpu_bytes_used: 0,
      gpu_bytes_cap: 800 * 1024 * 1024,
    },
    pixel_density: PIXEL_DENSITY,
    ...overrides,
  };
}

/**
 * Build the 14-chunk synthetic manifest the design plan references:
 *   - 2 near chunks at 30m / 60m   (in horizon at every LOD)
 *   - 4 medium chunks at 100m–250m (in LOD0 only; LOD1 boundary at 250m)
 *   - 4 far chunks at 300m–500m    (in LOD0 only)
 *   - 4 km-scale chunks at 700–1500m (out of horizon at every LOD)
 *
 * All chunks straddle the -Z axis so they pass the frustum test; small
 * x-offsets keep their surface distance ≈ |center.z|. Radius 5 so the
 * surface-distance differs from center-distance by a fixed 5m everywhere.
 */
function build14ChunkManifest(): ShlsManifest {
  const chunks: ChunkSpec[] = [];
  // Near (≤80m surface dist → in every LOD's horizon)
  chunks.push({ id: 'near-0', center: [0, 0, -30], radius: 5 });
  chunks.push({ id: 'near-1', center: [0, 0, -60], radius: 5 });
  // Medium (>80m surface dist → outside LOD2 horizon, inside LOD0/1)
  chunks.push({ id: 'med-0', center: [0, 0, -100], radius: 5 });
  chunks.push({ id: 'med-1', center: [0, 0, -150], radius: 5 });
  chunks.push({ id: 'med-2', center: [0, 0, -200], radius: 5 });
  chunks.push({ id: 'med-3', center: [0, 0, -250], radius: 5 });
  // Far (>250m surface → outside LOD1 horizon, inside LOD0)
  chunks.push({ id: 'far-0', center: [0, 0, -300], radius: 5 });
  chunks.push({ id: 'far-1', center: [0, 0, -400], radius: 5 });
  chunks.push({ id: 'far-2', center: [0, 0, -500], radius: 5 });
  chunks.push({ id: 'far-3', center: [0, 0, -550], radius: 5 });
  // Beyond-horizon (>600m surface → outside even LOD0)
  chunks.push({ id: 'beyond-0', center: [0, 0, -700], radius: 5 });
  chunks.push({ id: 'beyond-1', center: [0, 0, -900], radius: 5 });
  chunks.push({ id: 'beyond-2', center: [0, 0, -1200], radius: 5 });
  chunks.push({ id: 'beyond-3', center: [0, 0, -1500], radius: 5 });
  return makeTestManifest(chunks);
}

// ====================================================================
//  Back-compat: default config (Infinity) requests every chunk
// ====================================================================

test.describe('horizon gate — back-compat default', () => {
  test('DEFAULT_SCHEDULER_CONFIG sets Infinity horizon + empty per-LOD map', () => {
    expect(DEFAULT_SCHEDULER_CONFIG.max_fetch_distance_default).toBe(Infinity);
    expect(DEFAULT_SCHEDULER_CONFIG.max_fetch_distance_by_lod).toBeInstanceOf(Map);
    expect(DEFAULT_SCHEDULER_CONFIG.max_fetch_distance_by_lod.size).toBe(0);
  });

  test('14-chunk manifest with no horizons → every chunk is a candidate', () => {
    // Override max_concurrent_requests so the 6-slot cap doesn't mask the
    // "all 14 pass" assertion. The horizon gate runs BEFORE the queue cap,
    // so what we're testing here is "nothing got rejected by the gate".
    const s = createShlsScheduler(build14ChunkManifest(), {
      max_concurrent_requests: 100,
    });
    const out = s.tick(baseInput());
    expect(out.requests.length).toBe(14);
    expect(out.horizon_rejected).toBe(0);
  });
});

// ====================================================================
//  Per-LOD gate at fixed camera
// ====================================================================

test.describe('horizon gate — per-LOD enforcement', () => {
  // Use the same LOD0=600 / LOD1=250 / LOD2=80 defaults the design plan
  // suggests for ludlow. The scheduler's hysteretic LOD picker keys off
  // distance + SSE target, so close chunks → LOD2, medium → LOD1, far → LOD0.
  // The horizon is checked against the candidate target_lod, so the test
  // asserts the gate fires on the LOD the scheduler picked.
  const horizonConfig: ShlsManifestConfig = {
    max_fetch_distance_by_lod: { '0': 600, '1': 250, '2': 80 },
    max_fetch_distance_default: 600,
  };

  test('chunks beyond LOD0 horizon (600m) are rejected', () => {
    const s = createShlsScheduler(build14ChunkManifest(), {
      max_concurrent_requests: 100,
      max_fetch_distance_by_lod: new Map([[0, 600], [1, 250], [2, 80]]),
      max_fetch_distance_default: 600,
    });
    const out = s.tick(baseInput());
    const requestedIds = new Set(out.requests.map((r) => r.chunk_id));
    // The "beyond-*" chunks at 700+ are past every horizon, regardless of
    // which LOD the scheduler ends up choosing for them.
    expect(requestedIds.has('beyond-0')).toBe(false);
    expect(requestedIds.has('beyond-1')).toBe(false);
    expect(requestedIds.has('beyond-2')).toBe(false);
    expect(requestedIds.has('beyond-3')).toBe(false);
    expect(out.horizon_rejected).toBeGreaterThanOrEqual(4);
  });

  test('manifest-side config block is honoured by the factory', () => {
    // No SchedulerConfig override here — the config travels with the manifest.
    const manifest = makeTestManifest(
      build14ChunkManifest().chunks.map((c) => ({
        id: c.id,
        center: [c.bounds_sphere.center[0], c.bounds_sphere.center[1], c.bounds_sphere.center[2]] as [
          number,
          number,
          number,
        ],
        radius: c.bounds_sphere.radius,
      })),
      horizonConfig,
    );
    const s = createShlsScheduler(manifest, { max_concurrent_requests: 100 });
    const cfg = s.getConfig();
    expect(cfg.max_fetch_distance_default).toBe(600);
    expect(cfg.max_fetch_distance_by_lod.get(0)).toBe(600);
    expect(cfg.max_fetch_distance_by_lod.get(2)).toBe(80);

    const out = s.tick(baseInput());
    const requestedIds = new Set(out.requests.map((r) => r.chunk_id));
    // Always-in-horizon near chunks pass the gate.
    expect(requestedIds.has('near-0')).toBe(true);
    expect(requestedIds.has('near-1')).toBe(true);
    // km-scale chunks always fail.
    expect(requestedIds.has('beyond-3')).toBe(false);
  });

  test('horizon_rejected counter matches the visible drop', () => {
    const unbounded = createShlsScheduler(build14ChunkManifest(), {
      max_concurrent_requests: 100,
    }).tick(baseInput());
    const gated = createShlsScheduler(build14ChunkManifest(), {
      max_concurrent_requests: 100,
      max_fetch_distance_by_lod: new Map([[0, 600], [1, 250], [2, 80]]),
      max_fetch_distance_default: 600,
    }).tick(baseInput());
    // The unbounded scheduler emits all 14 chunks; the gated one is short
    // by exactly `horizon_rejected` (eviction list aside — none of these
    // chunks are loaded, so eviction is empty in both cases).
    expect(unbounded.horizon_rejected).toBe(0);
    expect(gated.requests.length + gated.horizon_rejected).toBe(unbounded.requests.length);
  });

  test('LOD2-only leaf at 100m is rejected (mixed-depth manifest case)', () => {
    // The mixed-depth manifest plan ships depth-3 leaves as LOD2-only; with
    // an LOD2 horizon of 80m, a 100m-away leaf is rejected. The scheduler
    // clamps its candidate target to the chunk's available LODs (2 only),
    // so this is the per-LOD-2 horizon talking — not the default.
    const manifest = makeTestManifest([
      { id: 'leaf', center: [0, 0, -100], radius: 5, lods: [2] },
    ]);
    const s = createShlsScheduler(manifest, {
      max_fetch_distance_by_lod: new Map([[2, 80]]),
      // Default Infinity so the LOD2 horizon is the only effective gate.
      max_fetch_distance_default: Infinity,
    });
    const out = s.tick(baseInput());
    expect(out.requests).toHaveLength(0);
    expect(out.horizon_rejected).toBe(1);
  });

  test('LOD2-only leaf at 50m IS requested (inside LOD2 horizon)', () => {
    const manifest = makeTestManifest([
      { id: 'leaf', center: [0, 0, -50], radius: 5, lods: [2] },
    ]);
    const s = createShlsScheduler(manifest, {
      max_fetch_distance_by_lod: new Map([[2, 80]]),
      max_fetch_distance_default: Infinity,
    });
    const out = s.tick(baseInput());
    expect(out.requests).toHaveLength(1);
    expect(out.requests[0].chunk_id).toBe('leaf');
    expect(out.requests[0].target_lod).toBe(2);
    expect(out.horizon_rejected).toBe(0);
  });
});

// ====================================================================
//  SchedulerConfig override beats manifest config
// ====================================================================

test.describe('horizon gate — config precedence', () => {
  test('explicit SchedulerConfig override beats the manifest config block', () => {
    const manifest = makeTestManifest(
      [{ id: 'far', center: [0, 0, -500], radius: 5 }],
      {
        max_fetch_distance_default: 100, // manifest says reject anything past 100m
      },
    );
    // Caller forces unlimited horizon → manifest's 100m is overridden.
    const s = createShlsScheduler(manifest, {
      max_fetch_distance_default: Infinity,
    });
    const out = s.tick(baseInput());
    expect(out.requests).toHaveLength(1);
    expect(out.horizon_rejected).toBe(0);
  });
});

// ====================================================================
//  Manifest validator round-trip
// ====================================================================

test.describe('manifest validator — config block', () => {
  test('validateShlsManifest preserves a well-formed config block', async () => {
    // Re-import inside the test to keep top-level cost low.
    const { validateShlsManifest } = await import('../src/manifest');
    const raw = makeTestManifest(
      [{ id: 'A', center: [0, 0, -10], radius: 1 }],
      {
        max_fetch_distance_by_lod: { '0': 600, '1': 250, '2': 80 },
        max_fetch_distance_default: 600,
      },
    );
    const validated = validateShlsManifest(raw, { onWarn: () => undefined });
    expect(validated.config).toBeDefined();
    expect(validated.config?.max_fetch_distance_default).toBe(600);
    expect(validated.config?.max_fetch_distance_by_lod?.['2']).toBe(80);
  });

  test('validateShlsManifest rejects non-integer LOD keys', async () => {
    const { validateShlsManifest } = await import('../src/manifest');
    const raw = makeTestManifest([{ id: 'A', center: [0, 0, -10], radius: 1 }], {
      max_fetch_distance_by_lod: { 'lod0': 600 },
    });
    expect(() => validateShlsManifest(raw, { onWarn: () => undefined })).toThrow(
      /max_fetch_distance_by_lod/,
    );
  });

  test('validateShlsManifest rejects non-positive distance', async () => {
    const { validateShlsManifest } = await import('../src/manifest');
    const raw = makeTestManifest([{ id: 'A', center: [0, 0, -10], radius: 1 }], {
      max_fetch_distance_by_lod: { '0': 0 },
    });
    expect(() => validateShlsManifest(raw, { onWarn: () => undefined })).toThrow(
      /must be finite metres > 0/,
    );
  });

  test('validateShlsManifest accepts Infinity for max_fetch_distance_default', async () => {
    const { validateShlsManifest } = await import('../src/manifest');
    const raw = makeTestManifest([{ id: 'A', center: [0, 0, -10], radius: 1 }], {
      max_fetch_distance_default: Infinity,
    });
    const validated = validateShlsManifest(raw, { onWarn: () => undefined });
    expect(validated.config?.max_fetch_distance_default).toBe(Infinity);
  });
});

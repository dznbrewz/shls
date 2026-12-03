// SHLS scheduler — main `tick` implementation.
// Spec: SPEC.md §7.
//
// Pure function: tick(input) → output. No worker, no per-instance frame
// state — all per-frame inputs come in via SchedulerInput. The factory
// pre-computes per-chunk static data (sorted available LODs, per-LOD
// geometric-error override map, average per-LOD bytes) to keep the
// per-tick loop tight.
//
// Scoring (v0.2): multiplicative Cesium SSE × foveation × frustum/cone mask.
// Replaces the v0.1 additive-bias scheme so the priority units are
// "perceptual pixels". A chunk that's twice as on-axis and at half the
// distance scores 8× higher (2× foveation × 4× SSE).

import type {
  ShlsAabb,
  ShlsLodEntry,
  ShlsManifest,
  ShlsManifestConfig,
  ShlsSphere,
  Vec3,
} from './types';
import {
  buildFrustumPlanes,
  coneIntersectsSphere,
  distancePointToSphereSurface,
  foveationFactor,
  frustumIntersectsSphere,
  magnitude,
  normalize,
  selectTargetLod,
  selectTargetLodHysteretic,
  ssePixels,
  type CameraState,
} from './scheduler-math';

// ---------- public types ----------

export interface SchedulerInput {
  readonly camera: CameraState;
  /** World units per second. Zero vector disables predictive prefetch. */
  readonly velocity: Vec3;
  /**
   * chunk_id → currently-rendered LOD. Use `-1` for "loading in progress
   * but nothing rendered yet"; omit the key entirely for "not requested".
   */
  readonly active_chunks: ReadonlyMap<string, number>;
  readonly budget: {
    readonly bandwidth_bps: number;
    readonly in_flight_count: number;
    readonly gpu_bytes_used: number;
    readonly gpu_bytes_cap: number;
  };
  /**
   * Viewport height in physical pixels (= CSS height × DPR). Kept for
   * back-compat with v0.1 callers; new code should set `viewport_height_px`
   * explicitly. If both are present, `viewport_height_px` wins.
   */
  readonly pixel_density: number;
  /**
   * Viewport height in physical pixels used for SSE math. Defaults to
   * `pixel_density` when omitted (v0.1 back-compat).
   */
  readonly viewport_height_px?: number;
  /**
   * Vertical FOV override for SSE math. Defaults to `camera.fov_y_rad`
   * when omitted. Lets a caller decouple culling FOV from SSE FOV if they
   * ever want to (today they always match).
   */
  readonly fov_y_rad?: number;
  /**
   * Target screen-space error in pixels — LOD selection picks the coarsest
   * LOD whose projected SSE is below this. Lower = sharper. Defaults to 1.0.
   */
  readonly sse_target_px?: number;
  /**
   * Exponent on the cos(angle-from-forward) foveation term. Higher = sharper
   * falloff off-axis. Defaults to 2.0 (the spec contract).
   */
  readonly foveation_exponent?: number;
}

export type ChunkRequestReason =
  | 'in_frustum'
  | 'in_cone'
  | 'lod_upgrade'
  | 'lod_downgrade'
  | 'prefetch';

export interface ChunkRequest {
  readonly chunk_id: string;
  readonly target_lod: number;
  /** Same value as score; higher = more urgent. Units: perceptual pixels. */
  readonly priority: number;
  readonly reason: ChunkRequestReason;
}

export interface SchedulerOutput {
  /** Sorted by `priority` descending; truncated by the bandwidth budget. */
  readonly requests: readonly ChunkRequest[];
  /**
   * Active chunks the renderer SHOULD consider evicting, listed in
   * score-ascending order (lowest first). The caller decides how many to
   * actually evict based on per-chunk GPU bytes — the scheduler doesn't
   * track that.
   */
  readonly evictions: readonly string[];
  /**
   * Count of chunks rejected by the per-LOD horizon gate this tick (i.e.
   * camera-to-surface distance > `max_fetch_distance_by_lod.get(target_lod)`
   * or `max_fetch_distance_default`). 0 when no horizons are configured,
   * which preserves back-compat. Exposed so the chunk-manager can surface
   * `horizon-rejected=N` in the periodic `[shls-tick]` summary.
   */
  readonly horizon_rejected: number;
  /**
   * Count of `reason: 'prefetch'` requests included in `requests`. These
   * are second-pass virtual-camera candidates that picked up leftover
   * concurrency slots after real-camera requests were allocated. 0 when
   * `prefetch_lead_seconds = 0` (the back-compat default) — no prefetch
   * pass runs at all. Exposed so the chunk-manager's periodic `[shls-tick]`
   * summary can surface `prefetch={issued:X warm-hit:Y}`.
   */
  readonly prefetch_dispatched: number;
}

export interface SchedulerConfig {
  readonly prefetch_horizon_seconds: number;
  readonly prefetch_cone_extra_deg: number;
  /**
   * Default screen-space error target in pixels (used when
   * SchedulerInput.sse_target_px is absent). Lower = sharper.
   */
  readonly sse_target_px: number;
  /**
   * Default foveation exponent (used when
   * SchedulerInput.foveation_exponent is absent).
   */
  readonly foveation_exponent: number;
  /**
   * Whether the foveation term applies to chunks INSIDE the frustum.
   *
   * False by spec. Foveation is a guess about where the camera will look
   * NEXT, which is the right way to rank prefetch candidates in the cone and
   * the wrong way to rank geometry that is already on screen. With it on, a
   * chunk at the edge of the viewport scores cos(half-FOV)^exponent of an
   * on-axis chunk at the same distance (~0.4x at a typical FOV), so it queues
   * last every tick AND sorts toward the front of the eviction list, because
   * `all_scores` feeds both. The visible result is a sharp centre with a
   * coarse periphery in the SAME frame, which more waiting does not fix: the
   * ordering is re-derived every tick. In-frustum chunks instead compete on
   * screen-space error alone, i.e. on distance and detail.
   *
   * Kept configurable for ablation (`?fov-infrustum=1` restores the old
   * behaviour for A/B).
   */
  readonly foveate_in_frustum: boolean;
  readonly max_concurrent_requests: number;
  readonly queue_seconds: number;
  /**
   * Multiplier on priority for chunks inside the camera frustum. 1.0 = full
   * SSE-derived priority. Kept configurable for ablation; the spec value is 1.0.
   */
  readonly in_frustum_multiplier: number;
  /**
   * Multiplier on priority for chunks outside frustum but inside the
   * predictive cone. 0.4 by spec — fetch-but-don't-prioritise.
   */
  readonly in_cone_multiplier: number;
  /** Opacity gate: chunks with mean_opacity below this score 0. */
  readonly mean_opacity_floor: number;
  /** Threshold for eviction: when GPU bytes used exceeds this fraction of cap, evict. */
  readonly eviction_trigger_fraction: number;
  /**
   * Hysteresis upgrade ratio. A chunk with a loaded LOD only upgrades when
   * `ssePixels(current) > sse_target × upgrade_ratio`. Default 1.5 — feel
   * blocky by 50% before refining. Lowering this makes the scheduler more
   * eager to fetch finer detail; raising it cuts bandwidth churn.
   */
  readonly hysteresis_upgrade_ratio: number;
  /**
   * Hysteresis downgrade ratio. A chunk with a loaded LOD only downgrades
   * when `ssePixels(current) < sse_target × downgrade_ratio`. Default 0.5
   * — drop a step only when the current LOD is delivering 2× more pixels
   * than asked for (genuine overkill, not boundary jitter).
   *
   * The deadband width is `upgrade_ratio / downgrade_ratio`; 1.5 / 0.5 = 3
   * — three-times-wide is the spec's prevent-thrashing margin.
   */
  readonly hysteresis_downgrade_ratio: number;
  /**
   * Per-LOD streaming horizon — metres of camera-to-chunk-surface distance
   * beyond which a chunk is dropped from the request queue at that target
   * LOD. Empty map = use `max_fetch_distance_default` for every LOD.
   * Default `Infinity` keeps pre-v0.2 behaviour: every chunk is a candidate
   * regardless of distance.
   *
   * The horizon gate runs BEFORE the priority queue assembles, so rejected
   * chunks never compete for the bandwidth-budgeted concurrency slots. This
   * matters at km-scale where sub-pixel SSE candidates would otherwise still
   * appear in `candidates.push` and crowd out genuinely close chunks.
   */
  readonly max_fetch_distance_by_lod: ReadonlyMap<number, number>;
  /**
   * Fallback horizon (metres) used for LODs not present in
   * `max_fetch_distance_by_lod`. `Infinity` (default) = no horizon.
   */
  readonly max_fetch_distance_default: number;
  /**
   * Predictive prefetch — seconds-ahead the virtual camera is extrapolated
   * from the current `(position, velocity)` to score a second pass of
   * candidates tagged `reason: 'prefetch'`. Default `0` DISABLES the entire
   * prefetch pass (back-compat: existing callers see identical scheduler
   * behaviour, zero extra requests, zero extra cost). Opt-in for one release
   * per the soak plan: a deployment that wants prefetch sets this to ~1.0.
   *
   * Math: `virtualPos = camera.position + velocity * prefetch_lead_seconds`.
   * The cull check (frustum/cone) stays on the REAL camera — a misprediction
   * can't make a visible chunk silently disappear. Prefetch picks up chunks
   * the real camera doesn't currently see but the virtual camera does.
   */
  readonly prefetch_lead_seconds: number;
  /**
   * Multiplier applied to a prefetch candidate's SSE-derived priority so
   * the two passes share one priority queue without prefetch outranking
   * real fetches. Default `0.2` — a prefetch chunk scores at most 20% of
   * a real chunk at the same distance/angle. Ignored when
   * `prefetch_lead_seconds = 0`.
   */
  readonly prefetch_priority_multiplier: number;
  /**
   * Hard distance cap (metres beyond the per-LOD horizon) the prefetch pass
   * is allowed to walk past. The real-camera pass already enforces
   * `max_fetch_distance_*`; prefetch is allowed an EXTRA budget here so a
   * fast-moving camera can warm chunks just past today's horizon. Default
   * `200`m — generous for a 1s lead at 200km/h. Independent of
   * `prefetch_lead_seconds = 0` (the prefetch pass simply doesn't run).
   */
  readonly prefetch_max_extra_distance: number;
}

export const DEFAULT_SCHEDULER_CONFIG: SchedulerConfig = {
  prefetch_horizon_seconds: 2.0,
  prefetch_cone_extra_deg: 15,
  sse_target_px: 1.0,
  foveation_exponent: 2.0,
  foveate_in_frustum: false,
  max_concurrent_requests: 6,
  queue_seconds: 2.0,
  in_frustum_multiplier: 1.0,
  in_cone_multiplier: 0.4,
  mean_opacity_floor: 0.02,
  eviction_trigger_fraction: 0.9,
  hysteresis_upgrade_ratio: 1.5,
  hysteresis_downgrade_ratio: 0.5,
  // Back-compat: Infinity ⇒ no horizon gate; existing call sites and
  // legacy manifests see identical scheduler behaviour. Arenas opt in
  // via SchedulerConfig overrides or a manifest `config` block (see
  // ShlsManifestConfig).
  max_fetch_distance_by_lod: new Map<number, number>(),
  max_fetch_distance_default: Infinity,
  // Predictive prefetch DISABLED by default — opt-in for one release per
  // the soak plan. A deployment that wants prefetch sets the manifest or
  // SchedulerConfig override to ~1.0 seconds lead.
  prefetch_lead_seconds: 0,
  prefetch_priority_multiplier: 0.2,
  prefetch_max_extra_distance: 200,
};

export interface ShlsScheduler {
  tick(input: SchedulerInput): SchedulerOutput;
  setConfig(next: Partial<SchedulerConfig>): void;
  getConfig(): SchedulerConfig;
}

// ---------- factory ----------

interface PrecomputedChunk {
  readonly id: string;
  readonly bounds_sphere: ShlsSphere;
  readonly aabb: ShlsAabb;
  /** Available LOD ids for this chunk, sorted ascending (coarsest → finest). */
  readonly available_lods: readonly number[];
  /** Average bytes per LOD variant — used to size the bandwidth-budgeted queue. */
  readonly avg_bytes_per_variant: number;
  /**
   * Per-LOD geometric-error override (lod_id → metres). Pulled
   * from the v0.2 `geometric_error` field on variants. Empty map means
   * "fall back to the ladder's geometric_error_m for every LOD".
   */
  readonly geometric_error_override: ReadonlyMap<number, number>;
  /** v0.2 mean opacity; undefined if the manifest didn't ship it. */
  readonly mean_opacity?: number;
}

export function createShlsScheduler(
  manifest: ShlsManifest,
  config?: Partial<SchedulerConfig>,
): ShlsScheduler {
  // Precedence (low → high): factory defaults → manifest.config → explicit
  // SchedulerConfig override. The manifest layer lets per-arena tuning ride
  // alongside the assets; the explicit override lets callers force-override
  // either source (URL-param testing, ablation runs, etc.).
  const manifestCfg = manifestConfigToSchedulerCfg(manifest.config);
  let cfg: SchedulerConfig = {
    ...DEFAULT_SCHEDULER_CONFIG,
    ...manifestCfg,
    ...config,
  };
  const ladder: readonly ShlsLodEntry[] = [...manifest.lod_ladder].sort(
    (a, b) => a.id - b.id,
  );
  const max_lod_id = ladder.length > 0 ? ladder[ladder.length - 1].id : 0;
  const chunks: readonly PrecomputedChunk[] = manifest.chunks.map((c) => {
    const lods = c.variants.map((v) => v.lod).sort((a, b) => a - b);
    const totalBytes = c.variants.reduce((acc, v) => {
      // Files mode carries `bytes`; byterange mode carries `byte_range.length`.
      if ('bytes' in v && typeof v.bytes === 'number') return acc + v.bytes;
      if ('byte_range' in v) return acc + v.byte_range.length;
      return acc;
    }, 0);
    const avg = lods.length > 0 ? totalBytes / lods.length : 0;
    const geoOverride = new Map<number, number>();
    let maxOpacity: number | undefined;
    for (const v of c.variants) {
      // v0.2 per-variant geometric_error, if shipped.
      const ge = (v as { geometric_error?: number }).geometric_error;
      if (typeof ge === 'number' && ge > 0) geoOverride.set(v.lod, ge);
      // v0.2 per-variant mean_opacity → chunk-level is the max across LODs
      // (a chunk's "visibility character" — if any LOD is fully opaque the
      // chunk is worth fetching).
      const mo = (v as { mean_opacity?: number }).mean_opacity;
      if (typeof mo === 'number') {
        maxOpacity = maxOpacity === undefined ? mo : Math.max(maxOpacity, mo);
      }
    }
    // Chunk-level mean_opacity fallback (test fixtures + early v0.2 producers
    // that emit chunk-level rather than per-variant).
    if (maxOpacity === undefined) {
      const cmo = (c as { mean_opacity?: number }).mean_opacity;
      if (typeof cmo === 'number') maxOpacity = cmo;
    }
    return {
      id: c.id,
      bounds_sphere: c.bounds_sphere,
      aabb: c.aabb,
      available_lods: lods,
      avg_bytes_per_variant: avg,
      geometric_error_override: geoOverride,
      mean_opacity: maxOpacity,
    };
  });
  const avgBytesAcrossManifest = computeAvgBytes(chunks);

  return {
    tick(input: SchedulerInput): SchedulerOutput {
      return tickImpl(chunks, ladder, max_lod_id, cfg, avgBytesAcrossManifest, input);
    },
    setConfig(next: Partial<SchedulerConfig>): void {
      cfg = { ...cfg, ...next };
    },
    getConfig(): SchedulerConfig {
      return { ...cfg };
    },
  };
}

// ---------- core tick ----------

interface ScoredRequest {
  readonly chunk_id: string;
  readonly target_lod: number;
  readonly score: number;
  readonly reason: ChunkRequestReason;
}

function tickImpl(
  chunks: readonly PrecomputedChunk[],
  ladder: readonly ShlsLodEntry[],
  max_lod_id: number,
  cfg: SchedulerConfig,
  avgBytes: number,
  input: SchedulerInput,
): SchedulerOutput {
  if (ladder.length === 0) {
    return { requests: [], evictions: [], horizon_rejected: 0, prefetch_dispatched: 0 };
  }

  const viewport_h = input.viewport_height_px ?? input.pixel_density;
  const fov_y = input.fov_y_rad ?? input.camera.fov_y_rad;
  const sse_target = input.sse_target_px ?? cfg.sse_target_px;
  const foveation_exp = input.foveation_exponent ?? cfg.foveation_exponent;

  const planes = buildFrustumPlanes(input.camera);
  const cone_axis = computeConeAxis(input.camera.forward, input.velocity);
  const cone_half_angle_rad = Math.min(
    (45 * Math.PI) / 180,
    fov_y / 2 + (cfg.prefetch_cone_extra_deg * Math.PI) / 180,
  );
  const cone_height = magnitude(input.velocity) * cfg.prefetch_horizon_seconds;

  const all_scores = new Map<string, number>(); // chunk_id → score (for eviction)
  const candidates: ScoredRequest[] = [];
  // Per-tick horizon rejection counter — surfaced via SchedulerOutput so the
  // chunk-manager's `[shls-tick]` summary can show `horizon-rejected=N`. We
  // count each chunk dropped by the per-LOD MAX_FETCH_DISTANCE gate at most
  // once per tick (one chunk = one decision).
  let horizon_rejected = 0;

  for (const chunk of chunks) {
    if (chunk.available_lods.length === 0) continue;

    const d_raw = distancePointToSphereSurface(input.camera.position, chunk.bounds_sphere);
    // Tiny epsilon so a chunk that engulfs the camera doesn't divide-by-zero
    // the SSE formula. Inside-the-chunk distance is meaningless anyway —
    // foveation + frustum carry the score there.
    const d = Math.max(d_raw, 0.01);

    const in_frustum = frustumIntersectsSphere(planes, chunk.bounds_sphere);
    const in_cone =
      !in_frustum &&
      cone_height > 0 &&
      coneIntersectsSphere(
        input.camera.position,
        cone_axis,
        cone_half_angle_rad,
        cone_height,
        chunk.bounds_sphere,
      );

    let in_frustum_mul = 0;
    if (in_frustum) in_frustum_mul = cfg.in_frustum_multiplier;
    else if (in_cone) in_frustum_mul = cfg.in_cone_multiplier;

    // Ideal LOD by SSE target. Use this chunk's geometric_error override map
    // if v0.2 supplied one; otherwise fall back to the ladder.
    //
    // Hysteresis: when this chunk already has a *loaded* LOD (active >= 0,
    // not the -1 "loading" sentinel), use the hysteretic selector — keeps
    // the existing LOD inside a ±deadband around `sse_target × upgrade/
    // downgrade_ratio` (default 1.5× / 0.5× = 3× hysteresis band). Cold-
    // start (no current LOD) falls back to the standard ideal selection.
    const cur_for_hys =
      input.active_chunks.get(chunk.id);
    const has_loaded_for_hys =
      cur_for_hys !== undefined && cur_for_hys >= 0;
    const geom_override =
      chunk.geometric_error_override.size > 0
        ? chunk.geometric_error_override
        : undefined;
    const ideal_target = has_loaded_for_hys
      ? selectTargetLodHysteretic(
          ladder,
          d,
          fov_y,
          viewport_h,
          sse_target,
          cur_for_hys as number,
          geom_override,
          cfg.hysteresis_upgrade_ratio,
          cfg.hysteresis_downgrade_ratio,
        )
      : selectTargetLod(
          ladder,
          d,
          fov_y,
          viewport_h,
          sse_target,
          geom_override,
        );
    // Out-of-frustum-in-cone: clamp desired to max_lod_id - 1. Prefetch
    // shouldn't fight visible chunks for bandwidth at the finest tier.
    const cone_clamped_target =
      !in_frustum && in_cone && max_lod_id > 0
        ? Math.min(ideal_target, max_lod_id - 1)
        : ideal_target;
    const target_lod = clampToAvailableLod(cone_clamped_target, chunk.available_lods);

    // Horizon gate (km-scale streaming): drop chunks whose camera-to-surface
    // distance exceeds the per-LOD `max_fetch_distance` for the candidate
    // target LOD. Runs BEFORE candidates.push so distant chunks never
    // compete for the bandwidth-budgeted concurrency cap. Default config
    // ships an empty per-LOD map + Infinity default, so back-compat callers
    // see zero behaviour change. Eviction continues to use the live
    // `all_scores` map; rejected chunks score 0 so they sort to the front
    // of the eviction list if they were previously loaded.
    const horizon =
      cfg.max_fetch_distance_by_lod.get(target_lod) ?? cfg.max_fetch_distance_default;
    if (Number.isFinite(horizon) && d > horizon) {
      all_scores.set(chunk.id, 0);
      horizon_rejected += 1;
      continue;
    }

    const active_lod_raw = input.active_chunks.get(chunk.id);
    const has_loaded = active_lod_raw !== undefined && active_lod_raw >= 0;
    const active_lod = has_loaded ? (active_lod_raw as number) : -1;

    // Compute the SSE for the LOD we'd actually pick — that's the priority unit.
    const ge_for_target =
      chunk.geometric_error_override.get(target_lod) ??
      lookupLadderError(ladder, target_lod);
    const sse_at_target = ssePixels(ge_for_target, d, fov_y, viewport_h);

    // Foveation off camera forward. Vector camera→chunk-center.
    const to_center: Vec3 = [
      chunk.bounds_sphere.center[0] - input.camera.position[0],
      chunk.bounds_sphere.center[1] - input.camera.position[1],
      chunk.bounds_sphere.center[2] - input.camera.position[2],
    ];
    // In-frustum chunks are exempt: see `foveate_in_frustum`. Everything the
    // camera can actually see competes on SSE alone, so the periphery refines
    // alongside the centre instead of behind it.
    const fov_mul =
      in_frustum && !cfg.foveate_in_frustum
        ? 1
        : foveationFactor(input.camera.forward, to_center, foveation_exp);

    let score = sse_at_target * fov_mul * in_frustum_mul;

    // Mean-opacity gate: gauze-thin chunks aren't worth bandwidth.
    if (
      chunk.mean_opacity !== undefined &&
      chunk.mean_opacity < cfg.mean_opacity_floor
    ) {
      score = 0;
    }

    all_scores.set(chunk.id, score);

    const needs_request = score > 0 && (!has_loaded || active_lod !== target_lod);
    if (!needs_request) continue;

    const reason: ChunkRequestReason = pickReason(in_frustum, in_cone, has_loaded, active_lod, target_lod);
    candidates.push({ chunk_id: chunk.id, target_lod, score, reason });
  }

  // Sort by score descending.
  candidates.sort((a, b) => b.score - a.score);

  // Bandwidth-budgeted queue cap: leave at most cfg.queue_seconds of work outstanding.
  // Also clamp to cfg.max_concurrent_requests after subtracting in-flight.
  const queue_cap_by_bw =
    avgBytes > 0
      ? Math.floor((input.budget.bandwidth_bps * cfg.queue_seconds) / avgBytes)
      : candidates.length;
  const real_slot_budget = Math.max(
    0,
    Math.min(
      queue_cap_by_bw,
      cfg.max_concurrent_requests - input.budget.in_flight_count,
    ),
  );
  // Real-camera requests get first dibs on the slot budget.
  const real_requests = candidates.slice(0, real_slot_budget);

  // ── Predictive prefetch pass (opt-in) ─────────────────────────────────
  // Runs a second scoring pass with the camera position extrapolated by
  // `velocity * prefetch_lead_seconds`. Cull check stays on the REAL camera
  // (mispredictions can't make a visible chunk silently disappear); only
  // the scoring distance + horizon test shift to the virtual position.
  //
  // Disabled when prefetch_lead_seconds <= 0 (the back-compat default) —
  // ensures legacy callers see the exact pre-prefetch SchedulerOutput.
  const prefetch_candidates: ScoredRequest[] = [];
  if (
    cfg.prefetch_lead_seconds > 0 &&
    magnitude(input.velocity) > 0
  ) {
    const virtual_pos: Vec3 = [
      input.camera.position[0] + input.velocity[0] * cfg.prefetch_lead_seconds,
      input.camera.position[1] + input.velocity[1] * cfg.prefetch_lead_seconds,
      input.camera.position[2] + input.velocity[2] * cfg.prefetch_lead_seconds,
    ];
    // Real-camera request set — used to dedupe; a chunk already queued by
    // the real pass should never get a duplicate prefetch entry (prefetch
    // is "warm chunks the real pass missed", not "second copy of the same
    // chunk at lower priority").
    const real_request_ids = new Set(real_requests.map((c) => c.chunk_id));
    for (const chunk of chunks) {
      if (chunk.available_lods.length === 0) continue;
      if (real_request_ids.has(chunk.id)) continue;

      const d_raw_v = distancePointToSphereSurface(virtual_pos, chunk.bounds_sphere);
      const d_v = Math.max(d_raw_v, 0.01);

      // Pick a candidate target LOD using the virtual distance. We don't
      // run hysteresis here — prefetch is cold-start by nature (it's
      // chunks the real camera doesn't currently render).
      const geom_override_v =
        chunk.geometric_error_override.size > 0
          ? chunk.geometric_error_override
          : undefined;
      const ideal_target_v = selectTargetLod(
        ladder,
        d_v,
        fov_y,
        viewport_h,
        sse_target,
        geom_override_v,
      );
      const target_lod_v = clampToAvailableLod(ideal_target_v, chunk.available_lods);

      // Horizon gate with the extra-distance budget. Same semantics as the
      // real pass but the cap is `horizon + prefetch_max_extra_distance`.
      // Lets a fast-moving camera warm chunks just past today's horizon
      // without going wild on km-scale.
      const horizon_v =
        cfg.max_fetch_distance_by_lod.get(target_lod_v) ?? cfg.max_fetch_distance_default;
      const horizon_capped = Number.isFinite(horizon_v)
        ? (horizon_v as number) + cfg.prefetch_max_extra_distance
        : Infinity;
      if (Number.isFinite(horizon_capped) && d_v > horizon_capped) continue;

      // Skip chunks already at the target LOD (real-camera pass already
      // decided no upgrade was needed; prefetch shouldn't re-queue them).
      const active_lod_raw_v = input.active_chunks.get(chunk.id);
      const has_loaded_v = active_lod_raw_v !== undefined && active_lod_raw_v >= 0;
      if (has_loaded_v && (active_lod_raw_v as number) === target_lod_v) continue;

      // Score the prefetch candidate. SSE × foveation against the VIRTUAL
      // camera — measures "how badly will I need this in N seconds".
      // Foveation uses the real camera's forward vector (the assumption is
      // the heading is roughly stable over the lead window).
      const ge_for_target_v =
        chunk.geometric_error_override.get(target_lod_v) ??
        lookupLadderError(ladder, target_lod_v);
      const sse_at_target_v = ssePixels(ge_for_target_v, d_v, fov_y, viewport_h);
      const to_center_v: Vec3 = [
        chunk.bounds_sphere.center[0] - virtual_pos[0],
        chunk.bounds_sphere.center[1] - virtual_pos[1],
        chunk.bounds_sphere.center[2] - virtual_pos[2],
      ];
      const fov_mul_v = foveationFactor(input.camera.forward, to_center_v, foveation_exp);

      let score_v = sse_at_target_v * fov_mul_v * cfg.prefetch_priority_multiplier;
      if (
        chunk.mean_opacity !== undefined &&
        chunk.mean_opacity < cfg.mean_opacity_floor
      ) {
        score_v = 0;
      }
      if (score_v <= 0) continue;

      prefetch_candidates.push({
        chunk_id: chunk.id,
        target_lod: target_lod_v,
        score: score_v,
        reason: 'prefetch',
      });
    }
    prefetch_candidates.sort((a, b) => b.score - a.score);
  }

  // Spare-slot allocator: real requests get up to `real_slot_budget`
  // slots; only LEFTOVER slots go to prefetch. A real-pass that fills
  // the budget leaves prefetch=0 entirely.
  const prefetch_slot_budget = Math.max(0, real_slot_budget - real_requests.length);
  const prefetch_requests = prefetch_candidates.slice(0, prefetch_slot_budget);

  const final_requests: ChunkRequest[] = [
    ...real_requests.map<ChunkRequest>((c) => ({
      chunk_id: c.chunk_id,
      target_lod: c.target_lod,
      priority: c.score,
      reason: c.reason,
    })),
    ...prefetch_requests.map<ChunkRequest>((c) => ({
      chunk_id: c.chunk_id,
      target_lod: c.target_lod,
      priority: c.score,
      reason: c.reason,
    })),
  ];

  // Eviction: when GPU bytes used > cap × eviction_trigger_fraction, emit
  // active chunks in score-ascending order. Caller drops until under cap
  // using its per-chunk byte tracker.
  const evictions: string[] = [];
  const trigger = input.budget.gpu_bytes_cap * cfg.eviction_trigger_fraction;
  if (input.budget.gpu_bytes_used > trigger) {
    const active_sorted = [...input.active_chunks.keys()]
      .filter((id) => all_scores.has(id))
      .map((id) => ({ id, score: all_scores.get(id) as number }))
      .sort((a, b) => a.score - b.score);
    for (const { id } of active_sorted) {
      evictions.push(id);
    }
  }

  return {
    requests: final_requests,
    evictions,
    horizon_rejected,
    prefetch_dispatched: prefetch_requests.length,
  };
}

// ---------- internal helpers ----------

function pickReason(
  in_frustum: boolean,
  in_cone: boolean,
  has_loaded: boolean,
  active_lod: number,
  target_lod: number,
): ChunkRequestReason {
  if (in_frustum) return 'in_frustum';
  if (in_cone) return 'in_cone';
  if (has_loaded) {
    if (target_lod > active_lod) return 'lod_upgrade';
    if (target_lod < active_lod) return 'lod_downgrade';
  }
  return 'prefetch';
}

function clampToAvailableLod(ideal: number, available: readonly number[]): number {
  if (available.includes(ideal)) return ideal;
  // Prefer the highest available LOD that's ≤ ideal (don't over-fetch quality).
  let best: number | undefined;
  for (const lod of available) {
    if (lod <= ideal && (best === undefined || lod > best)) best = lod;
  }
  if (best !== undefined) return best;
  // No LOD ≤ ideal → fall back to the lowest available (chunk is sparser than we wanted).
  return available[0];
}

function lookupLadderError(ladder: readonly ShlsLodEntry[], lod_id: number): number {
  for (const e of ladder) if (e.id === lod_id) return e.geometric_error_m;
  // Fallback: use the finest entry's error so SSE stays finite.
  return ladder[ladder.length - 1].geometric_error_m;
}

function computeConeAxis(forward: Vec3, velocity: Vec3): Vec3 {
  const v_mag = magnitude(velocity);
  const fwd_n = normalize(forward);
  if (v_mag === 0) return fwd_n;
  const v_n: Vec3 = [velocity[0] / v_mag, velocity[1] / v_mag, velocity[2] / v_mag];
  return normalize([fwd_n[0] + v_n[0], fwd_n[1] + v_n[1], fwd_n[2] + v_n[2]]);
}

/**
 * Translate the manifest-side `config` block (string-keyed LOD map) into the
 * scheduler-side `SchedulerConfig` shape (number-keyed Map). Returns a
 * partial so the factory can layer it on top of the factory defaults and
 * under the explicit caller override. A missing or empty block → empty
 * partial (no behaviour change vs pre-v0.2).
 */
function manifestConfigToSchedulerCfg(
  mc: ShlsManifestConfig | undefined,
): Partial<SchedulerConfig> {
  if (!mc) return {};
  // Build a mutable object then narrow on return — Partial<SchedulerConfig>
  // inherits the readonly modifiers from the source interface, which makes
  // direct property assignment a compile error.
  const out: {
    max_fetch_distance_by_lod?: ReadonlyMap<number, number>;
    max_fetch_distance_default?: number;
    prefetch_lead_seconds?: number;
    prefetch_priority_multiplier?: number;
    prefetch_max_extra_distance?: number;
  } = {};
  if (mc.max_fetch_distance_by_lod) {
    const m = new Map<number, number>();
    for (const [k, v] of Object.entries(mc.max_fetch_distance_by_lod)) {
      const lod = Number(k);
      if (Number.isInteger(lod) && lod >= 0 && Number.isFinite(v) && v > 0) {
        m.set(lod, v);
      }
    }
    out.max_fetch_distance_by_lod = m;
  }
  if (typeof mc.max_fetch_distance_default === 'number' && mc.max_fetch_distance_default > 0) {
    out.max_fetch_distance_default = mc.max_fetch_distance_default;
  }
  if (
    typeof mc.prefetch_lead_seconds === 'number' &&
    Number.isFinite(mc.prefetch_lead_seconds) &&
    mc.prefetch_lead_seconds >= 0
  ) {
    out.prefetch_lead_seconds = mc.prefetch_lead_seconds;
  }
  if (
    typeof mc.prefetch_priority_multiplier === 'number' &&
    Number.isFinite(mc.prefetch_priority_multiplier) &&
    mc.prefetch_priority_multiplier >= 0
  ) {
    out.prefetch_priority_multiplier = mc.prefetch_priority_multiplier;
  }
  if (
    typeof mc.prefetch_max_extra_distance === 'number' &&
    Number.isFinite(mc.prefetch_max_extra_distance) &&
    mc.prefetch_max_extra_distance >= 0
  ) {
    out.prefetch_max_extra_distance = mc.prefetch_max_extra_distance;
  }
  return out;
}

function computeAvgBytes(chunks: readonly PrecomputedChunk[]): number {
  if (chunks.length === 0) return 0;
  let total = 0;
  let count = 0;
  for (const c of chunks) {
    if (c.avg_bytes_per_variant > 0) {
      total += c.avg_bytes_per_variant;
      count += 1;
    }
  }
  return count > 0 ? total / count : 0;
}

// ---------- velocity tracker ----------

/**
 * Smoothed per-frame velocity from successive camera positions. Engine-agnostic
 * (operates on plain Vec3 tuples). Use the EMA `alpha` to balance lag vs noise:
 * lower α = smoother but laggier, higher α = snappier but noisier.
 *
 * Usage:
 *   const tracker = new VelocityTracker(0.3);
 *   // each frame:
 *   const v = tracker.update(camera.position, dt_seconds);
 *   // → feed v into SchedulerInput.velocity
 */
export class VelocityTracker {
  private last_position: Vec3 | null = null;
  private smoothed: Vec3 = [0, 0, 0];

  constructor(private readonly alpha: number = 0.3) {
    if (alpha <= 0 || alpha > 1) {
      throw new RangeError(`VelocityTracker alpha must be in (0, 1], got ${alpha}`);
    }
  }

  update(position: Vec3, dt_seconds: number): Vec3 {
    if (this.last_position !== null && dt_seconds > 0) {
      const raw: Vec3 = [
        (position[0] - this.last_position[0]) / dt_seconds,
        (position[1] - this.last_position[1]) / dt_seconds,
        (position[2] - this.last_position[2]) / dt_seconds,
      ];
      const a = this.alpha;
      this.smoothed = [
        this.smoothed[0] * (1 - a) + raw[0] * a,
        this.smoothed[1] * (1 - a) + raw[1] * a,
        this.smoothed[2] * (1 - a) + raw[2] * a,
      ];
    }
    this.last_position = [position[0], position[1], position[2]];
    return this.smoothed;
  }

  get velocity(): Vec3 {
    return this.smoothed;
  }

  reset(): void {
    this.last_position = null;
    this.smoothed = [0, 0, 0];
  }
}

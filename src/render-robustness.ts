// SHLS render-robustness helpers — pure functions extracted from the
// chunk-manager so they can be exercised in isolation by unit tests.
//
// SCOPE
//   This file is the testable spine for the four robustness contracts:
//
//     1. Two-state          (current vs pending — atomic swap, never null current)
//     2. Root residency     (parentChunkId === null → coarsest LOD pinned)
//     3. Opacity fade       (new entity 0 → 1 over FADE_FRAMES)
//     4. Hold-N eviction    (out-of-frustum held EVICT_HOLD_FRAMES before disable)
//
//   The chunk-manager wires these to PlayCanvas (entities, frustum, prerender);
//   the math + state-machine transitions live here so they're framework-free
//   and Playwright-runner-compatible without spinning up a GPU.
//
// v0.2 fields
//   `parentChunkId` and `meanOpacity` are reserved fields in the v0.2 chunk
//   schema. v0.1 manifests don't carry them, so the chunk-manager populates
//   `parentChunkId === null` (every chunk is a root) and leaves `meanOpacity`
//   undefined until the spec ships. Callers MUST treat both as Maybe-typed.

/** Number of frames over which a freshly-loaded entity fades from 0 → 1.
 *  ≈ 8 frames at 60 fps = ~133 ms. Matches the temporal-blend window the
 *  monolith-path used to handle with a 100 ms setTimeout. */
export const FADE_FRAMES = 8;

/** Number of out-of-frustum frames after which a chunk's upgraded (non-root)
 *  variant is disabled. Re-entry cancels the timer. ≈ 30 frames at 60 fps =
 *  500 ms — long enough to ride out frustum jitter from a head-turn, short
 *  enough to free GPU budget when the user actually walked away. */
export const EVICT_HOLD_FRAMES = 30;

/** Fetch retry schedule (ms) for a failed variant load. Indexed by attempt
 *  count: attempts 1, 2, 3 wait the corresponding delay before retrying.
 *  After all three fail, the chunk-manager falls back to the parent's
 *  variant (scheduler agent's parentChunkId), and if that also fails it
 *  freezes the stale `current`. */
export const RETRY_BACKOFF_MS: readonly number[] = [250, 750, 2000];

/** Compute the alpha (0..1) for an entity that started fading-in `frames`
 *  ago. Clamped to [0, 1]. */
export function fadeAlpha(framesSinceStart: number, fadeFrames = FADE_FRAMES): number {
  if (framesSinceStart <= 0) return 0;
  if (framesSinceStart >= fadeFrames) return 1;
  return framesSinceStart / fadeFrames;
}

/** True when the new entity has finished fading in and the old can be
 *  destroyed. The chunk-manager destroys on frame `FADE_FRAMES + 1` so the
 *  fully-opaque frame is rendered with both entities visible (defensive: no
 *  hole if the destroy runs slightly early). */
export function fadeIsComplete(framesSinceStart: number, fadeFrames = FADE_FRAMES): boolean {
  return framesSinceStart > fadeFrames;
}

/** Minimal child-state shape consumed by `anyChildLoadingOrLoaded`. Kept
 *  structurally typed so the chunk-manager's full `ChunkState` (a class with
 *  many fields) satisfies it without an explicit cast, and so unit tests can
 *  feed in plain object literals. */
export interface SupersedeChildLike {
  readonly current: unknown | null;
  readonly pending: { readonly attached: boolean } | null;
}

/** Mixed-LOD-depth supersede predicate. A parent chunk's volume is covered
 *  by a child variant as soon as that child has EITHER a resident `current`
 *  OR a `pending` entity that has been attached to the scene graph (already
 *  fading in over FADE_FRAMES — render-equivalent to "about to be resident").
 *
 *  Replaces the older "ALL children resident" gate. Two regressions that
 *  motivated the swap:
 *    1. Partial-residency double-draw — with the ALL-gate, a parent with
 *       4 of 5 children loaded stayed at full opacity and drew over those
 *       4 children in the slicer's non-strict octree overlap zone.
 *    2. Fade-window race — the ALL-gate counted only `current`, so the
 *       last child being mid-fade-in (`pending.attached` true, `current`
 *       still null) kept the parent fully visible for FADE_FRAMES while
 *       (n-1) earlier children were already opaque.
 *
 *  Returns false when `children` is empty. Pre-check `children.length > 0`
 *  in the caller to short-circuit. */
export function anyChildLoadingOrLoaded(
  children: readonly SupersedeChildLike[],
): boolean {
  for (const c of children) {
    if (c.current != null) return true;
    if (c.pending?.attached) return true;
  }
  return false;
}

/** Hold-N eviction decision. Returns true when the chunk's `current` entity
 *  should be disabled (or destroyed, if not a root variant). The chunk-manager
 *  feeds in the per-frame frustum-membership flag; this function does the
 *  state-machine bookkeeping.
 *
 *  The state object is mutated in place — the chunk-manager keeps one per
 *  chunk and threads it through `cullStep` every prerender.
 */
export interface CullState {
  /** Frame index of the most recent in-frustum sighting, or -1 if never. */
  lastInFrustumFrame: number;
}

/** Axis-aligned bounding box for the Hi-Z occlusion test. World-space; the
 *  AABB corners are projected via the supplied view-projection matrix. */
export interface CullAabb {
  readonly min: readonly [number, number, number];
  readonly max: readonly [number, number, number];
}

/** Screen-space rect in NDC units (each axis in [-1, 1] before sampler maps
 *  to texture coordinates). The sampler is responsible for clamping to its
 *  Hi-Z mip chain's texel grid. */
export interface ScreenRect {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
}

/** Optional Hi-Z occlusion test. The chunk-manager builds this on each tick
 *  when a Hi-Z pyramid is available; the test mocks it with a closed-over
 *  function so we don't need a real GPU.
 *
 *  - `aabb`: chunk's world-space AABB (typically derived from BoundingSphere).
 *  - `sampleAabbDepth`: caller-supplied sampler that returns the MAX depth
 *    (standard-Z) or MIN depth (reverse-Z) inside the supplied screen rect
 *    at an appropriate Hi-Z mip level.
 *  - `viewProjection`: column-major 4×4. Multiplied as `M·v` for the corner
 *    projection (i.e., `clip = viewProjection · world`, standard convention).
 *  - `viewportWidth`/`viewportHeight`: in pixels; reserved for callers that
 *    want pixel-space rects. The default cullStep uses NDC directly via
 *    `screenRect` and lets the sampler do its own pixel mapping — these
 *    fields are forwarded so the sampler can pick the right mip.
 *  - `useReverseZ`: flips the comparison so the test works under reverse-Z.
 */
export interface HiZCullOpts {
  readonly aabb: CullAabb;
  readonly sampleAabbDepth: (screenRect: ScreenRect) => number;
  readonly viewProjection: Float32Array;
  readonly viewportWidth: number;
  readonly viewportHeight: number;
  readonly useReverseZ?: boolean;
  /** Numerical slack on the depth compare — standard-Z occludes when
   *  `aabbNearDepth > hizMaxDepth + epsilon`. Defaults to 1e-4, which is
   *  tight enough to reject only chunks that are clearly behind closer
   *  geometry without flickering at the boundary. */
  readonly epsilon?: number;
}

/** Defensive epsilon for the Hi-Z compare. Single source of truth so the
 *  test and prod paths can't drift. */
export const HIZ_DEPTH_EPSILON = 1e-4;

/**
 * Project the AABB's 8 corners through `viewProjection` and return the
 * tight NDC-space bounding rect + the near-depth (closest corner) in NDC z.
 *
 * - If ANY corner has clip-space w ≤ 0 (corner behind the near plane), the
 *   AABB straddles the camera plane and the Hi-Z test cannot be performed
 *   safely — returns `null`. Callers MUST treat null as "skip Hi-Z, leave
 *   the frustum result alone".
 * - The returned rect is in NDC ([-1, 1] on both axes). Each axis is
 *   clamped to that range so a partially off-screen AABB samples only the
 *   on-screen footprint.
 * - `nearDepth` is the SMALLEST projected z (= closest to camera) under
 *   standard-Z. Under reverse-Z it's the LARGEST projected z (= closest).
 *   Callers compare this to the Hi-Z sample to decide occlusion.
 *
 * Pure function, exported for direct testing.
 */
export function projectAabbToScreen(
  aabb: CullAabb,
  viewProjection: Float32Array,
  useReverseZ = false,
): { rect: ScreenRect; nearDepth: number } | null {
  // Build the 8 corners. Order doesn't matter — we just need the projection
  // bounds. Pre-allocate via const literals to keep the GC quiet on the
  // hot per-frame path.
  const corners: ReadonlyArray<readonly [number, number, number]> = [
    [aabb.min[0], aabb.min[1], aabb.min[2]],
    [aabb.max[0], aabb.min[1], aabb.min[2]],
    [aabb.min[0], aabb.max[1], aabb.min[2]],
    [aabb.max[0], aabb.max[1], aabb.min[2]],
    [aabb.min[0], aabb.min[1], aabb.max[2]],
    [aabb.max[0], aabb.min[1], aabb.max[2]],
    [aabb.min[0], aabb.max[1], aabb.max[2]],
    [aabb.max[0], aabb.max[1], aabb.max[2]],
  ];

  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  // Standard-Z: track the minimum z (nearest corner). Reverse-Z: maximum.
  let nearDepth = useReverseZ ? -Infinity : Infinity;

  // Column-major mat4 layout: m[col*4 + row]. clip = M·v means
  //   clip.x = m[0]*v.x + m[4]*v.y + m[8]*v.z  + m[12]
  //   clip.y = m[1]*v.x + m[5]*v.y + m[9]*v.z  + m[13]
  //   clip.z = m[2]*v.x + m[6]*v.y + m[10]*v.z + m[14]
  //   clip.w = m[3]*v.x + m[7]*v.y + m[11]*v.z + m[15]
  const m = viewProjection;
  for (let i = 0; i < corners.length; i++) {
    const v = corners[i];
    const x = m[0] * v[0] + m[4] * v[1] + m[8] * v[2] + m[12];
    const y = m[1] * v[0] + m[5] * v[1] + m[9] * v[2] + m[13];
    const z = m[2] * v[0] + m[6] * v[1] + m[10] * v[2] + m[14];
    const w = m[3] * v[0] + m[7] * v[1] + m[11] * v[2] + m[15];

    // Behind the near plane → defensive skip. The Hi-Z test is only
    // well-defined when the entire AABB projects to the front of the
    // camera; a straddling AABB needs near-plane clipping to test
    // correctly, and we'd rather over-render for one frame than incorrectly
    // hide a chunk the user is driving INTO.
    if (w <= 0) return null;

    const ndcX = x / w;
    const ndcY = y / w;
    const ndcZ = z / w;
    if (ndcX < minX) minX = ndcX;
    if (ndcY < minY) minY = ndcY;
    if (ndcX > maxX) maxX = ndcX;
    if (ndcY > maxY) maxY = ndcY;
    if (useReverseZ) {
      if (ndcZ > nearDepth) nearDepth = ndcZ;
    } else {
      if (ndcZ < nearDepth) nearDepth = ndcZ;
    }
  }

  // Clamp the screen rect to NDC bounds — partial off-screen AABBs sample
  // only the on-screen portion. The sampler treats an empty rect (after
  // clamping) as "not occluded" by convention.
  if (minX < -1) minX = -1;
  if (minY < -1) minY = -1;
  if (maxX > 1) maxX = 1;
  if (maxY > 1) maxY = 1;

  return { rect: { minX, minY, maxX, maxY }, nearDepth };
}

/**
 * Hi-Z occlusion test. Returns true when the AABB is fully behind closer
 * geometry sampled from the Hi-Z pyramid.
 *
 * Defensive: returns false (NOT occluded) if any corner is behind the
 * camera plane (`projectAabbToScreen` returns null).
 *
 * Pure function — the chunk-manager wraps this inside `cullStep` via the
 * optional `hiz` opt, but it's exported so tests can drive it directly.
 */
export function isAabbOccludedByHiZ(opts: HiZCullOpts): boolean {
  const projected = projectAabbToScreen(opts.aabb, opts.viewProjection, opts.useReverseZ);
  if (!projected) return false;
  const { rect, nearDepth } = projected;
  // Empty rect (clipped to nothing) — treat as not occluded.
  if (rect.maxX <= rect.minX || rect.maxY <= rect.minY) return false;
  const hizDepth = opts.sampleAabbDepth(rect);
  const epsilon = opts.epsilon ?? HIZ_DEPTH_EPSILON;
  if (opts.useReverseZ) {
    // Reverse-Z: 1=near, 0=far. AABB is occluded iff its closest corner
    // (largest z) is STRICTLY LESS than the sampled depth (which represents
    // the closest visible surface in that rect — min reduction). Slack on
    // the same side as standard-Z to absorb FP rounding.
    return nearDepth + epsilon < hizDepth;
  }
  // Standard-Z: 0=near, 1=far. AABB is occluded iff its closest corner
  // (smallest z) is STRICTLY GREATER than the sampled depth (which
  // represents the farthest visible surface in that rect — max reduction).
  return nearDepth > hizDepth + epsilon;
}

/**
 * Optional per-call inputs to `cullStep`. Today only carries the Hi-Z
 * occlusion test; future per-chunk culling extensions can land here without
 * breaking the existing call signature.
 */
export interface CullStepOpts {
  /** Hi-Z occlusion test. Omit (or set undefined) to disable Hi-Z culling
   *  entirely — behaviour is then identical to the frustum-only path. */
  readonly hiz?: HiZCullOpts;
}

export function cullStep(
  state: CullState,
  inFrustum: boolean,
  currentFrame: number,
  holdFrames = EVICT_HOLD_FRAMES,
  opts?: CullStepOpts,
): { enabled: boolean; shouldEvict: boolean } {
  // Hi-Z gate: when a chunk passes the frustum test, additionally probe
  // the Hi-Z pyramid. A chunk fully behind closer geometry is treated
  // exactly as if it were out of frustum — hold-N then handles the
  // disable+evict cadence, so a momentarily-occluded chunk doesn't pop
  // out/in across a fast camera pan.
  let effectiveInFrustum = inFrustum;
  if (effectiveInFrustum && opts?.hiz) {
    if (isAabbOccludedByHiZ(opts.hiz)) {
      effectiveInFrustum = false;
    }
  }

  if (effectiveInFrustum) {
    state.lastInFrustumFrame = currentFrame;
    return { enabled: true, shouldEvict: false };
  }
  // Never been seen → keep disabled, no eviction (chunk hasn't entered hold-N).
  if (state.lastInFrustumFrame < 0) {
    return { enabled: false, shouldEvict: false };
  }
  const framesSince = currentFrame - state.lastInFrustumFrame;
  if (framesSince < holdFrames) {
    // Still inside the hold window — keep enabled so a fast head-turn-back
    // doesn't flash the user with a pop-out / pop-in cycle.
    return { enabled: true, shouldEvict: false };
  }
  return { enabled: false, shouldEvict: true };
}

/** Compute the delay (ms) before retry attempt N (1-indexed). Returns null
 *  when all retries are exhausted and the caller should fall through to the
 *  parent-LOD fallback path. */
export function retryDelayMs(attempt: number): number | null {
  if (attempt < 1 || attempt > RETRY_BACKOFF_MS.length) return null;
  return RETRY_BACKOFF_MS[attempt - 1];
}

/** Decide whether the chunk has roots-only state — i.e., its `current` is
 *  pinned to the coarsest LOD and MUST NOT be evicted. v0.1 every chunk is a
 *  root; v0.2 callers pass `parentChunkId !== null` to flag non-roots.
 *
 *  Encapsulated as a function so the chunk-manager's eviction path has one
 *  place to ask "is this chunk pinned?" — keeps the policy auditable.
 */
export function isRootChunk(parentChunkId: string | null | undefined): boolean {
  return parentChunkId === null || parentChunkId === undefined;
}

/** Of a chunk's available LOD IDs, return the coarsest (smallest number).
 *  Returns null if the list is empty. */
export function coarsestLod(lods: readonly number[]): number | null {
  if (lods.length === 0) return null;
  let min = lods[0];
  for (let i = 1; i < lods.length; i++) {
    if (lods[i] < min) min = lods[i];
  }
  return min;
}

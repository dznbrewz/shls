// SHLS scheduler — pure math helpers.
// Spec: SPEC.md §7.3.
//
// Frustum, cone, distance, screen-space-error (Cesium-style), and foveation
// math. All functions are pure (no global state) and operate on plain Vec3
// tuples so they're easy to unit-test without standing up a renderer.

import type { ShlsLodEntry, ShlsSphere, Vec3 } from './types';

// ---------- camera ----------

export interface CameraState {
  readonly position: Vec3;
  /** Unit forward vector. The math normalises internally, so unnormalised is OK. */
  readonly forward: Vec3;
  /** Unit up vector. The math re-orthogonalises against forward. */
  readonly up: Vec3;
  readonly fov_y_rad: number;
  readonly aspect: number;
  readonly near: number;
  readonly far: number;
}

// ---------- frustum ----------

export interface Plane {
  /** Unit-length normal, points INTO the frustum half-space. */
  readonly normal: Vec3;
  /** Plane equation: normal · p + d = 0. Inside the half-space iff normal · p + d > 0. */
  readonly d: number;
}

export type FrustumPlanes = readonly [Plane, Plane, Plane, Plane, Plane, Plane];

export function buildFrustumPlanes(cam: CameraState): FrustumPlanes {
  const fwd = normalize(cam.forward);
  const up0 = normalize(cam.up);
  const right = normalize(cross(fwd, up0));
  // Re-orthogonalise up against (right, fwd) so a slightly off-axis input still works.
  const up = normalize(cross(right, fwd));

  const tan_v = Math.tan(cam.fov_y_rad / 2);
  const tan_h = tan_v * cam.aspect;

  // Near plane: passes through (cam_pos + fwd * near), normal = fwd (into frustum).
  const near_point = add(cam.position, scale(fwd, cam.near));
  const near: Plane = { normal: fwd, d: -dot(fwd, near_point) };

  // Far plane: passes through (cam_pos + fwd * far), normal = -fwd (into frustum).
  const far_point = add(cam.position, scale(fwd, cam.far));
  const far_n = scale(fwd, -1);
  const far: Plane = { normal: far_n, d: -dot(far_n, far_point) };

  // Side planes pass through cam.position. Inward normals derived in spec §7:
  // Left:   inward = normalize( +right + tan_h * fwd)
  // Right:  inward = normalize( -right + tan_h * fwd)
  // Bottom: inward = normalize(   +up  + tan_v * fwd)
  // Top:    inward = normalize(   -up  + tan_v * fwd)
  const left_n = normalize(add(scale(right, +1), scale(fwd, tan_h)));
  const right_n = normalize(add(scale(right, -1), scale(fwd, tan_h)));
  const bottom_n = normalize(add(scale(up, +1), scale(fwd, tan_v)));
  const top_n = normalize(add(scale(up, -1), scale(fwd, tan_v)));

  const left: Plane = { normal: left_n, d: -dot(left_n, cam.position) };
  const right_p: Plane = { normal: right_n, d: -dot(right_n, cam.position) };
  const bottom: Plane = { normal: bottom_n, d: -dot(bottom_n, cam.position) };
  const top: Plane = { normal: top_n, d: -dot(top_n, cam.position) };

  return [near, far, left, right_p, top, bottom];
}

/** Returns true iff the sphere lies entirely on the outside half-space of the plane. */
export function sphereOutsidePlane(plane: Plane, sphere: ShlsSphere): boolean {
  const signed = dot(plane.normal, sphere.center) + plane.d;
  return signed < -sphere.radius;
}

/** Returns true iff the sphere is at least partially inside the frustum. */
export function frustumIntersectsSphere(
  planes: FrustumPlanes,
  sphere: ShlsSphere,
): boolean {
  for (const p of planes) {
    if (sphereOutsidePlane(p, sphere)) return false;
  }
  return true;
}

// ---------- cone (for predictive prefetch) ----------

/**
 * Returns true iff the sphere intersects a finite right circular cone with
 * apex `apex`, axis direction `axis` (unit), half-angle `half_angle_rad`,
 * and height `height`. Conservative: may return true for spheres slightly
 * behind the apex (the apex region acts as a fuzz-ball of radius=sphere.r).
 * For prefetch use that's the right bias — overestimate visibility, never
 * miss a candidate.
 */
export function coneIntersectsSphere(
  apex: Vec3,
  axis: Vec3,
  half_angle_rad: number,
  height: number,
  sphere: ShlsSphere,
): boolean {
  if (height <= 0) return false;

  const to_center: Vec3 = [
    sphere.center[0] - apex[0],
    sphere.center[1] - apex[1],
    sphere.center[2] - apex[2],
  ];
  const along_axis = dot(to_center, axis);

  // Behind apex by more than sphere radius → no intersection.
  if (along_axis + sphere.radius < 0) return false;
  // Past cone height by more than sphere radius → no intersection.
  if (along_axis - sphere.radius > height) return false;

  // Perpendicular distance from sphere center to axis.
  const along_vec: Vec3 = [axis[0] * along_axis, axis[1] * along_axis, axis[2] * along_axis];
  const perp: Vec3 = [
    to_center[0] - along_vec[0],
    to_center[1] - along_vec[1],
    to_center[2] - along_vec[2],
  ];
  const perp_dist = Math.hypot(perp[0], perp[1], perp[2]);

  // Cone radius at this along distance (0 behind the apex).
  const cone_radius_here = Math.tan(half_angle_rad) * Math.max(0, along_axis);

  return perp_dist - sphere.radius <= cone_radius_here;
}

// ---------- distance + screen-space error ----------

/** Surface-to-surface distance from a point to a sphere; 0 if inside. */
export function distancePointToSphereSurface(point: Vec3, sphere: ShlsSphere): number {
  const dx = point[0] - sphere.center[0];
  const dy = point[1] - sphere.center[1];
  const dz = point[2] - sphere.center[2];
  return Math.max(0, Math.hypot(dx, dy, dz) - sphere.radius);
}

/**
 * Cesium-style screen-space error in pixels:
 *
 *   sse_px = geometric_error_m * viewport_height_px / (2 * dist_m * tan(fov_y / 2))
 *
 * Equivalent to a pinhole-camera focal length × angular size of the feature.
 * Returns Infinity at distance ≤ 0 so callers see "every LOD is too coarse"
 * and pick the finest available.
 */
export function ssePixels(
  geometric_error_m: number,
  distance_m: number,
  fov_y_rad: number,
  viewport_height_px: number,
): number {
  if (distance_m <= 0) return Infinity;
  if (geometric_error_m <= 0) return 0;
  const denom = 2 * distance_m * Math.tan(fov_y_rad / 2);
  if (denom <= 0) return Infinity;
  return (geometric_error_m * viewport_height_px) / denom;
}

/**
 * Back-compat alias for the legacy "projected screen-space error" name used
 * by chunk-manager and existing tests. Maps the old (fov, pixel_density) call
 * signature onto the new `ssePixels` formula. `pixel_density` here is the
 * viewport height in physical pixels — same value chunk-manager has always
 * passed.
 */
export function projectedScreenSpaceErrorPx(
  geometric_error_m: number,
  distance_m: number,
  fov_y_rad: number,
  pixel_density: number,
): number {
  return ssePixels(geometric_error_m, distance_m, fov_y_rad, pixel_density);
}

// ---------- foveation ----------

/**
 * Cosine-squared foveation factor. Returns a multiplier in [floor, 1] where
 * the on-axis direction (forward · to_center > 0, parallel) is 1 and the
 * 90°-off direction is `floor`. Behind the camera the cosine goes negative
 * but we still square + floor, so prefetch candidates in the back hemisphere
 * still get a non-zero score (the cone gate decides whether to actually
 * request them).
 *
 *   foveation = max(floor, cos(angle)^exponent)
 *
 * exponent=2 is the spec default. floor=0.1 keeps off-axis chunks alive enough
 * that ordering inside the cone still respects distance.
 */
export function foveationFactor(
  forward: Vec3,
  to_chunk_center: Vec3,
  exponent: number = 2.0,
  floor: number = 0.1,
): number {
  const f = normalize(forward);
  const t_mag = Math.hypot(to_chunk_center[0], to_chunk_center[1], to_chunk_center[2]);
  if (t_mag === 0) return 1; // chunk centre is at camera → fully on-axis.
  const cos_theta = (f[0] * to_chunk_center[0] + f[1] * to_chunk_center[1] + f[2] * to_chunk_center[2]) / t_mag;
  // Negative cos → behind camera. Square clamps sign; the exponent then
  // shapes the falloff. Use cos_theta^exponent with cos clamped to [0, 1]
  // so behind-camera lands at the floor, not at +1.
  const cos_clamped = Math.max(0, cos_theta);
  const raw = Math.pow(cos_clamped, exponent);
  return Math.max(floor, raw);
}

// ---------- LOD selection (Cesium SSE) ----------

/**
 * Pick the COARSEST LOD whose projected SSE is below `sse_target_px`. As LOD
 * id increases, geometric error decreases → projected SSE decreases. So we
 * scan from coarsest to finest (ladder is sorted ascending by id) and return
 * the first one that meets the threshold.
 *
 * If even the coarsest LOD's projected SSE is below target, that's fine — it
 * still meets the target, so use it (saves bandwidth). If even the finest LOD
 * is above target (very close to feature), return the finest available.
 *
 * `geometric_error_override_m` lets the caller supply a per-chunk-per-LOD
 * geometric error (v0.2 `geometric_error` on the variant) in place of the
 * ladder's global entry — pass a `Map<lod_id, error_m>` keyed by ladder LOD id.
 */
export function selectTargetLod(
  ladder: readonly ShlsLodEntry[],
  distance_m: number,
  fov_y_rad: number,
  viewport_height_px: number,
  sse_target_px: number = 1.0,
  geometric_error_override_m?: ReadonlyMap<number, number>,
): number {
  if (ladder.length === 0) {
    throw new Error('selectTargetLod: lod_ladder is empty');
  }
  // Ladder is sorted ascending by id (coarsest first → finest last) by the
  // factory. Walk in that order and return the first LOD whose SSE meets target.
  for (const entry of ladder) {
    const ge =
      geometric_error_override_m?.get(entry.id) ?? entry.geometric_error_m;
    const sse = ssePixels(ge, distance_m, fov_y_rad, viewport_height_px);
    if (sse < sse_target_px) return entry.id;
  }
  // Even the finest LOD doesn't beat the target → pick the finest.
  return ladder[ladder.length - 1].id;
}

/**
 * Hysteretic LOD selection — asymmetric upgrade/downgrade thresholds with
 * a 3× dead-band so a chunk hovering near the SSE boundary stops thrashing.
 *
 * Geometry of the rule (`current_lod` ≠ null):
 *   • `sse_at_current = ssePixels(geom_error_at_current, distance, fov, viewport)`
 *     is what the user currently sees, in perceptual pixels.
 *   • If `sse_at_current > sse_target × upgrade_ratio` (default 1.5×) — too
 *     coarse, the feature looks blocky — upgrade to a finer LOD.
 *     We pick the coarsest available LOD whose SSE is below `sse_target`
 *     (i.e. the standard non-hysteretic ideal).
 *   • If `sse_at_current < sse_target × downgrade_ratio` (default 0.5×) —
 *     overkill detail, wasting bandwidth — downgrade by one ladder step.
 *   • Otherwise stay put. The 1.5× / 0.5× ratios give a 3× hysteresis band
 *     (1.5 / 0.5 = 3) — large enough that SSE jitter from camera-shake
 *     can't trigger spurious swaps.
 *
 * Edge cases:
 *   • `current_lod === undefined / null / not in ladder` — falls back to
 *     `selectTargetLod` (the cold-start path: no prior decision to anchor
 *     hysteresis against).
 *   • At the finest LOD already and SSE still too high — there's no finer
 *     option, return `current_lod`. We never upgrade past the ladder.
 *   • At the coarsest LOD and SSE too low — return `current_lod`. We never
 *     downgrade below the ladder.
 *
 * The `geometric_error_override_m` map mirrors `selectTargetLod`'s API:
 * v0.2 per-variant geometric_error wins over the ladder entry when present.
 */
export function selectTargetLodHysteretic(
  ladder: readonly ShlsLodEntry[],
  distance_m: number,
  fov_y_rad: number,
  viewport_height_px: number,
  sse_target_px: number = 1.0,
  current_lod: number | null | undefined = null,
  geometric_error_override_m?: ReadonlyMap<number, number>,
  upgrade_ratio: number = 1.5,
  downgrade_ratio: number = 0.5,
): number {
  if (ladder.length === 0) {
    throw new Error('selectTargetLodHysteretic: lod_ladder is empty');
  }
  // Find the ladder entry for `current_lod`. Missing → no anchor → fall
  // back to the standard non-hysteretic path. This is what scheduler.ts
  // hits on the first tick after a chunk is registered but before
  // anything has rendered.
  if (current_lod === null || current_lod === undefined) {
    return selectTargetLod(
      ladder,
      distance_m,
      fov_y_rad,
      viewport_height_px,
      sse_target_px,
      geometric_error_override_m,
    );
  }
  const currentIdx = ladder.findIndex((e) => e.id === current_lod);
  if (currentIdx < 0) {
    return selectTargetLod(
      ladder,
      distance_m,
      fov_y_rad,
      viewport_height_px,
      sse_target_px,
      geometric_error_override_m,
    );
  }

  const current_entry = ladder[currentIdx];
  const ge_current =
    geometric_error_override_m?.get(current_entry.id) ??
    current_entry.geometric_error_m;
  const sse_current = ssePixels(
    ge_current,
    distance_m,
    fov_y_rad,
    viewport_height_px,
  );

  const upgrade_threshold = sse_target_px * upgrade_ratio;
  const downgrade_threshold = sse_target_px * downgrade_ratio;

  if (sse_current > upgrade_threshold) {
    // Too coarse — upgrade. Defer to the standard ideal (coarsest LOD that
    // meets the target). If that's the same as current (e.g. finest LOD
    // already exhausted), stay put.
    const ideal = selectTargetLod(
      ladder,
      distance_m,
      fov_y_rad,
      viewport_height_px,
      sse_target_px,
      geometric_error_override_m,
    );
    // Only honour the upgrade if it actually advances toward finer detail
    // (higher ladder id). Never downgrade through the upgrade branch.
    const idealIdx = ladder.findIndex((e) => e.id === ideal);
    return idealIdx > currentIdx ? ideal : current_lod;
  }

  if (sse_current < downgrade_threshold) {
    // Overkill — drop one ladder step. Never go past the coarsest entry.
    if (currentIdx > 0) return ladder[currentIdx - 1].id;
    return current_lod;
  }

  // Dead band — stay put.
  return current_lod;
}

// ---------- vector helpers (file-local for the moment; export if needed by callers) ----------

export function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function cross(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

export function add(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

export function scale(v: Vec3, k: number): Vec3 {
  return [v[0] * k, v[1] * k, v[2] * k];
}

export function normalize(v: Vec3): Vec3 {
  const m = Math.hypot(v[0], v[1], v[2]);
  if (m === 0) return [0, 0, 0];
  return [v[0] / m, v[1] / m, v[2] / m];
}

export function magnitude(v: Vec3): number {
  return Math.hypot(v[0], v[1], v[2]);
}

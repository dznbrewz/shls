// Scenes and camera paths shared by the capture (Node, real engine) and the
// replay (browser, contenders). Zero dependencies, so both sides import the
// same numbers rather than two copies that drift.
//
// WORLD FRAME. Every pose here is in the app's world frame, the one the live
// camera moves in. The capture mounts the bundle with the arena's own
// splatRotation (via mountStreamedSog), exactly as the live app does, so the
// engine sees the same camera-to-node distances it would in a browser.
//
// SCENES are the three streamed towns, on the bundle the LIVE app loads. That
// is not always `<id>-sog`: aix and la-filature were rebuilt as pairwise
// merges on 2026-08-27 and ship `<id>-sog-merged` (the host application,
// sogBundleUrl). Spawn and yaw are the car start (driveSpawnPos /
// driveSpawnYaw) from the same file, which agrees with
// papers/01-shls-streaming/bench/common.mjs.

/** Seated eye above the car spawn, metres. */
import { STREET_ROUTES } from './street-paths.mjs';

export const EYE_HEIGHT_M = 1.2;

/**
 * The frame the engine's LOD maths sees. 65 degrees vertical is the chase
 * profile's standstill fov (the host application CAMERA_PROFILES.chase).
 * The live chase rig widens it with speed (78 at 26 m/s) and sits 6 m behind
 * and 2.6 m above the car; both are left out on purpose so the path stays a
 * plain function of time. The engine's fovScale only shifts LOD thresholds by
 * the ratio of tan(fov/2), so the widening would pull detail slightly closer.
 */
export const VIEW = { width: 1920, height: 1080, fovYDeg: 65 };

export const SCENES = {
  aix: {
    id: 'aix',
    bundle: '/arena/aix-sog-merged/lod-meta.json',
    rotation: [180, 0, 0],
    scale: 1,
    streamedBudget: 9_000_000,
    spawn: [-39.25, 7.48, 84.75],
    yaw: 210,
  },
  'la-sarraz': {
    id: 'la-sarraz',
    bundle: '/arena/la-sarraz-sog/lod-meta.json',
    rotation: [180, 0, 0],
    scale: 1,
    streamedBudget: 24_000_000,
    spawn: [20.75, -1.13, 40.25],
    yaw: 195,
  },
  'la-filature': {
    id: 'la-filature',
    bundle: '/arena/la-filature-sog-merged/lod-meta.json',
    rotation: [180, 0, 0],
    scale: 1,
    streamedBudget: 9_000_000,
    spawn: [26.25, 0.01, 1.25],
    yaw: 270,
  },
  // Added 2026-11-07 for paper 07: the largest capture (33.2M splats at
  // level 0). Walk and fly only, so the spawn is the walk spawn and the yaw is
  // the walk yaw, from the host application. Its budget there is marked
  // provisional, not measured.
  muggia: {
    id: 'muggia',
    bundle: '/arena/muggia-sog/lod-meta.json',
    rotation: [180, 0, 0],
    scale: 1,
    streamedBudget: 9_000_000,
    spawn: [60.96, -12.27, 79.95],
    yaw: 120,
  },
};

/**
 * Durations in seconds. Deliberately dumb: a straight line and a pivot, so a
 * difference between contenders is about delivery, never about the route.
 *   static  stand at the spawn for 30 s
 *   drive   10 s settle, 12 m/s along the heading for 20 s (240 m), hold 10 s
 *   turn    10 s settle, 180 degrees of yaw in 1 s, hold 14 s
 *   lookback 20 s settle, then the same turn, hold 14 s
 * The drive line ignores walls: engine demand is distance-driven (node
 * bounds, not visibility), so driving through a facade asks for the same
 * files a road would at the same distances.
 */
export const PATHS = {
  static: { durationS: 30 },
  drive: { durationS: 40, settleS: 10, moveS: 20, speed: 12 },
  turn: { durationS: 25, settleS: 10, turnS: 1, turnDeg: 180 },
  // Look at the street until it is finished, then turn round: what look-around
  // prefetch is for (demand-order.ts). `turn` turns while the view still loads.
  lookback: { durationS: 35, settleS: 20, turnS: 1, turnDeg: 180 },
  // A walk on ground the collision mesh can stand on (added 2026-12-04 for
  // paper 07): the route from make-street-paths.mjs, standing eye height,
  // walking pace, looking along the route 4 m ahead. Starts at the standing
  // cell nearest the spawn, not at the car spawn itself.
  street: { durationS: 70, settleS: 10, moveS: 60, speed: 1.4, eyeM: 1.6, lookAheadM: 4 },
};

/** Point `s` metres along a polyline (ground-plane length), clamped to its ends. */
function along(pts, s) {
  for (let n = 1; n < pts.length; n++) {
    const a = pts[n - 1], b = pts[n];
    const seg = Math.hypot(b[0] - a[0], b[2] - a[2]);
    if (s <= seg || n === pts.length - 1) {
      const f = seg > 0 ? Math.min(1, Math.max(0, s / seg)) : 0;
      return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
    }
    s -= seg;
  }
  return pts[0];
}

/** Heading in degrees to a ground-plane unit vector: default +Z, forward =
 *  (sin yaw, 0, cos yaw), the ArenaConfig.spawnYaw convention. */
export function headingWorld(yawDeg) {
  const a = (yawDeg * Math.PI) / 180;
  return [Math.sin(a), 0, Math.cos(a)];
}

export function eyeAtSpawn(scene) {
  return [scene.spawn[0], scene.spawn[1] + EYE_HEIGHT_M, scene.spawn[2]];
}

/** Camera pose at time `t` seconds on `pathId`, world frame. Pure. */
export function pose(scene, pathId, t) {
  const eye = eyeAtSpawn(scene);
  const fwd = headingWorld(scene.yaw);
  const p = PATHS[pathId];
  if (!p) throw new Error(`unknown path ${pathId}`);
  if (pathId === 'static') return { pos: eye, fwd };
  if (pathId === 'drive') {
    const s = p.speed * Math.min(p.moveS, Math.max(0, t - p.settleS));
    return { pos: [eye[0] + fwd[0] * s, eye[1], eye[2] + fwd[2] * s], fwd };
  }
  if (pathId === 'street') {
    const route = STREET_ROUTES[scene.id]?.waypoints;
    if (!route) throw new Error(`no street route for ${scene.id}; run make-street-paths.mjs`);
    const s = p.speed * Math.min(p.moveS, Math.max(0, t - p.settleS));
    const g = along(route, s), ahead = along(route, s + p.lookAheadM);
    let dx = ahead[0] - g[0], dz = ahead[2] - g[2];
    const l = Math.hypot(dx, dz);
    if (l < 1e-6) { const b = along(route, Math.max(0, s - p.lookAheadM)); dx = g[0] - b[0]; dz = g[2] - b[2]; }
    const m = Math.hypot(dx, dz) || 1;
    return { pos: [g[0], g[1] + p.eyeM, g[2]], fwd: [dx / m, 0, dz / m] };
  }
  // turn
  const frac = Math.min(1, Math.max(0, (t - p.settleS) / p.turnS));
  return { pos: eye, fwd: headingWorld(scene.yaw + p.turnDeg * frac) };
}

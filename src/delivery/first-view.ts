// SHLS: the files the first view needs, before the scene exists.
//
// Observed 2026-11-23 on an RTX 5070: a town still loaded slowly after Start.
// A town is about 12.4 bytes a splat, so a discrete GPU's 9M budget is ~112 MB,
// and until the host's start screen is dismissed none of it is asked for, while
// the network sits idle for seconds.
//
// This plans what to pull into the HTTP cache from the index alone, with no
// engine and no camera: the WHOLE coarse shell (every node's coarsest level;
// the runtime pins and fetches these first anyway, and the reveal waits on
// them), then the detail near the spawn, nearest first, the spawn's facing
// half before the half behind it, until a splat budget is spent. When the
// scene mounts, its own fetches for these files are cache hits.
//
// A GUESS THAT CANNOT HURT. A wrong file is a few MB fetched early that the
// runtime may or may not ask for; nothing here changes what the runtime
// selects, shows or evicts. Pure: the spec drives it with a synthetic tree.

import type { ShlsTree } from '../runtime/tree';

export interface FirstViewOpts {
  /** Spawn, in the TREE's frame (see worldToTree). */
  eye: readonly [number, number, number];
  /** Spawn facing in the tree's frame, x and z (need not be unit). Absent: no facing bias. */
  forward?: readonly [number, number];
  /** Splats of DETAIL to plan past the shell. 0 plans the shell only. */
  detailSplats: number;
  /** Nodes closer than this get their finest level, metres. */
  nearM?: number;
  /** Nodes closer than this get one level coarser, metres. Farther: shell only. */
  midM?: number;
}

/** Distance from a point to a node's box (0 inside). */
function boxDistance(b: Float32Array, n: number, p: readonly [number, number, number]): number {
  const i = n * 6;
  const dx = Math.max(b[i] - p[0], 0, p[0] - b[i + 3]);
  const dy = Math.max(b[i + 1] - p[1], 0, p[1] - b[i + 4]);
  const dz = Math.max(b[i + 2] - p[2], 0, p[2] - b[i + 5]);
  return Math.hypot(dx, dy, dz);
}

/**
 * File indices to warm, in order: shell first (nearest node first), then
 * detail. Each file appears once.
 */
export function planFirstView(tree: ShlsTree, o: FirstViewOpts): number[] {
  const N = tree.nodeCount, L = tree.levels;
  const near = o.nearM ?? 25, mid = o.midM ?? 60;
  const dist = new Float64Array(N);
  const fwd = o.forward && Math.hypot(o.forward[0], o.forward[1]) > 1e-6 ? o.forward : null;
  for (let n = 0; n < N; n++) {
    let d = boxDistance(tree.bounds, n, o.eye);
    if (fwd && d > 8) {
      const i = n * 6;
      const cx = (tree.bounds[i] + tree.bounds[i + 3]) / 2 - o.eye[0];
      const cz = (tree.bounds[i + 2] + tree.bounds[i + 5]) / 2 - o.eye[2];
      // Behind the spawn: wanted, but after what the camera faces.
      if (cx * fwd[0] + cz * fwd[1] < 0) d *= 1.7;
    }
    dist[n] = d;
  }
  const order = Array.from({ length: N }, (_, n) => n).sort((a, b) => dist[a] - dist[b]);

  const out: number[] = [];
  const seen = new Set<number>();
  const take = (f: number) => { if (f >= 0 && !seen.has(f)) { seen.add(f); out.push(f); return true; } return false; };

  // The shell.
  for (const n of order) {
    const c = tree.coarsest[n];
    if (c >= 0) take(tree.file[n * L + c]);
  }

  // The detail.
  let left = Math.max(0, o.detailSplats);
  for (const n of order) {
    if (left <= 0) break;
    const d = dist[n];
    if (d > mid) break;
    const c = tree.coarsest[n];
    if (c < 0) continue;
    let finest = -1;
    for (let l = 0; l < L; l++) if (tree.file[n * L + l] >= 0) { finest = l; break; }
    if (finest < 0) continue;
    const want = d <= near ? finest : Math.min(c, finest + 1);
    const f = tree.file[n * L + want];
    if (f < 0 || seen.has(f)) continue;
    const cost = tree.fileSplats[f];
    // A file that would overshoot what is left by more than half waits for a
    // smaller one; the budget is a guide for a cache warm, not a hard bound.
    if (cost > left * 1.5) continue;
    take(f);
    left -= cost;
  }
  return out;
}

/**
 * World point into the tree's frame, for a town placed with Euler `rotation`
 * (degrees, PlayCanvas's setLocalEulerAngles) and uniform `scale`, at the
 * origin. Inverse of world = R * S * local.
 */
export function worldToTree(
  p: readonly [number, number, number], rotation?: readonly [number, number, number], scale?: number,
): [number, number, number] {
  let x = p[0], y = p[1], z = p[2];
  if (rotation && (rotation[0] || rotation[1] || rotation[2])) {
    // PlayCanvas Quat.setFromEulerAngles.
    const h = Math.PI / 360;
    const sx = Math.sin(rotation[0] * h), cx = Math.cos(rotation[0] * h);
    const sy = Math.sin(rotation[1] * h), cy = Math.cos(rotation[1] * h);
    const sz = Math.sin(rotation[2] * h), cz = Math.cos(rotation[2] * h);
    const qx = sx * cy * cz - cx * sy * sz;
    const qy = cx * sy * cz + sx * cy * sz;
    const qz = cx * cy * sz - sx * sy * cz;
    const qw = cx * cy * cz + sx * sy * sz;
    // Rotate by the conjugate (-qx, -qy, -qz, qw).
    const ix = -qx, iy = -qy, iz = -qz;
    const tx = 2 * (iy * z - iz * y), ty = 2 * (iz * x - ix * z), tz = 2 * (ix * y - iy * x);
    const rx = x + qw * tx + (iy * tz - iz * ty);
    const ry = y + qw * ty + (iz * tx - ix * tz);
    const rz = z + qw * tz + (ix * ty - iy * tx);
    x = rx; y = ry; z = rz;
  }
  const s = scale && scale > 0 ? scale : 1;
  return [x / s, y / s, z / s];
}

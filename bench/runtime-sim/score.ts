// Shared by the SHLS runtime bench (sim.entry.ts) and the engine-in-the-loop
// bench (engine-loop/loop.entry.ts): the camera in the tree's frame, and the
// on-screen error score, so both paths are judged by the same code.
//
// errSeconds: the pixel-weighted on-screen error (shls/src/runtime/metrics.ts)
// integrated over the whole run from t = 0, the loading cover counted as every
// node in view showing nothing. errEnd: the error on the last frame.
// errBelow: first time the error is at or under 1 / 0.5 / 0.2 (0.69 is one
// level short everywhere).

import * as pc from 'playcanvas';
import type { ShlsView } from '../../src/runtime/select';
import { VIEW } from '../capture/paths.mjs';

export type BenchSceneFrame = { rotation: [number, number, number]; scale: number };

/** World -> octree-local, as the mount places the bundle. */
export function localFrame(scene: BenchSceneFrame) {
  const inv = new pc.Mat4().setTRS(
    new pc.Vec3(0, 0, 0),
    new pc.Quat().setFromEulerAngles(scene.rotation[0], scene.rotation[1], scene.rotation[2]),
    new pc.Vec3(scene.scale, scene.scale, scene.scale),
  ).invert();
  const p = new pc.Vec3(), d = new pc.Vec3(), up = new pc.Vec3();
  return (pos: number[], fwd: number[]): ShlsView => {
    inv.transformPoint(new pc.Vec3(pos[0], pos[1], pos[2]), p);
    inv.transformVector(new pc.Vec3(fwd[0], fwd[1], fwd[2]), d).normalize();
    inv.transformVector(new pc.Vec3(0, 1, 0), up).normalize();
    const dot = up.dot(d);
    up.set(up.x - d.x * dot, up.y - d.y * dot, up.z - d.z * dot).normalize();
    return {
      pos: [p.x, p.y, p.z], forward: [d.x, d.y, d.z], up: [up.x, up.y, up.z],
      fovY: (VIEW.fovYDeg * Math.PI) / 180, aspect: VIEW.width / VIEW.height, heightPx: VIEW.height,
    };
  };
}

export interface ScoredFrame { t: number; err: number }

export function scoreRun(frames: ScoredFrame[], stepS: number) {
  const errSeconds = frames.reduce((s, f) => s + f.err * stepS, 0);
  const firstBelow = (x: number) => {
    const f = frames.find((g) => g.err <= x);
    return f ? +f.t.toFixed(2) : null;
  };
  return {
    errSeconds: +errSeconds.toFixed(2),
    errEnd: +(frames[frames.length - 1]?.err ?? NaN).toFixed(3),
    errBelow: { e1: firstBelow(1), e05: firstBelow(0.5), e02: firstBelow(0.2) },
  };
}

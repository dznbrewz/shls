// Logic regression: SHLS arrival batching (shls/src/delivery/arrival-batch.ts),
// which holds loaded files that add nothing on screen and joins them to the
// scene together.
//
// Pinned here, against a fake shaped like PlayCanvas 2.21.4's octree instance
// (addFilePlacement returning false keeps a file pending and retried):
//   - nothing is held until armed (the loading cover waits for every coarse
//     file to be placed);
//   - a file that makes an on-screen node finer joins at once, decided when
//     the engine offers it, and releases everything held in the same frame;
//   - off-screen or already-drawn files wait until maxHeld are ready or the
//     oldest has waited holdMs;
//   - a held file the camera turns to is released at once;
//   - an engine without the method or the pending set gets nothing installed.
// The measured effect lives on the engine-in-the-loop bench, not here.

import { test, expect } from '@playwright/test';
import { installArrivalBatch } from '../src/delivery/arrival-batch';
import type { PcMathLike } from '../src/delivery/demand-order';

class V3 {
  constructor(public x = 0, public y = 0, public z = 0) {}
  set(x: number, y: number, z: number) { this.x = x; this.y = y; this.z = z; return this; }
  copy(v: V3) { return this.set(v.x, v.y, v.z); }
  distance(v: V3) { return Math.hypot(this.x - v.x, this.y - v.y, this.z - v.z); }
}
class M4 {
  mul2() { return this; }
  transformPoint(v: V3, out: V3) { return out.copy(v); }
  getScale() { return new V3(1, 1, 1); }
}
/** In view = left of x 0, unless the test turns the camera. */
let viewSign = 1;
class FakeFrustum { setFromMat4() { /* fixed */ } containsSphere(s: { center: V3 }) { return s.center.x * viewSign < 0; } }
class FakeSphere { center = new V3(); radius = 0; }
const fakePc = { Vec3: V3, Mat4: M4, Frustum: FakeFrustum, BoundingSphere: FakeSphere } as unknown as PcMathLike;

/** One node per file, at x; every node draws level 1 and file i is its level 0. */
function scene(xs: number[]) {
  const bounds = new Float32Array(xs.length * 6);
  xs.forEach((x, i) => bounds.set([x, 0, 0, x, 0, 0], i * 6));
  const resources = new Set<number>();
  const placed: number[] = [];
  const inst = {
    nodeInfos: xs.map(() => ({ currentLod: 1 })),
    octree: {
      nodes: xs.map((_, i) => ({ lods: [{ fileIndex: i }, { fileIndex: -1 }] })),
      nodeBoundsMinMax: bounds,
      fileResources: resources,
    },
    pending: new Set<number>(),
    addFilePlacement(fi: number): boolean {
      if (!resources.has(fi)) return false;
      placed.push(fi);
      return true;
    },
  };
  /** The engine's pass over pending files: offer each, drop the placed. */
  const enginePass = () => {
    for (const fi of [...inst.pending]) if (inst.addFilePlacement(fi)) inst.pending.delete(fi);
  };
  const land = (fi: number) => { resources.add(fi); inst.pending.add(fi); };
  return { inst, placed, enginePass, land };
}

const camera = { camera: { projectionMatrix: new M4(), viewMatrix: new M4() }, getPosition: () => new V3() };
const entity = { getWorldTransform: () => new M4() };

test.beforeEach(() => { viewSign = 1; });

test.describe('arrival batch', () => {
  test('holds nothing until armed', () => {
    const s = scene([5, 6]);
    let armed = false;
    const b = installArrivalBatch(s.inst, { pc: fakePc, camera, entity, now: () => 0, armed: () => armed })!;
    s.land(0);
    b.frame();
    s.enginePass();
    expect(s.placed).toEqual([0]);
    armed = true;
    s.land(1);
    b.frame();
    s.enginePass();
    expect(s.placed).toEqual([0]);
  });

  test('an on-screen file joins at once and takes the held ones with it', () => {
    const s = scene([5, 6, -3]);
    const b = installArrivalBatch(s.inst, { pc: fakePc, camera, entity, now: () => 0 })!;
    s.land(0); s.land(1);
    b.frame(); s.enginePass();
    expect(s.placed).toEqual([]);
    // Node 2 is on screen and file 2 makes it finer. It lands after frame(),
    // as a real file does, and is judged when the engine offers it.
    b.frame();
    s.land(2);
    s.enginePass();
    expect(s.placed).toContain(2);
    s.enginePass();
    expect(s.placed.sort()).toEqual([0, 1, 2]);
  });

  test('off-screen files wait for maxHeld or holdMs', () => {
    const s = scene([1, 2, 3, 4]);
    let t = 0;
    const b = installArrivalBatch(s.inst, { pc: fakePc, camera, entity, now: () => t, maxHeld: 3, holdMs: 1000 })!;
    s.land(0); s.land(1);
    b.frame(); s.enginePass();
    expect(s.placed).toEqual([]);
    s.land(2);
    b.frame(); s.enginePass();
    b.frame(); s.enginePass();
    expect(s.placed.sort()).toEqual([0, 1, 2]);
    s.land(3);
    b.frame(); s.enginePass();
    expect(s.placed).not.toContain(3);
    t = 1500;
    b.frame(); s.enginePass();
    expect(s.placed).toContain(3);
  });

  test('a held file the camera turns to is released', () => {
    const s = scene([2]);
    const b = installArrivalBatch(s.inst, { pc: fakePc, camera, entity, now: () => 0 })!;
    s.land(0);
    b.frame(); s.enginePass();
    expect(s.placed).toEqual([]);
    viewSign = -1;
    b.frame(); s.enginePass();
    expect(s.placed).toEqual([0]);
  });

  test('an engine without the hooks gets nothing installed', () => {
    expect(installArrivalBatch({ nodeInfos: [], octree: {} }, { pc: fakePc, camera, entity, now: () => 0 })).toBeNull();
  });
});

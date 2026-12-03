// SHLS arrival batching for PlayCanvas's streamed octree (2.21.x): files that
// add nothing on screen join the scene together, not one per hitch.
//
// WHY. Every file that joins the scene costs the renderer a frame: 2.21
// rebuilds its whole resident work buffer when the placement set changes, so
// the cost grows with everything already loaded, not with the file. Measured
// on the engine-in-the-loop bench (la-sarraz, 100 Mbit/s, SHLS 0.3.2, standing
// at the spawn): after the view reached 80% of its detail, 44 more files
// arrived, every one of them off screen or already drawn, and every arrival
// frame cost 15x a quiet one (median 47 ms against 3 ms in Node/Dawn, the
// worst 2.8 s). Nothing on screen changed in any of those frames.
//
// WHAT. The engine adds a loaded file through GSplatOctreeInstance
// .addFilePlacement, and when that returns false the file stays pending and
// is retried every frame, its reference held (so it cannot be evicted while
// it waits). This wraps that method on the instance:
//   - a file that would make an on-screen node finer is URGENT: it joins at
//     once, and so does everything held, in the same frame (that frame
//     hitches anyway);
//   - any other ready file is HELD until `maxHeld` are waiting or the oldest
//     has waited `holdMs`, then they all join in one frame.
// Call `frame()` once per frame BEFORE the engine updates the instance: it
// looks at what is pending and decides whether this frame releases.
//
// Structural types only, as in demand-order.ts: an engine without the method
// or the pending set gets nothing installed, never a throw.

import type { CameraEntityLike, PcMathLike, PlacedEntityLike } from './demand-order';

interface BatchInstanceLike {
  nodeInfos: Array<{ currentLod: number }>;
  octree: {
    nodes: Array<{ lods: Array<{ fileIndex: number }> }>;
    nodeBoundsMinMax: Float32Array;
    fileResources?: { has(fileIndex: number): boolean };
  };
  pending?: Set<number>;
  addFilePlacement?: (fileIndex: number) => boolean;
}

export interface ArrivalBatchOpts {
  pc: PcMathLike;
  camera: CameraEntityLike;
  entity: PlacedEntityLike;
  /** Milliseconds, any monotonic clock. */
  now: () => number;
  /** Longest a ready file waits. Default 3000. */
  holdMs?: number;
  /** Ready files that release the batch. Default 6. */
  maxHeld?: number;
  /** Nothing is held until this is true. The renderer's reveal waits for its
   *  whole coarsest level to be PLACED, so holding during boot holds the
   *  loading cover up (measured: 3.3 -> 5.9 s). Pass "the cover has lifted". */
  armed?: () => boolean;
  /** Trace hook, for the bench. */
  onEvent?: (what: string, fileIndex: number, detail?: unknown) => void;
}

export interface ArrivalBatch {
  /** Once per frame, before the engine's update. */
  frame(): void;
  stats(): { held: number; batches: number; heldFiles: number; urgent: number };
}

export function installArrivalBatch(instance: object, o: ArrivalBatchOpts): ArrivalBatch | null {
  const inst = instance as BatchInstanceLike;
  const add = inst.addFilePlacement;
  if (typeof add !== 'function' || !(inst.pending instanceof Set) || !inst.octree?.fileResources) return null;
  const holdMs = o.holdMs ?? 3000;
  const maxHeld = o.maxHeld ?? 6;
  const { pc } = o;
  const frustum = new pc.Frustum();
  const viewProj = new pc.Mat4();
  const sphere = new pc.BoundingSphere();
  const local = new pc.Vec3();

  /** file -> [node, level] pairs that use it; built once. */
  let usesOf: Map<number, Array<[number, number]>> | null = null;
  const uses = (fi: number) => {
    if (!usesOf) {
      usesOf = new Map();
      inst.octree.nodes.forEach((node, n) => node.lods.forEach((lod, l) => {
        const f = lod?.fileIndex ?? -1;
        if (f < 0) return;
        const list = usesOf!.get(f) ?? [];
        list.push([n, l]);
        usesOf!.set(f, list);
      }));
    }
    return usesOf.get(fi) ?? [];
  };

  /** Would this file make an on-screen node finer than it is drawn now? */
  const urgent = (fi: number): boolean => {
    const world = o.entity.getWorldTransform();
    const scale = world.getScale().x;
    const b = inst.octree.nodeBoundsMinMax;
    for (const [n, l] of uses(fi)) {
      const cur = inst.nodeInfos[n]?.currentLod ?? -1;
      if (cur >= 0 && cur <= l) continue;
      const i = n * 6;
      local.set((b[i] + b[i + 3]) / 2, (b[i + 1] + b[i + 4]) / 2, (b[i + 2] + b[i + 5]) / 2);
      world.transformPoint(local, sphere.center);
      sphere.radius = (Math.hypot(b[i + 3] - b[i], b[i + 4] - b[i + 1], b[i + 5] - b[i + 2]) / 2) * scale;
      if (frustum.containsSphere(sphere)) return true;
    }
    return false;
  };

  /** Ready file -> when it was first held. */
  const held = new Map<number, number>();
  let open = false;
  const counters = { batches: 0, heldFiles: 0, urgent: 0 };
  let frustumReady = false;
  let armedNow = false;

  // The engine offers pending files every few frames (its instance update,
  // about 6 Hz on the bench), and a file's resource is created inside that
  // same pass, so urgency is decided HERE, when the file is offered, against
  // the frustum frame() took this frame. Deciding it in frame() held every
  // on-screen file for one whole pass (166 ms, measured).
  inst.addFilePlacement = (fi: number): boolean => {
    // Before the first frame() there is no frustum: hold nothing.
    if (!frustumReady || !armedNow) open = true;
    if (!open && inst.octree.fileResources?.has(fi) && urgent(fi)) { open = true; counters.urgent++; }
    if (open || !inst.octree.fileResources?.has(fi)) {
      const ok = add.call(inst, fi);
      if (ok) { if (held.has(fi)) o.onEvent?.('release', fi, o.now() - (held.get(fi) as number)); held.delete(fi); }
      return ok;
    }
    if (!held.has(fi)) { held.set(fi, o.now()); counters.heldFiles++; o.onEvent?.('hold', fi); }
    return false;
  };

  return {
    frame(): void {
      armedNow = o.armed ? o.armed() : true;
      open = !armedNow;
      const cam = o.camera.camera;
      if (!cam) { open = true; return; }
      viewProj.mul2(cam.projectionMatrix, cam.viewMatrix);
      frustum.setFromMat4(viewProj);
      frustumReady = true;
      const now = o.now();
      let oldest = Infinity;
      for (const t of held.values()) oldest = Math.min(oldest, t);
      // A held file the camera has since turned to opens the frame.
      for (const fi of held.keys()) {
        if (urgent(fi)) { open = true; counters.urgent++; break; }
      }
      if (!open && held.size > 0 && (held.size >= maxHeld || now - oldest >= holdMs)) open = true;
      if (open && held.size > 0) counters.batches++;
    },
    stats: () => ({ held: held.size, ...counters }),
  };
}

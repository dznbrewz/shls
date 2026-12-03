// SHLS demand order for PlayCanvas's streamed octree (2.21.x): the renderer's
// own load queue, in the order the camera needs it. Spec section 17.7.
//
// WHY. PlayCanvas 2.21.4's GSplatAssetLoader (framework/components/gsplat/
// gsplat-asset-loader.js) is first-in first-out: GSplatOctreeInstance
// .applyLodChanges walks the octree's nodes BY INDEX and queues each file a
// node wants, and _processQueue shifts from the front, maxConcurrentLoads at
// a time, with no priority and no abort. Node index order is the tree's
// layout, not the camera's, so the files the view needs can sit behind
// hundreds it does not. Measured on the engine-in-the-loop bench
// (shls/bench/engine-loop, a 318 MB town, 25 Mbit/s, 130 ms round trip,
// standing still): from the reveal at 7.2 s to the end of the run at 30 s the
// view never rose above 1.6% of the detail it wanted, while 92 MB downloaded
// for nodes off screen.
//
// WHAT. A few times a second, re-sort the WAITING part of the queue: files an
// in-view node needs first, nearest such node first, then everything else by
// the engine's own LOD distance (behind-camera penalty included). Files
// already loading are left alone; the engine cannot abort them. The sort is
// stable, so ties keep the engine's own order, which puts a node's coarser
// step ahead of its finer one.
//
// DISPATCH. Sorting the queue alone barely helps: the loader starts a file
// the moment it is requested whenever a slot is free, so at the coarse gate's
// opening the first `maxConcurrentLoads` files in NODE order start before any
// sort can run, and on a slow link those few hold every slot for seconds (the
// bench: the same six off-screen files at 7 s and at 15 s). With `dispatch`
// set, the orderer owns the start: the loader's own cap goes to 0, so every
// request waits in the queue, and each frame the best-ranked ones are started
// up to `dispatch` in flight. If the loader's private start method is gone
// (an engine upgrade), it falls back to the engine's own cap plus sorting.
//
// RANK. 'distance' (the default): in-view first, nearest first. 'gain': the
// rule tile and texture streamers converge on (Nanite's page priority is the
// LOD error a page removes; video ABR maximises quality per bit): in-view
// detail a file would ADD, per splat it carries. Detail is each node's drawn
// share of the splats it wants, weighted by its size on screen, and counted
// only for the level the node will actually switch to once that file lands
// (its optimal level, or up to lodUnderfillLimit coarser). A file's splat
// count stands in for its bytes: every level is the same codec. Files with no
// in-view gain follow, by distance.
//
// What is NOT changed: which files the engine wants (its LOD choice, budget
// and underfill are untouched). Only the order, and who presses start.
//
// The engine internals read here have no public typing; the structural
// interfaces below name only the fields used, so an upstream rename degrades
// to "no reordering", never to a throw. The maths types are structural too,
// so this module needs PlayCanvas at run time (the page passes its `pc`) but
// not as a dependency: the engine's own Vec3 / Mat4 / Frustum /
// BoundingSphere satisfy them.

// Inputs are typed `unknown` on purpose: the engine's methods take its own
// classes, and a structural type that names itself in a parameter is one the
// compiler cannot match against them. Outputs stay typed.
export interface Vec3Like {
  x: number; y: number; z: number;
  set(x: number, y: number, z: number): Vec3Like;
  copy(v: unknown): Vec3Like;
  distance(v: unknown): number;
}
export interface Mat4Like {
  mul2(a: unknown, b: unknown): Mat4Like;
  transformPoint(v: unknown, out: unknown): Vec3Like;
  getScale(): Vec3Like;
}
interface SphereLike { center: Vec3Like; radius: number }
interface FrustumLike {
  setFromMat4(m: unknown): unknown;
  /** Truthy when the sphere is at least partly inside. */
  containsSphere(s: unknown): number | boolean;
}
/** The four maths classes, as `pc` exports them. */
export interface PcMathLike {
  Vec3: new () => Vec3Like;
  Mat4: new () => Mat4Like;
  Frustum: new () => FrustumLike;
  BoundingSphere: new () => SphereLike;
}
/** The camera entity: its position, and a camera component's matrices. */
export interface CameraEntityLike {
  getPosition(): Vec3Like;
  camera?: { projectionMatrix: Mat4Like; viewMatrix: Mat4Like } | null;
}
/** The entity carrying the streamed gsplat component. */
export interface PlacedEntityLike { getWorldTransform(): Mat4Like }

export interface NodeInfoLike { currentLod: number; optimalLod: number; worldDistance: number }
interface LoaderLike {
  maxConcurrentLoads: number;
  _loadQueue?: string[];
  _currentlyLoading?: Set<string>;
  _startLoading?: (url: string) => void;
}
export interface OctreeLike {
  nodes: Array<{ lods: Array<{ fileIndex: number; offset?: number; count?: number }> }>;
  nodeBoundsMinMax: Float32Array;
  files: Array<{ url: string }>;
  lodLevels: number;
  assetLoader?: LoaderLike | null;
}
export interface InstanceLike { nodeInfos: NodeInfoLike[]; octree: OctreeLike }

/** Added to an off-screen node's distance: every in-view file sorts first. */
const OFFSCREEN_M = 1e7;

export interface LoadOrderer {
  /** Call once per frame; re-sorts at most every `everyS`. Returns true if it
   *  sorted a queue this call. */
  update(dt: number): boolean;
}

export interface LoadOrderOpts {
  /** The pc.AppBase. Read only through the internals named above. */
  app: object;
  pc: PcMathLike;
  camera: CameraEntityLike;
  entity: PlacedEntityLike;
  /** Seconds between sorts. The queue only grows on an LOD update, and a
   *  sort is a few thousand node visits, so 0.1 s is plenty. */
  everyS?: number;
  /** Files in flight when the orderer starts loads itself (see DISPATCH).
   *  Absent: the engine starts them, and the orderer only sorts. */
  dispatch?: number;
  /** See RANK. Default 'distance'. */
  rank?: 'distance' | 'gain';
  /** Levels coarser than optimal a node will SHOW while it waits, for the
   *  'gain' rank. Default: the engine's lodUnderfillLimit. With the skip
   *  policy (refine-skip.ts) a node shows any loaded level: pass the
   *  octree's level count. */
  fallbackLevels?: number;
}

/** The streamed octree instance the engine holds, if it has made one. */
export function findOctreeInstance(app: object): InstanceLike | null {
  // app.renderer.gsplatDirector and the world's _octreeInstances are
  // gsplat-unified internals with no public typing.
  const director = (app as unknown as {
    renderer?: { gsplatDirector?: { camerasMap?: Map<unknown, { layersMap?: Map<unknown, {
      gsplatManager?: { world?: { _octreeInstances?: Map<unknown, InstanceLike> } } | null;
    }> }> } };
  }).renderer?.gsplatDirector;
  let found: InstanceLike | null = null;
  director?.camerasMap?.forEach((c) => c.layersMap?.forEach((l) => {
    l.gsplatManager?.world?._octreeInstances?.forEach((inst) => {
      if (!found && inst?.nodeInfos && inst.octree?.files) found = inst;
    });
  }));
  return found;
}

export function createLoadOrderer(o: LoadOrderOpts): LoadOrderer {
  const { pc } = o;
  const every = o.everyS ?? 0.1;
  const frustum = new pc.Frustum();
  const viewProj = new pc.Mat4();
  const sphere = new pc.BoundingSphere();
  const local = new pc.Vec3();
  let since = every;
  let fileOfUrl: Map<string, number> | null = null;
  let keyOfFile = new Float64Array(0);
  let gainOfFile = new Float64Array(0);
  /** Splats in each file (its largest offset + count): the stand-in for bytes. */
  let splatsOfFile = new Float64Array(0);
  const camPos = new pc.Vec3();

  const sortQueue = (inst: InstanceLike, queue: string[]): void => {
    const oct = inst.octree;
    if (!fileOfUrl || keyOfFile.length !== oct.files.length) {
      fileOfUrl = new Map(oct.files.map((f, i) => [f.url, i]));
      keyOfFile = new Float64Array(oct.files.length);
      gainOfFile = new Float64Array(oct.files.length);
      splatsOfFile = new Float64Array(oct.files.length);
      for (const node of oct.nodes) {
        for (const lod of node.lods) {
          const fi = lod?.fileIndex ?? -1;
          if (fi >= 0) splatsOfFile[fi] = Math.max(splatsOfFile[fi], (lod.offset ?? 0) + (lod.count ?? 0));
        }
      }
    }
    keyOfFile.fill(Infinity);
    gainOfFile.fill(0);
    const byGain = o.rank === 'gain';
    const g = (o.app as { scene?: { gsplat?: { lodUnderfillLimit?: number } } }).scene?.gsplat;
    const underfill = Math.max(0, o.fallbackLevels ?? g?.lodUnderfillLimit ?? 0);
    camPos.copy(o.camera.getPosition());
    const cam = o.camera.camera;
    if (!cam) return;
    viewProj.mul2(cam.projectionMatrix, cam.viewMatrix);
    frustum.setFromMat4(viewProj);
    const world = o.entity.getWorldTransform();
    const scale = world.getScale().x;
    const b = oct.nodeBoundsMinMax;
    const maxLod = oct.lodLevels - 1;
    for (let n = 0; n < inst.nodeInfos.length; n++) {
      const info = inst.nodeInfos[n];
      const opt = info.optimalLod;
      if (opt < 0) continue;
      // Levels that would improve what this node shows: from the one it
      // wants up to just finer than the one it has (all of them if blank).
      const upTo = info.currentLod >= 0 ? info.currentLod - 1 : maxLod;
      if (upTo < opt) continue;
      const i = n * 6;
      local.set((b[i] + b[i + 3]) / 2, (b[i + 1] + b[i + 4]) / 2, (b[i + 2] + b[i + 5]) / 2);
      world.transformPoint(local, sphere.center);
      sphere.radius = (Math.hypot(b[i + 3] - b[i], b[i + 4] - b[i + 1], b[i + 5] - b[i + 2]) / 2) * scale;
      const inView = frustum.containsSphere(sphere);
      const key = inView ? info.worldDistance : OFFSCREEN_M + info.worldDistance;
      const lods = oct.nodes[n].lods;
      for (let l = opt; l <= upTo; l++) {
        const fi = lods[l]?.fileIndex ?? -1;
        if (fi >= 0 && key < keyOfFile[fi]) keyOfFile[fi] = key;
      }
      if (byGain && inView) {
        const want = lods[opt]?.count ?? 0;
        if (want <= 0) continue;
        const d = Math.max(sphere.radius, sphere.center.distance(camPos));
        const w = (sphere.radius / d) ** 2;
        const had = info.currentLod >= 0 ? Math.min(1, (lods[info.currentLod]?.count ?? 0) / want) : 0;
        // The levels this node would SWITCH to on arrival: the engine takes
        // the finest loaded one in [optimal, optimal + underfill].
        const top = Math.min(upTo, opt + underfill);
        for (let l = opt; l <= top; l++) {
          const fi = lods[l]?.fileIndex ?? -1;
          if (fi < 0) continue;
          const gets = Math.min(1, (lods[l]?.count ?? 0) / want);
          if (gets > had) gainOfFile[fi] += w * (gets - had);
        }
      }
    }
    const map = fileOfUrl;
    // A URL that is not an octree file is the environment layer: boot-critical.
    const keyOf = (url: string) => {
      const fi = map.get(url);
      return fi == null ? -1 : keyOfFile[fi];
    };
    const valueOf = (url: string) => {
      const fi = map.get(url);
      if (fi == null) return Infinity;
      return gainOfFile[fi] > 0 ? gainOfFile[fi] / Math.max(1, splatsOfFile[fi]) : 0;
    };
    // In place: the loader holds this array and shifts from its front.
    // Array.prototype.sort is stable, so equal keys keep the engine's order.
    const keyed = queue.map((url, idx) => ({ url, idx, k: keyOf(url), v: byGain ? valueOf(url) : 0 }));
    keyed.sort((a, b2) => (b2.v - a.v) || (a.k - b2.k) || (a.idx - b2.idx));
    for (let j = 0; j < keyed.length; j++) queue[j] = keyed[j].url;
  };

  return {
    update(dt: number): boolean {
      since += dt;
      const inst = findOctreeInstance(o.app);
      const loader = inst?.octree.assetLoader;
      const queue = loader?._loadQueue;
      if (!inst || !loader || !queue) return false;
      const canStart = o.dispatch != null && typeof loader._startLoading === 'function' && loader._currentlyLoading instanceof Set;
      if (o.dispatch != null) loader.maxConcurrentLoads = canStart ? 0 : o.dispatch;
      const free = canStart ? o.dispatch! - (loader._currentlyLoading as Set<string>).size : 0;
      if (canStart ? (free <= 0 || queue.length === 0) : (since < every || queue.length < 2)) return false;
      since = 0;
      sortQueue(inst, queue);
      if (canStart) {
        for (let k = 0; k < free && queue.length > 0; k++) {
          (loader._startLoading as (url: string) => void).call(loader, queue.shift() as string);
        }
      }
      return true;
    },
  };
}

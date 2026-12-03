// SHLS -> PlayCanvas, through PUBLIC API only: the runtime says which slice of
// which file every node shows (shls/src/runtime), this draws exactly that.
//
// One GSplatContainer per file with anything on screen, holding the shown
// slices of that file packed end to end (a file holds many nodes at one level;
// a node shows one level). What a rebuild costs, measured on the Dawn bench
// (la-sarraz, standing, 30 s), and what is done about it:
//   - creating a container (603 ms over the run): containers are KEPT per file
//     and refilled in place (update(count) is the public way to change one),
//     reallocated only when the shown count outgrows them (1.5x headroom) or
//     falls under a quarter of their size;
//   - copying slices into staging arrays (373 ms): slices are copied straight
//     into the locked texture memory;
//   - CPU centres (251 ms): only the CPU sorter reads them, so they are filled
//     only when the GPU sorter is not in use;
//   - one frame paying for several rebuilds: at most `maxRebuildsPerFrame`
//     per call, the rest the next frames, files gaining nodes before files
//     losing them (a node can show twice for a frame, never not at all).
// Every change makes the engine re-process its resident set, so changes are
// also batched: a new round starts at most every `applyEveryMs`.
//
// Public API used: GSplatFormat.createDefaultFormat, GSplatContainer
// (getTexture lock/unlock, centers, aabb, update), GSplatParams.renderer, Entity
// and the gsplat component with `resource`. Nothing private.

import type * as pcTypes from 'playcanvas';
import type { ShlsTree } from '../runtime/tree';
import type { PackedSplats } from './pack';

export interface PlayCanvasAdapterOpts {
  pc: typeof pcTypes;
  app: pcTypes.AppBase;
  /** Carries the scene's placement (rotation, scale); containers go under it. */
  parent: pcTypes.Entity;
  tree: ShlsTree;
  applyEveryMs?: number;
  maxRebuildsPerFrame?: number;
}

export interface ApplyResult {
  rebuilt: number;
  /** Splats now drawn. */
  drawn: number;
  /** Level drawn per node (-1 nothing). */
  drawnLevel: Int8Array;
  applied: boolean;
}

export interface PlayCanvasAdapter {
  setFileData(file: number, data: PackedSplats): void;
  dropFileData(file: number): void;
  apply(shown: ArrayLike<number>, nowMs: number): ApplyResult;
  destroy(): void;
  timing(): Record<string, number>;
}

interface Drawn {
  entity: pcTypes.Entity;
  container: pcTypes.GSplatContainer;
  capacity: number;
  count: number;
  key: string;
  /** Node -> level drawn from this file. */
  levels: Map<number, number>;
}

export function createPlayCanvasAdapter(o: PlayCanvasAdapterOpts): PlayCanvasAdapter {
  const { pc, app, tree } = o;
  const L = tree.levels, N = tree.nodeCount;
  const every = o.applyEveryMs ?? 250;
  const maxRebuilds = o.maxRebuildsPerFrame ?? 1;
  const device = app.graphicsDevice;
  const format = pc.GSplatFormat.createDefaultFormat(device);
  const data = new Map<number, PackedSplats>();
  const drawn = new Map<number, Drawn>();
  const drawnLevel = new Int8Array(N).fill(-1);
  /** Files waiting for a rebuild, with the node -> level they should show. */
  let pending = new Map<number, Map<number, number>>();
  let lastRound = -Infinity;
  let everApplied = false;
  const timing: Record<string, number> = { plan: 0, create: 0, copyUpload: 0, centers: 0 };
  let tp = 0;
  const lap = (k: string) => { const n = performance.now(); timing[k] += n - tp; tp = n; };

  const gpuSort = () => (app.scene as unknown as { gsplat?: { renderer?: number } }).gsplat?.renderer === pc.GSPLAT_RENDERER_RASTER_GPU_SORT;

  // RETIRING A CONTAINER. Destroying the entity clears its component's
  // resource at once, but the engine drops the placement only on its next world
  // update, which then read a placement with no resource (TypeError in
  // GSplatInfo, on the Dawn bench; the one unexplained crash of an earlier
  // run too). So the entity is DISABLED first, which takes its placement out
  // with the resource still valid, and entity and container are destroyed a
  // few frames later.
  const graveyard: Array<{ entity: pcTypes.Entity; container: pcTypes.GSplatContainer; at: number }> = [];
  let frame = 0;
  const destroyDrawn = (d: Drawn) => { d.entity.enabled = false; graveyard.push({ entity: d.entity, container: d.container, at: frame }); };
  const buryDue = () => {
    while (graveyard.length && frame - graveyard[0].at >= 3) {
      const g = graveyard.shift()!;
      g.entity.destroy();
      g.container.destroy();
    }
  };

  /** Make file `f` show exactly `levels`. */
  const rebuild = (f: number, levels: Map<number, number>) => {
    const src = data.get(f);
    const old = drawn.get(f);
    if (!src || levels.size === 0) {
      if (old) { destroyDrawn(old); drawn.delete(f); }
      return;
    }
    tp = performance.now();
    let count = 0;
    for (const [n, l] of levels) count += tree.count[n * L + l];
    let d = old;
    if (!d || count > d.capacity || count < d.capacity / 4) {
      if (d) destroyDrawn(d);
      const capacity = Math.min(Math.ceil(count * 1.5), Math.max(count, tree.fileSplats[f]));
      const container = new pc.GSplatContainer(device, capacity, format);
      const entity = new pc.Entity(`shls-${f}`);
      entity.addComponent('gsplat', { resource: container, unified: true });
      o.parent.addChild(entity);
      d = { entity, container, capacity, count: 0, key: '', levels: new Map() };
      drawn.set(f, d);
    }
    lap('create');
    const c = d.container;
    const streams: Array<[string, Float32Array | Uint16Array]> = [
      ['dataCenter', src.center], ['dataColor', src.color], ['dataScale', src.scale], ['dataRotation', src.rotation],
    ];
    for (const [name, arr] of streams) {
      const t = c.getTexture(name) as pcTypes.Texture;
      const px = t.lock() as unknown as Float32Array | Uint16Array;
      let at = 0;
      for (const [n, l] of levels) {
        const k = n * L + l;
        const from = tree.offset[k] * 4, len = tree.count[k] * 4;
        px.set(arr.subarray(from, from + len), at);
        at += len;
      }
      t.unlock();
    }
    lap('copyUpload');
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (const n of levels.keys()) for (let a = 0; a < 3; a++) {
      lo[a] = Math.min(lo[a], tree.bounds[n * 6 + a]);
      hi[a] = Math.max(hi[a], tree.bounds[n * 6 + 3 + a]);
    }
    if (!gpuSort() && c.centers) {
      let at = 0;
      for (const [n, l] of levels) {
        const k = n * L + l;
        for (let i = 0; i < tree.count[k]; i++, at++) {
          const s = (tree.offset[k] + i) * 4;
          c.centers[at * 3] = src.center[s]; c.centers[at * 3 + 1] = src.center[s + 1]; c.centers[at * 3 + 2] = src.center[s + 2];
        }
      }
    }
    lap('centers');
    const box = new pc.BoundingBox();
    box.setMinMax(new pc.Vec3(lo[0], lo[1], lo[2]), new pc.Vec3(hi[0], hi[1], hi[2]));
    c.aabb = box;
    c.update(count, true);
    d.count = count;
    d.levels = new Map(levels);
    d.key = keyOf(levels);
  };

  const keyOf = (m: Map<number, number>) => [...m].map(([n, l]) => `${n}:${l}`).join(',');

  const refreshDrawnLevel = () => {
    drawnLevel.fill(-1);
    let total = 0;
    for (const d of drawn.values()) {
      total += d.count;
      // A node briefly in two files keeps the finer level.
      for (const [n, l] of d.levels) if (drawnLevel[n] < 0 || l < drawnLevel[n]) drawnLevel[n] = l;
    }
    return total;
  };

  return {
    setFileData(file, packed) { data.set(file, packed); },
    dropFileData(file) { data.delete(file); },
    apply(shown, now) {
      frame++;
      buryDue();
      tp = performance.now();
      // A new round: what every file should show now.
      if (!everApplied || now - lastRound >= every) {
        const want = new Map<number, Map<number, number>>();
        for (let n = 0; n < N; n++) {
          const s = shown[n];
          if (s < 0) continue;
          const f = tree.file[n * L + s];
          if (f < 0 || !data.has(f)) continue;
          let m = want.get(f);
          if (!m) { m = new Map(); want.set(f, m); }
          m.set(n, s);
        }
        pending = new Map();
        for (const [f, m] of want) if (drawn.get(f)?.key !== keyOf(m)) pending.set(f, m);
        for (const f of drawn.keys()) if (!want.has(f)) pending.set(f, new Map());
        lastRound = now;
        if (want.size > 0) everApplied = true;
      }
      lap('plan');
      // Files gaining nodes first, then the ones losing them.
      const order = [...pending.entries()].sort((a, b) => {
        const gain = (e: [number, Map<number, number>]) => e[1].size - (drawn.get(e[0])?.levels.size ?? 0);
        return gain(b) - gain(a);
      });
      // The first picture goes in whole, not a file a frame.
      const limit = drawn.size === 0 ? Infinity : maxRebuilds;
      let rebuilt = 0;
      for (const [f, m] of order) {
        if (rebuilt >= limit) break;
        rebuild(f, m);
        pending.delete(f);
        rebuilt++;
      }
      const total = refreshDrawnLevel();
      return { rebuilt, drawn: total, drawnLevel, applied: rebuilt > 0 };
    },
    destroy() {
      for (const d of drawn.values()) { d.entity.destroy(); d.container.destroy(); }
      for (const g of graveyard) { g.entity.destroy(); g.container.destroy(); }
      graveyard.length = 0;
      drawn.clear();
      data.clear();
    },
    timing: () => Object.fromEntries(Object.entries(timing).map(([k, v]) => [k, Math.round(v)])),
  };
}

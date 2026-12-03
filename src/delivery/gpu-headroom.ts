// Headroom for the GPU buffers PlayCanvas's GPU-sort renderer (2.21.x) sizes
// to the resident splat count EXACTLY, so a streamed town reallocates them
// every time it grows.
//
// WHY. GSplatProjector._ensureCapacity(n) replaces its projection cache
// (8 words, 32 bytes a splat) and sort keys whenever n, the world's
// totalActiveSplats, passes what it allocated, and allocates exactly n; the
// interval compaction's scratch (ensureCompactedSplatIds, 4 bytes a splat) does
// the same. Streaming grows the resident set a file at a time, so each file
// that grows it throws away and remakes hundreds of megabytes of GPU buffer.
// Measured on the engine-in-the-loop bench with a per-method profile
// (la-sarraz, 100 Mbit/s, SHLS 0.3.2 with arrival batching and allocator
// presize): every frame over 200 ms after the cover lifted was this
// reallocation, 0.7 to 1.4 s each in Node/Dawn while driving.
//
// WHAT. The two methods are wrapped on the live instances so that when they
// must grow, they grow to `factor` times what is asked for, never past the
// world's allocator capacity (the resident count cannot exceed it), and never
// below what is asked for. Growth becomes geometric: a handful of reallocations
// over a session instead of one per file, at most `factor` times the memory
// the engine would have held at that moment.
//
// PRESIZE UNDER THE COVER. Headroom still leaves one large grow late in a
// session (la-sarraz: to ~27M splats, about 900 MB of projection cache, 1.4 s
// in Node/Dawn, WebGPU zeroing every new buffer). Nothing avoids paying for
// that allocation once, but it can be paid while the loading cover is up, when
// no frame is seen: `coverUp` true makes frame() size both buffers to the
// resident count the town is headed for, min(splat budget, every splat of
// every node at its finest level), capped at the allocator's capacity. A small
// town (aix: ~3.3M at full detail) allocates for 3.3M, not for its budget.
//
// Structural types only; an engine without these internals is left alone.

interface ProjectorLike { _ensureCapacity?: (n: number) => void; _allocatedCacheCount?: number }
interface ScratchLike { ensureCompactedSplatIds?: (n: number) => unknown; _allocatedCompacted?: number }
interface ManagerLike {
  renderer?: { projector?: ProjectorLike | null; intervalCompaction?: { _scratch?: ScratchLike } | null } | null;
  world?: {
    _allocator?: { capacity: number };
    _octreeInstances?: Map<unknown, { octree?: { nodes?: Array<{ lods: Array<{ count?: number } | null> }> } }>;
  } | null;
}

export interface GpuHeadroom {
  /** Once a frame: wraps any projector or scratch the engine has made since. */
  frame(): void;
  stats(): { grows: number; wrapped: number; presized: number };
}

export interface GpuHeadroomOpts {
  /** Growth factor when a buffer must grow. Default 1.5. */
  factor?: number;
  /** True while the loading cover is up: presize then (see above). */
  coverUp?: () => boolean;
}

export function createGpuHeadroom(app: object, o: GpuHeadroomOpts = {}): GpuHeadroom {
  const factor = o.factor ?? 1.5;
  const done = new WeakSet<object>();
  const counters = { grows: 0, wrapped: 0, presized: 0 };
  let presizedTo = 0;

  /** Splats the town would hold with every node at its finest level. */
  const finestTotal = (m: ManagerLike): number => {
    let total = 0;
    m.world?._octreeInstances?.forEach((inst) => {
      for (const node of inst.octree?.nodes ?? []) total += node.lods[0]?.count ?? 0;
    });
    return total;
  };

  const managers = (): ManagerLike[] => {
    const director = (app as { renderer?: { gsplatDirector?: { camerasMap?: Map<unknown, { layersMap?: Map<unknown, {
      gsplatManager?: ManagerLike | null;
    }> }> } } }).renderer?.gsplatDirector;
    const out: ManagerLike[] = [];
    director?.camerasMap?.forEach((c) => c.layersMap?.forEach((l) => { if (l.gsplatManager) out.push(l.gsplatManager); }));
    return out;
  };

  /** What to allocate when `n` is asked for and `have` is allocated. */
  const sized = (n: number, have: number, ceiling: number): number => {
    if (n <= have) return n;
    counters.grows++;
    return Math.max(n, Math.min(Math.ceil(n * factor), ceiling > 0 ? ceiling : Infinity));
  };

  return {
    frame(): void {
      for (const m of managers()) {
        const ceiling = () => m.world?._allocator?.capacity ?? 0;
        if (o.coverUp?.()) {
          const budget = (app as { scene?: { gsplat?: { splatBudget?: number } } }).scene?.gsplat?.splatBudget ?? 0;
          const finest = finestTotal(m);
          const cap = ceiling();
          const want = Math.min(budget > 0 ? budget : Infinity, finest > 0 ? finest : Infinity, cap > 0 ? cap : Infinity);
          if (Number.isFinite(want) && want > presizedTo) {
            const p0 = m.renderer?.projector;
            const s0 = m.renderer?.intervalCompaction?._scratch;
            if (p0?._ensureCapacity && s0?.ensureCompactedSplatIds) {
              presizedTo = want;
              counters.presized++;
              p0._ensureCapacity(want);
              s0.ensureCompactedSplatIds(want);
            }
          }
        }
        const p = m.renderer?.projector;
        if (p && typeof p._ensureCapacity === 'function' && !done.has(p)) {
          done.add(p);
          counters.wrapped++;
          const orig = p._ensureCapacity.bind(p);
          p._ensureCapacity = (n: number) => orig(sized(n, p._allocatedCacheCount ?? 0, ceiling()));
        }
        const s = m.renderer?.intervalCompaction?._scratch;
        if (s && typeof s.ensureCompactedSplatIds === 'function' && !done.has(s)) {
          done.add(s);
          counters.wrapped++;
          const orig = s.ensureCompactedSplatIds.bind(s);
          s.ensureCompactedSplatIds = (n: number) => orig(sized(n, s._allocatedCompacted ?? 0, ceiling()));
        }
      }
    },
    stats: () => ({ ...counters }),
  };
}

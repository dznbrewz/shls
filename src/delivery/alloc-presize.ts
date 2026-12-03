// Size PlayCanvas's splat allocator (2.21.x) to the budget in force, early,
// instead of letting it grow in steps while the town is being played.
//
// WHY. GSplatWorld makes its BlockAllocator once, at budget x 1.15, from the
// splat budget in force WHEN THE FIRST SPLAT JOINS; after that it grows only
// when a file does not fit, by 1.15 at a time, and every grow is a full
// compaction, a texture resize and a rebuild of the whole resident set. The
// towns boot on a small budget (the coarse shell) and the budget then rises,
// so the grows land later, with the most resident, when they cost most.
// Measured on the engine-in-the-loop bench (la-sarraz, 100 Mbit/s, standing):
// capacity 13.8M at boot, grows at 20 s (17.5M, a 90 ms frame) and at 27 s
// (22.2M, 911 ms in Node/Dawn), both with the player looking at a finished view.
//
// WHAT. Once a frame: if the allocator is smaller than budget x 1.15 (the
// engine's own sizing) and little is resident yet (under `earlyFrac` of that),
// grow it now and ask the world for a rebuild through its own invalidate()
// (the path a format change takes), when the rebuild is cheap. Later than that
// it leaves growth to the engine: an early grow late is just the same hitch.
// grow() only extends the free tail, so no resident block moves.
//
// Structural types, as elsewhere in this directory: an engine without these
// internals gets 'unavailable', never a throw.

/** The engine's own headroom (playcanvas.mjs ALLOCATOR_GROW_MULTIPLIER). */
const ENGINE_HEADROOM = 1.15;

interface AllocatorLike { capacity: number; _usedSize: number; grow(c: number): void }
interface WorldLike {
  _allocator?: AllocatorLike;
  invalidate?: (o: { worldState?: boolean; workBuffer?: boolean }) => void;
}

function worldsOf(app: object): WorldLike[] {
  const director = (app as { renderer?: { gsplatDirector?: { camerasMap?: Map<unknown, { layersMap?: Map<unknown, {
    gsplatManager?: { world?: WorldLike } | null;
  }> }> } } }).renderer?.gsplatDirector;
  const out = new Set<WorldLike>();
  director?.camerasMap?.forEach((c) => c.layersMap?.forEach((l) => {
    const w = l.gsplatManager?.world;
    if (w) out.add(w);
  }));
  return [...out];
}

export type PresizeResult = 'grown' | 'fits' | 'late' | 'unavailable';

/** Once a frame. `earlyFrac`: grow only while under this share of the target
 *  is resident. Default 0.25. */
export function presizeAllocator(app: object, earlyFrac = 0.25): PresizeResult {
  const budget = (app as { scene?: { gsplat?: { splatBudget?: number } } }).scene?.gsplat?.splatBudget ?? 0;
  const worlds = worldsOf(app);
  if (budget <= 0 || worlds.length === 0) return 'unavailable';
  const target = Math.ceil(budget * ENGINE_HEADROOM);
  let result: PresizeResult = 'fits';
  for (const w of worlds) {
    const al = w._allocator;
    if (!al || typeof al.grow !== 'function' || typeof w.invalidate !== 'function') return 'unavailable';
    if (al.capacity >= target) continue;
    if (al._usedSize > target * earlyFrac) { result = 'late'; continue; }
    al.grow(target);
    w.invalidate({ worldState: true, workBuffer: true });
    result = 'grown';
  }
  return result;
}

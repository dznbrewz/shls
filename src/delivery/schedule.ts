// The delivery client's network order: which waiting transfer goes on the
// wire next. Pure, so the rule is testable without a service worker.
//
// WHY AN ORDER AT ALL. The renderer's loader is FIFO in octree-node order
// (PlayCanvas 2.21.4 GSplatAssetLoader: _loadQueue.push / shift, fed by
// applyLodChanges walking nodes by index), so distance picks each node's LOD
// but never which file arrives first. With several files sharing a full link,
// every one of them finishes late together. The bench measured it: six at a
// time left more detail missing than two (4.2 s against 3.4 s of stall), and
// this order, with three on the wire, brought it to 3.2 s. Tile streamers
// converged on the same shape: CesiumJS's RequestScheduler (one central
// priority queue, per-server cap), Spark's SplatPager (a few fetchers, nearest
// by pixel size first).
//
// The order, most significant first:
//   1. class: boot (the pinned coarsest level) < the renderer's demand <
//      speculation. A first complete picture beats everything; guesses wait.
//   2. a group already on the wire: finish it. A file is drawable only when
//      its meta and ALL its textures are in, so a half-fetched file is worth
//      nothing and competes with itself.
//   3. nearest, by the renderer's own LOD distance (behind-camera penalty
//      included, so the road ahead outranks the road behind).
//   4. arrival.

export interface Ticket {
  cls: 0 | 1 | 2;
  /** scene|group: the renderer's load unit. */
  key: string;
  dist: number;
  seq: number;
}

/** Is `a` due before `b`? `started` says whether a group is on the wire. */
export function before(a: Ticket, b: Ticket, started: (key: string) => boolean): boolean {
  if (a.cls !== b.cls) return a.cls < b.cls;
  const as = started(a.key);
  const bs = started(b.key);
  if (as !== bs) return as;
  if (a.dist !== b.dist) return a.dist < b.dist;
  return a.seq < b.seq;
}

/** Index of the ticket that goes next. The queue is short (the renderer's
 *  in-flight files times their textures), so a scan beats a heap here. */
export function pickNext(waiting: readonly Ticket[], started: (key: string) => boolean): number {
  let best = 0;
  for (let i = 1; i < waiting.length; i++) if (before(waiting[i], waiting[best], started)) best = i;
  return best;
}

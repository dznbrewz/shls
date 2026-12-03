// SHLS skip-level refinement for PlayCanvas's streamed octree (2.21.x), with a
// resident fallback. Spec section 17.7.
//
// THE PROBLEM. PlayCanvas 2.21.4 decides two things with one knob,
// lodUnderfillLimit (U), in GSplatOctreeInstance.selectDesiredLodIndex and
// prefetchNextLod:
//   - what a node SHOWS while its optimal level is missing: the finest level
//     already loaded in [optimal, optimal + U], and
//   - what it ASKS FOR: if nothing in that range is loaded, the coarsest
//     level in it, then one level finer per arrival.
// So U = 2 (live) shows a loaded coarse level at once but downloads every
// step between (a near node fetches level 2, then 1, then 0: about 1.75x the
// bytes of level 0 alone), and a node whose loaded coarse level is more than
// U steps out cannot use it at all (the bench found near nodes held at level
// 6 with level 4 resident). U = 0 downloads only the target but shows nothing
// new until it lands.
//
// THE POLICY (CesiumJS calls it skipLevelOfDetail; Nanite's "always something
// to render" is the same idea): a node SHOWS the finest level already loaded
// anywhere between its optimal level and the coarsest, and ASKS FOR its
// optimal level directly. A node showing a FINER level than it now wants
// (the camera moved away, or the budget tightened) keeps it until the
// coarser optimal level has landed, instead of dropping to whatever coarse
// file happens to be resident: no pop-down.
//
// HOW. The two methods are replaced on the one octree instance, not on the
// class. Both are small and their contract is read straight from 2.21.4
// (gsplat-octree-instance.js l.148-189). If either method is missing (an
// engine upgrade renamed it), nothing is installed and the engine's own rule
// stands. Checked again after any PlayCanvas bump: the bench
// (shls/bench/engine-loop, SHLS_REFINE=skip) is the regression test.

import type { InstanceLike } from './demand-order';

interface LodLike { fileIndex: number }
interface NodeLike { lods: LodLike[] }
interface PatchableInstance extends InstanceLike {
  octree: InstanceLike['octree'] & {
    getFileResource(fi: number): unknown;
    ensureFileResource(fi: number): void;
  };
  prefetchPending: Set<number>;
  selectDesiredLodIndex?: (node: NodeLike, optimal: number, maxLod: number, underfill: number) => number;
  prefetchNextLod?: (node: NodeLike, desired: number, optimal: number) => void;
  __shlsSkipRefine?: boolean;
}

/** Install on `inst` once. Returns true if the policy is (now) in place. */
export function installSkipRefine(instance: InstanceLike): boolean {
  const inst = instance as PatchableInstance;
  if (inst.__shlsSkipRefine) return true;
  if (typeof inst.selectDesiredLodIndex !== 'function' || typeof inst.prefetchNextLod !== 'function'
    || !(inst.prefetchPending instanceof Set) || typeof inst.octree.getFileResource !== 'function'
    || typeof inst.octree.ensureFileResource !== 'function') {
    return false;
  }
  const octree = inst.octree;
  const nodes = octree.nodes as unknown as NodeLike[];
  const indexOf = new Map<NodeLike, number>(nodes.map((n, i) => [n, i]));
  const fileAt = (node: NodeLike, l: number) => node.lods[l]?.fileIndex ?? -1;
  const loaded = (fi: number) => fi !== -1 && !!octree.getFileResource(fi);

  inst.selectDesiredLodIndex = (node, optimal, maxLod) => {
    if (optimal < 0) return optimal;
    const n = indexOf.get(node);
    const current = n == null ? -1 : inst.nodeInfos[n].currentLod;
    // Finer than wanted: aim at the optimal level (or the first level that
    // exists above it). applyLodChanges keeps showing the current level as a
    // pending decrement until that file lands.
    if (current >= 0 && current < optimal) {
      for (let l = optimal; l <= maxLod; l++) if (fileAt(node, l) !== -1) return l;
      return current;
    }
    // Show the finest level already loaded, optimal or anything coarser.
    for (let l = optimal; l <= maxLod; l++) if (loaded(fileAt(node, l))) return l;
    // Nothing loaded: ask for the optimal level, or the first that exists.
    for (let l = optimal; l <= maxLod; l++) if (fileAt(node, l) !== -1) return l;
    return optimal;
  };

  inst.prefetchNextLod = (node, desired, optimal) => {
    if (desired === -1 || optimal === -1) return;
    // Straight to the optimal level: no stepping through the levels between.
    for (let l = optimal; l < node.lods.length; l++) {
      const fi = fileAt(node, l);
      if (fi === -1) continue;
      octree.ensureFileResource(fi);
      if (!octree.getFileResource(fi)) inst.prefetchPending.add(fi);
      break;
    }
  };
  inst.__shlsSkipRefine = true;
  return true;
}

// Read-only access to PlayCanvas's gsplat-unified world state.
//
// None of the gsplat-unified pipeline is in PlayCanvas's public typings:
// GSplatDirector hangs off `renderer` (itself internal on AppBase), and
// GSplatInfo / GSplatWorldState are not exported at all. This module owns the
// single `as unknown as` that reaches into it, so every consumer above it is
// plainly typed and a rename upstream breaks in exactly one place.
//
// The structural interfaces below describe ONLY the fields actually read, so
// an upstream rename surfaces as `undefined` and callers get null rather than
// a throw. Verified against playcanvas 2.21.4 (the version package.json pins).
//
// Nothing here mutates engine state.

import type { AppBase } from 'playcanvas';

export interface EngineGSplatInfo {
  /** Bounding spheres the frustum culler tests: octree node count, or 1. */
  numBoundsEntries: number;
  /** Non-null only for a GSplatOctreeResource (a `lod-meta.json` bundle). */
  octreeNodes: unknown[] | null;
  /** Flat [start, end) pairs. Empty when the placement covers its full range. */
  intervals: ArrayLike<number>;
  /** One node index per interval; empty for non-octree placements. */
  intervalNodeIndices: ArrayLike<number>;
  /** Splats currently resident for this placement. */
  activeSplats: number;
  node: { getWorldTransform(): { data: ArrayLike<number> } };
  writeBoundsSpheres(out: Float32Array, offset: number): void;
}

export interface EngineWorldState {
  splats: EngineGSplatInfo[];
}

export interface EngineGSplatWorld {
  currentState?: EngineWorldState;
  workBuffer?: { frustumCuller?: { frustumPlanes?: ArrayLike<number> } };
}

interface EngineLayerData {
  gsplatManager?: { world?: EngineGSplatWorld } | null;
  gsplatManagerShadow?: { world?: EngineGSplatWorld } | null;
}

interface EngineCameraData {
  layersMap?: Map<unknown, EngineLayerData>;
}

interface EngineDirector {
  camerasMap?: Map<unknown, EngineCameraData>;
}

/**
 * Every distinct GSplatWorld reachable from the app.
 *
 * Deduped by identity: forward and shadow share one GSplatManager when their
 * placement sets match (SetUtils.equals in updateConfiguration), so a naive
 * walk counts the same splats twice.
 *
 * Returns [] before the first gsplat has mounted, or if the engine's internal
 * shape has moved.
 */
export function collectGSplatWorlds(app: AppBase): EngineGSplatWorld[] {
  // The one documented reach into PlayCanvas internals — see the file header.
  const renderer = (app as unknown as { renderer?: { gsplatDirector?: EngineDirector } }).renderer;
  const director = renderer?.gsplatDirector;
  if (!director?.camerasMap) return [];
  const worlds = new Set<EngineGSplatWorld>();
  director.camerasMap.forEach((cameraData) => {
    cameraData.layersMap?.forEach((layerData) => {
      const a = layerData.gsplatManager?.world;
      const b = layerData.gsplatManagerShadow?.world;
      if (a) worlds.add(a);
      if (b) worlds.add(b);
    });
  });
  return [...worlds];
}

/**
 * Total splats resident across every mounted placement, or 0 when nothing has
 * mounted yet.
 *
 * This is the honest "are the splats here yet" signal: it counts what the
 * engine has actually staged into the work buffer, not what a loader promised.
 * Cheap enough to poll a few times a second — a Map walk and a sum over a
 * handful of placements, no allocation per splat.
 */
export function readResidentSplats(app: AppBase): number {
  let total = 0;
  for (const world of collectGSplatWorlds(app)) {
    const splats = world.currentState?.splats;
    if (!splats) continue;
    for (const s of splats) total += s.activeSplats || 0;
  }
  return total;
}

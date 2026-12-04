// A standalone mount of PlayCanvas's streamed splat path, for the engine side
// of the paper 07 comparison (SHLS_MOUNT=standalone in loop.entry.ts).
//
// WHY IT EXISTS. The engine runs in the paper used the host application's own
// mount, which also carries telemetry, game state and visual modifiers that are
// not part of SHLS and cannot be published with it. This file does only what
// the measurement depends on, with every value written out, so the engine path
// can be rerun from the public repository. It is checked against the host's
// mount on the paper's twelve scenarios with PlayCanvas 2.23.3 (2026-12-04:
// within -0.3 % to +0.5 % of the mean of five host-mount runs, same
// coarse-complete times; results *.standalone-pc2233.json).
//
// What the host mount sets, and this file therefore sets:
//   - the bundle as a unified gsplat entity, rotated and scaled as the town is
//   - lodBaseDistance 12 m on the component (engine default 5), multiplier left
//     at the engine default
//   - scene.gsplat: splatBudget, lodBehindPenalty 5, radialSorting true,
//     minContribution 2, alphaClip 0.3, foveationStrength 0, lodUnderfillLimit 2,
//     lodUpdateAngle 30, lodUpdateDistance 0.75, colorUpdateAngle 2,
//     dataFormat GSPLATDATA_LARGE, renderer GSPLAT_RENDERER_RASTER_GPU_SORT
//   - the octree loader's maxConcurrentLoads 6 (engine default 2)
//   - fog on (useFog), and the 20 m ceiling on splat size the host applies as a
//     work-buffer modifier (scale-clamp.ts, a copy of the host's)
//   - a coarse-first gate: the component's LOD range is clamped to the coarsest
//     level until the first frame on which the engine reports ready with
//     nothing loading (or 15 s, a fallback), then opened to 0..10
// What it leaves out, none of which changes which files are fetched or which
// level a node shows: the host's later loading cover (the paper's score
// ignores it), the near-camera fade (off in every paper run), shadows,
// telemetry. The scale ceiling was added after the mount check; it changes
// pixels only.

import type * as pcTypes from 'playcanvas';
import { attachSplatScaleClamp } from './scale-clamp';

export interface EngineMountOpts {
  app: pcTypes.AppBase;
  pc: typeof pcTypes;
  url: string;
  splatBudget: number;
  lodBaseDistance?: number;
  lodMultiplier?: number;
  rotation?: [number, number, number];
  scale?: number;
  onCoarseComplete?(): void;
}

export interface EngineMountHandle {
  entity: pcTypes.Entity;
  coarseShell: number;
  setSplatBudget(n: number): void;
}

/** The settings the host mount writes on scene.gsplat, as values. */
export const ENGINE_SETTINGS = {
  lodBehindPenalty: 5,
  radialSorting: true,
  minContribution: 2,
  alphaClip: 0.3,
  foveationStrength: 0,
  foveationCenter: 0.3,
  lodUnderfillLimit: 2,
  lodUpdateAngle: 30,
  lodUpdateDistance: 0.75,
  colorUpdateAngle: 2,
  useFog: true,
} as const;
export const ENGINE_LOD_BASE_DISTANCE = 12;
export const ENGINE_FILES_IN_FLIGHT = 6;
const COARSE_FALLBACK_MS = 15_000;

type Rec = Record<string, unknown>;

function applySettings(app: pcTypes.AppBase, budget: number) {
  const g = (app.scene as unknown as { gsplat?: Rec }).gsplat;
  if (!g) return;
  g.splatBudget = budget;
  for (const [k, v] of Object.entries(ENGINE_SETTINGS)) g[k] = v;
}

export async function mountEngine(o: EngineMountOpts): Promise<EngineMountHandle> {
  const { app, pc, url } = o;
  const asset = await new Promise<pcTypes.Asset>((resolve, reject) => {
    const a = new pc.Asset(`sog:${url}`, 'gsplat', { url });
    a.once('error', (e: string) => reject(new Error(`engine-mount: ${e}`)));
    a.ready(() => resolve(a));
    app.assets.add(a);
    app.assets.load(a);
  });
  const octree = (asset.resource as { octree?: { lodLevels?: number; nodes?: Array<{ lods?: Array<{ count?: number }> }>; assetLoader?: { maxConcurrentLoads?: number } } } | null)?.octree;
  if (!octree) throw new Error('engine-mount: bundle has no octree');

  const g = (app.scene as unknown as { gsplat?: Rec }).gsplat;
  const c = pc as unknown as { GSPLATDATA_LARGE?: string; GSPLAT_RENDERER_RASTER_GPU_SORT?: number; GSPLAT_RENDERER_COMPUTE?: number };
  if (g && c.GSPLATDATA_LARGE) g.dataFormat = c.GSPLATDATA_LARGE;
  const renderer = c.GSPLAT_RENDERER_RASTER_GPU_SORT ?? c.GSPLAT_RENDERER_COMPUTE;
  if (g && renderer != null) g.renderer = renderer;

  const entity = new pc.Entity('streamed-sog');
  entity.addComponent('gsplat', { asset, unified: true });
  if (o.rotation) entity.setLocalEulerAngles(...o.rotation);
  if (o.scale) entity.setLocalScale(o.scale, o.scale, o.scale);
  const comp = entity.gsplat as unknown as { lodBaseDistance?: number; lodMultiplier?: number; lodRangeMin?: number; lodRangeMax?: number };
  comp.lodBaseDistance = o.lodBaseDistance ?? ENGINE_LOD_BASE_DISTANCE;
  if (o.lodMultiplier != null) comp.lodMultiplier = o.lodMultiplier;
  applySettings(app, o.splatBudget);
  if (octree.assetLoader) octree.assetLoader.maxConcurrentLoads = ENGINE_FILES_IN_FLIGHT;

  const levels = octree.lodLevels ?? 0;
  let coarseShell = 0;
  for (const n of octree.nodes ?? []) coarseShell += n.lods?.[levels - 1]?.count ?? 0;

  // The coarse-first gate.
  const sys = (app.systems as unknown as { gsplat?: { on(ev: string, cb: (...a: unknown[]) => void): void; off(ev: string, cb: (...a: unknown[]) => void): void } }).gsplat;
  if (levels > 1 && sys) {
    comp.lodRangeMin = levels - 1;
    comp.lodRangeMax = levels - 1;
    let fallback: ReturnType<typeof setTimeout> | null = null;
    const open = () => {
      sys.off('frame:ready', onReady);
      if (fallback != null) clearTimeout(fallback);
      // The host opens to 0..10, i.e. every level the engine has.
      comp.lodRangeMin = 0;
      comp.lodRangeMax = 10;
      o.onCoarseComplete?.();
    };
    const onReady = (...a: unknown[]) => {
      if (a[2] && (a[3] as number) === 0) open();
    };
    sys.on('frame:ready', onReady);
    // As the host: if the coarse level never settles, open anyway after 15 s.
    fallback = setTimeout(open, COARSE_FALLBACK_MS);
  } else {
    o.onCoarseComplete?.();
  }
  attachSplatScaleClamp(entity.gsplat);
  app.root.addChild(entity);
  return { entity, coarseShell, setSplatBudget: (n) => applySettings(app, n) };
}

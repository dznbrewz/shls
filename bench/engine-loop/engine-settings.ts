// The public mirror's engine settings for the renderer comparison: the values
// the host application set on desktop (see engine-mount.ts), and its renderer
// choice: the engine's GPU sort, except on a device without subgroups, where
// the engine's GPU sort cannot run and the engine's CPU sort is used instead.
import type * as pcTypes from 'playcanvas';
import { ENGINE_SETTINGS } from './engine-mount';

// `phone` relaxes the host's re-evaluation gates on phones; every paper run was
// on a laptop (false), so the public copy accepts it and ignores it.
export function applyGsplatPerfSettings(app: pcTypes.AppBase, splatBudget: number, _phone = false): void {
  const g = (app.scene as unknown as { gsplat?: Record<string, unknown> }).gsplat;
  if (!g) return;
  g.splatBudget = splatBudget;
  for (const [k, v] of Object.entries(ENGINE_SETTINGS)) g[k] = v;
}

export function applyGsplatRenderer(app: pcTypes.AppBase, pc: typeof pcTypes): boolean {
  const g = (app.scene as unknown as { gsplat?: Record<string, unknown> }).gsplat;
  if (!g) return false;
  const c = pc as unknown as { GSPLAT_RENDERER_RASTER_GPU_SORT?: number; GSPLAT_RENDERER_RASTER_CPU_SORT?: number; GSPLAT_RENDERER_COMPUTE?: number };
  const wanted = c.GSPLAT_RENDERER_RASTER_GPU_SORT ?? c.GSPLAT_RENDERER_COMPUTE;
  if (wanted == null) return false;
  const device = app.graphicsDevice as unknown as { supportsSubgroups?: boolean } | undefined;
  if (device?.supportsSubgroups === false) {
    if (c.GSPLAT_RENDERER_RASTER_CPU_SORT == null) return false;
    g.renderer = c.GSPLAT_RENDERER_RASTER_CPU_SORT;
    return false;
  }
  g.renderer = wanted;
  return true;
}

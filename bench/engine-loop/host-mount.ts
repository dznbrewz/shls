// The public mirror's stand-in for host-mount.ts. The paper's engine runs used
// one application's own mount of PlayCanvas, which is not part of SHLS; here
// the engine bench always mounts through engine-mount.ts (SHLS_MOUNT=standalone),
// which reproduces those runs within their run-to-run spread (see the paper's
// reproducibility section).
import type { AppBase, Entity } from 'playcanvas';
import { ENGINE_LOD_BASE_DISTANCE } from './engine-mount';
// The mirror ships the host application as ./world-read.ts;
// scripts/publish-shls.mjs rewrites this import to it.
export { readResidentSplats } from './world-read';
export const HOST_MOUNT_AVAILABLE = false;
export const SOG_LOD_BASE_DISTANCE = ENGINE_LOD_BASE_DISTANCE;
const absent = (): never => { throw new Error('the host mount is not part of SHLS; the engine bench uses engine-mount.ts'); };
// Typed as the caller uses it, so the bench typechecks in the mirror; never called there.
type MountOpts = { revealFloorSplats?: (coarseShell: number) => number; [k: string]: unknown };
export const mountStreamedSog = absent as unknown as (o: MountOpts) => Promise<{ entity: Entity; coarseShell: number; setSplatBudget(n: number): void }>;
export const bootBudgetFor = absent as unknown as (...a: unknown[]) => number;
export const sogBudgetForTier = (_tier: unknown, _preset: unknown): number => 0;
export const planRevealFloor = absent as unknown as (o: unknown) => { floorSplats: number };
export type { AppBase };

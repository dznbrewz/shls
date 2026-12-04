// TypeScript declarations for bench/capture/paths.mjs.

export type Vec3 = [number, number, number];

export interface BenchScene {
  id: string;
  /** Public-relative lod-meta.json URL the live app mounts. */
  bundle: string;
  rotation: Vec3;
  scale: number;
  /** ArenaConfig.streamedBudget. */
  streamedBudget: number;
  /** driveSpawnPos, world frame. */
  spawn: Vec3;
  /** driveSpawnYaw, degrees. */
  yaw: number;
}

export type PathId = 'static' | 'drive' | 'turn' | 'lookback' | 'street';

export interface PathDef {
  durationS: number;
  settleS?: number;
  moveS?: number;
  speed?: number;
  turnS?: number;
  turnDeg?: number;
  eyeM?: number;
  lookAheadM?: number;
}

export declare const EYE_HEIGHT_M: number;
export declare const VIEW: { width: number; height: number; fovYDeg: number };
export declare const SCENES: Record<string, BenchScene>;
export declare const PATHS: Record<PathId, PathDef>;
export declare function headingWorld(yawDeg: number): Vec3;
export declare function eyeAtSpawn(scene: BenchScene): Vec3;
export declare function pose(scene: BenchScene, pathId: string, t: number): { pos: Vec3; fwd: Vec3 };

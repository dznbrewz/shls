// TypeScript declarations for scripts/bake-node-visibility.mjs.
//
// Only the pure helpers are declared. The runner at the bottom of the script
// owns the I/O and the report, and isn't a public API.

export const VOXEL_M: number;
export const CELL_M: number;
export const EYE_M: number;
export const FLOOR_NORMAL_Y: number;
export const PROBE_FOV_Y: number;
export const PROBE_ASPECT: number;
export const PROBE_YAWS: number;

export interface VisibilityNode {
  min: number[];
  max: number[];
  /** Splats at the node's finest present level. */
  finestCount: number;
}

export interface VoxelGrid {
  /** Grid origin, capture frame. */
  min: number[];
  /** Voxels along x, y, z. */
  dim: number[];
  /** Metres per voxel. */
  cell: number;
}

/** A capture-frame position. The march only needs this much. */
export interface EyePos {
  x: number;
  y: number;
  z: number;
}

/** A standing position, plus the cell it belongs to. dilate() needs the cell
 *  indices to find a position's neighbours. */
export interface Eye extends EyePos {
  /** floor(x / cellM). */
  i: number;
  /** floor(z / cellM). */
  j: number;
}

/**
 * Leaf bounds and finest-level splat counts, in the SAME ORDER as
 * shls/src/runtime/tree.ts treeFromLodMeta. The order is the contract: the
 * bitset is indexed by node.
 */
export function readLeaves(meta: unknown): VisibilityNode[];

/** Barycentric-sample triangles into an occupancy grid. */
export function voxelise(
  positions: ArrayLike<number>,
  indices: ArrayLike<number>,
  grid: VoxelGrid,
): Uint8Array;

/** One eye position per cellM cell: the lowest near-horizontal surface, plus
 *  EYE_M of height. Capture frame, so up is -Y. */
export function standingCells(
  positions: ArrayLike<number>,
  indices: ArrayLike<number>,
  cellM: number,
  eyeM?: number,
): Eye[];

/** True if an occupied voxel lies between the eye and the target. Both end
 *  voxels are skipped, and so is every voxel overlapping `own` (the box of
 *  the node being tested), so a node is never hidden by its own geometry. */
export function blocked(
  occ: Uint8Array,
  grid: VoxelGrid,
  eye: EyePos,
  tx: number,
  ty: number,
  tz: number,
  own?: { min: ArrayLike<number>; max: ArrayLike<number> },
): boolean;

/**
 * OR each cell's row with its 8 neighbours', so a row is a superset of what
 * any camera inside that cell can see. Not optional: see the module header.
 */
export function dilate(
  rows: Uint8Array[],
  cells: Eye[],
  nodeCount: number,
): Uint8Array[];

/** Pack rows into the shipped bitset, one bit per node, LSB first, each row
 *  padded to a whole number of bytes. */
export function packRows(
  rows: Uint8Array[],
  nodeCount: number,
): { buf: Buffer; rowBytes: number };

/**
 * Score how well the collider sits inside the tree's box, in the identity
 * frame and with Y and Z negated. A better-fitting flipped frame means the two
 * are not in the same frame and the bake must be refused.
 */
export function frameFit(
  nodes: VisibilityNode[],
  positions: ArrayLike<number>,
): { identity: number; flipped: number; treeMin: number[]; treeMax: number[] };

/** Per node: 1 if any of its box samples is reachable from the eye. */
export function visibleFrom(
  occ: Uint8Array,
  grid: VoxelGrid,
  nodes: VisibilityNode[],
  eye: EyePos,
): Uint8Array;

/** Per node: 1 if inside a level camera's frustum at the given yaw. Same five
 *  planes as shls/src/runtime/select.ts nodeCoverage. */
export function inFrustum(
  nodes: VisibilityNode[],
  eye: EyePos,
  yaw: number,
): Uint8Array;

export interface BakeResult {
  meta: unknown;
  nodes: VisibilityNode[];
  cells: Eye[];
  /** Per cell, per node: 1 if visible ignoring the frustum. */
  rows: Uint8Array[];
  grid: VoxelGrid;
  occ: Uint8Array;
}

export function bake(opts: {
  lodMetaPath: string;
  colliderPath: string;
  cellM?: number;
  voxelM?: number;
  eyeM?: number;
  log?: (message: string) => void;
}): BakeResult;

// Which nodes a player can SEE from where a player can STAND: the runtime
// side of scripts/bake-node-visibility.mjs.
//
// WHY. SHLS's renderer culls node boxes against the frustum, which is the same
// test PlayCanvas's renderer does, so culling is at parity and nothing in the
// splat path has ever asked whether a node is behind a wall. Measured against
// the phone colliders (shls/bench/results/node-visibility-2026-10-04.md), it
// usually is: at the median standing position and direction, geometry hides
// most of what the frustum lets through. A hidden splat costs a projection, a
// sort key and a rasterised quad, and contributes nothing.
//
// WHAT THIS IS. A bitset of (camera cell -> visible node), baked offline
// against the arena's collision mesh and shipped beside the bundle's
// lod-meta.json. Pure: no fetch, no engine, no GPU. The caller does the IO,
// as with tree.ts.
//
// THE SAFE DIRECTION, WHICH IS THE WHOLE DESIGN. Every way this can be wrong
// has to err towards drawing too much, because culling a node the camera can
// actually see punches a hole in the scene, and that is exactly how the
// per-splat Hi-Z cull this project tried before failed, and why it is off. So:
//   - a camera in a cell the bake never visited gets `null`, meaning "no
//     opinion, draw everything";
//   - rows are dilated over the 3x3 cell neighbourhood at bake time, so a row
//     is a superset of what any camera inside that cell can see;
//   - the voxelisation samples triangles rather than testing exact overlap, so
//     a pinhole reports a node MORE visible than it is.
// A node is never hidden because the bake was imprecise. It is only ever
// drawn when it did not need to be.
//
// FRAME. Positions are in the CAPTURE frame, the same frame as the tree's node
// bounds (tree.ts), where up is -Y for the arenas baked so far. The bench
// already has this position: score.ts localFrame() converts the world pose and
// hands `localView.pos` to the runtime. Feeding a WORLD position in here
// silently reads the wrong cell.

/** The JSON header written beside visibility.bin. */
export interface ShlsVisibilityHeader {
  version: number;
  /** Metres per camera cell. */
  cellM: number;
  /** Nodes per row, which must equal the tree's nodeCount. */
  nodeCount: number;
  /** Bytes per row, nodeCount rounded up to whole bytes. */
  rowBytes: number;
  /** Row index per "i,j", i = floor(x / cellM), j = floor(z / cellM). */
  cells: Record<string, number>;
  /** True if rows were dilated over the 3x3 neighbourhood. Undilated rows are
   *  a measurement artefact and must not be shipped; see the header note. */
  dilated?: boolean;
}

export interface ShlsVisibility {
  readonly cellM: number;
  readonly nodeCount: number;
  readonly cellCount: number;
  /**
   * Is this node visible from this capture-frame position? True when the
   * position falls outside the bake, so an unknown place draws everything.
   */
  visible(pos: readonly [number, number, number], node: number): boolean;
  /**
   * The whole row for a position, or null when the bake has no opinion.
   * Cheaper than `visible` in a per-node loop: look the row up once.
   */
  rowFor(pos: readonly [number, number, number]): Uint8Array | null;
}

/**
 * Build the lookup from a parsed header and the raw bitset.
 *
 * Throws on a nodeCount that disagrees with the tree, because that is the one
 * failure that is silent and unbounded: the bitset is indexed by node, so a
 * bake from a different build of the bundle masks the WRONG nodes and the
 * scene loses pieces of itself with no error anywhere. Better to refuse and
 * fall back to no occlusion than to draw a corrupted town.
 */
export function shlsVisibility(
  header: ShlsVisibilityHeader,
  bin: Uint8Array,
  treeNodeCount: number,
): ShlsVisibility {
  if (header.nodeCount !== treeNodeCount) {
    throw new Error(
      `visibility bake is for ${header.nodeCount} nodes, tree has ${treeNodeCount}`,
    );
  }
  if (header.dilated === false) {
    throw new Error('visibility bake is undilated; it can cull nodes the camera can see');
  }
  const { cellM, rowBytes, cells } = header;
  const rowCount = Object.keys(cells).length;
  if (bin.length < rowCount * rowBytes) {
    throw new Error(`visibility bin is ${bin.length}B, needs ${rowCount * rowBytes}B`);
  }
  // ONE copy, so the padding can be written without touching the caller's
  // buffer. Every bit from nodeCount up is SET: a node the bake never saw, the
  // environment layer appended after the leaves above all, must read as
  // visible. Left at zero it read as hidden, and the captured sky was
  // auctioned as occluded (and dropped outright under ?shlsoccdraw=1).
  const own = bin.slice(0, rowCount * rowBytes);
  const tail = header.nodeCount & 7;
  const padMask = tail === 0 ? 0 : (0xff << tail) & 0xff;
  if (padMask) for (let r = 0; r < rowCount; r++) own[r * rowBytes + rowBytes - 1] |= padMask;
  bin = own;
  // Rows are handed out as views into that one buffer, and a caller that holds
  // a row across frames still sees the right bytes.
  const rows = new Map<number, Uint8Array>();
  const rowOf = (idx: number): Uint8Array => {
    let r = rows.get(idx);
    if (!r) {
      r = bin.subarray(idx * rowBytes, (idx + 1) * rowBytes);
      rows.set(idx, r);
    }
    return r;
  };
  const indexFor = (pos: readonly [number, number, number]): number | undefined =>
    cells[`${Math.floor(pos[0] / cellM)},${Math.floor(pos[2] / cellM)}`];

  return {
    cellM,
    nodeCount: header.nodeCount,
    cellCount: rowCount,
    rowFor(pos) {
      const idx = indexFor(pos);
      return idx === undefined ? null : rowOf(idx);
    },
    visible(pos, node) {
      const idx = indexFor(pos);
      if (idx === undefined) return true;
      return rowHas(rowOf(idx), node);
    },
  };
}

/** Read one node's bit out of a row from `rowFor`. A node past the end of the
 *  row is one the bake never saw, and is visible. */
export function rowHas(row: Uint8Array, node: number): boolean {
  const b = row[node >> 3];
  return b === undefined || (b & (1 << (node & 7))) !== 0;
}

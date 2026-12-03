// The SHLS runtime's view of a streamed scene: nodes (places), the levels of
// detail each one has, and which file slice holds each level. Flat typed
// arrays, built once, read every selection.
//
// Source today: a `lod-meta.json` octree (the SOG streaming layout written by
// splat-transform), read by our own parser. Only leaves carry levels there;
// inner nodes are grouping and are dropped. A file holds many nodes' slices at
// one level ([offset, offset + count) in its splat order).
//
// ERROR. Each level's error is ln(finest count / level count): 0 at the
// finest level, about 0.69 a level where each level halves the splats. It is
// what the renderer's own fallback estimates when a bake carries no error
// table (PlayCanvas 2.22 #9233 measured it within 2-17% of authored errors),
// and it needs nothing but the counts. A level a node does not have is marked
// by file -1.

export interface ShlsTree {
  nodeCount: number;
  levels: number;
  /** min xyz, max xyz per node, octree-local frame. */
  bounds: Float32Array;
  /** [node * levels + level]: file index, -1 if the node lacks the level. */
  file: Int32Array;
  offset: Int32Array;
  count: Int32Array;
  /** ln(finest / level) per [node * levels + level]; Infinity if absent. */
  error: Float32Array;
  /** Coarsest level each node has (the fallback that is always wanted). */
  coarsest: Int16Array;
  /** Files, by index: URL (relative to the index) and total splats. */
  fileUrls: string[];
  fileSplats: Float64Array;
  /** Splats with every node at its finest / coarsest level. */
  finestTotal: number;
  coarsestTotal: number;
}

interface LodMetaNode {
  bound?: { min: number[]; max: number[] };
  children?: LodMetaNode[];
  lods?: Record<string, { file: number; offset?: number; count?: number }>;
}
export interface LodMeta {
  lodLevels: number;
  filenames: string[];
  tree: LodMetaNode;
  /**
   * Splats each file really holds, when the index knows.
   *
   * WHY IT CANNOT BE INFERRED FROM THE TREE. `fileSplats` below is otherwise
   * the largest `offset + count` the tree REFERENCES in a file, which is the
   * file's real size only while the tree references all of it. A repack that
   * moves some slices into a new file leaves the old one referenced but with a
   * smaller referenced extent, and then a pool sized from that extent is too
   * small for what loading the file actually costs: the pool fills while the
   * runtime still believes it has room, the allocation fails, and the file is
   * retried for ever.
   *
   * Measured on a level-pure shell repack: two of seven bundles came out short,
   * by one page and by eight. So when the index carries the real counts they
   * win, and when it does not the referenced extent is still the best guess
   * available.
   */
  fileSplats?: number[];
  /**
   * The bundle's ENVIRONMENT layer, a SOG meta path relative to the index:
   * splats that belong to no octree node (the far field and the captured sky)
   * and that a renderer keeps resident and draws on every frame, never
   * level-of-detail evaluated. splat-transform writes one for captures that
   * have them. See withEnvironment.
   */
  environment?: string;
}

export function treeFromLodMeta(meta: LodMeta): ShlsTree {
  const L = meta.lodLevels;
  const leaves: LodMetaNode[] = [];
  const stack: LodMetaNode[] = [meta.tree];
  while (stack.length) {
    const n = stack.pop() as LodMetaNode;
    if (n.children) for (let i = n.children.length - 1; i >= 0; i--) stack.push(n.children[i]);
    if (n.lods && n.bound) leaves.push(n);
  }
  const N = leaves.length;
  const bounds = new Float32Array(N * 6);
  const file = new Int32Array(N * L).fill(-1);
  const offset = new Int32Array(N * L);
  const count = new Int32Array(N * L);
  const error = new Float32Array(N * L).fill(Infinity);
  const coarsest = new Int16Array(N).fill(-1);
  const fileSplats = new Float64Array(meta.filenames.length);
  let finestTotal = 0, coarsestTotal = 0;
  leaves.forEach((n, i) => {
    bounds.set([...n.bound!.min, ...n.bound!.max], i * 6);
    let finest = -1;
    for (let l = 0; l < L; l++) {
      const v = n.lods![String(l)];
      if (!v || v.file == null || v.file < 0 || !(v.count && v.count > 0)) continue;
      const k = i * L + l;
      file[k] = v.file;
      offset[k] = v.offset ?? 0;
      count[k] = v.count;
      // The declared size if the index has one, else the referenced extent.
      fileSplats[v.file] = Math.max(fileSplats[v.file], meta.fileSplats?.[v.file] ?? 0, (v.offset ?? 0) + v.count);
      if (finest < 0) finest = l;
      coarsest[i] = l;
    }
    if (finest < 0) return;
    const c0 = count[i * L + finest];
    for (let l = finest; l < L; l++) {
      const k = i * L + l;
      if (file[k] >= 0) error[k] = Math.log(c0 / count[k]);
    }
    finestTotal += c0;
    coarsestTotal += count[i * L + coarsest[i]];
  });
  return {
    nodeCount: N, levels: L, bounds, file, offset, count, error, coarsest,
    fileUrls: meta.filenames.slice(), fileSplats, finestTotal, coarsestTotal,
  };
}

/**
 * The tree with the bundle's environment layer appended as ONE more node.
 *
 * WHY A NODE AND NOT A SIDE CHANNEL. A node with a single level is exactly the
 * behaviour the layer needs, from code that already exists: its only level is
 * its coarsest, so the runtime pins it (fetched first, never let go), shows it
 * whenever it is resident and never offers it an upgrade; the renderer draws
 * it like any other slice. Leaving it out is what the first browser frame
 * showed (2026-10-13): the engine path drew the captured sky from this file
 * and SHLS, which read only the octree's leaves, drew the clear colour.
 *
 * `bounds` is min xyz, max xyz in the tree's frame — the layer's whole
 * extent, so a frustum test keeps it whenever any of it can be on screen.
 * The new node is the LAST index, so an occlusion bake indexed by the
 * octree's leaves still lines up with every node before it.
 */
export function withEnvironment(tree: ShlsTree, file: string, count: number, bounds: ArrayLike<number>): ShlsTree {
  if (!(count > 0) || bounds.length < 6) return tree;
  const N = tree.nodeCount, L = tree.levels, N1 = N + 1;
  const grow = <T extends Int32Array | Float32Array>(a: T, make: (n: number) => T, fill: number): T => {
    const out = make(N1 * L);
    out.fill(fill);
    out.set(a);
    return out;
  };
  const fileIndex = tree.fileUrls.length;
  const file_ = grow(tree.file, (n) => new Int32Array(n), -1);
  const offset = grow(tree.offset, (n) => new Int32Array(n), 0);
  const count_ = grow(tree.count, (n) => new Int32Array(n), 0);
  const error = grow(tree.error, (n) => new Float32Array(n), Infinity);
  const k = N * L;
  file_[k] = fileIndex; offset[k] = 0; count_[k] = count; error[k] = 0;
  const b = new Float32Array(N1 * 6);
  b.set(tree.bounds);
  b.set(Array.from(bounds).slice(0, 6), N * 6);
  const coarsest = new Int16Array(N1);
  coarsest.set(tree.coarsest);
  coarsest[N] = 0;
  const fileSplats = new Float64Array(fileIndex + 1);
  fileSplats.set(tree.fileSplats);
  fileSplats[fileIndex] = count;
  return {
    nodeCount: N1, levels: L, bounds: b, file: file_, offset, count: count_, error, coarsest,
    fileUrls: [...tree.fileUrls, file], fileSplats,
    finestTotal: tree.finestTotal + count, coarsestTotal: tree.coarsestTotal + count,
  };
}

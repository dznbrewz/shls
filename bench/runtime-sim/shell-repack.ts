// Simulate a level-pure shell, so the prize can be measured before anything is
// re-baked.
//
// WHAT IS WRONG WITH THE BUNDLES WE HAVE. splat-transform's streaming layout
// emits roughly fixed-size files (~500k splats, ~6 MB). The coarse end of the
// ladder holds far fewer splats than one file, so those splats end up as tiny
// tails inside files dominated by finer levels. Measured on the three streamed
// towns, MB per million splats actually needed at that level:
//
//   level        L0-L4   L5     L6     L7
//   la-sarraz    ~11.7   28.9   69.8   151.2
//   aix          ~11.3   38.8   77.5    --
//   la-filature  ~11.1   38.7   77.2    --
//
// Bytes per STORED splat are uniform (10.80-12.28 B, median 11.70), so every
// bit of that inflation is over-fetch: whole files downloaded for a handful of
// wanted splats. One la-sarraz file holds 526,619 splats at L4 and exactly TWO
// at L7; pinning the node that owns those two splats costs 6 MB.
//
// It lands on the worst possible thing. The runtime pins every node's coarsest
// level, fetches it before anything else and never lets it go, because that is
// what makes the first picture complete. On la-sarraz that shell is 254,102
// splats delivered by 38.4 MB of files -- 13x what the same splats cost stored.
//
// WHAT THIS DOES. Repoints every node's coarsest level at one synthetic
// level-pure file holding exactly those splats, priced at the bundle's own
// median bytes-per-splat. Nothing else about the tree changes and the runtime
// is not touched at all: it already pins "the file holding each node's coarsest
// level", so a level-pure shell is pinned correctly with no new code. That is
// the point of measuring it this way -- it isolates the layout from the policy.
//
// It is an upper bound, not a promise: a real bake also has per-file JSON and
// WebP overheads that a synthetic file priced at the median does not pay.

import type { ShlsTree } from '../../src/runtime/tree';

export interface RepackResult {
  tree: ShlsTree;
  /** Wire bytes per file, with the synthetic shell appended. */
  fileBytes: number[];
  shellFile: number;
  shellSplats: number;
  shellBytes: number;
  /** What the shell cost under the bundle's own layout. */
  beforeFiles: number;
  beforeBytes: number;
}

/** Median bytes per stored splat over the files that hold any. */
export function bytesPerSplat(tree: ShlsTree, fileBytes: number[]): number {
  const r: number[] = [];
  for (let f = 0; f < fileBytes.length; f++) {
    if (tree.fileSplats[f] > 0) r.push(fileBytes[f] / tree.fileSplats[f]);
  }
  r.sort((a, b) => a - b);
  return r.length ? r[r.length >> 1] : 0;
}

export function repackShell(tree: ShlsTree, fileBytes: number[]): RepackResult {
  const N = tree.nodeCount, L = tree.levels;
  const bps = bytesPerSplat(tree, fileBytes);

  // What the shell costs today: the whole of every file that holds some node's
  // coarsest level.
  const before = new Set<number>();
  for (let i = 0; i < N; i++) {
    const c = tree.coarsest[i];
    if (c >= 0) before.add(tree.file[i * L + c]);
  }
  let beforeBytes = 0;
  for (const f of before) beforeBytes += fileBytes[f];

  const shellFile = fileBytes.length;
  const file = tree.file.slice();
  const offset = tree.offset.slice();
  let shellSplats = 0;
  for (let i = 0; i < N; i++) {
    const c = tree.coarsest[i];
    if (c < 0) continue;
    const k = i * L + c;
    file[k] = shellFile;
    offset[k] = shellSplats;
    shellSplats += tree.count[k];
  }

  const fileSplats = new Float64Array(shellFile + 1);
  fileSplats.set(tree.fileSplats);
  fileSplats[shellFile] = shellSplats;

  return {
    tree: { ...tree, file, offset, fileSplats, fileUrls: [...tree.fileUrls, 'shell.synthetic.json'] },
    fileBytes: [...fileBytes, Math.round(shellSplats * bps)],
    shellFile,
    shellSplats,
    shellBytes: Math.round(shellSplats * bps),
    beforeFiles: before.size,
    beforeBytes,
  };
}

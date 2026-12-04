// The occlusion bake, made height-aware (2026-10-31).
//
// WHY. The 1.6 m bake (visibility.*) answers "what is hidden from head
// height", and the camera is usually higher: a shoulder or chase camera, a
// drone. On 30 October the draw skipped what that bake called hidden and
// moving around showed blank patches that filled in on approach, because a
// higher camera sees over walls and hedges the 1.6 m eye cannot. So it went
// back to the budget auction, and the frame rate it bought (11.75 -> 21.5 fps
// at the la-sarraz walk spawn on an Intel UHD 620) went with it.
//
// WHAT. A second bake from 6 m over the same standing cells
// (visibility-high.*, the bake run with SHLS_EYE_M=6)
// carries each row's eye height. A row is then only trusted while a bake
// covers the camera:
//   up to MARGIN_M above the 1.6 m eye   the 1.6 m row
//   up to MARGIN_M above the 6 m eye     the union of both rows
//   higher                                no row: nothing is called hidden
// The union is the conservative answer between the two: a node either eye
// sees is drawn. Pure; no engine.

import type { ShlsVisibility } from './visibility';

/** How far above a baked eye the camera may be before that row stops counting. */
export const HEIGHT_MARGIN_M = 0.5;

export interface HeightAwareVisibility extends ShlsVisibility {
  readonly heightAware: true;
}

/**
 * Combine the 1.6 m and raised bakes. `eyeYHigh[row]` is the raised eye's
 * capture-frame Y for that row (up is -Y, so higher means smaller Y), and the
 * two bakes must share their cells (the loader checks). Returns null if the
 * shapes disagree.
 */
export function heightAwareVisibility(
  low: ShlsVisibility,
  high: ShlsVisibility,
  lowEyeM: number,
  highEyeM: number,
  eyeYHigh: readonly number[],
  margin = HEIGHT_MARGIN_M,
): HeightAwareVisibility | null {
  if (low.nodeCount !== high.nodeCount || low.cellCount !== high.cellCount) return null;
  if (eyeYHigh.length !== low.cellCount || !(highEyeM > lowEyeM)) return null;
  const rise = highEyeM - lowEyeM;
  // Which row: shlsVisibility hands out one view per row into its own copy
  // of the bitset, at byteOffset row * rowBytes, and the two bakes share their
  // cells, so the low row's view names the index in both.
  const union = new Map<number, Uint8Array>();
  const rowFor = (pos: readonly [number, number, number]): Uint8Array | null => {
    const lowRow = low.rowFor(pos);
    if (!lowRow) return null;
    const idx = lowRow.byteOffset / Math.max(1, lowRow.byteLength);
    const highEyeY = eyeYHigh[idx];
    const lowEyeY = highEyeY + rise;
    // Height above an eye is (eye Y - camera Y), up being -Y.
    if (lowEyeY - pos[1] <= margin) return lowRow;
    if (highEyeY - pos[1] > margin) return null;
    let u = union.get(idx);
    if (!u) {
      const highRow = high.rowFor(pos);
      if (!highRow) return null;
      u = new Uint8Array(lowRow.length);
      for (let i = 0; i < u.length; i++) u[i] = lowRow[i] | highRow[i];
      union.set(idx, u);
    }
    return u;
  };
  return {
    heightAware: true,
    cellM: low.cellM,
    nodeCount: low.nodeCount,
    cellCount: low.cellCount,
    rowFor,
    visible(pos, node) {
      const row = rowFor(pos);
      if (!row) return true;
      const b = row[node >> 3];
      return b === undefined || (b & (1 << (node & 7))) !== 0;
    },
  };
}

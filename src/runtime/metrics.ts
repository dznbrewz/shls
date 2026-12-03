// One quality score for any streamed-splat path, whatever it chose to want:
// the on-screen error of what is shown.
//
// Per node inside the frustum, the error of the level it shows
// (tree.error: ln(finest / shown), 0 at full detail), weighted by the pixels
// it covers; a node showing nothing scores its coarsest level's error plus
// one (worse than any picture). The result is the pixel-weighted mean, so 0 is
// everything in view at full detail and each level short adds about 0.69.
//
// Why a new score: the engine-loop bench's "detail" is drawn / WANTED, which
// is only fair between paths that want the same thing. SHLS chooses its own
// levels, so both paths are scored against the capture instead.

import type { ShlsTree } from './tree';
import type { Selection } from './select';

export function screenError(tree: ShlsTree, sel: Pick<Selection, 'inView' | 'pixels'>, shown: ArrayLike<number>): number {
  const L = tree.levels;
  let w = 0, e = 0;
  for (let i = 0; i < tree.nodeCount; i++) {
    if (!sel.inView[i] || tree.coarsest[i] < 0) continue;
    const s = shown[i];
    const err = s >= 0 ? tree.error[i * L + s] : tree.error[i * L + tree.coarsest[i]] + 1;
    w += sel.pixels[i];
    e += sel.pixels[i] * err;
  }
  return w > 0 ? e / w : 0;
}

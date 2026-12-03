// The CPU half of the SHLS renderer (renderer.ts), pure so it is testable
// without a GPU: which pool ranges a set of shown slices covers, and which
// slices a camera can see.

export interface SliceLike {
  file: number; offset: number; count: number;
  bounds?: ArrayLike<number>;
}

/**
 * Shown slices -> (virtual start, pool start) pairs, one per page run. A file
 * lives in pages of `page` splats that need not be contiguous in the pool, so
 * a slice crossing a page boundary becomes two runs. Slices of files not in
 * `pagesOf` are skipped. Returns the flat pairs and the total splats.
 */
export function slicesToIntervals(
  slices: SliceLike[],
  pagesOf: (file: number) => { pages: number[]; count: number } | undefined,
  page: number,
): { pairs: number[]; total: number } {
  const pairs: number[] = [];
  let virt = 0;
  for (const s of slices) {
    const f = pagesOf(s.file);
    if (!f || s.count <= 0) continue;
    let at = s.offset;
    let left = Math.min(s.count, f.count - s.offset);
    while (left > 0) {
      const p = Math.floor(at / page);
      const within = at % page;
      const run = Math.min(left, page - within);
      pairs.push(virt, f.pages[p] * page + within);
      virt += run; at += run; left -= run;
    }
  }
  return { pairs, total: virt };
}

/** Frustum planes (a, b, c, d; inside is >= 0) from a column-major
 *  clip-from-local matrix, WebGPU depth 0..1 (Gribb-Hartmann). */
export function frustumPlanesOf(m: ArrayLike<number>): number[][] {
  const row = (r: number) => [m[r], m[4 + r], m[8 + r], m[12 + r]];
  const r0 = row(0), r1 = row(1), r2 = row(2), r3 = row(3);
  return [
    r3.map((v, k) => v + r0[k]), r3.map((v, k) => v - r0[k]),
    r3.map((v, k) => v + r1[k]), r3.map((v, k) => v - r1[k]),
    r2, r3.map((v, k) => v - r2[k]),
  ];
}

/** Does the box (min xyz, max xyz) meet the frustum? Conservative. */
export function boxInFrustum(planes: number[][], b: ArrayLike<number>): boolean {
  for (const pl of planes) {
    const x = pl[0] >= 0 ? b[3] : b[0], y = pl[1] >= 0 ? b[4] : b[1], z = pl[2] >= 0 ? b[5] : b[2];
    if (pl[0] * x + pl[1] * y + pl[2] * z + pl[3] < 0) return false;
  }
  return true;
}

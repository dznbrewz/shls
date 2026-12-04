// A hard ceiling on a Gaussian's world radius — WGSL injected into the GSplat
// work-buffer shader.
//
// THE DEFECT, MEASURED 2026-10-09. Three of the eleven live captures carry
// Gaussians hundreds of metres across. Largest splat radius per live bake, read
// out of the `scales.codebook` in the tracked meta.json files:
//
//   la-filature-sog-merged    974.4 m    broken
//   aix-sog-merged            643.9 m    broken
//   perry-road-sog            270.5 m    broken
//   lourmarin-sog-merged       12.8 m    clean
//   lisbon-sog                 12.2 m    clean
//   la-sarraz-sog               8.2 m    clean
//   olsztyn-sog-lod             7.1 m    clean
//   tubingen-sog-lod            4.4 m    clean
//   aachen-nosh-sog             3.3 m    clean
//   ludlow-sog                  3.1 m    clean
//   muggia-sog                  2.8 m    clean
//
// EIGHT CLEAN CAPTURES UNDER 13 m IS WHAT MAKES 20 m DEFENSIBLE. The first pass
// measured only the five arenas in the host application and the host application
// and reported "two of five", which missed perry-road entirely: the registry is
// spread over six files (arenas-olsztyn, -shimoda, -sog-only, -supersplat,
// -xgrids and arenas.ts) and counting from two of them is counting from a third
// of the product. The clamp already covered perry-road; the description of it
// did not.
//
// Read over the files each octree REFERENCES (lod-meta.json's `filenames`),
// NOT every meta.json on disk. The first pass globbed the directory and
// reported la-sarraz at 252.6 m, which would have put a town that reads sharp
// into the broken group: that file is a leftover from an older bake and is
// absent from the manifest, so nothing ever loads it. What is on disk is not
// what is rendered. The gap between the two groups is more than fiftyfold,
// which is what makes a 20 m ceiling a cap on the impossible rather than a
// tuning parameter.
//
// A 644 m Gaussian seen from inside a 489 x 54 x 622 m district is a soft
// translucent sheet across the whole frame. A handful of them veil everything
// past the camera's immediate surroundings, at every depth at once, and nothing
// at runtime could sharpen them: more budget buys more splats BEHIND the veil,
// and holding the loading cover longer only waits for the veil to finish
// arriving. It is the reason aix and la-filature read soft while ludlow,
// la-sarraz and lourmarin read sharp, and the ordering of that table is the
// ordering of the complaints.
//
// The same outliers are what inflate aix's octree root bound to 6677 x 6479 x
// 6576 m against 489 x 54 x 622 m of actual content, a 10.7x inflation, and
// what create its 227 leaf cells kilometres across holding about a hundred
// splats each. One cause, two symptoms.
//
// WHY THE SHADER AND NOT THE DATA. The codebook lives in tracked meta.json, so
// clamping it there is a committed one-line-per-file edit and was the first
// plan. Two things beat it. The per-level metas are fetched from R2 by URLs the
// ENGINE derives from lod-meta.json's `filenames`, and only lod-meta.json has an
// entry in ARENA_ASSET_VERSIONS — so the 56 files carrying the codebooks get no
// `?v=` token and a returning browser holding an immutable copy would keep the
// old sizes. And a data fix is per bake: it would leave la-sarraz's 253 m, and
// the next capture through the pipeline, to be found by somebody's eye again.
// A clamp in the renderer is one place, covers every bake present and future,
// and needs no upload.
//
// WHY BAKING ONCE IS CORRECT HERE, which is the trap next door. The
// copy-to-work-buffer pass is INCREMENTAL: gsplat-manager only re-renders
// chunks in `needsUpload`, so whatever a modifier computes is frozen into the
// work buffer at the pose the chunk happened to stream in at. That is what
// turned near-fade into a veil of stale alpha stamps (the autopsy is at the top
// of near-fade-modifier.ts) and it is why that one is off. A size ceiling is
// VIEW-INDEPENDENT: the answer does not depend on where the camera was, so
// freezing it is not a staleness bug, it is a free optimisation. Per-chunk,
// once, then nothing per frame.
//
// PER-AXIS `min`, NOT A UNIFORM RESCALE. A real wall slab is legitimately
// anisotropic, large across two axes and thin on the third. Scaling the whole
// vector down by its longest axis would thicken the thin one and fatten every
// slab in the town. Clamping each axis independently caps extent and leaves
// thinness alone.
//
// NO UNIFORMS, DELIBERATELY. Same reasoning near-fade-modifier.ts gives: the
// ceiling is baked into the source string, so there is no binding to get wrong
// and this modifier cannot fail at runtime for a binding reason. Changing the
// ceiling rebuilds the shader, which is what `?scaleclamp=N` does.
//
// COORDINATE SPACE. `scale` is in WORLD units by the time this hook runs —
// matrix_model is applied upstream by the copy-to-work-buffer chunk, the same
// contract hiz-modifier.ts documents for `modifiedCenter`. So the ceiling is
// plain metres.
//
// REQUIRES UNIFIED MODE, AND BOTH RENDER PATHS QUALIFY. setWorkBufferModifier
// is stored and silently ignored on a non-unified component, so the first pass
// at this wired only streamed-sog.ts and wrote that "the ladder path cannot, and
// does not need it". Both halves of that were wrong:
//
//   it can      the host application mounts every rung with
//               `unified: true` (the engine defaults it to true in 2.21.4 and
//               deprecates non-unified outright), so the hook is live there.
//   it needs to perry-road is `streamedDefault: false`, so it boots the LADDER
//               and never reaches the streamed mount at all. Its rung 3 IS
//               bundle level 3, 5,699,029 splats, carrying the same 270.5 m
//               Gaussians. Measured per level, the outliers survive every rung
//               and get WORSE as decimation merges them: aix runs 377 m at
//               level 0 and 643.9 m at level 6.
//
// So it is wired in both, which also covers the case neither covered alone: a
// streamed mount that fails falls through to the ladder, and aix's rungs would
// have been veiled there even with the streamed path fixed.
//
// The one mount deliberately left out is locomotion-splats.ts's `full-res`
// entity, the `?full=1` inspect path: it loads `inspectUrl`, an archive-only
// capture nothing in the game opens, and it is the one gsplat site in the repo
// that does not pass `unified`.

/**
 * The ceiling, in metres.
 *
 * 20 m is chosen against the CLEAN bakes rather than against taste: lourmarin's
 * largest real splat is 13 m and ludlow's is 3 m, so 20 m is comfortably above
 * anything a town that reads sharp actually contains. That makes this a cap on
 * the impossible rather than a judgement about geometry, which is the only kind
 * of constant worth hard-coding here. The companion spec pins the relationship
 * both ways.
 */
export const SPLAT_SCALE_CEILING_M = 20;

/**
 * The ceiling grows with a splat's distance from the scene origin: a splat may
 * be this fraction of its own distance across before the clamp touches it.
 *
 * THE SKY, MEASURED 2026-10-15. A flat 20 m cap also clipped the captured sky.
 * Every splat over 20 m in the live bakes, in the environment layers AND in
 * the merged octrees of aix and la-filature, sits 150-1400 m from the origin,
 * none inside 300 m bar a couple on aachen, at a size/distance of 0.03-0.27
 * (p90 0.05-0.12). Cut to 20 m those became separate dots against the clear
 * colour, and the sky read as blobs where SuperSplat drew it smooth. 0.3 sits
 * above every measured sky ratio, and inside 67 m of the origin, which is the
 * town, the flat 20 m still holds, which is where a veil would sit.
 *
 * The town's gsplat entity is never translated (rotation and scale only, see
 * streamed-sog.ts / shls-town.ts), so world distance from the origin IS
 * distance from the scene centre and needs no uniform.
 */
export const SPLAT_SCALE_DISTANCE_RATIO = 0.3;

/**
 * Build the modifier source for a given ceiling.
 *
 * All three hooks are declared because the engine's shader expects all three to
 * exist; the two we do not use are empty, exactly as hiz-modifier.ts leaves
 * `modifySplatCenter` and near-fade leaves the scale hook.
 */
export function splatScaleClampWgsl(ceilingM = SPLAT_SCALE_CEILING_M): string {
  // toFixed(1) so the literal is always a WGSL float. A bare `20` is an
  // integer literal and `min(vec3f, vec3i)` does not compile.
  const c = ceilingM.toFixed(1);
  return `
fn modifySplatCenter(center: ptr<function, vec3f>) {
}
fn modifySplatRotationScale(
  originalCenter: vec3f, modifiedCenter: vec3f,
  rotation: ptr<function, vec4f>, scale: ptr<function, vec3f>
) {
  // Per axis, so an anisotropic slab keeps its thin axis thin. The ceiling
  // grows with distance so the far sky keeps its size (SPLAT_SCALE_DISTANCE_RATIO).
  let ceiling = max(${c}, ${SPLAT_SCALE_DISTANCE_RATIO.toFixed(2)} * length(originalCenter));
  *scale = min(*scale, vec3f(ceiling));
}
fn modifySplatColor(center: vec3f, color: ptr<function, vec4f>) {
}
`;
}

/** Shape of the PlayCanvas 2.4+ API, which our types don't describe. */
interface WorkBufferModifiable {
  setWorkBufferModifier?: (v: { wgsl: string; glsl: string }) => void;
}

/**
 * Attach the clamp to a unified gsplat component. Returns whether it took.
 *
 * Tolerant by design, for the reason near-fade gives: a missing API on an
 * engine upgrade should cost the clamp, not the scene. `glsl` is empty because
 * this project is WebGPU-only and both existing call sites pass '' too.
 */
export function attachSplatScaleClamp(
  gsplatComponent: unknown,
  ceilingM = SPLAT_SCALE_CEILING_M,
): boolean {
  const c = gsplatComponent as WorkBufferModifiable | null;
  if (!c || typeof c.setWorkBufferModifier !== 'function') return false;
  try {
    c.setWorkBufferModifier({ wgsl: splatScaleClampWgsl(ceilingM), glsl: '' });
    return true;
  } catch {
    return false;
  }
}

/**
 * `?scaleclamp=N` — move the ceiling to N metres, or `0` to turn it off.
 *
 * 0 is a real instruction and the A/B for the whole change: it renders the
 * towns exactly as they were before 2026-10-09, veil included, which is the
 * only way to see what this is worth. So an empty value has to be rejected
 * before Number('') coerces it to that instruction by accident, the same trap
 * readRevealFloorOverride documents.
 */
export function readScaleClampOverride(search: string): number | null {
  try {
    const raw = new URLSearchParams(search).get('scaleclamp');
    if (raw == null || raw.trim() === '') return null;
    const n = Number(raw);
    return Number.isFinite(n) && n >= 0 ? n : null;
  } catch {
    return null;
  }
}

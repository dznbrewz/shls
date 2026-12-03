// WGSL for the SHLS splat renderer (renderer.ts). Written for SHLS; the maths
// follows PlayCanvas 2.21.4's GPU-sort path so the two pictures can be
// compared (compute-gsplat-common.js computeSplatCov, compute-gsplat-projector
// .js, vert/gsplatHybrid.js, frag/gsplat.js), and the sort uses the same
// subgroup-free trick as its 4-bit radix sort (per-digit bitmasks over the
// workgroup's threads, countOneBits for a stable local rank), so it runs on
// devices without subgroups (Intel UHD 620, Firefox).
//
// UNITS. PlayCanvas's covariance is in HALF-pixel units: focal = viewport
// width x P00 (twice the pixel focal), the 0.3 low-pass and minPixelSize are
// in those units, and a corner offset converts to clip space with w / width
// (not 2w / width). Kept as is, so the look matches.
//
// SPLAT POOL, 8 u32 a splat:
//   0-2 centre xyz (f32)       3 colour rg (f16x2)      4 colour b, opacity
//   5 scale xy (f16x2)         6 scale z, rot x         7 rot y, rot z
// Rotation is a unit quaternion with w >= 0 stored as xyz; w is rebuilt.
//
// PROJECTED, 8 u32 per visible splat: clip xyzw (f32 x4), axis v1 (f16x2),
// axis v2 (f16x2), colour rg (f16x2), colour b + alpha (f16x2).
//
// SURFACE (only with a shading stage), 4 u32 per visible splat: world centre
// xyz (f32 x3) and the splat's own surface normal, packed as the lighting
// hook packs it (the host's splat-lighting shader chunk): its flattest axis in
// world space, octahedral 12 + 12 bits, and how flat it is (1 - smallest
// scale / middle scale) in the top 8 bits.

export const WG = 256;
/** Elements each sort thread handles. */
export const SORT_EPT = 4;
export const SORT_WG_ELEMS = WG * SORT_EPT;
export const SORT_BITS = 20;
export const SCAN_BLOCK = 512;

const common = /* wgsl */ `
struct Frame {
  modelView: mat4x4f,
  viewProj: mat4x4f,     // world (model applied) -> clip
  model: mat4x4f,
  viewportWidth: f32,
  viewportHeight: f32,
  focal: f32,            // viewport width x P00 (half-pixel units)
  minPixelSize: f32,
  minContribution: f32,
  alphaClip: f32,
  logMinDist: f32,
  invLogRange: f32,
  totalActive: u32,
  intervalCount: u32,
  capacityVisible: u32,
  pad0: u32,
}
`;

/**
 * A HARD CEILING ON A GAUSSIAN'S WORLD RADIUS, per axis, in metres — the WGSL
 * the projection uses when a caller asks for one (`scaleClampM`).
 *
 * WHY A RENDERER NEEDS THIS AT ALL. Captures reach this renderer carrying
 * Gaussians hundreds of metres across: measured over one live set, three bakes
 * ran to 270.5 m, 643.9 m and 974.4 m against eight that stayed under 13 m.
 * Those three were later repaired at bake time, which is the point rather than
 * the counter-argument: a ceiling in the renderer covers the window between a
 * bad bake and somebody noticing, costs nothing on data that is already clean,
 * and does not need the bake to be re-run to take effect. A 644 m
 * Gaussian seen from inside a 489 x 54 x 622 m district is a soft translucent
 * sheet across the whole frame, at every depth at once, and nothing at runtime
 * can sharpen it — more budget only buys more splats BEHIND the veil. The gap
 * between the two groups is more than fiftyfold, which is what makes a ceiling
 * near 20 m a cap on the impossible rather than a tuning parameter.
 *
 * PER-AXIS `min`, NOT A UNIFORM RESCALE. A real wall slab is legitimately
 * anisotropic: large across two axes and thin on the third. Scaling the whole
 * vector down by its longest axis would thicken the thin one and fatten every
 * slab in the scene. Clamping each axis independently caps extent and leaves
 * thinness alone.
 *
 * WORLD METRES, NOT POOL UNITS, which is the one thing that does not carry over
 * from an engine's own version of this hook. The pool stores a splat's scale in
 * the scene's own frame; the model transform carries the placement, so the
 * ceiling is divided by the placement's scale before the comparison. The
 * placement is uniform (one scale for the scene), so the length of the model
 * matrix's first column is that scale.
 *
 * BAKED INTO THE SOURCE, NO UNIFORM. The ceiling cannot then fail at runtime
 * for a binding reason, and changing it rebuilds the pipeline, which is what a
 * caller sweeping the value wants anyway.
 */
function scaleClampWGSL(ceilingM: number): string {
  if (!(ceilingM > 0)) return 'let s = sPool;';
  // toFixed(1) so the literal is always a WGSL float: a bare `20` is an
  // integer literal and `min(vec3f, vec3i)` does not compile.
  // The ceiling grows with distance from the origin (0.3 x, in world metres)
  // so the far sky keeps its size: every capture's splats over 20 m sit
  // 150-1400 m out at a size/distance under 0.3, and a flat cap drew them as
  // dots.
  return `let modelScale = max(length(frame.model[0].xyz), 1e-6);
      let ceiling = max(${ceilingM.toFixed(1)}, 0.30 * length(world));
      let s = min(sPool, vec3f(ceiling / modelScale));`;
}

/**
 * The projection, per view kind: a colour view writes sort keys; a depth-only
 * view (a prepass, a lamp's shadow map) does not sort, so writes none; a
 * shaded colour view also writes SURFACE.
 *
 * `scaleClampM`: the per-axis world-size ceiling in metres, 0 or absent for
 * none. Every view of one scene wants the same value — a depth prepass drawn
 * from unclamped splats disagrees with the colour pass that is clamped.
 */
export function projectWGSLFor(o: { keys: boolean; surface: boolean; scaleClampM?: number }): string {
  return /* wgsl */ `
${common}
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> pool: array<u32>;
@group(0) @binding(2) var<storage, read> intervals: array<vec2u>;   // (virtual start, pool start)
@group(0) @binding(3) var<storage, read_write> projected: array<u32>;
${o.keys ? '@group(0) @binding(4) var<storage, read_write> keys: array<u32>;' : ''}
@group(0) @binding(5) var<storage, read_write> counter: array<atomic<u32>>;
${o.surface ? '@group(0) @binding(6) var<storage, read_write> surface: array<u32>;' : ''}

var<workgroup> wgCount: atomic<u32>;
var<workgroup> wgBase: u32;

fn poolIndex(v: u32) -> u32 {
  // The interval holding virtual index v: the last with start <= v.
  var lo = 0u;
  var hi = frame.intervalCount;
  while (hi - lo > 1u) {
    let mid = (lo + hi) / 2u;
    if (intervals[mid].x <= v) { lo = mid; } else { hi = mid; }
  }
  return intervals[lo].y + (v - intervals[lo].x);
}

fn octEncode(n: vec3f) -> vec2f {
  let p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
  if (n.z < 0.0) {
    return (vec2f(1.0) - abs(p.yx)) * select(vec2f(-1.0), vec2f(1.0), p >= vec2f(0.0));
  }
  return p;
}

fn quatToMat3(q: vec4f) -> mat3x3f {
  // q = (w, x, y, z), as PlayCanvas's quatToMat3 reads it.
  let r2 = q + q;
  let x = r2.x * q.w;
  let y = r2.y * q;
  let z = r2.z * q;
  let w = r2.w * q.w;
  return mat3x3f(
    vec3f(1.0 - z.z - w, y.z + x, y.w - z.x),
    vec3f(y.z - x, 1.0 - y.y - w, z.w + y.x),
    vec3f(y.w + z.x, z.w - y.x, 1.0 - y.y - z.z)
  );
}

@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) lid: u32) {
  if (lid == 0u) { atomicStore(&wgCount, 0u); }
  workgroupBarrier();
  let v = gid.x + gid.y * nwg.x * ${WG}u;
  var valid = false;
  var clip = vec4f(0.0);
  var v1 = vec2f(0.0);
  var v2 = vec2f(0.0);
  var rgba = vec4f(0.0);
  var key = 0u;
  var world = vec3f(0.0);
  var normalWord = 0u;
  if (v < frame.totalActive) {
    let p = poolIndex(v) * 8u;
    let local = vec3f(bitcast<f32>(pool[p]), bitcast<f32>(pool[p + 1u]), bitcast<f32>(pool[p + 2u]));
    let rg = unpack2x16float(pool[p + 3u]);
    let ba = unpack2x16float(pool[p + 4u]);
    let sxy = unpack2x16float(pool[p + 5u]);
    let szrx = unpack2x16float(pool[p + 6u]);
    let ryz = unpack2x16float(pool[p + 7u]);
    let opacity = ba.y;
    let viewCenter = (frame.modelView * vec4f(local, 1.0)).xyz;
    if (opacity > frame.alphaClip && viewCenter.z < 0.0) {
      world = (frame.model * vec4f(local, 1.0)).xyz;
      clip = frame.viewProj * vec4f(world, 1.0);
      let ndc = clip.xy / clip.w;
      let screen = vec2f((ndc.x * 0.5 + 0.5) * frame.viewportWidth, (ndc.y * 0.5 + 0.5) * frame.viewportHeight);
      let qxyz = vec3f(szrx.y, ryz.x, ryz.y);
      let qw = sqrt(max(0.0, 1.0 - dot(qxyz, qxyz)));
      let R = quatToMat3(vec4f(qw, qxyz));
      let sPool = vec3f(sxy.x, sxy.y, szrx.x);
      ${scaleClampWGSL(o.scaleClampM ?? 0)}
      // Rows of (R S)^T, i.e. the scaled axes, taken into view space.
      let mv = mat3x3f(frame.modelView[0].xyz, frame.modelView[1].xyz, frame.modelView[2].xyz);
      let a0 = mv * (R[0] * s.x);
      let a1 = mv * (R[1] * s.y);
      let a2 = mv * (R[2] * s.z);
      let vz = min(viewCenter.z, -0.001);
      let J1 = frame.focal / vz;
      let J2 = -J1 / vz * viewCenter.xy;
      // Screen x and y rows of the projection Jacobian, dotted with each axis.
      let b0 = vec3f(J1 * a0.x + J2.x * a0.z, J1 * a1.x + J2.x * a1.z, J1 * a2.x + J2.x * a2.z);
      let b1 = vec3f(J1 * a0.y + J2.y * a0.z, J1 * a1.y + J2.y * a1.z, J1 * a2.y + J2.y * a2.z);
      let a = dot(b0, b0) + 0.3;
      let b = dot(b0, b1);
      let c = dot(b1, b1) + 0.3;
      let det = a * c - b * b;
      let contribution = opacity * 6.283185 * sqrt(max(det, 0.0));
      let vmin = min(1024.0, min(frame.viewportWidth, frame.viewportHeight));
      let rxU = sqrt(2.0 * a);
      let ryU = sqrt(2.0 * c);
      let rx = min(rxU, vmin);
      let ry = min(ryU, vmin);
      let onScreen = !(screen.x + rx < 0.0 || screen.x - rx > frame.viewportWidth ||
                       screen.y + ry < 0.0 || screen.y - ry > frame.viewportHeight);
      if (det > 0.0 && contribution >= frame.minContribution && max(rx, ry) >= frame.minPixelSize && onScreen) {
        let cap = max(1.0, max(rxU, ryU) / vmin);
        let inv = 1.0 / (cap * cap);
        let ca = a * inv; let cb = b * inv; let cc = c * inv;
        let mid = 0.5 * (ca + cc);
        let radius = length(vec2f(0.5 * (ca - cc), cb));
        let l1 = mid + radius;
        let l2 = max(mid - radius, 0.1);
        let e1 = 2.0 * min(sqrt(2.0 * l1), vmin);
        let e2 = 2.0 * min(sqrt(2.0 * l2), vmin);
        let dir = normalize(vec2f(cb, l1 - ca));
        v1 = e1 * dir;
        v2 = e2 * vec2f(dir.y, -dir.x);
        clip.z = clamp(clip.z, 0.0, abs(clip.w));
        rgba = vec4f(max(vec3f(rg.x, rg.y, ba.x), vec3f(0.0)), opacity);
        // Back to front: far splats get SMALL keys. Log distance keeps the
        // near field precise whatever the far outliers are (PlayCanvas #9493).
        let t = clamp((log(max(length(viewCenter), 1e-4)) - frame.logMinDist) * frame.invLogRange, 0.0, 1.0);
        key = u32((1.0 - t) * f32((1u << ${SORT_BITS}u) - 1u));
        ${o.surface ? `// The flattest axis is the surface normal (splat-lighting-chunks.ts).
        var axis = R[0];
        var smin = s.x;
        var smid = min(s.y, s.z);
        if (s.y < s.x && s.y <= s.z) { axis = R[1]; smin = s.y; smid = min(s.x, s.z); }
        else if (s.z < s.x && s.z < s.y) { axis = R[2]; smin = s.z; smid = min(s.x, s.y); }
        let m3 = mat3x3f(frame.model[0].xyz, frame.model[1].xyz, frame.model[2].xyz);
        let n = normalize(m3 * axis);
        let flatness = clamp(1.0 - smin / max(smid, 1e-8), 0.0, 1.0);
        let q2 = vec2u(round(clamp(octEncode(n) * 0.5 + 0.5, vec2f(0.0), vec2f(1.0)) * 4095.0));
        normalWord = q2.x | (q2.y << 12u) | (u32(round(flatness * 255.0)) << 24u);` : ''}
        valid = true;
      }
    }
  }
  var local = 0u;
  if (valid) { local = atomicAdd(&wgCount, 1u); }
  workgroupBarrier();
  if (lid == 0u) { wgBase = atomicAdd(&counter[0], atomicLoad(&wgCount)); }
  workgroupBarrier();
  if (valid) {
    let dst = wgBase + local;
    if (dst < frame.capacityVisible) {
      let o = dst * 8u;
      projected[o] = bitcast<u32>(clip.x);
      projected[o + 1u] = bitcast<u32>(clip.y);
      projected[o + 2u] = bitcast<u32>(clip.z);
      projected[o + 3u] = bitcast<u32>(clip.w);
      projected[o + 4u] = pack2x16float(v1);
      projected[o + 5u] = pack2x16float(v2);
      projected[o + 6u] = pack2x16float(rgba.xy);
      projected[o + 7u] = pack2x16float(rgba.zw);
      ${o.keys ? 'keys[dst] = key;' : ''}
      ${o.surface ? `let so = dst * 4u;
      surface[so] = bitcast<u32>(world.x);
      surface[so + 1u] = bitcast<u32>(world.y);
      surface[so + 2u] = bitcast<u32>(world.z);
      surface[so + 3u] = normalWord;` : ''}
    }
  }
}
`;
}

export const projectWGSL = projectWGSLFor({ keys: true, surface: false });

/** From the visible count: sort workgroups, dispatch args, draw args. */
export const argsWGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> counter: array<u32>;
@group(0) @binding(1) var<storage, read_write> args: array<u32>;
// args: [0..2] sort dispatch (x, y, 1), [3] sort workgroups, [4..7] draw
// (vertexCount 4, instanceCount, 0, 0), [8..10] scan-block dispatch, [11] scan blocks,
// [12] visible count (clamped).
@group(0) @binding(2) var<uniform> capacity: vec4u;
@compute @workgroup_size(1)
fn main() {
  let n = min(counter[0], capacity.x);
  let wgs = (n + ${SORT_WG_ELEMS}u - 1u) / ${SORT_WG_ELEMS}u;
  args[0] = max(wgs, 1u); args[1] = 1u; args[2] = 1u; args[3] = wgs;
  args[4] = 4u; args[5] = n; args[6] = 0u; args[7] = 0u;
  let entries = wgs * 16u;
  let blocks = (entries + ${SCAN_BLOCK}u - 1u) / ${SCAN_BLOCK}u;
  args[8] = max(blocks, 1u); args[9] = 1u; args[10] = 1u; args[11] = blocks;
  args[12] = n;
}
`;

/** Per-workgroup 16-bin histogram of one 4-bit digit, digit-major layout. */
export const histWGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read> keys: array<u32>;
@group(0) @binding(1) var<storage, read_write> blockSums: array<u32>;
@group(0) @binding(2) var<storage, read> args: array<u32>;
@group(0) @binding(3) var<uniform> shift: vec4u;
var<workgroup> hist: array<atomic<u32>, 16>;
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32) {
  let wgs = args[3];
  let n = args[12];
  if (tid < 16u) { atomicStore(&hist[tid], 0u); }
  workgroupBarrier();
  let base = wid.x * ${SORT_WG_ELEMS}u;
  for (var r = 0u; r < ${SORT_EPT}u; r++) {
    let i = base + r * ${WG}u + tid;
    if (i < n && wid.x < wgs) { atomicAdd(&hist[(keys[i] >> shift.x) & 15u], 1u); }
  }
  workgroupBarrier();
  if (tid < 16u && wid.x < wgs) { blockSums[tid * wgs + wid.x] = atomicLoad(&hist[tid]); }
}
`;

/** Exclusive scan of blockSums in place, three kernels: reduce, scan block totals, add. */
export const scanWGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> data: array<u32>;
@group(0) @binding(1) var<storage, read_write> totals: array<u32>;
@group(0) @binding(2) var<storage, read> args: array<u32>;
var<workgroup> tmp: array<u32, ${SCAN_BLOCK}>;

fn entries() -> u32 { return args[3] * 16u; }

// Each workgroup scans SCAN_BLOCK entries (2 per thread) exclusively, keeps
// its total.
@compute @workgroup_size(${SCAN_BLOCK / 2})
fn blockScan(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32) {
  let n = entries();
  let base = wid.x * ${SCAN_BLOCK}u;
  let i0 = base + tid * 2u;
  tmp[tid * 2u] = select(0u, data[i0], i0 < n);
  tmp[tid * 2u + 1u] = select(0u, data[i0 + 1u], i0 + 1u < n);
  // Blelloch up-sweep.
  var off = 1u;
  for (var d = ${SCAN_BLOCK / 2}u; d > 0u; d = d >> 1u) {
    workgroupBarrier();
    if (tid < d) {
      let ai = off * (2u * tid + 1u) - 1u;
      let bi = off * (2u * tid + 2u) - 1u;
      tmp[bi] += tmp[ai];
    }
    off = off << 1u;
  }
  workgroupBarrier();
  if (tid == 0u) {
    totals[wid.x] = tmp[${SCAN_BLOCK - 1}u];
    tmp[${SCAN_BLOCK - 1}u] = 0u;
  }
  // Down-sweep.
  for (var d = 1u; d < ${SCAN_BLOCK}u; d = d << 1u) {
    off = off >> 1u;
    workgroupBarrier();
    if (tid < d) {
      let ai = off * (2u * tid + 1u) - 1u;
      let bi = off * (2u * tid + 2u) - 1u;
      let t = tmp[ai];
      tmp[ai] = tmp[bi];
      tmp[bi] += t;
    }
  }
  workgroupBarrier();
  if (i0 < n) { data[i0] = tmp[tid * 2u]; }
  if (i0 + 1u < n) { data[i0 + 1u] = tmp[tid * 2u + 1u]; }
}

// One workgroup scans the block totals exclusively (serially per chunk).
@compute @workgroup_size(1)
fn totalsScan() {
  let blocks = args[11];
  var run = 0u;
  for (var i = 0u; i < blocks; i++) {
    let t = totals[i];
    totals[i] = run;
    run += t;
  }
}

@compute @workgroup_size(${SCAN_BLOCK / 2})
fn addTotals(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32) {
  let n = entries();
  let add = totals[wid.x];
  let i0 = wid.x * ${SCAN_BLOCK}u + tid * 2u;
  if (i0 < n) { data[i0] += add; }
  if (i0 + 1u < n) { data[i0 + 1u] += add; }
}
`;

/** Stable scatter of one digit, PlayCanvas's bitmask ranking. */
export const reorderWGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read> inKeys: array<u32>;
@group(0) @binding(1) var<storage, read_write> outKeys: array<u32>;
@group(0) @binding(2) var<storage, read> offsets: array<u32>;
@group(0) @binding(3) var<storage, read> inVals: array<u32>;
@group(0) @binding(4) var<storage, read_write> outVals: array<u32>;
@group(0) @binding(5) var<storage, read> args: array<u32>;
@group(0) @binding(6) var<uniform> pass_: vec4u;   // shift, first pass
var<workgroup> masks: array<atomic<u32>, ${16 * (WG / 32)}>;
var<workgroup> digitBase: array<u32, 16>;
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32) {
  let wgs = args[3];
  let n = args[12];
  let word = tid >> 5u;
  let bit = tid & 31u;
  if (tid < 16u) { digitBase[tid] = 0u; }
  if (tid < ${16 * (WG / 32)}u) { atomicStore(&masks[tid], 0u); }
  workgroupBarrier();
  let base = wid.x * ${SORT_WG_ELEMS}u;
  for (var r = 0u; r < ${SORT_EPT}u; r++) {
    let i = base + r * ${WG}u + tid;
    let ok = i < n && wid.x < wgs;
    let k = select(0u, inKeys[i], ok);
    let d = (k >> pass_.x) & 15u;
    let val = select(0u, select(inVals[i], i, pass_.y == 1u), ok);
    if (ok) { atomicOr(&masks[d * ${WG / 32}u + word], 1u << bit); }
    workgroupBarrier();
    if (ok) {
      var rank = digitBase[d];
      for (var w = 0u; w < word; w++) { rank += countOneBits(atomicLoad(&masks[d * ${WG / 32}u + w])); }
      rank += countOneBits(atomicLoad(&masks[d * ${WG / 32}u + word]) & ((1u << bit) - 1u));
      let dst = offsets[d * wgs + wid.x] + rank;
      outKeys[dst] = k;
      outVals[dst] = val;
    }
    workgroupBarrier();
    if (tid < 16u) {
      var cnt = 0u;
      for (var w = 0u; w < ${WG / 32}u; w++) {
        cnt += countOneBits(atomicLoad(&masks[tid * ${WG / 32}u + w]));
        atomicStore(&masks[tid * ${WG / 32}u + w], 0u);
      }
      digitBase[tid] += cnt;
    }
    workgroupBarrier();
  }
}
`;

/**
 * The colour draw. With `shading`, the host's WGSL (bind group 1) defines
 *   fn shlsShade(rgb: vec3f, frag: vec4f, centre: vec3f, normalWord: u32, viewport: vec4f) -> vec3f
 * and every fragment's colour goes through it before the blend, as the
 * engine's fragment hook (gsplatModifyPS) sees it: after the gamma decision.
 * It also defines
 *   fn shlsShadeVertex(centre: vec3f) -> vec3f
 * a per-splat multiplier computed once per quad corner (the sun's shadow at
 * the splat's centre), applied to the colour before shlsShade.
 */
export function drawWGSLFor(shading?: string, surface = true): string {
  const sh = !!shading;
  // WITHOUT THE SURFACE BUFFER (shadow only, no lamps; 2026-10-31): the
  // splat's centre comes back from its own clip position through this view's
  // inverse view-projection (DrawFrame.invViewProj), so the projection does
  // not write 16 B per splat for the draw to read back. Lamps need the normal,
  // and keep the buffer.
  const sf = sh && surface;
  return /* wgsl */ `
// decodeGamma: PlayCanvas's prepareOutputFromGamma decodes (pow 2.2) when the
// camera tonemaps or renders linear; the host says which. pad.x: the depth
// view's alpha clip (the engine prepass's 0.3).
struct DrawFrame { viewport: vec4f, alphaClip: f32, decodeGamma: f32, pad: vec2f, pad2: vec4f, invViewProj: mat4x4f }
@group(0) @binding(0) var<uniform> df: DrawFrame;
@group(0) @binding(1) var<storage, read> projected: array<u32>;
@group(0) @binding(2) var<storage, read> order: array<u32>;
${sf ? '@group(0) @binding(3) var<storage, read> surface: array<u32>;' : ''}
${shading ?? ''}
struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
  @location(1) color: vec4f,
  ${sh ? `@location(2) @interpolate(flat) centre: vec3f,
  @location(3) @interpolate(flat) normalWord: u32,
  @location(4) @interpolate(flat) shade: vec3f,` : ''}
}
@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
  var out: VOut;
  let o = order[ii] * 8u;
  let proj = vec4f(bitcast<f32>(projected[o]), bitcast<f32>(projected[o + 1u]), bitcast<f32>(projected[o + 2u]), bitcast<f32>(projected[o + 3u]));
  let v1 = unpack2x16float(projected[o + 4u]);
  let v2 = unpack2x16float(projected[o + 5u]);
  let rg = unpack2x16float(projected[o + 6u]);
  let ba = unpack2x16float(projected[o + 7u]);
  let alpha = ba.y;
  let corner = vec2f(f32(vi & 1u) * 2.0 - 1.0, f32((vi >> 1u) & 1u) * 2.0 - 1.0);
  // Shrink the quad to where the splat can still reach the clip alpha.
  let clipK = min(1.0, sqrt(max(0.0, log(alpha / df.alphaClip))) * 0.5);
  let cc = corner * clipK;
  let c = vec2f(proj.w) * df.viewport.zw;
  let off = (cc.x * v1 + cc.y * v2) * c;
  out.pos = proj + vec4f(off, 0.0, 0.0);
  out.uv = cc;
  var rgb = vec3f(rg.x, rg.y, ba.x);
  if (df.decodeGamma > 0.5) { rgb = pow(max(rgb, vec3f(0.0)), vec3f(2.2)); }
  out.color = vec4f(rgb, alpha);
  ${sf ? `let so = order[ii] * 4u;
  out.centre = vec3f(bitcast<f32>(surface[so]), bitcast<f32>(surface[so + 1u]), bitcast<f32>(surface[so + 2u]));
  out.normalWord = surface[so + 3u];` : ''}
  ${sh && !sf ? `let hc = df.invViewProj * proj;
  out.centre = hc.xyz / hc.w;
  out.normalWord = 0u;` : ''}
  ${sh ? 'out.shade = shlsShadeVertex(out.centre);' : ''}
  return out;
}
const EXP4: f32 = 0.018315638888734;
const INV_EXP4: f32 = 1.0186573603637741;
@fragment
fn fs(in: VOut) -> @location(0) vec4f {
  let A = dot(in.uv, in.uv);
  if (A > 1.0) { discard; }
  let alpha = (exp(-4.0 * A) - EXP4) * INV_EXP4 * in.color.a;
  if (alpha < df.alphaClip) { discard; }
  ${sh ? 'let rgb = shlsShade(in.color.rgb * in.shade, in.pos, in.centre, in.normalWord, df.viewport);' : 'let rgb = in.color.rgb;'}
  return vec4f(rgb * alpha, alpha);
}
`;
}

export const drawWGSL = drawWGSLFor();

/**
 * Depth-only draw, for a view that is not sorted (a depth prepass, a lamp's
 * shadow map): each splat's quad at its centre's depth, fragments under the
 * clip (pad.x, the engine prepass's 0.3) discarded, the rest writing the
 * centre's linear view depth to colour 0 and depth; with depth writes on,
 * the nearest surviving splat wins each texel whatever the draw order. The
 * same thing the engine's PREPASS_PASS variant writes.
 */
export const depthDrawWGSL = /* wgsl */ `
struct DrawFrame { viewport: vec4f, alphaClip: f32, decodeGamma: f32, pad: vec2f }
@group(0) @binding(0) var<uniform> df: DrawFrame;
@group(0) @binding(1) var<storage, read> projected: array<u32>;
struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
  @location(1) @interpolate(flat) alphaDepth: vec2f,
}
@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
  var out: VOut;
  let o = ii * 8u;
  let proj = vec4f(bitcast<f32>(projected[o]), bitcast<f32>(projected[o + 1u]), bitcast<f32>(projected[o + 2u]), bitcast<f32>(projected[o + 3u]));
  let v1 = unpack2x16float(projected[o + 4u]);
  let v2 = unpack2x16float(projected[o + 5u]);
  let alpha = unpack2x16float(projected[o + 7u]).y;
  let corner = vec2f(f32(vi & 1u) * 2.0 - 1.0, f32((vi >> 1u) & 1u) * 2.0 - 1.0);
  let clipK = min(1.0, sqrt(max(0.0, log(alpha / df.pad.x))) * 0.5);
  let cc = corner * clipK;
  let off = (cc.x * v1 + cc.y * v2) * vec2f(proj.w) * df.viewport.zw;
  out.pos = proj + vec4f(off, 0.0, 0.0);
  out.uv = cc;
  out.alphaDepth = vec2f(alpha, proj.w);
  return out;
}
const EXP4: f32 = 0.018315638888734;
const INV_EXP4: f32 = 1.0186573603637741;
@fragment
fn fs(in: VOut) -> @location(0) vec4f {
  let A = dot(in.uv, in.uv);
  if (A > 1.0) { discard; }
  let alpha = (exp(-4.0 * A) - EXP4) * INV_EXP4 * in.alphaDepth.x;
  if (alpha < df.pad.x) { discard; }
  return vec4f(in.alphaDepth.y, 0.0, 0.0, 1.0);
}
`;

// Node visibility bake: which octree nodes a player can actually SEE from
// where a player can actually STAND.
//
// WHY THIS EXISTS. SHLS's renderer culls node boxes against the frustum, which
// is the same test PlayCanvas's renderer does, so culling is at parity and the
// 24-30% frame-time win measured in shls/bench/results/own-renderer-2026-09-24.md
// comes from everything else (the pool that never reallocates, the sort, the
// projection). The headroom nobody has taken is OCCLUSION. Measured 2026-09-20
// against the phone colliders, geometry hides 86-97% of a capture from a
// typical spot, and open ground is 4-10x heavier than typical at the same LOD.
// A hidden splat costs a full projection, a sort key and a rasterised quad and
// contributes nothing, so culling it is the only lever that cuts splat count
// without cutting the picture. LOD cuts the picture.
//
// WHY A BAKE AND NOT HI-Z. The per-splat Hi-Z cull this project already tried
// is switched off in the original host's streaming layer because it over-culled
// and punched gaps into the scene. A bake against the collision mesh cannot do
// that: the collider is a conservative solid, the ray-march only ever reports
// "something opaque is between the eye and this box", and a pinhole in the
// voxelisation makes a node look MORE visible, never less. The failure
// direction is "culls less than it could", which costs frames, not pixels.
//
// WHAT IT EMITS. Per arena, a bitset of (camera cell -> visible node), as
// `visibility.bin` plus a `visibility.json` header beside the bundle's
// lod-meta.json. The runtime looks up the cell the camera is in and ANDs the
// row into the per-node `inView` that select.ts already computes, so an
// occluded node is neither drawn nor given budget.
//
// ── FRAMES, WHICH IS WHERE THIS GOES WRONG IF IT GOES WRONG ──────────────
// lod-meta.json node bounds and the collision GLB vertices are BOTH in the
// capture frame. The runtime rotates each by the same [180,0,0] (arena
// splatRotation and walkCollisionRotation), so no transform is needed between
// them here. Verified for la-sarraz: the collider AABB sits inside the tree
// AABB on all three axes, and arena spawnPos [21.6, 2.5, 162.6] is OUTSIDE the
// collider's Z range until Y and Z are negated (the inverse of a 180° X
// rotation), after which it lands inside. So:
//
//     capture = (x, -y, -z) of world, and UP IS -Y.
//
// Every "higher" in this file therefore means "more negative Y". Getting that
// backwards puts the eye underground and reports everything occluded, which is
// why --self-check refuses to write a bake whose visible fraction is absurd.

import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { resolve, dirname, join } from 'node:path';
import { parseGLB, extractMesh } from './glb-mesh.mjs';

/** Metres per occupancy voxel. 1 m is the collider's own feature size: the
 *  phone mesh is already decimated past anything finer, and a smaller cell
 *  multiplies the march length for no extra occlusion. */
export const VOXEL_M = 1;
/** Metres between camera cells, overridable with SHLS_CELL_M.
 *
 *  4 m MEASURED, not guessed. Rows are dilated over the 3x3 neighbourhood (see
 *  dilate(), and it is not optional), so the cell size sets how much margin
 *  that conservatism gives back. Swept on 2026-10-04, dilated median margin
 *  over frustum culling, and the gzipped bitset:
 *
 *      cell    la-sarraz          aix
 *       8 m    43.9%   15 KB      79.0%   106 KB
 *       4 m    51.5%   46 KB      81.0%   274 KB
 *       2 m    60.6%  127 KB      83.3%   712 KB
 *
 *  2 m is still the better cull, and if the bench says the last 9 points are
 *  worth 712 KB on aix then move it. 4 m is the knee: most of the margin for a
 *  third of the bytes, against bundles of 90-665 MB. */
export const CELL_M = Number(process.env.SHLS_CELL_M ?? 4);
/** Eye above the standing surface, metres. Walking height; the car sits lower,
 *  which only ever sees LESS, so one bake serves both movers. */
export const EYE_M = 1.6;
/** A triangle is a standing surface if its normal is within this of vertical. */
export const FLOOR_NORMAL_Y = 0.7;
/** Sample points per node box: the 8 corners plus the centre. A node counts as
 *  visible if ANY of them is reachable. Corners matter because a node box is
 *  often much larger than a doorway or a street gap. */
const BOX_SAMPLES = 9;

/* ── the splat tree ─────────────────────────────────────────────────────── */

/**
 * Leaf bounds and per-level splat counts, in the SAME ORDER as
 * shls/src/runtime/tree.ts treeFromLodMeta.
 *
 * THE ORDER IS THE CONTRACT. The bitset is indexed by node, so if this
 * traversal and treeFromLodMeta ever disagree the runtime masks the wrong
 * nodes and the scene loses chunks of itself with no error anywhere. Both walk
 * an explicit stack pushing children in reverse, and
 * tests/visual/shls-node-visibility.spec.ts asserts the two agree node for
 * node on a real bundle. Change one, change both, and run that spec.
 */
export function readLeaves(meta) {
  const L = meta.lodLevels;
  const leaves = [];
  const stack = [meta.tree];
  while (stack.length) {
    const n = stack.pop();
    if (n.children) for (let i = n.children.length - 1; i >= 0; i--) stack.push(n.children[i]);
    if (n.lods && n.bound) leaves.push(n);
  }
  return leaves.map((n) => {
    // Finest level present, which is what the splat cost of drawing this node
    // is bounded by. treeFromLodMeta calls the same value c0.
    let finest = -1;
    let finestCount = 0;
    for (let l = 0; l < L; l++) {
      const v = n.lods[String(l)];
      if (!v || v.file == null || v.file < 0 || !(v.count > 0)) continue;
      if (finest < 0) { finest = l; finestCount = v.count; }
    }
    return {
      min: n.bound.min.slice(0, 3),
      max: n.bound.max.slice(0, 3),
      finestCount,
    };
  });
}

/* ── the frame guard, which is the one thing that must not be wrong ─────── */

/**
 * Refuse to bake a collider that is not in the tree's frame.
 *
 * WHY THIS IS A HARD FAILURE AND NOT A WARNING. The whole bake rests on node
 * bounds and collider vertices sharing one frame, which holds only because the
 * runtime applies the SAME rotation to both (arena splatRotation ==
 * walkCollisionRotation). That was verified by hand for la-sarraz. It is not
 * guaranteed for the next arena, and a collider rotated relative to the tree
 * does not fail loudly: rays hit the wrong geometry, nodes come back
 * "occluded" that are in plain view, and the scene loses pieces of itself.
 * That is the unsafe direction, so it is checked per arena, automatically.
 *
 * The test: a collider covers the walkable core of a capture, so its box
 * should sit INSIDE the tree's box. Score how much of it does, then score the
 * same thing with Y and Z negated (the 180 degrees about X that every arena
 * baked so far uses). If the flipped frame fits better, the two are not in the
 * same frame and the caller is told which rotation is probably missing.
 */
export function frameFit(nodes, positions) {
  const tmin = [Infinity, Infinity, Infinity], tmax = [-Infinity, -Infinity, -Infinity];
  for (const n of nodes) {
    for (let a = 0; a < 3; a++) {
      if (n.min[a] < tmin[a]) tmin[a] = n.min[a];
      if (n.max[a] > tmax[a]) tmax[a] = n.max[a];
    }
  }
  const score = (flip) => {
    // Per-axis overlap as a fraction of the collider's own extent, multiplied.
    // 1 means the collider lies wholly inside the tree on every axis.
    let out = 1;
    for (let a = 0; a < 3; a++) {
      let lo = Infinity, hi = -Infinity;
      for (let i = 0; i < positions.length; i += 3) {
        const v = flip && a > 0 ? -positions[i + a] : positions[i + a];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
      const span = hi - lo;
      const ov = Math.min(hi, tmax[a]) - Math.max(lo, tmin[a]);
      out *= span > 0 ? Math.max(0, ov) / span : 1;
    }
    return out;
  };
  return { identity: score(false), flipped: score(true), treeMin: tmin, treeMax: tmax };
}

/* ── occupancy ──────────────────────────────────────────────────────────── */

/**
 * Voxelise triangles into a solid-ish occupancy grid by barycentric sampling.
 *
 * Sampling rather than exact triangle-box overlap because the consequence of a
 * miss is a ray slipping through a wall, i.e. a node reported visible that is
 * not, i.e. less culling than we could do. The bake is allowed to be
 * pessimistic; it is not allowed to hide something you can see. Step is half a
 * voxel so a triangle cannot straddle a cell without marking it.
 */
export function voxelise(positions, indices, grid) {
  const { min, dim, cell } = grid;
  const occ = new Uint8Array(dim[0] * dim[1] * dim[2]);
  const step = cell / 2;
  const mark = (x, y, z) => {
    const i = Math.floor((x - min[0]) / cell);
    const j = Math.floor((y - min[1]) / cell);
    const k = Math.floor((z - min[2]) / cell);
    if (i < 0 || j < 0 || k < 0 || i >= dim[0] || j >= dim[1] || k >= dim[2]) return;
    occ[(i * dim[1] + j) * dim[2] + k] = 1;
  };
  const triCount = indices.length / 3;
  for (let t = 0; t < triCount; t++) {
    const a = indices[t * 3] * 3, b = indices[t * 3 + 1] * 3, c = indices[t * 3 + 2] * 3;
    const ax = positions[a], ay = positions[a + 1], az = positions[a + 2];
    const bx = positions[b], by = positions[b + 1], bz = positions[b + 2];
    const cx = positions[c], cy = positions[c + 1], cz = positions[c + 2];
    // Enough samples along each edge that no step exceeds half a voxel.
    const eAB = Math.hypot(bx - ax, by - ay, bz - az);
    const eAC = Math.hypot(cx - ax, cy - ay, cz - az);
    const n = Math.max(1, Math.ceil(Math.max(eAB, eAC) / step));
    for (let u = 0; u <= n; u++) {
      for (let v = 0; v <= n - u; v++) {
        const w0 = 1 - (u + v) / n, w1 = u / n, w2 = v / n;
        mark(ax * w0 + bx * w1 + cx * w2, ay * w0 + by * w1 + cy * w2, az * w0 + bz * w1 + cz * w2);
      }
    }
  }
  return occ;
}

/* ── where a player can stand ───────────────────────────────────────────── */

/**
 * One standing position per CELL_M cell: the LOWEST near-horizontal surface in
 * that cell, which in the capture frame (up = -Y) is the one with the LARGEST
 * Y. Lowest rather than highest because a roof is also a near-horizontal
 * surface and nobody drives on it; street level is what the frame-rate
 * complaint is about.
 */
export function standingCells(positions, indices, cellM, eyeM = EYE_M) {
  const best = new Map();
  const triCount = indices.length / 3;
  for (let t = 0; t < triCount; t++) {
    const a = indices[t * 3] * 3, b = indices[t * 3 + 1] * 3, c = indices[t * 3 + 2] * 3;
    const ax = positions[a], ay = positions[a + 1], az = positions[a + 2];
    const bx = positions[b], by = positions[b + 1], bz = positions[b + 2];
    const cx = positions[c], cy = positions[c + 1], cz = positions[c + 2];
    const ux = bx - ax, uy = by - ay, uz = bz - az;
    const vx = cx - ax, vy = cy - ay, vz = cz - az;
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const len = Math.hypot(nx, ny, nz);
    if (len === 0) continue;
    if (Math.abs(ny / len) < FLOOR_NORMAL_Y) continue;
    const mx = (ax + bx + cx) / 3, my = (ay + by + cy) / 3, mz = (az + bz + cz) / 3;
    const key = `${Math.floor(mx / cellM)},${Math.floor(mz / cellM)}`;
    const prev = best.get(key);
    // Largest Y = lowest in the world. See the note above.
    if (!prev || my > prev.y) best.set(key, { x: mx, y: my, z: mz });
  }
  // Eye goes UP from the surface, which is -Y here. (i, j) is kept because
  // dilate() needs to know which cells neighbour which.
  return [...best.entries()].map(([key, p]) => {
    const [i, j] = key.split(',').map(Number);
    return { x: p.x, y: p.y - eyeM, z: p.z, i, j };
  });
}

/**
 * OR each cell's row with its 8 neighbours'.
 *
 * WHY THIS IS NOT OPTIONAL. A row is computed from ONE eye point per cell, but
 * at runtime the camera is anywhere inside the cell, and in a narrow street
 * what a wall hides changes over a couple of metres. Culling a node the camera
 * can actually see punches a hole in the scene, which is precisely how the
 * per-splat Hi-Z attempt in the original host failed. Taking
 * the union over the 3x3 neighbourhood makes every row a SUPERSET of what any
 * camera in that cell can see, so the bake can only ever cull too little. It
 * costs cull strength, which is why the runner reports the margin both ways:
 * the dilated number is the one that can ship.
 */
export function dilate(rows, cells, nodeCount) {
  const byKey = new Map();
  cells.forEach((c, idx) => byKey.set(`${c.i},${c.j}`, idx));
  return cells.map((c) => {
    const out = new Uint8Array(nodeCount);
    for (let di = -1; di <= 1; di++) {
      for (let dj = -1; dj <= 1; dj++) {
        const n = byKey.get(`${c.i + di},${c.j + dj}`);
        if (n === undefined) continue;
        const row = rows[n];
        for (let k = 0; k < nodeCount; k++) if (row[k]) out[k] = 1;
      }
    }
    return out;
  });
}

/** Pack rows into the shipped bitset: one bit per node, LSB first, rows
 *  padded to whole bytes so a row starts on a byte boundary. */
export function packRows(rows, nodeCount) {
  const rowBytes = Math.ceil(nodeCount / 8);
  const buf = Buffer.alloc(rows.length * rowBytes);
  rows.forEach((row, c) => {
    for (let i = 0; i < nodeCount; i++) {
      if (row[i]) buf[c * rowBytes + (i >> 3)] |= 1 << (i & 7);
    }
  });
  return { buf, rowBytes };
}

/* ── the march ──────────────────────────────────────────────────────────── */

/**
 * True if the straight line from the eye to (tx,ty,tz) crosses an occupied
 * voxel. Amanatides-Woo DDA, stepping voxel to voxel with no gaps.
 *
 * The eye's own voxel and the target's own voxel are SKIPPED. The eye sits
 * 1.6 m over a surface the collider owns, and a node box almost always
 * contains the geometry it describes, so counting either end would report
 * everything occluded by itself.
 *
 * `own`, when given, is the box of the node being tested, and every voxel that
 * OVERLAPS it is skipped too, not just the target's. A ground node lies inside
 * the collider's ground layer, so a ray to any of its samples dips into that
 * layer short of the target and used to hide the node behind its own surface:
 * the la-sarraz grass strip went missing that way (2026-10-13). Geometry inside
 * a node's box can never be what hides that node.
 */
export function blocked(occ, grid, eye, tx, ty, tz, own) {
  const { min, dim, cell } = grid;
  const dx = tx - eye.x, dy = ty - eye.y, dz = tz - eye.z;
  const dist = Math.hypot(dx, dy, dz);
  if (dist < 1e-6) return false;
  let i = Math.floor((eye.x - min[0]) / cell);
  let j = Math.floor((eye.y - min[1]) / cell);
  let k = Math.floor((eye.z - min[2]) / cell);
  const endI = Math.floor((tx - min[0]) / cell);
  const endJ = Math.floor((ty - min[1]) / cell);
  const endK = Math.floor((tz - min[2]) / cell);
  const stepI = dx > 0 ? 1 : -1, stepJ = dy > 0 ? 1 : -1, stepK = dz > 0 ? 1 : -1;
  const ux = dx / dist, uy = dy / dist, uz = dz / dist;
  const tDeltaI = ux !== 0 ? Math.abs(cell / ux) : Infinity;
  const tDeltaJ = uy !== 0 ? Math.abs(cell / uy) : Infinity;
  const tDeltaK = uz !== 0 ? Math.abs(cell / uz) : Infinity;
  const bound = (idx, u, p, axis) => {
    if (u === 0) return Infinity;
    const edge = min[axis] + (idx + (u > 0 ? 1 : 0)) * cell;
    return (edge - p) / u;
  };
  let tMaxI = bound(i, ux, eye.x, 0);
  let tMaxJ = bound(j, uy, eye.y, 1);
  let tMaxK = bound(k, uz, eye.z, 2);
  const stride1 = dim[2], stride0 = dim[1] * dim[2];
  // The voxel index range overlapping `own`, inclusive; empty when absent.
  let oi0 = 1, oi1 = 0, oj0 = 1, oj1 = 0, ok0 = 1, ok1 = 0;
  if (own) {
    oi0 = Math.floor((own.min[0] - min[0]) / cell); oi1 = Math.floor((own.max[0] - min[0]) / cell);
    oj0 = Math.floor((own.min[1] - min[1]) / cell); oj1 = Math.floor((own.max[1] - min[1]) / cell);
    ok0 = Math.floor((own.min[2] - min[2]) / cell); ok1 = Math.floor((own.max[2] - min[2]) / cell);
  }
  for (let guard = 0; guard < 4096; guard++) {
    // Advance first, so the eye's own voxel is never tested.
    if (tMaxI < tMaxJ && tMaxI < tMaxK) { i += stepI; if (tMaxI > dist) return false; tMaxI += tDeltaI; }
    else if (tMaxJ < tMaxK) { j += stepJ; if (tMaxJ > dist) return false; tMaxJ += tDeltaJ; }
    else { k += stepK; if (tMaxK > dist) return false; tMaxK += tDeltaK; }
    if (i === endI && j === endJ && k === endK) return false;
    if (i < 0 || j < 0 || k < 0 || i >= dim[0] || j >= dim[1] || k >= dim[2]) return false;
    if (occ[i * stride0 + j * stride1 + k] !== 1) continue;
    if (i >= oi0 && i <= oi1 && j >= oj0 && j <= oj1 && k >= ok0 && k <= ok1) continue;
    return true;
  }
  return false;
}

/* ── the frustum, so the win can be stated as a MARGIN ──────────────────── */

// SHLS already culls node boxes against the frustum (shls/src/render,
// "the per-node test PlayCanvas's renderer does"), so the whole-sphere
// occlusion figure OVERSTATES what occlusion adds: most of what geometry hides
// is also behind you. The number that decides whether to build this is the
// margin over frustum culling alone, which needs a direction. These match a
// game camera rather than the bench's 384 px window.
export const PROBE_FOV_Y = 60 * Math.PI / 180;
export const PROBE_ASPECT = 16 / 9;
/** Yaws sampled per cell. Occlusion is direction-free, so this only re-slices
 *  the per-cell result; it costs nothing but the plane tests. */
export const PROBE_YAWS = 8;

/**
 * Per node: inside the frustum. The same five inward planes and the same
 * centre-vs-radius test as shls/src/runtime/select.ts nodeCoverage, so the
 * margin reported here is the margin against what the runtime actually culls.
 */
export function inFrustum(nodes, eye, yaw) {
  // Up is -Y in the capture frame (see the frame note at the top), so a level
  // camera looking along `yaw` has forward in the XZ plane and up = (0,-1,0).
  const f = [Math.sin(yaw), 0, Math.cos(yaw)];
  const u = [0, -1, 0];
  const r = [f[1] * u[2] - f[2] * u[1], f[2] * u[0] - f[0] * u[2], f[0] * u[1] - f[1] * u[0]];
  const th = Math.tan(PROBE_FOV_Y / 2), tw = th * PROBE_ASPECT;
  const planes = [];
  const push = (nx, ny, nz) => {
    const len = Math.hypot(nx, ny, nz) || 1;
    nx /= len; ny /= len; nz /= len;
    planes.push([nx, ny, nz, -(nx * eye.x + ny * eye.y + nz * eye.z)]);
  };
  push(f[0] * tw + r[0], f[1] * tw + r[1], f[2] * tw + r[2]);
  push(f[0] * tw - r[0], f[1] * tw - r[1], f[2] * tw - r[2]);
  push(f[0] * th + u[0], f[1] * th + u[1], f[2] * th + u[2]);
  push(f[0] * th - u[0], f[1] * th - u[1], f[2] * th - u[2]);
  push(f[0], f[1], f[2]);
  const out = new Uint8Array(nodes.length);
  for (let n = 0; n < nodes.length; n++) {
    const { min, max } = nodes[n];
    const cx = (min[0] + max[0]) / 2, cy = (min[1] + max[1]) / 2, cz = (min[2] + max[2]) / 2;
    const rad = Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]) / 2;
    let inside = true;
    for (const [nx, ny, nz, d] of planes) {
      if (nx * cx + ny * cy + nz * cz + d < -rad) { inside = false; break; }
    }
    out[n] = inside ? 1 : 0;
  }
  return out;
}

/** The 8 corners and the centre of a node box. */
function boxSamples(node) {
  const [x0, y0, z0] = node.min, [x1, y1, z1] = node.max;
  return [
    [x0, y0, z0], [x1, y0, z0], [x0, y1, z0], [x1, y1, z0],
    [x0, y0, z1], [x1, y0, z1], [x0, y1, z1], [x1, y1, z1],
    [(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2],
  ];
}

/** Visible-from-this-eye, per node. Occlusion does not depend on where you
 *  LOOK, only on where you ARE, so this is computed once per cell and the
 *  frustum is applied on top of it by the caller (and, at runtime, per frame). */
export function visibleFrom(occ, grid, nodes, eye) {
  const out = new Uint8Array(nodes.length);
  for (let n = 0; n < nodes.length; n++) {
    const samples = boxSamples(nodes[n]);
    for (let s = 0; s < BOX_SAMPLES; s++) {
      const [tx, ty, tz] = samples[s];
      if (!blocked(occ, grid, eye, tx, ty, tz, nodes[n])) { out[n] = 1; break; }
    }
  }
  return out;
}

/* ── runner ─────────────────────────────────────────────────────────────── */

export function bake({ lodMetaPath, colliderPath, cellM = CELL_M, voxelM = VOXEL_M, eyeM = EYE_M, log = () => {} }) {
  const meta = JSON.parse(readFileSync(lodMetaPath, 'utf8'));
  const nodes = readLeaves(meta);
  log(`tree: ${nodes.length} nodes, ${meta.lodLevels} levels`);

  const { json, bin } = parseGLB(readFileSync(colliderPath));
  const { positions, indices } = extractMesh(json, bin);
  log(`collider: ${(positions.length / 3).toLocaleString()} verts, ${(indices.length / 3).toLocaleString()} tris`);

  const fit = frameFit(nodes, positions);
  log(`frame fit: identity ${fit.identity.toFixed(3)}, y/z-flipped ${fit.flipped.toFixed(3)}`);
  if (fit.flipped > fit.identity + 0.05) {
    throw new Error(
      `collider is not in the tree's frame (flipped fits ${fit.flipped.toFixed(3)} vs ${fit.identity.toFixed(3)}): `
      + "the arena's splatRotation and walkCollisionRotation probably differ. Bake refused.",
    );
  }
  // A LOOSE absolute floor, because the relative test above is the real guard.
  // A collision mesh legitimately covers MORE ground than the splat octree's
  // leaves (aachen's collider spans x -69.5..138.4 against a tree of
  // -36.4..92, tubingen likewise), which drops this fraction without anything
  // being wrong. Measured 2026-10-04: correctly-framed arenas score 0.56 to
  // 1.00, and the one genuinely flipped arena scored 0.029. So this only has
  // to catch "an entirely different arena's collider", where overlap is ~0.
  if (fit.identity < 0.1) {
    throw new Error(
      `collider overlaps the tree on only ${(100 * fit.identity).toFixed(0)}% of its own extent; `
      + 'this looks like the collider of a different arena. Bake refused.',
    );
  }

  let mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < positions.length; i += 3) {
    for (let a = 0; a < 3; a++) {
      const v = positions[i + a];
      if (v < mn[a]) mn[a] = v;
      if (v > mx[a]) mx[a] = v;
    }
  }
  // One voxel of slack so a surface on the boundary still marks a cell.
  const min = mn.map((v) => v - voxelM);
  const dim = mx.map((v, a) => Math.max(1, Math.ceil((v + voxelM - min[a]) / voxelM)));
  const grid = { min, dim, cell: voxelM };
  log(`grid: ${dim.join(' x ')} = ${(dim[0] * dim[1] * dim[2] / 1e6).toFixed(1)}M voxels`);

  const occ = voxelise(positions, indices, grid);
  let filled = 0;
  for (let i = 0; i < occ.length; i++) filled += occ[i];
  log(`occupied: ${(filled / 1e3).toFixed(0)}k voxels (${(100 * filled / occ.length).toFixed(1)}%)`);

  const cells = standingCells(positions, indices, cellM, eyeM);
  log(`standing cells: ${cells.length} at ${cellM} m`);

  const rows = [];
  for (let c = 0; c < cells.length; c++) {
    rows.push(visibleFrom(occ, grid, nodes, cells[c]));
    if ((c + 1) % 50 === 0) log(`  ${c + 1}/${cells.length} cells`);
  }
  return { meta, nodes, cells, rows, grid, occ };
}

const isMain = process.argv[1] && import.meta.url === new URL(`file://${process.argv[1].replace(/\\/g, '/')}`).href;
if (isMain) {
  const arenaArg = process.argv[2] ?? 'la-sarraz';
  const bundle = process.argv[3] ?? `public/arena/${arenaArg}-sog/lod-meta.json`;
  const collider = process.argv[4] ?? `public/arena/${arenaArg}.collision-phone.glb`;
  for (const p of [bundle, collider]) {
    if (!existsSync(resolve(p))) {
      console.error(`missing: ${p}`);
      process.exit(1);
    }
  }
  const t0 = Date.now();
  const cellM = CELL_M;
  // THE RAISED EYE (2026-10-31). SHLS_EYE_M=6 bakes the same cells from 6 m
  // over the standing surface into visibility-high.*, with each row's eye
  // height written out, so the runtime can tell how far above the baked eye
  // the camera is and only skip hidden nodes while a bake covers it. The 1.6
  // m bake alone left holes for every camera above head height.
  const eyeM = Number(process.env.SHLS_EYE_M ?? EYE_M);
  const suffix = eyeM === EYE_M ? '' : '-high';
  const r = bake({
    lodMetaPath: resolve(bundle),
    colliderPath: resolve(collider),
    cellM,
    eyeM,
    log: (m) => console.log(m),
  });

  // What the probe is actually for: of the splats SHLS would draw today, how
  // many are behind geometry? Reported three ways because they answer three
  // different questions, and the honest headline is the weakest of them.
  const N = r.nodes.length;
  const finest = r.nodes.map((n) => n.finestCount);
  const totalSplats = finest.reduce((a, b) => a + b, 0);
  const stats = r.rows.map((row) => {
    let vn = 0, vs = 0;
    for (let i = 0; i < N; i++) if (row[i]) { vn++; vs += finest[i]; }
    return { vn, vs };
  });
  const pct = (xs, q) => {
    const s = [...xs].sort((a, b) => a - b);
    return s[Math.min(s.length - 1, Math.floor(q * s.length))];
  };
  const vsAll = stats.map((s) => s.vs);
  const vnAll = stats.map((s) => s.vn);
  console.log('');
  console.log(`nodes ${N}, splats at finest ${(totalSplats / 1e6).toFixed(2)}M, cells ${r.cells.length}`);
  console.log('');
  console.log('visible from a standing cell, ignoring the frustum:');
  console.log(`  nodes   median ${pct(vnAll, 0.5)} (${(100 * pct(vnAll, 0.5) / N).toFixed(1)}%)  p90 ${pct(vnAll, 0.9)}  worst ${pct(vnAll, 1)}`);
  console.log(`  splats  median ${(pct(vsAll, 0.5) / 1e6).toFixed(2)}M (${(100 * pct(vsAll, 0.5) / totalSplats).toFixed(1)}%)  p90 ${(pct(vsAll, 0.9) / 1e6).toFixed(2)}M  worst ${(pct(vsAll, 1) / 1e6).toFixed(2)}M`);
  console.log(`  occluded at the median cell: ${(100 - 100 * pct(vsAll, 0.5) / totalSplats).toFixed(1)}% of splats`);

  // THE DECIDING NUMBER. Frustum-only is what SHLS draws today; frustum AND
  // unoccluded is what it would draw with this bake. One sample per (cell, yaw).
  //
  // Precompute the frustum masks once: they do not depend on which row set is
  // being judged, and judging two row sets is the point (see dilate()).
  const masks = [];
  for (let c = 0; c < r.cells.length; c++) {
    for (let y = 0; y < PROBE_YAWS; y++) {
      masks.push({ c, fr: inFrustum(r.nodes, r.cells[c], (2 * Math.PI * y) / PROBE_YAWS) });
    }
  }
  const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
  const report = (label, rows) => {
    const frustumOnly = [], bothOn = [];
    for (const { c, fr } of masks) {
      const row = rows[c];
      let fs = 0, bs = 0;
      for (let i = 0; i < N; i++) {
        if (!fr[i]) continue;
        fs += finest[i];
        if (row[i]) bs += finest[i];
      }
      frustumOnly.push(fs);
      bothOn.push(bs);
    }
    const cut = frustumOnly.map((f, i) => (f > 0 ? 1 - bothOn[i] / f : 0));
    console.log('');
    console.log(`${label}, over ${masks.length} (cell, yaw) samples, splats at finest:`);
    console.log(`  frustum only      median ${(pct(frustumOnly, 0.5) / 1e6).toFixed(2)}M  p90 ${(pct(frustumOnly, 0.9) / 1e6).toFixed(2)}M  worst ${(pct(frustumOnly, 1) / 1e6).toFixed(2)}M`);
    console.log(`  + occlusion bake  median ${(pct(bothOn, 0.5) / 1e6).toFixed(2)}M  p90 ${(pct(bothOn, 0.9) / 1e6).toFixed(2)}M  worst ${(pct(bothOn, 1) / 1e6).toFixed(2)}M`);
    console.log(`  MARGIN over frustum culling: median ${(100 * pct(cut, 0.5)).toFixed(1)}%  mean ${(100 * mean(cut)).toFixed(1)}%  p10 ${(100 * pct(cut, 0.1)).toFixed(1)}%`);
    return { median: pct(cut, 0.5), mean: mean(cut), p10: pct(cut, 0.1) };
  };

  report('RAW (one eye per cell, NOT shippable)', r.rows);
  const dilated = dilate(r.rows, r.cells, N);
  const shipped = report('DILATED 3x3 (what can ship)', dilated);

  // Written beside the bundle's lod-meta.json, which is where the runtime
  // looks. Cells are sparse (only where a player can stand), so the lookup is
  // a hash on the (i, j) pair and a camera off the walkable area finds no row
  // and is treated as "everything visible" — the safe direction.
  const { buf, rowBytes } = packRows(dilated, N);
  const outDir = dirname(resolve(bundle));
  writeFileSync(join(outDir, `visibility${suffix}.bin`), buf);
  writeFileSync(join(outDir, `visibility${suffix}.json`), JSON.stringify({
    version: 1,
    note: 'Node visibility against the phone collider. scripts/bake-node-visibility.mjs',
    cellM,
    eyeM,
    voxelM: VOXEL_M,
    dilated: true,
    nodeCount: N,
    rowBytes,
    bin: `visibility${suffix}.bin`,
    // Row index per "i,j" cell, i = floor(x / cellM), j = floor(z / cellM),
    // in the CAPTURE frame (the same frame as lod-meta.json node bounds).
    cells: r.cells.reduce((acc, c, idx) => { acc[`${c.i},${c.j}`] = idx; return acc; }, {}),
    margin: { median: shipped.median, mean: shipped.mean, p10: shipped.p10 },
    // Per row, the eye's capture-frame Y (up is -Y). Only in the raised bake:
    // the standing cells are the same in both, so the 1.6 m eye is this plus
    // (eyeM - 1.6), and the committed 1.6 m files did not have to be re-baked.
    ...(suffix ? { eyeY: r.cells.map((c) => Math.round(c.y * 100) / 100) } : {}),
  }, null, 1));
  console.log('');
  console.log(`wrote ${join(outDir, `visibility${suffix}.bin`)}  ${(buf.length / 1024).toFixed(0)}K raw, ${r.cells.length} rows x ${rowBytes}B`);
  console.log('');
  console.log(`${((Date.now() - t0) / 1000).toFixed(1)}s`);
}

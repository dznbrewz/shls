#!/usr/bin/env node
// Bake a level-pure shell for a streamed SOG ladder.
//
// THE PROBLEM THIS SOLVES, measured 2026-10-11 (the paper, Section "The shell, made dense").
// The SHLS runtime pins every node's coarsest level: fetched before anything
// else and never evicted, because that is what makes the first picture complete
// instead of full of holes. splat-transform emits roughly fixed-size files
// (~500k splats, ~6 MB), and the coarse end of a ladder holds far less than one
// file, so coarse levels land as tails inside files dominated by FINER levels.
// One la-sarraz file carries 526,619 splats at level 4 and exactly TWO at level
// 7; pinning the node that owns those two splats costs 6 MB.
//
// The result is a ladder that is byte-inverted at the coarse end going
// coarser past L4 costs MORE absolute bytes, not fewer and the rung that
// exists to be cheap is the most expensive data per splat in the bundle:
//
//   la-sarraz shell: 254,102 splats delivered by 38.4 MB of files.
//   Those same splats stored cost 2.97 MB. The other 35 MB is pure over-fetch,
//   and it crosses the wire before any detail can start.
//
// WHAT THIS DOES. Pulls every node's coarsest slice out of the existing files,
// writes them to one new SOG file, and repoints each node's coarsest level at
// it. The existing ladder is not touched; this is one extra file per arena.
// The runtime needs NO change: it already pins "the file holding each node's
// coarsest level", so a level-pure shell is pinned correctly by the code that
// is already shipping. That is also why the win was measurable before the bake
// existed (SIM_SHELL=sidecar).
//
// WHY IT IS SHAPED LIKE THIS. The slices come from several source files, each
// with its own means range and its own 256-entry scales/sh0 codebooks, so the
// quantised bytes cannot simply be copied into one file: they mean different
// things per file. The splats are therefore decoded to floats with our own SOG
// reader (src/sog/decode.ts) and re-encoded with our own writer
// (src/sog/encode.ts). That costs one requantisation, which `--verify`
// measures and reports rather than assumes.
//
// AND NOT WITH splat-transform, WHICH WAS THE FIRST ATTEMPT. Handing it a PLY
// works and produces a 13x smaller shell, but its PLY path runs
// `if (asset.data.reorder ?? true) data.reorderData()`, a Morton sort with no
// CLI flag to disable it. A streamed ladder addresses splats by
// [offset, offset + count) inside a file, so an unpredictable permutation
// destroys every slice boundary: the first bake came back with the right
// splats in the wrong places, identical bounds and quantiles but per-index
// position error up to 275 units. Owning the writer is what keeps the order.
//
//   node scripts/bake-shls-shell.mjs <bundle-dir> [--out=shell] [--verify]
//                                    [--dry-run] [--keep]
//
// <bundle-dir> holds lod-meta.json. Writes <bundle-dir>/<out>/ and rewrites
// lod-meta.json in place (a .bak copy is kept the first time).

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';

const ROOT = process.cwd();
const require = createRequire(path.join(ROOT, 'package.json'));

// ── args ────────────────────────────────────────────────────────────────────
const argv = process.argv.slice(2);
const pos = argv.filter((a) => !a.startsWith('--'));
const flag = (n, d = null) => {
  const a = argv.find((x) => x === `--${n}` || x.startsWith(`--${n}=`));
  return a === undefined ? d : a.includes('=') ? a.slice(a.indexOf('=') + 1) : true;
};
if (!pos.length) {
  console.error('usage: bake-shls-shell.mjs <bundle-dir> [--out=shell] [--verify] [--force] [--dry-run] [--keep]');
  process.exit(2);
}
const bundleDir = path.resolve(pos[0]);
const outName = flag('out', 'shell');
const dryRun = !!flag('dry-run');
const doVerify = !!flag('verify');
const keep = !!flag('keep');
const force = !!flag('force');
const metaPath = path.join(bundleDir, 'lod-meta.json');
if (!fs.existsSync(metaPath)) {
  console.error(`[shell] no lod-meta.json in ${bundleDir}`);
  process.exit(1);
}

const log = (...a) => console.log('[shell]', ...a);
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'shls-shell-'));
const cleanup = () => { if (!keep) fs.rmSync(tmp, { recursive: true, force: true }); };
process.on('exit', cleanup);

// ── our own SOG reader, bundled the way probe/run.mjs does ──
// One copy of the format rules, and it is the copy with a spec against the
// engine's reader. A transcription into this script would be a second thing to
// drift the first time SOG v3 lands.
async function loadSog() {
  const esbuild = require('esbuild');
  const entry = path.join(tmp, 'sog.ts');
  fs.writeFileSync(entry, [
    "export * from '@/src/sog/decode';",
    "export * from '@/src/sog/encode';",
  ].join('\n'));
  const outfile = path.join(tmp, 'sog.mjs');
  await esbuild.build({
    entryPoints: [entry], bundle: true, format: 'esm', platform: 'node',
    target: 'es2022', outfile, alias: { '@': ROOT }, logLevel: 'warning',
  });
  return import(pathToFileURL(outfile).href);
}

/** Read one SOG directory with our own reader, Pillow decoding the images. */
function readSog(metaFile, sog, tag) {
  const sm = JSON.parse(fs.readFileSync(metaFile, 'utf8'));
  const order = Object.entries(sog.sogImageFiles(sm)).filter(([, v]) => v);
  const dir = path.join(tmp, `rgba-${tag}`);
  fs.rmSync(dir, { recursive: true, force: true });
  const r = spawnSync('python', ['-I', path.join(ROOT, 'scripts/sog-webp-dump.py'), dir,
    ...order.map(([, v]) => path.join(path.dirname(metaFile), v))], { encoding: 'utf8' });
  if (r.status !== 0) throw new Error(`webp dump failed for ${metaFile}: ${r.stderr || r.stdout}`);
  const dims = JSON.parse(r.stdout);
  const img = {};
  order.forEach(([role], k) => {
    img[role] = { data: new Uint8Array(fs.readFileSync(path.join(dir, `${k}.rgba`))), width: dims[k].w, height: dims[k].h };
  });
  const out = sog.decodeSog(sm, img);
  fs.rmSync(dir, { recursive: true, force: true });
  return out;
}

/** Write an encodeSog result as a SOG directory, images as lossless WebP. */
function writeSog(outDir, enc) {
  fs.rmSync(outDir, { recursive: true, force: true });
  fs.mkdirSync(outDir, { recursive: true });
  const manifest = [];
  for (const [role, im] of Object.entries(enc.images)) {
    const raw = path.join(tmp, `out-${role}.rgba`);
    fs.writeFileSync(raw, im.data);
    manifest.push({ src: raw, dst: path.join(outDir, `${role}.webp`), w: im.width, h: im.height });
  }
  const mf = path.join(tmp, 'write.json');
  fs.writeFileSync(mf, JSON.stringify(manifest));
  const r = spawnSync('python', ['-I', path.join(ROOT, 'scripts/sog-webp-write.py'), mf], { encoding: 'utf8' });
  if (r.status !== 0) throw new Error(`webp write failed: ${r.stderr || r.stdout}`);
  fs.writeFileSync(path.join(outDir, 'meta.json'), JSON.stringify(enc.meta));
}

// ── the leaf walk, identical to shls/src/runtime/tree.ts ─────────────────────
// It has to be identical: the runtime pins by ITS idea of each node's coarsest
// level, so a shell built from a different walk would repoint levels the
// runtime never asks for and leave the ones it does.
function leavesOf(meta) {
  const out = [];
  const stack = [meta.tree];
  while (stack.length) {
    const n = stack.pop();
    if (n.children) for (let i = n.children.length - 1; i >= 0; i--) stack.push(n.children[i]);
    if (n.lods && n.bound) out.push(n);
  }
  return out;
}
const coarsestOf = (n, L) => {
  let c = -1;
  for (let l = 0; l < L; l++) {
    const v = n.lods[String(l)];
    if (v && v.file != null && v.file >= 0 && v.count > 0) c = l;
  }
  return c;
};

const dirBytes = (d) => fs.readdirSync(d).reduce((a, f) => a + fs.statSync(path.join(d, f)).size, 0);

/**
 * The bundle's own median bytes per STORED splat, from file sizes alone.
 *
 * It is the yardstick the over-fetch is measured against, and it is remarkably
 * flat within a bundle (la-sarraz: 10.80 to 12.28 B over 119 files), because
 * every file holds the same five quantised attribute images. That flatness is
 * also why ranking a fetch by splats is the same ordering as ranking it by
 * bytes, which is a separate thing worth not re-deriving.
 */
function medianBytesPerSplat(bundleDir, meta) {
  const r = [];
  meta.filenames.forEach((u) => {
    const mf = path.join(bundleDir, u);
    if (!fs.existsSync(mf)) return;
    const sm = JSON.parse(fs.readFileSync(mf, 'utf8'));
    if (!(sm.count > 0)) return;
    r.push(sogBytes(mf) / sm.count);
  });
  r.sort((a, b) => a - b);
  return r.length ? r[r.length >> 1] : 0;
}
const sogBytes = (metaFile) => {
  let b = fs.statSync(metaFile).size;
  const j = JSON.parse(fs.readFileSync(metaFile, 'utf8'));
  for (const v of Object.values(j)) for (const f of v?.files ?? []) b += fs.statSync(path.join(path.dirname(metaFile), f)).size;
  return b;
};

async function main() {
  const sog = await loadSog();
  const meta = JSON.parse(fs.readFileSync(metaPath, 'utf8'));
  const L = meta.lodLevels;
  const leaves = leavesOf(meta);

  // BAKING TWICE WOULD BE DESTRUCTIVE, NOT A NO-OP. The repoint rewrites each
  // node's coarsest entry, so a second pass would build a shell out of the
  // FIRST shell and push another file, with no way left to recover the original
  // layout from the index alone.
  if (meta.filenames.some((u) => u === `${outName}/meta.json`)) {
    const rel = path.relative(ROOT, metaPath).split(path.sep).join('/');
    log(`${outName}/ is already in this index. Restore it first ` +
      `(git checkout -- ${rel}, or .bake-backups/${path.basename(bundleDir)}/lod-meta.json).`);
    return;
  }

  // ── which slice does each node pin, and which file holds it ──
  const picks = [];           // in node order: {node, level, file, offset, count}
  const byFile = new Map();   // file -> pick[]
  for (let i = 0; i < leaves.length; i++) {
    const c = coarsestOf(leaves[i], L);
    if (c < 0) continue;
    const v = leaves[i].lods[String(c)];
    const p = { node: i, level: c, file: v.file, offset: v.offset ?? 0, count: v.count };
    picks.push(p);
    if (!byFile.has(p.file)) byFile.set(p.file, []);
    byFile.get(p.file).push(p);
  }
  const total = picks.reduce((a, p) => a + p.count, 0);
  let beforeBytes = 0;
  for (const f of byFile.keys()) beforeBytes += sogBytes(path.join(bundleDir, meta.filenames[f]));
  log(`${leaves.length} nodes, ${picks.length} pinned slices, ${total.toLocaleString()} splats`);
  log(`today: ${byFile.size} files, ${(beforeBytes / 1e6).toFixed(1)} MB  (${(beforeBytes / total).toFixed(0)} B per pinned splat)`);

  // ── is there anything to win here at all? ──
  // Four of the eleven live bundles already pin a single level-pure file, at
  // the bundle's own cost per stored splat. Baking one of those would write a
  // near-copy of a file that is already right, orphan the original and change
  // nothing a player could see. So the over-fetch is measured first, from file
  // sizes alone, and a bundle that does not need the bake says so and stops.
  const bps = medianBytesPerSplat(bundleDir, meta);
  const predicted = total * bps;
  const ratio = beforeBytes / predicted;
  log(`stored cost ${bps.toFixed(2)} B/splat, so the shell should be ~${(predicted / 1e6).toFixed(2)} MB: ${ratio.toFixed(1)}x over-fetch`);
  if (ratio < 1.3 && !force) {
    log(`already level-pure (under 1.3x). Nothing to bake; --force to override.`);
    return;
  }

  // Overlap check: two nodes sharing texels would be double-written, which is
  // harmless for the picture but means the shell is bigger than it needs to be.
  let overlap = 0;
  for (const [, ps] of byFile) {
    const s = [...ps].sort((a, b) => a.offset - b.offset);
    for (let i = 1; i < s.length; i++) if (s[i].offset < s[i - 1].offset + s[i - 1].count) overlap++;
  }
  if (overlap) log(`WARNING: ${overlap} overlapping pinned slices`);
  if (dryRun) { log('--dry-run, stopping before any decode'); return; }

  // ── decode each source file once, copy out the slices it owns ──
  const position = new Float32Array(total * 3);
  const rotation = new Float32Array(total * 4);
  const logScale = new Float32Array(total * 3);
  const color = new Float32Array(total * 4);
  const at = new Map();       // node -> offset in the shell
  let w = 0;
  // The widest log-scale any SOURCE file declares, read from its meta in
  // float64. See the clamp below for why this is tracked rather than derived
  // from the decoded splats.
  let srcScaleMax = -Infinity, srcScaleMin = Infinity;
  const srcFiles = [...byFile.keys()].sort((a, b) => a - b);
  for (const f of srcFiles) {
    const mf = path.join(bundleDir, meta.filenames[f]);
    const d = readSog(mf, sog, `f${f}`);
    const sm = JSON.parse(fs.readFileSync(mf, 'utf8'));
    for (const v of sm.scales?.codebook ?? sm.scales?.maxs ?? []) {
      if (typeof v === 'number') { srcScaleMax = Math.max(srcScaleMax, v); srcScaleMin = Math.min(srcScaleMin, v); }
    }
    // REFUSE RATHER THAN QUIETLY FLATTEN. encode.ts writes SOG v2 without shN,
    // so a source carrying spherical harmonics would come back through the
    // shell with its view-dependent colour silently removed, which on a shiny
    // capture is a visible change nobody asked for. No live bundle has SH
    // (these are SuperSplat captures, v2, no shN), so this is a guard for the
    // first one that does, not a limitation anything hits today.
    if (d.shBands > 0) {
      throw new Error(`${meta.filenames[f]} carries ${d.shBands} SH band(s); ` +
        'encode.ts writes no shN, so baking it would drop them. Extend the writer first.');
    }
    for (const p of byFile.get(f)) {
      at.set(p.node, w);
      position.set(d.position.subarray(p.offset * 3, (p.offset + p.count) * 3), w * 3);
      rotation.set(d.rotation.subarray(p.offset * 4, (p.offset + p.count) * 4), w * 4);
      logScale.set(d.logScale.subarray(p.offset * 3, (p.offset + p.count) * 3), w * 3);
      color.set(d.color.subarray(p.offset * 4, (p.offset + p.count) * 4), w * 4);
      w += p.count;
    }
    log(`  read ${meta.filenames[f]} (${d.count.toLocaleString()} splats) -> ${byFile.get(f).length} slices`);
  }
  if (w !== total) throw new Error(`wrote ${w} splats, expected ${total}`);

  // ── encode, keeping the order the slices were written in ──
  const outDir = path.join(bundleDir, outName);
  const enc = sog.encodeSog({ count: total, position, rotation, logScale, color });

  // A DERIVED FILE MUST NOT CLAIM A BIGGER SPLAT THAN ITS SOURCES HELD.
  //
  // This is not pedantry, it broke a real gate. `scripts/prune-splat-outliers.mjs`
  // repaired la-filature, aix and perry-road so their largest splat is EXACTLY
  // the 20 m ceiling the renderer clamps to, which means their scale codebooks
  // carry exactly ln(20) as a float64. `decodeSog` hands back Float32Array, and
  // ln(20) rounds UP in float32: exp(fround(ln 20)) is 20.000000677601832. The
  // encoder then faithfully stores that float32 value as a float64 codebook
  // entry, and the shell declares a 20.0000007 m splat.
  //
  // Physically that is 0.7 micrometres on a 20 m splat. As a contract it is a
  // derived file inventing geometry its sources did not contain, and
  // splat-scale-clamp.spec.ts reads these codebooks and asserts <= 20. It was
  // right to fail. Clamping to the source range cannot lose anything real: the
  // only entries outside it are ones float32 rounding put there.
  if (Number.isFinite(srcScaleMax)) {
    const cb = enc.meta.scales.codebook;
    let pulled = 0;
    for (let i = 0; i < cb.length; i++) {
      const c = Math.min(srcScaleMax, Math.max(srcScaleMin, cb[i]));
      if (c !== cb[i]) { cb[i] = c; pulled++; }
    }
    if (pulled) log(`clamped ${pulled} scale level(s) back inside the source range (max ${Math.exp(srcScaleMax).toFixed(3)} m)`);
  }

  writeSog(outDir, enc);
  log(`encoded ${enc.width}x${enc.height} texels`);
  const afterBytes = dirBytes(outDir);
  log(`shell ${outName}/: ${(afterBytes / 1e6).toFixed(2)} MB  (was ${(beforeBytes / 1e6).toFixed(1)} MB, ${(beforeBytes / afterBytes).toFixed(1)}x less)`);

  // ── repoint ──
  // The backup lands OUTSIDE public/, which is not fussiness: headers-cache.spec
  // asserts every file under public/ matches a rule in public/_headers, because
  // public/ is the deployed tree. A .bak beside the index failed that spec, and
  // it was right to: a stale copy of the live index is not something to ship.
  const bakDir = path.join(ROOT, '.bake-backups', path.basename(bundleDir));
  fs.mkdirSync(bakDir, { recursive: true });
  const bak = path.join(bakDir, 'lod-meta.json');
  if (!fs.existsSync(bak)) fs.copyFileSync(metaPath, bak);
  const shellIdx = meta.filenames.length;
  meta.filenames.push(`${outName}/meta.json`);
  for (const p of picks) {
    const v = leaves[p.node].lods[String(p.level)];
    v.file = shellIdx;
    v.offset = at.get(p.node);
  }
  // DECLARE WHAT EVERY FILE REALLY HOLDS, because the repoint just made the
  // tree's own references an unsafe proxy for it. A reader that sizes a pool
  // from the largest referenced `offset + count` is correct only while the tree
  // references all of a file; moving a file's coarsest slices into the shell
  // leaves it referenced through a smaller extent, and a pool sized from that
  // fills while the runtime still believes it has room. Measured right after
  // this bake first ran: aix was one page short and perry-road eight.
  meta.fileSplats = meta.filenames.map((u) => {
    const mf = path.join(bundleDir, u);
    if (!fs.existsSync(mf)) return 0;
    return JSON.parse(fs.readFileSync(mf, 'utf8')).count ?? 0;
  });
  fs.writeFileSync(metaPath, JSON.stringify(meta));
  log(`lod-meta.json repointed ${picks.length} coarsest levels at filenames[${shellIdx}], and declares ${meta.fileSplats.length} file sizes`);

  // ── files nobody points at any more ──
  // A source file that held ONLY coarsest slices has just lost every reference.
  // On la-sarraz that is the whole of 7_0, because it was already a level-pure
  // level-7 file and 980 of the 1091 pinned slices came from it; the shell is
  // effectively a copy of it with the other 111 nodes' splats merged in. The
  // bytes are harmless where they sit, but they are dead weight in the bundle
  // and on R2, so they are reported rather than left to be noticed later.
  // Not deleted: removing capture data is the operator's call, not the bake's.
  const referenced = new Set();
  for (const n of leaves) for (const v of Object.values(n.lods)) if (v?.file >= 0) referenced.add(v.file);
  const orphans = meta.filenames
    .map((u, f) => ({ f, u }))
    .filter(({ f }) => f !== shellIdx && !referenced.has(f) && byFile.has(f));
  if (orphans.length) {
    let ob = 0;
    for (const o of orphans) ob += sogBytes(path.join(bundleDir, o.u));
    log(`orphaned by the repoint: ${orphans.map((o) => path.dirname(o.u)).join(', ')} (${(ob / 1e6).toFixed(2)} MB, safe to prune)`);
  }

  // ── the index's gzip copy and the SHLS manifest both describe the index ──
  // `lod-meta.json.gz` is verified against the INFLATED bytes by sha256 and
  // manifest.shls.json carries a hash per resource, so an in-place edit to the
  // index silently invalidates both: a cold visit would fetch the gzip, inflate
  // the OLD index and never learn the shell exists. The pre-commit hook audits
  // the manifest, which is the only reason this would have been caught at all.
  const adapt = await import(pathToFileURL(path.join(ROOT, 'scripts/adapt-sog-octree.mjs')).href);
  const dm = adapt.buildDeliveryManifest(bundleDir);
  fs.writeFileSync(path.join(bundleDir, adapt.MANIFEST_NAME), JSON.stringify(dm));
  const pinned = dm.groups.filter((g) => dm.cache.pin_levels.includes(g.level));
  log(`manifest + index gzip rebuilt; pinned ${pinned.length} group(s), ` +
    `${(pinned.reduce((s, g) => s + g.bytes, 0) / 1e6).toFixed(2)} MB`);

  if (doVerify) verify({ outDir, total, position, rotation, logScale, color, sog });

  // The files changed in place, under the same names.
  log('files changed in place: a CDN that caches them by name must be told.');

}

// Read the baked shell back with the same reader the runtime uses and say what
// the requantisation cost, per attribute. An unverified "it is probably fine"
// is exactly the claim this project does not accept.
function verify({ outDir, total, position, rotation, logScale, color, sog }) {
  const d = readSog(path.join(outDir, 'meta.json'), sog, 'verify');
  if (d.count !== total) { log(`VERIFY: count ${d.count} != ${total}`); return; }
  // Percentiles, not just mean and max: a codebook built from quantiles puts
  // its levels where the data is dense, so the worst splat in a long tail can
  // be far off while the whole distribution is tight. Mean alone hides that and
  // max alone makes one outlier look like the normal case.
  const stat = (name, a, b, stride, n) => {
    const e = new Float64Array(n * stride);
    let sum = 0;
    for (let i = 0; i < e.length; i++) { e[i] = Math.abs(a[i] - b[i]); sum += e[i]; }
    const s = Float64Array.prototype.slice.call(e).sort();
    const q = (f) => s[Math.min(s.length - 1, Math.floor(f * s.length))];
    const over = (t) => { const i = s.findIndex((x) => x > t); return i < 0 ? 0 : s.length - i; };
    log(`  ${name.padEnd(9)} mean ${(sum / e.length).toExponential(2)}  p99 ${q(0.99).toExponential(2)}` +
      `  p99.99 ${q(0.9999).toExponential(2)}  max ${q(1).toExponential(2)}  over 0.1: ${over(0.1)}`);
  };
  log('verify: baked shell read back against the source slices');
  stat('position', position, d.position, 3, total);
  stat('logScale', logScale, d.logScale, 3, total);
  stat('color', color, d.color, 4, total);
  // A quaternion and its negation are the same rotation, so compare the angle.
  let qmax = 0;
  for (let i = 0; i < total; i++) {
    let dot = 0;
    for (let k = 0; k < 4; k++) dot += rotation[i * 4 + k] * d.rotation[i * 4 + k];
    qmax = Math.max(qmax, 2 * Math.acos(Math.min(1, Math.abs(dot))) * 180 / Math.PI);
  }
  log(`  rotation  max ${qmax.toFixed(3)} deg`);
}

main().catch((e) => { console.error('[shell]', e.message); process.exit(1); });

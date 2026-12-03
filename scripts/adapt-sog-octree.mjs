#!/usr/bin/env node
// adapt-sog-octree: put an SHLS 0.3 delivery manifest beside a PlayCanvas
// streamed-SOG bundle, without touching the bundle.
//
//   node shls/scripts/adapt-sog-octree.mjs public/arena/aix-sog
//
// WHY A DELIVERY MANIFEST AND NOT A REPACK. PlayCanvas's octree format
// (lod-meta.json + one directory of textures per file) already decides what the
// renderer asks for; SHLS 0.2 would have to re-slice the capture into its own
// chunks to say anything about it, and the engine would then not read them.
// The 0.3 "index" packaging leaves the renderer's own index in charge and adds
// the three things a transport needs that the index does not carry:
//   - a content hash per URL, so a warm cache can key on WHAT the bytes are
//     rather than WHERE they came from (a re-bake under the same names is then
//     a cache miss, not stale geometry);
//   - which octree file ("group") each URL belongs to and its LOD level, so a
//     cache can pin the coarsest level and a predictor can fetch whole files;
//   - byte sizes, so progress and eviction can be planned before a fetch.
// Spec: SPEC.md, section 17.

import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';

export const SHLS_DELIVERY_VERSION = '0.3';
export const MANIFEST_NAME = 'manifest.shls.json';

export function sha256Hex(bytes) {
  return crypto.createHash('sha256').update(bytes).digest('hex');
}

/**
 * Walk a lod-meta.json tree and return, per file index, every LOD level it is
 * referenced at, its COARSEST such level, and the splats it carries.
 *
 * A file can serve two levels: the merged bundles (aix-sog-merged) point the
 * coarsest level at the same file as the one below it where a node has nothing
 * coarser to offer. `level` is the coarsest, because that is the question
 * pinning asks: does a first, all-coarse frame need this file.
 */
export function groupLevels(lodMeta) {
  const n = lodMeta.filenames.length;
  const levels = Array.from({ length: n }, () => new Set());
  const splats = new Array(n).fill(0);
  const stack = [lodMeta.tree];
  while (stack.length) {
    const node = stack.pop();
    if (node.children) stack.push(...node.children);
    if (!node.lods) continue;
    for (const [k, lod] of Object.entries(node.lods)) {
      levels[lod.file].add(Number(k));
      splats[lod.file] += lod.count ?? 0;
    }
  }
  const all = levels.map((s) => [...s].sort((a, b) => a - b));
  const level = all.map((l) => (l.length ? l[l.length - 1] : -1));
  return { level, levels: all, splats };
}

/** The payload URLs a per-file meta.json names, relative to its directory. */
export function payloadFilesOf(fileMeta) {
  const out = [];
  const walk = (o) => {
    for (const [k, v] of Object.entries(o)) {
      if (k === 'files' && Array.isArray(v)) out.push(...v);
      else if (v && typeof v === 'object' && !Array.isArray(v)) walk(v);
    }
  };
  walk(fileMeta);
  return out;
}

/**
 * Build the manifest object for a bundle directory. Pure apart from reading
 * the directory; the caller decides whether to write it.
 */
export function buildDeliveryManifest(
  bundleDir, sceneId = path.basename(bundleDir).replace(/-sog(-[a-z0-9]+)*$/, ''), { writeEncodings = true } = {},
) {
  const read = (rel) => fs.readFileSync(path.join(bundleDir, rel));
  const indexBytes = read('lod-meta.json');
  const lodMeta = JSON.parse(indexBytes.toString('utf8'));
  const { level, levels: groupLevelSets, splats } = groupLevels(lodMeta);
  const levels = lodMeta.lodLevels;

  // A gzip copy of the index rides beside it. The index is the one file every
  // cold visit must download in full before the renderer can ask for anything
  // else, it is JSON of floats (aix-sog-merged: 3.34 MB, 0.54 MB gzipped), and
  // R2 serves it uncompressed because the objects carry no Content-Type. The
  // CDN can be fixed too; this makes the saving independent of how the CDN is
  // configured. The client verifies the INFLATED bytes against `sha256`, so
  // the copy cannot drift from the original unnoticed.
  const indexGz = zlib.gzipSync(indexBytes, { level: 9 });
  if (writeEncodings) fs.writeFileSync(path.join(bundleDir, 'lod-meta.json.gz'), indexGz);
  const resources = [{
    uri: 'lod-meta.json', bytes: indexBytes.length, sha256: sha256Hex(indexBytes), role: 'index',
    encodings: [{ encoding: 'gzip', uri: 'lod-meta.json.gz', bytes: indexGz.length, sha256: sha256Hex(indexGz) }],
  }];
  const groups = [];
  lodMeta.filenames.forEach((metaUri, id) => {
    const dir = metaUri.slice(0, metaUri.lastIndexOf('/') + 1);
    const metaBytes = read(metaUri);
    const payload = payloadFilesOf(JSON.parse(metaBytes.toString('utf8')));
    const uris = [metaUri, ...payload.map((f) => dir + f)];
    let bytes = 0;
    for (const uri of uris) {
      const b = uri === metaUri ? metaBytes : read(uri);
      bytes += b.length;
      resources.push({ uri, bytes: b.length, sha256: sha256Hex(b), role: 'payload', group: id });
    }
    // A file the tree never references is dead weight the engine never asks
    // for. Kept in the manifest (it is in the bundle) but marked, so a cache
    // does not pin or prefetch it.
    groups.push({ id, uri: metaUri, level: level[id], levels: groupLevelSets[id], splats: splats[id], bytes, uris });
  });

  // The far-field environment layer, when the bundle has one: loaded once at
  // boot, whole, whatever the camera does. It is outside the octree's file
  // list, so it gets its own group id past the last file, and it is pinned
  // with the coarsest level because a first frame draws it.
  let envGroup = null;
  if (typeof lodMeta.environment === 'string' && lodMeta.environment.length > 0) {
    const metaUri = lodMeta.environment;
    const dir = metaUri.slice(0, metaUri.lastIndexOf('/') + 1);
    const metaBytes = read(metaUri);
    const fileMeta = JSON.parse(metaBytes.toString('utf8'));
    const uris = [metaUri, ...payloadFilesOf(fileMeta).map((f) => dir + f)];
    const id = lodMeta.filenames.length;
    let bytes = 0;
    for (const uri of uris) {
      const b = uri === metaUri ? metaBytes : read(uri);
      bytes += b.length;
      resources.push({ uri, bytes: b.length, sha256: sha256Hex(b), role: 'payload', group: id });
    }
    envGroup = { id, uri: metaUri, level: levels - 1, levels: [levels - 1], splats: fileMeta.count ?? 0, bytes, uris, environment: true };
    groups.push(envGroup);
  }

  return {
    shls_version: SHLS_DELIVERY_VERSION,
    profile: 'delivery',
    scene_id: sceneId,
    asset: { codec: 'sog', renderer_hint: 'playcanvas-gsplat-octree', sh_degree: 0 },
    packaging: { type: 'index', index_uri: 'lod-meta.json', index_format: 'playcanvas-sog-octree', lod_levels: levels },
    resources,
    groups,
    // Level 0 is the FINEST in this format (the engine picks lods[0] up close),
    // so the coarsest complete level is lodLevels - 1.
    cache: { pin_levels: [levels - 1] },
  };
}

const isMain = process.argv[1] && process.argv[1] === fileURLToPath(import.meta.url);
if (isMain) {
  const dirs = process.argv.slice(2);
  if (dirs.length === 0) {
    console.error('usage: node shls/scripts/adapt-sog-octree.mjs <bundle-dir> [...]');
    process.exit(2);
  }
  for (const dir of dirs) {
    const m = buildDeliveryManifest(dir);
    const out = path.join(dir, MANIFEST_NAME);
    fs.writeFileSync(out, JSON.stringify(m));
    const bytes = m.resources.reduce((s, r) => s + r.bytes, 0);
    const pinned = m.groups.filter((g) => m.cache.pin_levels.includes(g.level));
    console.log(`${out}: ${m.resources.length} resources, ${m.groups.length} groups, ` +
      `${(bytes / 1e6).toFixed(1)} MB, pinned ${pinned.length} groups ` +
      `(${(pinned.reduce((s, g) => s + g.bytes, 0) / 1e6).toFixed(1)} MB)`);
  }
}

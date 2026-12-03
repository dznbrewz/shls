#!/usr/bin/env node
// shls/scripts/convert-legacy.mjs
//
// Convert a legacy host SceneManifest (version 1)
// into an SHLS v0.1 manifest with packaging.type = "files".
// No re-encoding — the underlying .compressed.ply chunk files are reused as-is.
//
// Usage:
//   node shls/scripts/convert-legacy.mjs <legacy-manifest.json> [--out <path>] [--codec compressed.ply] [--sh-degree 0]
//
// Default output: <dir>/manifest.shls.json next to the input — the
// "sibling-of-legacy" convention from spec §5.1 that lets decoders find
// the SHLS file by substituting manifest.json → manifest.shls.json without
// knowing scene_id ahead of time. Use --out to override (e.g., for the
// canonical <scene_id>.shls.json naming when many manifests share a dir).

import { existsSync } from 'node:fs';
import { readFile, writeFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import process from 'node:process';
import { fileURLToPath } from 'node:url';

const SHLS_VERSION = '0.2';
const DEFAULT_LADDER = [
  // `decimation_factor` is the RATIO of source splats to level splats, and
  // keeps its name for format compatibility even though slice-octree builds
  // these levels by MERGING now rather than by dropping chunks. The number is
  // still right: LOD 0 is about a quarter of the splats. See
  // the host pipeline's splat-merge step.
  { id: 0, geometric_error_m: 0.40, screen_space_error_px: 64, refine: 'REPLACE', decimation_factor: 4 },
  { id: 1, geometric_error_m: 0.20, screen_space_error_px: 32, refine: 'REPLACE', decimation_factor: 2 },
  { id: 2, geometric_error_m: 0.10, screen_space_error_px: 16, refine: 'REPLACE', decimation_factor: 1 },
];

function parseArgs(argv) {
  const args = { input: null, out: null, codec: 'compressed.ply', sh_degree: 0 };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--out') args.out = argv[++i];
    else if (a === '--codec') args.codec = argv[++i];
    else if (a === '--sh-degree') args.sh_degree = Number(argv[++i]);
    else if (a === '-h' || a === '--help') {
      printUsage();
      process.exit(0);
    } else if (!args.input) {
      args.input = a;
    } else {
      console.error(`Unknown argument: ${a}`);
      printUsage();
      process.exit(2);
    }
  }
  if (!args.input) {
    console.error('Missing required positional argument: <legacy-manifest.json>');
    printUsage();
    process.exit(2);
  }
  return args;
}

function printUsage() {
  console.error(
    'Usage: node shls/scripts/convert-legacy.mjs <legacy-manifest.json> [--out <path>] [--codec compressed.ply] [--sh-degree 0]',
  );
}

export function convert(legacy, opts) {
  if (legacy.version !== 1) {
    throw new Error(`expected legacy version 1, got ${legacy.version}`);
  }
  // Resolve sidecar candidate paths relative to the chunked-dir (the
  // directory containing the input legacy manifest). The legacy schema
  // stores `mesh_proxy_url` / `cubemap_url` as either repo-rooted paths
  // (slicer placeholders are bare filenames like 'mesh-proxy.glb', and
  // scripts/pipeline.mjs may patch them to absolute /arena/... paths).
  // We probe the bare-filename form inside chunked-dir — the placeholders
  // emitted by slice-octree.mjs are never accompanied by real assets, so
  // this guard collapses to "omit sidecar" for every shipped manifest
  // today. Real captures with baked sidecars would drop the .glb / .hdr
  // next to manifest.json, which this probe picks up.
  const chunkedDir = opts.chunkedDir ?? null;
  const meshProxyName = typeof legacy.mesh_proxy_url === 'string' ? legacy.mesh_proxy_url : '';
  const cubemapName = typeof legacy.cubemap_url === 'string' ? legacy.cubemap_url : '';
  const meshExists = !!(chunkedDir && meshProxyName && existsSync(join(chunkedDir, meshProxyName)));
  const cubemapExists = !!(chunkedDir && cubemapName && existsSync(join(chunkedDir, cubemapName)));
  const ladder = DEFAULT_LADDER;
  const chunks = legacy.chunks.map((c) => {
    // v0.2 + per-LOD-depth (slice-octree.mjs --depth-per-lod) — chunks
    // can legitimately omit LODs that live on a different depth's chunks
    // (e.g. with --depth-per-lod=2,2,3 the depth-2 chunks omit LOD2 and
    // the depth-3 chunks omit LOD0/LOD1). Skip missing entries instead
    // of throwing — pack.mjs already tolerates absent variants per spec
    // §5.7, and the audit only requires `variants.length >= 1`. Forcing
    // every chunk to carry every LOD would defeat the point of per-LOD
    // depth.
    const variants = ladder
      .map((lod) => {
        const v = c.variants[String(lod.id)];
        if (!v) return null;
        // v0.2 — forward view-aware fields when the legacy producer stamped
        // them on (slice-octree.mjs does as of 2026-05-20). Absent → omit so
        // the validator falls back to the ladder default.
        const entry = {
          lod: lod.id,
          uri: v.url,
          bytes: v.bytes,
          splat_count: v.splat_count,
        };
        if (typeof v.geometric_error === 'number') {
          entry.geometric_error = v.geometric_error;
        }
        if (typeof v.mean_opacity === 'number') {
          entry.mean_opacity = v.mean_opacity;
        }
        return entry;
      })
      .filter((entry) => entry !== null);
    if (variants.length === 0) {
      throw new Error(`chunk ${c.chunk_id} has no variants — at least one LOD is required (spec §5.7)`);
    }
    const chunkOut = {
      id: c.chunk_id,
      bounds_sphere: { center: [...c.bounds.center], radius: c.bounds.radius },
      aabb: { min: [...c.aabb.min], max: [...c.aabb.max] },
      variants,
    };
    // v0.2 — parent_chunk_id is OPTIONAL; emit when the slicer wrote it.
    // `null` is meaningful (= root-resident), so we use `in` not truthy check.
    if ('parent_chunk_id' in c) {
      chunkOut.parent_chunk_id = c.parent_chunk_id;
    }
    return chunkOut;
  });

  const blobs = ladder.map((lod) => {
    const totalBytes = chunks.reduce((acc, c) => {
      const v = c.variants.find((x) => x.lod === lod.id);
      return acc + (v?.bytes ?? 0);
    }, 0);
    return { lod: lod.id, bytes: totalBytes };
  });

  const out = {
    shls_version: SHLS_VERSION,
    scene_id: legacy.scene_id,
    generated_at: new Date().toISOString(),
    generator: 'shls/scripts/convert-legacy.mjs@0.1.0',
    bounds: { min: [...legacy.bounds.min], max: [...legacy.bounds.max] },
    octree_depth: legacy.octree_depth,
    asset: {
      codec: opts.codec,
      renderer_hint: 'playcanvas-gsplat',
      sh_degree: opts.sh_degree,
    },
    lod_ladder: ladder,
    packaging: { type: 'files', blobs },
    chunks,
  };
  // Only emit the sidecar block when at least one of the candidate files
  // actually exists on disk relative to the chunked-dir. Stripping the
  // dead placeholder block keeps loaders from chasing 404s on .glb/.hdr
  // sidecars that have never been baked (see SHLS_AUDIT_REPORT_2026_05_20).
  if (meshExists || cubemapExists) {
    const sidecar = {};
    if (meshExists) sidecar.mesh_proxy = meshProxyName;
    if (cubemapExists) sidecar.cubemap = cubemapName;
    out.sidecar = sidecar;
  }
  return out;
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const inputAbs = resolve(args.input);
  const raw = await readFile(inputAbs, 'utf8');
  const legacy = JSON.parse(raw);

  const shls = convert(legacy, {
    codec: args.codec,
    sh_degree: args.sh_degree,
    chunkedDir: dirname(inputAbs),
  });
  const outAbs = args.out
    ? resolve(args.out)
    : join(dirname(inputAbs), 'manifest.shls.json');

  await writeFile(outAbs, JSON.stringify(shls, null, 2) + '\n', 'utf8');
  console.log(`wrote ${outAbs}`);
  console.log(`  scene_id      ${shls.scene_id}`);
  console.log(`  shls_version  ${shls.shls_version}`);
  console.log(`  chunks        ${shls.chunks.length}`);
  console.log(`  lod_ladder    ${shls.lod_ladder.map((l) => l.id).join(', ')}`);
  console.log(`  packaging     ${shls.packaging.type}`);
  for (const b of shls.packaging.blobs) {
    console.log(`    lod ${b.lod}: ${(b.bytes / (1024 * 1024)).toFixed(2)} MB total across ${shls.chunks.length} files`);
  }
}

// Pure helpers (convert) are importable for unit tests; main() only runs
// when invoked as a script. See `reference_unit_test_pattern` memory.
const isMain = process.argv[1] && process.argv[1] === fileURLToPath(import.meta.url);
if (isMain) {
  main().catch((err) => {
    console.error(err.stack ?? err.message ?? String(err));
    process.exit(1);
  });
}

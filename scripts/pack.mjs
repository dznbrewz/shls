#!/usr/bin/env node
// shls/scripts/pack.mjs
//
// Repack a files-mode SHLS manifest into byterange mode (spec §6).
//
// For each LOD declared in lod_ladder, walks chunks in manifest order, reads
// each variant's payload file, concatenates them into a single per-LOD blob
// padded to 4-byte alignment (spec §6.1.2), and computes SHA-256 of the
// whole blob + each variant region. Writes <scene_id>.lod<L>.bin next to
// the manifest and rewrites the manifest with packaging.type = "byterange",
// replacing each variant's {uri, bytes} with {byte_range: {offset, length}, sha256}.
//
// The pack is idempotent — re-running on a byterange manifest is a no-op
// (the script refuses with a clear error; convert back via convert-legacy
// if you genuinely need to rebuild from per-file PLYs).
//
// Usage:
//   node shls/scripts/pack.mjs <manifest.shls.json> [--out <path>] [--align 4|4096] [--dry-run]
//
// Defaults: output overwrites the input manifest in place; blobs are written
// next to it as <scene_id>.lod<N>.bin. --align defaults to 4 (spec MUST);
// pass --align 4096 for the optional CDN-edge-slice optimisation.

import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import process from 'node:process';

const SHLS_VERSION = '0.2';
const DEFAULT_ALIGN = 4;
const PACKER_GENERATOR = 'shls/scripts/pack.mjs@0.2.0';

// ---------- pure helpers (exported for unit tests) ----------

/** Round `n` up to the next multiple of `align`. align=1 → identity. */
export function alignUp(n, align) {
  if (align <= 1) return n;
  const rem = n % align;
  return rem === 0 ? n : n + (align - rem);
}

/** Given an ordered list of variant byte lengths, return the byte_range
 *  ({offset, length}) of each in the packed blob, honouring inter-variant
 *  padding to `align`. The blob's final size is alignUp(lastEnd, align) is
 *  NOT applied (trailing alignment is unnecessary). */
export function planByteRanges(variantLengths, align = DEFAULT_ALIGN) {
  const ranges = [];
  let offset = 0;
  for (const length of variantLengths) {
    ranges.push({ offset, length });
    offset = alignUp(offset + length, align);
  }
  return ranges;
}

/** Total blob size for a planned set of byte ranges. */
export function totalBlobSize(ranges) {
  if (ranges.length === 0) return 0;
  const last = ranges[ranges.length - 1];
  return last.offset + last.length;
}

/** SHA-256 of a Uint8Array, lowercase hex. */
export function sha256Hex(bytes) {
  return createHash('sha256').update(bytes).digest('hex');
}

// ---------- main pack flow ----------

function parseArgs(argv) {
  const opts = { input: null, out: null, align: DEFAULT_ALIGN, dryRun: false };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--out') opts.out = argv[++i];
    else if (a === '--align') opts.align = Number(argv[++i]);
    else if (a === '--dry-run') opts.dryRun = true;
    else if (a === '-h' || a === '--help') {
      printUsage();
      process.exit(0);
    } else if (!opts.input) {
      opts.input = a;
    } else {
      console.error(`Unknown argument: ${a}`);
      printUsage();
      process.exit(2);
    }
  }
  if (!opts.input) {
    console.error('Missing required positional argument: <manifest.shls.json>');
    printUsage();
    process.exit(2);
  }
  if (!Number.isInteger(opts.align) || opts.align < 1) {
    console.error(`--align must be a positive integer (got ${opts.align})`);
    process.exit(2);
  }
  return opts;
}

function printUsage() {
  console.error(
    'Usage: node shls/scripts/pack.mjs <manifest.shls.json> [--out <path>] [--align 4|4096] [--dry-run]',
  );
}

async function packManifest({ inputPath, outPath, align, dryRun }) {
  const manifestRaw = await readFile(inputPath, 'utf8');
  const manifest = JSON.parse(manifestRaw);

  if (manifest.shls_version && !manifest.shls_version.startsWith('0.')) {
    throw new Error(
      `pack.mjs only supports SHLS 0.x, got ${manifest.shls_version}`,
    );
  }
  if (manifest?.packaging?.type !== 'files') {
    throw new Error(
      `pack.mjs expects packaging.type="files" input (got "${manifest?.packaging?.type}"). ` +
        `Re-run convert-legacy.mjs if you need to rebuild a files-mode manifest from PLYs.`,
    );
  }
  if (!Array.isArray(manifest.lod_ladder) || manifest.lod_ladder.length === 0) {
    throw new Error('manifest.lod_ladder is missing or empty');
  }
  if (!Array.isArray(manifest.chunks) || manifest.chunks.length === 0) {
    throw new Error('manifest.chunks is missing or empty');
  }

  const manifestDir = dirname(inputPath);
  const sceneId = manifest.scene_id;

  // Plan + read per LOD. Sequential per-LOD; per-variant reads inside each
  // LOD are also sequential to keep memory predictable on a 4 GB iGPU box.
  const ladderLods = manifest.lod_ladder.map((l) => l.id);
  const newChunks = manifest.chunks.map((c) => ({ ...c, variants: [] }));
  const blobOut = [];

  for (const lod of ladderLods) {
    const variantPlan = [];
    for (let ci = 0; ci < manifest.chunks.length; ci++) {
      const chunk = manifest.chunks[ci];
      const variant = chunk.variants.find((v) => v.lod === lod);
      if (!variant) continue; // chunk omits this LOD; allowed per spec §5.7
      if (typeof variant.uri !== 'string' || !variant.uri) {
        throw new Error(`chunk "${chunk.id}" lod ${lod}: missing uri (files mode required)`);
      }
      variantPlan.push({ chunkIndex: ci, chunkId: chunk.id, variant });
    }

    if (variantPlan.length === 0) {
      console.warn(`lod ${lod}: no variants — skipping blob emission`);
      continue;
    }

    // Read every variant file. We need bytes anyway to compute SHA + write blob.
    const variantBytes = [];
    for (const v of variantPlan) {
      const filePath = join(manifestDir, v.variant.uri);
      const bytes = new Uint8Array(await readFile(filePath));
      if (v.variant.bytes !== undefined && bytes.byteLength !== v.variant.bytes) {
        throw new Error(
          `chunk "${v.chunkId}" lod ${lod}: declared bytes=${v.variant.bytes} ` +
            `but file ${v.variant.uri} is ${bytes.byteLength}`,
        );
      }
      variantBytes.push(bytes);
    }

    const ranges = planByteRanges(
      variantBytes.map((b) => b.byteLength),
      align,
    );
    const blobSize = totalBlobSize(ranges);
    const blob = new Uint8Array(blobSize); // zero-initialised → free padding

    for (let i = 0; i < variantBytes.length; i++) {
      blob.set(variantBytes[i], ranges[i].offset);
      const variantSha = sha256Hex(variantBytes[i]);
      const plan = variantPlan[i];
      // v0.2 — preserve view-aware fields from the source files-mode variant.
      // The pack only changes addressing (uri+bytes → byte_range); semantics
      // of geometric_error / mean_opacity carry through unchanged.
      const out = {
        lod,
        byte_range: { offset: ranges[i].offset, length: ranges[i].length },
        splat_count: plan.variant.splat_count,
        sha256: variantSha,
      };
      if (typeof plan.variant.geometric_error === 'number') {
        out.geometric_error = plan.variant.geometric_error;
      }
      if (typeof plan.variant.mean_opacity === 'number') {
        out.mean_opacity = plan.variant.mean_opacity;
      }
      newChunks[plan.chunkIndex].variants.push(out);
    }

    const blobSha = sha256Hex(blob);
    const blobUri = `${sceneId}.lod${lod}.bin`;
    blobOut.push({ lod, uri: blobUri, bytes: blobSize, sha256: blobSha, data: blob });
  }

  // Sort variants within each chunk by lod ascending — readable + matches
  // lod_ladder traversal order in scheduler.
  for (const c of newChunks) {
    c.variants.sort((a, b) => a.lod - b.lod);
  }

  const packed = {
    ...manifest,
    generated_at: new Date().toISOString(),
    generator: PACKER_GENERATOR,
    packaging: {
      type: 'byterange',
      blobs: blobOut.map(({ lod, uri, bytes, sha256 }) => ({ lod, uri, bytes, sha256 })),
    },
    chunks: newChunks,
  };

  if (dryRun) {
    return { packed, blobs: blobOut, wrote: [] };
  }

  const wrote = [];
  for (const b of blobOut) {
    const outBlob = join(manifestDir, b.uri);
    await writeFile(outBlob, b.data);
    wrote.push({ kind: 'blob', path: outBlob, bytes: b.bytes });
  }
  await writeFile(outPath, JSON.stringify(packed, null, 2) + '\n', 'utf8');
  wrote.push({ kind: 'manifest', path: outPath });
  return { packed, blobs: blobOut, wrote };
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const inputPath = resolve(args.input);
  const outPath = args.out ? resolve(args.out) : inputPath;
  const { packed, blobs, wrote } = await packManifest({
    inputPath,
    outPath,
    align: args.align,
    dryRun: args.dryRun,
  });

  console.log(
    `${args.dryRun ? '[dry-run] ' : ''}packed scene "${packed.scene_id}" → ${packed.chunks.length} chunks × ${packed.lod_ladder.length} LODs`,
  );
  for (const b of blobs) {
    console.log(
      `  lod ${b.lod}: ${(b.bytes / (1024 * 1024)).toFixed(2)} MB → ${b.uri}  sha256=${b.sha256.slice(0, 12)}…`,
    );
  }
  if (!args.dryRun) {
    for (const w of wrote) {
      console.log(`  wrote ${w.kind.padEnd(8)} ${w.path}`);
    }
  }
}

const isMain = process.argv[1] && process.argv[1] === fileURLToPath(import.meta.url);
if (isMain) {
  main().catch((err) => {
    console.error(err.stack ?? err.message ?? String(err));
    process.exit(1);
  });
}

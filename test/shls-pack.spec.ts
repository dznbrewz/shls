// Logic regression — shls/scripts/pack.mjs pure helpers + end-to-end
// round-trip against the example-chunked byterange manifest.
//
// The pure helpers (alignUp / planByteRanges / totalBlobSize / sha256Hex) are
// the packing math. The end-to-end check loads the post-pack manifest, reads
// the per-LOD blobs from disk, slices each variant's byte_range out, and
// verifies sha256 + total bytes match the manifest declaration.

import { createHash } from 'node:crypto';
import { readFileSync, existsSync } from 'node:fs';
import { join, resolve } from 'node:path';

import { test, expect } from '@playwright/test';

import {
  alignUp,
  planByteRanges,
  sha256Hex,
  totalBlobSize,
} from '../scripts/pack.mjs';
import { validateShlsManifest } from '../src/manifest';
import { isByterangeVariant } from '../src/types';
import type { ShlsByterangeVariant } from '../src/types';

const ROOT = process.cwd();
const ROOM_DIR = resolve(ROOT, 'fixtures', 'example-chunked');
const ROOM_SHLS_PATH = join(ROOM_DIR, 'manifest.shls.json');

// ---------- pure helpers ----------

test.describe('pack — alignUp', () => {
  test('identity when align ≤ 1', () => {
    expect(alignUp(5, 1)).toBe(5);
    expect(alignUp(5, 0)).toBe(5);
  });

  test('rounds up to next multiple', () => {
    expect(alignUp(0, 4)).toBe(0);
    expect(alignUp(1, 4)).toBe(4);
    expect(alignUp(4, 4)).toBe(4);
    expect(alignUp(5, 4)).toBe(8);
    expect(alignUp(4097, 4096)).toBe(8192);
  });
});

test.describe('pack — planByteRanges', () => {
  test('lays out variants sequentially with 4-byte alignment by default', () => {
    const ranges = planByteRanges([10, 7, 12]);
    expect(ranges).toEqual([
      { offset: 0, length: 10 },
      { offset: 12, length: 7 },  // 10 → pad to 12
      { offset: 20, length: 12 }, // 19 → pad to 20
    ]);
  });

  test('alignment 1 packs back-to-back', () => {
    const ranges = planByteRanges([10, 7, 12], 1);
    expect(ranges).toEqual([
      { offset: 0, length: 10 },
      { offset: 10, length: 7 },
      { offset: 17, length: 12 },
    ]);
  });

  test('alignment 4096 produces page-aligned offsets', () => {
    const ranges = planByteRanges([5000, 100, 4097], 4096);
    expect(ranges[0].offset).toBe(0);
    expect(ranges[1].offset).toBe(8192);  // 5000 → next 4 KB boundary
    expect(ranges[2].offset).toBe(12288); // 8292 → next 4 KB boundary
  });

  test('empty input → empty plan', () => {
    expect(planByteRanges([])).toEqual([]);
  });
});

test.describe('pack — totalBlobSize', () => {
  test('returns end of last range (no trailing alignment)', () => {
    const ranges = planByteRanges([10, 7, 12]);
    expect(totalBlobSize(ranges)).toBe(32); // 20 + 12
  });

  test('zero for empty plan', () => {
    expect(totalBlobSize([])).toBe(0);
  });
});

test.describe('pack — sha256Hex', () => {
  test('matches node:crypto reference for known input', () => {
    const bytes = new Uint8Array([1, 2, 3, 4]);
    const reference = createHash('sha256').update(bytes).digest('hex');
    expect(sha256Hex(bytes)).toBe(reference);
  });

  test('returns 64-char lowercase hex', () => {
    const hex = sha256Hex(new Uint8Array([0]));
    expect(hex).toMatch(/^[0-9a-f]{64}$/);
  });
});

// ---------- end-to-end round-trip against the packed room manifest ----------

test.describe('pack — example-chunked round-trip', () => {
  // room arena retired (available:false) + assets gitignored — skip when absent.
  test.skip(!existsSync(ROOM_SHLS_PATH), 'example fixtures not present — see test/README.md to point these at a scene of your own');
  test('every variant byte_range slice matches its declared sha256', () => {
    const manifest = validateShlsManifest(
      JSON.parse(readFileSync(ROOM_SHLS_PATH, 'utf8')),
    );
    expect(manifest.packaging.type).toBe('byterange');

    // Read each blob once.
    const blobs = new Map<number, Buffer>();
    for (const b of manifest.packaging.blobs) {
      const blobPath = join(ROOM_DIR, b.uri as string);
      const data = readFileSync(blobPath);
      expect(data.byteLength).toBe(b.bytes);
      // Whole-blob sha matches manifest.
      expect(createHash('sha256').update(data).digest('hex')).toBe(b.sha256);
      blobs.set(b.lod, data);
    }

    // Per-variant: slice + sha matches manifest.
    for (const c of manifest.chunks) {
      for (const v of c.variants) {
        expect(isByterangeVariant(v)).toBe(true);
        const bv = v as ShlsByterangeVariant;
        const blob = blobs.get(bv.lod);
        expect(blob).toBeDefined();
        const slice = blob!.subarray(
          bv.byte_range.offset,
          bv.byte_range.offset + bv.byte_range.length,
        );
        expect(slice.byteLength).toBe(bv.byte_range.length);
        const sha = createHash('sha256').update(slice).digest('hex');
        expect(sha).toBe(v.sha256);
      }
    }
  });
});

// Logic regression — shls/src/load.ts.
//
// Covers (a) SHLS-first / legacy-fallback decision tree against a mock
// fetcher, (b) the unified-projection shape chunk-manager depends on,
// (c) byterange rejection (step 3 territory, not yet wired).

import { readFileSync, existsSync } from 'node:fs';
import { resolve } from 'node:path';

import { test, expect } from '@playwright/test';

import {
  defaultDeriveShlsUrl,
  loadShlsOrLegacy,
  pickBestVariant,
  type ResolvedVariant,
} from '../src/load';

const ROOT = process.cwd();
const ROOM_LEGACY_PATH = resolve(ROOT, 'fixtures', 'example-chunked', 'manifest.json');
const ROOM_SHLS_PATH = resolve(ROOT, 'fixtures', 'example-chunked', 'manifest.shls.json');
// room arena is retired (available:false) + its assets gitignored — room-fixture
// tests skip when the manifests aren't on disk (still run where they are).
const ROOM_PRESENT = existsSync(ROOM_SHLS_PATH) && existsSync(ROOM_LEGACY_PATH);

const LEGACY_URL = '/fixtures/example-chunked/manifest.json';
const SHLS_URL = '/fixtures/example-chunked/manifest.shls.json';

function fakeResponse(body: string, status = 200): Response {
  return new Response(body, {
    status,
    headers: { 'content-type': 'application/json' },
  });
}

function makeFetcher(responses: Record<string, () => Promise<Response>>): {
  fetcher: (url: string) => Promise<Response>;
  calls: string[];
} {
  const calls: string[] = [];
  return {
    calls,
    fetcher: async (url: string) => {
      calls.push(url);
      const handler = responses[url];
      if (!handler) throw new Error(`mock fetcher: no handler for ${url}`);
      return handler();
    },
  };
}

// ---------- URL derivation ----------

test.describe('defaultDeriveShlsUrl', () => {
  test('substitutes /manifest.json → /manifest.shls.json', () => {
    expect(defaultDeriveShlsUrl('/fixtures/example-chunked/manifest.json')).toBe(
      '/fixtures/example-chunked/manifest.shls.json',
    );
  });

  test('handles bare manifest.json (no leading slash)', () => {
    expect(defaultDeriveShlsUrl('manifest.json')).toBe('manifest.shls.json');
  });

  test('returns null for URLs that do not end in manifest.json', () => {
    expect(defaultDeriveShlsUrl('/foo/bar.json')).toBeNull();
    expect(defaultDeriveShlsUrl('/foo/scene.shls.json')).toBeNull();
  });
});

// ---------- SHLS-first path ----------

test.describe('loadShlsOrLegacy — SHLS-first', () => {
  test('returns source="shls" when SHLS manifest is present', async () => {
    test.skip(!ROOM_PRESENT, 'example fixtures not present — see test/README.md to point these at a scene of your own');
    const shlsBody = readFileSync(ROOM_SHLS_PATH, 'utf8');
    const { fetcher, calls } = makeFetcher({
      [SHLS_URL]: async () => fakeResponse(shlsBody),
    });

    const result = await loadShlsOrLegacy(LEGACY_URL, { fetcher });
    expect(result.source).toBe('shls');
    expect(result.shls.scene_id).toBe('room');
    // Chunk count tracks the mixed-depth slicer's output (--depth-per-lod=2,2,3).
    // Room emits 48 chunks under the hierarchical topology: 1 root + 47
    // descendants. Pinned so we notice if the source asset or slicer changes.
    // See SPEC.md §5.7 for v0.2 hierarchy semantics.
    expect(result.chunks).toHaveLength(48);
    // Room is now a hierarchical slicer output — exactly one root, rest children.
    const roots = result.chunks.filter((c) => c.parent_chunk_id === null);
    const children = result.chunks.filter((c) => c.parent_chunk_id !== null);
    expect(roots).toHaveLength(1);
    expect(children).toHaveLength(47);
    expect(calls).toEqual([SHLS_URL]);
  });

  test('chunks are projected with ResolvedVariants carrying fetch_url', async () => {
    test.skip(!ROOM_PRESENT, 'example fixtures not present — see test/README.md to point these at a scene of your own');
    const shlsBody = readFileSync(ROOM_SHLS_PATH, 'utf8');
    const { fetcher } = makeFetcher({
      [SHLS_URL]: async () => fakeResponse(shlsBody),
    });

    const result = await loadShlsOrLegacy(LEGACY_URL, { fetcher });
    for (const c of result.chunks) {
      expect(c.variants.length).toBeGreaterThan(0);
      for (const v of c.variants) {
        expect(v).toHaveProperty('fetch_url');
        expect(v.fetch_url.length).toBeGreaterThan(0);
        expect(typeof v.splat_count).toBe('number');
      }
    }
  });

  test('surfaces validation errors from a malformed SHLS file (does NOT fall back)', async () => {
    const { fetcher } = makeFetcher({
      [SHLS_URL]: async () =>
        fakeResponse(JSON.stringify({ shls_version: '0.1', scene_id: '' })),
    });
    await expect(loadShlsOrLegacy(LEGACY_URL, { fetcher })).rejects.toThrow(/SHLS validation/);
  });
});

// ---------- legacy fallback ----------

test.describe('loadShlsOrLegacy — legacy fallback', () => {
  test('falls back to legacy when SHLS returns 404', async () => {
    test.skip(!ROOM_PRESENT, 'example fixtures not present — see test/README.md to point these at a scene of your own');
    const legacyBody = readFileSync(ROOM_LEGACY_PATH, 'utf8');
    const { fetcher, calls } = makeFetcher({
      [SHLS_URL]: async () => new Response('', { status: 404 }),
      [LEGACY_URL]: async () => fakeResponse(legacyBody),
    });

    const result = await loadShlsOrLegacy(LEGACY_URL, { fetcher });
    expect(result.source).toBe('legacy');
    expect(result.shls.scene_id).toBe('room');
    // Mirrors the SHLS-first ground-truth: room slices to 48 chunks under
    // the mixed-depth slicer (--depth-per-lod=2,2,3).
    expect(result.chunks).toHaveLength(48);
    expect(calls).toEqual([SHLS_URL, LEGACY_URL]);
  });

  test('falls back to legacy when SHLS fetch throws (network error)', async () => {
    test.skip(!ROOM_PRESENT, 'example fixtures not present — see test/README.md to point these at a scene of your own');
    const legacyBody = readFileSync(ROOM_LEGACY_PATH, 'utf8');
    const { fetcher } = makeFetcher({
      [SHLS_URL]: async () => {
        throw new TypeError('NetworkError when attempting to fetch resource');
      },
      [LEGACY_URL]: async () => fakeResponse(legacyBody),
    });

    const result = await loadShlsOrLegacy(LEGACY_URL, { fetcher });
    expect(result.source).toBe('legacy');
  });

  test('skips SHLS entirely when deriveShlsUrl returns null', async () => {
    test.skip(!ROOM_PRESENT, 'example fixtures not present — see test/README.md to point these at a scene of your own');
    const legacyBody = readFileSync(ROOM_LEGACY_PATH, 'utf8');
    const { fetcher, calls } = makeFetcher({
      [LEGACY_URL]: async () => fakeResponse(legacyBody),
    });

    const result = await loadShlsOrLegacy(LEGACY_URL, {
      fetcher,
      deriveShlsUrl: () => null,
    });
    expect(result.source).toBe('legacy');
    expect(calls).toEqual([LEGACY_URL]);
  });

  test('throws when both SHLS and legacy fail', async () => {
    const { fetcher } = makeFetcher({
      [SHLS_URL]: async () => new Response('', { status: 404 }),
      [LEGACY_URL]: async () => new Response('', { status: 500 }),
    });

    await expect(loadShlsOrLegacy(LEGACY_URL, { fetcher })).rejects.toThrow(/legacy manifest/);
  });
});

// ---------- byterange mode ----------

test.describe('loadShlsOrLegacy — byterange mode', () => {
  test('resolves byterange variants by stamping fetch_url from packaging.blobs', async () => {
    const byterangeManifest = {
      shls_version: '0.1',
      scene_id: 'test',
      bounds: { min: [-1, -1, -1], max: [1, 1, 1] },
      octree_depth: 0,
      asset: { codec: 'sog', sh_degree: 0 },
      lod_ladder: [
        { id: 0, geometric_error_m: 0.1, screen_space_error_px: 16, refine: 'REPLACE', decimation_factor: 1 },
      ],
      packaging: {
        type: 'byterange',
        blobs: [{ lod: 0, uri: 'test.lod0.bin', bytes: 1024 }],
      },
      chunks: [
        {
          id: '0',
          bounds_sphere: { center: [0, 0, 0], radius: 1 },
          aabb: { min: [-1, -1, -1], max: [1, 1, 1] },
          variants: [{ lod: 0, byte_range: { offset: 0, length: 1024 }, splat_count: 100 }],
        },
      ],
    };
    const { fetcher } = makeFetcher({
      [SHLS_URL]: async () => fakeResponse(JSON.stringify(byterangeManifest)),
    });

    const result = await loadShlsOrLegacy(LEGACY_URL, { fetcher });
    expect(result.source).toBe('shls');
    expect(result.chunks).toHaveLength(1);
    const v = result.chunks[0].variants[0];
    expect(v.fetch_url).toBe('test.lod0.bin');
    expect(v.byte_range).toEqual({ offset: 0, length: 1024 });
    expect(v.splat_count).toBe(100);
  });
});

// ---------- pickBestVariant ----------

test.describe('pickBestVariant', () => {
  test('returns highest-LOD variant', () => {
    const variants: ResolvedVariant[] = [
      { lod: 0, fetch_url: 'a', splat_count: 1 },
      { lod: 2, fetch_url: 'b', splat_count: 1 },
      { lod: 1, fetch_url: 'c', splat_count: 1 },
    ];
    expect(pickBestVariant(variants)?.lod).toBe(2);
  });

  test('returns undefined for empty array', () => {
    expect(pickBestVariant([])).toBeUndefined();
  });

  test('handles single variant', () => {
    const variants: ResolvedVariant[] = [{ lod: 1, fetch_url: 'a', splat_count: 1 }];
    expect(pickBestVariant(variants)?.lod).toBe(1);
  });
});

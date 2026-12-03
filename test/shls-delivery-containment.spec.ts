// The service worker answers every URL in a scene's delivery index and keeps the
// index across restarts, so the index must never reach outside the manifest's own
// folder. buildDeliveryIndex enforces that (shls/src/delivery/manifest.ts).

import { test, expect } from '@playwright/test';
import { buildDeliveryIndex } from '../src/delivery/manifest';
import type { DeliveryManifest } from '../src/delivery/types';

const MANIFEST_URL = 'https://assets.example.com/arena/town-sog/manifest.shls.json';

function manifest(uris: string[], encodingUri?: string): DeliveryManifest {
  return {
    packaging: { index_uri: uris[0] },
    cache: { pin_levels: [0] },
    resources: uris.map((uri, i) => ({
      uri, bytes: 10, sha256: `sha${i}`,
      ...(encodingUri && i === 0 ? { encodings: [{ encoding: 'gzip' as const, uri: encodingUri, bytes: 5, sha256: 'gz' }] } : {}),
    })),
    groups: [{ id: 0, level: 0, uris }],
  } as unknown as DeliveryManifest;
}

test('resources inside the manifest folder are indexed', () => {
  const idx = buildDeliveryIndex(manifest(['lod-meta.json', '0_0/means_l.webp', 'sub/dir/x.webp']), MANIFEST_URL);
  expect(idx.byUrl.has('https://assets.example.com/arena/town-sog/0_0/means_l.webp')).toBe(true);
  expect(idx.byUrl.size).toBe(3);
});

for (const uri of [
  '../other-sog/lod-meta.json',
  '/static/main.js',
  'https://evil.example/lod-meta.json',
  '//evil.example/x.webp',
]) {
  test(`a uri outside the folder is refused: ${uri}`, () => {
    expect(() => buildDeliveryIndex(manifest(['lod-meta.json', uri]), MANIFEST_URL)).toThrow(/outside its folder/);
  });
}

test('an encoding uri outside the folder is refused too', () => {
  expect(() => buildDeliveryIndex(manifest(['lod-meta.json'], '../../x.gz'), MANIFEST_URL)).toThrow(/outside its folder/);
});

test('a manifest that is not http(s) is refused', () => {
  expect(() => buildDeliveryIndex(manifest(['lod-meta.json']), 'data:application/json,{}')).toThrow(/http\(s\)/);
});

// SHLS 0.3 delivery manifest: validation and the lookups the service worker
// needs on every request. Spec: SPEC.md, section 17.
//
// Validation is deliberately narrower than the 0.2 validator: a delivery
// manifest makes no claims about geometry, only about URLs, sizes and hashes,
// and a wrong one of those is caught at the only place it matters, the hash
// check on write (sw.ts). What is checked here is the shape the lookups rely on.

import type { DeliveryGroup, DeliveryManifest, DeliveryResource } from './types';

const HEX64 = /^[0-9a-f]{64}$/;

export class DeliveryManifestError extends Error {
  constructor(public readonly path: string, message: string) {
    super(`${path}: ${message}`);
    this.name = 'DeliveryManifestError';
  }
}

function isObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

export function validateDeliveryManifest(raw: unknown): DeliveryManifest {
  if (!isObject(raw)) throw new DeliveryManifestError('$', 'not an object');
  if (raw.shls_version !== '0.3') {
    throw new DeliveryManifestError('$.shls_version', `expected "0.3", got ${JSON.stringify(raw.shls_version)}`);
  }
  if (raw.profile !== 'delivery') {
    throw new DeliveryManifestError('$.profile', `expected "delivery", got ${JSON.stringify(raw.profile)}`);
  }
  const pk = raw.packaging;
  if (!isObject(pk) || pk.type !== 'index' || typeof pk.index_uri !== 'string'
    || pk.index_format !== 'playcanvas-sog-octree' || typeof pk.lod_levels !== 'number') {
    throw new DeliveryManifestError('$.packaging', 'expected { type:"index", index_uri, index_format:"playcanvas-sog-octree", lod_levels }');
  }
  if (!Array.isArray(raw.resources) || raw.resources.length === 0) {
    throw new DeliveryManifestError('$.resources', 'expected a non-empty array');
  }
  const seen = new Set<string>();
  raw.resources.forEach((r: unknown, i: number) => {
    const p = `$.resources[${i}]`;
    if (!isObject(r)) throw new DeliveryManifestError(p, 'not an object');
    if (typeof r.uri !== 'string' || r.uri.length === 0) throw new DeliveryManifestError(`${p}.uri`, 'required string');
    if (seen.has(r.uri)) throw new DeliveryManifestError(`${p}.uri`, `duplicate "${r.uri}"`);
    seen.add(r.uri);
    if (typeof r.bytes !== 'number' || r.bytes < 0) throw new DeliveryManifestError(`${p}.bytes`, 'required non-negative number');
    if (typeof r.sha256 !== 'string' || !HEX64.test(r.sha256)) throw new DeliveryManifestError(`${p}.sha256`, 'required lowercase hex SHA-256');
    if (r.role !== 'index' && r.role !== 'payload') throw new DeliveryManifestError(`${p}.role`, 'expected "index" or "payload"');
  });
  if (!seen.has(pk.index_uri)) {
    throw new DeliveryManifestError('$.packaging.index_uri', `"${pk.index_uri}" is not listed in resources`);
  }
  if (!Array.isArray(raw.groups)) throw new DeliveryManifestError('$.groups', 'expected an array');
  const cache = raw.cache;
  if (!isObject(cache) || !Array.isArray(cache.pin_levels)) {
    throw new DeliveryManifestError('$.cache.pin_levels', 'expected an array of levels');
  }
  return raw as unknown as DeliveryManifest;
}

/** The lookups a request needs, built once per attached manifest. */
export interface DeliveryIndex {
  manifest: DeliveryManifest;
  /** Absolute URL of the manifest; every uri resolves against it. */
  base: string;
  byUrl: Map<string, DeliveryResource>;
  groupById: Map<number, DeliveryGroup>;
  /** Absolute URLs of every group, meta first. */
  groupUrls: Map<number, string[]>;
  /** sha256 of every resource the cache should never evict. */
  pinned: Set<string>;
  totalBytes: number;
}

export function buildDeliveryIndex(manifest: DeliveryManifest, manifestUrl: string): DeliveryIndex {
  // CONTAINMENT. The service worker answers every request whose URL is in this
  // index, and persists the index across restarts. A manifest that listed a URI
  // outside its own folder (another origin, `../`, or an absolute same-origin path
  // like the site's own scripts) would let whoever wrote it take over those
  // responses for good. Every URI must resolve inside the manifest's folder, on
  // its origin, over http(s). All 11,896 URIs in the 12 live delivery manifests
  // already do (checked 2026-12-03), so this refuses nothing real.
  const manifestAbs = new URL(manifestUrl);
  if (manifestAbs.protocol !== 'https:' && manifestAbs.protocol !== 'http:') {
    throw new Error(`delivery manifest must be http(s): ${manifestUrl}`);
  }
  const base = new URL('.', manifestAbs).href;
  const abs = (uri: string) => {
    const u = new URL(uri, base).href;
    if (!u.startsWith(base)) throw new Error(`delivery manifest uri outside its folder: ${uri}`);
    return u;
  };
  const byUrl = new Map<string, DeliveryResource>();
  let totalBytes = 0;
  for (const r of manifest.resources) {
    byUrl.set(abs(r.uri), r);
    for (const e of r.encodings ?? []) abs(e.uri);
    totalBytes += r.bytes;
  }
  const groupById = new Map<number, DeliveryGroup>();
  const groupUrls = new Map<number, string[]>();
  const pinLevels = new Set(manifest.cache.pin_levels);
  const pinned = new Set<string>();
  // The index is pinned too: without it nothing else in the scene is reachable.
  const indexRes = byUrl.get(abs(manifest.packaging.index_uri));
  if (indexRes) pinned.add(indexRes.sha256);
  for (const g of manifest.groups) {
    groupById.set(g.id, g);
    const urls = g.uris.map(abs);
    groupUrls.set(g.id, urls);
    if (pinLevels.has(g.level)) {
      for (const u of urls) {
        const r = byUrl.get(u);
        if (r) pinned.add(r.sha256);
      }
    }
  }
  return { manifest, base, byUrl, groupById, groupUrls, pinned, totalBytes };
}

/** Groups at a pinned level, coarse-first order for a cold boot. */
/**
 * The resource a request URL names, ignoring a cache-busting query.
 *
 * WHY THE QUERY HAS TO BE IGNORED. `byUrl` is keyed on the manifest's own
 * URIs, which carry no query. But the host application appends a content
 * hash to the index (`lod-meta.json?v=<hash>`, added 2026-10-04 so a re-bake
 * is visible), so an exact-href lookup MISSES the index — the one file in a
 * scene the worker parses itself, the one everything else is reachable
 * through, and the one the `.gz` encoding exists to make cheap. The miss is
 * silent: the fetch handler falls through to the network, so the index is
 * re-downloaded uncached on every visit and the SHLS cache quietly loses its
 * most valuable file. Payloads are unaffected, because the engine derives
 * their URLs relative to the index and relative resolution drops the query.
 *
 * Dropping the query costs nothing. Everything downstream of here is keyed on
 * `sha256`, which is a stricter version token than `?v=` ever was.
 *
 * The exact href is tried first, so a manifest whose uri genuinely carries a
 * query keeps matching on its own key.
 */
export function resourceForUrl(index: DeliveryIndex, url: string): DeliveryResource | undefined {
  const exact = index.byUrl.get(url);
  if (exact) return exact;
  const q = url.indexOf('?');
  const h = url.indexOf('#');
  const cut = q < 0 ? h : h < 0 ? q : Math.min(q, h);
  return cut < 0 ? undefined : index.byUrl.get(url.slice(0, cut));
}

export function pinnedGroups(index: DeliveryIndex): DeliveryGroup[] {
  const pin = new Set(index.manifest.cache.pin_levels);
  return index.manifest.groups.filter((g) => pin.has(g.level));
}

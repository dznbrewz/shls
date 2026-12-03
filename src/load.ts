// SHLS — unified loader.
//
// Wraps the SHLS-then-legacy try chain so callers (chunk-manager, scheduler,
// etc.) get one shape regardless of which manifest source actually existed.
// Resolves both files-mode and byterange-mode variants into a uniform
// `ResolvedVariant` (carrying `fetch_url` + optional `byte_range`), so the
// renderer never has to branch on `packaging.type`.

import { legacyToShls, validateShlsManifest } from './manifest';
import type { LegacySceneManifest } from './adapters/legacy';
import { isFilesVariant } from './types';
import type {
  ShlsAabb,
  ShlsByteRange,
  ShlsFilesVariant,
  ShlsImposterMeta,
  ShlsManifest,
  ShlsSidecar,
  ShlsSphere,
} from './types';

/**
 * Mode-erased variant. `byte_range` present ↔ byterange mode; the chunk-manager
 * picks fetch strategy off `byte_range === undefined`. `fetch_url` is the
 * absolute-relative-to-manifest URL: the per-variant `.compressed.ply` file in
 * files mode, the per-LOD aggregate blob in byterange mode.
 */
export interface ResolvedVariant {
  readonly lod: number;
  readonly fetch_url: string;
  readonly byte_range?: ShlsByteRange;
  readonly splat_count: number;
  readonly sha256?: string;
}

export interface UnifiedChunk {
  readonly id: string;
  readonly bounds_sphere: ShlsSphere;
  readonly aabb: ShlsAabb;
  readonly variants: readonly ResolvedVariant[];
  /** v0.2 — coarser ancestor chunk id; `null` for root-residency chunks.
   *  v0.1 manifests omit the field — surfaced here as `null` (root). */
  readonly parent_chunk_id: string | null;
  /**
   * Optional per-chunk imposter metadata (Phase 1a). Surfaced from
   * `ShlsChunk.imposter` for the chunk-manager to read in a future PR.
   * Absent → no imposter baked for this chunk.
   */
  readonly imposter?: ShlsImposterMeta;
}

export type ManifestSource = 'shls' | 'legacy';

export interface UnifiedManifest {
  readonly source: ManifestSource;
  readonly shls: ShlsManifest;
  readonly chunks: readonly UnifiedChunk[];
}

export interface LoadOptions {
  /** Custom fetcher for tests. Defaults to globalThis.fetch. */
  readonly fetcher?: (url: string) => Promise<Response>;
  /** Override the SHLS URL derivation. If returns null, SHLS path is skipped. */
  readonly deriveShlsUrl?: (legacyUrl: string) => string | null;
}

/**
 * Try SHLS-first (sibling `manifest.shls.json`) then fall back to the legacy
 * `manifest.json` + on-the-fly adapter. Returns a unified projection ready to
 * feed into chunk-manager-style iteration. Files and byterange modes are both
 * supported — the per-variant `fetch_url` + optional `byte_range` carry the
 * mode-specific info opaquely.
 *
 * Errors:
 *  - If the legacy fallback also fails to fetch, throws the underlying error
 *    (caller decides whether to swallow — chunk-manager swallows because the
 *    chunked path is opportunistic).
 */
export async function loadShlsOrLegacy(
  legacyUrl: string,
  opts: LoadOptions = {},
): Promise<UnifiedManifest> {
  const fetcher = opts.fetcher ?? globalThis.fetch.bind(globalThis);
  const deriveShlsUrl = opts.deriveShlsUrl ?? defaultDeriveShlsUrl;
  const shlsUrl = deriveShlsUrl(legacyUrl);

  if (shlsUrl) {
    const shls = await tryFetchShls(fetcher, shlsUrl);
    if (shls) {
      return shlsToUnified(shls, 'shls');
    }
  }

  // Fall back to legacy.
  const res = await fetcher(legacyUrl);
  if (!res.ok) {
    throw new Error(`SHLS load failed: legacy manifest ${legacyUrl} returned ${res.status}`);
  }
  const legacyJson = (await res.json()) as LegacySceneManifest;
  const adapted = legacyToShls(legacyJson, { generator: 'shls/loadShlsOrLegacy@0.1.0' });
  return shlsToUnified(adapted, 'legacy');
}

async function tryFetchShls(
  fetcher: (url: string) => Promise<Response>,
  shlsUrl: string,
): Promise<ShlsManifest | null> {
  let res: Response;
  try {
    res = await fetcher(shlsUrl);
  } catch {
    return null; // network error — fall back
  }
  if (!res.ok) {
    if (res.status === 404) return null; // SHLS not present — fall back
    // Non-404 errors (5xx, CORS) are surfaced so caller can log them; we
    // still fall back, but at least the dev console shows what happened.
    // eslint-disable-next-line no-console
    console.warn(`SHLS fetch ${shlsUrl} returned ${res.status}; falling back to legacy`);
    return null;
  }
  const json = (await res.json()) as unknown;
  return validateShlsManifest(json);
}

export function defaultDeriveShlsUrl(legacyUrl: string): string | null {
  // Sibling-of-legacy convention from spec §5.1.
  if (legacyUrl.endsWith('/manifest.json')) {
    return legacyUrl.replace(/\/manifest\.json$/, '/manifest.shls.json');
  }
  if (legacyUrl.endsWith('manifest.json')) {
    return legacyUrl.replace(/manifest\.json$/, 'manifest.shls.json');
  }
  return null;
}

function shlsToUnified(m: ShlsManifest, source: ManifestSource): UnifiedManifest {
  // Build lod → blob URI lookup once (byterange mode).
  const blobUriByLod = new Map<number, string>();
  if (m.packaging.type === 'byterange') {
    for (const b of m.packaging.blobs) {
      if (b.uri) blobUriByLod.set(b.lod, b.uri);
    }
  }

  const chunks: UnifiedChunk[] = m.chunks.map((c) => {
    const variants = c.variants.map<ResolvedVariant>((v) => {
      if (isFilesVariant(v)) {
        return {
          lod: v.lod,
          fetch_url: v.uri,
          splat_count: v.splat_count,
          sha256: v.sha256,
        };
      }
      const blob_uri = blobUriByLod.get(v.lod);
      if (!blob_uri) {
        throw new Error(
          `SHLS chunk "${c.id}" lod ${v.lod}: byterange variant has no matching packaging.blobs entry`,
        );
      }
      return {
        lod: v.lod,
        fetch_url: blob_uri,
        byte_range: v.byte_range,
        splat_count: v.splat_count,
        sha256: v.sha256,
      };
    });
    return {
      id: c.id,
      bounds_sphere: c.bounds_sphere,
      aabb: c.aabb,
      variants,
      parent_chunk_id: c.parent_chunk_id ?? null,
      imposter: c.imposter,
    };
  });
  return { source, shls: m, chunks };
}

/**
 * Pick the highest-LOD variant available. Matches chunk-manager's existing
 * preference (LOD 2 > LOD 1 > LOD 0); explicit so the policy is in one place.
 */
export function pickBestVariant(
  variants: readonly ResolvedVariant[],
): ResolvedVariant | undefined {
  if (variants.length === 0) return undefined;
  return [...variants].sort((a, b) => b.lod - a.lod)[0];
}

/** Re-export commonly needed types so callers can `import { ... } from 'shls/src/load'`. */
export type { ShlsAabb, ShlsFilesVariant, ShlsManifest, ShlsSidecar, ShlsSphere };

// SHLS — Splat HTTP Live Streaming, v0.1.
// Manifest validator + legacy adapter.
// Spec: SPEC.md §5–§12.

import {
  SHLS_MAJOR_SUPPORTED,
  SHLS_SUPPORTED_VERSIONS,
  SHLS_VERSION,
  SHLS_VERSION_V0_1,
  SHLS_VERSION_V0_2,
  type ShlsAabb,
  type ShlsAsset,
  type ShlsBlob,
  type ShlsByteRange,
  type ShlsByterangeVariant,
  type ShlsChunk,
  type ShlsFilesVariant,
  type ShlsImposterBakePose,
  type ShlsImposterMeta,
  type ShlsLodEntry,
  type ShlsManifest,
  type ShlsManifestConfig,
  type ShlsPackaging,
  type ShlsPackagingType,
  type ShlsRefine,
  type ShlsSidecar,
  type ShlsSphere,
  type ShlsVariant,
  type Vec3,
} from './types';
import { ShlsValidationError, ShlsVersionError } from './errors';
import type { LegacySceneManifest } from './adapters/legacy';

// Per spec §5.5 + §9 + §16: refine-mode acceptance is version-gated.
//   v0.1 — REPLACE only (ADD is reserved).
//   v0.2 — REPLACE or ADD (ADD introduced for hierarchical chunk overlays).
// Anything outside these sets is rejected with a message that names the
// caller's manifest version so encoder errors are self-locating.
const ALLOWED_REFINE_MODES_V01: readonly ShlsRefine[] = ['REPLACE'];
const ALLOWED_REFINE_MODES_V02: readonly ShlsRefine[] = ['REPLACE', 'ADD'];

function allowedRefineModesFor(shlsVersion: string): readonly ShlsRefine[] {
  if (shlsVersion === SHLS_VERSION_V0_1) return ALLOWED_REFINE_MODES_V01;
  // v0.2 and forward-compat (v0.MINOR>2) inherit the v0.2 set until a future
  // minor explicitly broadens it. The major guard in assertVersionSupported()
  // already gates incompatible drift.
  void SHLS_VERSION_V0_2;
  return ALLOWED_REFINE_MODES_V02;
}

const KNOWN_PACKAGING_TYPES: readonly ShlsPackagingType[] = ['byterange', 'files'];

/**
 * Optional callback for validator diagnostics. v0.2 validator warns on v0.1
 * manifests (missing view-aware streaming fields) by calling `onWarn` if
 * supplied, otherwise emitting to `console.warn`. Tests can pass a no-op or
 * an array-push to assert warnings.
 */
export interface ShlsValidateOptions {
  readonly onWarn?: (message: string) => void;
}

// ---------- public API ----------

export function validateShlsManifest(
  raw: unknown,
  opts: ShlsValidateOptions = {},
): ShlsManifest {
  const root = requireObject(raw, '$');

  const version = requireString(root, 'shls_version', '$.shls_version');
  assertVersionSupported(version);

  // v0.2 deprecation warning: a v0.1 manifest is still accepted (additive
  // change), but the encoder is missing the view-aware streaming fields the
  // newer scheduler wants. Surface this so authors notice.
  if (version === SHLS_VERSION_V0_1) {
    emitWarn(
      opts,
      `SHLS v0.1 manifest accepted; consider regenerating at v0.2 to populate ` +
        `parent_chunk_id + per-variant geometric_error + mean_opacity ` +
        `(view-aware streaming inputs).`,
    );
  }

  const scene_id = requireString(root, 'scene_id', '$.scene_id');
  if (!scene_id) throw new ShlsValidationError('$.scene_id', 'must be non-empty');

  const bounds = requireAabb(root.bounds, '$.bounds');

  const octree_depth = requireNumber(root, 'octree_depth', '$.octree_depth');
  if (!Number.isInteger(octree_depth) || octree_depth < 0) {
    throw new ShlsValidationError(
      '$.octree_depth',
      'must be non-negative integer',
      octree_depth,
    );
  }

  const asset = validateAsset(root.asset, '$.asset');
  const lod_ladder = validateLodLadder(root.lod_ladder, '$.lod_ladder', version);
  const packaging = validatePackaging(root.packaging, '$.packaging');
  const chunks = validateChunks(root.chunks, '$.chunks', lod_ladder, packaging.type);
  assertPackagingMatchesLadder(packaging, lod_ladder);
  assertByterangeBlobsHaveUri(packaging);
  assertParentChunkIdsResolve(chunks);

  const sidecar =
    root.sidecar !== undefined ? validateSidecar(root.sidecar, '$.sidecar') : undefined;
  const extensions =
    root.extensions !== undefined
      ? requireObject(root.extensions, '$.extensions')
      : undefined;
  const config =
    root.config !== undefined ? validateManifestConfig(root.config, '$.config') : undefined;

  const generated_at = optionalString(root, 'generated_at');
  const generator = optionalString(root, 'generator');

  return {
    shls_version: version,
    scene_id,
    generated_at,
    generator,
    bounds,
    octree_depth,
    asset,
    lod_ladder,
    packaging,
    chunks,
    sidecar,
    extensions,
    config,
  };
}

/**
 * v0.2 — scheduler-tuning config block. All fields optional; unknown
 * extra keys are preserved as-is so future additions don't require a
 * schema bump. Shape rules:
 *   - max_fetch_distance_by_lod: object mapping LOD id (string-encoded
 *     non-negative integer) → metres > 0.
 *   - max_fetch_distance_default: metres > 0 (or Infinity to disable).
 */
function validateManifestConfig(
  raw: unknown,
  path: string,
): ShlsManifestConfig {
  const obj = requireObject(raw, path);
  const out: { -readonly [K in keyof ShlsManifestConfig]: ShlsManifestConfig[K] } = {};
  if (Object.prototype.hasOwnProperty.call(obj, 'max_fetch_distance_by_lod')) {
    const v = obj.max_fetch_distance_by_lod;
    const mapObj = requireObject(v, `${path}.max_fetch_distance_by_lod`);
    const map: Record<string, number> = {};
    for (const [k, val] of Object.entries(mapObj)) {
      if (!/^\d+$/.test(k)) {
        throw new ShlsValidationError(
          `${path}.max_fetch_distance_by_lod`,
          `keys must be non-negative integer strings (got "${k}")`,
          k,
        );
      }
      if (typeof val !== 'number' || !Number.isFinite(val) || val <= 0) {
        throw new ShlsValidationError(
          `${path}.max_fetch_distance_by_lod.${k}`,
          'must be finite metres > 0',
          val,
        );
      }
      map[k] = val;
    }
    out.max_fetch_distance_by_lod = map;
  }
  if (Object.prototype.hasOwnProperty.call(obj, 'max_fetch_distance_default')) {
    const v = obj.max_fetch_distance_default;
    if (typeof v !== 'number' || Number.isNaN(v) || v <= 0) {
      throw new ShlsValidationError(
        `${path}.max_fetch_distance_default`,
        'must be number > 0 (Infinity permitted to disable)',
        v,
      );
    }
    out.max_fetch_distance_default = v;
  }
  // Predictive-prefetch knobs (all optional, all additive). Each is
  // validated independently so a manifest can opt in to just a subset.
  if (Object.prototype.hasOwnProperty.call(obj, 'prefetch_lead_seconds')) {
    const v = obj.prefetch_lead_seconds;
    if (typeof v !== 'number' || !Number.isFinite(v) || v < 0) {
      throw new ShlsValidationError(
        `${path}.prefetch_lead_seconds`,
        'must be finite number >= 0 (0 disables prefetch)',
        v,
      );
    }
    out.prefetch_lead_seconds = v;
  }
  if (Object.prototype.hasOwnProperty.call(obj, 'prefetch_priority_multiplier')) {
    const v = obj.prefetch_priority_multiplier;
    if (typeof v !== 'number' || !Number.isFinite(v) || v < 0) {
      throw new ShlsValidationError(
        `${path}.prefetch_priority_multiplier`,
        'must be finite number >= 0',
        v,
      );
    }
    out.prefetch_priority_multiplier = v;
  }
  if (Object.prototype.hasOwnProperty.call(obj, 'prefetch_max_extra_distance')) {
    const v = obj.prefetch_max_extra_distance;
    if (typeof v !== 'number' || !Number.isFinite(v) || v < 0) {
      throw new ShlsValidationError(
        `${path}.prefetch_max_extra_distance`,
        'must be finite number >= 0 (metres)',
        v,
      );
    }
    out.prefetch_max_extra_distance = v;
  }
  return out;
}

export interface LegacyToShlsOptions {
  readonly generator?: string;
  readonly codec?: string;
  readonly sh_degree?: number;
  readonly lod_ladder?: readonly ShlsLodEntry[];
}

/** Maps spec §12 — legacy SceneManifest → SHLS v0.1, packaging.type "files". */
export function legacyToShls(
  legacy: LegacySceneManifest,
  opts: LegacyToShlsOptions = {},
): ShlsManifest {
  if (legacy.version !== 1) {
    throw new ShlsValidationError(
      'legacy.version',
      `legacyToShls expects version 1, got ${legacy.version}`,
    );
  }

  const lod_ladder = opts.lod_ladder ?? DEFAULT_LEGACY_LADDER;
  const generator = opts.generator ?? 'shls/legacyToShls@0.1.0';
  const codec = opts.codec ?? 'compressed.ply';
  const sh_degree = opts.sh_degree ?? 0;

  const chunks: ShlsChunk[] = legacy.chunks.map((c) => {
    // v0.2 + per-LOD-depth (slice-octree.mjs --depth-per-lod) — a chunk
    // can legitimately omit LODs that live on a different depth's chunks
    // (e.g. with --depth-per-lod=2,2,3 the depth-2 chunks omit LOD2 and
    // the depth-3 chunks omit LOD0/LOD1). Spec §5.7 explicitly permits
    // this: "A chunk MAY omit higher LODs … the renderer falls back to
    // the next lower LOD." Skip missing entries instead of throwing —
    // pack.mjs and the chunk-manager already tolerate absent variants.
    // The downstream validator still requires `variants.length >= 1`,
    // which is enforced below.
    const variants: ShlsFilesVariant[] = [];
    for (const lod of lod_ladder) {
      const v = c.variants[String(lod.id)];
      if (!v) continue;
      variants.push({
        lod: lod.id,
        uri: v.url,
        bytes: v.bytes,
        splat_count: v.splat_count,
      });
    }
    if (variants.length === 0) {
      throw new ShlsValidationError(
        `legacy.chunks[${c.chunk_id}].variants`,
        'chunk has no variants — at least one LOD is required (spec §5.7)',
      );
    }
    return {
      id: c.chunk_id,
      // v0.2 — legacy manifests have no parent linkage. The uniform octree
      // layout means every chunk is a root leaf, so mark them all root-
      // resident. The slicer can produce richer parent links when emitting
      // a multi-depth tree directly.
      parent_chunk_id: null,
      bounds_sphere: {
        center: copyVec3(c.bounds.center),
        radius: c.bounds.radius,
      },
      aabb: {
        min: copyVec3(c.aabb.min),
        max: copyVec3(c.aabb.max),
      },
      variants,
    };
  });

  // In files mode, packaging.blobs[*] is metadata only — bytes is the sum of
  // per-variant sizes for that LOD; uri is omitted because each variant has its
  // own URI on the chunk side.
  const blobs: ShlsBlob[] = lod_ladder.map((lod) => {
    const totalBytes = chunks.reduce((acc, c) => {
      const v = c.variants.find((x) => x.lod === lod.id);
      if (!v || !('bytes' in v) || v.bytes === undefined) return acc;
      return acc + v.bytes;
    }, 0);
    return { lod: lod.id, bytes: totalBytes };
  });

  return {
    shls_version: SHLS_VERSION,
    scene_id: legacy.scene_id,
    generated_at: new Date().toISOString(),
    generator,
    bounds: {
      min: copyVec3(legacy.bounds.min),
      max: copyVec3(legacy.bounds.max),
    },
    octree_depth: legacy.octree_depth,
    asset: { codec, sh_degree, renderer_hint: 'playcanvas-gsplat' },
    lod_ladder,
    packaging: { type: 'files', blobs },
    chunks,
    sidecar: {
      mesh_proxy: legacy.mesh_proxy_url,
      cubemap: legacy.cubemap_url,
    },
  };
}

export const DEFAULT_LEGACY_LADDER: readonly ShlsLodEntry[] = [
  { id: 0, geometric_error_m: 0.40, screen_space_error_px: 64, refine: 'REPLACE', decimation_factor: 4 },
  { id: 1, geometric_error_m: 0.20, screen_space_error_px: 32, refine: 'REPLACE', decimation_factor: 2 },
  { id: 2, geometric_error_m: 0.10, screen_space_error_px: 16, refine: 'REPLACE', decimation_factor: 1 },
];

// ---------- internal validators ----------

function assertVersionSupported(version: string): void {
  const match = /^(\d+)\.(\d+)$/.exec(version);
  if (!match) {
    throw new ShlsValidationError('$.shls_version', 'must be "MAJOR.MINOR"', version);
  }
  if (match[1] !== SHLS_MAJOR_SUPPORTED) {
    throw new ShlsVersionError(version, SHLS_MAJOR_SUPPORTED);
  }
  // Minor-level acceptance: v0.2 decoder accepts 0.1 and 0.2 explicitly; future
  // 0.MINOR>2 manifests pass through (forward-compat, ignore unknown fields)
  // because the major guard above is what gates incompatible drift.
  void SHLS_SUPPORTED_VERSIONS;
}

function validateAsset(raw: unknown, path: string): ShlsAsset {
  const obj = requireObject(raw, path);
  const codec = requireString(obj, 'codec', `${path}.codec`);
  if (!codec) throw new ShlsValidationError(`${path}.codec`, 'must be non-empty');
  const sh_degree = requireNumber(obj, 'sh_degree', `${path}.sh_degree`);
  if (!Number.isInteger(sh_degree) || sh_degree < 0 || sh_degree > 4) {
    throw new ShlsValidationError(`${path}.sh_degree`, 'must be integer 0..4', sh_degree);
  }
  const renderer_hint = optionalString(obj, 'renderer_hint');
  return { codec, sh_degree, renderer_hint };
}

function validateLodLadder(
  raw: unknown,
  path: string,
  shlsVersion: string,
): readonly ShlsLodEntry[] {
  if (!Array.isArray(raw) || raw.length === 0) {
    throw new ShlsValidationError(path, 'must be non-empty array');
  }
  const allowedRefineModes = allowedRefineModesFor(shlsVersion);
  const entries: ShlsLodEntry[] = [];
  let prev_id = -Infinity;
  raw.forEach((entry, i) => {
    const epath = `${path}[${i}]`;
    const obj = requireObject(entry, epath);
    const id = requireNumber(obj, 'id', `${epath}.id`);
    if (!Number.isInteger(id) || id < 0) {
      throw new ShlsValidationError(`${epath}.id`, 'must be non-negative integer', id);
    }
    if (id <= prev_id) {
      throw new ShlsValidationError(
        `${epath}.id`,
        `must be strictly greater than previous (${prev_id})`,
        id,
      );
    }
    prev_id = id;
    const geometric_error_m = requireNumber(obj, 'geometric_error_m', `${epath}.geometric_error_m`);
    if (geometric_error_m < 0) {
      throw new ShlsValidationError(
        `${epath}.geometric_error_m`,
        'must be >= 0',
        geometric_error_m,
      );
    }
    const screen_space_error_px = requireNumber(
      obj,
      'screen_space_error_px',
      `${epath}.screen_space_error_px`,
    );
    if (screen_space_error_px <= 0) {
      throw new ShlsValidationError(
        `${epath}.screen_space_error_px`,
        'must be > 0',
        screen_space_error_px,
      );
    }
    const refine_raw = requireString(obj, 'refine', `${epath}.refine`);
    if (!allowedRefineModes.includes(refine_raw as ShlsRefine)) {
      // Tailor the message: v0.1 manifests get a "use v0.2" hint when they
      // try ADD; everything else gets the closed-set list for the version.
      const isAddOnV01 =
        shlsVersion === SHLS_VERSION_V0_1 && refine_raw === 'ADD';
      const message = isAddOnV01
        ? `v0.1 only supports REPLACE; "ADD" requires shls_version >= 0.2 (got "${refine_raw}")`
        : `shls_version ${shlsVersion} supports refine ∈ {${allowedRefineModes.join(', ')}} (got "${refine_raw}")`;
      throw new ShlsValidationError(
        `${epath}.refine`,
        message,
        refine_raw,
      );
    }
    const decimation_factor = requireNumber(
      obj,
      'decimation_factor',
      `${epath}.decimation_factor`,
    );
    if (decimation_factor <= 0) {
      throw new ShlsValidationError(
        `${epath}.decimation_factor`,
        'must be > 0',
        decimation_factor,
      );
    }
    entries.push({
      id,
      geometric_error_m,
      screen_space_error_px,
      refine: refine_raw as ShlsRefine,
      decimation_factor,
    });
  });
  return entries;
}

function validatePackaging(raw: unknown, path: string): ShlsPackaging {
  const obj = requireObject(raw, path);
  const type_raw = requireString(obj, 'type', `${path}.type`);
  if (!(KNOWN_PACKAGING_TYPES as readonly string[]).includes(type_raw)) {
    throw new ShlsValidationError(
      `${path}.type`,
      `must be one of ${KNOWN_PACKAGING_TYPES.join('|')}`,
      type_raw,
    );
  }
  if (!Array.isArray(obj.blobs) || obj.blobs.length === 0) {
    throw new ShlsValidationError(`${path}.blobs`, 'must be non-empty array');
  }
  const blobs: ShlsBlob[] = obj.blobs.map((b, i) => {
    const bpath = `${path}.blobs[${i}]`;
    const bobj = requireObject(b, bpath);
    const lod = requireNumber(bobj, 'lod', `${bpath}.lod`);
    if (!Number.isInteger(lod) || lod < 0) {
      throw new ShlsValidationError(`${bpath}.lod`, 'must be non-negative integer', lod);
    }
    const uri = optionalString(bobj, 'uri');
    const bytes = requireNumber(bobj, 'bytes', `${bpath}.bytes`);
    if (!Number.isInteger(bytes) || bytes < 0) {
      throw new ShlsValidationError(`${bpath}.bytes`, 'must be non-negative integer', bytes);
    }
    const sha256 = optionalString(bobj, 'sha256');
    const etag = optionalString(bobj, 'etag');
    return { lod, uri, bytes, sha256, etag };
  });
  return { type: type_raw as ShlsPackagingType, blobs };
}

function validateChunks(
  raw: unknown,
  path: string,
  ladder: readonly ShlsLodEntry[],
  packaging_type: ShlsPackagingType,
): readonly ShlsChunk[] {
  if (!Array.isArray(raw) || raw.length === 0) {
    throw new ShlsValidationError(path, 'must be non-empty array');
  }
  const known_lods = new Set(ladder.map((e) => e.id));
  const seen_chunk_ids = new Set<string>();
  return raw.map((c, i) => {
    const cpath = `${path}[${i}]`;
    const obj = requireObject(c, cpath);
    const id = requireString(obj, 'id', `${cpath}.id`);
    if (!id) throw new ShlsValidationError(`${cpath}.id`, 'must be non-empty');
    if (seen_chunk_ids.has(id)) {
      throw new ShlsValidationError(`${cpath}.id`, `duplicate chunk id "${id}"`);
    }
    seen_chunk_ids.add(id);
    const bounds_sphere = requireSphere(obj.bounds_sphere, `${cpath}.bounds_sphere`);
    const aabb = requireAabb(obj.aabb, `${cpath}.aabb`);
    if (!Array.isArray(obj.variants) || obj.variants.length === 0) {
      throw new ShlsValidationError(`${cpath}.variants`, 'must be non-empty array');
    }
    const seen_variant_lods = new Set<number>();
    const variants = obj.variants.map((v, vi) =>
      validateVariant(v, `${cpath}.variants[${vi}]`, known_lods, seen_variant_lods, packaging_type),
    );
    assertGeometricErrorMonotonic(variants, `${cpath}.variants`);

    // v0.2 — parent_chunk_id is OPTIONAL. May be null (root-resident) or a
    // string referencing another chunk in this manifest. Cross-chunk
    // reference resolution is deferred to assertParentChunkIdsResolve()
    // because we need the full chunk set first. Here we just shape-check.
    let parent_chunk_id: string | null | undefined;
    if (Object.prototype.hasOwnProperty.call(obj, 'parent_chunk_id')) {
      const v = obj.parent_chunk_id;
      if (v === null) {
        parent_chunk_id = null;
      } else if (typeof v === 'string') {
        if (v.length === 0) {
          throw new ShlsValidationError(
            `${cpath}.parent_chunk_id`,
            'must be non-empty string or null',
            v,
          );
        }
        if (v === id) {
          throw new ShlsValidationError(
            `${cpath}.parent_chunk_id`,
            'must not equal own id',
            v,
          );
        }
        parent_chunk_id = v;
      } else {
        throw new ShlsValidationError(
          `${cpath}.parent_chunk_id`,
          'must be string | null',
          v,
        );
      }
    }
    // Imposter (Phase 1a, optional). Pass-through validator: if present,
    // shape-check the URL string and bake-pose tuple. Absent → chunk has no
    // baked imposter, which is the default for the entire v0.2 corpus today.
    let imposter: ShlsImposterMeta | undefined;
    if (Object.prototype.hasOwnProperty.call(obj, 'imposter') && obj.imposter !== undefined) {
      imposter = validateImposterMeta(obj.imposter, `${cpath}.imposter`);
    }

    return { id, parent_chunk_id, bounds_sphere, aabb, variants, imposter };
  });
}

function validateImposterMeta(raw: unknown, path: string): ShlsImposterMeta {
  const obj = requireObject(raw, path);
  const url = requireString(obj, 'url', `${path}.url`);
  if (!url) throw new ShlsValidationError(`${path}.url`, 'must be non-empty');
  const bake_pose = validateImposterBakePose(obj.bake_pose, `${path}.bake_pose`);
  return { url, bake_pose };
}

function validateImposterBakePose(raw: unknown, path: string): ShlsImposterBakePose {
  const obj = requireObject(raw, path);
  const camPos = requireVec3(obj.camPos, `${path}.camPos`);
  const camForward = requireVec3(obj.camForward, `${path}.camForward`);
  const orthoSize = requireNumber(obj, 'orthoSize', `${path}.orthoSize`);
  if (orthoSize <= 0) {
    throw new ShlsValidationError(`${path}.orthoSize`, 'must be > 0', orthoSize);
  }
  const aabb = requireAabb(obj.aabb, `${path}.aabb`);
  return { camPos, camForward, orthoSize, aabb };
}

function validateVariant(
  raw: unknown,
  path: string,
  known_lods: ReadonlySet<number>,
  seen: Set<number>,
  packaging_type: ShlsPackagingType,
): ShlsVariant {
  const obj = requireObject(raw, path);
  const lod = requireNumber(obj, 'lod', `${path}.lod`);
  if (!known_lods.has(lod)) {
    throw new ShlsValidationError(`${path}.lod`, `lod ${lod} not in lod_ladder`, lod);
  }
  if (seen.has(lod)) {
    throw new ShlsValidationError(`${path}.lod`, `duplicate variant for lod ${lod}`, lod);
  }
  seen.add(lod);
  const splat_count = requireNumber(obj, 'splat_count', `${path}.splat_count`);
  if (!Number.isInteger(splat_count) || splat_count <= 0) {
    throw new ShlsValidationError(
      `${path}.splat_count`,
      'must be positive integer',
      splat_count,
    );
  }
  const sha256 = optionalString(obj, 'sha256');

  // v0.2 — geometric_error MUST be > 0 if present. Per-variant overrides the
  // ladder-rung default; the chunk-level monotonicity check happens after we
  // have all variants for a chunk (see assertGeometricErrorMonotonic).
  let geometric_error: number | undefined;
  if (Object.prototype.hasOwnProperty.call(obj, 'geometric_error')) {
    const v = obj.geometric_error;
    if (typeof v !== 'number' || !Number.isFinite(v) || v <= 0) {
      throw new ShlsValidationError(
        `${path}.geometric_error`,
        'if present, must be finite > 0',
        v,
      );
    }
    geometric_error = v;
  }

  // v0.2 — mean_opacity MUST be in [0, 1] if present.
  let mean_opacity: number | undefined;
  if (Object.prototype.hasOwnProperty.call(obj, 'mean_opacity')) {
    const v = obj.mean_opacity;
    if (typeof v !== 'number' || !Number.isFinite(v) || v < 0 || v > 1) {
      throw new ShlsValidationError(
        `${path}.mean_opacity`,
        'if present, must be finite in [0, 1]',
        v,
      );
    }
    mean_opacity = v;
  }

  if (packaging_type === 'files') {
    const uri = requireString(obj, 'uri', `${path}.uri`);
    if (!uri) throw new ShlsValidationError(`${path}.uri`, 'must be non-empty');
    const bytes = requireNumber(obj, 'bytes', `${path}.bytes`);
    if (!Number.isInteger(bytes) || bytes <= 0) {
      throw new ShlsValidationError(`${path}.bytes`, 'must be positive integer', bytes);
    }
    if ('byte_range' in obj && obj.byte_range !== undefined) {
      throw new ShlsValidationError(
        `${path}.byte_range`,
        'must be absent in files mode (use uri+bytes)',
      );
    }
    const out: ShlsFilesVariant = {
      lod,
      uri,
      bytes,
      splat_count,
      sha256,
      geometric_error,
      mean_opacity,
    };
    return out;
  }

  // byterange mode
  if ('uri' in obj && obj.uri !== undefined) {
    throw new ShlsValidationError(
      `${path}.uri`,
      'must be absent in byterange mode (use byte_range)',
    );
  }
  const byte_range = requireByteRange(obj.byte_range, `${path}.byte_range`);
  const out: ShlsByterangeVariant = {
    lod,
    byte_range,
    splat_count,
    sha256,
    geometric_error,
    mean_opacity,
  };
  return out;
}

/**
 * v0.2 — within a chunk, `geometric_error` MUST be strictly decreasing in LOD
 * order (higher LOD → smaller error). Skips the check if any variant omits
 * the field (mixed-presence is valid — v0.1 holdovers fall back to the
 * ladder-rung default per spec §5.7).
 */
function assertGeometricErrorMonotonic(
  variants: readonly ShlsVariant[],
  path: string,
): void {
  const haveError = variants.every((v) => typeof v.geometric_error === 'number');
  if (!haveError) return;
  const sorted = [...variants].sort((a, b) => a.lod - b.lod);
  for (let i = 1; i < sorted.length; i++) {
    const prev = sorted[i - 1].geometric_error as number;
    const curr = sorted[i].geometric_error as number;
    if (!(curr < prev)) {
      throw new ShlsValidationError(
        `${path}[lod=${sorted[i].lod}].geometric_error`,
        `must be strictly less than lower-LOD sibling (prev=${prev}, curr=${curr})`,
        curr,
      );
    }
  }
}

/**
 * v0.2 — every non-null `parent_chunk_id` MUST reference some other chunk in
 * the manifest. Self-reference is already rejected at parse time. The chain
 * MUST terminate at `null` (no cycles), enforced by following parent links
 * from each chunk and asserting we reach `null` in ≤ chunks.length hops.
 */
function assertParentChunkIdsResolve(chunks: readonly ShlsChunk[]): void {
  const byId = new Map<string, ShlsChunk>();
  for (const c of chunks) byId.set(c.id, c);

  for (const c of chunks) {
    if (c.parent_chunk_id === undefined || c.parent_chunk_id === null) continue;
    if (!byId.has(c.parent_chunk_id)) {
      throw new ShlsValidationError(
        `$.chunks[${c.id}].parent_chunk_id`,
        `references unknown chunk "${c.parent_chunk_id}"`,
        c.parent_chunk_id,
      );
    }
  }

  // Cycle detection: walk from each chunk, bounded by chunk count.
  for (const start of chunks) {
    let cur: ShlsChunk | undefined = start;
    for (let hops = 0; hops <= chunks.length; hops++) {
      if (!cur) break;
      const parent = cur.parent_chunk_id;
      if (parent === undefined || parent === null) {
        cur = undefined;
        break;
      }
      cur = byId.get(parent);
    }
    if (cur) {
      throw new ShlsValidationError(
        `$.chunks[${start.id}].parent_chunk_id`,
        'parent chain does not terminate at null (cycle detected)',
      );
    }
  }
}

function emitWarn(opts: ShlsValidateOptions, message: string): void {
  if (opts.onWarn) {
    opts.onWarn(message);
    return;
  }
  // Default sink: dev console. Tests should always pass `onWarn` to avoid
  // polluting Playwright output.
  // eslint-disable-next-line no-console
  console.warn(`[shls] ${message}`);
}

function assertPackagingMatchesLadder(
  packaging: ShlsPackaging,
  ladder: readonly ShlsLodEntry[],
): void {
  const ladder_lods = new Set(ladder.map((e) => e.id));
  const seen_blob_lods = new Set<number>();
  packaging.blobs.forEach((b, i) => {
    if (!ladder_lods.has(b.lod)) {
      throw new ShlsValidationError(
        `$.packaging.blobs[${i}].lod`,
        `lod ${b.lod} not in lod_ladder`,
        b.lod,
      );
    }
    if (seen_blob_lods.has(b.lod)) {
      throw new ShlsValidationError(
        `$.packaging.blobs[${i}].lod`,
        `duplicate blob entry for lod ${b.lod}`,
        b.lod,
      );
    }
    seen_blob_lods.add(b.lod);
  });
}

function assertByterangeBlobsHaveUri(packaging: ShlsPackaging): void {
  if (packaging.type !== 'byterange') return;
  packaging.blobs.forEach((b, i) => {
    if (!b.uri) {
      throw new ShlsValidationError(
        `$.packaging.blobs[${i}].uri`,
        'must be present in byterange mode',
      );
    }
  });
}

function validateSidecar(raw: unknown, path: string): ShlsSidecar {
  const obj = requireObject(raw, path);
  const result: Record<string, string | undefined> = {};
  for (const [k, v] of Object.entries(obj)) {
    if (v === undefined) continue;
    if (typeof v !== 'string') {
      throw new ShlsValidationError(`${path}.${k}`, 'must be string', v);
    }
    result[k] = v;
  }
  return result;
}

// ---------- generic helpers ----------

function requireObject(value: unknown, path: string): Record<string, unknown> {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    throw new ShlsValidationError(path, 'must be an object', value);
  }
  return value as Record<string, unknown>;
}

function requireString(obj: Record<string, unknown>, key: string, path: string): string {
  const v = obj[key];
  if (typeof v !== 'string') {
    throw new ShlsValidationError(path, `must be string, got ${describeType(v)}`, v);
  }
  return v;
}

function optionalString(obj: Record<string, unknown>, key: string): string | undefined {
  const v = obj[key];
  if (v === undefined || v === null) return undefined;
  if (typeof v !== 'string') {
    throw new ShlsValidationError(`$.${key}`, `if present, must be string`, v);
  }
  return v;
}

function requireNumber(obj: Record<string, unknown>, key: string, path: string): number {
  const v = obj[key];
  if (typeof v !== 'number' || !Number.isFinite(v)) {
    throw new ShlsValidationError(
      path,
      `must be finite number, got ${describeType(v)}`,
      v,
    );
  }
  return v;
}

function requireVec3(value: unknown, path: string): Vec3 {
  if (
    !Array.isArray(value) ||
    value.length !== 3 ||
    !value.every((n) => typeof n === 'number' && Number.isFinite(n))
  ) {
    throw new ShlsValidationError(path, 'must be [x, y, z] of finite numbers', value);
  }
  return [value[0], value[1], value[2]] as const;
}

function requireAabb(value: unknown, path: string): ShlsAabb {
  const obj = requireObject(value, path);
  return {
    min: requireVec3(obj.min, `${path}.min`),
    max: requireVec3(obj.max, `${path}.max`),
  };
}

function requireSphere(value: unknown, path: string): ShlsSphere {
  const obj = requireObject(value, path);
  const center = requireVec3(obj.center, `${path}.center`);
  const radius = requireNumber(obj, 'radius', `${path}.radius`);
  if (radius <= 0) {
    throw new ShlsValidationError(`${path}.radius`, 'must be > 0', radius);
  }
  return { center, radius };
}

function requireByteRange(value: unknown, path: string): ShlsByteRange {
  const obj = requireObject(value, path);
  const offset = requireNumber(obj, 'offset', `${path}.offset`);
  const length = requireNumber(obj, 'length', `${path}.length`);
  if (!Number.isInteger(offset) || offset < 0) {
    throw new ShlsValidationError(`${path}.offset`, 'must be non-negative integer', offset);
  }
  if (!Number.isInteger(length) || length <= 0) {
    throw new ShlsValidationError(`${path}.length`, 'must be positive integer', length);
  }
  return { offset, length };
}

function copyVec3(v: readonly [number, number, number]): Vec3 {
  return [v[0], v[1], v[2]] as const;
}

function describeType(v: unknown): string {
  if (v === null) return 'null';
  if (Array.isArray(v)) return 'array';
  return typeof v;
}

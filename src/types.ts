// SHLS — Splat HTTP Live Streaming, v0.2 types.
// Spec: SPEC.md §5 Manifest format.
//
// v0.2 changes vs v0.1 (all additive, optional):
//   - chunks[*].parent_chunk_id?: string | null  → coarser-ancestor link
//   - chunks[*].variants[*].geometric_error?: number  → per-variant SSE input (m)
//   - chunks[*].variants[*].mean_opacity?: number     → avg per-splat alpha [0,1]
// Root residency is derived: `parent_chunk_id === null` (or omitted). No flag.

/** Current emit version. Validator accepts both 0.1 and 0.2 (warns on 0.1). */
export const SHLS_VERSION = '0.2' as const;
export const SHLS_VERSION_V0_1 = '0.1' as const;
export const SHLS_VERSION_V0_2 = '0.2' as const;
export const SHLS_MAJOR_SUPPORTED = '0' as const;
export const SHLS_SUPPORTED_VERSIONS: readonly string[] = [
  SHLS_VERSION_V0_1,
  SHLS_VERSION_V0_2,
];

export type Vec3 = readonly [number, number, number];

export interface ShlsAabb {
  readonly min: Vec3;
  readonly max: Vec3;
}

export interface ShlsSphere {
  readonly center: Vec3;
  readonly radius: number;
}

/** Closed set in v0.1; vendor codecs MUST use reverse-DNS form (e.g., "com.example.x"). */
export type ShlsCodec = 'compressed.ply' | 'sog' | 'spz' | (string & {});

/**
 * Registered codec literals — the ones SHLS v0.1+ knows by name. Vendor
 * codecs (reverse-DNS form) are valid manifest values but are NOT in this
 * set; decode-side dispatch uses this list to route bytes to a known
 * decoder branch and throws a clear `UnknownCodec` error for everything
 * else. Keep this in sync with spec §5.4 and the `decode-worker.ts`
 * dispatch table.
 */
export const KNOWN_SHLS_CODECS = ['compressed.ply', 'sog', 'spz'] as const;
export type KnownShlsCodec = (typeof KNOWN_SHLS_CODECS)[number];

/** Type-guard for registered (decoder-routable) codec strings. */
export function isKnownShlsCodec(codec: string): codec is KnownShlsCodec {
  return (KNOWN_SHLS_CODECS as readonly string[]).includes(codec);
}

export interface ShlsAsset {
  readonly codec: ShlsCodec;
  readonly renderer_hint?: string;
  /** Spherical harmonics degree, 0..4. SuperSplat `.compressed.ply` is always 0. */
  readonly sh_degree: number;
}

/** REPLACE = each LOD standalone. ADD = each LOD layers on previous (v0.2+). */
export type ShlsRefine = 'REPLACE' | 'ADD';

export interface ShlsLodEntry {
  readonly id: number;
  /** World-space max deviation in metres at this LOD vs LOD = ∞. */
  readonly geometric_error_m: number;
  /** Pixel cutoff at which this LOD is "good enough." */
  readonly screen_space_error_px: number;
  readonly refine: ShlsRefine;
  /** Ratio of this LOD's splat count to max-LOD splat count. Informational. */
  readonly decimation_factor: number;
}

export interface ShlsByteRange {
  readonly offset: number;
  readonly length: number;
}

/**
 * Variant shape is a discriminated union over packaging mode:
 *  - files mode    → ShlsFilesVariant     (each variant is its own file)
 *  - byterange mode → ShlsByterangeVariant (chunks share one blob per LOD)
 *
 * The validator enforces shape matches `packaging.type`.
 */
export interface ShlsFilesVariant {
  readonly lod: number;
  readonly uri: string;
  readonly bytes: number;
  readonly splat_count: number;
  readonly sha256?: string;
  /**
   * v0.2 — world-space max deviation in metres at this (chunk, lod) if
   * rendered instead of LOD=∞. Cesium-style SSE input. Reference proxy when
   * the encoder lacks a tighter estimate: `leaf_edge_m × (1 / 2^lod)`. MUST
   * be strictly decreasing across a chunk's variants (higher LOD → smaller
   * error). Absent → fall back to `lod_ladder[lod].geometric_error_m`.
   */
  readonly geometric_error?: number;
  /**
   * v0.2 — mean per-splat alpha (or activated-sigmoid alpha) across this
   * variant's payload, in [0, 1]. Scheduler uses it as a bandwidth-vs-mass
   * weight: nearly-transparent variants get deprioritised. Absent → renderer
   * treats as 1.0 (worst case, full priority).
   */
  readonly mean_opacity?: number;
}

export interface ShlsByterangeVariant {
  readonly lod: number;
  readonly byte_range: ShlsByteRange;
  readonly splat_count: number;
  readonly sha256?: string;
  /** v0.2 — see ShlsFilesVariant.geometric_error. */
  readonly geometric_error?: number;
  /** v0.2 — see ShlsFilesVariant.mean_opacity. */
  readonly mean_opacity?: number;
}

export type ShlsVariant = ShlsFilesVariant | ShlsByterangeVariant;

export function isFilesVariant(v: ShlsVariant): v is ShlsFilesVariant {
  return 'uri' in v && typeof (v as ShlsFilesVariant).uri === 'string';
}

export function isByterangeVariant(v: ShlsVariant): v is ShlsByterangeVariant {
  return 'byte_range' in v && (v as ShlsByterangeVariant).byte_range !== undefined;
}

/**
 * Imposter-tier metadata (Phase 1a — manifest plumbing only). Describes a
 * single baked WebP impostor for a chunk and the orthographic bake pose the
 * renderer needs to reconstruct a screen-aligned billboard at the correct
 * world scale. Pure schema in this slice: chunk-manager + render integration
 * land in a follow-up PR.
 */
export interface ShlsImposterBakePose {
  readonly camPos: Vec3;
  readonly camForward: Vec3;
  /** Metres — half-width of the orthographic frustum used at bake time. */
  readonly orthoSize: number;
  /** The chunk AABB the bake captured (snapshot for drift detection). */
  readonly aabb: ShlsAabb;
}

export interface ShlsImposterMeta {
  /** Relative URL to the baked WebP (relative to manifest dir or imposters-sidecar dir). */
  readonly url: string;
  readonly bake_pose: ShlsImposterBakePose;
}

export interface ShlsChunk {
  readonly id: string;
  /**
   * v0.2 — id of the coarser ancestor chunk (parent leaf at octree depth-1),
   * or `null` for root-residency chunks. When omitted (v0.1 manifests), the
   * decoder MAY treat as `null`. Root residency is derived: a chunk is
   * root-resident iff `parent_chunk_id === null` (no separate flag exists).
   * If present and not `null`, the value MUST reference another `chunk.id`
   * in this manifest.
   */
  readonly parent_chunk_id?: string | null;
  readonly bounds_sphere: ShlsSphere;
  readonly aabb: ShlsAabb;
  readonly variants: readonly ShlsVariant[];
  /**
   * Optional — per-chunk imposter metadata. When present, a future render
   * integration may swap the chunk for a screen-aligned WebP billboard at
   * far distances. Absent → no imposter baked for this chunk.
   */
  readonly imposter?: ShlsImposterMeta;
}

/**
 * In byterange mode, `uri` MUST be present (the per-LOD blob URL).
 * In files mode, `uri` MAY be absent; if present, it's an informational
 * representative URL (e.g., the first variant). Total `bytes` in files mode
 * is the sum of per-variant sizes; in byterange mode it's the blob size.
 */
export interface ShlsBlob {
  readonly lod: number;
  readonly uri?: string;
  readonly bytes: number;
  readonly sha256?: string;
  readonly etag?: string;
}

export type ShlsPackagingType = 'byterange' | 'files';

export interface ShlsPackaging {
  readonly type: ShlsPackagingType;
  readonly blobs: readonly ShlsBlob[];
}

export interface ShlsSidecar {
  readonly mesh_proxy?: string;
  readonly collision?: string;
  readonly cubemap?: string;
  readonly npcs?: string;
  readonly events?: string;
  /**
   * Optional — relative URL to an `imposters.json` sidecar mapping
   * `chunkId → ShlsImposterMeta`. Loaded by `loadImposterSidecar()` when
   * present; absent → arena has no per-chunk imposters baked yet.
   */
  readonly imposters?: string;
  readonly [key: string]: string | undefined;
}

/**
 * v0.2 — optional per-manifest scheduler tuning. The fields here are
 * hints the scheduler may read at factory time to override its
 * defaults; absent → scheduler defaults apply (effectively unlimited
 * horizon, no per-LOD distance cap).
 *
 * `max_fetch_distance_by_lod` maps LOD id (as string key) to a metres
 * cutoff: chunks whose surface-distance from the camera exceeds this
 * value at the candidate target LOD are dropped before they enter the
 * priority queue (so they never compete for the 6-slot concurrency
 * cap). `max_fetch_distance_default` is the fallback used when a LOD
 * isn't in the per-LOD map.
 *
 * Both fields are OPTIONAL and additive — a v0.1/v0.2 manifest with
 * no `config` block sees no behaviour change.
 *
 * `prefetch_lead_seconds`, `prefetch_priority_multiplier`, and
 * `prefetch_max_extra_distance` are the predictive-prefetch knobs.
 * Default `prefetch_lead_seconds: 0` DISABLES the prefetch pass
 * entirely (back-compat — existing arenas opt in by overriding).
 */
export interface ShlsManifestConfig {
  readonly max_fetch_distance_by_lod?: Readonly<Record<string, number>>;
  readonly max_fetch_distance_default?: number;
  /** Seconds-ahead virtual-camera lead for the predictive-prefetch pass. 0 = disabled. */
  readonly prefetch_lead_seconds?: number;
  /** Multiplier on prefetch SSE so prefetch never outranks real fetches. */
  readonly prefetch_priority_multiplier?: number;
  /** Extra distance budget (metres) the prefetch pass walks past the per-LOD horizon. */
  readonly prefetch_max_extra_distance?: number;
}

export interface ShlsManifest {
  readonly shls_version: string;
  readonly scene_id: string;
  readonly generated_at?: string;
  readonly generator?: string;
  readonly bounds: ShlsAabb;
  readonly octree_depth: number;
  readonly asset: ShlsAsset;
  readonly lod_ladder: readonly ShlsLodEntry[];
  readonly packaging: ShlsPackaging;
  readonly chunks: readonly ShlsChunk[];
  readonly sidecar?: ShlsSidecar;
  readonly extensions?: Readonly<Record<string, unknown>>;
  /** v0.2 — optional scheduler tuning hints (max-fetch-distance horizons). */
  readonly config?: ShlsManifestConfig;
}

// SHLS 0.3 delivery profile: types shared by the manifest adapter, the service
// worker and the page client. Spec: SPEC.md, section 17.
//
// The delivery profile does not describe splats. It describes the URLs a
// renderer's own index will ask for (PlayCanvas's lod-meta.json today), with a
// content hash, a size and a spatial group for each, so a transport can cache
// by content, pin what a first frame needs, and fetch ahead of the camera
// without the renderer knowing it is there.

export interface DeliveryResource {
  /** Relative to the manifest's own URL. */
  uri: string;
  bytes: number;
  /** Lowercase hex SHA-256 of the body. The warm-cache key. */
  sha256: string;
  /** 'index' is the renderer's own index file; 'payload' is everything it
   *  loads through that index. */
  role: 'index' | 'payload';
  /** Octree file id (index into lod-meta.json's `filenames`) for a payload. */
  group?: number;
  /**
   * Pre-encoded copies of the same bytes, for a client that can inflate them
   * itself (DecompressionStream). `sha256` here is of the ENCODED body; the
   * inflated result must still match the resource's own `sha256`.
   */
  encodings?: Array<{ encoding: 'gzip'; uri: string; bytes: number; sha256: string }>;
}

export interface DeliveryGroup {
  id: number;
  /** The file's own meta URI, e.g. '0_0/meta.json'. */
  uri: string;
  /** The COARSEST LOD level the octree references this file at (a merged
   *  bundle can point two levels at one file). 0 is the FINEST in the
   *  PlayCanvas octree format; -1 means the tree never references it. */
  level: number;
  /** Every level the file is referenced at, ascending. */
  levels?: number[];
  /** The bundle's far-field environment layer, loaded whole at boot. */
  environment?: boolean;
  splats: number;
  bytes: number;
  /** Every URI in this group, meta first. */
  uris: string[];
}

export interface DeliveryManifest {
  shls_version: '0.3';
  profile: 'delivery';
  scene_id: string;
  asset: { codec: string; renderer_hint?: string; sh_degree?: number };
  packaging: {
    type: 'index';
    index_uri: string;
    index_format: 'playcanvas-sog-octree';
    lod_levels: number;
  };
  resources: DeliveryResource[];
  groups: DeliveryGroup[];
  cache: { pin_levels: number[] };
}

/**
 * What the renderer does with a camera pose, so the predictor can ask the same
 * question the engine will. Values are read off the live gsplat component and
 * app.scene.gsplat by the page; they are not SHLS policy.
 */
export interface RendererLodParams {
  lodBaseDistance: number;
  lodMultiplier: number;
  lodBehindPenalty: number;
  splatBudget: number;
  /** Vertical field of view, degrees. */
  fovYDeg: number;
  aspect: number;
  /** Column-major 4x4 world -> octree-local transform (the inverse of the
   *  gsplat entity's world matrix). */
  worldToLocal: number[];
  /** Uniform world scale of the entity. */
  scale: number;
}

export interface CameraHint {
  pos: [number, number, number];
  fwd: [number, number, number];
  /** World units per second. */
  vel: [number, number, number];
}

// ---- page <-> service worker messages ----

export type ToSw =
  | { type: 'attach'; manifestUrl: string; params: RendererLodParams }
  | { type: 'hint'; manifestUrl: string; hint: CameraHint }
  /** The renderer's LOD settings changed (a budget move, a preset). */
  | { type: 'params'; manifestUrl: string; params: RendererLodParams }
  /** Stop intercepting every scene, now and after restarts. Cached bytes are
   *  kept: they are content-verified, and a later attach reuses them. */
  | { type: 'detach' }
  | { type: 'status'; manifestUrl: string }
  | { type: 'stats' }
  | { type: 'reset-stats' };

export interface SceneStatus {
  manifestUrl: string;
  /** Bytes of this scene that are in the warm tier right now. */
  warmBytes: number;
  totalBytes: number;
  /** Every pinned (coarsest-level) resource is warm: a revisit can paint the
   *  whole place without the network. */
  pinnedComplete: boolean;
  pinnedBytes: number;
}

export interface DeliveryStats {
  /** Requests answered from the warm tier. */
  warmHits: number;
  warmBytes: number;
  /** Requests that went to the network because the renderer asked. */
  demandFetches: number;
  demandBytes: number;
  /** Requests the renderer made while a prefetch of the same bytes was
   *  already in flight: they joined it instead of fetching twice. */
  joinedPrefetch: number;
  prefetches: number;
  prefetchBytes: number;
  /** Prefetched bytes the renderer later asked for (the useful part). */
  prefetchUsedBytes: number;
  /** Bodies whose hash did not match the manifest: served, never cached. */
  hashMismatches: number;
  evictedBytes: number;
  /** Requests that failed on the network and had nothing warm to fall back to. */
  failures: number;
}

export type FromSw =
  | { type: 'attached'; manifestUrl: string; ok: boolean; error?: string }
  | { type: 'status'; status: SceneStatus | null }
  | { type: 'stats'; stats: DeliveryStats };

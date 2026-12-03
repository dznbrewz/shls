// Snapshot of a pre-SHLS host SceneManifest shape (version 1), kept as a worked
// example of writing a migration adapter. See SPEC.md §12.
// Kept local so shls/ has no runtime dependency on lib/. If the legacy upstream
// shape ever changes, update this snapshot to match.

export type LegacyVec3 = readonly [number, number, number];

export interface LegacySceneManifest {
  readonly version: 1;
  readonly scene_id: string;
  readonly bounds: { readonly min: LegacyVec3; readonly max: LegacyVec3 };
  readonly octree_depth: number;
  readonly chunks: readonly LegacyChunkEntry[];
  readonly mesh_proxy_url: string;
  readonly cubemap_url: string;
}

export interface LegacyChunkEntry {
  readonly chunk_id: string;
  readonly bounds: { readonly center: LegacyVec3; readonly radius: number };
  readonly aabb: { readonly min: LegacyVec3; readonly max: LegacyVec3 };
  readonly variants: {
    readonly [lod: string]: {
      readonly url: string;
      readonly bytes: number;
      readonly splat_count: number;
    };
  };
}

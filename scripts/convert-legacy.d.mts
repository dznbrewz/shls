// TypeScript declarations for shls/scripts/convert-legacy.mjs.
//
// Only the pure helper is declared. main() does file I/O and isn't a
// public API. Used by tests/visual/shls-manifest.spec.ts to exercise
// the conditional-sidecar emission.

export interface ConvertOpts {
  codec: string;
  sh_degree: number;
  /** Directory containing the legacy manifest. Used to probe for
   *  sidecar candidate files (mesh-proxy.glb / cubemap.hdr) when
   *  deciding whether to emit the SHLS sidecar block. Pass `null` /
   *  omit to skip the probe entirely (sidecar will always be absent
   *  from the output). */
  chunkedDir?: string | null;
}

export function convert(legacy: unknown, opts: ConvertOpts): {
  shls_version: string;
  scene_id: string;
  generated_at: string;
  generator: string;
  bounds: { min: [number, number, number]; max: [number, number, number] };
  octree_depth: number;
  asset: { codec: string; renderer_hint: string; sh_degree: number };
  lod_ladder: ReadonlyArray<{
    id: number;
    geometric_error_m: number;
    screen_space_error_px: number;
    refine: string;
    decimation_factor: number;
  }>;
  packaging: { type: 'files'; blobs: Array<{ lod: number; bytes: number }> };
  chunks: ReadonlyArray<unknown>;
  sidecar?: { mesh_proxy?: string; cubemap?: string };
};

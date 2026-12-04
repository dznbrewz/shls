# Splat-HLS Spec v0.2 (SHLS)

**Status:** Draft
**Date:** 2026-05-20
**Editors:** the SHLS authors
**Companion docs:** `README.md` (reference implementation)
**Working name:** SHLS — Splat HTTP Live Streaming. Tentative; may be renamed if/when a standards body (Khronos, MPEG GSC) drafts an equivalent.

**Version note (0.2):** Adds view-aware streaming metadata. Variants gain optional `geometric_error` (m) and `mean_opacity` ([0,1]); chunks gain optional `parent_chunk_id` (string | null). v0.1 manifests remain valid — validators MUST accept them, MAY warn.

---

## 1. Overview

SHLS is a transport-layer spec for delivering 3D Gaussian splat scenes over HTTP / CDN to browser renderers. It's the splat analog of HLS for video: a JSON manifest describes a scene as a set of spatial chunks at multiple LODs; each chunk is addressable as a byte-range into a single CDN-cached blob per LOD; a view-driven scheduler picks which chunks to fetch when.

SHLS is **payload-agnostic** — it carries SuperSplat `.compressed.ply`, SOG, or SPZ blobs unchanged. The wins are in the transport: fewer HTTP requests, better CDN cache hit rate, view-driven prefetch, OPFS warm-cache addressable by content hash, no per-chunk loader handshake.

v0.1 targets an octree-sliced chunk pipeline and ships **REPLACE-mode LODs only** (each LOD a standalone replacement for the previous). Progressive ADD-mode (PCGS-style refinement layers) is reserved for v0.2.

---

## 2. Goals + non-goals

### Goals (v0.1)

- Single-blob byte-range packaging per LOD (HLS `EXT-X-BYTERANGE` semantics).
- One JSON manifest per scene describing chunks, bounds, LOD ladder, byte-range index.
- View-driven scheduler API (camera pose + velocity → chunk request priority).
- OPFS warm-cache addressable by per-variant SHA-256.
- Forward-compatible with PCGS-style progressive layers (v0.2).
- Forward-compatible with the eventual `KHR_gaussian_splatting` + 3D Tiles 1.1 standardisation (so we can migrate without re-encoding).
- Drop-in on top of an existing fetch / decode / persist worker topology.

### Non-goals (v0.1)

- Dynamic / animated splats (4D streams — see HPC, arxiv 2602.00671).
- Loss resilience / FEC (HTTP/TCP only; WebTransport+Raptor reserved for later).
- Live encoding (offline pipeline only).
- Multi-codec mixed manifests (one codec per manifest; serve alternates via separate manifests).
- Authentication / DRM.
- Audio / NPC / sidecar asset streaming (referenced from the manifest, not specified).

---

## 3. Terminology

- **Scene** — a single splat capture (e.g., one street, one room, one aerial pass).
- **Chunk** — a spatial partition of a scene. Identified by `chunk_id` string (suggested convention: `<x>_<y>_<z>` octree leaf coords).
- **LOD** — Level Of Detail. Integer `0` (lowest) .. `N`. v0.1 ships ladder of 3 (`0, 1, 2`).
- **Variant** — a specific `(chunk, lod)` pair. The decodable unit. **Variant shape is a discriminated union over packaging mode:** in files mode each variant carries `{lod, uri, bytes, splat_count, sha256?}`; in byterange mode each variant carries `{lod, byte_range, splat_count, sha256?}`. The validator enforces shape matches `packaging.type`.
- **Blob** — one binary file carrying all variants at one LOD. Addressable by HTTP Range requests.
- **Manifest** — the JSON file describing a scene's structure, packaging, and chunks.
- **Init segment** — header data that must be present before any variant can be decoded. v0.1: optional (REPLACE mode needs none). v0.2: required for ADD-mode codecs (PCGS MLP weights, anchor coords, quantiser tables).
- **Media segment** — a variant's bytes.
- **Refine** — `"REPLACE"` (new LOD swaps out previous; standalone) or `"ADD"` (new LOD layers on top of previous; cumulative). v0.1: REPLACE only.
- **Geometric error (`geometric_error_m`)** — max screen-space deviation in world metres if this LOD is rendered instead of `LOD = ∞`. 3D Tiles 1.1 convention.
- **Screen-space error (SSE) threshold** — pixel cutoff at which a given LOD is "good enough." Renderer picks the smallest LOD whose projected geometric error ≤ its declared SSE threshold.

---

## 4. Architecture

```
                        ┌─────────────────────┐
                        │   Scene manifest    │  ← single .shls.json
                        │   (JSON, ~10–50 KB) │
                        └──────────┬──────────┘
                                   │
              ┌────────────────────┼────────────────────┐
              ▼                    ▼                    ▼
       ┌────────────┐       ┌────────────┐       ┌────────────┐
       │ lod0.bin   │       │ lod1.bin   │       │ lod2.bin   │   ← one CDN-cached
       │ (~3 MB)    │       │ (~6 MB)    │       │ (~12 MB)   │     blob per LOD
       └────────────┘       └────────────┘       └────────────┘
              ▲                    ▲                    ▲
              │             HTTP Range:                 │
              │             { offset, length }          │
              └─────────────────── ↑ ──────────────────┘
                                   │
                            ┌──────┴──────┐
                            │  Scheduler  │  ← view-driven priority queue
                            │  (camera +  │     (per-frame, §7)
                            │   velocity) │
                            └──────┬──────┘
                                   │
                            ┌──────┴──────┐
                            │  Streaming  │  ← host application
                            │  workers    │     (fetch + decode + persist + OPFS)
                            └─────────────┘
```

The manifest is fetched once at scene load. The N LOD blobs are progressively populated in OPFS as chunks are requested. Per frame: scheduler scores active+candidate chunks against current camera state, dispatches fetch requests via the existing `StreamingHost.request()`.

---

## 5. Manifest format

### 5.1 File extension + MIME

- Canonical filename: `<scene_id>.shls.json` (e.g., `room.shls.json`). Best when many manifests share one directory / CDN prefix.
- Sibling-of-legacy filename: `manifest.shls.json` next to an existing `manifest.json`. This convention lets decoders derive the SHLS URL from the legacy URL via the substitution `manifest.json` → `manifest.shls.json` without knowing `scene_id` ahead of time. The reference `convert-legacy` CLI defaults to this name.
- MIME: `application/vnd.shls+json` (proposed; falls back to `application/json` until registered).

### 5.2 Top-level structure

```json
{
  "shls_version": "0.2",
  "scene_id": "room",
  "generated_at": "2026-05-19T12:34:56Z",
  "generator": "shls-pack@0.1.0",
  "bounds": { ... },
  "octree_depth": 2,
  "asset": { ... },
  "lod_ladder": [ ... ],
  "packaging": { ... },
  "chunks": [ ... ],
  "sidecar": { ... },
  "extensions": {}
}
```

All fields required except `sidecar` and `extensions`.

### 5.3 `bounds`

Axis-aligned bounding box for the whole scene. Used for spawn-spot fallback, fog parameters, manifest validation.

```json
"bounds": {
  "min": [-12.3, -3.8, -10.5],
  "max": [11.7, 4.2, 12.1]
}
```

### 5.4 `asset`

Identifies the payload codec and target renderer. SHLS is payload-agnostic — encoder + decoder must agree on the codec via this field.

```json
"asset": {
  "codec": "compressed.ply",
  "renderer_hint": "playcanvas-gsplat",
  "sh_degree": 0
}
```

- **`codec`** — registered values: `compressed.ply` (SuperSplat), `sog` (PlayCanvas Spatially Ordered Gaussians), `spz` (Niantic SPZ v4). Vendor codecs MUST use reverse-DNS form (e.g., `com.example.custom`).
- **`renderer_hint`** — informational. Engines that don't recognise the renderer MAY still attempt decode if they recognise the codec.
- **`sh_degree`** — `0`–`4`. Determines per-Gaussian payload size; needed for buffer pre-allocation.

#### 5.4.1 Codec dispatch contract (decoder side)

Decoders MUST route variant bytes to a codec branch via a single dispatch
function. The reference implementation lives at
the client's codec-dispatch module; the registry of routable codecs is
`KNOWN_SHLS_CODECS` in `shls/src/types.ts`. The dispatch contract is:

1. If `asset.codec` ∈ `KNOWN_SHLS_CODECS`, route to the matching branch.
2. If a known codec has no wired decoder in this build, throw
   `CodecNotImplemented` with the missing package name. The decoder MUST
   surface this to the host (the reference client posts a `decode_error` envelope on the
   main port).
3. Otherwise throw `UnknownCodec`. Vendor reverse-DNS codecs reach this
   branch unless the decoder explicitly opts them into the registry.

The wire format is **decoupled from the renderer**: a `compressed.ply`
codec returns raw bytes (the main thread feeds them to a renderer-native
loader); SOG and SPZ return per-attribute `ArrayBuffer`s plus a
`splat_count`. The `DispatchResult` shape (see codec-dispatch.ts) is
stable across codecs.

Decoders MAY also sniff the first 4 bytes for codec magic — useful when
the per-chunk transport contract (e.g., a `RawChunk` envelope) cannot carry
the manifest's `asset.codec` field. Magic bytes for the v0.1 registered
codecs:

| Codec            | Magic prefix     | Notes |
|------------------|------------------|-------|
| `compressed.ply` | `70 6c 79 0a`/`0d` (`"ply\n"`/`"ply\r"`) | SuperSplat compressed PLY still begins with a PLY header line. |
| `sog`            | `53 4f 47 53` (`"SOGS"`) | Tentative; verify against the official `@playcanvas/sog` container header once installed. |
| `spz`            | `4e 47 53 50` (`"NGSP"`) | Niantic SPZ v3+ header magic. |

A decoder that sniffs on absence-of-hint MUST still match `asset.codec`
against the sniff result and reject mismatches (manifest claims `sog`,
bytes start with `NGSP` → reject the variant, do not silently route to
SPZ). The reference decoder enforces this by throwing `CodecMismatch`
from `dispatchByCodec` when sniffed magic disagrees with the declared
codec; the worker forwards it on the main port as a `decode_error`
envelope alongside `CodecNotImplemented` / `UnknownCodec`. Today's
reference implementation defaults to `compressed.ply` when no magic
matches; future revisions MAY require the sniff to succeed.

#### 5.4.2 Pending codec branches (SOG, SPZ)

As of `0.2`, the reference decoder ships SCAFFOLDING ONLY for `sog` and
`spz`:

- `decodeSog(bytes)` throws `CodecNotImplemented('sog', '@playcanvas/sog')`.
- `decodeSpz(bytes)` throws `CodecNotImplemented('spz', '@niantic/spz')`.

The branches are present so the dispatch shape is reviewable and so the
work to wire each decoder is a single-file lift (drop the package import
at the top of the codec-dispatch module and replace the throw
with the decode call). The renderer-side path (PlayCanvas integration
for SOG, custom GSplat instance for SPZ) is out of scope for v0.2; the
spec defines only the wire format and the dispatch boundary.

Encoders MAY emit manifests with `asset.codec: "sog"` or `"spz"` today,
but conforming decoders will reject the resulting variants with a
visible `decode_error` until the codec libraries are installed. CI gates
on this behaviour via `tests/visual/shls-codec-dispatch.spec.ts`.

### 5.5 `lod_ladder`

Ordered array, lowest LOD first. v0.1 ships exactly 3 entries; v0.2 will allow `1..N`.

```json
"lod_ladder": [
  {
    "id": 0,
    "geometric_error_m": 0.40,
    "screen_space_error_px": 64,
    "refine": "REPLACE",
    "decimation_factor": 4
  },
  {
    "id": 1,
    "geometric_error_m": 0.20,
    "screen_space_error_px": 32,
    "refine": "REPLACE",
    "decimation_factor": 2
  },
  {
    "id": 2,
    "geometric_error_m": 0.10,
    "screen_space_error_px": 16,
    "refine": "REPLACE",
    "decimation_factor": 1
  }
]
```

- **`id`** — referenced by `chunks[*].variants[*].lod`. Strictly increasing within the array.
- **`geometric_error_m`** — world-space precision in metres; smaller = higher quality. Drives projected SSE.
- **`screen_space_error_px`** — pixel cutoff at which this LOD is "good enough." Renderer picks the smallest LOD `k` such that `projected_error(k) ≤ lod_ladder[k].screen_space_error_px`.
- **`refine`** — v0.1: MUST be `"REPLACE"`. v0.2: `"ADD"` permitted for progressive ladders.
- **`decimation_factor`** — informational; ratio of LOD splat count to the max-LOD splat count. Helps the scheduler weight bandwidth cost.

### 5.6 `packaging`

How chunk bytes are laid out on disk / CDN.

```json
"packaging": {
  "type": "byterange",
  "blobs": [
    { "lod": 0, "uri": "room.lod0.bin", "bytes": 3145728,  "sha256": "abc...", "etag": "\"a1b2c3\"" },
    { "lod": 1, "uri": "room.lod1.bin", "bytes": 6291456,  "sha256": "def...", "etag": "\"d4e5f6\"" },
    { "lod": 2, "uri": "room.lod2.bin", "bytes": 12582912, "sha256": "ghi...", "etag": "\"g7h8i9\"" }
  ]
}
```

- **`type`** — v0.1 accepts `"byterange"` (one blob per LOD; chunks addressed by `{offset, length}`) or `"files"` (one file per variant; legacy many-files layout). Encoders SHOULD emit `"byterange"`. Decoders MUST support both.
- **`blobs[].uri`** — relative to manifest URL. **REQUIRED in byterange mode** (each blob is the per-LOD aggregate file). **OPTIONAL in files mode** (each variant carries its own URI on the chunk side; `blobs[].uri`, if present, is informational, e.g., a representative variant URL).
- **`bytes`** — in byterange mode: total blob size, lets the decoder do a `Content-Length` sanity check. In files mode: sum of per-variant bytes for that LOD; informational only.
- **`sha256`** — content hash of the whole blob. OPTIONAL but recommended for cache invalidation. Per-variant `sha256` on chunks is the more granular cache key.
- **`etag`** — informational, lets the renderer surface "cached" vs "fresh" in dev UI.

### 5.7 `chunks`

Array of all chunks in the scene. Order is encoder-defined; Morton-order recommended for spatial locality in the array itself (helps decoder iteration cache).

**Variant shape is a discriminated union over `packaging.type`** — files mode and byterange mode have different per-variant fields. The validator rejects mixed cases (a files-mode variant carrying `byte_range`, or vice versa).

**Byterange mode example** — variants carry `byte_range` into the per-LOD blob:

```json
"chunks": [
  {
    "id": "0_0_1",
    "parent_chunk_id": null,
    "bounds_sphere": { "center": [-8.2, 0.0, -2.1], "radius": 5.4 },
    "aabb": { "min": [-12.3, -3.8, -7.5], "max": [-4.1, 3.8, 3.3] },
    "variants": [
      { "lod": 0, "byte_range": { "offset": 0,      "length": 65536  }, "splat_count": 12345, "geometric_error": 1.50, "mean_opacity": 0.83, "sha256": "111..." },
      { "lod": 1, "byte_range": { "offset": 65536,  "length": 131072 }, "splat_count": 24690, "geometric_error": 0.75, "mean_opacity": 0.85, "sha256": "222..." },
      { "lod": 2, "byte_range": { "offset": 196608, "length": 262144 }, "splat_count": 49380, "geometric_error": 0.38, "mean_opacity": 0.86, "sha256": "333..." }
    ]
  }
]
```

**Files mode example** — variants carry their own `uri` + `bytes`; one file per variant:

```json
"chunks": [
  {
    "id": "0_0_1",
    "parent_chunk_id": null,
    "bounds_sphere": { "center": [-8.2, 0.0, -2.1], "radius": 5.4 },
    "aabb": { "min": [-12.3, -3.8, -7.5], "max": [-4.1, 3.8, 3.3] },
    "variants": [
      { "lod": 0, "uri": "room_0_0_1_lod0.compressed.ply", "bytes": 1206425, "splat_count": 74496,  "geometric_error": 1.50, "mean_opacity": 0.83 },
      { "lod": 1, "uri": "room_0_0_1_lod1.compressed.ply", "bytes": 2412330, "splat_count": 148992, "geometric_error": 0.75, "mean_opacity": 0.85 },
      { "lod": 2, "uri": "room_0_0_1_lod2.compressed.ply", "bytes": 4824139, "splat_count": 297984, "geometric_error": 0.38, "mean_opacity": 0.86 }
    ]
  }
]
```

- **`id`** — opaque string, unique within the manifest. Suggested convention: `<x>_<y>_<z>` octree-leaf coordinates.
- **`parent_chunk_id`** *(v0.2, OPTIONAL — added)* — coarser ancestor chunk id (parent leaf at octree depth-1), or `null` for root-residency chunks. Drives root-residency derivation (`parent_chunk_id === null`) and the two-state fallback chain (renderer can show a coarser ancestor while a finer chunk streams in). v0.1 manifests omit this field entirely; v0.2 decoders MAY treat absence as `null`. If present, the value MUST either be `null` or reference some other `chunk.id` in the same manifest.
- **`bounds_sphere`** — conservative bounding sphere. Used for cheap distance-based LOD selection (one `distance` call).
- **`aabb`** — tight axis-aligned bounding box. Used for frustum cull.
- **`variants[*]`** — one entry per LOD this chunk participates in. A chunk MAY omit higher LODs (e.g., backfill from a finer LOD failed at encode time); the renderer falls back to the next lower LOD.
- **`variants[*].byte_range`** — *byterange mode only.* `{offset, length}` into the blob declared by `packaging.blobs[lod=i].uri`. Translated to HTTP `Range: bytes=<offset>-<offset+length-1>`.
- **`variants[*].uri`** + **`variants[*].bytes`** — *files mode only.* `uri` is relative to the manifest URL; `bytes` is the file's `Content-Length`. The variant is fetched as a plain GET (no Range header needed). In files mode, `packaging.blobs[lod=i].uri` MAY be absent — the variant URI is authoritative.
- **`variants[*].geometric_error`** *(v0.2, OPTIONAL — added)* — world-space max deviation in metres at this `(chunk, lod)` if rendered instead of `LOD = ∞`. Per-variant counterpart to `lod_ladder[*].geometric_error_m`; lets the scheduler feed Cesium-style screen-space-error (SSE) decisions per chunk rather than per ladder rung. Reference proxy when the encoder has no better estimate: `leaf_edge_m × (1 / 2^lod)`. MUST be strictly decreasing within a chunk's variants (higher LOD → smaller error). Absent → fall back to `lod_ladder[lod].geometric_error_m`.
- **`variants[*].mean_opacity`** *(v0.2, OPTIONAL — added)* — mean per-splat alpha (or activated-sigmoid alpha) across this variant's payload, in `[0, 1]`. Scheduler / renderer uses it as a bandwidth-vs-visual-mass weight: nearly-transparent chunks get deprioritised. Absent → renderer treats as `1.0` (worst case, full priority).
- **`variants[*].sha256`** — per-variant content hash. OPFS cache key; OPTIONAL in production, RECOMMENDED in dev for integrity checking. Valid in both modes.

### 5.8 `sidecar`

Optional companion assets, opaque to SHLS but referenced from the manifest for convenience (so the renderer fetches one URL to discover everything).

```json
"sidecar": {
  "mesh_proxy": "mesh-proxy.glb",
  "collision": "room.collision.glb",
  "cubemap": "cubemap.hdr",
  "npcs": "npcs.json",
  "events": "events.json"
}
```

### 5.9 `extensions`

Vendor extensions live under reverse-DNS keys. Decoders MUST ignore unknown extensions and continue.

```json
"extensions": {
  "com.example.foveation": { "high_density_radius_m": 8.0 },
  "com.example.spawn_hint": { "position": [-2, -1, -1.4], "yaw_deg": 90 }
}
```

---

## 6. Byte-range packaging

### 6.1 Encoder requirements (`packaging.type == "byterange"`)

1. For each LOD `L`, concatenate every variant's payload bytes into a single blob, in `chunks[]` array order.
2. Each variant SHOULD start at a 4-byte aligned offset (pad with zeros). 4 KB alignment is OPTIONAL — improves CDN edge cache slicing on some providers (Cloudflare R2 / Pages: 4 KB recommended).
3. Compute SHA-256 of the full blob and of each variant region.
4. Emit the blob to `<scene_id>.lod<L>.bin`.
5. Emit the manifest with `byte_range: {offset, length}` matching in-blob positions.

### 6.2 CDN configuration

- Blobs MUST be served with `Accept-Ranges: bytes`.
- Blobs SHOULD be served with `Cache-Control: public, max-age=31536000, immutable` (assumes content-addressed URLs or strict `etag` invalidation).
- Brotli/gzip transport encoding is DISCOURAGED on already-compressed payloads (SOG, SPZ). Plain `.compressed.ply` MAY benefit from `Content-Encoding: br` (~15–30%, per research doc §6).
- CORS: `Access-Control-Allow-Origin: <origin>`, `Access-Control-Expose-Headers: Content-Range, ETag, Content-Length`.

### 6.3 Decoder requirements

1. Fetch manifest. Validate `shls_version` major matches supported.
2. For each `packaging.blobs[*]`, register `(lod, uri, bytes, sha256)` with the streaming host.
3. On chunk request: compute `Range: bytes=<offset>-<offset+length-1>` from variant `byte_range`, fetch.
4. After fetch: OPTIONALLY verify variant SHA-256 (OFF by default for perf, ON in dev).
5. Hand bytes to codec decoder per `asset.codec`.

---

## 7. Scheduler protocol

The scheduler is the bridge between the renderer's per-frame camera state and the streaming host's request queue. It is a pure function: `(camera, velocity, active_chunks, budget) → (requests, evictions)`.

### 7.1 Inputs (per frame, ≤16 ms budget)

```ts
interface SchedulerInput {
  camera: {
    position: Vec3;
    forward: Vec3;
    up: Vec3;
    fov_y_rad: number;
    aspect: number;
    near: number;
    far: number;
  };
  velocity: Vec3;                       // world units per second
  active_chunks: Map<string, number>;   // chunk_id → currently rendered LOD
  budget: {
    bandwidth_bps: number;              // recent fetch throughput estimate
    in_flight_count: number;            // pending requests
    gpu_bytes_used: number;
    gpu_bytes_cap: number;              // currently 800 MB per chunk-manager.ts:91
  };
  pixel_density: number;                // screen_height_px × device_pixel_ratio
}
```

### 7.2 Outputs

```ts
interface SchedulerOutput {
  requests: ChunkRequest[];   // ordered by priority, highest first
  evictions: string[];        // chunk_ids to drop from GPU/active
}

interface ChunkRequest {
  chunk_id: string;
  target_lod: number;
  priority: number;                          // higher = more urgent
  reason: 'in_frustum' | 'in_cone' | 'lod_upgrade' | 'lod_downgrade' | 'prefetch';
}
```

### 7.3 Reference scoring algorithm (v0.1)

The algorithm below is the **reference**; conforming decoders MAY substitute their own. The algorithm is normative only in what it consumes (§7.1) and produces (§7.2).

For each chunk `c` in the manifest:

1. **Distance.** `d = max(0, distance(camera.position, c.bounds_sphere.center) - c.bounds_sphere.radius)`.
2. **Frustum test.** `in_frustum = frustum_contains_sphere(camera, c.bounds_sphere)`.
3. **Prefetch cone.** Build a cone from `camera.position` along `normalise(camera.forward + velocity_normalised)` with half-angle `min(45°, fov_y/2 + cfg.prefetch_cone_extra_deg)` and length `velocity.magnitude * cfg.prefetch_horizon_seconds`. `in_cone = cone_contains_sphere(...)`.
4. **Target LOD.** Compute focal length in pixels: `f_px = pixel_density / (2 * tan(fov_y / 2))`. For each LOD `k` (low to high), the projected geometric error is `proj_err_px(k) = lod_ladder[k].geometric_error_m / max(d, ε) * f_px`. Pick `target_lod` = smallest `k` such that `proj_err_px(k) ≤ lod_ladder[k].screen_space_error_px`. Clamp to `[0, ladder.length - 1]`.
5. **Score.**
   - `+1000` if `in_frustum`
   - `+200` if `in_cone` and not `in_frustum`
   - `-d` (closer = higher score)
   - `+50 × max(0, target_lod - active_lod)` (LOD upgrade pressure)
   - `-100 × max(0, active_lod - target_lod)` (downgrade pressure; less urgent because the current LOD is already rendering)
6. **Emit request** if `score > 0` and `target_lod !== active_lod`.
7. **Sort** all requests by score descending.
8. **Truncate** at `floor(budget.bandwidth_bps × cfg.queue_seconds / avg_chunk_bytes)` — keeps ≤ `cfg.queue_seconds` of fetch work outstanding (default 2 s).

### 7.4 Eviction

When `budget.gpu_bytes_used > budget.gpu_bytes_cap × 0.9`, walk chunks by inverse score (lowest first) and add to `evictions` until projected usage drops under cap.

### 7.5 Configuration overrides

Renderer MAY override default thresholds via `SchedulerConfig`:

```ts
interface SchedulerConfig {
  prefetch_horizon_seconds: number;     // default 2.0
  prefetch_cone_extra_deg: number;      // default 15
  sse_margin_factor: number;            // default 1.0; > 1 = lazier upgrades
  max_concurrent_requests: number;      // default 6 (matches fetch-worker DEFAULT_MAX_CONCURRENT)
  queue_seconds: number;                // default 2.0
  upgrade_score_bias: number;           // default 50
  downgrade_score_bias: number;         // default -100
}
```

---

## 8. Init segment (v0.1 minimal)

For `refine: "REPLACE"`, no shared decoder state is required across variants. The init segment in v0.1 is the **manifest itself** — fetching it bootstraps every chunk request.

For v0.2 `refine: "ADD"`, an `init_segment` block in the manifest will declare an additional byte range carrying codec-side state (PCGS MLP weights, anchor coordinates, quantiser tables; HAC hash grid; etc.). v0.1 decoders MUST reject manifests declaring `refine: "ADD"` with a clear `"unsupported_refine_mode"` error.

---

## 9. Versioning + forward compat

- **`shls_version`** is semver-shape: `MAJOR.MINOR`.
- Decoders MUST refuse manifests with `MAJOR > supported`.
- Decoders SHOULD accept manifests with `MINOR > supported`, ignoring unknown fields (graceful degradation).
- v0.2 decoders MUST accept v0.1 manifests (no `parent_chunk_id`, no `geometric_error`, no `mean_opacity`); they SHOULD warn so authors know they're missing view-aware streaming inputs.
- Unknown values for closed-set fields (`packaging.type`, `lod_ladder[*].refine`, `asset.codec`) MUST cause manifest rejection.
- The `extensions` block is the additive-extension escape hatch; unknown extensions MUST be ignored.

---

## 10. Conformance

A **conforming encoder** produces a manifest + blob set that:
- Validates against the JSON schema in `shls-schema.json` (TBD).
- Has matching declared and actual SHA-256s.
- Has byte ranges that, when summed per LOD, equal `packaging.blobs[lod].bytes`.

A **conforming decoder** MUST:
- Fetch and validate the manifest.
- Support `packaging.type ∈ {"byterange", "files"}`.
- Support `refine == "REPLACE"`.
- Support at least one of `asset.codec ∈ {"compressed.ply", "sog", "spz"}`.
- Implement a scheduler that consumes `SchedulerInput` and produces `SchedulerOutput` per §7.

A conforming decoder MAY:
- Skip per-variant SHA-256 verification in production.
- Implement its own scoring algorithm (§7.3 is reference, not normative).
- Cache decoded variants in OPFS (the reference client does, via a persist worker).
- Reject manifests that exceed implementation limits (e.g., `chunks.length > 10_000`).

---

## 11. JSON Schema (sketch)

To land in `shls-schema.json` alongside the implementation. Sketch only here for context — the spec text in §5 is authoritative.

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://shls.dev/v0.2/manifest.schema.json",
  "type": "object",
  "required": ["shls_version", "scene_id", "bounds", "asset", "lod_ladder", "packaging", "chunks"],
  "properties": {
    "shls_version": { "type": "string", "pattern": "^0\\.[12]$" },
    "scene_id": { "type": "string", "minLength": 1 },
    "generated_at": { "type": "string", "format": "date-time" },
    "generator": { "type": "string" },
    "bounds": { "$ref": "#/$defs/AABB" },
    "octree_depth": { "type": "integer", "minimum": 0 },
    "asset": { "$ref": "#/$defs/Asset" },
    "lod_ladder": { "type": "array", "minItems": 1, "items": { "$ref": "#/$defs/LodEntry" } },
    "packaging": { "$ref": "#/$defs/Packaging" },
    "chunks": { "type": "array", "items": { "$ref": "#/$defs/Chunk" } },
    "sidecar": { "type": "object", "additionalProperties": { "type": "string" } },
    "extensions": { "type": "object" }
  }
}
```

---

## 12. Migration from a legacy many-files manifest

A legacy many-files `manifest.json` shape (see `src/adapters/legacy.ts`) maps to SHLS v0.1 with a thin adapter:

| Current (manifest.ts)                                                | SHLS v0.1                                                       |
|---|---|
| `version: 1`                                                          | `shls_version: "0.1"`                                           |
| `scene_id`                                                            | `scene_id` (same)                                               |
| `bounds: { min, max }`                                                | `bounds: { min, max }` (same shape)                             |
| `octree_depth`                                                        | `octree_depth` (same)                                           |
| `chunks[*].chunk_id`                                                  | `chunks[*].id`                                                  |
| `chunks[*].bounds: { center, radius }`                                | `chunks[*].bounds_sphere: { center, radius }`                   |
| `chunks[*].aabb: { min, max }`                                        | `chunks[*].aabb` (same)                                         |
| `chunks[*].variants: { 0: { url, bytes, splat_count }, … }` (object)  | `chunks[*].variants: [ { lod, byte_range, splat_count }, … ]` (array) |
| `mesh_proxy_url`                                                      | `sidecar.mesh_proxy`                                            |
| `cubemap_url`                                                         | `sidecar.cubemap`                                               |

The `packaging.type: "files"` mode accepts a many-files layout (with `byte_range: { offset: 0, length: variant.bytes }` and `packaging.blobs[lod].uri == variants[*].url`). **An existing many-files chunk directory is SHLS-compliant the moment it is wrapped in the new manifest** — no re-encoding needed.

The pack-and-index step (`pnpm pipeline:shls-pack`) is what migrates to `packaging.type: "byterange"` and unlocks the single-blob CDN-cache win.

---

## 15. Open questions for v0.2 and beyond

- **ADD-mode refinement.** Byte-range layout for PCGS `init + L1 + ΔL2 + ΔL3` layers. Likely sub-segments inside the init segment + per-chunk per-layer byte ranges. Decoder state caching becomes load-bearing.
- **Multi-codec manifests.** Serve `compressed.ply` to legacy clients + `sog` / `spz` to modern via content negotiation in a single manifest (`asset.codec` becomes an array of alternates with capability flags).
- **Per-chunk material classes.** A hook for codec-side work that wants to vary encoding by surface type. Left open deliberately: the manifest can carry the class, the codec decides what to do with it.
- **Foveation hint.** Render-side input to the scheduler — bias LOD up inside the central-vision radius.
- **3D Tiles 1.1 alignment.** Whether to keep the lean SHLS shape and ship a separate adapter, or restructure the manifest around `tileset.json` for direct Cesium interop. The bet: keep SHLS lean for v0.1–v0.2, adapter to 3D Tiles when Cesium's spec stabilises (likely 2027).
- **WebTransport / QUIC + Raptor FEC** for lossy mobile networks. Out of scope until the PoC ships.
- **Live / incremental SHLS** — appending chunks to a manifest in flight. The recursive-update equations from the normal distributions transform literature (Saarinen et al., NDT-OM, 2013) are the relevant math.

---

## 16. Changelog

- **0.3.2** (2026-09-23): Wire cap sized to the link (§17.4); arrival batching and renderer buffer sizing (§17.7).
  - **Changed**: the number of payload transfers held on the wire is no longer a constant. It covers the measured bandwidth x round trip, at least 3. Measured on the engine-in-the-loop bench (§17.6): unchanged at 25 Mbit/s / 130 ms and 100 Mbit/s / 20 ms, where it settles on 3; at 300 Mbit/s / 200 ms the first complete picture 3.6 -> 1.9 s and 80% of wanted detail 6.4 -> 3.9 s.
  - **Added**: arrival batching. Once the loading cover has lifted, loaded files that add nothing on screen are held and join the renderer together (6 ready, or 3 s), so the renderer's per-file rebuild of its resident set happens once per batch, not once per file. A file that makes an on-screen node finer joins at once and takes the held ones with it. Measured (§17.6): frames over 50 ms after the cover 14 -> 5 standing and 37 -> 20 driving at 100 Mbit/s, frame time after the cover about -30%, detail on screen unchanged.
  - **Added**: renderer buffer sizing. The splat allocator is grown to the renderer's budget while little is resident; the GPU-sort projection cache and its scratch grow geometrically (1.5x) instead of to the exact resident count, and are sized to where the scene is headed while the loading cover is up. Measured (§17.6): worst frame after the cover at 100 Mbit/s 2.7 s -> 31 ms standing and 2.0 s -> 57 ms driving (Node/Dawn).
  - No manifest change.
- **0.3.1** (2026-09-22) — Demand order and refinement (§17.7).
  - **Added**: client-side dispatch of the renderer's own requests (hold all, start the best-ranked few), ranking by in-view detail gained per byte, and skip-level refinement with a resident fallback. Measured with the new engine-in-the-loop bench (§17.6).
  - No manifest change: 0.3 manifests are unchanged.
- **0.3** (2026-09-21) — Delivery profile (§17).
  - **Added**: `profile: "delivery"` manifests with `packaging.type: "index"`. They describe the URLs a renderer's own index requests (PlayCanvas streamed-SOG `lod-meta.json` today) with a SHA-256, a size and an octree group per URL, instead of re-slicing the capture into SHLS chunks.
  - **Added**: cache tiers (cold / warm / hot), content-addressed warm keys, verify-before-store, pinning of the coarsest level, and a service-worker client model with boot prefetch and pose hints.
  - **Forward compat**: 0.1 and 0.2 chunked manifests are unchanged and remain valid. A 0.2 decoder that meets a 0.3 delivery manifest rejects it on `shls_version` (§9), which is the intended outcome: it has no chunks to schedule.
- **0.2** (2026-05-20) — View-aware streaming metadata.
  - **Added** (all OPTIONAL, additive): `chunks[*].parent_chunk_id` (string | `null`); `chunks[*].variants[*].geometric_error` (m); `chunks[*].variants[*].mean_opacity` ([0,1]).
  - **Root-residency convention**: a chunk is root-resident iff `parent_chunk_id === null` (derived, no separate flag).
  - **Forward compat**: v0.1 manifests remain valid. v0.2 decoders MUST accept them; SHOULD warn so authors know view-aware fields are missing.
  - Spec text additions: §5.7 chunk-shape entries for the three new fields and the parent-id terminator/integrity rule; §9 bullet documenting the 0.1→0.2 acceptance + warn behaviour.
  - **Codec dispatch contract**: §5.4.1 documents the registered codec set (`KNOWN_SHLS_CODECS`), the `dispatchByCodec` boundary, and the magic-byte fallback for transports that can't carry the manifest's `asset.codec` field. §5.4.2 records SOG and SPZ as SCAFFOLDING ONLY in the reference decoder (both throw `CodecNotImplemented` until `@playcanvas/sog` / `@niantic/spz` are installed).
- **0.1** (2026-05-19) — Initial draft. REPLACE-mode only. SuperSplat / SOG / SPZ payload codecs. Reference scheduler. Pack-and-index packaging. Migration adapter from an ad-hoc many-files manifest.

## 17. Delivery profile (0.3)

### 17.1 Why a second profile

Chunked SHLS (§5 to §7) owns the whole pipeline: it slices the capture, schedules chunks and hands them to a renderer. Renderers now ship their own spatial LOD streaming (PlayCanvas streamed SOG, Cesium 3D Tiles splat HLOD), and those decide what to request better than an outside scheduler can, because they know their own budget and their own draw order. What none of them do is the transport around those requests: they fetch over plain HTTP, keep nothing between visits, and ask for bytes only at the moment they need them.

The delivery profile is SHLS for that layer. It leaves the renderer's index in charge of WHAT is requested and describes, for every URL that index can produce, what a transport needs: a content hash, a size, and which spatial group the URL belongs to. The renderer is not modified and does not know the profile exists.

### 17.2 Manifest

File name `manifest.shls.json`, beside the renderer's index. Written by `shls/scripts/adapt-sog-octree.mjs`.

```json
{
  "shls_version": "0.3",
  "profile": "delivery",
  "scene_id": "aix",
  "asset": { "codec": "sog", "renderer_hint": "playcanvas-gsplat-octree", "sh_degree": 0 },
  "packaging": { "type": "index", "index_uri": "lod-meta.json",
                 "index_format": "playcanvas-sog-octree", "lod_levels": 7 },
  "resources": [
    { "uri": "lod-meta.json", "bytes": 2859845, "sha256": "…", "role": "index" },
    { "uri": "0_0/meta.json", "bytes": 10237, "sha256": "…", "role": "payload", "group": 0 },
    { "uri": "0_0/means_l.webp", "bytes": 1135220, "sha256": "…", "role": "payload", "group": 0 }
  ],
  "groups": [
    { "id": 0, "uri": "0_0/meta.json", "level": 0, "levels": [0], "splats": 512000,
      "bytes": 6052993, "uris": ["0_0/meta.json", "0_0/means_l.webp", "…"] }
  ],
  "cache": { "pin_levels": [6] }
}
```

- `resources[*].uri` resolves against the manifest's URL. Every URL the index can make the renderer request MUST be listed, the index itself included. A URL that is not listed is simply not handled by the transport.
- `resources[*].sha256` is the lowercase hex SHA-256 of the body the origin serves. It is the warm-cache key (§17.3).
- `groups` are the index's own load units (one octree file in PlayCanvas: a `meta.json` and its textures). `level` is the COARSEST level the index references the group at; in the PlayCanvas format level 0 is the finest. A group with `environment: true` is a far-field layer the renderer loads whole at boot.
- `cache.pin_levels`: groups at these levels are pinned (§17.3). The adapter pins the coarsest level, the complete low-detail copy of the whole scene.
- `resources[*].encodings` (OPTIONAL): pre-encoded copies of the same bytes, `[{ "encoding": "gzip", "uri", "bytes", "sha256" }]`, where `sha256` is of the encoded body. A client that can inflate them itself MAY fetch the copy instead. The inflated body MUST still match the resource's own `sha256`. The adapter writes one for the index: JSON of floats compresses about 6x (aix: 3.34 MB to 0.54 MB), and a CDN that serves the index uncompressed, for example because the object carries no Content-Type, otherwise sends the full size on every cold visit.
- The manifest is the only mutable file in a scene. A re-bake that republishes files under the same names MUST republish the manifest with the new hashes.

### 17.3 Cache tiers

| Tier | Where | Key | Lifetime |
|---|---|---|---|
| cold | the CDN / origin | URL | the origin's |
| warm | on the device (Cache API in the reference client) | `sha256` | across visits, until evicted |
| hot | the transport's memory | `sha256` | the transport process |

- **Content addressing.** The warm tier is keyed by the manifest's hash, never by URL. Two consequences: identical bytes in two scenes are stored once, and a file republished under the same name is a different key, so a stale body can never be served for it.
- **Verify before store.** A body fetched from the network MAY be handed to the renderer before it is hashed, but MUST NOT be written to the warm tier unless its SHA-256 matches the manifest. A mismatch is counted and the body is not cached. A stale manifest or a corrupted transfer therefore costs one uncached request and never poisons the cache.
- **Length check on read.** A warm read whose length differs from the recorded length MUST be treated as a miss and the entry dropped. A truncated texture decodes without error into wrong geometry.
- **Pinning.** Resources in pinned groups, and the index, are evicted last: only when pinned entries alone exceed the budget. They are what a revisit needs to draw the whole scene before the network answers.
- **Eviction.** LRU over unpinned entries against a byte budget (reference: min(2 GiB, 50% of the storage quota estimate)).
- **Persistence.** The client SHOULD request persistent storage (`navigator.storage.persist()`) when a scene attaches. A warm tier the browser clears first under pressure is not a warm tier.

### 17.4 Client model

The reference client is a service worker (`shls/src/delivery/sw.ts`) plus a page module (`client.ts`). A service worker sees the renderer's requests whether they are made with `fetch` or XHR, so no renderer change is needed.

- **Attach.** Before the renderer loads a scene, the page attaches its manifest URL and the renderer's LOD parameters (§17.5). The worker fetches the manifest network-first, falls back to its persisted copy offline, and persists it so a worker restart mid-session still recognises the scene's URLs.
- **Routing.** A GET for a listed URL is answered from hot, then warm, then an in-flight fetch of the same hash (a request joins it instead of fetching twice), then the network. Any other request is not intercepted.
- **Boot prefetch.** On attach, the worker starts fetching the index and every pinned group at once. The renderer cannot request pinned groups until it has downloaded and parsed its index; the manifest already names them.
- **Hints and prediction.** The page sends camera hints `{pos, fwd, vel}` (reference: at most every 150 ms). The worker predicts the files the renderer will want at the present pose and at 1, 2 and 3 s ahead along `vel`, and fetches the missing ones while the renderer's own requests are idle. Speculative fetches MUST NOT delay the renderer's demand.
- **Network order.** A renderer's loader is typically FIFO in its own index order (PlayCanvas 2.21: node-array order, 2 files at a time by default), so on a full link its concurrent files share bandwidth and finish late together. The client MAY hold payload transfers and release a few at a time in this order (how many: see Wire cap, below): boot (pinned level) before the renderer's demand before speculation; then a group already on the wire, so a started file is finished; then the nearest group by the renderer's own LOD distance; then arrival. Small metadata (JSON) is never held, since it is what tells the renderer which payloads to ask for next. A held request MUST eventually be answered: renderers treat a failed request as a missing file, and PlayCanvas does not retry it until the file is unloaded.
- **Wire cap.** A fixed number of held transfers is right for one link only: at a long round trip it leaves the link idle between each transfer's request and its first byte. The client SHOULD size it to the bandwidth-delay product, `ceil(1.25 x rate x rtt / mean transfer bytes) + 1`, at least 3 (reference: at most 16), where `rtt` is the smallest recent time to first byte and `rate` is bytes received per unit of time during which at least one transfer is receiving. Rate over busy time, not wall time: a rate over wall time measures the cap itself and never lets it grow. Until both are measured, 3.
- **Fetch ahead.** When the renderer requests the first URL of a group (PlayCanvas: the file's `meta.json`), the client MAY start the group's remaining URLs at once, because the manifest names them. Otherwise the renderer asks for them only after the first URL has crossed the network and been parsed, which costs one round trip per file.
- **Degradation.** If service workers are unavailable, registration fails, or the worker does not control the page within 3 s, the client is inert and the renderer fetches as if SHLS were absent.

### 17.5 Prediction follows the renderer

A prefetch pays only if the renderer then requests exactly those bytes. The predictor MUST reproduce the renderer's own residency rule rather than approximate it. For PlayCanvas 2.21 streamed SOG that is: the per-node distance to the node's box with the behind-camera penalty and field-of-view scale, geometric LOD thresholds (`lodBaseDistance`, `lodMultiplier`), the frame-to-frame budget-scale correction, and the 64-bucket budget balancer (reference: `shls/src/delivery/predict.ts`, with line references into the engine build). The page passes the parameters it set on the renderer:

```ts
interface RendererLodParams {
  lodBaseDistance: number; lodMultiplier: number; lodBehindPenalty: number;
  splatBudget: number; fovYDeg: number; aspect: number;
  worldToLocal: number[];   // column-major inverse of the splat entity's world matrix
  scale: number;
}
```

A renderer upgrade can change the rule. The measurable symptom is the ratio of prefetched bytes the renderer later requested (`prefetchUsedBytes / prefetchBytes`), which SHOULD be tracked across engine versions.

### 17.6 Measurement

`shls/bench/` compares delivery strategies on demand traces captured from the real engine (`shls/bench/capture/`). It replays them through `pc.http.get` in headless Chromium against a local HTTP/2 origin with R2's headers and a modelled link, across first visit, same-day revisit, revisit after the HTTP cache expired, offline revisit, and revisit after a same-name re-bake.

`shls/bench/engine-loop/` runs the renderer itself (PlayCanvas 2.21.4, the app's own mount) on a modelled link in sim time and scores what is on screen each frame: **detail**, the in-view splats drawn as a share of the splats the renderer wants, and the same weighted by each node's size on screen. A delivery client is judged on the seconds of detail missing from the first complete coarse picture onward, with the loading cover counted as nothing shown. Bytes delivered and arrival times alone do not show it: the first version of this client (§17.4) delivered the same bytes sooner and left the view exactly as coarse (§17.7).

### 17.7 Demand order and refinement (0.3.1)

§17.1 assumed the renderer decides what to request better than a transport can. It decides WHAT well. The engine-in-the-loop measurement (§17.6) showed that the ORDER it requests in, and how a node refines while it waits, decided most of what the viewer sees on a real link:

- PlayCanvas 2.21's octree loader is first-in first-out in node-index order, starts a file the moment it is requested while fewer than `maxConcurrentLoads` are in flight, and cannot abort. When the coarse picture opens up, the first files started are whichever nodes come first in the array, usually off screen, and on a 25 Mbit/s link they hold every slot for about ten seconds.
- One setting (`lodUnderfillLimit`) decides both what a waiting node shows and what it downloads. At 2 it downloads every intermediate level (a near node fetches levels 2, 1 and 0: about 1.75x the bytes of level 0 alone), and a node cannot show a loaded coarse level more than 2 steps below its target.

Measured on the stock path, standing at the car spawn: aix at 25 Mbit/s / 130 ms showed 0.02 of the wanted in-view detail from the reveal to the end of a 30 s run; la-sarraz at 100 Mbit/s / 20 ms never passed 0.56.

A client that can reach the renderer's load queue SHOULD therefore also own the demand side:

- **Dispatch.** Hold every request (PlayCanvas: loader cap 0) and start the best-ranked ones itself, few at a time (reference: 2). A slot is released only when a whole file has arrived, so the ranking applies to every start, including the burst when the coarse picture opens.
- **Rank.** In-view detail gained per byte: for each waiting file, the sum over in-frustum nodes that would switch to it on arrival of (share of wanted splats it adds) x (node's size on screen), divided by the file's splat count. Files with no in-view gain follow, nearest first by the renderer's own LOD distance.
- **Refinement.** A waiting node SHOULD show the finest level already resident at or below its target, however many steps down, and request its target directly (CesiumJS's skipLevelOfDetail). A node showing a finer level than its new target SHOULD keep it until the target has arrived, not drop to a coarser resident one.
- **Fallback.** If the renderer internals these depend on are absent, the client MUST leave the renderer's own behaviour in place.

Reference: `shls/src/delivery/demand-order.ts` and `shls/src/delivery/refine-skip.ts` (a PlayCanvas 2.21 adapter), driven from the page's frame loop. None of it needs the service worker; the two halves compose.

**Arrival (0.3.2).** A renderer that rebuilds its resident set whenever a loaded file joins (PlayCanvas 2.21 does, in full) pays a cost per file that grows with everything already resident. Once the view is complete, the files still arriving are for places off screen or already drawn, and each one is a hitch that changes nothing on screen. The client MAY hold such files after they load and let them join together. It MUST let a file that would make an on-screen part of the scene finer join at once, and MUST NOT hold anything before the renderer's first complete picture is shown: a reveal that waits for its coarsest level to be placed (PlayCanvas's does) waits for whatever is held.

**Renderer buffers (0.3.2).** A streamed scene grows its resident set a file at a time, for as long as it is played. Renderer buffers sized to the resident count, or to a budget read once at boot, are then reallocated again and again, each time larger, and on WebGPU every new buffer is zeroed. The client SHOULD grow such buffers geometrically, and SHOULD pay the largest allocation it can foresee (the smaller of the budget and the scene at full detail) while the loading cover is up.
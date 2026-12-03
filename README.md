# SHLS

Streaming large 3D Gaussian splat scenes into a browser tab over plain HTTP.

SHLS takes a captured scene of millions of splats (whole streets and towns, 4M to 33M
splats in our tests), cut into an octree with several levels of detail, and draws it in
the browser with WebGPU while the bytes are still arriving. It has four parts:

1. **Level selection.** Octree nodes are ranked by the on-screen error they would leave
   if not refined, and the finest set that fits a splat budget is chosen each frame.
2. **A coarse level every node shows first.** The coarsest level is packed densely and
   pinned, so the whole view is covered quickly and refinement only ever adds detail.
3. **A renderer that does not reallocate.** A fixed page pool for splat data, compute
   projection and its own radix sort, sized once, so a long walk through a town does not
   stall on GPU buffer resizes.
4. **A baked occlusion table.** For standing positions on a grid, a bitset of which nodes
   can be seen, built offline against the scene's collision mesh, so hidden nodes are
   neither drawn nor given budget.

None of these ideas is new on its own. SHLS is an engineered combination of them that
runs in a browser on modest hardware.

## Status

**Research code, under active development.** It runs as the default splat renderer of
one public web application, and it has been measured on one 2018 laptop (Intel UHD 620
and NVIDIA GTX 1050). It has not been tested widely on other hardware, and the APIs
will change.

Not yet in this repository:

- the offline baker for the dense coarse level,
- the benchmark harness used for the measurements,
- a minimal standalone viewer page.

No splat scenes ship here. The captures we test on are third-party and most are not
licensed for redistribution.

## Layout

```
src/
  runtime/        tree model, level selection under a budget, metrics, visibility lookup
  render/         WebGPU renderer: page pool, GPU decode, projection, radix sort, timing
  sog/            SOG v1/v2 reader and writer (images decoded by the host)
  delivery/       fetch scheduling, warm cache, first-view planning, wire cap
  adapters/       PlayCanvas adapter, container packing, a legacy-manifest example
  manifest.ts, load.ts, scheduler.ts, ...
                  the SHLS manifest format and its loader (see SPEC.md)
scripts/
  bake-node-visibility.mjs   build the occlusion table from a collision GLB
  pack.mjs                   repack a chunked scene into one blob per level
  convert-legacy.mjs         wrap a many-files chunk directory as an SHLS manifest
  adapt-sog-octree.mjs       read a SOG octree bundle into SHLS's tree
test/                        unit tests (Playwright as a plain runner, no browser)
SPEC.md                      the manifest and transport specification
```

## Requirements

- Node 20 or newer to run the tools and tests.
- A browser with WebGPU for the renderer (Chrome or Edge 113+, Safari 26+).
- `playcanvas` 2.21.4 or newer only if you use `src/adapters/playcanvas.ts`.

## Tests

```
npm install
npm test
npm run typecheck
```

Some tests read a real chunked scene from disk and skip when none is present; see
`test/README.md` to point them at a scene of your own.

## The occlusion table

```
node scripts/bake-node-visibility.mjs <scene-name> <lod-meta.json> <collision.glb>
SHLS_EYE_M=6 node scripts/bake-node-visibility.mjs <scene-name> <lod-meta.json> <collision.glb>
```

The first bakes cells at a standing eye height of 1.6 m; the second bakes the same cells
from 6 m above the standing surface into `visibility-high.*`, so the runtime only skips
hidden nodes while one of the two tables covers the camera's height.

The table is conservative by construction: a ray only reports a node hidden when solid
collision geometry lies between the eye and the node's box, and each cell's row is the
union over its neighbouring cells, so the failure direction is culling too little, not
punching holes. Views between and above the two baked heights have been checked far less
than standing views.

## Licence

- **Code** (`src/`, `scripts/`, `test/`): Apache-2.0. See `LICENSE`.
- **Specification** (`SPEC.md`): CC BY 4.0. See `LICENSE-SPEC`.
- Parts of the renderer and the SOG reader follow the PlayCanvas engine (MIT). See
  `NOTICE` for what, and for PlayCanvas's licence.

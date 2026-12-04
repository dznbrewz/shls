# Benches

Everything behind the measurements in the paper "SHLS: Streaming and Rendering Town-Scale Gaussian Splats in the Browser": both sides of the comparison (SHLS and the PlayCanvas engine's streamed splat path), the step table, the renderer timing, the image metrics, the occlusion grid and a minimal browser viewer. The comparison runs headless in Node.js on Dawn, the WebGPU implementation inside Chrome, through `probe/run.mjs`. The viewer runs in Chrome.

## Setup

```
npm install
```

This installs `esbuild` (bundles an entry), `webgpu` (Dawn's Node bindings), `sharp` (decodes the SOG images in Node), `@playwright/test` (drives Chrome for the viewer) and `playcanvas` 2.21.4 (graphics device creation, and the engine side of the comparison). The other engine releases go in their own folders, never in `package.json`:

```
npm install --prefix pcv/2.22.6 playcanvas@2.22.6
npm install --prefix pcv/2.23.3 playcanvas@2.23.3
```

An engine run picks a release with `PROBE_PLAYCANVAS=pcv/<version>/node_modules/playcanvas/build/playcanvas/src/index.js`; the batch scripts do this themselves (`IQ_PCV` moves the `pcv` folder). The image metrics and the plots need Python 3 with `numpy`, `pillow`, `scikit-image`, `matplotlib`, `torch` and `lpips==0.1.4`. The shell bake needs Python 3 with `pillow`.

## Scenes

The captures are not redistributed; see the paper. Each scene in `capture/paths.mjs` names its bundle index as `/arena/<id>/lod-meta.json`, read from `public/` at the repository root. A bundle needs the town's `lod-meta.json` and its SOG files; the occlusion runs also need `visibility.json`/`.bin` and `visibility-high.json`/`.bin` from `scripts/bake-node-visibility.mjs` (the second with `SHLS_EYE_M=6`). The paper's appendix and `results/paper/bundle-hashes-2026-12-03.json` give the SHA-256 of each bundle index, so you can check you have the same data. Muggia is CC BY (tosolini, on SuperSplat); the other three towns were used with their publishers' permission and are not available from us.

The dense coarse level is baked by `scripts/bake-shls-shell.mjs <bundle-dir>`, which rewrites the bundle's `lod-meta.json` in place and keeps the original under `.bake-backups/<bundle>/`. The step table reads those backups for the engine and SHLS runs on the original layout.

## Paper tables and figures

All commands run from the repository root, in this order where one feeds the next. Results go to `bench/results/`, pictures to `bench/probe/out/`. Engine runs vary by up to 1.8 % between runs (the paper, "Run-to-run spread"); the SHLS simulation is deterministic.

| Paper | What | Command |
|---|---|---|
| Table 2 (settings) | read from `engine-loop/engine-mount.ts` and `src/runtime/runtime.ts` | none |
| Table 3 (all but the "pool" column), Table 4, Figure 4 | the comparison: SHLS and four engine configurations, 4 towns x 3 paths | `node bench/image-quality/run-repeats.mjs 1` for one run of each, then `python bench/image-quality/spread.py`; the tables themselves: `node bench/steps/make-threeway.mjs` (after the step table below, whose last SHLS row is the "pool" column) |
| Run-to-run spread | three more engine runs, two more SHLS runs | `node bench/image-quality/run-repeats.mjs 4` then `python bench/image-quality/spread.py` |
| Table 5, Table 3 "pool" column | the step table; every SHLS row inside SHLS's GPU pool (`SIM_POOL=1.5`), its last row is the "pool" column; the unpooled rows run too, for the claims | `node bench/steps/run-steps.mjs` then `node bench/steps/make-steps.mjs` |
| "The order of the steps" | the order-free (Shapley) split: 4 engine and 48 SHLS configurations x 12 rows, at three pool sizes | `node bench/steps/run-shapley.mjs run` then `node bench/steps/run-shapley.mjs table` |
| Error-mode paragraph | 2.22.6 error vs distance mode on a 1000 Mbit/s link | `node bench/steps/run-gpu-queue.mjs fast` |
| Walk paragraph | routes, then the engine and SHLS on them | `node bench/capture/make-street-paths.mjs`, `node bench/steps/run-gpu-queue.mjs street`, and for SHLS `SIM_SCENE=<town> SIM_PATH=street SIM_NET=cold:100:20 node bench/probe/run.mjs bench/runtime-sim/sim.entry.ts`, again with `SIM_POOL=1.5` |
| Table 6, Figures 1 and 5 | image quality: frames from both systems and their references, then the metrics | `node bench/image-quality/run-all.mjs`, then `python bench/image-quality/metrics.py`, `python bench/image-quality/make_table.py`, `python bench/image-quality/plot_iq.py` |
| Table 7, sort precision | renderer timing against an engine release, 5 runs | `TIMING_PCV=2.23.3 node bench/renderer/run-timing.mjs 5` (and without `TIMING_PCV` for 2.21.4), then `python bench/image-quality/make_timing.py <date of the runs>` |
| What each renderer projects and sorts | the engine's counts read from its own buffers on the timing frames | `node bench/renderer/run-counts.mjs` |
| Frame times while streaming | SHLS's renderer, occlusion skip off and on | `node bench/renderer/run-stream-timing.mjs high-performance` |
| Figure 6 | dense coarse level: pinned bytes before and after | `node scripts/bake-shls-shell.mjs <bundle-dir> --dry-run` on each bundle |
| Figure 7 | occlusion coverage per town | `node scripts/bake-node-visibility.mjs <bundle-dir>` prints the median margin |
| Figures 3 and 8, "Detail spent behind a wall" | Muggia from above: levels, visibility, cells | `node bench/probe/run.mjs bench/image-quality/dump-points.entry.ts` then `python bench/image-quality/plot_points.py` |
| Occlusion safety | the grid of poses, every node vs the table's nodes | `OG_SCENE=<town> node bench/probe/run.mjs bench/image-quality/occ-grid.entry.ts` per town, then `python bench/image-quality/occ_summary.py` |
| Table 8 | ablations, inside the pool (the table) and without it | `ABL_POOL=1.5 node bench/image-quality/run-ablations.mjs`, `node bench/image-quality/run-ablations.mjs`, then `python bench/image-quality/make_ablation.py` |
| In Chrome, the GPU pool | SHLS's viewer in headed Chrome on WebGPU, on the discrete GPU and on the default one | `CHROME_GPU=high node bench/www/run-chrome.mjs muggia static 5 100 20`, the same for `turn`, and `node bench/www/run-chrome.mjs muggia static 5 100 20` |

Each runner skips a run whose result file already exists, so a batch can be resumed; delete a result to run it again.

## Single entries

| What | Command |
|---|---|
| SHLS's selection over a modelled link, no GPU | `SIM_SCENE=muggia SIM_PATH=static SIM_NET=cold:100:20 node bench/probe/run.mjs bench/runtime-sim/sim.entry.ts` |
| The engine's streamed path over the same link | `SHLS_SCENE=muggia SHLS_PATH=static SHLS_NET=cold:100:20 SHLS_TAG=x node bench/probe/run.mjs bench/engine-loop/loop.entry.ts` |
| Streaming through SHLS's renderer, with frame captures | `ST_SCENE=muggia ST_PATH=static ST_NET=cold:100:20 ST_CAPTURE=0.5,1,2,5,10 ST_CAPTURE_DIR=iq/x IQ_W=960 node bench/probe/run.mjs bench/renderer/stream.entry.ts` |
| SHLS's full-detail reference frames | `ST_SCENE=muggia ST_PATH=static ST_CAPTURE=0.5,1,2,5,10 ST_CAPTURE_DIR=iq/ref IQ_W=960 node bench/probe/run.mjs bench/image-quality/shls-ref.entry.ts` |
| The minimal viewer, by hand | build with `node bench/www/run-chrome.mjs muggia static 0` (bundles `www/dist/viewer.js` and exits), serve the repository, open `bench/www/viewer.html?scene=muggia` |

Options are read from the environment at the top of each entry and documented there. The ones the paper uses: `SIM_ALLOC=scale` (the engine's distance rule inside SHLS's runtime), `SIM_ORDER=engine` (the engine's fetch order), `SIM_GRAN=split` (the engine's request granularity), `SIM_INDEX` (another `lod-meta.json`, e.g. the original layout), `SIM_POOL` (a hard GPU pool of that many times the budget, whole files charged, as the renderer allocates it; unset means no limit), `SIM_INFLIGHT`, `SIM_OFF`, `SIM_BUDGET`, `SIM_OCC`; `ABL_POOL`; `RC_COUNTS`; `SHLS_UNDERFILL`, `SHLS_CONC`, `SHLS_LODMODE=error`, `SHLS_INDEX`; `ST_OCC`, `ST_OCCSEL`; `OG_CELLS`, `OG_HEIGHTS`, `OG_YAWS`.

## The engine side

The paper's engine runs went through one application's own mount of PlayCanvas, which is not part of SHLS. Here `engine-loop/loop.entry.ts` mounts the engine through `engine-loop/engine-mount.ts` instead: the same splat budget, level distance, refinement, update thresholds, files in flight, coarse-first staging, fog and 20 m splat-size ceiling, set from one table at the top of that file. On the twelve scenarios of Table 3 with PlayCanvas 2.23.3 it reproduced the original mount's error-seconds within -0.3 % to +0.5 % of the mean of five original runs, with the same coarse-complete times (the size ceiling was added afterwards and changes pixels only). It leaves out the original mount's near-camera fade, which was off in every run, and its loading cover, which the score ignores. The renderer timing takes the same settings from `engine-loop/engine-settings.ts`.

## Determinism

The selection simulation (`sim.entry.ts`) is deterministic: it steps a fixed 60 Hz clock and a modelled link. The engine bench, the renderer bench and the reference renderer depend on the GPU and on wall-clock readback timing, so repeated runs differ slightly. The viewer in Chrome runs in wall time and is not deterministic.

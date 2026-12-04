// Paper 07's step table: from the engine path of Table 2 to SHLS, one change at
// a time, on all four towns and three paths, same modelled link (100 Mbit/s,
// 20 ms) and the same score code as Table 2.
//
//   node bench/steps/run-steps.mjs [filter]
//
// Engine side (the real PlayCanvas 2.23.3 streamed path, engine-loop/loop.entry.ts):
//   a   as in Table 2: the bundle as on disk, the application's mount
//       (6 files in flight, lodUnderfillLimit 2, lodBaseDistance 12,
//       lodBehindPenalty 5), the town's budget
//   a1  a, streaming the ORIGINAL bundle layout (the index the shell bake kept
//       in .bake-backups/). Muggia was never rebaked (its coarse level was
//       already level-pure), so a1 = a there and is not run
//   a2  a1, lodUnderfillLimit 0: the engine requests a node's target level
//       directly and keeps the old level on screen until it arrives, as SHLS does
//   a3  a2, 2 files in flight (SHLS's default) instead of the mount's 6
// SHLS runtime side (no GPU, runtime-sim/sim.entry.ts):
//   bo  bs fetching in the engine's order (SIM_ORDER=engine: coarser files
//       first, scene-wide; distance breaks ties within a level). a3 -> bo is
//       what is left of the engine's machinery once the order is the same
//   bs  SHLS's runtime choosing levels by PlayCanvas 2.23's rule (one
//       scene-wide distance scale, behind-penalty 5; select-scale.ts), original
//       bundle, 2 files in flight, every request after its own round trip
//       (meta.json, then each image), as the engine bench moves files
//   b6  bs with SHLS's request granularity (one round trip per file) and 6 in flight
//   b   bs with SHLS's request granularity: one round trip per file
//   c   b on the rebaked bundle (level-pure coarse level). Muggia: c = b
//   d   c choosing levels by screen-space error: SHLS as in Table 2
//
// Every run writes its own result JSON, with the knobs it ran with, to
// bench/results/<engine-loop|runtime-sim>/<scene>.<path>.cold-100-20.<tag>.json.
// A run whose file exists is skipped, so the script can be resumed.

import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

const REPO = process.cwd();
const filter = process.argv[2] ?? '';
const PCV = process.env.IQ_PCV ?? 'pcv';
const PC2233 = path.join(PCV, '2.23.3', 'node_modules', 'playcanvas', 'build', 'playcanvas', 'src', 'index.js');
const SCENES = ['la-sarraz', 'aix', 'la-filature', 'muggia'];
const PATHS = ['static', 'turn', 'drive'];
const ORIG = {
  'la-sarraz': '.bake-backups/la-sarraz-sog/lod-meta.json',
  aix: '.bake-backups/aix-sog-merged/lod-meta.json',
  'la-filature': '.bake-backups/la-filature-sog-merged/lod-meta.json',
  muggia: null, // never rebaked: the bundle on disk is the original layout
};

export const eng = (tag, extra) => ({
  tag, dir: 'engine-loop', entry: 'bench/engine-loop/loop.entry.ts',
  env: (s, p) => ({ SHLS_SCENE: s, SHLS_PATH: p, SHLS_NET: 'cold:100:20', SHLS_TAG: `step-${tag}`, PROBE_PLAYCANVAS: PC2233, IQ_W: '384', ...extra(s) }),
  // the engine loop adds u<N>/k<N> to the name for those knobs
  file: (s, p, extraEnv) => `${s}.${p}.cold-100-20.${[extraEnv.SHLS_UNDERFILL != null ? `u${extraEnv.SHLS_UNDERFILL}` : '', extraEnv.SHLS_CONC != null ? `k${extraEnv.SHLS_CONC}` : '', `step-${tag}`].filter(Boolean).join('.')}.json`,
});
export const sim = (tag, extra) => ({
  tag, dir: 'runtime-sim', entry: 'bench/runtime-sim/sim.entry.ts',
  env: (s, p) => ({ SIM_SCENE: s, SIM_PATH: p, SIM_NET: 'cold:100:20', SIM_TAG: `step-${tag}`, ...extra(s) }),
  file: (s, p) => `${s}.${p}.cold-100-20.step-${tag}.json`,
});
export const orig = (s) => (ORIG[s] ? { SHLS_INDEX: ORIG[s] } : {});
export const origSim = (s) => (ORIG[s] ? { SIM_INDEX: ORIG[s] } : {});

export const STEPS = [
  eng('a', () => ({})),
  { ...eng('a1', orig), skip: (s) => !ORIG[s] },
  eng('a2', (s) => ({ ...orig(s), SHLS_UNDERFILL: '0' })),
  eng('a3', (s) => ({ ...orig(s), SHLS_UNDERFILL: '0', SHLS_CONC: '2' })),
  sim('bo', (s) => ({ ...origSim(s), SIM_ALLOC: 'scale', SIM_GRAN: 'split', SIM_ORDER: 'engine' })),
  sim('bs', (s) => ({ ...origSim(s), SIM_ALLOC: 'scale', SIM_GRAN: 'split' })),
  sim('b6', (s) => ({ ...origSim(s), SIM_ALLOC: 'scale', SIM_INFLIGHT: '6' })),
  sim('b', (s) => ({ ...origSim(s), SIM_ALLOC: 'scale' })),
  { ...sim('c', () => ({ SIM_ALLOC: 'scale' })), skip: (s) => !ORIG[s] },
  sim('d', () => ({})),
  // (e) d inside a hard GPU pool of 1.5x the budget, as the viewer and the
  // deployed renderer allocate it (sim.entry.ts SIM_POOL). Added 2026-12-04.
  sim('e', () => ({ SIM_POOL: '1.5' })),
  // The SHLS rows (b0) to (c) again inside the same pool, so that no SHLS row
  // holds more than the renderer could. Added 2026-12-05; (e) is (d) pooled.
  sim('bop', (s) => ({ ...origSim(s), SIM_ALLOC: 'scale', SIM_GRAN: 'split', SIM_ORDER: 'engine', SIM_POOL: '1.5' })),
  sim('bsp', (s) => ({ ...origSim(s), SIM_ALLOC: 'scale', SIM_GRAN: 'split', SIM_POOL: '1.5' })),
  sim('bp', (s) => ({ ...origSim(s), SIM_ALLOC: 'scale', SIM_POOL: '1.5' })),
  { ...sim('cp', () => ({ SIM_ALLOC: 'scale', SIM_POOL: '1.5' })), skip: (s) => !ORIG[s] },
  // Side steps, outside the chain: the engine's two ideas (distance bands and
  // its fetch order) against SHLS's two, on the same runtime and the bundle
  // Table 2 streamed. co = c fetching in the engine's order; do = d (SHLS)
  // fetching in the engine's order.
  sim('co', () => ({ SIM_ALLOC: 'scale', SIM_ORDER: 'engine' })),
  sim('do', () => ({ SIM_ORDER: 'engine' })),
];

const isMain = process.argv[1] && path.resolve(process.argv[1]) === path.resolve(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1'));
if (isMain) {
  const jobs = [];
  for (const st of STEPS) for (const s of SCENES) for (const p of PATHS) {
    if (st.skip?.(s)) continue;
    const key = `${st.tag}.${s}.${p}`;
    if (filter && !key.includes(filter)) continue;
    jobs.push({ st, s, p, key });
  }
  console.log(`${jobs.length} runs`);
  const log = path.join(REPO, 'bench', 'results', 'paper', 'results', 'step-table', 'run-log.txt');
  fs.mkdirSync(path.dirname(log), { recursive: true });
  for (const [i, { st, s, p, key }] of jobs.entries()) {
    const env = st.env(s, p);
    const out = path.join(REPO, 'bench', 'results', st.dir, st.file(s, p, env));
    if (fs.existsSync(out)) { console.log(`[${i + 1}/${jobs.length}] ${key} done already`); continue; }
    const t0 = Date.now();
    const r = spawnSync(process.execPath, ['bench/probe/run.mjs', st.entry], { cwd: REPO, env: { ...process.env, ...env }, encoding: 'utf8', maxBuffer: 1 << 28 });
    const ok = r.status === 0 && fs.existsSync(out);
    if (!ok) fs.writeFileSync(out.replace(/\.json$/, '.FAILED.txt'), `${r.stdout ?? ''}\n---\n${r.stderr ?? ''}`.slice(-20000));
    const line = `${new Date().toISOString()} ${key} ${ok ? 'ok' : 'FAILED'} ${((Date.now() - t0) / 1000).toFixed(0)}s ${Object.entries(env).map(([k, v]) => `${k}=${v}`).join(' ')} node bench/probe/run.mjs ${st.entry}`;
    fs.appendFileSync(log, line + '\n');
    console.log(`[${i + 1}/${jobs.length}] ${key} ${ok ? 'ok' : 'FAILED'} ${((Date.now() - t0) / 1000).toFixed(0)} s`);
  }
}

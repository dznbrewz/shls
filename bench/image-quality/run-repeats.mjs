// Repeats of Table 2's exact configuration (width 384, cold:100:20, no captures),
// for the run-to-run spread and the error-over-time curves of paper 07.
//
//   node bench/image-quality/run-repeats.mjs [reps=3] [filter]
//
// Engine runs write their own full trace (per-frame `err` since 2026-12-03) to
//   bench/results/engine-loop/<scene>.<path>.cold-100-20.rep<k>-<contender>.json
// SHLS runtime-sim runs (no GPU) to
//   bench/results/runtime-sim/<scene>.<path>.cold-100-20.rep<k>.json
// A run whose file exists is skipped, so the script can be resumed.

import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

const REPO = process.cwd();
const reps = Number(process.argv[2] ?? 3);
const filter = process.argv[3] ?? '';
const PCV = process.env.IQ_PCV ?? 'pcv';
const pcEntry = (v) => path.join(PCV, v, 'node_modules', 'playcanvas', 'build', 'playcanvas', 'src', 'index.js');
const SCENES = ['la-sarraz', 'aix', 'la-filature', 'muggia'];
const PATHS = ['static', 'turn', 'drive'];
const CONTENDERS = [
  { id: 'sim', dir: 'runtime-sim', entry: 'bench/runtime-sim/sim.entry.ts', env: (s, p, k) => ({ SIM_SCENE: s, SIM_PATH: p, SIM_NET: 'cold:100:20', SIM_TAG: `rep${k}` }), file: (s, p, k) => `${s}.${p}.cold-100-20.rep${k}.json` },
  ...[
    ['pc2214', {}],
    ['pc2226dist', { PROBE_PLAYCANVAS: pcEntry('2.22.6') }],
    ['pc2226err', { PROBE_PLAYCANVAS: pcEntry('2.22.6'), SHLS_LODMODE: 'error' }],
    ['pc2233', { PROBE_PLAYCANVAS: pcEntry('2.23.3') }],
  ].map(([id, extra]) => ({
    id, dir: 'engine-loop', entry: 'bench/engine-loop/loop.entry.ts',
    env: (s, p, k) => ({ SHLS_SCENE: s, SHLS_PATH: p, SHLS_NET: 'cold:100:20', SHLS_TAG: `rep${k}-${id}`, ...extra }),
    file: (s, p, k) => `${s}.${p}.cold-100-20.rep${k}-${id}.json`,
  })),
];

const jobs = [];
for (let k = 1; k <= reps; k++) for (const s of SCENES) for (const p of PATHS) for (const c of CONTENDERS) {
  // runtime-sim is CPU-only and expected to be deterministic: two repeats test that.
  if (c.id === 'sim' && k > 2) continue;
  const key = `${s}.${p}.${c.id}.rep${k}`;
  if (filter && !key.includes(filter)) continue;
  jobs.push({ s, p, c, k, key });
}
console.log(`${jobs.length} runs`);
for (const [i, { s, p, c, k, key }] of jobs.entries()) {
  const out = path.join(REPO, 'bench', 'results', c.dir, c.file(s, p, k));
  if (fs.existsSync(out)) { console.log(`[${i + 1}/${jobs.length}] ${key} done already`); continue; }
  const t0 = Date.now();
  const r = spawnSync(process.execPath, ['bench/probe/run.mjs', c.entry], { cwd: REPO, env: { ...process.env, IQ_W: '384', ...c.env(s, p, k) }, encoding: 'utf8', maxBuffer: 1 << 28 });
  const ok = r.status === 0 && fs.existsSync(out);
  if (!ok) fs.writeFileSync(out.replace(/\.json$/, '.FAILED.txt'), `${r.stdout ?? ''}\n---\n${r.stderr ?? ''}`.slice(-20000));
  console.log(`[${i + 1}/${jobs.length}] ${key} ${ok ? 'ok' : 'FAILED'} ${((Date.now() - t0) / 1000).toFixed(0)} s`);
}

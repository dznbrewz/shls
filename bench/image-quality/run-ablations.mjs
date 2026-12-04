// Ablations of SHLS's selection for paper 07, on runtime-sim at Table 2's settings
// (cold:100:20, each town's budget), one change at a time. CPU only.
//
//   node bench/image-quality/run-ablations.mjs [filter]
//
// Writes bench/results/runtime-sim/<scene>.<path>.cold-100-20.abl-<variant>.json
// The baseline is the repeats' rep1 (run-repeats.mjs), the same configuration.

import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

const REPO = process.cwd();
const filter = process.argv[2] ?? '';
// ABL_POOL=1.5 (added 2026-12-05): every variant inside SHLS's GPU pool of that
// many times the budget (sim.entry.ts SIM_POOL), written as abl-<variant>-p15.
const pool = process.env.ABL_POOL ?? null;
const poolTag = pool ? `-p${pool.replace('.', '')}` : '';
const SCENES = { 'la-sarraz': 1, aix: 1, 'la-filature': 1, muggia: 1 };
const PATHS = ['static', 'turn', 'drive'];
// Budgets are read from each town's baseline run, so 0.5x / 2x are exact.
const baseBudget = (s) => {
  const p = path.join(REPO, 'bench', 'results', 'runtime-sim', `${s}.static.cold-100-20.nov7.json`);
  return JSON.parse(fs.readFileSync(p, 'utf8')).budget;
};
const VARIANTS = [
  { id: 'distance', env: () => ({ SIM_ALLOC: 'scale' }) },
  { id: 'off0', env: () => ({ SIM_OFF: '0' }) },
  { id: 'off03', env: () => ({ SIM_OFF: '0.3' }) },
  { id: 'budget05', env: (s) => ({ SIM_BUDGET: String(Math.round(baseBudget(s) * 0.5)) }) },
  { id: 'budget2', env: (s) => ({ SIM_BUDGET: String(Math.round(baseBudget(s) * 2)) }) },
  { id: 'occ', env: () => ({ SIM_OCC: '1' }) },
];
const jobs = [];
for (const s of Object.keys(SCENES)) for (const p of PATHS) for (const v of VARIANTS) {
  const key = `${s}.${p}.${v.id}`;
  if (!filter || key.includes(filter)) jobs.push({ s, p, v, key });
}
console.log(`${jobs.length} runs`);
for (const [i, { s, p, v, key }] of jobs.entries()) {
  const out = path.join(REPO, 'bench', 'results', 'runtime-sim', `${s}.${p}.cold-100-20.abl-${v.id}${poolTag}.json`);
  if (fs.existsSync(out)) { console.log(`[${i + 1}/${jobs.length}] ${key} done already`); continue; }
  const t0 = Date.now();
  const r = spawnSync(process.execPath, ['bench/probe/run.mjs', 'bench/runtime-sim/sim.entry.ts'], {
    cwd: REPO, encoding: 'utf8', maxBuffer: 1 << 28,
    env: { ...process.env, SIM_SCENE: s, SIM_PATH: p, SIM_NET: 'cold:100:20', SIM_TAG: `abl-${v.id}${poolTag}`, ...(pool ? { SIM_POOL: pool } : {}), ...v.env(s) },
  });
  const ok = r.status === 0 && fs.existsSync(out);
  if (!ok) fs.writeFileSync(out.replace(/\.json$/, '.FAILED.txt'), `${r.stdout ?? ''}\n---\n${r.stderr ?? ''}`.slice(-20000));
  console.log(`[${i + 1}/${jobs.length}] ${key} ${ok ? 'ok' : 'FAILED'} ${((Date.now() - t0) / 1000).toFixed(0)} s`);
}

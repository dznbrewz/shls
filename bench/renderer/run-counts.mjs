// Paper 07: how many splats each renderer projects and sorts, on the frames of
// the renderer timing (compare.entry.ts, same loads, camera and GPUs), against
// PlayCanvas 2.23.3. One run per load and GPU; the counts do not depend on timing.
//
//   node bench/renderer/run-counts.mjs
//
// Writes papers/07-shls-own-stack/results/renderer-counts-<date>.json

import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

const REPO = process.cwd();
// the local calendar date, as the paper's provenance gives it
const date = new Date().toLocaleDateString('sv-SE');
const PCV = process.env.IQ_PCV ?? 'pcv';
const PC = path.join(PCV, '2.23.3', 'node_modules', 'playcanvas', 'build', 'playcanvas', 'src', 'index.js');
const LOADS = [{ id: 'file', env: { RC_FILE: 'shell' } }, { id: 'level2', env: { RC_LEVEL: '2' } }];
const POWERS = ['high-performance', 'low-power'];
const out = [];
for (const l of LOADS) for (const pw of POWERS) {
  const r = spawnSync(process.execPath, ['bench/probe/run.mjs', 'bench/renderer/compare.entry.ts'], {
    cwd: REPO, encoding: 'utf8', maxBuffer: 1 << 28,
    env: { ...process.env, ...l.env, PROBE_PLAYCANVAS: PC, RC_POWER: pw, RC_FRAMES: '5', RC_COUNTS: '1' },
  });
  const i = (r.stdout ?? '').indexOf('{\n');
  let j = null;
  try { j = JSON.parse(r.stdout.slice(i)); } catch { /* below */ }
  if (!j || j.error || !j.result?.engineCounts) { console.log(`${l.id} ${pw} FAILED\n${(r.stdout ?? '').slice(-3000)}\n${(r.stderr ?? '').slice(-3000)}`); process.exit(1); }
  const x = j.result;
  const row = {
    load: l.id, power: pw, adapter: x.adapter?.device, engineVersion: x.engineVersion, splats: x.splats,
    shls: { projected: x.projected, sorted: x.visible, keyBits: 20 },
    playcanvas: x.engineCounts,
  };
  out.push(row);
  console.log(JSON.stringify(row));
}
fs.writeFileSync(path.join(REPO, 'bench', 'results', 'paper', 'results', `renderer-counts-${date}.json`), JSON.stringify({ date, rows: out }, null, 1));

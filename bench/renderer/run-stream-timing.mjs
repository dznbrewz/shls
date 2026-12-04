// Streaming frame times for paper 07 at the current code: SHLS's own renderer
// streaming each town over Table 2's link (100 Mbit/s, 20 ms), with and
// without the draw-time occlusion skip (ST_OCC), on one adapter.
//
//   node bench/renderer/run-stream-timing.mjs [high-performance|low-power] [filter]
//
// Results: bench/results/own-renderer/stream-<scene>.<path>.<power>.occ<0|1>.json
// (the entry's own output: frame cost after cover, frames over 50 ms, p50/p99,
// GPU time to completion and timestamp-query pass times).
// The engine's frame times for the same scenarios are in the step-table runs
// (engine-loop, tag step-a: PlayCanvas 2.23.3, Table 2's configuration).

import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

const REPO = process.cwd();
const power = process.argv[2] ?? 'high-performance';
const filter = process.argv[3] ?? '';
const dir = path.join(REPO, 'bench', 'results', 'own-renderer');
fs.mkdirSync(dir, { recursive: true });
const log = path.join(REPO, 'bench', 'results', 'paper', 'results', 'stream-timing', 'run-log.txt');
fs.mkdirSync(path.dirname(log), { recursive: true });
for (const s of ['la-sarraz', 'aix', 'la-filature', 'muggia']) for (const p of ['static', 'turn', 'drive']) for (const occ of ['0', '1']) {
  const key = `${s}.${p}.${power}.occ${occ}`;
  if (filter && !key.includes(filter)) continue;
  const out = path.join(dir, `stream-${key}.json`);
  if (fs.existsSync(out)) { console.log(`${key} done already`); continue; }
  const env = { ST_SCENE: s, ST_PATH: p, ST_NET: 'cold:100:20', ST_POWER: power, ST_OCC: occ };
  const t0 = Date.now();
  const r = spawnSync(process.execPath, ['bench/probe/run.mjs', 'bench/renderer/stream.entry.ts'], { cwd: REPO, env: { ...process.env, ...env }, encoding: 'utf8', maxBuffer: 1 << 28 });
  const i = (r.stdout ?? '').indexOf('{\n');
  let j = null;
  try { j = JSON.parse(r.stdout.slice(i)); } catch { /* below */ }
  const ok = r.status === 0 && j && !j.error;
  if (ok) fs.writeFileSync(out, JSON.stringify(j));
  else fs.writeFileSync(out.replace(/\.json$/, '.FAILED.txt'), `${r.stdout}\n---\n${r.stderr}`.slice(-20000));
  fs.appendFileSync(log, `${new Date().toISOString()} ${key} ${ok ? 'ok' : 'FAILED'} ${((Date.now() - t0) / 1000).toFixed(0)}s ${Object.entries(env).map(([k, v]) => `${k}=${v}`).join(' ')} node bench/probe/run.mjs bench/renderer/stream.entry.ts\n`);
  console.log(`${key} ${ok ? 'ok' : 'FAILED'} ${((Date.now() - t0) / 1000).toFixed(0)} s`);
}

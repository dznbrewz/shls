// Renderer frame times for paper 07, at the current code: SHLS's renderer and
// PlayCanvas drawing the same splats from the same camera on the same GPU
// (compare.entry.ts): each run's mean over 60 frames submitted with one wait
// for the GPU, the 2026-09-24 method. (Timing every frame on its own with a wait
// each, RC_PERFRAME=1, measures Dawn's completion latency instead: about 190 ms a
// frame on level 2 against a 4 ms batched mean.)
//
//   node bench/renderer/run-timing.mjs [reps=5]
//
// Two loads (one coarse file; every file of level 2) x two GPUs (Dawn's
// high-performance and low-power adapters) x reps runs of 60 frames.
// Raw run outputs: bench/results/own-renderer/timing-<date>/
// Summary:         papers/07-shls-own-stack/results/renderer-timing.json

import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

const REPO = process.cwd();
const reps = Number(process.argv[2] ?? 5);
const date = new Date().toISOString().slice(0, 10);
// TIMING_PCV=<version>: the PlayCanvas release to compare against, from
// $IQ_PCV/<version> (added 2026-12-04: the paper's main comparison is 2.23.3).
// Unset: the repository's own playcanvas (2.21.4).
const pcv = process.env.TIMING_PCV ?? null;
const PCV = process.env.IQ_PCV ?? 'pcv';
const pcEnv = pcv ? { PROBE_PLAYCANVAS: path.join(PCV, pcv, 'node_modules', 'playcanvas', 'build', 'playcanvas', 'src', 'index.js') } : {};
const dir = path.join(REPO, 'bench', 'results', 'own-renderer', `timing-${date}${pcv ? `-pc${pcv}` : ''}`);
fs.mkdirSync(dir, { recursive: true });
// The single file: La Sarraz's level-pure coarse level (`shell`, 254,102
// splats), since the bake orphaned the 2026-09-24 file 7_0. RC_KEYS: the sort
// key analysis, on the level-2 load.
const LOADS = [{ id: 'file', env: { RC_FILE: 'shell' } }, { id: 'level2', env: { RC_LEVEL: '2', RC_KEYS: '1' } }];
const POWERS = ['high-performance', 'low-power'];

for (const l of LOADS) for (const pw of POWERS) for (let k = 1; k <= reps; k++) {
  const out = path.join(dir, `${l.id}-${pw}-rep${k}.json`);
  if (fs.existsSync(out)) { console.log(`${path.basename(out)} done already`); continue; }
  const r = spawnSync(process.execPath, ['bench/probe/run.mjs', 'bench/renderer/compare.entry.ts'], {
    cwd: REPO, encoding: 'utf8', maxBuffer: 1 << 28,
    env: { ...process.env, ...pcEnv, ...l.env, RC_POWER: pw, RC_FRAMES: '60' },
  });
  const i = (r.stdout ?? '').indexOf('{\n');
  let j = null;
  try { j = JSON.parse(r.stdout.slice(i)); } catch { /* below */ }
  if (!j || j.error) { fs.writeFileSync(out.replace(/\.json$/, '.FAILED.txt'), `${r.stdout}\n---\n${r.stderr}`.slice(-20000)); console.log(`${path.basename(out)} FAILED`); continue; }
  fs.writeFileSync(out, JSON.stringify(j));
  console.log(`${path.basename(out)} ok shls mean ${j.result.msPerFrame.shls} pc ${j.result.msPerFrame.playcanvas}`);
}

// Summary: per (load, GPU, renderer), median and quartiles of the run means.
const q = (a, p) => { const s = [...a].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(p * s.length))]; };
const summary = [];
for (const l of LOADS) for (const pw of POWERS) {
  const runs = fs.readdirSync(dir).filter((f) => f.startsWith(`${l.id}-${pw}-rep`) && f.endsWith('.json')).map((f) => JSON.parse(fs.readFileSync(path.join(dir, f), 'utf8')).result);
  if (!runs.length) continue;
  const row = { load: l.id, power: pw, engineVersion: runs[0].engineVersion ?? pcv ?? '2.21.4', adapter: runs[0].adapter, runs: runs.length, splats: runs[0].splats, visible: runs[0].visible, psnr: runs.map((r) => r.psnrShlsVsPlayCanvas), keys: runs[0].keys ?? null };
  row.projected = runs[0].projected;
  for (const who of ['shls', 'playcanvas']) {
    const m = runs.map((r) => r.msPerFrame[who]);
    row[who] = { runs: m.length, median: +q(m, 0.5).toFixed(2), q1: +q(m, 0.25).toFixed(2), q3: +q(m, 0.75).toFixed(2), runMeans: m };
  }
  summary.push(row);
}
const dest = path.join(REPO, 'bench', 'results', 'paper', 'results', `renderer-timing${pcv ? `-pc${pcv}` : ''}-${date}.json`);
fs.writeFileSync(dest, JSON.stringify({ date, rawDir: path.relative(REPO, dir), summary }, null, 1));
console.log(JSON.stringify(summary, null, 1));

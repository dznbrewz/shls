// The GPU runs added for paper 07 on 2026-12-04, one after another, nothing
// else running. Each job is skipped if its result already exists, so the
// queue can be resumed. Log: papers/07-shls-own-stack/results/gpu-queue/run-log.txt
//
//   node bench/steps/run-gpu-queue.mjs [filter]
//
// Jobs:
//   fast   PlayCanvas 2.22.6, error mode and distance mode, standing still in
//          every town on a 1000 Mbit/s, 20 ms link: is error mode's deficit at
//          100 Mbit/s the link (it fetches 1.2-1.7x the bytes) or its choices?
//   mount  PlayCanvas 2.23.3 through engine-mount.ts (SHLS_MOUNT=standalone),
//          all 12 rows of Table 2: does the published mount reproduce the
//          host mount's numbers?
//   street PlayCanvas 2.23.3 (as Table 2) on the walkable `street` path
//   timing renderer timing at today's code against 2.23.3 and 2.21.4
//          (run-timing.mjs, 5 runs each)
//   stream SHLS's renderer streaming, occlusion skip off and on (run-stream-timing.mjs)

import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

const REPO = process.cwd();
const filter = process.argv[2] ?? '';
const PCV = process.env.IQ_PCV ?? 'pcv';
const pc = (v) => path.join(PCV, v, 'node_modules', 'playcanvas', 'build', 'playcanvas', 'src', 'index.js');
const SCENES = ['la-sarraz', 'aix', 'la-filature', 'muggia'];
const PATHS = ['static', 'turn', 'drive'];
const LOG = path.join(REPO, 'bench', 'results', 'paper', 'results', 'gpu-queue', 'run-log.txt');
fs.mkdirSync(path.dirname(LOG), { recursive: true });
const log = (s) => { fs.appendFileSync(LOG, `${new Date().toISOString()} ${s}\n`); console.log(s); };

const ENGINE = 'bench/engine-loop/loop.entry.ts';
const engRes = (s, p, net, tag) => path.join(REPO, 'bench', 'results', 'engine-loop', `${s}.${p}.${net.replace(/:/g, '-')}.${tag}.json`);
const jobs = [];
for (const s of SCENES) for (const [tag, extra] of [['fast-pc2226err', { SHLS_LODMODE: 'error' }], ['fast-pc2226dist', {}]]) {
  jobs.push({ group: 'fast', name: `${tag}.${s}`, out: engRes(s, 'static', 'cold:1000:20', tag), cmd: ['bench/probe/run.mjs', ENGINE], env: { SHLS_SCENE: s, SHLS_PATH: 'static', SHLS_NET: 'cold:1000:20', SHLS_TAG: tag, PROBE_PLAYCANVAS: pc('2.22.6'), IQ_W: '384', ...extra } });
}
for (const s of SCENES) for (const p of PATHS) {
  jobs.push({ group: 'mount', name: `standalone.${s}.${p}`, out: engRes(s, p, 'cold:100:20', 'standalone-pc2233'), cmd: ['bench/probe/run.mjs', ENGINE], env: { SHLS_SCENE: s, SHLS_PATH: p, SHLS_NET: 'cold:100:20', SHLS_TAG: 'standalone-pc2233', SHLS_MOUNT: 'standalone', PROBE_PLAYCANVAS: pc('2.23.3'), IQ_W: '384' } });
}
for (const s of SCENES) {
  jobs.push({ group: 'street', name: `street.${s}`, out: engRes(s, 'street', 'cold:100:20', 'street-pc2233'), cmd: ['bench/probe/run.mjs', ENGINE], env: { SHLS_SCENE: s, SHLS_PATH: 'street', SHLS_NET: 'cold:100:20', SHLS_TAG: 'street-pc2233', PROBE_PLAYCANVAS: pc('2.23.3'), IQ_W: '384' } });
}
const today = new Date().toISOString().slice(0, 10);
const timingOut = (v) => path.join(REPO, 'bench', 'results', 'paper', 'results', `renderer-timing${v ? `-pc${v}` : ''}-${today}.json`);
jobs.push({ group: 'timing', name: 'timing-2.23.3', out: timingOut('2.23.3'), cmd: ['bench/renderer/run-timing.mjs', '5'], env: { TIMING_PCV: '2.23.3' } });
jobs.push({ group: 'timing', name: 'timing-2.21.4', out: timingOut(null), cmd: ['bench/renderer/run-timing.mjs', '5'], env: {} });
jobs.push({ group: 'stream', name: 'stream-timing', out: null, cmd: ['bench/renderer/run-stream-timing.mjs', 'high-performance'], env: {} });

const todo = jobs.filter((j) => j.group.includes(filter) || j.name.includes(filter));
log(`queue: ${todo.length} jobs${filter ? ` (filter ${filter})` : ''}`);
for (const [k, j] of todo.entries()) {
  if (j.out && fs.existsSync(j.out)) { log(`[${k + 1}/${todo.length}] ${j.name} done already`); continue; }
  const t0 = Date.now();
  const r = spawnSync(process.execPath, j.cmd, { cwd: REPO, env: { ...process.env, ...j.env }, encoding: 'utf8', maxBuffer: 1 << 28 });
  const ok = r.status === 0 && (!j.out || fs.existsSync(j.out));
  log(`[${k + 1}/${todo.length}] ${j.name} ${ok ? 'ok' : 'FAILED'} ${Math.round((Date.now() - t0) / 1000)} s ${Object.entries(j.env).map(([a, b]) => `${a}=${b}`).join(' ')} node ${j.cmd.join(' ')}`);
  if (!ok) fs.writeFileSync(LOG.replace('run-log.txt', `${j.name}.FAILED.txt`), `${r.stdout}\n----\n${r.stderr}`);
}
log('queue done');

// Image-quality runs for paper 07: every town x path x system, plus a full-detail
// reference per renderer family, frames captured at fixed path times.
//
//   node bench/image-quality/run-all.mjs [filter] [--rep N] [--refs-only|--no-refs]
//
// filter: a substring matched against "<scene>.<path>.<contender>", e.g. "muggia.static".
// Frames:  rendering/probe/webgpu/out/iq/<W>/<scene>/<path>/<contender>[-rN]/tSSS.ss.png
// Results: bench/results/image-quality/<W>/<scene>.<path>.<contender>[.rN].json
//          (the harness's own JSON result, verbatim, plus the env it ran with)
//
// The other PlayCanvas releases are bundled from side installs (PROBE_PLAYCANVAS),
// never by editing package.json:  npm install playcanvas@<v> in pcv/<v>.

import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

const REPO = process.cwd();
const W = process.env.IQ_W ?? '960';
const PCV = process.env.IQ_PCV ?? 'pcv';
const args = process.argv.slice(2);
const filter = args.find((a) => !a.startsWith('--') && !/^\d+$/.test(a)) ?? '';
const rep = Number(args[args.indexOf('--rep') + 1] ?? 0) || 0;
const refsOnly = args.includes('--refs-only');
const noRefs = args.includes('--no-refs');

const SCENES = ['la-sarraz', 'aix', 'la-filature', 'muggia'];
export const CAPTURE = {
  static: [0.5, 1, 2, 5, 10, 20, 29.98],
  turn: [0.5, 1, 2, 5, 10, 10.5, 11, 12, 15, 20, 24.98],
  drive: [0.5, 1, 2, 5, 10, 15, 20, 25, 30, 39.98],
};
// The same entry the repo's own playcanvas resolves to (exports '.' default.import).
const pcDir = (v) => path.join(PCV, v, 'node_modules', 'playcanvas', 'build', 'playcanvas', 'src', 'index.js');
const ENGINE = 'bench/engine-loop/loop.entry.ts';
const STREAM = 'bench/renderer/stream.entry.ts';
const SREF = 'bench/image-quality/shls-ref.entry.ts';

// Streamed contenders: the same five configurations as Table 2.
const STREAMED = [
  { id: 'shls', entry: STREAM, env: (s, p) => ({ ST_SCENE: s, ST_PATH: p, ST_NET: 'cold:100:20' }), cap: 'ST' },
  // Ablation: SHLS with the occlusion row in selection, as deployed (ST_OCCSEL).
  { id: 'shls-occsel', entry: STREAM, env: (s, p) => ({ ST_SCENE: s, ST_PATH: p, ST_NET: 'cold:100:20', ST_OCCSEL: '1' }), cap: 'ST' },
  { id: 'pc2214', entry: ENGINE, env: (s, p) => ({ SHLS_SCENE: s, SHLS_PATH: p, SHLS_NET: 'cold:100:20' }), cap: 'SHLS' },
  { id: 'pc2226dist', entry: ENGINE, env: (s, p) => ({ SHLS_SCENE: s, SHLS_PATH: p, SHLS_NET: 'cold:100:20', PROBE_PLAYCANVAS: pcDir('2.22.6') }), cap: 'SHLS' },
  { id: 'pc2226err', entry: ENGINE, env: (s, p) => ({ SHLS_SCENE: s, SHLS_PATH: p, SHLS_NET: 'cold:100:20', SHLS_LODMODE: 'error', PROBE_PLAYCANVAS: pcDir('2.22.6') }), cap: 'SHLS' },
  { id: 'pc2233', entry: ENGINE, env: (s, p) => ({ SHLS_SCENE: s, SHLS_PATH: p, SHLS_NET: 'cold:100:20', PROBE_PLAYCANVAS: pcDir('2.23.3') }), cap: 'SHLS' },
];
// References: each renderer family's own full-detail picture at the same poses.
// Engine: nothing paces the network, a budget above every town's finest level,
// and a level distance so large every node asks for its finest; 20 s to settle
// at the first pose before the path starts. Every capture records the no-cover
// score of that frame, which must be 0 (checked in metrics.py, not assumed).
const ENGINE_REF = (s, p) => ({ SHLS_SCENE: s, SHLS_PATH: p, SHLS_NET: 'warm', SHLS_BUDGET: '40000000', SHLS_LODBASE: '1000000', SHLS_T0: '20' });
const REFS = [
  { id: 'ref-shls', entry: SREF, env: (s, p) => ({ ST_SCENE: s, ST_PATH: p }), cap: 'ST' },
  { id: 'ref-pc2214', entry: ENGINE, env: ENGINE_REF, cap: 'SHLS' },
  { id: 'ref-pc2226', entry: ENGINE, env: (s, p) => ({ ...ENGINE_REF(s, p), PROBE_PLAYCANVAS: pcDir('2.22.6') }), cap: 'SHLS' },
  { id: 'ref-pc2233', entry: ENGINE, env: (s, p) => ({ ...ENGINE_REF(s, p), PROBE_PLAYCANVAS: pcDir('2.23.3') }), cap: 'SHLS' },
];

const jobs = [];
for (const scene of SCENES) {
  for (const p of Object.keys(CAPTURE)) {
    const list = refsOnly ? REFS : noRefs ? STREAMED : [...STREAMED, ...(rep === 0 ? REFS : [])];
    for (const c of list) {
      const key = `${scene}.${p}.${c.id}`;
      if (filter && !key.includes(filter)) continue;
      jobs.push({ scene, p, c, key });
    }
  }
}

const resDir = path.join(REPO, 'bench', 'results', 'image-quality', W);
fs.mkdirSync(resDir, { recursive: true });
console.log(`${jobs.length} runs at width ${W}${rep ? `, repeat ${rep}` : ''}`);
for (const [i, { scene, p, c, key }] of jobs.entries()) {
  const suffix = rep ? `-r${rep}` : '';
  const outJson = path.join(resDir, `${key}${rep ? `.r${rep}` : ''}.json`);
  if (fs.existsSync(outJson)) { console.log(`[${i + 1}/${jobs.length}] ${key} done already`); continue; }
  const env = {
    ...c.env(scene, p),
    IQ_W: W,
    [`${c.cap}_CAPTURE`]: CAPTURE[p].join(','),
    [`${c.cap}_CAPTURE_DIR`]: `iq/${W}/${scene}/${p}/${c.id}${suffix}`,
    [`${c.cap}_TAG`]: `iq${W}-${c.id}${suffix}`,
  };
  const t0 = Date.now();
  const r = spawnSync(process.execPath, ['bench/probe/run.mjs', c.entry], { cwd: REPO, env: { ...process.env, ...env }, encoding: 'utf8', maxBuffer: 1 << 28 });
  const text = r.stdout ?? '';
  const start = text.indexOf('{\n');
  let parsed = null;
  try { parsed = JSON.parse(text.slice(start)); } catch { /* recorded below */ }
  const ok = parsed && !parsed.error && r.status === 0;
  const record = { key, contender: c.id, scene, path: p, width: Number(W), rep, env, exit: r.status, wallS: (Date.now() - t0) / 1000, ok, harness: parsed, stderrTail: ok ? undefined : (r.stderr ?? '').slice(-2000) };
  if (ok) fs.writeFileSync(outJson, JSON.stringify(record, null, 1));
  else fs.writeFileSync(outJson.replace(/\.json$/, '.FAILED.json'), JSON.stringify(record, null, 1));
  console.log(`[${i + 1}/${jobs.length}] ${key} ${ok ? 'ok' : 'FAILED'} ${record.wallS.toFixed(0)} s`);
}

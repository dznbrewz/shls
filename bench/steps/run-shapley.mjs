// Paper 07: an order-free split of the margin between PlayCanvas 2.23.3 (Table 3)
// and SHLS, by Shapley values over six changes, all on the bundle Table 3
// streamed (dense coarse level), at three limits on what SHLS may hold.
//
//   node bench/steps/run-shapley.mjs run [filter]   the runs (resumable)
//   node bench/steps/run-shapley.mjs table          the shares
//
// The six changes ("players"):
//   U  the engine fetches a node's target level directly (lodUnderfillLimit 0)
//   K  2 files in flight instead of 6
//   R  SHLS's runtime instead of the engine's loading machinery, with the
//      engine's rule (distance bands), order and requests
//   O  fetch by error removed per splat instead of the engine's order
//   G  one round trip per file instead of the engine's requests
//   A  screen-space error instead of distance bands
// Value of a set S: without R, the engine run with U and K as in S (O, G and A
// do not exist there and change nothing); with R, the SHLS runtime run with K,
// O, G and A as in S (it always fetches the target level directly, so U
// changes nothing there). The empty set is Table 3's 2.23.3 run, the full set
// SHLS. A player's share is its Shapley value of log(error-seconds) reduction
// over log(empty / full), averaged over all 720 orders, per scenario.
//
// Pools: p15 = 1.5x the budget + 8 pages, whole files (the renderer's pool,
// Table 3's "pool"); p10 = the budget + 8 pages (about the engine's memory);
// none = no limit (Table 3's "no pool").

import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { eng, sim } from './run-steps.mjs';

const REPO = process.cwd();
const mode = process.argv[2] ?? 'table';
const filter = process.argv[3] ?? '';
const PCV = process.env.IQ_PCV ?? 'pcv';
const PC2233 = path.join(PCV, '2.23.3', 'node_modules', 'playcanvas', 'build', 'playcanvas', 'src', 'index.js');
const SCENES = ['la-sarraz', 'aix', 'la-filature', 'muggia'];
const PATHS = ['static', 'turn', 'drive'];
const POOLS = { p15: '1.5', p10: '1.0', none: null };
const PLAYERS = ['U', 'K', 'R', 'O', 'G', 'A'];

// engine configurations on the bundle as on disk; 'a' is the step table's (a)
const ENGINE = {
  '': eng('a', () => ({})),
  U: eng('su', () => ({ SHLS_UNDERFILL: '0' })),
  K: eng('sk', () => ({ SHLS_CONC: '2' })),
  UK: eng('suk', () => ({ SHLS_UNDERFILL: '0', SHLS_CONC: '2' })),
};
const simCfg = (pool, k, o, g, a) => sim(`sh-${pool}-k${k ? 2 : 6}-o${o ? 'v' : 'e'}-g${g ? 'f' : 's'}-a${a ? 'e' : 's'}`, () => ({
  SIM_INFLIGHT: k ? '2' : '6',
  ...(o ? {} : { SIM_ORDER: 'engine' }),
  ...(g ? {} : { SIM_GRAN: 'split' }),
  ...(a ? {} : { SIM_ALLOC: 'scale' }),
  ...(POOLS[pool] ? { SIM_POOL: POOLS[pool] } : {}),
}));

const configFor = (pool, S) => {
  if (!S.has('R')) return ENGINE[(S.has('U') ? 'U' : '') + (S.has('K') ? 'K' : '')];
  return simCfg(pool, S.has('K'), S.has('O'), S.has('G'), S.has('A'));
};
const fileOf = (c, s, p) => path.join(REPO, 'bench', 'results', c.dir, c.file(s, p, c.env(s, p)));

function allConfigs() {
  const m = new Map();
  for (const c of Object.values(ENGINE)) m.set(c.tag, c);
  for (const pool of Object.keys(POOLS)) for (let bits = 0; bits < 16; bits++) {
    const c = simCfg(pool, bits & 1, bits & 2, bits & 4, bits & 8);
    m.set(c.tag, c);
  }
  return [...m.values()];
}

if (mode === 'run') {
  const jobs = [];
  for (const c of allConfigs()) for (const s of SCENES) for (const p of PATHS) {
    const key = `${c.tag}.${s}.${p}`;
    if (!filter || key.includes(filter)) jobs.push({ c, s, p, key });
  }
  // engine runs first: they are the slow ones
  jobs.sort((x, y) => (x.c.dir === y.c.dir ? 0 : x.c.dir === 'engine-loop' ? -1 : 1));
  const log = path.join(REPO, 'bench', 'results', 'paper', 'results', 'step-table', 'shapley-run-log.txt');
  fs.mkdirSync(path.dirname(log), { recursive: true });
  console.log(`${jobs.length} runs`);
  for (const [i, { c, s, p, key }] of jobs.entries()) {
    const env = { ...c.env(s, p), ...(c.dir === 'engine-loop' ? { PROBE_PLAYCANVAS: PC2233 } : {}) };
    const out = fileOf(c, s, p);
    if (fs.existsSync(out)) continue;
    const t0 = Date.now();
    const r = spawnSync(process.execPath, ['bench/probe/run.mjs', c.entry], { cwd: REPO, env: { ...process.env, ...env }, encoding: 'utf8', maxBuffer: 1 << 28 });
    const ok = r.status === 0 && fs.existsSync(out);
    if (!ok) fs.writeFileSync(out.replace(/\.json$/, '.FAILED.txt'), `${r.stdout ?? ''}\n---\n${r.stderr ?? ''}`.slice(-20000));
    fs.appendFileSync(log, `${new Date().toISOString()} ${key} ${ok ? 'ok' : 'FAILED'} ${((Date.now() - t0) / 1000).toFixed(0)}s ${Object.entries(env).map(([k, v]) => `${k}=${v}`).join(' ')} node bench/probe/run.mjs ${c.entry}\n`);
    console.log(`[${i + 1}/${jobs.length}] ${key} ${ok ? 'ok' : 'FAILED'} ${((Date.now() - t0) / 1000).toFixed(0)} s`);
  }
} else {
  const score = (c, s, p) => {
    const j = JSON.parse(fs.readFileSync(fileOf(c, s, p), 'utf8'));
    return c.dir === 'engine-loop' ? j.shlsScoreNoCover.errSeconds : j.errSeconds;
  };
  const perms = [];
  const permute = (arr, pre) => { if (!arr.length) perms.push(pre); else arr.forEach((x, i) => permute([...arr.slice(0, i), ...arr.slice(i + 1)], [...pre, x])); };
  permute(PLAYERS, []);
  const med = (a) => { const b = [...a].sort((u, v) => u - v); return b.length % 2 ? b[(b.length - 1) / 2] : (b[b.length / 2 - 1] + b[b.length / 2]) / 2; };
  const OUT = path.join(REPO, 'bench', 'results', 'paper', 'results', 'step-table');
  const rows = [['pool', 'scene', 'path', 'empty', 'full', ...PLAYERS.map((x) => `share_${x}`)].join(',')];
  const claims = [];
  for (const pool of Object.keys(POOLS)) {
    const shares = Object.fromEntries(PLAYERS.map((x) => [x, []]));
    const totals = [];
    for (const s of SCENES) for (const p of PATHS) {
      const memo = new Map();
      const v = (S) => { const k = [...S].sort().join(''); if (!memo.has(k)) memo.set(k, Math.log(score(configFor(pool, S), s, p))); return memo.get(k); };
      const phi = Object.fromEntries(PLAYERS.map((x) => [x, 0]));
      for (const order of perms) {
        const S = new Set();
        for (const x of order) { const before = v(S); S.add(x); phi[x] += (before - v(S)) / perms.length; }
      }
      const total = v(new Set()) - v(new Set(PLAYERS));
      totals.push(Math.exp(total));
      for (const x of PLAYERS) shares[x].push(phi[x] / total);
      rows.push([pool, s, p, Math.exp(v(new Set())).toFixed(3), Math.exp(v(new Set(PLAYERS))).toFixed(3), ...PLAYERS.map((x) => (phi[x] / total).toFixed(3))].join(','));
    }
    claims.push(`${pool}: empty/full ${Math.min(...totals).toFixed(2)} to ${Math.max(...totals).toFixed(2)}; ` +
      PLAYERS.map((x) => `${x} median ${med(shares[x]).toFixed(2)} (${Math.min(...shares[x]).toFixed(2)} to ${Math.max(...shares[x]).toFixed(2)})`).join('; '));
  }
  fs.writeFileSync(path.join(OUT, 'shapley.csv'), rows.join('\n') + '\n');
  fs.writeFileSync(path.join(OUT, 'shapley-claims.txt'), claims.join('\n') + '\n');
  console.log(claims.join('\n'));
}

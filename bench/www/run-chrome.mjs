// SHLS in a real browser: the minimal viewer (viewer.ts) in headed Chrome on
// WebGPU, flying a bench path through the modelled link, scored with the same
// on-screen error code as the Node benches (but integrated over wall time).
//
//   node bench/www/run-chrome.mjs <scene> <path> [reps=5] [mbps=100] [rttMs=20]
//
// Serves the repository's public/ folder (the bundles) and this folder from
// http://localhost:<port>, bundles viewer.ts with esbuild, and opens Chrome
// with the three flags that give it a real WebGPU adapter on Windows:
// --enable-unsafe-webgpu --ignore-gpu-blocklist --use-angle=default. Headless
// Chrome has no WebGPU here. Each rep is a fresh browser (fetches use
// cache: no-store, so every rep starts cold). Results:
//   bench/results/chrome/<scene>.<path>.<mbps>-<rtt>.<default|high>.rep<k>.json

import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { createRequire } from 'node:module';

const REPO = process.cwd();
const require = createRequire(path.join(REPO, 'package.json'));
const here = path.join(REPO, 'shls', 'bench', 'www');
const [scene = 'muggia', pathId = 'static', repsS = '5', mbps = '100', rtt = '20'] = process.argv.slice(2);
const reps = Number(repsS);

// esbuild from the repository's dependencies, or from pnpm's store when it is
// only a transitive dependency there.
const findEsbuild = () => {
  try { return require('esbuild'); } catch { /* not a direct dependency */ }
  const store = path.join(REPO, 'node_modules', '.pnpm');
  const dir = fs.existsSync(store) && fs.readdirSync(store).find((d) => d.startsWith('esbuild@'));
  if (!dir) throw new Error('esbuild not found: run npm install');
  return require(path.join(store, dir, 'node_modules', 'esbuild'));
};
const esbuild = findEsbuild();
await esbuild.build({ entryPoints: [path.join(here, 'viewer.ts')], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(here, 'dist', 'viewer.js'), logLevel: 'warning' });

const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json', '.webp': 'image/webp', '.gz': 'application/gzip' };
const server = http.createServer((req, res) => {
  const u = decodeURIComponent(new URL(req.url, 'http://x').pathname);
  const file = u.startsWith('/www/') ? path.join(here, u.slice(5)) : path.join(REPO, 'public', u);
  if (!file.startsWith(here) && !file.startsWith(path.join(REPO, 'public'))) { res.writeHead(403).end(); return; }
  fs.readFile(file, (e, body) => {
    if (e) { res.writeHead(404).end(); return; }
    res.writeHead(200, { 'Content-Type': TYPES[path.extname(file)] ?? 'application/octet-stream', 'Cache-Control': 'no-store' });
    res.end(body);
  });
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const port = server.address().port;

const { chromium } = require('@playwright/test');
const outDir = path.join(REPO, 'bench', 'results', 'chrome');
fs.mkdirSync(outDir, { recursive: true });
for (let k = 1; k <= reps; k++) {
  // CHROME_GPU=high adds --force_high_performance_gpu (Windows Chrome otherwise ignores
  // powerPreference and takes the integrated GPU); the result file is tagged with it.
  const gpuPick = process.env.CHROME_GPU === 'high' ? 'high' : 'default';
  const out = path.join(outDir, `${scene}.${pathId}.${mbps}-${rtt}.${gpuPick}.rep${k}.json`);
  if (fs.existsSync(out)) { console.log(`${path.basename(out)} done already`); continue; }
  const browser = await chromium.launch({ headless: false, channel: process.env.CHROME_CHANNEL || undefined, args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist', '--use-angle=default', ...(gpuPick === 'high' ? ['--force_high_performance_gpu'] : [])] });
  const page = await browser.newPage({ viewport: { width: 1280, height: 720 } });
  const url = `http://localhost:${port}/www/viewer.html?scene=${scene}&path=${pathId}&bench=1&mbps=${mbps}&rtt=${rtt}&w=1280&h=720`;
  await page.goto(url);
  const r = await page.waitForFunction(() => window.__shlsBench, null, { timeout: 180_000, polling: 500 }).then((h) => h.jsonValue());
  const version = browser.version();
  await browser.close();
  fs.writeFileSync(out, JSON.stringify({ ...r, browserVersion: version, url, date: new Date().toISOString() }));
  console.log(`${path.basename(out)} ${r.error ? `ERROR ${r.error.slice(0, 300)}` : `errSeconds ${r.errSeconds} cover ${r.coverT} p50 ${r.frameMs.p50} p99 ${r.frameMs.p99} >50ms ${r.frameMs.over50}`}`);
}
server.close();

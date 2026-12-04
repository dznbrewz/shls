// Run a rendering probe on REAL WebGPU (Dawn, node) — see shim.mjs for why.
//
//   node bench/probe/run.mjs <entry.ts>            e.g. splat-scale.entry.ts
//
// Bundles the entry (and the SHLS modules it imports, and playcanvas) with esbuild for node, installs the WebGPU shim, imports the
// bundle, calls its default export with the probe context, prints the JSON
// result. Pictures land in bench/probe/out/.

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { installWebGpuShim, makeCanvas, readback } from './shim.mjs';
import { encodePng } from './png.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '../..');
const entryArg = process.argv[2];
if (!entryArg) {
  console.error('usage: node bench/probe/run.mjs <entry.ts>');
  process.exit(2);
}
const entry = path.isAbsolute(entryArg) ? entryArg : fs.existsSync(path.resolve(entryArg)) ? path.resolve(entryArg) : path.join(here, entryArg);

const require = createRequire(path.join(root, 'package.json'));
const esbuild = require('esbuild');

const outDir = path.join(here, 'out');
fs.mkdirSync(outDir, { recursive: true });
const bundlePath = path.join(os.tmpdir(), `shls-webgpu-probe-${process.pid}.mjs`);

await esbuild.build({
  entryPoints: [entry],
  bundle: true,
  format: 'esm',
  platform: 'node',
  target: 'es2022',
  outfile: bundlePath,
  // PROBE_PLAYCANVAS=<dir of an installed playcanvas package>: bundle that engine
  // instead of the repo's, so another release can be measured without touching
  // package.json or the lockfile (paper 07's engine comparison, 2.22.6 / 2.23.3).
  alias: { ...(process.env.PROBE_PLAYCANVAS ? { playcanvas: process.env.PROBE_PLAYCANVAS } : {}) },
  logLevel: 'warning',
});

await installWebGpuShim();
const errors = [];
const origError = console.error.bind(console);
console.error = (...args) => {
  errors.push(args.map(String).join(' ').slice(0, 400));
  origError(...args);
};

// Image decoding for textured GLBs: node has no createImageBitmap or Image.
// sharp is loaded only when a probe decodes an image.
let sharp = null;
const ctx = {
  makeCanvas,
  readback,
  savePng(name, rgba, width, height) {
    fs.writeFileSync(path.join(outDir, `${name}.png`), encodePng(rgba, width, height));
  },
  async decodeImage(bytes) {
    sharp ??= require('sharp');
    const { data, info } = await sharp(Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength)).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
    return { width: info.width, height: info.height, rgba: new Uint8Array(data.buffer, data.byteOffset, data.byteLength) };
  },
};

let code = 0;
try {
  const mod = await import(pathToFileURL(bundlePath).href);
  const t0 = performance.now();
  const result = await mod.default(ctx);
  console.log(JSON.stringify({ entry: path.basename(entry), ms: Math.round(performance.now() - t0), result, consoleErrors: errors.slice(0, 20) }, null, 2));
} catch (e) {
  console.log(JSON.stringify({ entry: path.basename(entry), error: String(e?.stack ?? e), consoleErrors: errors.slice(0, 20) }, null, 2));
  code = 1;
} finally {
  fs.rmSync(bundlePath, { force: true });
}
// Dawn keeps the event loop alive; the result is printed, so leave.
process.exit(code);

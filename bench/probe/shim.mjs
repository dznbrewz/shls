// Real WebGPU in Node, for PlayCanvas: Dawn's node bindings plus the handful
// of browser globals the engine reads while it creates a device and runs.
//
// WHY THIS EXISTS. No browser this machine can launch exposes a usable
// `navigator.gpu`, so every WebGPU question was marked "owed
// until Chrome answers it". Dawn is the WebGPU implementation inside Chrome,
// and `webgpu` (dawn-gpu/node-webgpu) ships it as a node addon. On this box it
// drives the Intel iGPU through D3D12 with timestamp queries available. So the
// splat renderer's WebGPU path (the compute projector, GPU sort, WGSL
// shaders, render-pass timings) can be run and read back here.
//
// What it is not: Chrome. There is no compositor, no swap chain pacing, no
// page. A fps number from here is a GPU-work number, not a frame-rate claim.
//
// Must run BEFORE playcanvas is imported: the engine samples `navigator` for
// platform detection at module load.

import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');

/** Resolve the dawn addon through the pnpm store; it is a transitive
 *  dependency (of @playcanvas/splat-transform), not a direct one. */
async function loadDawn() {
  const req = createRequire(path.join(root, 'package.json'));
  const candidates = [
    () => req.resolve('webgpu'),
    () => path.join(root, 'node_modules/.pnpm/webgpu@0.4.0/node_modules/webgpu/index.js'),
  ];
  for (const c of candidates) {
    try {
      const p = c();
      return await import(`file:///${p.replace(/\\/g, '/')}`);
    } catch { /* next */ }
  }
  throw new Error('webgpu (dawn node bindings) not found in node_modules/.pnpm');
}

/** The part of GPUCanvasContext PlayCanvas uses: configure + getCurrentTexture. */
class OffscreenWebGpuContext {
  constructor(canvas) {
    this.canvas = canvas;
    this.config = null;
    this.texture = null;
  }
  configure(config) {
    this.config = config;
    this.texture?.destroy();
    this.texture = null;
  }
  unconfigure() {
    this.config = null;
  }
  getCurrentTexture() {
    const { canvas, config } = this;
    if (!this.texture || this.texture.width !== canvas.width || this.texture.height !== canvas.height) {
      this.texture?.destroy();
      this.texture = config.device.createTexture({
        size: [canvas.width, canvas.height],
        format: config.format,
        // COPY_SRC so the probe can read the frame back.
        usage: config.usage | GPUTextureUsage.COPY_SRC,
        viewFormats: config.viewFormats,
      });
    }
    return this.texture;
  }
}

export function makeCanvas(width, height) {
  let ctx = null;
  return {
    width,
    height,
    clientWidth: width,
    clientHeight: height,
    style: {},
    getContext(type) {
      if (type !== 'webgpu') return null;
      ctx ??= new OffscreenWebGpuContext(this);
      return ctx;
    },
    addEventListener() {},
    removeEventListener() {},
    getBoundingClientRect() {
      return { left: 0, top: 0, x: 0, y: 0, width, height, right: width, bottom: height };
    },
    setAttribute() {},
    getAttribute() { return null; },
  };
}

/**
 * Read the last presented frame as RGBA8, top row first. Waits for the queue,
 * so call it after the frame you want has been submitted (inside or after a
 * `postrender`).
 */
export async function readback(device) {
  const wgpu = device.wgpu;
  const ctx = device.canvas.getContext('webgpu');
  const tex = ctx.texture;
  if (!tex) throw new Error('readback: nothing has been presented yet');
  const w = tex.width;
  const h = tex.height;
  await wgpu.queue.onSubmittedWorkDone();
  const bytesPerRow = Math.ceil((w * 4) / 256) * 256;
  const buf = wgpu.createBuffer({ size: bytesPerRow * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = wgpu.createCommandEncoder();
  enc.copyTextureToBuffer({ texture: tex }, { buffer: buf, bytesPerRow }, [w, h]);
  wgpu.queue.submit([enc.finish()]);
  await buf.mapAsync(GPUMapMode.READ);
  const src = new Uint8Array(buf.getMappedRange());
  const out = new Uint8Array(w * h * 4);
  const bgra = tex.format.startsWith('bgra');
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const s = y * bytesPerRow + x * 4;
      const d = (y * w + x) * 4;
      out[d] = src[s + (bgra ? 2 : 0)];
      out[d + 1] = src[s + 1];
      out[d + 2] = src[s + (bgra ? 0 : 2)];
      out[d + 3] = src[s + 3];
    }
  }
  buf.unmap();
  buf.destroy();
  return out;
}

/** Install Dawn as `navigator.gpu` and the DOM surface PlayCanvas touches. */
export async function installWebGpuShim() {
  const dawn = await loadDawn();
  Object.assign(globalThis, dawn.globals);
  const gpu = dawn.create([]);
  const g = globalThis;
  Object.defineProperty(g, 'navigator', {
    value: { userAgent: 'node-webgpu-probe', gpu, hardwareConcurrency: 4, maxTouchPoints: 0, language: 'en-US' },
    configurable: true,
    writable: true,
  });
  g.window = g;
  g.document = {
    baseURI: 'file:///',
    hidden: false,
    visibilityState: 'visible',
    body: { appendChild() {}, removeChild() {} },
    createElement: (tag) => (tag === 'canvas' ? makeCanvas(4, 4) : { style: {}, appendChild() {}, setAttribute() {} }),
    addEventListener() {},
    removeEventListener() {},
  };
  g.addEventListener = () => {};
  g.removeEventListener = () => {};
  g.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });
  g.devicePixelRatio = 1;
  g.location = { href: 'file:///', search: '' };
  g.requestAnimationFrame = (cb) => setTimeout(() => cb(performance.now()), 0);
  g.cancelAnimationFrame = (id) => clearTimeout(id);
  return { gpu };
}

// The typed surface a Node WebGPU probe entry is handed by run.mjs.
//
// An entry is `export default async function (ctx: WebGpuProbeContext)`, it
// builds its own PlayCanvas app on `ctx.makeCanvas`, and returns a JSON-able
// result. The GPU plumbing (Dawn, readback, PNG) stays in the .mjs side so
// the entries need no WebGPU type declarations.

import * as pc from 'playcanvas';

export interface WebGpuProbeContext {
  /** A canvas whose 'webgpu' context renders into an offscreen texture. */
  makeCanvas(width: number, height: number): HTMLCanvasElement;
  /** The last presented frame as RGBA8, top row first. */
  readback(device: pc.GraphicsDevice): Promise<Uint8Array>;
  /** Write `bench/probe/out/<name>.png`. */
  savePng(name: string, rgba: Uint8Array, width: number, height: number): void;
  /** Decode a PNG or JPEG to RGBA8, top row first. */
  decodeImage(bytes: Uint8Array): Promise<{ width: number; height: number; rgba: Uint8Array }>;
}

/**
 * Let the app load images (a GLB's textures, a PNG asset) in node: the
 * engine's image parser needs createImageBitmap or an Image element, so its
 * load decodes the bytes with ctx.decodeImage instead and its open makes the
 * texture from the pixels, with the options the handler passes (sRGB for a
 * base colour, linear for a normal map).
 */
export function enableImageDecode(app: pc.AppBase, ctx: WebGpuProbeContext): void {
  type Decoded = { width: number; height: number; rgba: Uint8Array };
  type LoadUrl = { load: string; original: string };
  const handler = app.loader.getHandler('texture') as unknown as {
    imgParser: {
      load(url: LoadUrl, callback: (err: string | null, data?: Decoded) => void, asset?: pc.Asset): void;
      open(url: string, data: Decoded, device: pc.GraphicsDevice, options?: Record<string, unknown>): pc.Texture;
    };
  };
  handler.imgParser.load = (url, callback, asset) => {
    const contents = (asset?.file as { contents?: ArrayBuffer } | undefined)?.contents;
    const bytes = contents ? Promise.resolve(contents) : fetch(url.load).then((r) => r.arrayBuffer());
    bytes
      .then((b) => ctx.decodeImage(new Uint8Array(b)))
      .then((img) => callback(null, img))
      .catch((e: unknown) => callback(String(e)));
  };
  handler.imgParser.open = (url, data, device, options = {}) =>
    new pc.Texture(device, { name: url, width: data.width, height: data.height, format: pc.PIXELFORMAT_RGBA8, mipmaps: true, levels: [data.rgba], ...options });
}

export interface ProbeApp {
  app: pc.AppBase;
  device: pc.GraphicsDevice;
  camera: pc.Entity;
}

/** A WebGPU app with the systems a splat probe needs. */
export async function createProbeApp(ctx: WebGpuProbeContext, width: number, height: number): Promise<ProbeApp> {
  const canvas = ctx.makeCanvas(width, height);
  const device = await pc.createGraphicsDevice(canvas, { deviceTypes: ['webgpu'], antialias: false });
  if (!device.isWebGPU) throw new Error(`expected a WebGPU device, got ${device.deviceType}`);
  const app = new pc.AppBase(canvas);
  const opts = new pc.AppOptions();
  opts.graphicsDevice = device;
  opts.componentSystems = [pc.RenderComponentSystem, pc.CameraComponentSystem, pc.LightComponentSystem, pc.GSplatComponentSystem];
  opts.resourceHandlers = [pc.TextureHandler, pc.GSplatHandler];
  app.init(opts);
  app.setCanvasResolution(pc.RESOLUTION_FIXED, width, height);
  const camera = new pc.Entity('probe-camera');
  camera.addComponent('camera', { clearColor: new pc.Color(0, 0, 0), fov: 60, nearClip: 0.1, farClip: 200 });
  app.root.addChild(camera);
  return { app, device, camera };
}

/** Resolve after `n` rendered frames. Needs `app.start()`. */
export function frames(app: pc.AppBase, n: number): Promise<void> {
  return new Promise((resolve) => {
    let count = 0;
    const onFrame = () => {
      if (++count < n) return;
      app.off('postrender', onFrame);
      resolve();
    };
    app.on('postrender', onFrame);
  });
}

/** Load an in-memory PLY as a unified gsplat entity. */
export async function addPlySplat(app: pc.AppBase, name: string, ply: ArrayBuffer): Promise<pc.Entity> {
  const url = URL.createObjectURL(new Blob([ply], { type: 'application/octet-stream' }));
  const asset = new pc.Asset(name, 'gsplat', { url, filename: `${name}.ply` });
  await new Promise<void>((resolve, reject) => {
    asset.once('error', (e: unknown) => reject(new Error(String(e))));
    asset.ready(() => resolve());
    app.assets.add(asset);
    app.assets.load(asset);
  });
  const entity = new pc.Entity(name);
  entity.addComponent('gsplat', { asset, unified: true });
  app.root.addChild(entity);
  return entity;
}

export interface SplatDesc {
  x: number; y: number; z: number;
  r: number; g: number; b: number;
  /** 0..1 */
  opacity: number;
  /** Standard deviations in metres. */
  sx: number; sy: number; sz: number;
  /** Rotation quaternion as the PLY stores it: w, x, y, z. Identity when absent. */
  rot?: [number, number, number, number];
}

/** Uncompressed binary PLY, the property layout the engine's PLY parser reads. */
export function buildPly(splats: readonly SplatDesc[]): ArrayBuffer {
  const props = ['x', 'y', 'z', 'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3'];
  const header = ['ply', 'format binary_little_endian 1.0', `element vertex ${splats.length}`, ...props.map((p) => `property float ${p}`), 'end_header', ''].join('\n');
  const headerBytes = new TextEncoder().encode(header);
  const body = new Float32Array(splats.length * props.length);
  const toDc = (c: number) => (c - 0.5) / 0.28209479;
  const logit = (o: number) => Math.log(Math.min(0.999, Math.max(0.001, o)) / (1 - Math.min(0.999, Math.max(0.001, o))));
  let k = 0;
  for (const s of splats) {
    body[k++] = s.x; body[k++] = s.y; body[k++] = s.z;
    body[k++] = toDc(s.r); body[k++] = toDc(s.g); body[k++] = toDc(s.b);
    body[k++] = logit(s.opacity);
    body[k++] = Math.log(s.sx); body[k++] = Math.log(s.sy); body[k++] = Math.log(s.sz);
    const r = s.rot ?? [1, 0, 0, 0];
    body[k++] = r[0]; body[k++] = r[1]; body[k++] = r[2]; body[k++] = r[3];
  }
  const out = new Uint8Array(headerBytes.length + body.byteLength);
  out.set(headerBytes, 0);
  out.set(new Uint8Array(body.buffer), headerBytes.length);
  return out.buffer;
}

/** Rec. 601 luma of pixel i. */
export function luma(px: Uint8Array, i: number): number {
  return 0.299 * px[i * 4] + 0.587 * px[i * 4 + 1] + 0.114 * px[i * 4 + 2];
}

export function psnr(a: Uint8Array, b: Uint8Array): number {
  let mse = 0;
  const n = a.length / 4;
  for (let i = 0; i < n; i++) {
    const d = luma(a, i) - luma(b, i);
    mse += d * d;
  }
  mse /= n;
  return mse <= 1e-9 ? 99 : 10 * Math.log10((255 * 255) / mse);
}

export function meanAbsDiff(a: Uint8Array, b: Uint8Array): number {
  let sum = 0;
  const n = a.length / 4;
  for (let i = 0; i < n; i++) sum += Math.abs(luma(a, i) - luma(b, i));
  return sum / n;
}

/** Mean SSIM over 8×8 windows (stride 4) on luma. Wang et al. 2004 constants. */
export function ssim(a: Uint8Array, b: Uint8Array, width: number, height: number): number {
  const C1 = (0.01 * 255) ** 2;
  const C2 = (0.03 * 255) ** 2;
  let total = 0;
  let windows = 0;
  for (let y = 0; y + 8 <= height; y += 4) {
    for (let x = 0; x + 8 <= width; x += 4) {
      let ma = 0, mb = 0, va = 0, vb = 0, cov = 0;
      for (let j = 0; j < 8; j++) {
        for (let i = 0; i < 8; i++) {
          const p = (y + j) * width + (x + i);
          ma += luma(a, p);
          mb += luma(b, p);
        }
      }
      ma /= 64;
      mb /= 64;
      for (let j = 0; j < 8; j++) {
        for (let i = 0; i < 8; i++) {
          const p = (y + j) * width + (x + i);
          const da = luma(a, p) - ma;
          const db = luma(b, p) - mb;
          va += da * da;
          vb += db * db;
          cov += da * db;
        }
      }
      va /= 63;
      vb /= 63;
      cov /= 63;
      total += ((2 * ma * mb + C1) * (2 * cov + C2)) / ((ma * ma + mb * mb + C1) * (va + vb + C2));
      windows++;
    }
  }
  return windows ? total / windows : 1;
}

/**
 * Take the app's frame loop over, one tick per `step()`. With `app.start()`
 * running free, a readback that awaits the GPU lets further frames render in
 * the meantime, which is fine for a still scene and wrong for a moving one:
 * the object keeps going while the picture is being read.
 */
export function holdFrames(): { step(n?: number): Promise<void>; release(): void } {
  const original = globalThis.requestAnimationFrame;
  let pending: FrameRequestCallback | null = null;
  globalThis.requestAnimationFrame = (cb: FrameRequestCallback): number => {
    pending = cb;
    return 1;
  };
  return {
    async step(n = 1) {
      for (let i = 0; i < n; i++) {
        for (let tries = 0; !pending && tries < 2000; tries++) await new Promise((r) => setTimeout(r, 1));
        const cb = pending;
        pending = null;
        if (!cb) throw new Error('holdFrames: no frame was scheduled');
        cb(performance.now());
      }
    },
    release() {
      globalThis.requestAnimationFrame = original;
      const cb = pending;
      pending = null;
      if (cb) original(cb);
    },
  };
}

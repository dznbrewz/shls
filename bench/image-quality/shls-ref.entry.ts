// SHLS's full-detail reference frames for the image-quality comparison (paper 07).
//
// The finest level of EVERY node is decoded and uploaded once, nothing streamed,
// and each capture pose of a path is drawn by the same renderer, camera, model
// transform, projection and draw settings as bench/renderer/stream.entry.ts.
// The renderer's own node-box frustum cull decides what is drawn, exactly as in
// the streamed run. `visible` per capture is read back from the renderer and
// checked against its capacity: a reference that ran out of room would be
// truncated, and is refused rather than saved.
//
//   ST_SCENE=muggia ST_PATH=static ST_CAPTURE=0.5,1,2 ST_CAPTURE_DIR=iq/x \
//     node bench/probe/run.mjs bench/image-quality/shls-ref.entry.ts

import fs from 'node:fs';
import path from 'node:path';
import * as pc from 'playcanvas';
import type { WebGpuProbeContext } from '../probe/context';
import { treeFromLodMeta, type LodMeta } from '../../src/runtime/tree';
import { decodeSog, sogImageFiles, type SogImages, type SogMeta } from '../../src/sog/decode';
import { packForPool } from '../../src/render/pack-pool';
import { ShlsSplatRenderer, type Slice } from '../../src/render/renderer';
import { SCENES, PATHS, VIEW, pose } from '../capture/paths.mjs';

const REPO = process.cwd();
const PUBLIC = path.join(REPO, 'public');
type SceneDef = { id: string; bundle: string; rotation: [number, number, number]; scale: number; streamedBudget: number; spawn: [number, number, number]; yaw: number };

export default async function shlsRef(ctx: WebGpuProbeContext) {
  const sceneId = process.env.ST_SCENE ?? 'muggia';
  const pathId = process.env.ST_PATH ?? 'static';
  const scene = (SCENES as Record<string, SceneDef>)[sceneId];
  if (!(PATHS as Record<string, unknown>)[pathId]) throw new Error(`unknown path ${pathId}`);
  const captureTimes = (process.env.ST_CAPTURE ?? '').split(',').filter(Boolean).map(Number);
  const captureDir = process.env.ST_CAPTURE_DIR ?? 'iq/shls-ref';
  fs.mkdirSync(path.join(REPO, 'bench', 'probe', 'out', captureDir), { recursive: true });

  const bundleDir = path.join(PUBLIC, path.dirname(scene.bundle));
  const tree = treeFromLodMeta(JSON.parse(fs.readFileSync(path.join(PUBLIC, scene.bundle), 'utf8')) as LodMeta);
  const L = tree.levels;

  // Level 0 is the finest. Every node that has it contributes one slice.
  const slices: Slice[] = [];
  const files = new Set<number>();
  let finestSplats = 0;
  for (let n = 0; n < tree.nodeCount; n++) {
    const k = n * L + 0;
    if (tree.file[k] < 0 || tree.count[k] <= 0) continue;
    slices.push({ file: tree.file[k], offset: tree.offset[k], count: tree.count[k], bounds: tree.bounds.subarray(n * 6, n * 6 + 6) });
    files.add(tree.file[k]);
    finestSplats += tree.count[k];
  }

  const decoded = new Map<number, Uint32Array<ArrayBuffer>>();
  let poolSplats = 0;
  for (const f of files) {
    const m = path.join(bundleDir, tree.fileUrls[f]);
    const meta = JSON.parse(fs.readFileSync(m, 'utf8')) as SogMeta;
    const img: Partial<SogImages> = {};
    for (const [role, name] of Object.entries(sogImageFiles(meta))) {
      if (!name) continue;
      const d = await ctx.decodeImage(new Uint8Array(fs.readFileSync(path.join(path.dirname(m), name))));
      (img as Record<string, unknown>)[role] = { data: d.rgba, width: d.width, height: d.height };
    }
    const packed = packForPool(decodeSog(meta, img as SogImages));
    decoded.set(f, packed);
    poolSplats += packed.length / 8;
  }

  // IQ_W: render width (default 384, the size every earlier result used).
  const W = Number(process.env.IQ_W ?? 384);
  const H = Math.round((W * VIEW.height) / VIEW.width);
  const pcDevice = await pc.createGraphicsDevice(ctx.makeCanvas(W, H), { deviceTypes: ['webgpu'], antialias: false, powerPreference: 'high-performance' } as never);
  const gpu = (pcDevice as unknown as { wgpu: GPUDevice }).wgpu;
  // A file is uploaded whole, so the pool holds every splat of every file that
  // carries a finest slice; one page of slack per file for page rounding.
  const renderer = new ShlsSplatRenderer(gpu, { capacity: poolSplats + files.size * 65536, capacityVisible: finestSplats, format: 'rgba8unorm' });
  for (const [f, packed] of decoded) if (!renderer.uploadFile(f, packed)) throw new Error(`upload failed for file ${f}`);
  decoded.clear();
  renderer.setShown(slices);

  const target = gpu.createTexture({ size: [W, H], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  const view = target.createView();
  const model = new pc.Mat4().setTRS(new pc.Vec3(), new pc.Quat().setFromEulerAngles(scene.rotation[0], scene.rotation[1], scene.rotation[2]), new pc.Vec3(scene.scale, scene.scale, scene.scale));
  const projM = new pc.Mat4().setPerspective(VIEW.fovYDeg, W / H, 0.3, 4000);

  const captures: Array<{ t: number; png: string; visible: number }> = [];
  for (const ct of captureTimes) {
    const { pos, fwd } = pose(scene, pathId, ct);
    const camView = new pc.Mat4().setLookAt(new pc.Vec3(pos[0], pos[1], pos[2]), new pc.Vec3(pos[0] + fwd[0], pos[1] + fwd[1], pos[2] + fwd[2]), pc.Vec3.UP).invert();
    const enc = gpu.createCommandEncoder();
    enc.beginRenderPass({ colorAttachments: [{ view, loadOp: 'clear', clearValue: { r: 0, g: 0, b: 0, a: 1 }, storeOp: 'store' }] }).end();
    renderer.encode(enc, view, {
      model: new Float32Array(model.data), view: new Float32Array(camView.data), proj: new Float32Array(projM.data),
      width: W, height: H, minDist: 0.3, maxDist: 4000, minPixelSize: 2, minContribution: 2, alphaClip: 1 / 255,
    });
    gpu.queue.submit([enc.finish()]);
    await gpu.queue.onSubmittedWorkDone();
    const visible = await renderer.readVisible();
    if (visible >= renderer.capacityVisible) throw new Error(`reference truncated at t=${ct}: ${visible} visible, capacity ${renderer.capacityVisible}`);

    const bpr = Math.ceil((W * 4) / 256) * 256;
    const rb = gpu.createBuffer({ size: bpr * H, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const e2 = gpu.createCommandEncoder();
    e2.copyTextureToBuffer({ texture: target }, { buffer: rb, bytesPerRow: bpr }, [W, H]);
    gpu.queue.submit([e2.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const src = new Uint8Array(rb.getMappedRange());
    const shot = new Uint8Array(W * H * 4);
    for (let y = 0; y < H; y++) shot.set(src.subarray(y * bpr, y * bpr + W * 4), y * W * 4);
    rb.unmap();
    rb.destroy();
    const name = `${captureDir}/t${ct.toFixed(2).padStart(6, '0')}`;
    ctx.savePng(name, shot, W, H);
    captures.push({ t: ct, png: `${name}.png`, visible });
  }
  renderer.destroy();
  return { contender: 'shls-reference', scene: sceneId, path: pathId, finestSplats, poolSplats, files: files.size, captures };
}

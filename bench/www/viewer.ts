// A minimal SHLS viewer: the runtime, the GPU SOG decoder and the renderer in a
// browser tab, on raw WebGPU, nothing else. It is also the browser harness for
// paper 07: with ?bench=1 it flies one of the bench's camera paths through a
// modelled link (the same processor-sharing model as the Node benches, run in
// wall time inside the page), scores every frame with the same on-screen error
// code, and leaves the result on window.__shlsBench.
//
//   viewer.html?index=/arena/muggia-sog/lod-meta.json&budget=9000000
//   viewer.html?scene=muggia&path=static&bench=1&mbps=100&rtt=20
//
// Query: index (lod-meta.json URL), budget (splats), scene (a bench scene id:
// gives index, placement, spawn and budget), path (static|turn|drive), bench
// (1: run the path and score it), mbps/rtt (the modelled link; omit for none),
// w/h (canvas size, default 1280x720). Without bench, drag to look, WASD to move.

import { treeFromLodMeta, type LodMeta } from '../../src/runtime/tree';
import { createShlsRuntime } from '../../src/runtime/runtime';
import { nodeCoverage, type ShlsView } from '../../src/runtime/select';
import { screenError } from '../../src/runtime/metrics';
import { ShlsSplatRenderer, PAGE, type Slice } from '../../src/render/renderer';
import { GpuSogDecoder, type SogTextures } from '../../src/render/gpu-decode';
import { sogImageFiles, type SogMeta } from '../../src/sog/decode';
import { SCENES, PATHS, VIEW, pose, type BenchScene } from '../capture/paths.mjs';

type Vec3 = [number, number, number];
const q = new URLSearchParams(location.search);
const num = (k: string, d: number) => (q.get(k) != null ? Number(q.get(k)) : d);
const status = (s: string) => { const el = document.getElementById('status'); if (el) el.textContent = s; };

// ── small matrix helpers (column-major, as WGSL expects) ──
function perspective(fovYDeg: number, aspect: number, near: number, far: number): Float32Array {
  const f = 1 / Math.tan((fovYDeg * Math.PI) / 360);
  // WebGPU clip z in [0, 1]
  return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, far / (near - far), -1, 0, 0, (near * far) / (near - far), 0]);
}
function lookAtView(eye: Vec3, fwd: Vec3): Float32Array {
  const n = (v: Vec3): Vec3 => { const l = Math.hypot(...v); return [v[0] / l, v[1] / l, v[2] / l]; };
  const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const z = n([-fwd[0], -fwd[1], -fwd[2]]);
  const x = n(cross([0, 1, 0], z));
  const y = cross(z, x);
  const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1]);
}
/** Euler XYZ degrees (PlayCanvas's setFromEulerAngles order) and uniform scale to a model matrix. */
function modelMatrix(rot: Vec3, s: number): Float32Array {
  const [ax, ay, az] = rot.map((d) => (d * Math.PI) / 180);
  const cx = Math.cos(ax), sx = Math.sin(ax), cy = Math.cos(ay), sy = Math.sin(ay), cz = Math.cos(az), sz = Math.sin(az);
  // R = Rz * Ry * Rx applied as PlayCanvas does for Euler angles (X, then Y, then Z)
  const m = [
    cy * cz, cy * sz, -sy,
    sx * sy * cz - cx * sz, sx * sy * sz + cx * cz, sx * cy,
    cx * sy * cz + sx * sz, cx * sy * sz - sx * cz, cx * cy,
  ];
  return new Float32Array([m[0] * s, m[1] * s, m[2] * s, 0, m[3] * s, m[4] * s, m[5] * s, 0, m[6] * s, m[7] * s, m[8] * s, 0, 0, 0, 0, 1]);
}
function invert3x3Apply(m: Float32Array, v: Vec3, point: boolean): Vec3 {
  // model is rotation x uniform scale: inverse = transpose / s^2
  const s2 = m[0] * m[0] + m[1] * m[1] + m[2] * m[2];
  const r: Vec3 = [m[0] * v[0] + m[1] * v[1] + m[2] * v[2], m[4] * v[0] + m[5] * v[1] + m[6] * v[2], m[8] * v[0] + m[9] * v[1] + m[10] * v[2]];
  void point;
  return [r[0] / s2, r[1] / s2, r[2] / s2];
}

// ── the modelled link, in wall time ──
// One bottleneck of mbps shared equally by every response past its first byte,
// one round trip before each first byte. The bytes come from the local server
// at once; each response is released when the model says its last byte arrived.
function createLink(mbps: number | null, rttMs: number) {
  type T = { bytes: number; sent: number; firstAt: number; done: () => void };
  const active: T[] = [];
  let last = performance.now();
  let bytesIn = 0;
  const pump = () => {
    const now = performance.now();
    let budget = mbps ? (mbps * 1e6 / 8) * ((now - last) / 1000) : Infinity;
    last = now;
    let open = active.filter((x) => x.firstAt <= now && x.sent < x.bytes);
    while (budget > 1 && open.length) {
      const share = budget / open.length;
      const next: T[] = [];
      for (const x of open) { const n = Math.min(x.bytes - x.sent, share); x.sent += n; budget -= n; bytesIn += n; if (x.sent < x.bytes) next.push(x); }
      if (next.length === open.length) break;
      open = next;
    }
    for (let i = active.length - 1; i >= 0; i--) { const x = active[i]; if (x.firstAt <= now && x.sent >= x.bytes) { active.splice(i, 1); x.done(); } }
  };
  setInterval(pump, 2);
  return {
    async get(url: string): Promise<Response> {
      const res = await fetch(url, { cache: 'no-store' });
      if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
      const body = await res.arrayBuffer();
      if (mbps) await new Promise<void>((done) => active.push({ bytes: body.byteLength, sent: 0, firstAt: performance.now() + rttMs, done }));
      else bytesIn += body.byteLength;
      return new Response(body, { headers: res.headers });
    },
    bytesIn: () => bytesIn,
  };
}

async function main() {
  const sceneId = q.get('scene');
  const scene: BenchScene | null = sceneId ? SCENES[sceneId] ?? null : null;
  const indexUrl = new URL(q.get('index') ?? scene?.bundle ?? '', location.href).href;
  const budget = num('budget', scene?.streamedBudget ?? 9_000_000);
  const pathId = q.get('path') ?? 'static';
  const bench = q.get('bench') === '1';
  const link = createLink(q.get('mbps') ? Number(q.get('mbps')) : null, num('rtt', 0));
  const W = num('w', 1280), H = num('h', 720);

  if (!navigator.gpu) { status('This browser has no WebGPU.'); return; }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) { status('No WebGPU adapter.'); return; }
  const device = await adapter.requestDevice({
    requiredFeatures: adapter.features.has('timestamp-query') ? ['timestamp-query'] : [],
    requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize },
  });
  const canvas = document.getElementById('c') as HTMLCanvasElement;
  canvas.width = W; canvas.height = H;
  const ctx = canvas.getContext('webgpu') as GPUCanvasContext;
  const format = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({ device, format, alphaMode: 'opaque' });

  const t0 = performance.now();
  const meta = (await (await link.get(indexUrl)).json()) as LodMeta;
  const indexAt = (performance.now() - t0) / 1000;
  const tree = treeFromLodMeta(meta);
  const renderer = new ShlsSplatRenderer(device, {
    capacity: Math.min(Math.ceil(budget * 1.5) + 8 * PAGE, Math.floor(device.limits.maxStorageBufferBindingSize / 32 / PAGE) * PAGE),
    capacityVisible: Math.min(budget, 8_000_000),
    format,
  });
  const decoder = new GpuSogDecoder(device);
  const fetchFile = async (f: number) => {
    const fileUrl = new URL(tree.fileUrls[f], indexUrl).href;
    const m = (await (await link.get(fileUrl)).json()) as SogMeta;
    const tex: Partial<SogTextures> = {};
    await Promise.all(Object.entries(sogImageFiles(m)).map(async ([role, name]) => {
      if (!name || role === 'sh_labels' || role === 'sh_centroids') return;
      const blob = await (await link.get(new URL(name, fileUrl).href)).blob();
      const bmp = await createImageBitmap(blob, { premultiplyAlpha: 'none', colorSpaceConversion: 'none' });
      const t = device.createTexture({ size: [bmp.width, bmp.height], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
      device.queue.copyExternalImageToTexture({ source: bmp }, { texture: t, premultipliedAlpha: false }, [bmp.width, bmp.height]);
      bmp.close();
      (tex as Record<string, GPUTexture>)[role] = t;
    }));
    const pages = renderer.allocateFile(f, m.count);
    if (!pages) { Object.values(tex).forEach((t) => t?.destroy()); throw new Error('pool full'); }
    const enc = device.createCommandEncoder();
    const temps = decoder.encode(enc, m, tex as SogTextures, renderer.poolBuffer, pages, PAGE);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    temps.forEach((b) => b.destroy());
    Object.values(tex).forEach((t) => t?.destroy());
  };
  const rt = createShlsRuntime({
    tree, budget, fetchFile, onEvict: (f) => renderer.freeFile(f),
    fileCost: (f) => Math.ceil(tree.fileSplats[f] / PAGE) * PAGE,
    residentLimit: renderer.capacity,
  });

  const rot: Vec3 = scene?.rotation ?? [180, 0, 0];
  const model = modelMatrix(rot, scene?.scale ?? 1);
  const proj = perspective(VIEW.fovYDeg, W / H, 0.3, 4000);
  // Free camera (no bench): at the scene's spawn, or the tree's centre.
  const c = tree.bounds;
  let eye: Vec3 = scene ? [scene.spawn[0], scene.spawn[1] + 1.2, scene.spawn[2]] : [(c[0] + c[3]) / 2, (c[1] + c[4]) / 2, (c[2] + c[5]) / 2];
  let yaw = ((scene?.yaw ?? 0) * Math.PI) / 180, pitch = 0;
  const keys = new Set<string>();
  addEventListener('keydown', (e: KeyboardEvent) => keys.add(e.key.toLowerCase()));
  addEventListener('keyup', (e: KeyboardEvent) => keys.delete(e.key.toLowerCase()));
  canvas.addEventListener('pointermove', (e) => { if (e.buttons) { yaw -= e.movementX * 0.004; pitch = Math.max(-1.4, Math.min(1.4, pitch - e.movementY * 0.004)); } });

  const toLocal = (pos: Vec3, fwd: Vec3): ShlsView => {
    const p = invert3x3Apply(model, pos, true), d = invert3x3Apply(model, fwd, false), up0 = invert3x3Apply(model, [0, 1, 0], false);
    const ln = (v: Vec3): Vec3 => { const l = Math.hypot(...v); return [v[0] / l, v[1] / l, v[2] / l]; };
    const dn = ln(d), u = ln(up0); const k = u[0] * dn[0] + u[1] * dn[1] + u[2] * dn[2];
    return { pos: p, forward: dn, up: ln([u[0] - dn[0] * k, u[1] - dn[1] * k, u[2] - dn[2] * k]), fovY: (VIEW.fovYDeg * Math.PI) / 180, aspect: VIEW.width / VIEW.height, heightPx: VIEW.height };
  };

  const blank = new Int8Array(tree.nodeCount).fill(-1);
  const frames: Array<{ t: number; dt: number; err: number; shown: number }> = [];
  let coverT: number | null = null;
  const start = performance.now();
  let prev = start;
  const durationS = bench ? (PATHS as Record<string, { durationS: number }>)[pathId].durationS : Infinity;
  const lastGiven = new Int32Array(tree.nodeCount).fill(-2);
  status('loading…');

  const frame = () => {
    const now = performance.now();
    const t = (now - start) / 1000;
    const dt = now - prev; prev = now;
    let pos: Vec3, fwd: Vec3;
    if (bench && scene) ({ pos, fwd } = pose(scene, pathId, t));
    else {
      fwd = [Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch)];
      const sp = keys.has('shift') ? 0.6 : 0.15, right: Vec3 = [-Math.cos(yaw), 0, Math.sin(yaw)];
      if (keys.has('w')) eye = [eye[0] + fwd[0] * sp, eye[1] + fwd[1] * sp, eye[2] + fwd[2] * sp];
      if (keys.has('s')) eye = [eye[0] - fwd[0] * sp, eye[1] - fwd[1] * sp, eye[2] - fwd[2] * sp];
      if (keys.has('a')) eye = [eye[0] - right[0] * sp, eye[1], eye[2] - right[2] * sp];
      if (keys.has('d')) eye = [eye[0] + right[0] * sp, eye[1], eye[2] + right[2] * sp];
      pos = eye;
    }
    const lv = toLocal(pos, fwd);
    const st = rt.tick(lv, now - start);
    if (coverT == null && st.viewReady) coverT = t;
    // Draw what is resident: the runtime's shown level of each node.
    const slices: Slice[] = [];
    const L = tree.levels;
    let moved = false;
    for (let n = 0; n < tree.nodeCount; n++) {
      const s = st.shown[n];
      const k = n * L + s;
      const g = s >= 0 && renderer.hasFile(tree.file[k]) ? s : -1;
      if (g !== lastGiven[n]) { moved = true; lastGiven[n] = g; }
      if (g >= 0) slices.push({ file: tree.file[k], offset: tree.offset[k], count: tree.count[k], bounds: tree.bounds.subarray(n * 6, n * 6 + 6) });
    }
    if (moved) renderer.setShown(slices);
    const target = ctx.getCurrentTexture().createView();
    const enc = device.createCommandEncoder();
    enc.beginRenderPass({ colorAttachments: [{ view: target, loadOp: 'clear', clearValue: { r: 0, g: 0, b: 0, a: 1 }, storeOp: 'store' }] }).end();
    if (coverT != null) renderer.encode(enc, target, { model, view: lookAtView(pos, fwd), proj, width: W, height: H, minDist: 0.3, maxDist: 4000, minPixelSize: 2, minContribution: 2, alphaClip: 1 / 255 });
    device.queue.submit([enc.finish()]);
    const err = screenError(tree, nodeCoverage(tree, lv), coverT == null ? blank : st.shown);
    frames.push({ t, dt, err, shown: st.shownSplats });
    status(`${t.toFixed(1)} s  error ${err.toFixed(3)}  shown ${(st.shownSplats / 1e6).toFixed(2)}M  ${(link.bytesIn() / 1e6).toFixed(0)} MB`);
    if (t < durationS) { requestAnimationFrame(frame); return; }
    // ── bench result: error-seconds integrated over wall time, frame deltas ──
    let errSeconds = 0;
    for (let i = 1; i < frames.length; i++) errSeconds += frames[i - 1].err * (frames[i].t - frames[i - 1].t);
    const dts = frames.slice(1).map((f) => f.dt).sort((a, b) => a - b);
    const pct = (p: number) => +dts[Math.min(dts.length - 1, Math.floor(p * (dts.length - 1)))].toFixed(1);
    const afterCover = frames.filter((f) => coverT != null && f.t > coverT).slice(1).map((f) => f.dt).sort((a, b) => a - b);
    (window as unknown as { __shlsBench: unknown }).__shlsBench = {
      scene: sceneId, path: pathId, budget, mbps: q.get('mbps'), rttMs: num('rtt', 0), w: W, h: H,
      // GPUAdapterInfo's fields are getters on its prototype: copy them, or JSON drops them.
      adapter: (() => { const i = (adapter as unknown as { info?: Record<string, string> }).info; return i ? { vendor: i.vendor, architecture: i.architecture, device: i.device, description: i.description } : null; })(),
      maxBufferMB: Math.round(device.limits.maxBufferSize / 1e6), poolSplats: renderer.capacity,
      userAgent: navigator.userAgent, indexAt, coverT, errSeconds: +errSeconds.toFixed(2), errEnd: +frames[frames.length - 1].err.toFixed(3),
      frames: frames.length, mb: +(link.bytesIn() / 1e6).toFixed(1), fetched: rt.state().fetched,
      frameMs: { p50: pct(0.5), p95: pct(0.95), p99: pct(0.99), max: pct(1), over50: dts.filter((x) => x > 50).length },
      frameMsAfterCover: afterCover.length ? { p50: +afterCover[Math.floor(0.5 * (afterCover.length - 1))].toFixed(1), p99: +afterCover[Math.floor(0.99 * (afterCover.length - 1))].toFixed(1), over50: afterCover.filter((x) => x > 50).length } : null,
      perFrame: frames.map((f) => [+f.t.toFixed(3), +f.dt.toFixed(1), +f.err.toFixed(4)]),
    };
    status(`done: ${errSeconds.toFixed(2)} error-seconds, cover ${coverT?.toFixed(2)} s`);
  };
  requestAnimationFrame(frame);
}

main().catch((e) => { status(String(e?.stack ?? e)); (window as unknown as { __shlsBench: unknown }).__shlsBench = { error: String(e?.stack ?? e) }; });

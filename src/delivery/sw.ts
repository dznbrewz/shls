// SHLS delivery client: the service worker half.
//
// WHY A SERVICE WORKER. It sees every request the page makes, fetch or XHR,
// so it can put a warm cache and a predictor under a renderer that has never
// heard of SHLS. PlayCanvas's octree loader goes through XHR (pc.http), and
// nothing in the engine persists anything between visits (checked in
// playcanvas.mjs 2.21.4: no OPFS, IndexedDB, Cache API or service worker).
// The renderer keeps deciding WHAT it wants; this decides whether the bytes
// come from memory, from disk, or from the CDN, and starts the CDN early when
// it can see what is coming.
//
// A request for a URL listed in an attached manifest goes, in order:
//   hot (memory) -> warm (Cache API by sha256) -> an in-flight fetch of the
//   same bytes -> the network. A network body is served first and verified
//   after: only a body whose SHA-256 matches the manifest is stored, so a
//   stale manifest or a corrupted transfer costs one uncached request, never a
//   poisoned cache.
//
// Everything else the page requests is left alone: no respondWith at all.
//
// Spec: SPEC.md, section 17. Page half: client.ts.

import { buildDeliveryIndex, pinnedGroups, resourceForUrl, validateDeliveryManifest, type DeliveryIndex } from './manifest';
import { horizonPoses, makePredictorState, parseLodMeta, predictFiles, type ParsedOctree, type PredictorState } from './predict';
import { pickNext, type Ticket } from './schedule';
import { CacheApiWarmStore, sha256Hex } from './store';
import { createWireCap } from './wire-cap';
import type {
  CameraHint, DeliveryResource, DeliveryStats, FromSw, RendererLodParams, SceneStatus, ToSw,
} from './types';

// The DOM lib types `self` as a Window; this file only ever runs as a
// service worker, and the WebWorker lib's scope type is what it is.
const sw = self as unknown as ServiceWorkerGlobalScope;

/** Fetches allowed to run alongside the renderer's own at boot: the pinned
 *  coarse level and the index, which a first frame needs whatever happens. */
const BOOT_CONCURRENCY = 6;
/** Speculative fetches, only while the renderer is not fetching. */
const PREFETCH_CONCURRENCY = 3;
/** How long the renderer's demand must be quiet before speculation starts. */
const IDLE_MS = 60;
/** Prediction horizons (s) when moving; a still camera only looks at now. */
const HORIZONS_S = [0, 1, 2, 3];
const MOVING_MPS = 0.5;
/** Groups a single hint may queue. A hint every ~150 ms replaces the queue,
 *  so this bounds how far one stale hint can over-fetch. */
const MAX_QUEUED_GROUPS = 24;
const DEFAULT_WARM_BUDGET = 2 * 1024 * 1024 * 1024;

const SCENES_CACHE = 'shls-scenes-v1';
const SCENE_KEY = (u: string) => `https://shls.invalid/scene/${encodeURIComponent(u)}`;

interface Scene {
  url: string;
  index: DeliveryIndex;
  params: RendererLodParams | null;
  tree: ParsedOctree | null;
  predictor: PredictorState;
  /** The latest hint, kept so a hint that arrived before the index was
   *  parsed is not lost: it is replayed the moment the tree exists. */
  lastHint: CameraHint | null;
  /** Octree file -> distance the renderer sees it at, from the latest hint.
   *  The network scheduler's priority. */
  dist: Map<number, number>;
  /** The renderer's index is in (warm, or its body has arrived). */
  indexIn: boolean;
  /** Pose the dist map and prefetch queue were last computed for. */
  predictedFor: { pos: number[]; fwd: number[]; moving: boolean } | null;
}

/**
 * Every byte of the scene is already on this device, so nothing the predictor
 * or the scheduler could decide would change a single fetch. The worker has
 * one thread and it is also the one serving files: parsing the 3 MB index and
 * running the predictor (measured 55-75 ms, plus up to 40 budget iterations per
 * hint) during a warm boot is pure delay. 600 map lookups is cheap next to it.
 */
function fullyWarm(scene: Scene): boolean {
  for (const r of scene.index.manifest.resources) if (!store.has(r.sha256)) return false;
  return true;
}

// ---- variants, from the registration URL (?sched=0&netc=2&gz=0...) ----
//
// So a bench can A/B a policy without a rebuild. The DEFAULTS are what won on
// the bench (shls/bench, 2026-09-21) and what the site's worker ships, since
// public/sw.js imports this with no query string at all.
const CFG = new URL(sw.location.href).searchParams;
const flag = (k: string, dflt: boolean) => (CFG.has(k) ? CFG.get(k) === '1' : dflt);
/** Finish-the-nearest-file-first network scheduling (see netAcquire). */
const SCHED = flag('sched', true);
/** Payload fetches on the wire at once while scheduling: 'adapt' (the
 *  default) sizes it to the link, bandwidth x round trip (wire-cap.ts); a
 *  number pins it. Measured on the engine-loop bench (2026-09-23): the same
 *  as a fixed 3 on 25 Mbit/s 130 ms and 100 Mbit/s 20 ms, where it settles
 *  on 3; at 300 Mbit/s 200 ms the first picture 3.6 -> 1.9 s and 80% detail
 *  6.4 -> 3.9 s. */
const NETC = CFG.get('netc') ?? 'adapt';
const NET_FIXED = NETC === 'adapt' ? null : Math.max(1, Number(NETC) || 3);
const wire = createWireCap();
const netCap = (): number => NET_FIXED ?? wire.cap();
/** Fetch a resource's pre-encoded copy (the gzipped index) and inflate it here. */
const GZ = flag('gz', true);
/** When the renderer asks for a file's meta.json, start its textures at once:
 *  the manifest already names them, and the renderer would otherwise ask only
 *  after the meta has crossed the network and been parsed, one round trip and
 *  one engine pass later, for every file. */
const AHEAD = flag('ahead', true);
/** Hold boot payloads until the index is in. On a full link they otherwise
 *  share it with the index, and the index is the one download the renderer
 *  cannot take a single step without: measured at 130 ms / 25 Mbit/s, the
 *  index took 4.4 s instead of 1.2 s with the coarse level racing it. */
const INDEX_FIRST = flag('ixf', false);

interface Inflight {
  kind: 'demand' | Job['kind'];
  promise: Promise<ArrayBuffer>;
}

interface Job {
  sha: string;
  url: string;
  bytes: number;
  scene: Scene;
  /** boot: the pinned level at attach. ahead: a file the renderer has
   *  started (see AHEAD). prefetch: a prediction. */
  kind: 'boot' | 'ahead' | 'prefetch';
}

const store = new CacheApiWarmStore();
const scenes = new Map<string, Scene>();
const inflight = new Map<string, Inflight>();
/** sha -> bytes, for prefetched bodies the renderer has not asked for yet. */
const prefetchedUnused = new Map<string, number>();
let bootQueue: Job[] = [];
let prefetchQueue: Job[] = [];
let bootRunning = 0;
let prefetchRunning = 0;
let demandRunning = 0;
let lastDemandAt = 0;
let idleTimer: ReturnType<typeof setTimeout> | null = null;
let warmBudget = DEFAULT_WARM_BUDGET;

const stats: DeliveryStats = {
  warmHits: 0, warmBytes: 0, demandFetches: 0, demandBytes: 0, joinedPrefetch: 0,
  prefetches: 0, prefetchBytes: 0, prefetchUsedBytes: 0, hashMismatches: 0,
  evictedBytes: 0, failures: 0,
};

// ---- lifecycle ----

sw.addEventListener('install', () => { void sw.skipWaiting(); });
sw.addEventListener('activate', (event) => { event.waitUntil(sw.clients.claim()); });

// A service worker is killed when idle and restarted by the next event with
// empty memory. The attached scenes are persisted so a restart mid-session
// still recognises the scene's URLs instead of silently passing them through.
let restored: Promise<void> | null = null;
let restoredDone = false;
function restore(): Promise<void> {
  restored ??= (async () => {
    await store.ready();
    try {
      const cache = await caches.open(SCENES_CACHE);
      for (const req of await cache.keys()) {
        // One scene at a time: a persisted scene that no longer validates (for
        // example one saved before the containment rule in manifest.ts) is
        // dropped from the cache instead of aborting every scene after it.
        try {
          const res = await cache.match(req);
          if (!res) continue;
          const { url, manifest, params } = await res.json() as { url: string; manifest: unknown; params: RendererLodParams | null };
          if (!scenes.has(url)) addScene(url, manifest, params);
        } catch {
          await cache.delete(req);
        }
      }
    } catch { /* nothing persisted, or unreadable: scenes attach afresh */ }
    restoredDone = true;
  })();
  return restored;
}
void restore();

function addScene(url: string, rawManifest: unknown, params: RendererLodParams | null): Scene {
  const manifest = validateDeliveryManifest(rawManifest);
  const scene: Scene = {
    url, index: buildDeliveryIndex(manifest, url), params, tree: null, predictor: makePredictorState(),
    lastHint: null, dist: new Map(), indexIn: false, predictedFor: null,
  };
  scenes.set(url, scene);
  return scene;
}

function lookup(url: string): { scene: Scene; res: DeliveryResource } | null {
  for (const scene of scenes.values()) {
    // resourceForUrl, not byUrl.get: the index arrives with a `?v=` content
    // hash that its own manifest uri does not carry. See manifest.ts.
    const res = resourceForUrl(scene.index, url);
    if (res) return { scene, res };
  }
  return null;
}

const contentTypeOf = (uri: string) =>
  uri.endsWith('.webp') ? 'image/webp' : uri.endsWith('.json') ? 'application/json' : 'application/octet-stream';

// ---- the network scheduler ----
//
// Transfers wait here for the wire and leave in the order schedule.ts defines
// (boot, demand, speculation; finish a started file; nearest first). JSON
// bypasses the queue: it is tiny, and it is what tells the renderer which
// textures to ask for next.
interface Waiter extends Ticket {
  go: () => void;
}
const waiting: Waiter[] = [];
let netRunning = 0;
let ticketSeq = 0;
/** scene|group -> when its first payload went on the wire. */
const groupStarted = new Map<string, number>();
const STARTED_WINDOW_MS = 10_000;

function isStarted(key: string): boolean {
  const t = groupStarted.get(key);
  return t != null && Date.now() - t < STARTED_WINDOW_MS;
}

function dispatch(): void {
  while (netRunning < netCap() && waiting.length > 0) {
    const t = waiting.splice(pickNext(waiting, isStarted), 1)[0];
    netRunning++;
    if (!isStarted(t.key)) groupStarted.set(t.key, Date.now());
    t.go();
  }
}

/** Resolves when this transfer may go on the wire. A no-op unless SCHED. */
function netAcquire(cls: Ticket['cls'], scene: Scene, r: DeliveryResource | undefined): Promise<boolean> {
  if (!SCHED || !r || r.uri.endsWith('.json')) return Promise.resolve(false);
  const group = r.group ?? -1;
  return new Promise((resolve) => {
    waiting.push({
      cls, key: `${scene.url}|${group}`, dist: scene.dist.get(group) ?? Infinity, seq: ticketSeq++,
      go: () => resolve(true),
    });
    dispatch();
  });
}

function netRelease(held: boolean): void {
  if (!held) return;
  netRunning--;
  dispatch();
}

/** fetchBody for a transfer holding a wire slot, timed for the cap: the
 *  round trip to its first byte here, its body's end by the caller (`bodyIn`). */
async function timedFetch(held: boolean, fetchIt: () => Promise<Response>): Promise<Response> {
  const sentAt = Date.now();
  const res = await fetchIt();
  if (held) wire.firstByte(Date.now(), Date.now() - sentAt);
  return res;
}
function bodyIn(held: boolean, bytes: number | null): void {
  if (!held) return;
  if (bytes == null) wire.abandoned(Date.now());
  else wire.done(Date.now(), bytes);
}

function respond(body: ArrayBuffer, uri: string): Response {
  // The Response constructor copies the bytes, so the same buffer can back the
  // hot tier and any number of responses.
  return new Response(body, {
    status: 200,
    headers: { 'content-type': contentTypeOf(uri), 'content-length': String(body.byteLength) },
  });
}

/**
 * A resource from the network: its pre-encoded copy when this variant uses
 * them and the manifest lists one, inflated here, else the URL as asked.
 * Any failure on the encoded path falls back to the original; the inflated
 * bytes are hash-checked against the resource like any other body.
 */
async function fetchBody(scene: Scene, r: DeliveryResource | undefined, input: Request | string, init?: RequestInit): Promise<Response> {
  const enc = GZ ? r?.encodings?.find((e) => e.encoding === 'gzip') : undefined;
  if (r && enc && typeof DecompressionStream !== 'undefined') {
    try {
      const res = await fetch(new URL(enc.uri, scene.index.base).href, { mode: 'cors', credentials: 'omit', ...init });
      if (res.ok && res.body) {
        return new Response(res.body.pipeThrough(new DecompressionStream('gzip')), {
          status: 200, headers: { 'content-type': contentTypeOf(r.uri) },
        });
      }
    } catch { /* fall back to the original URL below */ }
  }
  return fetch(input, init);
}

// ---- the request path ----

sw.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET' || req.headers.has('range')) return;
  // Scene data only. Pages, scripts and workers are never answered from a
  // scene, whatever a manifest lists (defence in depth behind manifest.ts).
  if (req.mode === 'navigate' || req.destination === 'document' || req.destination === 'script'
    || req.destination === 'worker' || req.destination === 'sharedworker') return;
  const hit = lookup(req.url);
  if (hit) {
    event.respondWith(serve(hit.scene, hit.res, req, event));
    return;
  }
  // Only while a restart is still reloading the scene list, and only for the
  // two kinds of file a scene is made of, under /arena/. This worker is merged
  // into the site's own (public/sw.js), whose handler owns every other .json
  // and .webp on the site; a wider net here would steal them for that window.
  const path = new URL(req.url).pathname;
  if (!restoredDone && path.includes('/arena/') && /\.(webp|json)$/.test(path)) {
    event.respondWith((async () => {
      await restore();
      const h = lookup(req.url);
      return h ? serve(h.scene, h.res, req, event) : fetch(req);
    })());
  }
});

async function serve(scene: Scene, r: DeliveryResource, req: Request, event: FetchEvent): Promise<Response> {
  const sha = r.sha256;
  if (AHEAD && r.role === 'payload' && r.group != null && r.uri.endsWith('meta.json')) {
    for (const job of jobsForGroup(scene, r.group, 'ahead')) if (job.sha !== sha) startJob(job);
  }

  const warm = await store.match(sha);
  if (warm) {
    stats.warmHits++;
    stats.warmBytes += r.bytes;
    noteUsed(sha);
    if (r.role === 'index' && !scene.indexIn) { scene.indexIn = true; pump(); }
    // The index is the one body the worker needs to read itself (for the
    // predictor); everything else streams to the page untouched.
    if (r.role === 'index' && !scene.tree && !fullyWarm(scene)) {
      event.waitUntil(warm.clone().arrayBuffer().then((b) => onServed(scene, r, b)).catch(() => undefined));
    }
    return warm;
  }

  const running = inflight.get(sha);
  if (running) {
    if (running.kind !== 'demand') stats.joinedPrefetch++;
    try {
      const body = await running.promise;
      noteUsed(sha);
      onServed(scene, r, body);
      return respond(body, r.uri);
    } catch { /* the speculative fetch failed; try again as demand */ }
  }

  // STREAMED THROUGH, NOT BUFFERED. The renderer gets the network body as it
  // arrives; a second branch of the same stream is collected for the hash and
  // the store. Buffering the whole file in the worker first (the first cut of
  // this) added a full-body delay to every cold request, which the bench
  // measured as SHLS finishing a cold boot later than no cache at all.
  demandRunning++;
  lastDemandAt = Date.now();
  const held = await netAcquire(1, scene, r);
  // While this waited for the wire, a boot or speculative fetch may have
  // started the same bytes, or finished and stored them.
  if (held) {
    const joined = inflight.get(sha);
    const stored = !joined && store.has(sha) ? await store.match(sha) : null;
    if (joined || stored) {
      netRelease(held);
      demandRunning--;
      lastDemandAt = Date.now();
      if (stored) { stats.warmHits++; stats.warmBytes += r.bytes; noteUsed(sha); return stored; }
      try {
        const body = await (joined as Inflight).promise;
        stats.joinedPrefetch++;
        noteUsed(sha);
        return respond(body, r.uri);
      } catch { return Response.error(); }
    }
  }
  let res: Response;
  try {
    res = await timedFetch(held, () => fetchBody(scene, r, req));
  } catch {
    netRelease(held);
    demandRunning--;
    lastDemandAt = Date.now();
    scheduleIdlePump();
    stats.failures++;
    return Response.error();
  }
  if (!res.ok || !res.body) {
    bodyIn(held, null);
    netRelease(held);
    demandRunning--;
    lastDemandAt = Date.now();
    scheduleIdlePump();
    return res;
  }
  const [toPage, toStore] = res.body.tee();
  const p = new Response(toStore).arrayBuffer();
  // The wire is free when the last byte is in, not when it is stored.
  p.then((b) => { bodyIn(held, b.byteLength); netRelease(held); }, () => { bodyIn(held, null); netRelease(held); });
  // The entry stays until the body is STORED, not just received: a second
  // request landing between the two would otherwise miss both the in-flight
  // map and the warm tier and fetch the same bytes again.
  inflight.set(sha, { kind: 'demand', promise: p });
  const stored = p.then((body) => {
    stats.demandFetches++;
    stats.demandBytes += body.byteLength;
    onServed(scene, r, body);
    return verifyAndStore(sha, body, r.uri);
  }).catch(() => { stats.failures++; }).finally(() => {
    demandRunning--;
    lastDemandAt = Date.now();
    scheduleIdlePump();
    if (inflight.get(sha)?.promise === p) inflight.delete(sha);
  });
  event.waitUntil(stored);
  const headers = new Headers({ 'content-type': contentTypeOf(r.uri) });
  const len = res.headers.get('content-length');
  if (len) headers.set('content-length', len);
  return new Response(toPage, { status: 200, headers });
}

function noteUsed(sha: string): void {
  const b = prefetchedUnused.get(sha);
  if (b != null) {
    stats.prefetchUsedBytes += b;
    prefetchedUnused.delete(sha);
  }
}

/** The index is the one body the service worker reads: the predictor needs
 *  the octree the renderer is walking. */
function onServed(scene: Scene, r: DeliveryResource, body: ArrayBuffer): void {
  if (r.role === 'index' && !scene.indexIn) {
    scene.indexIn = true;
    pump();
  }
  if (r.role !== 'index' || scene.tree || fullyWarm(scene)) return;
  try {
    scene.tree = parseLodMeta(JSON.parse(new TextDecoder().decode(body)));
  } catch { /* not an octree index: prediction stays off for this scene */ }
  // The spawn hint usually arrives before the index does; without this the
  // scheduler would have no distances for the whole boot.
  if (scene.tree && scene.lastHint) onHint(scene, scene.lastHint);
}

async function verifyAndStore(sha: string, body: ArrayBuffer, uri: string): Promise<void> {
  if (store.has(sha)) return;
  if ((await sha256Hex(body)) !== sha) {
    stats.hashMismatches++;
    return;
  }
  await store.put(sha, body, contentTypeOf(uri));
  if (store.totalBytes() > warmBudget) {
    const pinned = new Set<string>();
    for (const s of scenes.values()) for (const p of s.index.pinned) pinned.add(p);
    stats.evictedBytes += await store.evict(warmBudget, pinned);
  }
}

// ---- boot and speculative fetches ----

function scheduleIdlePump(): void {
  if (idleTimer) return;
  idleTimer = setTimeout(() => { idleTimer = null; pump(); }, IDLE_MS);
}

function startJob(job: Job): boolean {
  if (store.has(job.sha) || inflight.has(job.sha)) return false;
  const resource = job.scene.index.byUrl.get(job.url);
  const p = (async () => {
    const held = await netAcquire(job.kind === 'boot' ? 0 : job.kind === 'ahead' ? 1 : 2, job.scene, resource);
    // priority is Chrome's fetch-priority hint; unknown keys are ignored
    // elsewhere, so it is passed through an index signature.
    const init: RequestInit & { priority?: string } = {
      mode: 'cors', credentials: 'omit', priority: job.kind === 'prefetch' ? 'low' : 'high',
    };
    let body: ArrayBuffer | null = null;
    let reached = false;
    try {
      const res = await timedFetch(held, () => fetchBody(job.scene, resource, job.url, init));
      reached = true;
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      body = await res.arrayBuffer();
    } finally {
      if (reached) bodyIn(held, body ? body.byteLength : null);
      netRelease(held);
    }
    stats.prefetches++;
    stats.prefetchBytes += body.byteLength;
    prefetchedUnused.set(job.sha, body.byteLength);
    onServed(job.scene, job.scene.index.byUrl.get(job.url) as DeliveryResource, body);
    return body;
  })();
  // A renderer request that joins this gets the body as soon as it lands; the
  // hash check and the store happen after, with the entry held until then
  // (see the same note in serve()).
  inflight.set(job.sha, { kind: job.kind, promise: p });
  if (job.kind === 'prefetch') prefetchRunning++; else bootRunning++;
  p.then(
    (body) => {
      // The link is free again as soon as the body is in; storing is local.
      if (job.kind === 'prefetch') prefetchRunning--; else bootRunning--;
      pump();
      return verifyAndStore(job.sha, body, job.url);
    },
    () => {
      if (job.kind === 'prefetch') prefetchRunning--; else bootRunning--;
      pump();
    },
  ).catch(() => undefined).finally(() => {
    if (inflight.get(job.sha)?.promise === p) inflight.delete(job.sha);
  });
  return true;
}

function pump(): void {
  for (let i = 0; i < bootQueue.length && bootRunning < BOOT_CONCURRENCY;) {
    const job = bootQueue[i];
    if (INDEX_FIRST && !job.scene.indexIn && job.scene.index.byUrl.get(job.url)?.role === 'payload') {
      i++;
      continue;
    }
    bootQueue.splice(i, 1);
    startJob(job);
  }
  const idle = demandRunning === 0 && Date.now() - lastDemandAt >= IDLE_MS;
  if (!idle) {
    if (prefetchQueue.length > 0) scheduleIdlePump();
    return;
  }
  while (prefetchRunning < PREFETCH_CONCURRENCY && prefetchQueue.length > 0) {
    startJob(prefetchQueue.shift() as Job);
  }
}

/** Resolves when nothing is queued or running: keeps the worker alive for
 *  work a message started. */
function drained(): Promise<void> {
  return new Promise((resolve) => {
    const check = () => {
      if (bootQueue.length + prefetchQueue.length + bootRunning + prefetchRunning + demandRunning === 0) resolve();
      else setTimeout(check, 100);
    };
    check();
  });
}

function jobsForGroup(scene: Scene, groupId: number, kind: Job['kind']): Job[] {
  const out: Job[] = [];
  for (const url of scene.index.groupUrls.get(groupId) ?? []) {
    const r = scene.index.byUrl.get(url);
    if (!r || store.has(r.sha256) || inflight.has(r.sha256)) continue;
    out.push({ sha: r.sha256, url, bytes: r.bytes, scene, kind });
  }
  return out;
}

async function attach(url: string, params: RendererLodParams): Promise<FromSw> {
  await restore();
  let raw: unknown = null;
  try {
    // Network first: the manifest is the one mutable file, and a stale one is
    // how a re-bake would be missed. Offline, the persisted copy stands in.
    const res = await fetch(url, { cache: 'no-cache', mode: 'cors', credentials: 'omit' });
    if (res.ok) raw = await res.json();
  } catch { /* offline: fall back below */ }
  const cache = await caches.open(SCENES_CACHE);
  if (raw == null) {
    const saved = await cache.match(SCENE_KEY(url));
    if (saved) raw = ((await saved.json()) as { manifest: unknown }).manifest;
  }
  if (raw == null) return { type: 'attached', manifestUrl: url, ok: false, error: 'manifest unreachable and not cached' };
  let scene: Scene;
  try {
    scene = addScene(url, raw, params);
  } catch (e) {
    return { type: 'attached', manifestUrl: url, ok: false, error: String(e) };
  }

  // Boot fetches go out BEFORE the reply: the index and the coarsest level,
  // which the renderer cannot ask for until it has downloaded and parsed the
  // index, while the manifest already names them.
  const indexUrl = new URL(scene.index.manifest.packaging.index_uri, scene.index.base).href;
  const indexRes = scene.index.byUrl.get(indexUrl);
  if (indexRes && store.has(indexRes.sha256)) scene.indexIn = true;
  if (indexRes && !store.has(indexRes.sha256) && !inflight.has(indexRes.sha256)) {
    bootQueue.push({ sha: indexRes.sha256, url: indexUrl, bytes: indexRes.bytes, scene, kind: 'boot' });
  }
  for (const g of pinnedGroups(scene.index)) bootQueue.push(...jobsForGroup(scene, g.id, 'boot'));
  pump();

  // Everything else is housekeeping and runs AFTER the page has its answer.
  // It used to run before: persisting the scene record, the storage estimate,
  // and reading + parsing the warm 3 MB index for the predictor cost ~100 ms
  // of every revisit, on the critical path, for nothing the page needed yet.
  housekeeping.push((async () => {
    await cache.put(SCENE_KEY(url), new Response(JSON.stringify({ url, manifest: raw, params })));
    try {
      const est = await navigator.storage.estimate();
      if (est.quota) warmBudget = Math.min(DEFAULT_WARM_BUDGET, Math.floor(est.quota * 0.5));
    } catch { /* no estimate: keep the default */ }
    if (indexRes && !scene.tree && store.has(indexRes.sha256) && !fullyWarm(scene)) {
      const body = await store.get(indexRes.sha256);
      if (body) onServed(scene, indexRes, body);
    }
  })().catch(() => undefined));
  return { type: 'attached', manifestUrl: url, ok: true };
}

/** Work an attach started after replying; the message handler keeps the
 *  worker alive until it is done. */
const housekeeping: Array<Promise<void>> = [];

function onHint(scene: Scene, hint: CameraHint): void {
  scene.lastHint = hint;
  if (!scene.params || fullyWarm(scene)) return;
  if (!scene.tree) {
    // Deferred while the scene was fully warm and something has since been
    // evicted: parse now, from the warm copy, and come back.
    const indexUrl = new URL(scene.index.manifest.packaging.index_uri, scene.index.base).href;
    const indexRes = scene.index.byUrl.get(indexUrl);
    if (indexRes && store.has(indexRes.sha256) && !scene.predictedFor) {
      scene.predictedFor = { pos: [NaN, NaN, NaN], fwd: [0, 0, 0], moving: false };
      void store.get(indexRes.sha256).then((b) => { if (b) onServed(scene, indexRes, b); });
    }
    return;
  }
  const speed = Math.hypot(hint.vel[0], hint.vel[1], hint.vel[2]);
  // A still camera asks the same question every 150 ms; answer it once.
  const prev = scene.predictedFor;
  const moving = speed > MOVING_MPS;
  if (prev && !moving && !prev.moving
    && Math.hypot(hint.pos[0] - prev.pos[0], hint.pos[1] - prev.pos[1], hint.pos[2] - prev.pos[2]) < 0.25
    && hint.fwd[0] * prev.fwd[0] + hint.fwd[1] * prev.fwd[1] + hint.fwd[2] * prev.fwd[2] > 0.998) {
    return;
  }
  scene.predictedFor = { pos: [...hint.pos], fwd: [...hint.fwd], moving };
  const horizons = speed > MOVING_MPS ? HORIZONS_S : [0];
  const seen = new Set<number>();
  const jobs: Job[] = [];
  for (const h of horizonPoses(hint.pos, hint.fwd, hint.vel, horizons)) {
    // The budget correction settles once, at the present pose; the future
    // poses reuse it, as the engine would over the next second or two.
    const state = h.t === 0 ? scene.predictor : { budgetScale: scene.predictor.budgetScale };
    const wanted = predictFiles(scene.tree, scene.params, h.pos, h.fwd, state, h.t === 0);
    if (h.t === 0) scene.dist = new Map(wanted.map((w) => [w.file, w.distance]));
    for (const w of wanted) {
      if (seen.has(w.file)) continue;
      seen.add(w.file);
      jobs.push(...jobsForGroup(scene, w.file, 'prefetch'));
      if (seen.size >= MAX_QUEUED_GROUPS) break;
    }
    if (seen.size >= MAX_QUEUED_GROUPS) break;
  }
  prefetchQueue = jobs;
  pump();
}

function status(scene: Scene): SceneStatus {
  let warmBytes = 0;
  let pinnedBytes = 0;
  let pinnedComplete = true;
  const counted = new Set<string>();
  for (const r of scene.index.manifest.resources) {
    if (counted.has(r.sha256)) continue;
    counted.add(r.sha256);
    const warm = store.has(r.sha256);
    if (warm) warmBytes += r.bytes;
    if (scene.index.pinned.has(r.sha256)) {
      pinnedBytes += r.bytes;
      if (!warm) pinnedComplete = false;
    }
  }
  return { manifestUrl: scene.url, warmBytes, totalBytes: scene.index.totalBytes, pinnedComplete, pinnedBytes };
}

sw.addEventListener('message', (event) => {
  const msg = event.data as ToSw;
  const port = event.ports[0];
  const reply = (m: FromSw) => port?.postMessage(m);
  event.waitUntil((async () => {
    await restore();
    switch (msg.type) {
      case 'attach':
        reply(await attach(msg.manifestUrl, msg.params));
        await Promise.all(housekeeping.splice(0));
        await drained();
        break;
      case 'hint': {
        const s = scenes.get(msg.manifestUrl);
        if (s) onHint(s, msg.hint);
        await drained();
        break;
      }
      case 'params': {
        const s = scenes.get(msg.manifestUrl);
        if (s) { s.params = msg.params; s.predictedFor = null; }
        break;
      }
      case 'detach': {
        scenes.clear();
        bootQueue = [];
        prefetchQueue = [];
        const cache = await caches.open(SCENES_CACHE);
        for (const req of await cache.keys()) await cache.delete(req);
        reply({ type: 'stats', stats: { ...stats } });
        break;
      }
      case 'status': {
        const s = scenes.get(msg.manifestUrl);
        reply({ type: 'status', status: s ? status(s) : null });
        break;
      }
      case 'stats':
        reply({ type: 'stats', stats: { ...stats } });
        break;
      case 'reset-stats':
        for (const k of Object.keys(stats) as Array<keyof DeliveryStats>) stats[k] = 0;
        prefetchedUnused.clear();
        reply({ type: 'stats', stats: { ...stats } });
        break;
    }
  })());
});

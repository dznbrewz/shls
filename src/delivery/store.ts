// The warm and hot tiers of the SHLS delivery cache.
//
//   cold  the CDN. Not ours; everything below falls back to it.
//   warm  on this device, keyed by the SHA-256 the manifest publishes, so a
//         file's identity is WHAT it is, not WHERE it was fetched from. Two
//         scenes sharing bytes share one entry; a re-bake uploaded under the
//         same names is a different key and cannot be served stale.
//   hot   the last few dozen MB in the service worker's memory, for the
//         renderer's unload-then-reload churn inside one session (a turn of
//         the head asks for files it dropped seconds ago).
//
// WHY THE CACHE API AND NOT OPFS. This runs in a service worker, where OPFS's
// fast path (createSyncAccessHandle) does not exist; only dedicated workers
// get it. The Cache API is the storage a service worker is built around,
// streams bodies, and shares the origin's quota the same way. Whether async
// OPFS would read faster here is a measurement, not an assumption; the store
// is an interface so the bench can swap it.
//
// EVICTION. LRU over what is not pinned, against a byte budget. Pinned is the
// coarsest complete level of every scene the user has visited, plus its index:
// the part a revisit needs to paint the whole place before the network answers.
// Pinned entries are the last to go, not never: if pinned alone exceeds the
// budget, oldest pinned goes too, because a cache that cannot shrink is a
// cache the browser will clear wholesale.

export interface WarmEntry {
  bytes: number;
  /** ms since epoch. */
  atime: number;
  contentType: string;
}

export interface WarmStore {
  get(sha: string): Promise<ArrayBuffer | null>;
  /** A warm hit as a Response whose body streams from storage, never
   *  copied through the worker's heap. Null on a miss. */
  match(sha: string): Promise<Response | null>;
  put(sha: string, body: ArrayBuffer, contentType: string): Promise<void>;
  has(sha: string): boolean;
  entry(sha: string): WarmEntry | undefined;
  totalBytes(): number;
  /** Evict until under `budget`, never touching `pinned` while anything else
   *  remains. Returns bytes freed. */
  evict(budget: number, pinned: ReadonlySet<string>): Promise<number>;
  /** Wait for the persisted index to load. */
  ready(): Promise<void>;
}

const CACHE_NAME = 'shls-warm-v1';
const KEY_PREFIX = 'https://shls.invalid/sha256/';
const INDEX_KEY = 'https://shls.invalid/index.json';
const INDEX_FLUSH_MS = 2000;

/** A few dozen MB of recently used bodies, in memory. Not persistent. */
class HotTier {
  private map = new Map<string, ArrayBuffer>();
  private bytes = 0;
  constructor(private readonly cap: number) {}
  get(sha: string): ArrayBuffer | undefined {
    const b = this.map.get(sha);
    if (b) { this.map.delete(sha); this.map.set(sha, b); }
    return b;
  }
  put(sha: string, b: ArrayBuffer): void {
    if (this.cap <= 0 || b.byteLength > this.cap / 4) return;
    if (this.map.has(sha)) return;
    this.map.set(sha, b);
    this.bytes += b.byteLength;
    for (const [k, v] of this.map) {
      if (this.bytes <= this.cap) break;
      this.map.delete(k);
      this.bytes -= v.byteLength;
    }
  }
  delete(sha: string): void {
    const b = this.map.get(sha);
    if (b) { this.map.delete(sha); this.bytes -= b.byteLength; }
  }
}

export class CacheApiWarmStore implements WarmStore {
  private index = new Map<string, WarmEntry>();
  private total = 0;
  private dirty = false;
  private flushTimer: ReturnType<typeof setTimeout> | null = null;
  private readonly loaded: Promise<void>;
  private readonly hot: HotTier;

  constructor(opts: { hotBytes?: number } = {}) {
    this.hot = new HotTier(opts.hotBytes ?? 64 * 1024 * 1024);
    this.loaded = this.load();
  }

  ready(): Promise<void> {
    return this.loaded;
  }

  private async load(): Promise<void> {
    const cache = await caches.open(CACHE_NAME);
    const res = await cache.match(INDEX_KEY);
    if (res) {
      try {
        const obj = (await res.json()) as Record<string, WarmEntry>;
        for (const [k, v] of Object.entries(obj)) this.index.set(k, v);
      } catch { /* corrupt index: rebuilt below */ }
    }
    // Reconcile against what is actually stored: an index flush can lag a
    // put by INDEX_FLUSH_MS, and a service worker can be killed inside that.
    const keys = await cache.keys();
    const present = new Set<string>();
    for (const req of keys) {
      if (!req.url.startsWith(KEY_PREFIX)) continue;
      const sha = req.url.slice(KEY_PREFIX.length);
      present.add(sha);
      if (!this.index.has(sha)) {
        const r = await cache.match(req);
        const bytes = Number(r?.headers.get('content-length') ?? 0);
        this.index.set(sha, { bytes, atime: 0, contentType: r?.headers.get('content-type') ?? '' });
        this.dirty = true;
      }
    }
    for (const sha of [...this.index.keys()]) {
      if (!present.has(sha)) { this.index.delete(sha); this.dirty = true; }
    }
    this.total = 0;
    for (const e of this.index.values()) this.total += e.bytes;
    if (this.dirty) this.scheduleFlush();
  }

  has(sha: string): boolean {
    return this.index.has(sha);
  }

  entry(sha: string): WarmEntry | undefined {
    return this.index.get(sha);
  }

  totalBytes(): number {
    return this.total;
  }

  async get(sha: string): Promise<ArrayBuffer | null> {
    const e = this.index.get(sha);
    if (!e) return null;
    e.atime = Date.now();
    this.dirty = true;
    this.scheduleFlush();
    const h = this.hot.get(sha);
    if (h) return h;
    const cache = await caches.open(CACHE_NAME);
    const res = await cache.match(KEY_PREFIX + sha);
    if (!res) {
      // Evicted by the browser under us: forget it, the caller fetches.
      this.index.delete(sha);
      this.total -= e.bytes;
      return null;
    }
    const body = await res.arrayBuffer();
    if (body.byteLength !== e.bytes) {
      // A short body is a truncated write. Serving it would hand the decoder
      // half a texture with no error anywhere; drop it and refetch instead.
      await cache.delete(KEY_PREFIX + sha);
      this.index.delete(sha);
      this.total -= e.bytes;
      return null;
    }
    this.hot.put(sha, body);
    return body;
  }

  /**
   * The hit path the service worker serves from. `get` reads the whole body
   * into the worker and the Response constructor then copies it again; for a
   * 290 MB warm boot that double copy is what the bench measured as SHLS
   * losing a same-day revisit to the browser's own HTTP cache. Here the Cache
   * API's Response goes back as it is and streams from disk.
   *
   * The length check reads the header, not the body: a Cache API entry is
   * committed only once its body is fully written, so the truncation `get`
   * guards against (an OPFS habit) cannot happen here short of the browser
   * corrupting its own store.
   */
  async match(sha: string): Promise<Response | null> {
    const e = this.index.get(sha);
    if (!e) return null;
    e.atime = Date.now();
    this.dirty = true;
    this.scheduleFlush();
    const h = this.hot.get(sha);
    if (h) {
      return new Response(h, { headers: { 'content-type': e.contentType, 'content-length': String(h.byteLength) } });
    }
    const cache = this.cache ??= await caches.open(CACHE_NAME);
    const res = await cache.match(KEY_PREFIX + sha);
    if (!res || Number(res.headers.get('content-length')) !== e.bytes) {
      if (res) await cache.delete(KEY_PREFIX + sha);
      this.index.delete(sha);
      this.total -= e.bytes;
      return null;
    }
    // Re-wrapped (the body still streams, nothing is copied) so the page does
    // not see the cache's internal key as the response URL.
    return new Response(res.body, { status: 200, headers: res.headers });
  }

  private cache: Cache | null = null;

  async put(sha: string, body: ArrayBuffer, contentType: string): Promise<void> {
    if (this.index.has(sha)) return;
    const cache = await caches.open(CACHE_NAME);
    await cache.put(KEY_PREFIX + sha, new Response(body, {
      headers: { 'content-type': contentType, 'content-length': String(body.byteLength) },
    }));
    this.index.set(sha, { bytes: body.byteLength, atime: Date.now(), contentType });
    this.total += body.byteLength;
    this.hot.put(sha, body);
    this.dirty = true;
    this.scheduleFlush();
  }

  async evict(budget: number, pinned: ReadonlySet<string>): Promise<number> {
    if (this.total <= budget) return 0;
    const byAge = [...this.index.entries()].sort((a, b) => a[1].atime - b[1].atime);
    const order = [
      ...byAge.filter(([k]) => !pinned.has(k)),
      ...byAge.filter(([k]) => pinned.has(k)),
    ];
    const cache = await caches.open(CACHE_NAME);
    let freed = 0;
    for (const [sha, e] of order) {
      if (this.total <= budget) break;
      await cache.delete(KEY_PREFIX + sha);
      this.index.delete(sha);
      this.hot.delete(sha);
      this.total -= e.bytes;
      freed += e.bytes;
    }
    this.dirty = true;
    this.scheduleFlush();
    return freed;
  }

  private scheduleFlush(): void {
    if (this.flushTimer) return;
    this.flushTimer = setTimeout(() => {
      this.flushTimer = null;
      void this.flush();
    }, INDEX_FLUSH_MS);
  }

  async flush(): Promise<void> {
    if (!this.dirty) return;
    this.dirty = false;
    const cache = await caches.open(CACHE_NAME);
    await cache.put(INDEX_KEY, new Response(JSON.stringify(Object.fromEntries(this.index)), {
      headers: { 'content-type': 'application/json' },
    }));
  }
}

/** Lowercase hex SHA-256 of a body, via WebCrypto (native, off the JS heap). */
export async function sha256Hex(body: ArrayBuffer): Promise<string> {
  const d = new Uint8Array(await crypto.subtle.digest('SHA-256', body));
  let s = '';
  for (let i = 0; i < d.length; i++) s += d[i].toString(16).padStart(2, '0');
  return s;
}

// The SHLS service worker (shls/src/delivery/sw.ts), in sim time, for the
// engine-in-the-loop bench.
//
// The real worker cannot run here (no browser), so this models what it does
// to the renderer's requests, using the real manifest and the real index
// lookups (shls/src/delivery/manifest.ts). What it keeps from sw.ts:
//   - attach: the manifest crosses the network first (the page awaits it
//     before mounting, the host application), then the boot jobs
//     go out: the index (gzipped copy when the manifest lists one) and every
//     file of the pinned level, up to BOOT_CONCURRENCY at once;
//   - a request for a body already stored is answered next frame (warm);
//     one already on the wire joins it; anything else goes to the network;
//   - AHEAD: a file's meta.json request starts its textures at once;
//   - payloads share the wire's slots (a fixed 3, or SHLS_SW_NETC=adapt for
//     sw.ts's default, wire-cap.ts), ordered boot < demand, a started
//     file first, then arrival (sw.ts's netAcquire without the distance term:
//     the page's dispatcher now decides what is asked for and when);
//   - JSON bypasses the slots.
// What it leaves out: speculative prefetch from pose hints (it only runs
// when the renderer is idle, which a cold bandwidth-bound run never is),
// hashing and eviction (no time or bytes on the wire), the Cache API's read
// latency (under a frame).

import { buildDeliveryIndex, pinnedGroups, validateDeliveryManifest, type DeliveryIndex } from '../../src/delivery/manifest';
import type { DeliveryResource } from '../../src/delivery/types';
import { createWireCap, type WireCap } from '../../src/delivery/wire-cap';

const BOOT_CONCURRENCY = 6;
/** The fixed cap before 0.3.2, and the adaptive cap's floor. The model's
 *  default is 'adapt', as sw.ts's is; SHLS_SW_NETC=3 gives the old worker. */
const NET_CONCURRENCY = 3;
const ORIGIN = 'http://bench';

export interface SwModelNet {
  /** Put `bytes` on the modelled link; `done` runs when the last byte is in,
   *  `firstByte` when the first one is (after the round trip). */
  send(bytes: number, done: () => void, firstByte?: () => void): void;
  /** Sim time, milliseconds. */
  now(): number;
  /** Run `fn` with the next frame's deliveries (a warm answer). */
  nextFrame(fn: () => void): void;
}

interface Ticket { cls: 0 | 1; group: number; seq: number; go: () => void }

export class SwModel {
  readonly index: DeliveryIndex;
  private have = new Set<string>();
  private inflight = new Map<string, Array<() => void>>();
  private waiting: Ticket[] = [];
  private running = 0;
  private bootRunning = 0;
  private bootQueue: DeliveryResource[] = [];
  private seq = 0;
  private started = new Set<number>();
  private attached = false;
  /** Engine requests that arrived before the manifest did: served after. */
  private early: Array<() => void> = [];
  stats = { warmHits: 0, joined: 0, network: 0, networkBytes: 0, ahead: 0, maxCap: 0 };
  /** 'adapt': the cap from wire-cap.ts (sw.ts's `netc=adapt`), else fixed. */
  private wire: WireCap | null;
  private netc: number;

  constructor(manifestJson: unknown, manifestPath: string, private net: SwModelNet, warm: boolean, netc: number | 'adapt' = 'adapt') {
    this.wire = netc === 'adapt' ? createWireCap() : null;
    this.netc = netc === 'adapt' ? NET_CONCURRENCY : netc;
    const m = validateDeliveryManifest(manifestJson);
    this.index = buildDeliveryIndex(m, ORIGIN + manifestPath);
    if (warm) for (const r of m.resources) this.have.add(r.sha256);
  }

  /** The page's attach: the manifest's round trip, then the boot jobs. */
  attach(manifestBytes: number): void {
    this.net.send(manifestBytes, () => {
      this.attached = true;
      const idx = this.byPath(new URL(this.index.manifest.packaging.index_uri, this.index.base).pathname);
      if (idx && !this.have.has(idx.sha256)) this.bootQueue.push(idx);
      for (const g of pinnedGroups(this.index)) {
        for (const u of this.index.groupUrls.get(g.id) ?? []) {
          const r = this.index.byUrl.get(u);
          if (r && !this.have.has(r.sha256)) this.bootQueue.push(r);
        }
      }
      this.pumpBoot();
      for (const f of this.early.splice(0)) f();
    });
  }

  private byPath(p: string): DeliveryResource | undefined {
    return this.index.byUrl.get(ORIGIN + p);
  }

  /** A renderer request. Returns false if the URL is not the scene's (the
   *  caller then sends it straight to the network). */
  request(urlPath: string, deliver: () => void): boolean {
    if (!this.attached) {
      // The page awaited attach before mounting, so this does not happen in
      // the app; kept so a bench ordering change cannot drop a request.
      this.early.push(() => { if (!this.request(urlPath, deliver)) this.net.send(0, deliver); });
      return true;
    }
    const r = this.byPath(urlPath);
    if (!r) return false;
    if (r.role === 'payload' && r.group != null && r.uri.endsWith('meta.json')) {
      for (const u of this.index.groupUrls.get(r.group) ?? []) {
        const t = this.index.byUrl.get(u);
        if (t && t !== r && !this.have.has(t.sha256) && !this.inflight.has(t.sha256)) {
          this.stats.ahead++;
          this.fetch(t, 1, null);
        }
      }
    }
    if (this.have.has(r.sha256)) {
      this.stats.warmHits++;
      this.net.nextFrame(deliver);
      return true;
    }
    const waiters = this.inflight.get(r.sha256);
    if (waiters) {
      this.stats.joined++;
      waiters.push(deliver);
      return true;
    }
    this.fetch(r, 1, deliver);
    return true;
  }

  private fetch(r: DeliveryResource, cls: 0 | 1, deliver: (() => void) | null, onDone?: () => void): void {
    const waiters: Array<() => void> = deliver ? [deliver] : [];
    this.inflight.set(r.sha256, waiters);
    const gz = r.encodings?.find((e) => e.encoding === 'gzip');
    const bytes = gz ? gz.bytes : r.bytes;
    const finish = () => {
      this.have.add(r.sha256);
      this.inflight.delete(r.sha256);
      this.stats.network++;
      this.stats.networkBytes += bytes;
      for (const w of waiters) w();
      onDone?.();
    };
    if (r.uri.endsWith('.json')) {
      this.net.send(bytes, finish);
      return;
    }
    this.waiting.push({
      cls, group: r.group ?? -1, seq: this.seq++,
      go: () => {
        const sentAt = this.net.now();
        this.net.send(bytes, () => {
          this.wire?.done(this.net.now(), bytes);
          this.running--;
          finish();
          this.dispatch();
        }, () => this.wire?.firstByte(this.net.now(), this.net.now() - sentAt));
      },
    });
    this.dispatch();
  }

  private dispatch(): void {
    const cap = this.wire ? this.wire.cap() : this.netc;
    this.stats.maxCap = Math.max(this.stats.maxCap, cap);
    while (this.running < cap && this.waiting.length > 0) {
      let best = 0;
      for (let i = 1; i < this.waiting.length; i++) {
        const a = this.waiting[i]; const b = this.waiting[best];
        const as = this.started.has(a.group); const bs = this.started.has(b.group);
        if (a.cls !== b.cls ? a.cls < b.cls : as !== bs ? as : a.seq < b.seq) best = i;
      }
      const t = this.waiting.splice(best, 1)[0];
      this.started.add(t.group);
      this.running++;
      t.go();
    }
  }

  /** The wire estimate, for the run's JSON. */
  wireSnapshot() { return this.wire?.snapshot() ?? null; }

  private pumpBoot(): void {
    while (this.bootRunning < BOOT_CONCURRENCY && this.bootQueue.length > 0) {
      const r = this.bootQueue.shift() as DeliveryResource;
      if (this.have.has(r.sha256) || this.inflight.has(r.sha256)) continue;
      this.bootRunning++;
      this.fetch(r, 0, null, () => { this.bootRunning--; this.pumpBoot(); });
    }
  }
}

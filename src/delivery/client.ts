// SHLS delivery client: the page half. Registers the service worker (sw.ts),
// attaches a scene's delivery manifest, and streams camera hints to it.
//
// Degrades to nothing: if service workers are unavailable, registration fails,
// or the worker does not take control in time, every method resolves to a
// no-op and the renderer's requests go to the network exactly as they would
// without SHLS. A transport layer that can break the scene is worse than none.
//
//   const shls = await installShls('/shls-sw.js');
//   await shls.attach(manifestUrl, lodParams);   // before the renderer loads
//   shls.hint(manifestUrl, { pos, fwd, vel });   // every frame is fine; throttled
//
// Spec: SPEC.md, section 17.

import type { CameraHint, DeliveryStats, FromSw, RendererLodParams, SceneStatus, ToSw } from './types';

/** How long to wait for a first-visit worker to take control of the page. */
const CONTROL_TIMEOUT_MS = 3000;
/** Hints are cheap to send but each one re-runs the predictor in the worker. */
const HINT_INTERVAL_MS = 150;

export interface ShlsClient {
  /** True when a worker controls this page and requests go through it. */
  readonly active: boolean;
  attach(manifestUrl: string, params: RendererLodParams): Promise<boolean>;
  hint(manifestUrl: string, hint: CameraHint): void;
  /** The renderer's LOD settings changed; the predictor must follow. */
  params(manifestUrl: string, params: RendererLodParams): void;
  /** Stop the worker intercepting any scene (the off switch). */
  detach(): Promise<void>;
  status(manifestUrl: string): Promise<SceneStatus | null>;
  stats(): Promise<DeliveryStats | null>;
  resetStats(): Promise<void>;
  /** Ask the browser not to evict this origin's storage under pressure. The
   *  warm tier is worthless if it is the first thing cleared. Window-only API,
   *  which is why it lives here and not in the worker. */
  persist(): Promise<boolean>;
}

const inactive: ShlsClient = {
  active: false,
  attach: async () => false,
  hint: () => {},
  params: () => {},
  detach: async () => {},
  status: async () => null,
  stats: async () => null,
  resetStats: async () => {},
  persist: async () => false,
};

function ask<T extends FromSw>(worker: ServiceWorker, msg: ToSw, timeoutMs = 10_000): Promise<T | null> {
  return new Promise((resolve) => {
    const ch = new MessageChannel();
    const timer = setTimeout(() => resolve(null), timeoutMs);
    ch.port1.onmessage = (e: MessageEvent<T>) => { clearTimeout(timer); resolve(e.data); };
    worker.postMessage(msg, [ch.port2]);
  });
}

async function waitForControl(): Promise<ServiceWorker | null> {
  const c = navigator.serviceWorker.controller;
  if (c) return c;
  return new Promise((resolve) => {
    const timer = setTimeout(() => resolve(navigator.serviceWorker.controller), CONTROL_TIMEOUT_MS);
    navigator.serviceWorker.addEventListener('controllerchange', () => {
      clearTimeout(timer);
      resolve(navigator.serviceWorker.controller);
    }, { once: true });
  });
}

export async function installShls(swUrl: string, scope = '/'): Promise<ShlsClient> {
  if (typeof navigator === 'undefined' || !('serviceWorker' in navigator)) return inactive;
  try {
    // Classic, not type:'module': sw.ts is bundled to one self-contained
    // script, and module workers are the part of this API browsers adopted last.
    await navigator.serviceWorker.register(swUrl, { scope });
  } catch {
    return inactive;
  }
  const worker = await waitForControl();
  if (!worker) return inactive;

  const lastHint = new Map<string, number>();
  return {
    active: true,
    async attach(manifestUrl, params) {
      const r = await ask<Extract<FromSw, { type: 'attached' }>>(worker, { type: 'attach', manifestUrl, params });
      return !!r?.ok;
    },
    hint(manifestUrl, hint) {
      const now = performance.now();
      if (now - (lastHint.get(manifestUrl) ?? -Infinity) < HINT_INTERVAL_MS) return;
      lastHint.set(manifestUrl, now);
      worker.postMessage({ type: 'hint', manifestUrl, hint } satisfies ToSw);
    },
    params(manifestUrl, params) {
      worker.postMessage({ type: 'params', manifestUrl, params } satisfies ToSw);
    },
    async detach() {
      await ask(worker, { type: 'detach' });
    },
    async status(manifestUrl) {
      const r = await ask<Extract<FromSw, { type: 'status' }>>(worker, { type: 'status', manifestUrl });
      return r?.status ?? null;
    },
    async stats() {
      const r = await ask<Extract<FromSw, { type: 'stats' }>>(worker, { type: 'stats' });
      return r?.stats ?? null;
    },
    async resetStats() {
      await ask(worker, { type: 'reset-stats' });
    },
    async persist() {
      try {
        if (await navigator.storage?.persisted?.()) return true;
        return (await navigator.storage?.persist?.()) ?? false;
      } catch {
        return false;
      }
    },
  };
}

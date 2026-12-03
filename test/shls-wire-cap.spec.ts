// Logic regression: SHLS's wire cap (shls/src/delivery/wire-cap.ts), the
// number of transfers the service worker keeps on the wire.
//
// Pinned here: the cap is the fixed minimum until the link is measured; it
// grows to cover bandwidth x round trip on a long fat link and stays at the
// minimum on a short thin one; the rate is taken over BUSY time, so idle gaps
// between transfers do not read as a slow link; it never passes the maximum.
// The measured effect (first picture 3.6 -> 1.9 s at 300 Mbit/s 200 ms, no
// change on slower links) lives on the engine-in-the-loop bench, not here.

import { test, expect } from '@playwright/test';
import { createWireCap } from '../src/delivery/wire-cap';

const MB = 1e6;

/** Transfers of `bytes` over a link of `mbps` with round trip `rttMs`, `n`
 *  at a time, back to back: each gets the link to itself for its body. */
function drive(cap: ReturnType<typeof createWireCap>, o: { mbps: number; rttMs: number; bytes: number; count: number; gapMs?: number }) {
  let t = 0;
  const bodyMs = (o.bytes * 8) / (o.mbps * 1e3);
  for (let i = 0; i < o.count; i++) {
    t += o.rttMs;
    cap.firstByte(t, o.rttMs);
    t += bodyMs;
    cap.done(t, o.bytes);
    t += o.gapMs ?? 0;
  }
}

test.describe('wire cap', () => {
  test('the minimum until the link has been measured', () => {
    const cap = createWireCap({ minCap: 3 });
    expect(cap.cap()).toBe(3);
    cap.firstByte(200, 200);
    cap.done(300, MB);
    expect(cap.cap()).toBe(3);
  });

  test('a long fat link: enough transfers to cover bandwidth x round trip', () => {
    // 300 Mbit/s, 200 ms: 7.5 MB in flight; 1.4 MB textures -> ~8 with headroom.
    const cap = createWireCap({ minCap: 3, maxCap: 16 });
    drive(cap, { mbps: 300, rttMs: 200, bytes: 1.4 * MB, count: 12 });
    const s = cap.snapshot();
    expect(s.rttMs).toBe(200);
    expect(s.mbps!).toBeGreaterThan(290);
    expect(s.mbps!).toBeLessThan(310);
    expect(cap.cap()).toBeGreaterThanOrEqual(7);
    expect(cap.cap()).toBeLessThanOrEqual(10);
  });

  test('a short or thin link stays at the minimum', () => {
    const near = createWireCap({ minCap: 3 });
    drive(near, { mbps: 100, rttMs: 20, bytes: 1.3 * MB, count: 12 });
    expect(near.cap()).toBe(3);
    const thin = createWireCap({ minCap: 3 });
    drive(thin, { mbps: 25, rttMs: 130, bytes: 1.2 * MB, count: 12 });
    expect(thin.cap()).toBe(3);
  });

  test('idle time between transfers is not read as a slow link', () => {
    const cap = createWireCap({ minCap: 3, maxCap: 16 });
    drive(cap, { mbps: 300, rttMs: 200, bytes: 1.4 * MB, count: 12, gapMs: 2000 });
    expect(cap.snapshot().mbps!).toBeGreaterThan(290);
    expect(cap.cap()).toBeGreaterThanOrEqual(7);
  });

  test('the round trip is the smallest recent one, and the cap has a ceiling', () => {
    const cap = createWireCap({ minCap: 3, maxCap: 6, rttSamples: 4 });
    drive(cap, { mbps: 1000, rttMs: 300, bytes: MB, count: 6 });
    cap.firstByte(10_000, 900);
    cap.done(10_010, MB);
    expect(cap.snapshot().rttMs).toBe(300);
    expect(cap.cap()).toBe(6);
  });
});

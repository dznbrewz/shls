// Logic regression — shls/src/abr-controller.ts.
//
// Pure-logic, no PlayCanvas, no DOM. Covers the four contract corners:
//   1) EWMA convergence on a steady throughput stream.
//   2) Coverage gate produces the right mode at the three breakpoints.
//   3) Failure throttle: 3 consecutive zero-throughput samples → cap=1
//      and shouldDowngradeInFlight() true; one success resets it.
//   4) Parallelism scaling: low/middle/high throughput → 3 / 3 / 6.
//
// The throughput examples use clean math:
//   10 Mbps for 1 second over a 1,250,000-byte payload (10,000,000 bits).
//   bits = bytes * 8; mbps = bits / (ms/1000) / 1e6 → (bytes*8)/(ms*1000).

import { test, expect } from '@playwright/test';

import { ABRController } from '../src/abr-controller';

// ---------- helpers ----------

/** A payload sized to deliver `mbps` over `elapsedMs` ms. */
function bytesFor(mbps: number, elapsedMs: number): number {
  // mbps * 1e6 = bits/s. bits = bits/s * (ms/1000). bytes = bits / 8.
  return Math.round((mbps * 1e6 * (elapsedMs / 1000)) / 8);
}

// ---------- 1) EWMA convergence ----------

test('EWMA: 10 samples at 10 Mbps converges to ~10 Mbps (init 5)', () => {
  const abr = new ABRController(); // defaults: initialMbps=5, alpha=0.3, window=5
  // Each sample is "1 MB delivered in 800 ms" → 10 Mbps.
  const bytes = bytesFor(10, 800);
  for (let i = 0; i < 10; i++) abr.recordSample(bytes, 800, true);

  const mbps = abr.getMbps();
  // After 10 samples of identical instant throughput, harmonic mean of the
  // window is 10 exactly; EWMA on a flat 10 with α=0.3 from init 5 reaches
  // ~9.72 by sample 10. Tolerate ±0.5 to make the test robust to FP noise.
  expect(mbps).toBeGreaterThan(9.5);
  expect(mbps).toBeLessThanOrEqual(10.0 + 1e-9);
});

test('EWMA: init value is initialMbps before any samples', () => {
  const abr = new ABRController({ initialMbps: 7 });
  expect(abr.getMbps()).toBeCloseTo(7, 5);
});

test('EWMA: a single slow sample pulls the harmonic mean down sharply', () => {
  const abr = new ABRController({ initialMbps: 10 });
  // 4 fast (20 Mbps) + 1 slow (1 Mbps).
  for (let i = 0; i < 4; i++) abr.recordSample(bytesFor(20, 500), 500, true);
  const beforeSlow = abr.getMbps();
  abr.recordSample(bytesFor(1, 500), 500, true);
  const afterSlow = abr.getMbps();

  // Harmonic mean of [20,20,20,20,1] = 5 / (4/20 + 1/1) = 5/1.2 ≈ 4.17.
  // Arithmetic mean of the same window is 16.2; HM-EWMA must be strictly
  // below it and strictly below the 4-sample baseline — that's the whole
  // point of harmonic mean as the bandwidth aggregator (conservative).
  expect(afterSlow).toBeLessThan(beforeSlow);
  expect(afterSlow).toBeLessThan(16.2);
});

// ---------- 2) Coverage modes ----------

test('mode: coverage 0.5 → startup', () => {
  const abr = new ABRController();
  const visible = [
    { chunk_id: 'a', screenArea: 100 },
    { chunk_id: 'b', screenArea: 100 },
  ];
  const loaded = new Map<string, number | null>([['a', 2]]); // only 'a' loaded
  expect(abr.getCoverage(visible, loaded)).toBeCloseTo(0.5, 5);
  expect(abr.getMode()).toBe('startup');
});

test('mode: coverage 0.85 → partial', () => {
  const abr = new ABRController();
  const visible = [
    { chunk_id: 'a', screenArea: 85 },
    { chunk_id: 'b', screenArea: 15 },
  ];
  const loaded = new Map<string, number | null>([['a', 1]]);
  expect(abr.getCoverage(visible, loaded)).toBeCloseTo(0.85, 5);
  expect(abr.getMode()).toBe('partial');
});

test('mode: coverage 0.97 → refinement', () => {
  const abr = new ABRController();
  const visible = [
    { chunk_id: 'a', screenArea: 97 },
    { chunk_id: 'b', screenArea: 3 },
  ];
  const loaded = new Map<string, number | null>([['a', 1]]);
  expect(abr.getCoverage(visible, loaded)).toBeCloseTo(0.97, 5);
  expect(abr.getMode()).toBe('refinement');
});

test('mode: no coverage measurement yet → startup (safest default)', () => {
  const abr = new ABRController();
  expect(abr.getMode()).toBe('startup');
});

test('shouldAllowRequest: startup approves only coarsest LOD', () => {
  const abr = new ABRController();
  // Force startup mode.
  abr.getCoverage([{ chunk_id: 'a', screenArea: 1 }], new Map());
  expect(abr.getMode()).toBe('startup');

  // Coarsest is 0 (lod ladder ascends; coarsest=lowest id in pickBestVariant).
  expect(
    abr.shouldAllowRequest({ target_lod: 0, byte_size: 1000, coarsest_lod: 0 }),
  ).toBe(true);
  expect(
    abr.shouldAllowRequest({ target_lod: 2, byte_size: 1000, coarsest_lod: 0 }),
  ).toBe(false);
});

test('shouldAllowRequest: refinement approves any LOD', () => {
  const abr = new ABRController();
  abr.getCoverage(
    [{ chunk_id: 'a', screenArea: 1 }],
    new Map<string, number | null>([['a', 2]]),
  );
  expect(abr.getMode()).toBe('refinement');
  expect(
    abr.shouldAllowRequest({ target_lod: 3, byte_size: 1_000_000, coarsest_lod: 0 }),
  ).toBe(true);
});

test('shouldAllowRequest: partial enforces byte budget vs EWMA', () => {
  // Set ABR to a known 10 Mbps + force partial mode.
  const abr = new ABRController({ initialMbps: 10, frameBudgetMs: 33 });
  abr.getCoverage(
    [
      { chunk_id: 'a', screenArea: 85 },
      { chunk_id: 'b', screenArea: 15 },
    ],
    new Map<string, number | null>([['a', 1]]),
  );
  expect(abr.getMode()).toBe('partial');

  // bits available in 33ms at 10Mbps = 10e6 * 0.033 = 330_000 bits = 41_250 bytes.
  // A 1KB request should fit; a 1MB request shouldn't.
  expect(
    abr.shouldAllowRequest({ target_lod: 1, byte_size: 1000, coarsest_lod: 0 }),
  ).toBe(true);
  expect(
    abr.shouldAllowRequest({ target_lod: 1, byte_size: 1_000_000, coarsest_lod: 0 }),
  ).toBe(false);
});

// ---------- 3) Failure throttle ----------

test('failure throttle: 3 consecutive failures → cap=1 + shouldDowngradeInFlight', () => {
  const abr = new ABRController();
  // Seed with some successes so the throughput is real.
  for (let i = 0; i < 3; i++) abr.recordSample(bytesFor(20, 500), 500, true);
  expect(abr.shouldDowngradeInFlight()).toBe(false);

  abr.recordSample(0, 0, false);
  abr.recordSample(0, 0, false);
  expect(abr.shouldDowngradeInFlight()).toBe(false); // only 2 so far
  expect(abr.getParallelismCap()).not.toBe(1);

  abr.recordSample(0, 0, false);
  expect(abr.shouldDowngradeInFlight()).toBe(true);
  expect(abr.getParallelismCap()).toBe(1);
});

test('failure throttle: one success resets the failure counter', () => {
  const abr = new ABRController();
  for (let i = 0; i < 3; i++) abr.recordSample(0, 0, false);
  expect(abr.shouldDowngradeInFlight()).toBe(true);
  abr.recordSample(bytesFor(10, 500), 500, true);
  expect(abr.shouldDowngradeInFlight()).toBe(false);
});

test('failure throttle: degenerate success sample (bytes=0) counts as failure', () => {
  const abr = new ABRController();
  abr.recordSample(0, 100, true);
  abr.recordSample(0, 100, true);
  abr.recordSample(0, 100, true);
  expect(abr.shouldDowngradeInFlight()).toBe(true);
});

// ---------- 4) Parallelism scaling ----------

test('parallelism: cold-start (initialMbps=5) → cap=3 (low band)', () => {
  const abr = new ABRController({ initialMbps: 5 });
  expect(abr.getParallelismCap()).toBe(3);
});

test('parallelism: 3 Mbps steady-state → cap=3', () => {
  const abr = new ABRController({ initialMbps: 3 });
  for (let i = 0; i < 10; i++) abr.recordSample(bytesFor(3, 800), 800, true);
  expect(abr.getMbps()).toBeLessThanOrEqual(5);
  expect(abr.getParallelismCap()).toBe(3);
});

test('parallelism: 30 Mbps steady-state → cap=6', () => {
  const abr = new ABRController({ initialMbps: 25 });
  for (let i = 0; i < 10; i++) abr.recordSample(bytesFor(30, 800), 800, true);
  expect(abr.getMbps()).toBeGreaterThanOrEqual(25);
  expect(abr.getParallelismCap()).toBe(6);
});

test('parallelism: failure throttle overrides high-bandwidth cap', () => {
  const abr = new ABRController({ initialMbps: 30 });
  // High throughput baseline.
  for (let i = 0; i < 5; i++) abr.recordSample(bytesFor(30, 500), 500, true);
  expect(abr.getParallelismCap()).toBe(6);
  // 3 failures override.
  abr.recordSample(0, 0, false);
  abr.recordSample(0, 0, false);
  abr.recordSample(0, 0, false);
  expect(abr.getParallelismCap()).toBe(1);
});

// ---------- snapshot ----------

test('snapshot: surfaces all internal state', () => {
  const abr = new ABRController({ initialMbps: 10 });
  abr.recordSample(bytesFor(10, 500), 500, true);
  abr.getCoverage(
    [{ chunk_id: 'a', screenArea: 100 }],
    new Map<string, number | null>([['a', 1]]),
  );
  const snap = abr.snapshot();
  expect(snap.mbps).toBeGreaterThan(0);
  expect(snap.mode).toBe('refinement');
  expect(snap.window_size).toBe(1);
  expect(snap.consecutive_failures).toBe(0);
  expect(snap.coverage).toBeCloseTo(1, 5);
  // Step 6 additions: warm/cold partitioning surfaces in the snapshot too.
  expect(snap.warm_hits).toBe(0);
  expect(snap.cold_samples).toBe(1);
});

// ---------- 5) Warm/cold partitioning (SHLS step 6) ----------
//
// Contract: source==='opfs' bumps warmHits and bypasses EWMA + failure
// throttle. source==='network' (also the default) preserves all existing
// behaviour. Mixing the two never lets an OPFS hit pollute the throughput
// estimate.

test('warm/cold: OPFS sample bumps warmHits, leaves EWMA untouched', () => {
  const abr = new ABRController({ initialMbps: 5 });
  const before = abr.getMbps();
  // Realistic OPFS read: 1 MB delivered in 1 ms → would be ~8000 Mbps if
  // we fed it through. Verify we DON'T.
  abr.recordSample(1_000_000, 1, true, 'opfs');
  expect(abr.getMbps()).toBeCloseTo(before, 5);
  expect(abr.getWarmHits()).toBe(1);
  expect(abr.getColdSamples()).toBe(0);
});

test('warm/cold: network sample preserves existing EWMA behaviour', () => {
  const abr = new ABRController({ initialMbps: 5 });
  abr.recordSample(bytesFor(10, 800), 800, true, 'network');
  // 1 sample at 10 Mbps with α=0.3 from init=5 → 0.3*10 + 0.7*5 = 6.5.
  expect(abr.getMbps()).toBeCloseTo(6.5, 5);
  expect(abr.getWarmHits()).toBe(0);
  expect(abr.getColdSamples()).toBe(1);
});

test('warm/cold: mixed sequence — 5 network @ 10 Mbps + 5 OPFS → EWMA still ~10', () => {
  const abr = new ABRController({ initialMbps: 5 });
  for (let i = 0; i < 5; i++) {
    abr.recordSample(bytesFor(10, 800), 800, true, 'network');
  }
  const afterNetwork = abr.getMbps();
  // 5 OPFS samples — these would deliver "infinite" Mbps if fed; verify
  // they don't move the EWMA AT ALL.
  for (let i = 0; i < 5; i++) {
    abr.recordSample(1_000_000, 1, true, 'opfs');
  }
  expect(abr.getMbps()).toBeCloseTo(afterNetwork, 9);
  // After 5 samples of 10 Mbps starting from init=5 with α=0.3,
  // EWMA converges to ~8.31 — strictly bounded between init and steady-state.
  expect(abr.getMbps()).toBeGreaterThan(7);
  expect(abr.getMbps()).toBeLessThan(10.0 + 1e-9);
  expect(abr.getWarmHits()).toBe(5);
  expect(abr.getColdSamples()).toBe(5);
});

test('warm/cold: source defaults to network when omitted', () => {
  const abr = new ABRController({ initialMbps: 5 });
  // No source arg — must be treated as network (back-compat).
  abr.recordSample(bytesFor(10, 800), 800, true);
  expect(abr.getColdSamples()).toBe(1);
  expect(abr.getWarmHits()).toBe(0);
  // EWMA must have moved — same as the explicit-network case above.
  expect(abr.getMbps()).toBeCloseTo(6.5, 5);
});

test('warm/cold: OPFS hit bypasses the failure throttle (does NOT reset it)', () => {
  const abr = new ABRController();
  // Drive the failure counter to 2 (one short of the threshold).
  abr.recordSample(0, 0, false, 'network');
  abr.recordSample(0, 0, false, 'network');
  expect(abr.shouldDowngradeInFlight()).toBe(false);
  // OPFS hit lands — should NOT reset the network-failure counter, since
  // a warm hit tells us nothing about network health.
  abr.recordSample(1_000_000, 1, true, 'opfs');
  expect(abr.shouldDowngradeInFlight()).toBe(false);
  // One more network failure → threshold reached.
  abr.recordSample(0, 0, false, 'network');
  expect(abr.shouldDowngradeInFlight()).toBe(true);
});

test('warm/cold: OPFS hit is not a failure even when bytes=0 or ms=0', () => {
  const abr = new ABRController();
  // Degenerate-looking OPFS sample (e.g. zero-byte placeholder fetched
  // from cache). Must still count as warm, not failure.
  abr.recordSample(0, 0, true, 'opfs');
  expect(abr.getWarmHits()).toBe(1);
  expect(abr.shouldDowngradeInFlight()).toBe(false);
});

// ---------- 6) Concurrency-aware throughput (bug fix 2026-05-21) ----------
//
// Field bug: real-user browser logs showed
//   `fetch network 18109.5KB 1947ms ok (ewma=0.2Mbps mode=startup)`
// while the actual link was delivering 18 MB in ~2 s ≈ 72 Mbps. Cause:
// when N fetches run in parallel, each completion sees the full wall-clock
// window but only its own bytes, so the naive math `bytes/elapsed` reads as
// ~1/N of the pipe. ABR pinned the LOD cap to coarsest and never recovered.
//
// Contract for the fix: an optional `inFlight` arg multiplies the per-sample
// instant Mbps. inFlight=1 is the legacy (sequential) behaviour and MUST
// match the unfixed math exactly. inFlight=N matches HLS/DASH practice.

test('concurrency: inFlight=1 produces identical EWMA to legacy (no inFlight) math', () => {
  // Same fetch series (10 Mbps × 10 samples × 800 ms) on two controllers:
  // one with inFlight=1, one with no arg. They must match to FP precision.
  const legacy = new ABRController();
  const explicitOne = new ABRController();
  const bytes = bytesFor(10, 800);
  for (let i = 0; i < 10; i++) {
    legacy.recordSample(bytes, 800, true); // default source + default inFlight
    explicitOne.recordSample(bytes, 800, true, 'network', 1);
  }
  expect(explicitOne.getMbps()).toBeCloseTo(legacy.getMbps(), 9);
});

test('concurrency: 6 parallel samples report ~6× the sequential per-sample rate', () => {
  // Each fetch: 1 MB delivered in 800 ms → per-sample wire = 10 Mbps.
  // 6 such fetches in parallel → pipe = 60 Mbps. ABR with inFlight=6 must
  // see ~60, not ~10.
  const sequential = new ABRController({ initialMbps: 10 });
  const parallel = new ABRController({ initialMbps: 10 });
  const bytes = bytesFor(10, 800);
  // Enough iterations for both EWMAs to converge well past the init bias.
  // α=0.3 → ~0.7^N residual; N=20 ⇒ residual ≈ 0.0008 ⇒ both within
  // 0.1% of their steady-state (10 and 60 respectively).
  for (let i = 0; i < 20; i++) {
    sequential.recordSample(bytes, 800, true, 'network', 1);
    parallel.recordSample(bytes, 800, true, 'network', 6);
  }
  // Sequential converges toward 10 Mbps; parallel toward 60 Mbps.
  expect(sequential.getMbps()).toBeGreaterThan(9.5);
  expect(sequential.getMbps()).toBeLessThan(10.5);
  expect(parallel.getMbps()).toBeGreaterThan(55);
  expect(parallel.getMbps()).toBeLessThan(65);
  // Ratio: parallel ≈ 6× sequential at steady state. Tolerance ±15%.
  const ratio = parallel.getMbps() / sequential.getMbps();
  expect(ratio).toBeGreaterThan(5.0);
  expect(ratio).toBeLessThan(7.0);
});

test('concurrency: mixed sequential + parallel produces a smooth EWMA ramp (no spikes)', () => {
  // Drive a realistic-ish trace: 3 sequential samples at 10 Mbps, then 3
  // parallel-of-6 samples at 10 Mbps per fetch (= 60 Mbps pipe). The EWMA
  // must rise monotonically without ever exceeding 60.
  const abr = new ABRController({ initialMbps: 10 });
  const samples: number[] = [];
  const bytes = bytesFor(10, 800);
  for (let i = 0; i < 3; i++) {
    abr.recordSample(bytes, 800, true, 'network', 1);
    samples.push(abr.getMbps());
  }
  for (let i = 0; i < 3; i++) {
    abr.recordSample(bytes, 800, true, 'network', 6);
    samples.push(abr.getMbps());
  }
  // Monotone non-decreasing across the parallel transition.
  for (let i = 1; i < samples.length; i++) {
    expect(samples[i]).toBeGreaterThanOrEqual(samples[i - 1] - 1e-9);
  }
  // Bounded by the pipe rate (no overshoot from the concurrency multiplier
  // applied to an already-high-throughput window).
  for (const m of samples) expect(m).toBeLessThanOrEqual(60 + 1e-6);
  // The last (post-parallel) value must clearly exceed the last sequential
  // value — the fix is doing something, not a no-op.
  expect(samples[5]).toBeGreaterThan(samples[2] + 1);
});

test('concurrency: the field-bug scenario (18 MB total / 1947 ms / 6 in-flight) yields 50-100 Mbps', () => {
  // Field log line (paraphrased): a parallel batch of 6 fetches finishes
  // around the same wall-clock window, total ~18 MB pulled in ~1.947 s.
  // The user-observed pre-fix EWMA was 0.2 Mbps. Real-world pipe rate:
  //   18 MB / 1.947 s = 18_874_368 B / 1.947 s ≈ 75 Mbps.
  // Model: each of the 6 fetches sees its own slice (~3 MB) and the same
  // wall-clock elapsed (~1947 ms). Per-sample naive Mbps:
  //   bytes_each = 18_874_368 / 6 = 3_145_728
  //   (3_145_728 * 8) / 1.947 / 1e6 ≈ 12.93 Mbps  ← the undercount
  // ×6 in-flight correction → ~77.6 Mbps per sample. Window of 6 such
  // samples → harmonic mean = 77.6. EWMA from initialMbps=5 with α=0.3,
  // converging across 6 batches → low-70s.
  const abr = new ABRController({ initialMbps: 5 });
  const BYTES_TOTAL = 18 * 1024 * 1024; // 18 MB
  const ELAPSED_MS = 1947;
  const IN_FLIGHT = 6;
  const BYTES_PER_FETCH = Math.round(BYTES_TOTAL / IN_FLIGHT);
  // Pre-fix sanity: confirm the naive math really does report ~13 Mbps,
  // i.e. the undercount we're correcting. (Same controller, inFlight=1.)
  const preFix = new ABRController({ initialMbps: 5 });
  for (let i = 0; i < 6; i++) {
    preFix.recordSample(BYTES_PER_FETCH, ELAPSED_MS, true, 'network', 1);
  }
  expect(preFix.getMbps()).toBeLessThan(20); // confirms the bug pathology shape
  // Post-fix: simulate a steady run of batches, all 6 fetches reporting
  // back with inFlight=6. EWMA should land in 50-100 Mbps band.
  for (let i = 0; i < 6; i++) {
    abr.recordSample(BYTES_PER_FETCH, ELAPSED_MS, true, 'network', IN_FLIGHT);
  }
  const mbps = abr.getMbps();
  expect(mbps).toBeGreaterThan(50);
  expect(mbps).toBeLessThan(100);
  // And ABR must NOT be stuck at sub-1Mbps anymore (the field-bug pathology).
  expect(mbps).toBeGreaterThan(1);
  // High throughput should unlock the full parallelism cap, not throttle to 3.
  expect(abr.getParallelismCap()).toBe(6);
});

test('concurrency: defensive clamp — inFlight=0 or NaN behaves like inFlight=1', () => {
  // Caller bug: passes 0 (e.g. read the in-flight count after removing
  // *this* fetch from the map). We must clamp to ≥1, not zero the rate.
  const reference = new ABRController({ initialMbps: 5 });
  const zeroInFlight = new ABRController({ initialMbps: 5 });
  const nanInFlight = new ABRController({ initialMbps: 5 });
  const bytes = bytesFor(10, 800);
  for (let i = 0; i < 5; i++) {
    reference.recordSample(bytes, 800, true, 'network', 1);
    zeroInFlight.recordSample(bytes, 800, true, 'network', 0);
    nanInFlight.recordSample(bytes, 800, true, 'network', Number.NaN);
  }
  expect(zeroInFlight.getMbps()).toBeCloseTo(reference.getMbps(), 9);
  expect(nanInFlight.getMbps()).toBeCloseTo(reference.getMbps(), 9);
});

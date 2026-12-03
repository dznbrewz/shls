// SHLS ABR controller — adaptive-bitrate + bandwidth feedback. See SPEC.md §7.
//
// Pure logic. No PlayCanvas, no worker, no DOM. Fed by per-fetch completions
// (bytes, ms, ok) from the fetch worker; consumed by the chunk manager to
// (a) supply a live `bandwidth_bps` to the SHLS scheduler's budget, (b) gate
// requests against a coverage-driven mode (startup/partial/refinement), and
// (c) clamp fetch-worker concurrency in lockstep with measured throughput.
//
// Contract — owner: this module. Spec frozen until v0.2.
//
//   Throughput EWMA:
//     Per fetch (byteLen, elapsedMs) → instant Mbps. Window of the last N=5
//     samples; combined via harmonic mean (matches HLS/DASH practice — a
//     single slow fetch dominates the estimate, which is the conservative
//     behaviour we want for a streaming engine). Smoothed across windows
//     with EWMA α=0.3. Init at 5 Mbps so the first 5 fetches behave like a
//     cold start, not a 50 Mbps cliff-dive.
//
//   Coverage gate:
//     coverage = Σ(visible[i].screenArea where loaded[i] != null)
//              / Σ(visible[i].screenArea)
//     • <0.80 → 'startup'    — clamp desired LODs to coarsest available.
//     • ≥0.95 → 'refinement' — use scheduler's desired LOD unchanged.
//     • else  → 'partial'    — fetch only if EWMA can deliver the byte cost
//                              within `frame_budget_ms` (default 33 ms).
//
//   Parallelism cap:
//     Default 6. <5 Mbps → 3. >25 Mbps → 6. (Linear interp in between is
//     out of scope; the three discrete tiers match fetch-worker's
//     `set_concurrency` envelope.)
//
//   Failure throttle:
//     A "failure sample" is recordSample(*, *, ok=false) OR a sample whose
//     measured throughput rounds to zero. 3 consecutive failure samples →
//     parallelism cap drops to 1, and `shouldDowngradeInFlight()` returns
//     true (chunk manager downgrades any in-flight desired LODs by 1).
//     The first non-failure recordSample resets the failure counter.
//
//   Warm vs cold partitioning (SHLS step 6):
//     `source: 'opfs' | 'network'` distinguishes OPFS warm-cache hits from
//     real network fetches. OPFS reads are essentially zero-latency and
//     would otherwise skew the EWMA toward infinity (and the scheduler
//     would over-promote LODs because "bandwidth is huge"). Policy:
//       • source==='opfs'    → bump `warmHits`. Do NOT feed the EWMA.
//                              Do NOT count as a failure either (a warm
//                              hit is a success, just an out-of-band one).
//       • source==='network' → existing behaviour. Feeds EWMA + failure
//                              throttle. `coldSamples` increments on every
//                              call so diagnostics can show "real fetches
//                              measured" alongside the warm count.
//     `source` defaults to 'network' for back-compat with call sites that
//     don't yet thread the field through.
//
//   Concurrency-aware throughput (bug fix 2026-05-21):
//     When N fetches run in parallel, each completion reports `elapsed_ms`
//     as wall-clock duration (which spans the entire batch) but `bytes` is
//     only that single fetch's payload. The naive math `bytes / elapsed`
//     undercounts the pipe by roughly the in-flight concurrency — e.g. 6
//     parallel fetches of 3 MB each over 2 s would read as ~12 Mbps when
//     the actual link is delivering 6 × 3 MB = 18 MB ≈ 72 Mbps. Symptom in
//     the field: EWMA pins at ~0.2 Mbps and ABR ladders down permanently.
//     Fix: callers pass `inFlight` (count of concurrent fetches at completion
//     time, including this one). Per-sample throughput = bytes * 8 * inFlight
//     / elapsed_ms / 1000 / 1000 → Mbps. inFlight defaults to 1 for back-
//     compat (sequential = unchanged math; matches the original happy path).
//     Standard HLS/DASH concurrency correction.
//
//     Migration note for chunk-manager.ts call site (out of scope here —
//     this controller doesn't touch the wiring layer):
//       this.abr.recordSample(bytes, elapsedMs, ok, source);
//     should become
//       this.abr.recordSample(bytes, elapsedMs, ok, source, inFlightCount);
//     where `inFlightCount` is the fetch worker's concurrent-request count
//     captured at completion time (e.g. the size of the pending-promises map
//     just before resolving this one). Omitting the arg keeps current
//     behaviour exactly — no test regressions on the sequential path.

export type AbrMode = 'startup' | 'partial' | 'refinement';

/** Per-chunk visibility record used by the coverage gate. */
export interface VisibleChunk {
  readonly chunk_id: string;
  /**
   * Projected pixel area on the current viewport. The unit doesn't matter
   * (the gate is a ratio); only relative magnitude does. Chunks the camera
   * culls should NOT be in this list at all.
   */
  readonly screenArea: number;
}

export interface AbrControllerOpts {
  /** Initial throughput estimate, Mbps. Default 5. */
  readonly initialMbps?: number;
  /** EWMA smoothing factor in (0,1]. Default 0.3. */
  readonly alpha?: number;
  /** Harmonic-mean window length. Default 5. */
  readonly windowSize?: number;
  /** Default parallelism cap when throughput is "comfortable". Default 6. */
  readonly defaultParallelismCap?: number;
  /** Low-bandwidth ceiling (Mbps). At or below this, cap drops to 3. Default 5. */
  readonly lowMbps?: number;
  /** High-bandwidth floor (Mbps). At or above this, cap is the default. Default 25. */
  readonly highMbps?: number;
  /** Failure samples needed in a row before throttling. Default 3. */
  readonly failureThreshold?: number;
  /**
   * Per-frame fetch budget in ms — used by the 'partial' coverage gate to
   * decide if a given byte cost fits inside the frame. Default 33 (~30 fps).
   */
  readonly frameBudgetMs?: number;
  /** Coverage threshold for leaving 'startup'. Default 0.8. */
  readonly startupCoverage?: number;
  /** Coverage threshold for entering 'refinement'. Default 0.95. */
  readonly refinementCoverage?: number;
}

const DEFAULTS = {
  initialMbps: 5,
  alpha: 0.3,
  windowSize: 5,
  defaultParallelismCap: 6,
  lowMbps: 5,
  highMbps: 25,
  failureThreshold: 3,
  frameBudgetMs: 33,
  startupCoverage: 0.8,
  refinementCoverage: 0.95,
} as const;

/**
 * Stateful ABR controller. One instance per arena/session. Thread-safe in
 * the JS sense (single-threaded by construction); callers should not mutate
 * its inputs after handing them in.
 */
export class ABRController {
  private readonly initialMbps: number;
  private readonly alpha: number;
  private readonly windowSize: number;
  private readonly defaultParallelismCap: number;
  private readonly lowMbps: number;
  private readonly highMbps: number;
  private readonly failureThreshold: number;
  private readonly frameBudgetMs: number;
  private readonly startupCoverage: number;
  private readonly refinementCoverage: number;

  /** Rolling window of recent per-fetch Mbps samples (success only). */
  private readonly window: number[] = [];
  /** Smoothed throughput estimate, Mbps. Init = initialMbps. */
  private ewmaMbps: number;
  /** Consecutive zero-throughput / failure samples. Reset on any success. */
  private consecutiveFailures = 0;
  /** Last computed coverage ratio in [0,1]. Cached for getMode(). */
  private lastCoverage = 0;
  /** True once a real coverage measurement has happened. */
  private coverageEverSet = false;
  /** OPFS warm-cache hit count. Bumped on every source==='opfs' sample;
   *  never feeds the EWMA. */
  private warmHits = 0;
  /** Network-sample count — every source==='network' call increments this,
   *  including degenerate / failure samples. The EWMA's harmonic-mean
   *  window length is a separate concept (success-only); this counter is
   *  for diagnostics ("how many cold fetches have we observed?"). */
  private coldSamples = 0;

  constructor(opts: AbrControllerOpts = {}) {
    this.initialMbps = opts.initialMbps ?? DEFAULTS.initialMbps;
    this.alpha = opts.alpha ?? DEFAULTS.alpha;
    this.windowSize = opts.windowSize ?? DEFAULTS.windowSize;
    this.defaultParallelismCap = opts.defaultParallelismCap ?? DEFAULTS.defaultParallelismCap;
    this.lowMbps = opts.lowMbps ?? DEFAULTS.lowMbps;
    this.highMbps = opts.highMbps ?? DEFAULTS.highMbps;
    this.failureThreshold = opts.failureThreshold ?? DEFAULTS.failureThreshold;
    this.frameBudgetMs = opts.frameBudgetMs ?? DEFAULTS.frameBudgetMs;
    this.startupCoverage = opts.startupCoverage ?? DEFAULTS.startupCoverage;
    this.refinementCoverage = opts.refinementCoverage ?? DEFAULTS.refinementCoverage;
    this.ewmaMbps = this.initialMbps;
  }

  /**
   * Record a per-fetch completion. `bytes` and `elapsedMs` are the wire-time
   * payload size and total fetch ms (matches fetch-worker's existing track()
   * input). `ok=false` or a degenerate (bytes=0 or elapsedMs≤0) sample
   * counts as a failure and feeds the throttle.
   *
   * `source` (SHLS step 6) partitions samples:
   *   • 'opfs'    → OPFS warm-cache hit. Bumps `warmHits`. Bypasses the
   *                 EWMA entirely (would otherwise spike toward infinity)
   *                 and bypasses the failure throttle (a warm hit is a
   *                 success, just not a bandwidth-informative one).
   *   • 'network' → real fetch. Feeds the EWMA + failure throttle, bumps
   *                 `coldSamples`. Default for back-compat with callers
   *                 that haven't been updated to thread the field through.
   *
   * `inFlight` (bug fix 2026-05-21) is the number of concurrent fetches
   * active at completion time (including this one). When N fetches share
   * the same wall-clock window, each one's `elapsedMs` spans the whole
   * batch but its `bytes` is only its slice — the naive `bytes / elapsedMs`
   * therefore undercounts the pipe by ~N×. Scaling by `inFlight` recovers
   * the aggregate pipe throughput (HLS/DASH standard). Default 1 →
   * sequential behaviour unchanged. Pass the fetch worker's pending-
   * request count for the parallel case.
   *
   * If `inFlight < 1` or non-finite, we clamp to 1 (defensive — a caller
   * accidentally passing 0 should not zero the throughput).
   */
  recordSample(
    bytes: number,
    elapsedMs: number,
    ok: boolean,
    source: 'opfs' | 'network' = 'network',
    inFlight: number = 1,
  ): void {
    if (source === 'opfs') {
      // OPFS hit: it succeeded (the asset is on disk), but the latency tells
      // us nothing about network bandwidth. Don't touch the EWMA, don't
      // touch the failure throttle. The visible side-effect is `warmHits`.
      this.warmHits += 1;
      return;
    }
    this.coldSamples += 1;
    const degenerate =
      !Number.isFinite(bytes) ||
      !Number.isFinite(elapsedMs) ||
      bytes <= 0 ||
      elapsedMs <= 0;
    if (!ok || degenerate) {
      this.consecutiveFailures += 1;
      return;
    }
    this.consecutiveFailures = 0;
    // Concurrency-correction factor. Clamped to ≥1 so a 0 or NaN from a
    // confused caller doesn't sink the estimate to zero. Fractional values
    // ≥1 (e.g. partial-overlap windows averaged by the caller) pass through.
    const concurrency =
      Number.isFinite(inFlight) && inFlight >= 1 ? inFlight : 1;
    // Convert bytes/ms → Mbps, then scale by in-flight concurrency.
    //   bits = bytes * 8
    //   per-sample wire share = bits / (elapsedMs/1000)  bits/s
    //   aggregate pipe         = share * concurrency     bits/s
    //   → divide by 1e6 for Mbps.
    const instantMbps =
      ((bytes * 8) / (elapsedMs / 1000) / 1e6) * concurrency;
    this.window.push(instantMbps);
    if (this.window.length > this.windowSize) this.window.shift();
    // Harmonic mean of the window: N / Σ(1/x). Conservative against outliers.
    const harmonic = harmonicMean(this.window);
    // EWMA smoothing on top of the harmonic-mean window.
    this.ewmaMbps = this.alpha * harmonic + (1 - this.alpha) * this.ewmaMbps;
  }

  /** Total count of OPFS warm-cache hits observed. Diagnostics only. */
  getWarmHits(): number {
    return this.warmHits;
  }

  /** Total count of network samples observed (including failures /
   *  degenerate samples — NOT just successful EWMA feeders). Diagnostics
   *  only; the EWMA's harmonic-mean window length is a separate concept. */
  getColdSamples(): number {
    return this.coldSamples;
  }

  /** Current smoothed throughput estimate, Mbps. Never returns a non-positive value. */
  getMbps(): number {
    return this.ewmaMbps > 0 ? this.ewmaMbps : this.initialMbps;
  }

  /**
   * Compute coverage = Σ(visible.screenArea | loaded != null) / Σ(visible.screenArea)
   * and cache the result so getMode() reflects the latest call. Returns the
   * ratio in [0,1]. Empty `visible` returns 1 (nothing to fill = fully covered).
   */
  getCoverage(
    visible: readonly VisibleChunk[],
    loaded: ReadonlyMap<string, number | null>,
  ): number {
    let total = 0;
    let covered = 0;
    for (const v of visible) {
      total += v.screenArea;
      const lod = loaded.get(v.chunk_id);
      if (lod != null && lod >= 0) covered += v.screenArea;
    }
    const ratio = total > 0 ? covered / total : 1;
    this.lastCoverage = ratio;
    this.coverageEverSet = true;
    return ratio;
  }

  /**
   * Mode for the most-recently-computed coverage. If `getCoverage` has not
   * yet been called this returns 'startup' — safest assumption on cold-start.
   */
  getMode(): AbrMode {
    if (!this.coverageEverSet) return 'startup';
    if (this.lastCoverage < this.startupCoverage) return 'startup';
    if (this.lastCoverage >= this.refinementCoverage) return 'refinement';
    return 'partial';
  }

  /**
   * Concurrency cap derived from current throughput AND failure state.
   *   • failureThreshold consecutive failures → 1
   *   • mbps ≤ lowMbps                        → 3
   *   • mbps ≥ highMbps                       → defaultParallelismCap
   *   • else                                  → 3 (conservative middle band)
   * Note: the middle band intentionally favours 3, not the default — only
   * confirmed-high throughput unlocks full parallelism.
   */
  getParallelismCap(): number {
    if (this.consecutiveFailures >= this.failureThreshold) return 1;
    const mbps = this.getMbps();
    if (mbps >= this.highMbps) return this.defaultParallelismCap;
    if (mbps <= this.lowMbps) return 3;
    return 3;
  }

  /**
   * True when the chunk manager should downgrade any in-flight target LODs
   * by 1 (per the failure-throttle contract). Resets to false when the
   * failure counter resets on the next successful sample.
   */
  shouldDowngradeInFlight(): boolean {
    return this.consecutiveFailures >= this.failureThreshold;
  }

  /**
   * Coverage-aware request gate. The chunk manager calls this BEFORE
   * dispatching a scheduler request — the answer encodes both mode logic
   * and the partial-mode byte-budget check.
   *
   *   • 'refinement'        → always allow.
   *   • 'startup'           → only allow if the requested LOD is the
   *                           coarsest available for this chunk.
   *   • 'partial'           → allow only if EWMA * frameBudgetMs ≥ bits.
   *
   * `coarsestAvailableLod` lets the chunk manager say "the coarsest LOD I
   * have for this chunk is N" without the controller knowing about the
   * manifest. If you pass `undefined` we treat it as "no coarsening
   * constraint" → startup approves whatever LOD it sees (use at your own risk).
   */
  shouldAllowRequest(args: {
    readonly target_lod: number;
    readonly byte_size: number;
    readonly coarsest_lod?: number;
  }): boolean {
    const mode = this.getMode();
    if (mode === 'refinement') return true;
    if (mode === 'startup') {
      if (args.coarsest_lod == null) return true;
      return args.target_lod === args.coarsest_lod;
    }
    // partial: byte-budget gate. bits available in one frame:
    //   mbps * 1e6 bits/s * (ms / 1000) → bits.
    const bitsAvailable = this.getMbps() * 1e6 * (this.frameBudgetMs / 1000);
    const bitsCost = args.byte_size * 8;
    return bitsAvailable >= bitsCost;
  }

  /** Diagnostics. Snapshot of all internal state. Read-only callers. */
  snapshot(): {
    readonly mbps: number;
    readonly mode: AbrMode;
    readonly parallelism_cap: number;
    readonly consecutive_failures: number;
    readonly coverage: number;
    readonly window_size: number;
    readonly warm_hits: number;
    readonly cold_samples: number;
  } {
    return {
      mbps: this.getMbps(),
      mode: this.getMode(),
      parallelism_cap: this.getParallelismCap(),
      consecutive_failures: this.consecutiveFailures,
      coverage: this.lastCoverage,
      window_size: this.window.length,
      warm_hits: this.warmHits,
      cold_samples: this.coldSamples,
    };
  }
}

// ---------- helpers ----------

/** Harmonic mean of a non-empty array of positives. Returns 0 for empty inputs. */
function harmonicMean(xs: readonly number[]): number {
  if (xs.length === 0) return 0;
  let sumReciprocals = 0;
  for (const x of xs) {
    if (x <= 0 || !Number.isFinite(x)) return 0;
    sumReciprocals += 1 / x;
  }
  return xs.length / sumReciprocals;
}

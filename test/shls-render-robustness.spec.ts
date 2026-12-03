// Logic regression — shls/src/render-robustness.ts.
//
// Covers the four robustness contracts the chunk-manager wires up:
//   1. Two-state swap → fadeAlpha + fadeIsComplete govern when old can die.
//   2. Root residency  → isRootChunk + coarsestLod.
//   3. Opacity fade    → fadeAlpha is exactly linear 0→1 over FADE_FRAMES.
//   4. Hold-N eviction → cullStep cancels the timer on re-entry.
//   5. Retry backoff   → retryDelayMs schedule + exhaustion sentinel.

import { test, expect } from '@playwright/test';

import {
  cullStep,
  coarsestLod,
  EVICT_HOLD_FRAMES,
  fadeAlpha,
  FADE_FRAMES,
  fadeIsComplete,
  isRootChunk,
  retryDelayMs,
  RETRY_BACKOFF_MS,
  type CullState,
} from '../src/render-robustness';

// ---------- opacity fade ----------

test.describe('fadeAlpha — 0 → 1 over FADE_FRAMES', () => {
  test('clamps to 0 before the fade starts', () => {
    expect(fadeAlpha(-5)).toBe(0);
    expect(fadeAlpha(0)).toBe(0);
  });

  test('linear ramp across the fade window', () => {
    // 8 frames default: 1/8, 2/8, ... 7/8, 1.
    expect(fadeAlpha(1)).toBeCloseTo(1 / 8, 6);
    expect(fadeAlpha(2)).toBeCloseTo(2 / 8, 6);
    expect(fadeAlpha(4)).toBeCloseTo(4 / 8, 6);
    expect(fadeAlpha(7)).toBeCloseTo(7 / 8, 6);
  });

  test('clamps to 1 at and past the boundary', () => {
    expect(fadeAlpha(FADE_FRAMES)).toBe(1);
    expect(fadeAlpha(FADE_FRAMES + 1)).toBe(1);
    expect(fadeAlpha(1000)).toBe(1);
  });

  test('FADE_FRAMES default is 8 (matches spec)', () => {
    expect(FADE_FRAMES).toBe(8);
  });

  test('fade-complete fires the frame AFTER the boundary', () => {
    // Strictly greater than so the fully-opaque frame is rendered with the
    // old entity still alive — defensive against early destroy.
    expect(fadeIsComplete(FADE_FRAMES - 1)).toBe(false);
    expect(fadeIsComplete(FADE_FRAMES)).toBe(false);
    expect(fadeIsComplete(FADE_FRAMES + 1)).toBe(true);
  });

  test('per-call fadeFrames override', () => {
    expect(fadeAlpha(2, 4)).toBeCloseTo(0.5, 6);
    expect(fadeAlpha(4, 4)).toBe(1);
    expect(fadeIsComplete(5, 4)).toBe(true);
  });
});

// ---------- hold-N eviction ----------

test.describe('cullStep — hold-N before disable, cancel on re-entry', () => {
  test('first sighting starts the timer; entity enabled', () => {
    const s: CullState = { lastInFrustumFrame: -1 };
    const out = cullStep(s, true, 100);
    expect(out).toEqual({ enabled: true, shouldEvict: false });
    expect(s.lastInFrustumFrame).toBe(100);
  });

  test('never-seen chunk stays disabled with no eviction', () => {
    const s: CullState = { lastInFrustumFrame: -1 };
    const out = cullStep(s, false, 200);
    expect(out).toEqual({ enabled: false, shouldEvict: false });
    expect(s.lastInFrustumFrame).toBe(-1);
  });

  test('inside the hold window, entity stays enabled', () => {
    const s: CullState = { lastInFrustumFrame: 100 };
    // 29 frames later (< EVICT_HOLD_FRAMES = 30) → still enabled, no evict.
    const out = cullStep(s, false, 100 + (EVICT_HOLD_FRAMES - 1));
    expect(out).toEqual({ enabled: true, shouldEvict: false });
  });

  test('past the hold window, entity disabled + eviction signalled', () => {
    const s: CullState = { lastInFrustumFrame: 100 };
    const out = cullStep(s, false, 100 + EVICT_HOLD_FRAMES);
    expect(out).toEqual({ enabled: false, shouldEvict: true });
  });

  test('re-entry cancels: timer resets, no eviction', () => {
    const s: CullState = { lastInFrustumFrame: 100 };
    // Frame 125: 25 out-of-frustum (still in hold) → re-enter on frame 125.
    let out = cullStep(s, false, 125);
    expect(out.shouldEvict).toBe(false);
    out = cullStep(s, true, 125);
    expect(out).toEqual({ enabled: true, shouldEvict: false });
    expect(s.lastInFrustumFrame).toBe(125);
    // Now wait the full 30-frame window from the new timestamp.
    out = cullStep(s, false, 125 + (EVICT_HOLD_FRAMES - 1));
    expect(out.shouldEvict).toBe(false); // still inside the new window
    out = cullStep(s, false, 125 + EVICT_HOLD_FRAMES);
    expect(out.shouldEvict).toBe(true); // only now does it evict
  });

  test('EVICT_HOLD_FRAMES default is 30 (matches spec)', () => {
    expect(EVICT_HOLD_FRAMES).toBe(30);
  });

  test('custom holdFrames respected', () => {
    const s: CullState = { lastInFrustumFrame: 0 };
    expect(cullStep(s, false, 5, 10).shouldEvict).toBe(false);
    expect(cullStep(s, false, 10, 10).shouldEvict).toBe(true);
  });
});

// ---------- root residency ----------

test.describe('isRootChunk — coarsest LOD pinning', () => {
  test('null parent → root', () => {
    expect(isRootChunk(null)).toBe(true);
  });

  test('undefined parent → root (v0.1 fallback)', () => {
    expect(isRootChunk(undefined)).toBe(true);
  });

  test('non-empty string parent → not root', () => {
    expect(isRootChunk('0_0_1')).toBe(false);
    expect(isRootChunk('parent-id')).toBe(false);
  });

  test('empty string is treated as a real chunk id (not root)', () => {
    // Empty strings shouldn't appear in a well-formed manifest, but if they
    // do they are *not* the same as null — the contract is explicit about
    // the null sentinel. Caller is responsible for validating IDs upstream.
    expect(isRootChunk('')).toBe(false);
  });
});

test.describe('coarsestLod — root residency LOD selection', () => {
  test('returns the smallest LOD id', () => {
    expect(coarsestLod([2, 0, 1])).toBe(0);
    expect(coarsestLod([0, 1, 2])).toBe(0);
    expect(coarsestLod([2, 1])).toBe(1);
  });

  test('single-LOD chunk returns that LOD', () => {
    expect(coarsestLod([2])).toBe(2);
  });

  test('empty → null (caller skips)', () => {
    expect(coarsestLod([])).toBeNull();
  });

  test('does not mutate input', () => {
    const lods = [2, 0, 1];
    coarsestLod(lods);
    expect(lods).toEqual([2, 0, 1]);
  });
});

// ---------- retry backoff ----------

test.describe('retryDelayMs — 250 / 750 / 2000 schedule', () => {
  test('matches the spec schedule', () => {
    expect(retryDelayMs(1)).toBe(250);
    expect(retryDelayMs(2)).toBe(750);
    expect(retryDelayMs(3)).toBe(2000);
  });

  test('returns null past the 3-attempt budget', () => {
    expect(retryDelayMs(4)).toBeNull();
    expect(retryDelayMs(10)).toBeNull();
  });

  test('returns null for invalid attempt indices', () => {
    expect(retryDelayMs(0)).toBeNull();
    expect(retryDelayMs(-1)).toBeNull();
  });

  test('schedule length matches the parent-fallback contract (3 retries)', () => {
    expect(RETRY_BACKOFF_MS).toHaveLength(3);
    // Backoff is monotonically increasing.
    for (let i = 1; i < RETRY_BACKOFF_MS.length; i++) {
      expect(RETRY_BACKOFF_MS[i]).toBeGreaterThan(RETRY_BACKOFF_MS[i - 1]);
    }
  });
});

// ---------- two-state swap timing (integration math) ----------

test.describe('two-state swap timing — preserves current until pending fully opaque', () => {
  test('during fade, both old and new must remain enabled', () => {
    // Frames 1..FADE_FRAMES: new entity ramps 1/8 → 1, old stays at full
    // opacity. fadeIsComplete is false throughout.
    for (let f = 1; f <= FADE_FRAMES; f++) {
      expect(fadeIsComplete(f)).toBe(false);
      expect(fadeAlpha(f)).toBeGreaterThan(0);
      expect(fadeAlpha(f)).toBeLessThanOrEqual(1);
    }
    // Frame FADE_FRAMES + 1: swap commits, old can be destroyed.
    expect(fadeIsComplete(FADE_FRAMES + 1)).toBe(true);
    expect(fadeAlpha(FADE_FRAMES + 1)).toBe(1);
  });

  test('the new entity is fully opaque on the swap-commit frame', () => {
    // The frame the old is destroyed (FADE_FRAMES + 1), the new is at 1.0.
    // Hard requirement: if the new were at <1, the user would see a hole.
    const swapFrame = FADE_FRAMES + 1;
    expect(fadeAlpha(swapFrame)).toBe(1);
    expect(fadeIsComplete(swapFrame)).toBe(true);
  });
});

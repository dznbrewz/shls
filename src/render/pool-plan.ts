// How big the SHLS pool is, and whether the BUDGET or the DEVICE decided.
//
// WHY THIS IS ITS OWN FUNCTION. The pool is sized once and never reallocated,
// which is the whole reason SHLS holds its frame rate while a town streams
// (see renderer.ts). The size comes from the splat budget, but it is then
// clamped to what this device's `maxStorageBufferBindingSize` can bind, and
// when that clamp bites the resident set silently becomes smaller than the
// budget asked for. SHLS then looks worse than its own bench for a reason
// nobody watching the picture could guess.
//
// `?shlsrender=1` has never drawn in a browser (fd48e0b9's commit body says
// so). The first person to try it should not have to reason about this from
// source, so these numbers are computed here and the host reports them on every
// mount, down every channel it has: a console warning in development, a beacon
// to the dev server's log, and the probe overlay, which is the only one that
// survives a production build's console strip.
//
// NO HOST PATH IS NAMED ON PURPOSE. This package is published standalone and
// scripts/publish-shls.mjs audits the generated tree for references back into
// the repo it was built from; an earlier draft of this comment named the mount
// file and failed that audit, which is the guard doing its job.
//
// PAGE ALIGNMENT IS NOT COSMETIC, and it is the reason this is arithmetic
// rather than two lines at the call site. renderer.ts rounds its capacity UP
// to a whole page, then throws if the result exceeds the bind limit. Clamping
// to `floor(limit / 32)` and letting it round up afterwards can therefore
// overshoot by a few bytes: Chrome reports 2147483644 on a desktop adapter,
// which is 67,108,863 splats, which rounds up to 1024 whole pages =
// 67,108,864 splats = 2,147,483,648 B. Four bytes over, and a throw here is a
// SILENT fall back to the engine's ladder. So the alignment happens before the
// clamp, downwards, and the renderer's own rounding becomes a no-op.

import { PAGE, SPLAT_BYTES } from './renderer';

/** Pool headroom over the budget, for files in flight and level switches. */
export const POOL_SLACK = 1.5;
/** Splats one frame may draw, however large the pool is. */
export const POOL_VISIBLE_CAP = 8_000_000;
/** Pool pages kept spare on top of the slack. */
const POOL_SPARE_PAGES = 8;
/**
 * The budget assumed when a caller passes none.
 *
 * EXPORTED, because a caller that has to bound the budget before planning the
 * pool (a handheld's hard splat bound, say) needs the same fallback this
 * function would have used. Deriving it twice is how the bound ends up applied
 * to one of the two numbers.
 */
export const POOL_DEFAULT_BUDGET = 12_000_000;
/** Pool splats per visible splat: the visible set draws out of the pool, and
 *  the pool has to hold what is arriving as well as what is drawn. */
const POOL_VISIBLE_DIVISOR = 1.3;

export interface ShlsPoolPlan {
  /** Splats the budget asked the pool to hold, before the device had a say. */
  wanted: number;
  /** Splats the pool actually holds. Page-aligned, and never over the limit. */
  capacity: number;
  /** Splats one frame may draw. */
  capacityVisible: number;
  /**
   * The most splats a BUDGET may ask to keep resident, given this pool.
   *
   * NOT `capacityVisible`, and the two must not be conflated. That one bounds
   * what a FRAME draws and is capped at POOL_VISIBLE_CAP; this bounds what
   * stays RESIDENT, and a town may hold more than it draws at once. Clamping
   * an incoming budget by the visible cap would silently ignore any `?budget=`
   * above it on a machine with room to spare.
   */
  budgetCeiling: number;
  /** True when the DEVICE decided the pool rather than the budget. */
  clamped: boolean;
  poolBytes: number;
  visibleBytes: number;
  limitBytes: number;
  /** Splats this device could bind at most, before page alignment. */
  maxSplats: number;
  /** One line for a human reading a console or a probe overlay. */
  report: string;
}

const mib = (bytes: number): number => Math.round(bytes / 1048576);

/**
 * Plan the pool for one budget on one device.
 *
 * `limitBytes` is `device.limits.maxStorageBufferBindingSize`. Pure, so the
 * property that matters (never ask for more than the device can bind) is
 * testable without a GPU — this harness has none.
 */
export function planShlsPool(splatBudget: number, limitBytes: number): ShlsPoolPlan {
  const budget = splatBudget > 0 ? splatBudget : POOL_DEFAULT_BUDGET;
  const wanted = Math.ceil(budget * POOL_SLACK) + POOL_SPARE_PAGES * PAGE;
  const maxSplats = Math.floor(limitBytes / SPLAT_BYTES);

  // Both page-aligned before the comparison: UP for what we want (matching
  // the renderer's own rounding, so the reported bytes are the real ones) and
  // DOWN for what the device allows (so the renderer's rounding cannot
  // overshoot the limit afterwards — see the note at the top).
  const wantedPages = Math.ceil(wanted / PAGE);
  const devicePages = Math.floor(maxSplats / PAGE);
  const pages = Math.max(0, Math.min(wantedPages, devicePages));
  const capacity = pages * PAGE;
  const clamped = devicePages < wantedPages;

  const budgetCeiling = Math.floor(capacity / POOL_VISIBLE_DIVISOR);
  const capacityVisible = Math.min(budgetCeiling, POOL_VISIBLE_CAP);
  const poolBytes = capacity * SPLAT_BYTES;
  const visibleBytes = capacityVisible * SPLAT_BYTES;

  const decided = clamped
    ? `DEVICE limit ${mib(limitBytes)} MiB decided; budget wanted ${wanted} splats`
    : `budget decided; device binds ${mib(limitBytes)} MiB`;
  const report = `pool ${capacity} splats / ${mib(poolBytes)} MiB (${decided}), `
    + `visible ${capacityVisible} splats / ${mib(visibleBytes)} MiB`;

  return {
    wanted,
    capacity,
    capacityVisible,
    budgetCeiling,
    clamped,
    poolBytes,
    visibleBytes,
    limitBytes,
    maxSplats,
    report,
  };
}

/** What a pool can do with one requested budget, and whether it had to cut it. */
export interface ShlsBudgetFit {
  /** The budget to run with: the request, or the pool's ceiling. */
  budget: number;
  /** The request, with a non-positive one read as "as much as the pool holds". */
  requested: number;
  /** TRUE whenever the pool could not hold what was asked for. */
  cut: boolean;
  /** How much of the request the pool had to drop, in percent. 0 when none. */
  cutPct: number;
  /** One line a human can read without the source open. */
  report: string;
}

/**
 * Fit a requested resident-splat budget into a planned pool, and SAY SO when
 * it does not fit.
 *
 * WHY THIS IS A FUNCTION AND NOT A `Math.min`. The pool is sized once and every
 * later budget is clamped to what it holds, so a request above the ceiling
 * silently becomes a smaller resident set: fewer splats in frame, a worse
 * picture, and no number anywhere that says a cut happened. That is the exact
 * failure the plan's `clamped` flag was meant to catch, and it does not catch
 * this one — `clamped` only reports the DEVICE overruling the budget at plan
 * time, which is false whenever the pool was simply planned for a smaller
 * budget than the one that later arrives. Two different cuts, one of which had
 * no signal at all.
 *
 * So the clamp returns its own verdict instead of just a number, and the caller
 * reports it. A cut may be the right outcome (the frame-rate controller is free
 * to climb past the boot budget the pool was sized for); it may never be a
 * quiet one.
 */
export function fitBudgetToPool(plan: ShlsPoolPlan, requested: number): ShlsBudgetFit {
  // A non-positive request means "no opinion", which reads as the ceiling.
  const asked = requested > 0 ? requested : plan.budgetCeiling;
  const budget = Math.min(asked, plan.budgetCeiling);
  const cut = budget < asked;
  const cutPct = cut ? Math.round(1000 * (1 - budget / asked)) / 10 : 0;
  const why = plan.clamped
    ? `the device bind limit (${mib(plan.limitBytes)} MiB) sized this pool`
    : 'the pool was planned for a smaller budget';
  const report = cut
    ? `budget ${asked} splats CUT to ${budget} (-${cutPct}%): ${why}, ceiling ${plan.budgetCeiling}`
    : `budget ${budget} splats fits (pool ceiling ${plan.budgetCeiling})`;
  return { budget, requested: asked, cut, cutPct, report };
}

// The SHLS runtime: from a camera to "these slices of these files are on
// screen", with the loading, holding and letting go in between. Pure logic;
// the caller supplies the camera, a clock and a way to fetch a file.
//
// Per tick:
//   1. SELECT the target level of every node (select.ts), at most every
//      `selectEveryMs`, and at once when the camera turns or moves enough.
//   2. SHOW, per node, its target level if that file is resident, else the
//      finest resident level coarser than it (a coarse picture beats a hole),
//      else nothing. The coarsest level of every node is PINNED: fetched first
//      and never let go, so after boot nothing is ever blank.
//   3. FETCH the wanted files not yet resident, best first: the on-screen
//      error the file would remove (pixels x error gap of every node that
//      wants it, off-screen nodes at their reduced weight) per splat it
//      carries. At most `inFlight` at once; the pinned level first.
//   4. LET GO of files nobody wants, least recently wanted first, only when
//      the resident splats pass `residentCap`.
// The display changes are reported as the set of (file, offset, count) slices
// on screen, which is what a renderer needs.

import type { ShlsTree } from './tree';
import { selectLevels, type Selection, type ShlsView } from './select';
import { selectLevelsByScale } from './select-scale';

export interface RuntimeOpts {
  tree: ShlsTree;
  budget: number;
  /** Fetch one file; resolve once its splats can be drawn. */
  fetchFile: (fileIndex: number) => Promise<void>;
  /** Files fetched at once. Default 2 (the bench's best for 5-6 MB files). */
  inFlight?: number;
  /** Resident cost before unwanted files are let go. Default 1.5 x budget,
   *  never above residentLimit. */
  residentCap?: number;
  /** What one resident file costs against the caps. Default its splats; a
   *  pool that stores files in whole pages passes the page-rounded size, or
   *  the pool fills while the runtime still thinks there is room. */
  fileCost?: (fileIndex: number) => number;
  /** Hard ceiling on resident + in-flight cost (the pool's size). A fetch
   *  that would pass it lets idle files go first, or waits. */
  residentLimit?: number;
  selectEveryMs?: number;
  offscreenWeight?: number;
  /**
   * The occlusion bake's row for a capture-frame camera position, or null where
   * it has no opinion — i.e. `ShlsVisibility.rowFor`, passed as a function
   * because the row changes as the camera crosses a cell and the runtime is the
   * only thing that knows when it reselects.
   *
   * THIS IS WHAT MAKES OCCLUSION SAVE BYTES RATHER THAN JUST GPU. An embedder
   * that masks only at the draw — filtering the slice list it hands the
   * renderer — leaves selection free to pick a fine level for a hidden node,
   * which marks that level's file wanted and downloads it. Masking here stops
   * the fetch, because `wanted` and `value` below are both derived from
   * `sel.level`.
   */
  occlusionRowFor?: (pos: readonly [number, number, number]) => Uint8Array | null;
  /**
   * Which wanted file is fetched next. 'value' (default): the on-screen error
   * it removes per splat. 'engine': PlayCanvas 2.23's order, kept for the
   * comparison in the paper only: priority = (level + 1/(1 + d^2)) / levels,
   * highest first, where level 0 is the finest and d is the camera's distance
   * to the node's box centre. Coarser files go first everywhere in the scene;
   * distance only breaks ties within a level.
   */
  fetchOrder?: 'value' | 'engine';
  /** Pixel weight of a hidden node. Default 0; see SelectOpts.occludedWeight. */
  occludedWeight?: number;
  /**
   * Which allocator picks the levels. Default `heap`, the shipped one.
   *
   * `scale` IS A BENCH VARIANT, NOT A SETTING. It is the engine's current
   * algorithm (one scene-wide distance scale, see select-scale.ts) carried over
   * so the two can be scored on the same seven scenarios instead of argued
   * about. The shipped path stays `heap` until a result file says otherwise,
   * which is the rule shls/OWN_STACK.md already sets for every stage.
   */
  allocator?: 'heap' | 'scale';
  /** `scale` only: its base distance and geometric ratio. See select-scale.ts. */
  scaleBaseDistance?: number;
  scaleMultiplier?: number;
  /** A resident file was let go (free its decoded data). */
  onEvict?: (fileIndex: number) => void;
}

const NONE = 0, LOADING = 1, RESIDENT = 2;

export interface RuntimeState {
  /** Level shown per node, -1 = nothing. */
  shown: Int8Array;
  /** The selection the last tick used. */
  selection: Selection | null;
  /** True once every pinned file is resident. */
  pinnedComplete: boolean;
  /** True once every node in view shows something: the loading cover can
   *  lift. The rest of the pinned level keeps first place in the queue. */
  viewReady: boolean;
  residentSplats: number;
  shownSplats: number;
  loading: number;
  fetched: number;
  evicted: number;
  /** Fetches that failed (each retried after a backoff). */
  failed: number;
}

export interface ShlsRuntime {
  tick(view: ShlsView, nowMs: number): RuntimeState;
  state(): RuntimeState;
  /** Change the splat budget (and the resident cap with it); reselects next tick. */
  setBudget(n: number): void;
}

export function createShlsRuntime(o: RuntimeOpts): ShlsRuntime {
  const { tree } = o;
  const N = tree.nodeCount, L = tree.levels, F = tree.fileUrls.length;
  const inFlight = o.inFlight ?? 2;
  let budget = o.budget;
  const limit = o.residentLimit ?? Infinity;
  let residentCap = Math.min(o.residentCap ?? Math.ceil(budget * 1.5), limit);
  const cost = (f: number) => o.fileCost?.(f) ?? tree.fileSplats[f];
  let residentCost = 0;
  let loadingCost = 0;
  let now = 0;
  // A failed fetch waits before it is tried again (1 s, doubling to 30 s),
  // instead of being restarted every tick: a file that cannot fit, or a
  // server that is down, would otherwise be downloaded over and over.
  const retryAt = new Float64Array(F);
  const backoff = new Float64Array(F);
  const selectEvery = o.selectEveryMs ?? 200;
  const off = o.offscreenWeight ?? 0.1;

  const fileState = new Uint8Array(F);
  const lastWanted = new Float64Array(F);
  const pinned = new Uint8Array(F);
  for (let i = 0; i < N; i++) if (tree.coarsest[i] >= 0) pinned[tree.file[i * L + tree.coarsest[i]]] = 1;
  const shown = new Int8Array(N).fill(-1);
  const value = new Float64Array(F);
  const enginePri = new Float64Array(F);
  const engineOrder = o.fetchOrder === 'engine';
  const wanted = new Uint8Array(F);
  /** Pixels in view waiting on each pinned file. */
  const pinnedNeed = new Float64Array(F);
  let selection: Selection | null = null;
  let lastSelectAt = -Infinity;
  let lastPos: [number, number, number] | null = null;
  let lastFwd: [number, number, number] | null = null;
  const st: RuntimeState = {
    shown, selection: null, pinnedComplete: false, viewReady: false, residentSplats: 0, shownSplats: 0, loading: 0, fetched: 0, evicted: 0, failed: 0,
  };

  const start = (f: number) => {
    fileState[f] = LOADING;
    st.loading++;
    const c = cost(f);
    loadingCost += c;
    o.fetchFile(f).then(
      () => { fileState[f] = RESIDENT; st.residentSplats += tree.fileSplats[f]; residentCost += c; st.fetched++; backoff[f] = 0; },
      () => {
        fileState[f] = NONE;
        backoff[f] = Math.min(30_000, backoff[f] ? backoff[f] * 2 : 1000);
        retryAt[f] = now + backoff[f];
        st.failed++;
      },
    ).finally(() => { st.loading--; loadingCost -= c; });
  };

  /** Let idle files go, least recently wanted first, until cost <= target. */
  const letGo = (target: number) => {
    if (residentCost <= target) return;
    const idle: number[] = [];
    for (let f = 0; f < F; f++) if (fileState[f] === RESIDENT && !wanted[f] && !pinned[f]) idle.push(f);
    idle.sort((a, b) => lastWanted[a] - lastWanted[b]);
    for (const f of idle) {
      if (residentCost <= target) break;
      fileState[f] = NONE;
      st.residentSplats -= tree.fileSplats[f];
      residentCost -= cost(f);
      st.evicted++;
      o.onEvict?.(f);
    }
  };

  const needsSelect = (v: ShlsView, now: number) => {
    if (!selection || now - lastSelectAt >= selectEvery) return true;
    if (!lastPos || !lastFwd) return true;
    const moved = Math.hypot(v.pos[0] - lastPos[0], v.pos[1] - lastPos[1], v.pos[2] - lastPos[2]);
    const dot = v.forward[0] * lastFwd[0] + v.forward[1] * lastFwd[1] + v.forward[2] * lastFwd[2];
    return moved > 1 || dot < Math.cos((10 * Math.PI) / 180);
  };

  return {
    tick(view, nowMs) {
      now = nowMs;
      if (needsSelect(view, now)) {
        const occlusionRow = o.occlusionRowFor?.(view.pos) ?? null;
        selection = o.allocator === 'scale'
          ? selectLevelsByScale(tree, view, {
            budget,
            occlusionRow,
            baseDistance: o.scaleBaseDistance,
            multiplier: o.scaleMultiplier,
          })
          : selectLevels(tree, view, {
          budget,
          offscreenWeight: off,
          // Looked up per reselect, not per tick: needsSelect already fires on
          // a metre of movement or ten degrees of turn, and the bake's rows are
          // dilated over the 3x3 cell neighbourhood, so a row is good for more
          // than the cell it was keyed by.
          occlusionRow,
          occludedWeight: o.occludedWeight,
        });
        lastSelectAt = now;
        lastPos = [...view.pos];
        lastFwd = [...view.forward];
        st.selection = selection;
      }
      const sel = selection as Selection;

      // SHOW, and what each wanted file is worth.
      value.fill(0);
      enginePri.fill(-1);
      wanted.fill(0);
      let shownSplats = 0;
      let pinnedComplete = true;
      let viewReady = true;
      pinnedNeed.fill(0);
      for (let i = 0; i < N; i++) {
        const t = sel.level[i];
        if (t < 0) continue;
        const cf = tree.file[i * L + tree.coarsest[i]];
        if (fileState[cf] !== RESIDENT) {
          pinnedComplete = false;
          // The pinned files the view is waiting on go first, biggest first.
          if (sel.inView[i]) pinnedNeed[cf] += sel.pixels[i];
        }
        let s = -1;
        for (let l = t; l < L; l++) {
          const f = tree.file[i * L + l];
          if (f >= 0 && fileState[f] === RESIDENT) { s = l; break; }
        }
        shown[i] = s;
        if (s < 0 && sel.inView[i]) viewReady = false;
        if (s >= 0) {
          shownSplats += tree.count[i * L + s];
          // On screen counts as in use: never let go of what is being drawn.
          const sf = tree.file[i * L + s];
          wanted[sf] = 1;
          lastWanted[sf] = now;
        }
        const tf = tree.file[i * L + t];
        wanted[tf] = 1;
        lastWanted[tf] = now;
        if (s !== t) {
          // THE WEIGHT SELECTION USED, not a second derivation of it. This line
          // was `sel.pixels[i] * (sel.inView[i] ? 1 : off)`, which was the same
          // number right up until occlusion gave the selection a third factor —
          // at which point a hidden node would have been left at its coarsest
          // level and then had its finer file ranked for download anyway.
          const w = sel.weight[i];
          const errShown = s >= 0 ? tree.error[i * L + s] : tree.error[i * L + tree.coarsest[i]] + 1;
          value[tf] += w * (errShown - tree.error[i * L + t]);
          if (engineOrder) {
            const b = tree.bounds, k = i * 6;
            const dx = (b[k] + b[k + 3]) / 2 - view.pos[0], dy = (b[k + 1] + b[k + 4]) / 2 - view.pos[1], dz = (b[k + 2] + b[k + 5]) / 2 - view.pos[2];
            const pri = (t + 1 / (1 + dx * dx + dy * dy + dz * dz)) / L;
            if (pri > enginePri[tf]) enginePri[tf] = pri;
          }
        }
      }
      for (let f = 0; f < F; f++) if (pinned[f]) { wanted[f] = 1; lastWanted[f] = now; }
      st.pinnedComplete = pinnedComplete;
      st.viewReady = viewReady;
      st.shownSplats = shownSplats;

      // FETCH, best first; the pinned level before anything else.
      while (st.loading < inFlight) {
        let best = -1, bestV = -1;
        for (let f = 0; f < F; f++) {
          if (!wanted[f] || fileState[f] !== NONE || now < retryAt[f]) continue;
          // Pinned before anything else, and among them what the view waits on.
          const v = pinned[f] ? 1e30 + pinnedNeed[f] : engineOrder ? enginePri[f] : value[f] / Math.max(1, tree.fileSplats[f]);
          if (v > bestV) { bestV = v; best = f; }
        }
        if (best < 0) break;
        // Past the pool: make room from idle files, or wait for some to be.
        const need = cost(best);
        if (residentCost + loadingCost + need > limit) {
          letGo(limit - loadingCost - need);
          if (residentCost + loadingCost + need > limit) break;
        }
        start(best);
      }

      // LET GO, least recently wanted first, past the cap.
      letGo(residentCap);
      return st;
    },
    state: () => st,
    setBudget(n: number) {
      if (!(n > 0) || n === budget) return;
      budget = n;
      if (o.residentCap == null) residentCap = Math.min(Math.ceil(n * 1.5), limit);
      selection = null;
    },
  };
}

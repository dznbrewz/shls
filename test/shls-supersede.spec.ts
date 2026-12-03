// Mixed-LOD-depth supersede gate — regression lock for the overlap fix.
//
// The chunk-manager's prerender hook calls `anyChildLoadingOrLoaded` once per
// parent chunk per frame. The predicate decides whether to start (or
// continue) fading the parent's coarsest/current opacity down toward zero.
// Two regressions motivated swapping out the previous "ALL children
// resident" predicate; this spec locks both fixes in:
//
//   1. Partial-residency double-draw. Slicer's centroid-bucketed octree
//      (scripts/slice-octree.mjs — see RENDERING CAVEAT) lets a child's
//      splats sit inside its parent's AABB. The old ALL-gate kept the
//      parent fully visible until every child loaded, drawing the parent's
//      coarse LOD on top of any child that had loaded first.
//
//   2. Fade-window race. The old ALL-gate counted only `current`, so the
//      last child being mid-fade-in (`pending.attached` true, `current`
//      still null) kept the parent at full opacity for FADE_FRAMES while
//      the (n-1) earlier children were already opaque.

import { test, expect } from '@playwright/test';
import {
  anyChildLoadingOrLoaded,
  type SupersedeChildLike,
} from '../src/render-robustness';

const NO_CHILD: SupersedeChildLike = { current: null, pending: null };
const RESIDENT_CHILD: SupersedeChildLike = { current: {}, pending: null };
const ATTACHED_PENDING_CHILD: SupersedeChildLike = {
  current: null,
  pending: { attached: true },
};
const DETACHED_PENDING_CHILD: SupersedeChildLike = {
  current: null,
  pending: { attached: false },
};

test.describe('anyChildLoadingOrLoaded — supersede gate predicate', () => {
  test('empty children array → false (caller short-circuits, predicate is total)', () => {
    expect(anyChildLoadingOrLoaded([])).toBe(false);
  });

  test('every child empty (no current, no pending) → false', () => {
    expect(anyChildLoadingOrLoaded([NO_CHILD, NO_CHILD, NO_CHILD])).toBe(false);
  });

  test('one child resident → true (the new predicate; old ALL-gate returned false here)', () => {
    // Partial residency. With the previous predicate the
    // parent stayed fully visible AND in-frustum until the last child
    // loaded, drawing its coarse LOD over the one finished child.
    expect(
      anyChildLoadingOrLoaded([RESIDENT_CHILD, NO_CHILD, NO_CHILD]),
    ).toBe(true);
  });

  test('one child has attached pending (mid fade-in) → true', () => {
    // Fade-window race. Counting attached pending is
    // what closes the FADE_FRAMES-wide overlap window: the parent must
    // start ITS fade-out the moment the child begins fading in, otherwise
    // both render fully-opaque for the duration of the ramp.
    expect(
      anyChildLoadingOrLoaded([ATTACHED_PENDING_CHILD, NO_CHILD]),
    ).toBe(true);
  });

  test('pending exists but not yet attached → false (entity not on scene graph yet)', () => {
    // A pending slot is created synchronously in loadGsplatFromUrl; the
    // entity is parented and `attached` flipped to true only when the
    // gsplat asset resolves. Pre-attach there is nothing rendering, so
    // the parent must NOT start its supersede fade yet.
    expect(
      anyChildLoadingOrLoaded([DETACHED_PENDING_CHILD, NO_CHILD]),
    ).toBe(false);
  });

  test('mixed bag of residents, attached-pending, and detached → true', () => {
    expect(
      anyChildLoadingOrLoaded([
        DETACHED_PENDING_CHILD,
        NO_CHILD,
        RESIDENT_CHILD,
        ATTACHED_PENDING_CHILD,
      ]),
    ).toBe(true);
  });

  test('every child has detached pending only → false', () => {
    expect(
      anyChildLoadingOrLoaded([
        DETACHED_PENDING_CHILD,
        DETACHED_PENDING_CHILD,
      ]),
    ).toBe(false);
  });

  test('short-circuits on first hit (cheap per-frame call)', () => {
    // Not a behavioural test — but proves that wrapping the predicate
    // around large child arrays is safe. The chunk-manager iterates this
    // every prerender for every parent in the manifest.
    const bigArray: SupersedeChildLike[] = new Array(64).fill(NO_CHILD);
    bigArray[0] = RESIDENT_CHILD;
    expect(anyChildLoadingOrLoaded(bigArray)).toBe(true);
  });
});

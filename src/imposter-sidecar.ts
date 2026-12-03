// SHLS — per-arena imposter sidecar loader (Phase 1a).
//
// Some arenas carry a sibling `imposters.json` file alongside the SHLS
// manifest. It maps `chunkId → ShlsImposterMeta` — a baked WebP URL plus the
// orthographic bake pose the renderer needs to reconstruct a screen-aligned
// billboard at far distances.
//
// Sidecar shape (JSON):
//   {
//     "version": "0.1",       // optional, informational
//     "imposters": {
//       "<chunkId>": { "url": "...", "bake_pose": { ... } },
//       ...
//     }
//   }
// (or the bare map `{ "<chunkId>": { ... }, ... }` — also accepted to keep
// hand-authored sidecars terse during early bring-up.)
//
// Phase 1a scope: this loader is consumed by NOTHING today. It exists so the
// chunk-manager + render integration in a follow-up PR can `await` an
// imposter map at boot without touching the manifest validator.

import { ShlsValidationError } from './errors';
import type { ShlsImposterBakePose, ShlsImposterMeta, Vec3 } from './types';

export type ShlsImposterFetcher = (url: string) => Promise<Response>;

export interface LoadImposterSidecarOptions {
  /** Custom fetcher for tests. Defaults to `globalThis.fetch`. */
  readonly fetcher?: ShlsImposterFetcher;
}

/**
 * Fetch + validate the per-arena imposters sidecar. Returns a map from
 * `chunkId` to `ShlsImposterMeta`.
 *
 * Behaviour:
 *  - HTTP 404 → returns an empty `Map` (arena hasn't been baked yet, no error).
 *  - Network error / non-2xx (excl. 404) → throws `Error` so the caller can
 *    distinguish "no imposters" from "broken deployment".
 *  - Malformed JSON or invalid shape → throws `ShlsValidationError` with a
 *    JSONPath-style locator so the bake script's output is self-locating.
 */
export async function loadImposterSidecar(
  sidecarUrl: string,
  opts: LoadImposterSidecarOptions = {},
): Promise<Map<string, ShlsImposterMeta>> {
  const fetcher = opts.fetcher ?? globalThis.fetch.bind(globalThis);

  const res = await fetcher(sidecarUrl);
  if (res.status === 404) {
    return new Map();
  }
  if (!res.ok) {
    throw new Error(
      `loadImposterSidecar: ${sidecarUrl} returned HTTP ${res.status}`,
    );
  }

  let raw: unknown;
  try {
    raw = await res.json();
  } catch (cause) {
    throw new ShlsValidationError(
      '$',
      `imposters sidecar at ${sidecarUrl} is not valid JSON: ${(cause as Error).message}`,
    );
  }

  return validateImposterSidecar(raw);
}

/**
 * Pure validator — split out from `loadImposterSidecar` so tests can drive it
 * without spinning up a fake fetcher. Accepts either the wrapped
 * `{ imposters: { ... } }` form or the bare `{ "<chunkId>": { ... } }` map.
 */
export function validateImposterSidecar(
  raw: unknown,
): Map<string, ShlsImposterMeta> {
  const root = requireObject(raw, '$');

  // Wrapped form: { imposters: { ... } }.
  let entries: Record<string, unknown>;
  if (Object.prototype.hasOwnProperty.call(root, 'imposters')) {
    entries = requireObject(root.imposters, '$.imposters');
  } else {
    entries = root;
  }

  const out = new Map<string, ShlsImposterMeta>();
  for (const [chunkId, entry] of Object.entries(entries)) {
    if (entry === undefined) continue;
    if (chunkId.length === 0) {
      throw new ShlsValidationError('$', 'imposter map key must be a non-empty chunkId');
    }
    out.set(chunkId, validateImposterMeta(entry, `$.${chunkId}`));
  }
  return out;
}

// ---------- internals ----------

function validateImposterMeta(raw: unknown, path: string): ShlsImposterMeta {
  const obj = requireObject(raw, path);
  const url = requireString(obj, 'url', `${path}.url`);
  if (url.length === 0) {
    throw new ShlsValidationError(`${path}.url`, 'must be non-empty');
  }
  const bake_pose = validateImposterBakePose(obj.bake_pose, `${path}.bake_pose`);
  return { url, bake_pose };
}

function validateImposterBakePose(raw: unknown, path: string): ShlsImposterBakePose {
  const obj = requireObject(raw, path);
  const camPos = requireVec3(obj.camPos, `${path}.camPos`);
  const camForward = requireVec3(obj.camForward, `${path}.camForward`);
  const orthoSize = requireNumber(obj, 'orthoSize', `${path}.orthoSize`);
  if (orthoSize <= 0) {
    throw new ShlsValidationError(`${path}.orthoSize`, 'must be > 0', orthoSize);
  }
  const aabbObj = requireObject(obj.aabb, `${path}.aabb`);
  return {
    camPos,
    camForward,
    orthoSize,
    aabb: {
      min: requireVec3(aabbObj.min, `${path}.aabb.min`),
      max: requireVec3(aabbObj.max, `${path}.aabb.max`),
    },
  };
}

function requireObject(value: unknown, path: string): Record<string, unknown> {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    throw new ShlsValidationError(path, 'must be an object', value);
  }
  return value as Record<string, unknown>;
}

function requireString(obj: Record<string, unknown>, key: string, path: string): string {
  const v = obj[key];
  if (typeof v !== 'string') {
    throw new ShlsValidationError(path, `must be string, got ${describeType(v)}`, v);
  }
  return v;
}

function requireNumber(obj: Record<string, unknown>, key: string, path: string): number {
  const v = obj[key];
  if (typeof v !== 'number' || !Number.isFinite(v)) {
    throw new ShlsValidationError(
      path,
      `must be finite number, got ${describeType(v)}`,
      v,
    );
  }
  return v;
}

function requireVec3(value: unknown, path: string): Vec3 {
  if (
    !Array.isArray(value) ||
    value.length !== 3 ||
    !value.every((n) => typeof n === 'number' && Number.isFinite(n))
  ) {
    throw new ShlsValidationError(path, 'must be [x, y, z] of finite numbers', value);
  }
  return [value[0], value[1], value[2]] as const;
}

function describeType(v: unknown): string {
  if (v === null) return 'null';
  if (Array.isArray(v)) return 'array';
  return typeof v;
}

// TypeScript declarations for shls/scripts/adapt-sog-octree.mjs.
//
// The manifest shape itself is declared in shls/src/delivery/types.ts; this
// file only covers the script's exported helpers.

import type { DeliveryManifest } from '../src/delivery/types';

export const SHLS_DELIVERY_VERSION: '0.3';
export const MANIFEST_NAME: 'manifest.shls.json';

export function sha256Hex(bytes: Uint8Array): string;

export interface LodMetaLike {
  lodLevels: number;
  filenames: string[];
  tree: unknown;
}

export function groupLevels(lodMeta: LodMetaLike): { level: number[]; levels: number[][]; splats: number[] };

export function payloadFilesOf(fileMeta: unknown): string[];

/** Writes `lod-meta.json.gz` beside the index unless `writeEncodings` is false. */
export function buildDeliveryManifest(
  bundleDir: string, sceneId?: string, opts?: { writeEncodings?: boolean },
): DeliveryManifest;

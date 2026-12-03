// TypeScript declarations for shls/scripts/pack.mjs.
//
// Only the pure helpers are declared. main() does file I/O and isn't a
// public API.

export function alignUp(n: number, align: number): number;

export interface PlannedRange {
  offset: number;
  length: number;
}

export function planByteRanges(
  variantLengths: readonly number[],
  align?: number,
): PlannedRange[];

export function totalBlobSize(ranges: readonly PlannedRange[]): number;

export function sha256Hex(bytes: Uint8Array): string;

/// <reference types="@webgpu/types" />
// GPU milliseconds for SHLS's own passes, from timestamp queries.
//
// A BATCH is one command buffer's worth of spans: `span(name)` hands out the
// timestampWrites for one compute or render pass the caller begins, `resolve`
// goes on the same encoder before finish(), `collect` after the submit reads
// the numbers back (async, a frame or two later). Batches come from a small
// pool, so a readback still in flight never blocks the next frame: with none
// free, `batch()` returns null and that frame goes untimed.
//
// Only passes SHLS begins itself can be timed. WebGPU writes timestamps at
// pass boundaries, so a draw recorded into somebody else's open pass (the
// engine's forward pass) is inside that pass's number, not here.
//
// Needs the device's 'timestamp-query' feature; without it `create` returns
// null and every caller runs untimed.

const SPANS_PER_BATCH = 16;
const POOL = 4;

export interface GpuTimingSample {
  /** Summed ms per span name, from the latest batch of each name. */
  readonly last: ReadonlyMap<string, number>;
  /** The latest result per name that arrived since the last take, each
   *  handed over once: two batches read back in one frame count once, not as
   *  one frame's worth of both. */
  take(): Map<string, number>;
}

class Batch {
  readonly querySet: GPUQuerySet;
  private readonly resolveBuf: GPUBuffer;
  private readonly readBuf: GPUBuffer;
  names: string[] = [];
  busy = false;

  constructor(device: GPUDevice) {
    this.querySet = device.createQuerySet({ type: 'timestamp', count: SPANS_PER_BATCH * 2 });
    this.resolveBuf = device.createBuffer({ size: SPANS_PER_BATCH * 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    this.readBuf = device.createBuffer({ size: SPANS_PER_BATCH * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  }

  span(name: string): GPUComputePassTimestampWrites | undefined {
    const k = this.names.length;
    if (k >= SPANS_PER_BATCH) return undefined;
    this.names.push(name);
    return { querySet: this.querySet, beginningOfPassWriteIndex: k * 2, endOfPassWriteIndex: k * 2 + 1 };
  }

  resolve(enc: GPUCommandEncoder): void {
    const n = this.names.length * 2;
    if (n === 0) return;
    enc.resolveQuerySet(this.querySet, 0, n, this.resolveBuf, 0);
    enc.copyBufferToBuffer(this.resolveBuf, 0, this.readBuf, 0, n * 8);
  }

  async read(): Promise<Map<string, number>> {
    const out = new Map<string, number>();
    const n = this.names.length;
    if (n === 0) return out;
    await this.readBuf.mapAsync(GPUMapMode.READ, 0, n * 16);
    const t = new BigInt64Array(this.readBuf.getMappedRange(0, n * 16));
    for (let k = 0; k < n; k++) {
      const ns = Number(t[k * 2 + 1] - t[k * 2]);
      // A pass the GPU did not run (or a driver that zeroes) reads as <= 0.
      if (ns > 0) out.set(this.names[k], (out.get(this.names[k]) ?? 0) + ns / 1e6);
    }
    this.readBuf.unmap();
    return out;
  }

  destroy(): void {
    this.querySet.destroy();
    this.resolveBuf.destroy();
    this.readBuf.destroy();
  }
}

export interface ShlsTimingBatch {
  span(name: string): GPUComputePassTimestampWrites | undefined;
  /** On the batch's encoder, after its last timed pass, before finish(). */
  resolve(enc: GPUCommandEncoder): void;
  /** After the encoder's command buffer is submitted. */
  collect(): void;
}

export class ShlsGpuTimer implements GpuTimingSample {
  private readonly pool: Batch[] = [];
  private readonly latest = new Map<string, number>();
  private fresh = new Map<string, number>();
  private destroyed = false;

  private constructor(private readonly device: GPUDevice) {}

  static create(device: GPUDevice): ShlsGpuTimer | null {
    return device.features.has('timestamp-query') ? new ShlsGpuTimer(device) : null;
  }

  get last(): ReadonlyMap<string, number> { return this.latest; }

  take(): Map<string, number> {
    const out = this.fresh;
    this.fresh = new Map();
    return out;
  }

  /** A batch for one command buffer, or null if every batch is still in flight. */
  batch(): ShlsTimingBatch | null {
    if (this.destroyed) return null;
    let b = this.pool.find((x) => !x.busy);
    if (!b) {
      if (this.pool.length >= POOL) return null;
      b = new Batch(this.device);
      this.pool.push(b);
    }
    const batch = b;
    batch.busy = true;
    batch.names = [];
    return {
      span: (name) => batch.span(name),
      resolve: (enc) => batch.resolve(enc),
      collect: () => {
        batch.read().then((m) => {
          // Per name: this batch's total replaces the last one, so a span that
          // runs every frame reads as ms a frame, and one that runs now and
          // then (a decode) holds its last value.
          for (const [name, ms] of m) {
            this.latest.set(name, ms);
            this.fresh.set(name, ms);
          }
        }).catch(() => { /* device lost or destroyed mid-read: untimed */ })
          .finally(() => { batch.busy = false; if (this.destroyed) batch.destroy(); });
      },
    };
  }

  destroy(): void {
    this.destroyed = true;
    for (const b of this.pool) if (!b.busy) b.destroy();
  }
}

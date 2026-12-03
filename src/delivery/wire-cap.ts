// How many transfers the delivery client keeps on the wire: enough to fill the
// link through each request's round trip, and no more. Pure, with explicit
// time, so the service worker and the bench's model of it run the same rule.
//
// WHY. A fixed cap is right for one link only. The bench (engine in the loop,
// 2026-09-22): three transfers on the wire suit 25 Mbit/s at 130 ms and
// 100 Mbit/s at 20 ms, but at 300 Mbit/s and 200 ms they leave the link idle
// through every round trip, and the first picture lands at 3.6 s against the
// stock engine's 1.7 s. Twelve fixes that link (1.7 s) and costs the slow
// ones about 5%, where files that share the link finish together, late.
//
// THE RULE. A transfer spends one round trip before its first byte, then
// shares the link. The link stays full when the bytes on the wire cover
// bandwidth x round trip (the bandwidth-delay product) with one transfer's
// worth to spare:
//
//   cap = ceil(headroom x rate x rtt / meanBytes) + 1, within [minCap, maxCap]
//
// rtt is the smallest recent time to first byte (the path, not a queue).
// rate is bytes received per millisecond of BUSY time, the time at least one
// transfer is receiving body bytes: on one bottleneck the link runs at full
// speed whenever anything is flowing, so this measures the link and not the
// cap. (Bytes over wall time would measure the cap and never let it grow.)
// Until both are known the cap is minCap, the value fixed caps settled on.

export interface WireCapOpts {
  minCap?: number;
  maxCap?: number;
  /** Bandwidth-delay product multiplier. */
  headroom?: number;
  /** Busy milliseconds of history the rate is taken over. */
  windowMs?: number;
  /** Time-to-first-byte samples the round trip is the minimum of. */
  rttSamples?: number;
}

export interface WireCap {
  /** A transfer's first byte arrived, `ttfbMs` after it was sent. */
  firstByte(nowMs: number, ttfbMs: number): void;
  /** A transfer's last byte arrived: `bytes` in its body. */
  done(nowMs: number, bytes: number): void;
  /** A transfer ended without a body (error, empty). */
  abandoned(nowMs: number): void;
  /** Transfers to allow on the wire now. */
  cap(): number;
  /** For logs and the bench. */
  snapshot(): { rttMs: number | null; mbps: number | null; meanBytes: number | null; cap: number };
}

export function createWireCap(o: WireCapOpts = {}): WireCap {
  const minCap = o.minCap ?? 3;
  const maxCap = Math.max(minCap, o.maxCap ?? 16);
  const headroom = o.headroom ?? 1.25;
  const windowMs = o.windowMs ?? 1500;
  const rttN = o.rttSamples ?? 8;

  let active = 0;
  let lastT = 0;
  let busyMs = 0;
  let bytesIn = 0;
  /** (busy ms, bytes) at each completion; oldest first. */
  const marks: Array<[number, number]> = [[0, 0]];
  const rtts: number[] = [];
  let meanBytes: number | null = null;

  const advance = (now: number) => {
    if (active > 0 && now > lastT) busyMs += now - lastT;
    lastT = Math.max(lastT, now);
  };

  const rate = (): number | null => {
    // Bytes per busy millisecond over the newest `windowMs` of busy time.
    if (marks.length < 3) return null;
    const [b1, n1] = marks[marks.length - 1];
    let k = marks.length - 2;
    while (k > 0 && b1 - marks[k][0] < windowMs) k--;
    const [b0, n0] = marks[k];
    return b1 - b0 > 1 ? (n1 - n0) / (b1 - b0) : null;
  };
  const rtt = (): number | null => (rtts.length ? Math.min(...rtts) : null);

  const cap = (): number => {
    const r = rate();
    const t = rtt();
    if (r == null || t == null || meanBytes == null || meanBytes <= 0) return minCap;
    const n = Math.ceil((headroom * r * t) / meanBytes) + 1;
    return Math.min(maxCap, Math.max(minCap, n));
  };

  return {
    firstByte(now, ttfb) {
      advance(now);
      active++;
      rtts.push(Math.max(0, ttfb));
      if (rtts.length > rttN) rtts.shift();
    },
    done(now, bytes) {
      advance(now);
      active = Math.max(0, active - 1);
      bytesIn += bytes;
      meanBytes = meanBytes == null ? bytes : meanBytes * 0.8 + bytes * 0.2;
      marks.push([busyMs, bytesIn]);
      // Keep what the window can reach, and a little more.
      while (marks.length > 2 && marks[marks.length - 1][0] - marks[1][0] > windowMs * 2) marks.shift();
    },
    abandoned(now) {
      advance(now);
      active = Math.max(0, active - 1);
    },
    cap,
    snapshot() {
      const r = rate();
      return {
        rttMs: rtt(),
        mbps: r == null ? null : (r * 8 * 1000) / 1e6,
        meanBytes,
        cap: cap(),
      };
    },
  };
}

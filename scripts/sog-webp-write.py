#!/usr/bin/env python3
"""Write raw RGBA buffers out as lossless WebP for the SHLS shell bake.

The counterpart to sog-webp-dump.py, and for the same reason: Node cannot
encode WebP and this repo carries no encoder, but Pillow does both. Everything
about the SOG format itself stays in src/sog/encode.ts.

  python scripts/sog-webp-write.py <manifest.json>

manifest is [{"src": "<raw rgba>", "dst": "<out.webp>", "w": N, "h": N}, ...].

LOSSLESS IS NOT OPTIONAL. These images are not pictures; every byte is a
quantised attribute, and sh0's alpha channel is opacity. Lossy WebP would
silently move splats and shift colours. Pillow needs lossless=True AND
exact=True -- without `exact` it is free to rewrite the colour channels of
fully transparent texels, which here are the padding texels past `count` but
could just as well be a genuinely invisible splat.
"""

import json
import sys
from pathlib import Path

from PIL import Image


def main(argv):
    if len(argv) != 1:
        print("usage: sog-webp-write.py <manifest.json>", file=sys.stderr)
        return 2
    spec = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    out = []
    for e in spec:
        raw = Path(e["src"]).read_bytes()
        want = e["w"] * e["h"] * 4
        if len(raw) != want:
            print(f"{e['src']}: {len(raw)} bytes, expected {want}", file=sys.stderr)
            return 1
        im = Image.frombytes("RGBA", (e["w"], e["h"]), raw)
        dst = Path(e["dst"])
        dst.parent.mkdir(parents=True, exist_ok=True)
        im.save(dst, "WEBP", lossless=True, exact=True, quality=100, method=6)
        out.append({"dst": str(dst), "bytes": dst.stat().st_size})
    json.dump(out, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

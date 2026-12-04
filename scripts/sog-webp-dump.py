#!/usr/bin/env python3
"""Decode WebP images to raw RGBA for the SHLS shell bake.

Node cannot decode WebP and this repo carries no encoder (no sharp, no cwebp),
but Pillow is present and does both. This is deliberately the ONLY thing Python
does in the bake: the SOG rules themselves stay in src/sog/decode.ts, which
is checked number for number against the engine's own reader. A second
transcription of those rules in another language is a second thing to drift.

  python scripts/sog-webp-dump.py <out-dir> <image.webp> ...

Writes <out-dir>/<i>.rgba for each input, prints JSON [{"w":..,"h":..}, ...].

EXACTNESS MATTERS HERE. sh0's alpha channel is opacity, not transparency, so the
decode must not premultiply or colour-manage. Pillow's convert("RGBA") on a WebP
does neither; a browser 2D canvas does both, which is why the decoder's own
header warns against that path.
"""

import json
import sys
from pathlib import Path

from PIL import Image


def main(argv):
    if len(argv) < 2:
        print("usage: sog-webp-dump.py <out-dir> <image.webp> ...", file=sys.stderr)
        return 2
    out = Path(argv[0])
    out.mkdir(parents=True, exist_ok=True)
    dims = []
    for i, src in enumerate(argv[1:]):
        with Image.open(src) as im:
            rgba = im.convert("RGBA")
            (out / f"{i}.rgba").write_bytes(rgba.tobytes())
            dims.append({"w": rgba.width, "h": rgba.height})
    json.dump(dims, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

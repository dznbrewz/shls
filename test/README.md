# Tests

```
npm test
```

Playwright is the runner, but these are plain unit tests. No browser is launched and no
server is needed.

## Why some tests skip

Most of the suite is pure logic and always runs: manifest validation, scheduler scoring,
ABR throughput and coverage-gate behaviour, packing and byte-range math.

A smaller set of integration tests reads a real chunked scene from disk and skips when
one is not present. Splat captures are large and usually licensed, so none ship with
this repository.

To run those, put a chunked scene at:

```
fixtures/example-chunked/
  manifest.json            legacy many-files manifest (optional)
  manifest.shls.json       SHLS manifest
  <chunk blobs>
```

`manifest.shls.json` is what most of the gated tests need. You can produce one from an
existing many-files layout with:

```
node scripts/convert-legacy.mjs fixtures/example-chunked/manifest.json
node scripts/pack.mjs fixtures/example-chunked/manifest.shls.json
```

## One test is marked fixme

`shls-manifest.spec.ts` carries a `test.fixme` asserting that a manifest contains a mix
of root and child chunks with consistent parent links. It is kept rather than deleted
because the failure it describes is a general trap: if a scene is sliced flat, every
chunk becomes a root, and view-dependent culling quietly stops doing anything. The
manifest is the cheapest place to notice that, which is the reason the assertion exists.

## Not included

Some specs from the original development tree are held back:

- `shls-prefetch.spec.ts`: three of its tests (virtual-camera prefetch entries,
  spare-slot fill, the ABR kill-switch contract) currently fail in the development
  tree too. It returns once they are fixed rather than shipping red.

- `shls-v02.spec.ts` depends on an octree slicer that is a host-side asset tool rather
  than part of this package.
- OPFS, worker-topology and HUD specs test a host application's streaming layer, not
  SHLS itself.

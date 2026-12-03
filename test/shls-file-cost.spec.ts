// Data regression: every file a shipped bundle's tree can ask for must cost the
// pool at least what loading it really takes.
//
// THE BUG THIS EXISTS FOR, introduced and caught on 2026-10-11. The SHLS pool
// charges a file `ceil(fileSplats / PAGE) * PAGE` pages, and `fileSplats` was
// derived purely from the largest `offset + count` the tree REFERENCES in that
// file. That is the file's real size only while the tree references all of it.
//
// The level-pure shell bake broke exactly that assumption: it repoints each
// node's coarsest level at a new shell file, so a source file that held both
// coarsest and finer slices stays referenced through a SMALLER extent than it
// physically contains. The pool then fills while the runtime still believes it
// has room, the allocation returns null, the fetch throws "pool full", and the
// file is retried behind an exponential backoff for ever. A town that never
// finishes loading, from a number being 8 pages too small.
//
// Measured straight after the bake first ran: aix file 6 was charged 144,965
// splats against a real 218,294 (one page short) and perry-road file 0 was
// charged 9,546 against 527,185 (EIGHT pages short). The fix is that the index
// now declares `fileSplats` per file and `treeFromLodMeta` prefers it.
//
// This is a data spec on purpose. The logic was already covered; what was not
// covered was whether the bundles on disk satisfy the contract, and that is the
// only thing that would have caught this the moment the bake landed.

import { test, expect } from '@playwright/test';
import { existsSync, readFileSync, readdirSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { treeFromLodMeta, type LodMeta } from '../src/runtime/tree';

const ARENA = resolve(dirname(fileURLToPath(import.meta.url)), '../../public/arena');
/** The pool's page, from the SHLS pool plan. */
const PAGE = 65536;
const pages = (n: number) => Math.ceil(n / PAGE) * PAGE;

const bundles = () => (existsSync(ARENA) ? readdirSync(ARENA) : [])
  .filter((d) => existsSync(join(ARENA, d, 'lod-meta.json')));

test('every bundle on disk charges at least what loading each file needs', () => {
  const dirs = bundles();
  // A stripped tree (the CF Pages prebuild deletes the big arena files) has
  // nothing to check, and that is not a failure.
  if (!dirs.length) test.skip();
  const short: string[] = [];
  let checked = 0;
  for (const d of dirs) {
    const dir = join(ARENA, d);
    const meta = JSON.parse(readFileSync(join(dir, 'lod-meta.json'), 'utf8')) as LodMeta;
    const tree = treeFromLodMeta(meta);
    tree.fileUrls.forEach((u, f) => {
      const p = join(dir, u);
      if (!existsSync(p)) return;
      const real = (JSON.parse(readFileSync(p, 'utf8')) as { count?: number }).count ?? 0;
      if (!(real > 0)) return;
      // A file nothing references is never fetched, so it is never charged and
      // never allocated. Those are the bake's reported orphans.
      if (tree.fileSplats[f] <= 0) return;
      checked++;
      if (pages(tree.fileSplats[f]) < pages(real)) {
        short.push(`${d}/${u}: charged ${tree.fileSplats[f].toLocaleString()} splats `
          + `(${pages(tree.fileSplats[f]) / PAGE} pages) but loading it needs `
          + `${real.toLocaleString()} (${pages(real) / PAGE} pages)`);
      }
    });
  }
  expect(checked, 'no files were actually checked, so this proved nothing').toBeGreaterThan(0);
  expect(short, 'a file charged less than it costs means a permanent "pool full" retry')
    .toEqual([]);
});

test('an index that declares its file sizes is believed over the referenced extent', () => {
  // The repair itself, as logic: a tree whose references cover only part of a
  // file must still charge the declared size.
  const node = (file: number, offset: number, count: number) => ({
    bound: { min: [0, 0, 0], max: [1, 1, 1] },
    lods: { 0: { file, offset, count } },
  });
  const base = { lodLevels: 1, filenames: ['a/meta.json'], tree: { children: [node(0, 0, 100)] } };
  expect(treeFromLodMeta(base as LodMeta).fileSplats[0]).toBe(100);
  expect(treeFromLodMeta({ ...base, fileSplats: [5000] } as LodMeta).fileSplats[0]).toBe(5000);
  // And never SHRINKS what the references already prove is there: a declared
  // size smaller than the referenced extent would be a broken index, and
  // trusting it would under-charge exactly as before.
  expect(treeFromLodMeta({ ...base, fileSplats: [10] } as LodMeta).fileSplats[0]).toBe(100);
});

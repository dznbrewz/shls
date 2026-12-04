"""SHLS with and without the occlusion row in selection: image quality and
error-seconds, from the scored image-quality runs (paper 07).

    python bench/image-quality/iq_occsel.py [width=960]

Reads  papers/07-shls-own-stack/results/image-quality-<W>.csv and .env.json (metrics.py)
Writes papers/07-shls-own-stack/results/occsel-claims.txt
"""
import csv, json, os, sys
from collections import defaultdict

REPO = os.getcwd()
W = sys.argv[1] if len(sys.argv) > 1 else '960'
P07 = os.path.join(REPO, 'bench', 'results', 'paper', 'results')
rows = list(csv.DictReader(open(os.path.join(P07, f'image-quality-{W}.csv'), encoding='utf-8')))
env = json.load(open(os.path.join(P07, f'image-quality-{W}.env.json'), encoding='utf-8'))
v = defaultdict(dict)
for r in rows:
    if r['contender'] in ('shls', 'shls-occsel') and r['rep'] in ('0', '', 'None'):
        v[(r['scene'], r['path'], r['contender'])][round(float(r['t']), 2)] = float(r['lpips'])
claims, better, worse, same = [], 0, 0, 0
for (s, p, c), by_t in sorted(v.items()):
    if c != 'shls-occsel': continue
    base = v.get((s, p, 'shls'), {})
    for t in sorted(by_t):
        if t not in base: continue
        a, b = base[t], by_t[t]
        if abs(a - b) < 0.0005: same += 1
        elif b < a: better += 1
        else: worse += 1
    pts = [f'{t:g}s {base[t]:.3f}->{by_t[t]:.3f}' for t in sorted(by_t) if t in base and t in (1.0, 2.0, 5.0)]
    claims.append(f'{s} {p}: LPIPS without->with row ' + ', '.join(pts))
claims.insert(0, f'LPIPS with the row vs without, over all captured frames: lower {better}, higher {worse}, equal within 0.0005 {same}')
es = defaultdict(dict)
for r in env['runs']:
    k = r['key'].split('.')
    if len(k) == 3 and k[2] in ('shls', 'shls-occsel') and r.get('errSeconds') is not None and not r.get('rep'):
        es[(k[0], k[1])][k[2]] = r['errSeconds']
for (s, p), d in sorted(es.items()):
    if len(d) == 2: claims.append(f'{s} {p}: error-seconds without {d["shls"]} with {d["shls-occsel"]}')
open(os.path.join(P07, 'occsel-claims.txt'), 'w').write('\n'.join(claims) + '\n')
print('\n'.join(claims))

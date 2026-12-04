"""Summarise the occlusion correctness grid (occ-grid.entry.ts) for paper 07.

    python bench/image-quality/occ_summary.py

Reads  bench/results/occ-grid/<town>.json
Writes papers/07-shls-own-stack/results/occ-grid.csv          one row per pose
       papers/07-shls-own-stack/results/occ-grid-claims.txt   aggregates the text quotes
"""
import csv, json, os
from collections import defaultdict

REPO = os.getcwd()
SRC = os.path.join(REPO, 'bench', 'results', 'occ-grid')
P07 = os.path.join(REPO, 'bench', 'results', 'paper', 'results')
TOWNS = ['la-sarraz', 'aix', 'la-filature', 'muggia']
rows, claims = [], []
tot = defaultdict(int)
for t in TOWNS:
    p = os.path.join(SRC, f'{t}.json')
    if not os.path.exists(p):
        claims.append(f'{t}: NOT RUN'); continue
    d = json.load(open(p, encoding='utf-8'))
    poses = d['poses']
    for q in poses:
        rows.append({'town': t, **{k: q.get(k) for k in ('cell', 'heightM', 'yawDeg', 'table', 'nodesSkipped', 'changedPx', 'changedFrac', 'maxDiff', 'psnr', 'visibleAll', 'visibleKept', 'frames')}})
    by_table = defaultdict(int)
    for q in poses: by_table[q['table']] += 1
    culled = [q for q in poses if q['nodesSkipped'] > 0]
    changed = [q for q in poses if q.get('changedPx', 0) > 0]
    by_h = defaultdict(lambda: [0, 0])
    for q in poses:
        by_h[q['heightM']][0] += 1; by_h[q['heightM']][1] += q.get('changedPx', 0) > 0
    worst = max(changed, key=lambda q: q['changedPx'], default=None)
    claims.append(f"{t}: {len(poses)} poses ({d['cells']} cells x {len(d['heights'])} heights x {d['yaws']} headings); rows used: "
                  + ', '.join(f'{k} {v}' for k, v in sorted(by_table.items()))
                  + f"; poses that skip nodes {len(culled)}; poses with any pixel changed >8/255: {len(changed)}"
                  + (f"; worst {worst['changedPx']} px ({100 * worst['changedFrac']:.3f}% of frame) at h={worst['heightM']} m, table {worst['table']}, PSNR {worst['psnr']}" if worst else ''))
    claims.append(f'{t} changed poses by height: ' + ', '.join(f'{h} m {c}/{n}' for h, (n, c) in sorted(by_h.items())))
    tot['poses'] += len(poses); tot['culled'] += len(culled); tot['changed'] += len(changed)
    tot['changed_low'] += sum(q['table'] == 'low' for q in changed); tot['changed_union'] += sum(q['table'] == 'union' for q in changed)
    tot['culled_low'] += sum(q['table'] == 'low' for q in culled); tot['culled_union'] += sum(q['table'] == 'union' for q in culled)
claims.insert(0, f"all towns: {tot['poses']} poses, {tot['culled']} skip nodes ({tot['culled_low']} on the 1.6 m row, {tot['culled_union']} on the union), "
                 f"{tot['changed']} change any pixel ({tot['changed_low']} on the 1.6 m row, {tot['changed_union']} on the union)")
if rows:
    with open(os.path.join(P07, 'occ-grid.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
open(os.path.join(P07, 'occ-grid-claims.txt'), 'w').write('\n'.join(claims) + '\n')
print('\n'.join(claims))

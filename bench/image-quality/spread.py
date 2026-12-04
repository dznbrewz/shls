"""Run-to-run spread of Table 2, from run-repeats.mjs plus the original 11-07 runs.

    python bench/image-quality/spread.py

Reads   bench/results/engine-loop/<scene>.<path>.cold-100-20.{nc*,rep<k>-<id>}.json
        bench/results/runtime-sim/<scene>.<path>.cold-100-20.{nov7,rep<k>}.json
Writes  papers/07-shls-own-stack/results/spread.csv            every run's error-seconds
        papers/07-shls-own-stack/results/spread-claims.txt     the aggregates the text quotes
        papers/07-shls-own-stack/figures/err-<scene>-<path>.dat per-frame error, 10 Hz, mean of repeats
"""
import csv, glob, json, os
import numpy as np

REPO = os.getcwd()
R = os.path.join(REPO, 'bench', 'results')
P07 = os.path.join(REPO, 'bench', 'results', 'paper')
SCENES = ['la-sarraz', 'aix', 'la-filature', 'muggia']
PATHS = ['static', 'turn', 'drive']
ORIG = {'pc2214': 'nc214', 'pc2226dist': 'nc2226dist', 'pc2226err': 'nc2226err', 'pc2233': 'nc2233'}

def load(p):
    try: return json.load(open(p, encoding='utf-8'))
    except FileNotFoundError: return None

rows, claims, curves = [], [], {}
ratio_lo, ratio_hi, sim_identical, sim_pairs = [], [], 0, 0
for s in SCENES:
    for p in PATHS:
        base = f'{s}.{p}.cold-100-20'
        cell = {}
        # SHLS runtime-sim: the original run and the repeats.
        sims = []
        for tag in ['nov7', 'rep1', 'rep2']:
            d = load(os.path.join(R, 'runtime-sim', f'{base}.{tag}.json'))
            if d: sims.append(d['errSeconds']); rows.append({'scene': s, 'path': p, 'system': 'shls', 'run': tag, 'errSeconds': d['errSeconds']})
            if d and tag.startswith('rep'):
                curves.setdefault((s, p, 'shls'), []).append([(f['t'], f['err']) for f in d['frames']])
        if len(sims) >= 2:
            sim_pairs += 1; sim_identical += len(set(sims)) == 1
        cell['shls'] = sims
        for c, orig in ORIG.items():
            vals = []
            d = load(os.path.join(R, 'engine-loop', f'{base}.{orig}.json'))
            if d: vals.append(d['shlsScoreNoCover']['errSeconds']); rows.append({'scene': s, 'path': p, 'system': c, 'run': 'orig', 'errSeconds': vals[-1]})
            for k in (1, 2, 3):
                d = load(os.path.join(R, 'engine-loop', f'{base}.rep{k}-{c}.json'))
                if not d: continue
                vals.append(d['shlsScoreNoCover']['errSeconds']); rows.append({'scene': s, 'path': p, 'system': c, 'run': f'rep{k}', 'errSeconds': vals[-1]})
                if 'err' in d['frames'][0]:
                    curves.setdefault((s, p, c), []).append([(f['t'], f['err']) for f in d['frames']])
            cell[c] = vals
        if cell['shls'] and all(cell[c] for c in ORIG):
            # Best engine per row, judged on each configuration's mean; the ratio's
            # range takes the worst and best case of both sides.
            best = min(ORIG, key=lambda c: np.mean(cell[c]))
            lo = min(cell[best]) / max(cell['shls']); hi = max(cell[best]) / min(cell['shls'])
            ratio_lo.append(lo); ratio_hi.append(hi)
            spread = max((max(v) - min(v)) / np.mean(v) * 100 for c, v in cell.items() if c != 'shls' and len(v) > 1)
            claims.append(f'{s} {p}: best engine {best} {min(cell[best]):.2f}-{max(cell[best]):.2f} (n={len(cell[best])}), SHLS {min(cell["shls"]):.2f}-{max(cell["shls"]):.2f} (n={len(cell["shls"])}), ratio {lo:.1f}-{hi:.1f}x, widest engine spread in row {spread:.1f}%')

all_spreads = []
by = {}
for r in rows: by.setdefault((r['scene'], r['path'], r['system']), []).append(r['errSeconds'])
for (s, p, c), v in by.items():
    if c != 'shls' and len(v) > 1: all_spreads.append((max(v) - min(v)) / np.mean(v) * 100)
if ratio_lo:
    claims.insert(0, f'ratio best-engine/SHLS over all rows: worst case {min(ratio_lo):.1f}x, best case {max(ratio_hi):.1f}x')
if all_spreads:
    claims.insert(1, f'engine (max-min)/mean over runs per configuration: median {np.median(all_spreads):.1f}%, max {max(all_spreads):.1f}% ({len(all_spreads)} configurations)')
claims.insert(2, f'SHLS runtime-sim identical across runs in {sim_identical} of {sim_pairs} rows')

with open(os.path.join(P07, 'results', 'spread.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['scene', 'path', 'system', 'run', 'errSeconds']); w.writeheader(); w.writerows(rows)
open(os.path.join(P07, 'results', 'spread-claims.txt'), 'w').write('\n'.join(claims) + '\n')

# Curves at 10 Hz, mean over the repeats that carry per-frame error.
for s in SCENES:
    for p in PATHS:
        cols = ['shls', 'pc2214', 'pc2226dist', 'pc2226err', 'pc2233']
        series = {}
        for c in cols:
            runs = curves.get((s, p, c), [])
            if not runs: continue
            T = np.arange(0, max(t for t, _ in runs[0]) + 1e-9, 0.1)
            series[c] = np.mean([np.interp(T, [t for t, _ in r], [e for _, e in r]) for r in runs], 0)
        if not series: continue
        n = min(len(v) for v in series.values())
        lines = ['t ' + ' '.join(cols)]
        for i in range(n):
            lines.append(f'{i * 0.1:.1f} ' + ' '.join(f'{series[c][i]:.4f}' if c in series else 'nan' for c in cols))
        open(os.path.join(P07, 'figures', f'err-{s}-{p}.dat'), 'w').write('\n'.join(lines) + '\n')
print('\n'.join(claims))

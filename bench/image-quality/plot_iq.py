"""Figures and summaries from metrics.py's per-frame CSV (paper 07).

    python bench/image-quality/plot_iq.py [width=960]

Writes, under papers/07-shls-own-stack/:
  figures/iq-<metric>-<scene>-<path>.dat   t and one column per system, for pgfplots
  results/image-quality-<W>-summary.csv    every system at t = 2, 5, 10 s and the last frame
  figures/strip-<scene>-<path>.png         frames over time: SHLS, the best engine
                                           configuration of Table 2, and each one's reference
Only the frames and numbers metrics.py scored are used.
"""
import csv, os, sys
from collections import defaultdict
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = os.getcwd()
W = sys.argv[1] if len(sys.argv) > 1 else '960'
P07 = os.path.join(REPO, 'bench', 'results', 'paper')
FIG = os.path.join(P07, 'figures'); os.makedirs(FIG, exist_ok=True)
OUT = os.path.join(REPO, 'bench', 'probe', 'out')
SYSTEMS = ['shls', 'pc2214', 'pc2226dist', 'pc2226err', 'pc2233']
rows = list(csv.DictReader(open(os.path.join(P07, 'results', f'image-quality-{W}.csv'), encoding='utf-8')))
for r in rows:
    for k in ('t', 'psnr', 'ssim', 'lpips', 'score_err'): r[k] = float(r[k])
    r['rep'] = int(r['rep'])

by = defaultdict(list)
for r in rows: by[(r['scene'], r['path'], r['contender'])].append(r)

# Frame strips. Best engine configuration per row of Table 2 (no-cover error-seconds).
BEST = {('la-sarraz', p): 'pc2233' for p in ('static', 'turn', 'drive')}
BEST.update({('muggia', p): 'pc2233' for p in ('static', 'turn', 'drive')})
BEST.update({('aix', 'static'): 'pc2233', ('aix', 'turn'): 'pc2226dist', ('aix', 'drive'): 'pc2226dist'})
BEST.update({('la-filature', 'static'): 'pc2226err', ('la-filature', 'turn'): 'pc2233', ('la-filature', 'drive'): 'pc2226err'})

# pgfplots data: the mean over repeats at each capture time; `best` repeats the
# column of Table 2's best engine configuration for that run.
for metric in ('lpips', 'psnr', 'ssim'):
    for (scene, path) in sorted({(r['scene'], r['path']) for r in rows}):
        ts = sorted({r['t'] for r in rows if r['scene'] == scene and r['path'] == path})
        lines = ['t ' + ' '.join(SYSTEMS) + ' best']
        for t in ts:
            vals = []
            for s in SYSTEMS:
                v = [r[metric] for r in by[(scene, path, s)] if r['t'] == t]
                vals.append(f'{np.mean(v):.4f}' if v else 'nan')
            vals.append(vals[SYSTEMS.index(BEST[(scene, path)])])
            lines.append(f'{t:g} ' + ' '.join(vals))
        open(os.path.join(FIG, f'iq-{metric}-{scene}-{path}.dat'), 'w').write('\n'.join(lines) + '\n')

# Summary at fixed times.
summ = []
for (scene, path, s), rs in sorted(by.items()):
    if not rs: continue
    last = max(r['t'] for r in rs)
    for label, t in (('2s', 2.0), ('5s', 5.0), ('10s', 10.0), ('end', last)):
        sel = [r for r in rs if abs(r['t'] - t) < 1e-6]
        if not sel: continue
        summ.append({'scene': scene, 'path': path, 'system': s, 'at': label, 't': t, 'n': len(sel),
                     'psnr': round(np.mean([r['psnr'] for r in sel]), 2), 'ssim': round(np.mean([r['ssim'] for r in sel]), 4),
                     'lpips': round(np.mean([r['lpips'] for r in sel]), 4), 'score_err': round(np.mean([r['score_err'] for r in sel]), 4)})
with open(os.path.join(P07, 'results', f'image-quality-{W}-summary.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(summ[0].keys())); w.writeheader(); w.writerows(summ)

NAME = {'shls': 'SHLS', 'pc2214': 'PlayCanvas 2.21.4', 'pc2226dist': 'PlayCanvas 2.22.6 dist.', 'pc2226err': 'PlayCanvas 2.22.6 error', 'pc2233': 'PlayCanvas 2.23.3'}
STRIP_T = {'static': [1, 2, 5, 10, 29.98], 'turn': [2, 10, 10.5, 11, 12, 24.98], 'drive': [2, 10, 15, 20, 30, 39.98]}
try:
    font = ImageFont.truetype('arial.ttf', 22); small = ImageFont.truetype('arial.ttf', 18)
except OSError:
    font = small = ImageFont.load_default()
# Only Muggia's licence (CC BY) covers publishing pictures of the place.
for path in ('static', 'turn', 'drive'):
    scene = 'muggia'
    best = BEST[(scene, path)]
    rs = {s: {r['t']: r for r in by[(scene, path, s)] if r['rep'] == 0} for s in ('shls', best)}
    ts = [t for t in STRIP_T[path] if t in rs['shls'] and t in rs[best]]
    if not ts: continue
    tw, th = 384, 216
    lab = 210
    rowsdef = [('shls', 'frame', 'SHLS'), ('shls', 'reference', 'SHLS, full detail'), (best, 'frame', NAME[best]), (best, 'reference', 'its full detail')]
    canvas = Image.new('RGB', (lab + tw * len(ts), 30 + th * len(rowsdef) + 4 * len(rowsdef)), 'white')
    d = ImageDraw.Draw(canvas)
    for j, t in enumerate(ts):
        d.text((lab + j * tw + tw // 2 - 30, 4), f't = {t:g} s', fill='black', font=font)
    for i, (s, col, label) in enumerate(rowsdef):
        y = 30 + i * (th + 4)
        d.text((6, y + th // 2 - 24), label, fill='black', font=small)
        for j, t in enumerate(ts):
            r = rs[s][t]
            im = Image.open(os.path.join(OUT, r[col])).convert('RGB').resize((tw, th), Image.LANCZOS)
            canvas.paste(im, (lab + j * tw, y))
            if col == 'frame':
                txt = f"LPIPS {r['lpips']:.3f}  PSNR {r['psnr']:.1f}"
                d.rectangle([lab + j * tw, y + th - 26, lab + j * tw + 250, y + th], fill='black')
                d.text((lab + j * tw + 6, y + th - 24), txt, fill='white', font=small)
    canvas.save(os.path.join(FIG, f'strip-{scene}-{path}.png'))
print(f'{len(rows)} frames -> data files, summary, strips')

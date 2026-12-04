"""Top-down point-cloud figures of one town for paper 07, from dump-points.entry.ts.

    python bench/image-quality/plot_points.py muggia 3

Writes papers/07-shls-own-stack/figures/<scene>-{colour,density,levels,visibility,cells}.png
Every pixel comes from the dumped splats and node state; nothing is drawn by hand
except the camera marker and its field-of-view wedge, placed from the dumped pose.
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, ListedColormap, BoundaryNorm

REPO = os.getcwd()
scene = sys.argv[1] if len(sys.argv) > 1 else 'muggia'
level = sys.argv[2] if len(sys.argv) > 2 else '3'
base = os.path.join(REPO, 'bench', 'results', 'image-quality', 'points', f'{scene}-L{level}')
meta = json.load(open(base + '.json', encoding='utf-8'))
P = np.fromfile(base + '.f32', dtype=np.float32).reshape(-1, 7)
node = np.fromfile(base + '.i32', dtype=np.int32)
OUT = os.path.join(REPO, 'bench', 'results', 'paper', 'figures')
os.makedirs(OUT, exist_ok=True)

x, y, z = P[:, 0], P[:, 1], P[:, 2]
rgb = np.clip(P[:, 3:6], 0, 1)
alpha = np.clip(P[:, 6], 0, 1)
# The bundles are stored upside down (rotation [180,0,0] in the scene table):
# world up is -y local, so the highest surface is the smallest local y and is
# drawn last, on top.
order = np.argsort(-y)
cam = np.array(meta['camera']['pos']); fwd = np.array(meta['camera']['forward'])
lv = np.array([nd['level'] for nd in meta['nodes']])
lvo = np.array([nd['levelOcc'] for nd in meta['nodes']])
inview = np.array([nd['inView'] for nd in meta['nodes']])
visc = np.array([bool(nd['visibleFromCell']) for nd in meta['nodes']])

# Frame: the dense part of the town (1st to 99th percentile), so a few stray
# far splats do not shrink the picture.
x0, x1 = np.percentile(x, [1, 99]); z0, z1 = np.percentile(z, [1, 99])
pad = 0.04 * max(x1 - x0, z1 - z0)
ext = (x0 - pad, x1 + pad, z0 - pad, z1 + pad)

def camera(ax, colour='white'):
    ax.plot(cam[0], cam[2], 'o', ms=4, mfc=colour, mec='black', mew=0.6, zorder=5)
    h = np.arctan2(fwd[2], fwd[0])
    half = np.arctan(np.tan(meta['camera']['fovY'] / 2) * meta['camera']['aspect'])
    r = 0.22 * (ext[1] - ext[0])
    for s in (-1, 1):
        ax.plot([cam[0], cam[0] + r * np.cos(h + s * half)], [cam[2], cam[2] + r * np.sin(h + s * half)], '-', color=colour, lw=0.8, zorder=5)

def frame(ax, bg):
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect('equal')
    ax.set_facecolor(bg); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)

def save(fig, name):
    fig.savefig(os.path.join(OUT, f'{scene}-{name}.png'), dpi=300, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)

W_IN = 3.2
H_IN = W_IN * (ext[3] - ext[2]) / (ext[1] - ext[0])

# 1. The splats in their own colour.
fig, ax = plt.subplots(figsize=(W_IN, H_IN))
ax.scatter(x[order], z[order], s=0.05, c=np.c_[rgb[order], alpha[order] * 0.9], marker='.', linewidths=0, rasterized=True)
camera(ax); frame(ax, '#111111'); save(fig, 'colour')

# 2. Splat density, splats per 0.5 m x 0.5 m column.
fig, ax = plt.subplots(figsize=(W_IN * 1.18, H_IN))
bins = [np.arange(ext[0], ext[1], 0.5), np.arange(ext[2], ext[3], 0.5)]
hgram, xe, ze = np.histogram2d(x, z, bins=bins)
im = ax.imshow(hgram.T, origin='lower', extent=(xe[0], xe[-1], ze[0], ze[-1]), cmap='inferno', norm=LogNorm(vmin=1, vmax=hgram.max()), interpolation='nearest')
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02); cb.set_label('splats per 0.25 m$^2$', fontsize=7); cb.ax.tick_params(labelsize=6)
camera(ax); frame(ax, 'black'); save(fig, 'density')

# 3. The level the selector picks for each node from the camera (0 = finest).
L = meta['levels']
cmap = ListedColormap(plt.get_cmap('viridis_r', L)(np.arange(L)))
norm = BoundaryNorm(np.arange(-0.5, L + 0.5), L)
for name, levels in (('levels', lv), ('levels-occ', lvo)):
    fig, ax = plt.subplots(figsize=(W_IN * 1.18, H_IN))
    sc = ax.scatter(x[order], z[order], s=0.05, c=levels[node[order]], cmap=cmap, norm=norm, marker='.', linewidths=0, rasterized=True)
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02, ticks=range(L)); cb.set_label('level shown (0 finest)', fontsize=7); cb.ax.tick_params(labelsize=6)
    camera(ax, 'red'); frame(ax, 'white'); save(fig, name)

# 4. From the camera's standing cell: nodes in the frustum the table keeps,
#    nodes in the frustum it marks hidden, and everything outside the frustum.
cls = np.where(~inview[node], 0, np.where(visc[node], 1, 2))
colours = np.array([[0.82, 0.82, 0.82, 0.25], [0.12, 0.45, 0.85, 0.9], [0.90, 0.33, 0.13, 0.9]])
fig, ax = plt.subplots(figsize=(W_IN, H_IN))
for k in (0, 1, 2):
    m = order[cls[order] == k]
    ax.scatter(x[m], z[m], s=0.05, c=colours[k][None].repeat(len(m), 0), marker='.', linewidths=0, rasterized=True)
camera(ax, 'black'); frame(ax, 'white'); save(fig, 'visibility')

# 5. The table itself: per 4 m standing cell, the share of the town's nodes its
#    row marks hidden, over the splats in grey.
cm = meta['cellM']
fig, ax = plt.subplots(figsize=(W_IN * 1.18, H_IN))
ax.scatter(x[order], z[order], s=0.03, c='#bbbbbb', marker='.', linewidths=0, rasterized=True)
from matplotlib.patches import Rectangle
from matplotlib.collections import PatchCollection
rects = [Rectangle((c['i'] * cm, c['j'] * cm), cm, cm) for c in meta['cells']]
vals = np.array([100 * c['hiddenShare'] for c in meta['cells']])
pc = PatchCollection(rects, cmap='magma_r', alpha=0.9, linewidths=0)
pc.set_array(vals); pc.set_clim(0, 100); ax.add_collection(pc)
cb = fig.colorbar(pc, ax=ax, fraction=0.046, pad=0.02); cb.set_label("town's nodes hidden from the cell, %", fontsize=7); cb.ax.tick_params(labelsize=6)
camera(ax, 'black'); frame(ax, 'white'); save(fig, 'cells')

stats = {
    'scene': scene, 'level': int(level), 'splats': int(len(P)), 'nodes': int(meta['nodeCount']),
    'nodesInView': int(inview.sum()), 'nodesInViewHiddenFromCell': int((inview & ~visc).sum()),
    'splatsInView': int(inview[node].sum()), 'splatsInViewHiddenFromCell': int((inview[node] & ~visc[node]).sum()),
    'cells': len(meta['cells']), 'cellHiddenSharePct': {'min': float(vals.min()), 'median': float(np.median(vals)), 'max': float(vals.max())},
    'levelHistogram': {str(k): int((lv == k).sum()) for k in range(-1, L)},
    'levelHistogramWithOcclusion': {str(k): int((lvo == k).sum()) for k in range(-1, L)},
}
json.dump(stats, open(os.path.join(REPO, 'bench', 'results', 'paper', 'results', f'points-{scene}-L{level}.json'), 'w'), indent=1)
print(json.dumps(stats, indent=1))

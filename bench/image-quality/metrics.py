"""Image quality of every captured streamed frame against its own family's
full-detail reference at the same path time (paper 07).

    python bench/image-quality/metrics.py [width]      (default 960)

Reads   bench/results/image-quality/<W>/*.json  (written by run-all.mjs)
        rendering/probe/webgpu/out/<capture png>
Writes  papers/07-shls-own-stack/results/image-quality-<W>.csv   one row per frame
        papers/07-shls-own-stack/results/image-quality-<W>.env.json

PSNR and SSIM on 8-bit RGB (data range 255; SSIM from scikit-image, Gaussian
window, channel axis 2). LPIPS with the AlexNet backbone (lpips 0.1.4), inputs
scaled to [-1, 1]. A reference frame is used only if it is provably at full
detail: an engine reference must score 0 on its own no-cover error at that
frame; the SHLS reference refuses itself if the renderer ran out of room.
"""
import csv, glob, json, os, platform, sys
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity, peak_signal_noise_ratio
import torch, lpips, skimage

REPO = os.getcwd()
W = sys.argv[1] if len(sys.argv) > 1 else '960'
RES = os.path.join(REPO, 'bench', 'results', 'image-quality', W)
OUT = os.path.join(REPO, 'bench', 'probe', 'out')
DEST = os.path.join(REPO, 'bench', 'results', 'paper', 'results')
FAMILY = {'shls': 'ref-shls', 'shls-occsel': 'ref-shls', 'pc2214': 'ref-pc2214', 'pc2226dist': 'ref-pc2226', 'pc2226err': 'ref-pc2226', 'pc2233': 'ref-pc2233'}

records = [json.load(open(p, encoding='utf-8')) for p in sorted(glob.glob(os.path.join(RES, '*.json'))) if not p.endswith('.FAILED.json')]
refs = {}
for r in records:
    if not r['contender'].startswith('ref-'):
        continue
    for c in r['harness']['result']['captures']:
        ok = c.get('errRaw', 0) == 0  # SHLS reference carries no errRaw; it refuses itself if truncated
        refs[(r['scene'], r['path'], r['contender'], round(c['t'], 2))] = (c['png'], ok)

net = lpips.LPIPS(net='alex', verbose=False).eval()
def load(png):
    return np.asarray(Image.open(os.path.join(OUT, png)).convert('RGB'))
def to_t(a):
    return torch.from_numpy(a).permute(2, 0, 1)[None].float() / 127.5 - 1

rows, skipped = [], []
for r in records:
    c_id = r['contender']
    if c_id.startswith('ref-'):
        continue
    res = r['harness']['result']
    for c in res['captures']:
        key = (r['scene'], r['path'], FAMILY[c_id], round(c['t'], 2))
        if key not in refs:
            skipped.append({'run': r['key'], 'rep': r['rep'], 't': c['t'], 'why': 'no reference run'}); continue
        ref_png, ref_ok = refs[key]
        if not ref_ok:
            skipped.append({'run': r['key'], 'rep': r['rep'], 't': c['t'], 'why': 'reference not at full detail'}); continue
        a, b = load(c['png']), load(ref_png)
        with torch.no_grad():
            lp = float(net(to_t(a), to_t(b)).item())
        rows.append({
            'scene': r['scene'], 'path': r['path'], 'contender': c_id, 'rep': r['rep'], 't': c['t'],
            'psnr': round(float(peak_signal_noise_ratio(b, a, data_range=255)), 3),
            'ssim': round(float(structural_similarity(b, a, channel_axis=2, data_range=255, gaussian_weights=True, sigma=1.5, use_sample_covariance=False)), 4),
            'lpips': round(lp, 4),
            'score_err': round(c.get('err', c.get('errRaw', float('nan'))), 4),
            'frame': c['png'], 'reference': ref_png,
        })

os.makedirs(DEST, exist_ok=True)
csv_path = os.path.join(DEST, f'image-quality-{W}.csv')
with open(csv_path, 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ['empty'])
    w.writeheader(); w.writerows(rows)
env = {
    'width': int(W), 'frames_scored': len(rows), 'skipped': skipped,
    'runs': [{'key': r['key'], 'rep': r['rep'], 'wallS': r['wallS'], 'engineVersion': r['harness']['result'].get('engineVersion'),
              'errSeconds': r['harness']['result'].get('errSeconds') or (r['harness']['result'].get('shlsScoreNoCover') or {}).get('errSeconds'),
              'env': r['env']} for r in records],
    'python': platform.python_version(), 'torch': torch.__version__, 'lpips': getattr(lpips, '__version__', '0.1.4'),
    'skimage': skimage.__version__, 'platform': platform.platform(),
}
json.dump(env, open(os.path.join(DEST, f'image-quality-{W}.env.json'), 'w', encoding='utf-8'), indent=1)
print(f'{len(rows)} frames scored, {len(skipped)} skipped -> {csv_path}')

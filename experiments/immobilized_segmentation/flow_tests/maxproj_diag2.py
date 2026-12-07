"""Is the motion fully corrected? Per run of a flow project: max projections (over z) of
  raw mean    - the raw volumes averaged over the run (every 5th volume): the motion the model has to correct
  corrected   - ref_mean.npy: every volume warped into the run's reference with the flow, averaged (pipeline)
  middle      - the raw volumes averaged over 20 volumes around the run middle (little motion; noisier)
  blur map    - per 32 px block with signal: neuron-scale structure (difference of Gaussians, sigma 1 - 3, std over
                the block, relative to the block's signal above background) of corrected / of middle. < 1: blurred,
                motion not corrected there (all three projections smoothed alike).
Writes maxproj/<project>.png and appends maxproj/blur_summary.csv (per run: median and 10th percentile of the map,
and of raw mean / middle).   python -I maxproj_diag.py PROJECT [STEP_RAW]"""
import sys, os, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import ndimage
warnings.simplefilter('ignore')
sys.path.insert(0, str(Path(__file__).parent))
from blend_test import red_of
P = Path(sys.argv[1]); STEP = int(sys.argv[2]) if len(sys.argv) > 2 else 5
OUT = Path(__file__).parent / 'maxproj'
R = P / '1-segmentation/reference_segmentation'; s = np.load(R / 'segments.npz')
red = red_of(P); K = len(s['bounds'])
B = 16


def dog(m):
    return ndimage.gaussian_filter(m, 1) - ndimage.gaussian_filter(m, 3)


def block_score(m, bg, mask):
    d = dog(m); out = np.full((m.shape[0] // B, m.shape[1] // B), np.nan)
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            if mask[i, j]:
                sl = (slice(i * B, (i + 1) * B), slice(j * B, (j + 1) * B))
                out[i, j] = d[sl].std() / max(m[sl].mean() - bg, 1e-6)
    return out


rows = []
panels = []
for k in range(K):
    a, b = int(s['bounds'][k][2]), int(s['bounds'][k][3]); mid = (a + b) // 2
    corr = np.load(R / f'segment_{k:02d}/ref_mean.npy').max(0).astype(np.float64)
    raw = np.mean([np.asarray(red[t]).astype(np.float32) for t in range(a, b, STEP)], 0).max(0).astype(np.float64)
    midm = np.mean([np.asarray(red[t]).astype(np.float32) for t in range(mid - 10, mid + 10)], 0).max(0).astype(np.float64)
    bg = float(np.percentile(midm, 20))
    hi = ndimage.uniform_filter(midm, B)[B // 2::B, B // 2::B] > bg + 0.06 * (np.percentile(midm, 99.5) - bg)
    sc, sr, sm = block_score(corr, bg, hi), block_score(raw, bg, hi), block_score(midm, bg, hi)
    ratio, ratio_raw = sc / sm, sr / sm
    rows.append(dict(project=P.name[11:45], tag=os.environ.get('TAG', ''), run=k, start=a, end=b, n_blocks=int(hi.sum()),
                     corrected_med=np.nanmedian(ratio), corrected_p10=np.nanpercentile(ratio, 10),
                     raw_med=np.nanmedian(ratio_raw), raw_p10=np.nanpercentile(ratio_raw, 10)))
    panels.append((k, a, b, raw, corr, midm, ratio))
    print(rows[-1], flush=True)
# crop to the worm
allm = np.max([p[5] for p in panels], 0)
ys, xs = np.nonzero(ndimage.uniform_filter(allm, 9) > np.percentile(allm, 20) + 0.08 * (np.percentile(allm, 99.5) - np.percentile(allm, 20)))
y0, y1 = max(0, ys.min() - 15), min(allm.shape[0], ys.max() + 15); x0, x1 = max(0, xs.min() - 15), min(allm.shape[1], xs.max() + 15)
h = 5.0; fig, axes = plt.subplots(K, 4, figsize=(4 * h * (x1 - x0) / (y1 - y0) + 2, K * (h + 0.4)), squeeze=False)
for r, (k, a, b, raw, corr, midm, ratio) in enumerate(panels):
    for c, (img, title) in enumerate(((raw, 'raw mean'), (corr, 'corrected mean'), (midm, '20 vols, middle'))):
        lo, hi_ = np.percentile(img, 1), np.percentile(img, 99.7)
        axes[r, c].imshow(img[y0:y1, x0:x1], cmap='gray', vmin=lo, vmax=hi_)
        axes[r, c].set_title(f'run {k} ({a}-{b}) {title}', fontsize=10)
    im = axes[r, 3].imshow(np.kron(ratio, np.ones((B, B)))[y0:y1, x0:x1], cmap='RdYlGn', vmin=0.4, vmax=1.1)
    axes[r, 3].set_title(f'blur map: median {np.nanmedian(ratio):.2f}, p10 {np.nanpercentile(ratio, 10):.2f}', fontsize=10)
    for ax in axes[r]: ax.set_xticks([]); ax.set_yticks([])
fig.colorbar(im, ax=axes[:, 3], shrink=0.3)
fig.suptitle(P.name, fontsize=10)
plt.savefig(OUT / f"{os.environ.get('TAG', '')}{P.name[:60]}.png", dpi=55, bbox_inches='tight')
f = OUT / os.environ.get('SUMMARY', 'blur_summary.csv')
pd.DataFrame(rows).to_csv(f, mode='a', header=not f.exists(), index=False)

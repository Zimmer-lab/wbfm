"""Is the corrected reference as sharp as a single volume? Per run of a flow project, per block of 16 x 16 px (all
planes): neuron-scale structure = std of the per-plane difference of Gaussians (sigma 1 - 3), noise-corrected, relative
to the block's signal above background:
    single volumes: the anchor volume of the run (reference frame) and its 2 neighbours on each side (little motion),
        each: sqrt(max(var_DoG - noise_var, 0)); noise_var from a model var(DoG noise) = a + b * mean intensity of
        the block, fitted (median per intensity bin) on half the DoG variance of differences of consecutive volumes;
    corrected: ref_mean.npy (300-volume mean: its noise is negligible, also subtracted with the model / n volumes);
    middle: the plain mean of the 20 middle volumes (as maxproj_check), noise-corrected with / 20.
ratio = corrected / single (median over the 5 single volumes): 1 = as sharp as one volume.
    python -I sharp_single.py PROJECT [RUNS] [REF_FILE (default ref_mean.npy)]
Appends sharp_single.csv; saves sharp_single/<tag><project>_<run>.npz (block maps) and a png per project."""
import sys, os, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage
warnings.simplefilter('ignore')
sys.path.insert(0, str(Path(__file__).parent))
from blend_test import red_of
B = 16
P = Path(sys.argv[1]); R = P / '1-segmentation/reference_segmentation'
s = np.load(R / 'segments.npz')
runs = [int(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 and sys.argv[2] else range(len(s['bounds']))
REF = sys.argv[3] if len(sys.argv) > 3 else 'ref_mean.npy'
TAG = os.environ.get('TAG', '')
OUT = Path(__file__).parent / 'sharp_single'; OUT.mkdir(exist_ok=True)
red = red_of(P)


def dog3(v):
    v = v.astype(np.float32)
    return np.stack([ndimage.gaussian_filter(p, 1) - ndimage.gaussian_filter(p, 3) for p in v])


def block_stats(x):
    """per block: (sum over planes and pixels) mean, var -> arrays (ny/B, nx/B)"""
    nz, ny, nx = x.shape
    xb = x[:, :ny // B * B, :nx // B * B].reshape(nz, ny // B, B, nx // B, B)
    return xb.mean(axis=(0, 2, 4)), xb.var(axis=(0, 2, 4))


rows = []
for k in runs:
    a, b = int(s['bounds'][k][2]), int(s['bounds'][k][3])
    t_anchor = a + (b - a - 1) // 2
    ref = np.load(R / f'segment_{k:02d}' / REF).astype(np.float32)
    vols = {t: np.asarray(red[t]).astype(np.float32) for t in range(t_anchor - 10, t_anchor + 11)}
    # noise model from consecutive differences
    I, Vn = [], []
    for t in range(t_anchor - 10, t_anchor + 10):
        m, _ = block_stats((vols[t] + vols[t + 1]) / 2)
        _, v = block_stats(dog3(vols[t + 1] - vols[t]))
        I.append(m.ravel()); Vn.append(v.ravel() / 2)
    I, Vn = np.concatenate(I), np.concatenate(Vn)
    bins = np.quantile(I, np.linspace(0, 1, 21))
    ib = np.clip(np.digitize(I, bins) - 1, 0, 19)
    xb = np.array([np.median(I[ib == j]) for j in range(20)]); yb = np.array([np.median(Vn[ib == j]) for j in range(20)])
    coef = np.polyfit(xb, yb, 1)
    noise = lambda mean: np.maximum(np.polyval(coef, mean), 0)
    mid = np.mean([vols[t] for t in range(t_anchor - 10, t_anchor + 10)], 0)
    mmid, _ = block_stats(mid)
    bg = float(np.percentile(mmid, 20))
    has = mmid > bg + 0.06 * (np.percentile(mmid, 99.5) - bg)

    def sharp(img, n_avg):
        m, _ = block_stats(img); _, v = block_stats(dog3(img))
        return np.sqrt(np.maximum(v - noise(m) / n_avg, 0)) / np.maximum(m - bg, 1e-6)
    singles = np.stack([sharp(vols[t], 1) for t in range(t_anchor - 2, t_anchor + 3)])
    s_single = np.median(singles, 0)
    s_corr = sharp(ref, b - a)
    s_mid = sharp(mid, 20)
    ratio = np.where(has, s_corr / s_single, np.nan); ratio_mid = np.where(has, s_mid / s_single, np.nan)
    # single volumes against each other: how much the measure varies at no blur
    spread = np.where(has, np.nanstd(singles / s_single, 0), np.nan)
    # floor: a held-out single volume (anchor + 3, + 4) against the same median: what an image as sharp as one volume
    # scores (noise of the measure)
    held = [np.where(has, sharp(vols[t], 1) / s_single, np.nan) for t in (t_anchor + 3, t_anchor + 4, t_anchor - 3)]
    floor_med = float(np.median([np.nanmedian(h) for h in held])); floor_p10 = float(np.median([np.nanpercentile(h, 10) for h in held]))
    r = dict(tag=TAG, project=P.name[11:45], run=k, start=a, end=b, anchor=t_anchor, n_blocks=int(has.sum()),
             corr_med=round(float(np.nanmedian(ratio)), 3), corr_p10=round(float(np.nanpercentile(ratio, 10)), 3),
             mid_med=round(float(np.nanmedian(ratio_mid)), 3), mid_p10=round(float(np.nanpercentile(ratio_mid, 10)), 3),
             single_spread=round(float(np.nanmedian(spread)), 3), floor_med=round(floor_med, 3),
             floor_p10=round(floor_p10, 3))
    rows.append(r); print(r, flush=True)
    np.savez_compressed(OUT / f'{TAG}{P.name[:40]}_{k}.npz', ratio=ratio, ratio_mid=ratio_mid, s_single=s_single,
                        s_corr=s_corr, single_mip=vols[t_anchor].max(0), corr_mip=ref.max(0), mid_mip=mid.max(0))
f = Path(__file__).parent / 'sharp_single.csv'
pd.DataFrame(rows).to_csv(f, mode='a', header=not f.exists(), index=False)

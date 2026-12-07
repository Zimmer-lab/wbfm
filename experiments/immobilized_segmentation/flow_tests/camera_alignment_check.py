"""Residual red / green camera alignment in the preprocessed videos (after the main pipeline's camera alignment):

    python -I camera_alignment_check.py PROJECT [PROJECT ...]   -> camera_alignment.csv (appended), per-tile csv

Per project: the mean of 60 volumes around the middle of the recording, red and green. Shift of green relative to red
(sub-pixel phase correlation, skimage, upsample 20): global 3D (z, y, x); per xy tile (128 px, step 64) of the max
projection over the planes, with the tile's green / red structure (DoG) correlation after the shift. Only tiles where
green and red match (r >= 0.5 after the shift) are used: background tiles give random shifts of tens of px. A robust
affine fit of the tile shifts (shift = a + B @ (y, x), tiles > 3 MAD off the fit dropped, twice) separates translation
from rotation / scale; spread = p90 - p10 of the fitted shift over the used tiles. Positive shift: green must be moved by +shift to match red
(skimage convention: phase_cross_correlation(red, green))."""
import sys, os
from pathlib import Path
import numpy as np, pandas as pd, yaml
from scipy import ndimage
from skimage.registration import phase_cross_correlation

sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow2')
from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore  # noqa: E402

OUT = Path(__file__).parent / 'camera_alignment'


def dog(im):
    im = im.astype(np.float32)
    return ndimage.gaussian_filter(im, 1) - ndimage.gaussian_filter(im, 4)


def videos(P):
    c = yaml.safe_load(open(P / 'dat/preprocessing_config.yaml'))
    return c['preprocessed_red_fname'], c['preprocessed_green_fname']


def check(P):
    fr, fg = videos(P)
    assert fr != fg, 'single channel'
    R, G = zarr_reader_folder_or_zipstore(fr), zarr_reader_folder_or_zipstore(fg)
    T = R.shape[0]
    ts = range(T // 2 - 30, T // 2 + 30)
    r = np.mean([np.asarray(R[t], dtype=np.float32) for t in ts], 0)
    g = np.mean([np.asarray(G[t], dtype=np.float32) for t in ts], 0)
    sh3, err3, _ = phase_cross_correlation(r, g, upsample_factor=20, normalization=None)
    rm, gm = dog(r.max(0)), dog(g.max(0))
    rows = []
    ny, nx = rm.shape
    for y0 in range(0, ny - 127, 64):
        for x0 in range(0, nx - 127, 64):
            a, b = rm[y0:y0 + 128, x0:x0 + 128], gm[y0:y0 + 128, x0:x0 + 128]
            if a.std() == 0 or b.std() == 0:
                continue
            s, _, _ = phase_cross_correlation(a, b, upsample_factor=20, normalization=None)
            bs = ndimage.shift(b, s, order=1)
            rows.append(dict(y=y0 + 64, x=x0 + 64, dy=s[0], dx=s[1], structure=a.std(),
                             r0=np.corrcoef(a.ravel(), b.ravel())[0, 1], r_shifted=np.corrcoef(a.ravel(), bs.ravel())[0, 1]))
    t_all = pd.DataFrame(rows)
    t = t_all[t_all.r_shifted >= 0.5]
    for _ in range(2):
        X = np.c_[np.ones(len(t)), t.y.values - ny / 2, t.x.values - nx / 2]
        coef_y = np.linalg.lstsq(X, t.dy.values, rcond=None)[0]
        coef_x = np.linalg.lstsq(X, t.dx.values, rcond=None)[0]
        e = np.hypot(t.dy.values - X @ coef_y, t.dx.values - X @ coef_x)
        t = t[e <= 3 * max(np.median(e), 0.05) + 1e-9]
    X = np.c_[np.ones(len(t)), t.y.values - ny / 2, t.x.values - nx / 2]
    coef_y = np.linalg.lstsq(X, t.dy.values, rcond=None)[0]
    coef_x = np.linalg.lstsq(X, t.dx.values, rcond=None)[0]
    fit_mag = np.hypot(X @ coef_y, X @ coef_x)
    resid = np.hypot(t.dy.values - X @ coef_y, t.dx.values - X @ coef_x)
    # rotation (rad) ~ (d dx/dy - d dy/dx) / 2; scale ~ (d dy/dy + d dx/dx) / 2 (per px of distance from the centre)
    res = dict(project=P.name, shape=str(r.shape), global_dz=sh3[0], global_dy=sh3[1], global_dx=sh3[2],
               tiles=len(t), tile_dy_median=t.dy.median(), tile_dx_median=t.dx.median(),
               tile_dy_mad=(t.dy - t.dy.median()).abs().median(), tile_dx_mad=(t.dx - t.dx.median()).abs().median(),
               affine_dy0=coef_y[0], affine_dx0=coef_x[0],
               rotation_deg=np.degrees((coef_x[1] - coef_y[2]) / 2), scale_pct=100 * (coef_y[1] + coef_x[2]) / 2,
               fitted_shift_p10=np.percentile(fit_mag, 10), fitted_shift_p90=np.percentile(fit_mag, 90),
               fitted_shift_max=fit_mag.max(), fit_resid_median=np.median(resid), tiles_total=len(t_all),
               r_tiles_unshifted=t.r0.median(), r_tiles_shifted=t.r_shifted.median())
    OUT.mkdir(exist_ok=True)
    t_all.assign(used=t_all.index.isin(t.index)).to_csv(OUT / f'{P.name}_tiles.csv', index=False)
    return res


if __name__ == '__main__':
    out = []
    for p in sys.argv[1:]:
        res = check(Path(p))
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)
        out.append(res)
    f = OUT / 'camera_alignment.csv'
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(out).to_csv(f, mode='a', header=not f.exists(), index=False)

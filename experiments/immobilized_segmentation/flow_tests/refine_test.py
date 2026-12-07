"""Does a per-mask search (as in the tile pipeline: +-R px of a 64 px DoG patch vs the reference MIP, prediction =
previous + change of the flow) help on top of the flow?  python refine_test.py PROJECT_DIR MIPS_NPY"""
import sys, numpy as np, yaml
from pathlib import Path
from scipy import ndimage
from skimage.measure import regionprops
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow')
import wbfm.utils.segmentation.util.utils_reference_segmentation as R
from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore
proj = Path(sys.argv[1]); rs = proj / '1-segmentation/reference_segmentation'
mips = np.load(sys.argv[2]).astype(np.float32)
ms = np.load(rs / 'mask_shifts.npz'); masks = np.load(rs / 'masks_ref.npy'); ref = np.load(rs / 'ref_mean.npy')
cents = ms['centroids']; mws = ms['window_shifts']; window = int(ms['window']); n_t = ms['shifts'].shape[0]
starts = np.arange(0, n_t, window)
variants = {'flow (as run)': ms['shifts']}
for Rad in ((2, 4) if len(sys.argv) < 4 else ()):
    w, q = R.mask_shifts_per_window(mips, starts, window, ref.max(0), cents, mws, cents, np.ones(len(cents), bool), search_radius=Rad)
    wc = starts + (window - 1) / 2; tt = np.arange(n_t)
    variants[f'flow + search {Rad}'] = np.stack([np.stack([np.interp(tt, wc, w[:, m, c]) for c in range(2)], -1) for m in range(len(cents))], 1)
pc = yaml.safe_load(open(proj / 'dat/preprocessing_config.yaml')); vf = pc['preprocessed_red_fname']; V = zarr_reader_folder_or_zipstore(vf if vf.startswith('/') else str(proj / vf))
times = np.linspace(5, n_t - 5, 16).round().astype(int)
props = regionprops(masks); st = np.ones((1, 5, 5), bool); M = 20
def ratios(vol, sh, sz):
    bg = np.percentile(vol, 5); volp = np.pad(vol, ((6, 6), (M, M), (M, M)), constant_values=bg); out = []
    for m, p in enumerate(props):
        cc = p.coords + np.array([int(round(sz[m])) + 6, int(round(sh[m, 0])) + M, int(round(sh[m, 1])) + M])
        ok = np.all((cc >= 0) & (cc < volp.shape), axis=1)
        if ok.mean() < 0.7: out.append(np.nan); continue
        cc = cc[ok]; lo = np.maximum(cc.min(0) - 4, 0); hi = np.minimum(cc.max(0) + 5, volp.shape)
        box = volp[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]; mk = np.zeros(box.shape, bool); mk[tuple((cc - lo).T)] = True
        ring = ndimage.binary_dilation(mk, st) & ~mk; out.append((box[mk].mean() - bg) / (box[ring].mean() - bg))
    return np.array(out)
res = {k: [] for k in variants}
for t in times:
    vol = np.asarray(V[t]).astype(np.float32)
    for k, sh in variants.items():
        res[k].append(ratios(vol, sh[t], ms['shifts_z'][t]))
q = np.digitize(times, [n_t / 4, n_t / 2, 3 * n_t / 4])
print(proj.name[:40], 'per quarter: median ratio / fraction >= 1.2')
for k, r in res.items():
    r = np.array(r)
    print(f'  {k:18s}', ' | '.join(f'{np.nanmedian(r[q == i]):.2f}/{np.nanmean(r[q == i] >= 1.2):.2f}' for i in range(4)), flush=True)

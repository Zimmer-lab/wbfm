"""Integer vs fractional mask placement, one run (its 300 volumes, its own masks, its saved per-mask shifts; no
overlap resolution, no blending). Sums of the raw volume in each shared mask shape (masks_ref_shared.npy) moved by
  round : the rounded (dz, dy, dx) as in the pipeline (_moved_voxels)
  frac  : the continuous (dz, dy, dx), trilinear interpolation of the raw volume at the moved voxel coordinates
  fracxy: continuous dy, dx, rounded dz
  fixed : the run-median shift, rounded (no tracking: a control)
  dil   : frac, mask dilated by 1 px in the plane;  ero: frac, mask eroded by 1 px in the plane
  own   : round with the run's own masks_ref.npy shapes instead of the shared ones
Then big_steps (3-volume medians, |log| > 0.05) and event rate (5-volume medians, as events.py) per variant over the
masks ok in >= 95% of the run's volumes.
    python -I frac_test.py PROJECT RUN [N_VOLUMES]  -> jumps/frac/<name>_run<RUN>.npz, appends frac_test.csv"""
import sys, os, yaml, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage
warnings.simplefilter('ignore')
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow2_snap_final1')
from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore
OUT = Path(__file__).parent / 'frac'; OUT.mkdir(exist_ok=True)

def video_of(P):
    f = yaml.safe_load(open(P / 'dat/preprocessing_config.yaml'))['preprocessed_red_fname']
    if not os.path.exists(f):
        c = yaml.safe_load(open(P / 'project_config.yaml'))['subfolder_configs']['preprocessing'].strip()
        f = str(Path(c).parent / Path(f).name)
    return f

def coords_of(masks, labels):
    obj = ndimage.find_objects(masks)
    out = []
    for lab in labels:
        sl = obj[lab - 1]
        c = np.argwhere(masks[sl] == lab) + np.array([s.start for s in sl])
        out.append(c)
    return out

def planar(masks, labels, op):
    fp = np.zeros((3, 3, 3), bool); fp[1] = True
    out = []
    for lab in labels:
        m = masks == lab
        m2 = ndimage.binary_dilation(m, fp) if op == 'dil' else ndimage.binary_erosion(m, fp)
        if op == 'dil':
            m2 &= (masks == 0) | m
        out.append(np.argwhere(m2))
    return out

def steps(F, k=3):
    pre = F.rolling(k, min_periods=k).median(); post = F[::-1].rolling(k, min_periods=k).median()[::-1].shift(-1)
    return np.abs(np.log(post / pre))

def events(F):
    pre = F.rolling(5, min_periods=4).median(); post = F[::-1].rolling(5, min_periods=4).median()[::-1].shift(-1)
    a = np.nan_to_num(np.abs(np.log(post / pre)).values)
    lm = a == pd.DataFrame(a).rolling(11, center=True, min_periods=1).max().values
    return 1000 * ((a > .05) & lm).sum() / np.isfinite(np.log(post / pre).values).sum()

def main():
    P = Path(sys.argv[1]); k = int(sys.argv[2]); nmax = int(sys.argv[3]) if len(sys.argv) > 3 else 10 ** 6
    sd = P / f'1-segmentation/reference_segmentation/segment_{k:02d}'
    ms = np.load(sd / 'mask_shifts.npz'); t0 = int(np.load(sd / 'motion.npz')['start'])
    shared = np.load(sd / 'masks_ref_shared.npy'); own = np.load(sd / 'masks_ref.npy')
    labels = [int(l) for l in ms['labels']]
    ok = (ms['ok'] | ms['overlap'])
    sh = ms['shifts'].astype(np.float64); sz = ms['shifts_z'].astype(np.float64)
    n_t = min(sh.shape[0], nmax)
    sel = [m for m, l in enumerate(labels) if ok[:n_t, m].mean() >= .95 and (shared == l).any() and (own == l).any()]
    labs = [labels[m] for m in sel]
    C = {'shared': coords_of(shared, labs), 'own': coords_of(own, labs), 'dil': planar(shared, labs, 'dil'),
         'ero': planar(shared, labs, 'ero')}
    def cat(cl):
        ids = np.concatenate([np.full(len(c), i) for i, c in enumerate(cl)]); return np.concatenate(cl).astype(np.float64), ids
    CC = {kk: cat(v) for kk, v in C.items()}
    video = zarr_reader_folder_or_zipstore(video_of(P))
    shape = video.shape[1:]
    med = np.round(np.nanmedian(sh[:n_t, sel], 0))
    variants = os.environ.get('VARIANTS', 'round,frac,fracxy,fixed,dil,ero,own').split(',')
    sm = pd.DataFrame(sh.reshape(len(sh), -1)).rolling(5, center=True, min_periods=1).median().values.reshape(sh.shape)
    S = {v: np.full((n_t, len(sel)), np.nan) for v in variants}
    for i in range(n_t):
        vol = np.asarray(video[t0 + i]).astype(np.float32)
        s3 = np.stack([sz[i, sel], sh[i, sel, 0], sh[i, sel, 1]], 1)   # (n, 3) z, y, x
        for v in variants:
            pts, ids = CC['own' if v in ('own', 'ownfrac') else 'dil' if v == 'dil' else 'ero' if v == 'ero' else 'shared']
            if v in ('round', 'own'):
                off = np.round(s3)
            elif v == 'fracxy':
                off = s3.copy(); off[:, 0] = np.round(off[:, 0])
            elif v == 'fixed':
                off = np.c_[np.zeros(len(sel)), med]
            elif v == 'fracsmooth':
                off = np.c_[sz[i, sel], sm[i, sel]]
            else:
                off = s3
            q = pts + off[ids]
            if v in ('round', 'own', 'fixed'):
                qi = q.astype(int)
                inside = ((qi >= 0) & (qi < np.array(shape))).all(1)
                val = np.zeros(len(qi)); val[inside] = vol[qi[inside, 0], qi[inside, 1], qi[inside, 2]]
            else:
                val = ndimage.map_coordinates(vol, q.T, order=1, mode='nearest')
            S[v][i] = np.bincount(ids, weights=val, minlength=len(sel))
        okm = ok[i, sel]
        for v in variants:
            S[v][i, ~okm] = np.nan
    np.savez(OUT / f'{P.name}_run{k:02d}{os.environ.get("FRAC_SUFFIX", "")}.npz', labels=np.array(labs), t0=t0, **S)
    row = dict(rec=P.name[11:45], run=k, n_masks=len(sel), n_t=n_t)
    for v in variants:
        F = pd.DataFrame(S[v]); St = steps(F)
        row[f'big_{v}'] = round(100 * float((St > .05).sum().sum() / St.notna().sum().sum()), 3)
        row[f'ev_{v}'] = round(events(F), 2)
        row[f'sig_{v}'] = round(float((np.log(F).diff().abs().median() * 1.4826 / np.sqrt(2)).median()), 4)
    print(row, flush=True)
    f = Path(__file__).parent / os.environ.get('FRAC_CSV', 'frac_test.csv')
    pd.DataFrame([row]).to_csv(f, mode='a', header=not f.exists(), index=False)

if __name__ == '__main__':
    main()

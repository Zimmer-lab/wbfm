"""Residual z motion per mask: per volume of one run, the summed raw intensity over the mask's xy footprint (union of
its planes; moved by the continuous xy shift, bilinear) in each plane z0-4..z0+4 (z0 = the mask's middle plane
+ its rounded z shift). The z centroid of the offset-subtracted profile vs its run median = residual z motion; also
the mask's own planes' sum (= frac xy trace).
    python -I z_test.py PROJECT RUN  -> jumps/frac/<name>_run<RUN>_z.npz"""
import sys, warnings
from pathlib import Path
import numpy as np
from scipy import ndimage
warnings.simplefilter('ignore')
sys.path.insert(0, str(Path(__file__).parent))
from frac_test import video_of, coords_of, zarr_reader_folder_or_zipstore
OUT = Path(__file__).parent / 'frac'

def main():
    P = Path(sys.argv[1]); k = int(sys.argv[2])
    sd = P / f'1-segmentation/reference_segmentation/segment_{k:02d}'
    ms = np.load(sd / 'mask_shifts.npz'); t0 = int(np.load(sd / 'motion.npz')['start'])
    shared = np.load(sd / 'masks_ref_shared.npy')
    labels = [int(l) for l in ms['labels']]
    ok = (ms['ok'] | ms['overlap']); sh = ms['shifts'].astype(np.float64); sz = ms['shifts_z']
    n_t = sh.shape[0]
    sel = [m for m, l in enumerate(labels) if ok[:, m].mean() >= .95 and (shared == l).any()]
    labs = [labels[m] for m in sel]
    cl = coords_of(shared, labs)
    feet = [np.unique(c[:, 1:], axis=0).astype(np.float64) for c in cl]
    z0 = [int(round(np.median(c[:, 0]))) for c in cl]
    nz = shared.shape[0]
    video = zarr_reader_folder_or_zipstore(video_of(P))
    prof = np.full((n_t, len(sel), 9), np.nan)
    for i in range(n_t):
        vol = np.asarray(video[t0 + i]).astype(np.float32)
        for j, m in enumerate(sel):
            if not ok[i, m]:
                continue
            q = feet[j] + sh[i, m]
            zc = z0[j] + int(round(sz[i, m]))
            for o in range(-4, 5):
                z = zc + o
                if 0 <= z < nz:
                    prof[i, j, o + 4] = ndimage.map_coordinates(vol[z], q.T, order=1, mode='nearest').sum()
    np.savez(OUT / f'{P.name}_run{k:02d}_z.npz', labels=np.array(labs), prof=prof, n_feet=np.array([len(f) for f in feet]), t0=t0)
    print('done', P.name, k, flush=True)

if __name__ == '__main__':
    main()

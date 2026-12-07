"""Rebuild a run's motion-corrected reference offline from its saved motion (flow.npz fields, every 4th pixel,
upsampled; motion.npz z shifts, offsets, tile quality), with variants, to see which part of the model limits the
sharpness:  A  as saved (z field from the tile z shifts)   Z0  no z field   MIP  the MIP flow for every plane (no slabs)
Saves segment_XX/ref_<variant>.npy.   python -I rebuild_ref.py PROJECT RUN VARIANTS"""
import sys, warnings
from pathlib import Path
import numpy as np
from scipy import ndimage
warnings.simplefilter('ignore')
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow2')
sys.path.insert(1, str(Path(__file__).parent))
from blend_test import red_of
import yaml, os
import wbfm.utils.segmentation.util.utils_reference_segmentation_flow as F
from wbfm.utils.segmentation.util.utils_reference_segmentation import TileGrid, fill_tile_shifts
def main():
    P = Path(sys.argv[1]); k = int(sys.argv[2]); V = sys.argv[3].split(',')
    d = P / '1-segmentation/reference_segmentation' / f'segment_{k:02d}'
    m = np.load(d / 'motion.npz'); fl = np.load(d / 'flow.npz')
    f = yaml.safe_load(open(P / 'dat/preprocessing_config.yaml'))['preprocessed_red_fname']
    if not os.path.exists(f):
        c = yaml.safe_load(open(P / 'project_config.yaml'))['subfolder_configs']['preprocessing'].strip()
        f = str(Path(c).parent / Path(f).name)
    red = red_of(P); nz, ny, nx = red.shape[1:]
    start, end = int(m['start']), int(m['end'])
    grid = TileGrid((nz, ny, nx), size=128, stride=64)
    assert np.allclose(grid.centers, m['centers'])
    _, q_full = fill_tile_shifts(m['shifts'], m['quality'], m['centers'], m['active'])
    use = q_full >= 0.7
    step = int(fl['step']); window = int(fl['window']); starts = fl['window_starts']
    slabs = [tuple(s) for s in fl['slabs']]


    def up(a):   # (..., y/4, x/4) -> (..., y, x)
        sh = a.shape
        a = a.reshape(-1, sh[-2], sh[-1]).astype(np.float32)
        out = np.stack([ndimage.zoom(x, step, order=1)[:ny, :nx] for x in a]).astype(np.float16)
        return out.reshape(sh[:-2] + (ny, nx))


    for v in V:
        use_v = use
        if v in ('A', 'Z0'):
            flows, sl = up(fl['slab_flows']), slabs
        elif v == 'MIP':
            flows, sl = up(fl['window_flows']), None
        if v.startswith('Zn'):
            flows, sl = up(fl['slab_flows']), slabs
        use_v = use
        if v.startswith('ZnC'):
            # calm tile-volumes only: speed (tile shift change to the previous / next volume) <= threshold px
            thr = float(v[3:])
            sh = np.nan_to_num(m['shifts'].astype(np.float32))
            sp = np.linalg.norm(np.diff(sh, axis=0), axis=2)
            speed = np.maximum(np.vstack([sp[:1], sp]), np.vstack([sp, sp[-1:]]))
            use_v = use & (speed <= thr)
            print(v, 'tile-volumes kept %.3f of %.3f' % (use_v.mean(), use.mean()), flush=True)
        z = m['z_shifts'] if v != 'Z0' else None
        mean, wmax, wacc, unc = F.build_registered_reference_flow(str(f), start, end, flows, starts, window,
                                                                  m['global_offsets'], grid, use_v, z_tile_shifts=z,
                                                                  n_workers=6, chunk=50, slabs=sl,
                                                                  z_interp='nearest' if v.startswith('Zn') else 'linear')
        mean = np.nan_to_num(mean, nan=float(np.nanmedian(mean)))
        np.save(d / f'ref_{v}.npy', mean.astype(np.float32)); print(v, 'saved', flush=True)
        del flows


if __name__ == '__main__':
    main()

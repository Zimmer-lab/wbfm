"""Single-volume sharpness of a run's reference against the calmest volumes (5-volume stretch with the smallest
per-volume field steps) warped into the reference frame with their saved fields (slab fields, jump offsets), vs the
anchor's volumes (also warped).   PYTHONPATH=flow2 python sharp_calm.py PROJECT RUNS"""
import sys, warnings, os, yaml
from pathlib import Path
import numpy as np
from scipy import ndimage
warnings.simplefilter('ignore')


def main():
    import wbfm.utils.segmentation.util.utils_reference_segmentation_flow as F
    from wbfm.utils.segmentation.util.reference_segmentation_diagnostics import single_volume_sharpness
    from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore
    P = Path(sys.argv[1])
    f = yaml.safe_load(open(P / 'dat/preprocessing_config.yaml'))['preprocessed_red_fname']
    if not os.path.exists(f):
        c = yaml.safe_load(open(P / 'project_config.yaml'))['subfolder_configs']['preprocessing'].strip()
        f = str(Path(c).parent / Path(f).name)
    video = zarr_reader_folder_or_zipstore(f)
    for k in [int(x) for x in sys.argv[2].split(',')]:
        d = P / '1-segmentation/reference_segmentation' / f'segment_{k:02d}'
        m = np.load(d / 'motion.npz'); fl = np.load(d / 'flow.npz'); ref = np.load(d / 'ref_mean.npy')
        start, end = int(m['start']), int(m['end']); nz, ny, nx = ref.shape
        step = int(fl['step']); window = int(fl['window']); starts = fl['window_starts']
        sf = fl['slab_flows'] if 'slab_flows' in fl.files else None; slabs = [tuple(s) for s in fl['slabs']] if sf is not None else None
        wf = fl['window_flows'].astype(np.float32)
        # per-volume field step (on the saved /4 fields), median over the worm
        sig = ref.max(0)[::step, ::step][:wf.shape[2], :wf.shape[3]]; sig = sig > np.percentile(sig, 80)
        vf = np.stack([F.volume_flow(wf, starts, window, t) for t in range(end - start)])
        steps = np.array([np.median(np.linalg.norm(vf[t + 1] - vf[t], axis=0)[sig]) for t in range(len(vf) - 1)])
        win = np.convolve(steps, np.ones(6), 'valid')        # 6 steps around 5 volumes + neighbours
        lo_ok = 12; c = lo_ok + int(np.argmin(win[lo_ok:len(win) - lo_ok])) + 3
        ta = (end - start - 1) // 2

        def field(t):
            i = t - start
            if sf is not None:
                ff = np.stack([np.stack([ndimage.zoom(F.volume_flow(sf[:, s].astype(np.float32), starts, window, i)[cc], step, order=1)[:ny, :nx] for cc in range(2)]) for s in range(sf.shape[1])])
                ff = F.plane_fields(ff, slabs, nz)
            else:
                ff = np.stack([ndimage.zoom(vf[i, cc], step, order=1)[:ny, :nx] for cc in range(2)])
            return ff + m['global_offsets'][i][:, None, None]
        load = lambda t: F.warp_volume(np.asarray(video[t]).astype(np.float32), field(t), None)[0]
        for name, tc in (('anchor', start + ta), ('calm', start + c)):
            s = single_volume_sharpness(f, ref, tc, start, end, n_mean=end - start, load=load, n_noise=6)
            print(P.name[11:45], k, name, 'centre', tc, 'local step %.2f' % steps[max(0, tc - start - 3):tc - start + 3].mean(),
                  {q: round(s[q], 3) for q in ('single_med', 'single_p10', 'floor_med', 'floor_p10')}, flush=True)


if __name__ == '__main__':
    main()

"""Overlap consistency: in each overlap of two runs, both measure the same neuron on the same voxels with their own
motion model; d = log(red_A / red_B) per volume cancels activity, its per-neuron median removed (level offset of the
two placements) leaves the motion / mask artifact. Per volume: median |d - median_d| over neurons, stratified by the
model-free speed (placement/<name>_motion.npz: calm = below median, fast = top 5%). Toggling: volumes where exactly
one run has the neuron while both have it at t-1 and t+1 (the crossfade flips between the average and one run).
    PYTHONPATH=flow2 python overlap_consistency.py LABEL PROJECT"""
import sys, os, warnings, concurrent.futures
from pathlib import Path
import numpy as np
warnings.simplefilter('ignore')


def main():
    import yaml
    from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import _run_props_one_volume
    label, P = sys.argv[1], Path(sys.argv[2])
    R = P / '1-segmentation/reference_segmentation'
    s = np.load(R / 'segments.npz')
    f = yaml.safe_load(open(P / 'dat/preprocessing_config.yaml'))['preprocessed_red_fname']
    if not os.path.exists(f):
        c = yaml.safe_load(open(P / 'project_config.yaml'))['subfolder_configs']['preprocessing'].strip()
        f = str(Path(c).parent / Path(f).name)
    red = zarr_reader_folder_or_zipstore(f)
    speed = np.load(Path(__file__).parent / 'placement' / f'{P.name}_motion.npz')['speed']
    bounds = s['bounds']; n_g = int(s['n_global'])
    res_dev, res_speed, toggles, both_n = [], [], 0, 0
    for k in range(1, len(bounds)):
        a, b = bounds[k - 1], bounds[k]
        ts = np.arange(max(a[2], b[2]), min(a[3], b[3]))
        if len(ts) < 10:
            continue
        sums = []
        for kk in (k - 1, k):
            lut = s[f'global_of_{kk:02d}'].astype(np.int64)
            masks = zarr_reader_folder_or_zipstore(str(R / str(s['segment_masks'][kk])))
            out = np.full((len(ts), n_g + 1), np.nan)

            def one(i):
                p = _run_props_one_volume(np.asarray(masks[ts[i]]), np.asarray(red[ts[i]]), None, len(lut))
                pres = (p['area'] > 0) & (lut > 0); pres[0] = False
                out[i, lut[pres]] = p['red'][pres]
            with concurrent.futures.ThreadPoolExecutor(8) as ex:
                list(ex.map(one, range(len(ts))))
            sums.append(out)
        A, B = sums
        d = np.log(A / B)
        both = np.isfinite(d)
        keep = both.mean(0) > 0.5
        d = d[:, keep] - np.nanmedian(d[:, keep], axis=0)
        res_dev.append(np.nanmedian(np.abs(d), axis=1)); res_speed.append(speed[ts])
        one_only = np.isfinite(A) ^ np.isfinite(B)
        bb = np.isfinite(A) & np.isfinite(B)
        tog = one_only[1:-1] & bb[:-2] & bb[2:]
        toggles += int(tog.sum()); both_n += int(bb[1:-1].sum())
    dev = np.concatenate(res_dev); sp = np.concatenate(res_speed)
    calm = sp < np.nanmedian(speed); fast = sp >= np.nanpercentile(speed, 95)
    print(f"{label:9s} {P.name[11:42]}: |d| median calm {np.nanmedian(dev[calm]) * 100:.2f}% (p90 {np.nanpercentile(dev[calm], 90) * 100:.2f}%), "
          f"fast {np.nanmedian(dev[fast]) * 100:.2f}% (p90 {np.nanpercentile(dev[fast], 90) * 100:.2f}%, n {fast.sum()}), "
          f"corr with speed {np.corrcoef(np.nan_to_num(dev), np.nan_to_num(sp))[0, 1]:.2f}; toggles per 1000 neuron-volumes {1000 * toggles / max(both_n, 1):.2f}", flush=True)
    np.savez(Path(__file__).parent / 'placement' / f'overlap_{label}_{P.name}.npz', dev=dev, speed=sp)


if __name__ == '__main__':
    main()

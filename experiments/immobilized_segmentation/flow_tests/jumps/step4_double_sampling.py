"""Fixed voxels: how many voxels of kept masks are sampled by two masks (rounded moved places coincide), per run,
on every 10th volume; plus timing / memory of volume_props on a real volume."""
import sys, time, resource
from pathlib import Path
import numpy as np
if __name__ == '__main__':
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import RunPlacement
    import yaml, os
    from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore
    P = Path(sys.argv[1]); R = P / '1-segmentation/reference_segmentation'
    s = np.load(R / 'segments.npz')
    tot_sh, tot_k, mv, mv_sh, mv_big = 0, 0, 0, 0, 0
    for k, b in enumerate(s['bounds']):
        pl = RunPlacement(R / Path(str(s['segment_masks'][k])).parent, 'masks_ref_shared.npy')
        for t in range(int(b[2]), int(b[3]), 10):
            i = t - pl.t0
            flat, own, kept = pl.gate(i)
            sel = kept[pl.ids] & (flat >= 0)
            cnt = np.bincount(flat[sel], minlength=int(np.prod(pl.shape)))
            shared = sel & (cnt[np.maximum(flat, 0)] > 1)
            tot_sh += shared.sum(); tot_k += sel.sum()
            n_sh = np.bincount(pl.ids[shared], minlength=len(pl.labels)); n_all = np.bincount(pl.ids[sel], minlength=len(pl.labels))
            mv += kept.sum(); mv_sh += (n_sh[kept] > 0).sum(); mv_big += (n_sh[kept] > 0.1 * n_all[kept]).sum()
    print(P.name[11:45], f'double-sampled voxels {tot_sh / tot_k:.4%}; mask-volumes with any {mv_sh / mv:.2%}, > 10% of the mask {mv_big / mv:.3%}')
    f = yaml.safe_load(open(P / 'dat/preprocessing_config.yaml'))['preprocessed_red_fname']
    if not os.path.exists(f):
        c = yaml.safe_load(open(P / 'project_config.yaml'))['subfolder_configs']['preprocessing'].strip()
        f = str(Path(c).parent / Path(f).name)
    v = zarr_reader_folder_or_zipstore(f)
    vol = np.asarray(v[int(s['bounds'][0][2]) + 5])
    t0 = time.time()
    for _ in range(3):
        pl0 = RunPlacement(R / Path(str(s['segment_masks'][0])).parent, 'masks_ref_shared.npy')
        p = pl0.volume_props(5, [vol, vol], placement='subpixel', voxels='fixed')
    print('volume shape', vol.shape, 'volume_props (2 channels) %.2f s' % ((time.time() - t0) / 3), 'maxrss MB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)

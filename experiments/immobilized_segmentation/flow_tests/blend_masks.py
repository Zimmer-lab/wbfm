"""Offline: each segment's shared masks (masks_ref_shared.npy) propagated over its FULL run (not only its stitched
range), into OUT/segment_XX.zarr, for blend_test.py. Uses the flow2 worktree code; the project is only read.
    python -I blend_masks.py PROJECT OUT_DIR [N_WORKERS]"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, '/home/charles/Current_work/repos/dlc_for_wbfm_flow2')
from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import propagate_shared_masks

if __name__ == '__main__':
    P, out = Path(sys.argv[1]), Path(sys.argv[2]); nw = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    out.mkdir(parents=True, exist_ok=True)
    R = P / '1-segmentation' / 'reference_segmentation'
    s = np.load(R / 'segments.npz')
    n_total = int(s['ranges'][-1][1])
    for k, b in enumerate(s['bounds']):
        d = R / f'segment_{k:02d}'
        propagate_shared_masks(d, np.load(d / 'masks_ref_shared.npy'), int(b[2]), int(b[3]), n_total,
                               str(out / f'segment_{k:02d}.zarr'), n_workers=nw)
        print('segment', k, flush=True)

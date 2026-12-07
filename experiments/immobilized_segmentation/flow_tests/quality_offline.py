"""Per-volume quality of a saved adaptive run recomputed (flow_volume_quality with the neighbourhood), vs the saved
quality of a baseline run at the same volumes.   PYTHONPATH=flow2 python quality_offline.py PROJECT RUN BASE_PROJECT"""
import sys, warnings, os
from pathlib import Path
import numpy as np
from scipy import ndimage
warnings.simplefilter('ignore')
sys.path.insert(1, str(Path(__file__).parent))


def main():
    import wbfm.utils.segmentation.util.utils_reference_segmentation_flow as F
    from wbfm.utils.segmentation.util.utils_reference_segmentation import apply_global_offsets
    from blend_test import red_of
    P = Path(sys.argv[1]); k = int(sys.argv[2]); PB = Path(sys.argv[3])
    d = P / '1-segmentation/reference_segmentation' / f'segment_{k:02d}'
    m = np.load(d / 'motion.npz'); fl = np.load(d / 'flow.npz')
    start, end = int(m['start']), int(m['end'])
    red = red_of(P); ny, nx = red.shape[2:]
    mips = np.stack([np.asarray(red[t]).max(0).astype(np.float32) for t in range(start, end)])
    mips_c = apply_global_offsets(mips, m['global_offsets'])
    step = int(fl['step']); wf = fl['window_flows']
    assert int(fl['window']) == 1
    flows = np.stack([np.stack([ndimage.zoom(wf[t, c].astype(np.float32), step, order=1)[:ny, :nx] for c in range(2)]) for t in range(len(wf))])
    class G: pass
    g = G(); g.tiles = [tuple(x) for x in m['tiles']]
    q, r = F.flow_volume_quality(mips_c, flows, np.arange(end - start), 1, g, m['active'])
    qa = np.nanmedian(q[:, m['active']], 1); ra = np.nanmax(np.linalg.norm(r[:, m['active']], axis=-1), 1)
    mb = np.load(PB / '1-segmentation/reference_segmentation' / f'segment_{k:02d}' / 'motion.npz')
    qb = np.nanmedian(mb['quality'][:, mb['active']], 1)
    tw_new = ((q[:, m['active']] < 0.9) | (np.linalg.norm(r[:, m['active']], axis=-1) > 1.5)).mean(1)
    tw_b = ((mb['quality'][:, mb['active']] < 0.9) | (np.linalg.norm(mb['residual'][:, mb['active']], axis=-1) > 1.5)).mean(1)
    print('run', k, start, end, ' new quality median %.3f, frac tile-volumes flagged %.3f;  baseline (window 5) median %.3f, flagged %.3f' % (np.median(qa), tw_new.mean(), np.median(qb), tw_b.mean()))
    print('corr of per-volume flagged fraction new vs baseline: %.2f' % np.corrcoef(tw_new, tw_b)[0, 1])
    for t in list(range(395, 432, 3)) + [250, 300, 330]:
        if start <= t < end:
            i = t - start
            print('  t=%d new q %.3f flagged %.2f | baseline q %.3f flagged %.2f' % (t, qa[i], tw_new[i], qb[i], tw_b[i]))
    np.savez(d / 'quality_new.npz', q=q, r=r)


if __name__ == '__main__':
    main()

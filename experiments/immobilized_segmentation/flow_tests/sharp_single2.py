"""single_volume_sharpness of the library (with the jump offsets of motion.npz) on saved runs.
    PYTHONPATH=flow2 python sharp_single2.py PROJECT RUNS [REF_FILE]"""
import sys, warnings, yaml, os
from pathlib import Path
import numpy as np
warnings.simplefilter('ignore')


def main():
    from wbfm.utils.segmentation.util.reference_segmentation_diagnostics import single_volume_sharpness
    P = Path(sys.argv[1]); REF = sys.argv[3] if len(sys.argv) > 3 else 'ref_mean.npy'
    f = yaml.safe_load(open(P / 'dat/preprocessing_config.yaml'))['preprocessed_red_fname']
    if not os.path.exists(f):
        c = yaml.safe_load(open(P / 'project_config.yaml'))['subfolder_configs']['preprocessing'].strip()
        f = str(Path(c).parent / Path(f).name)
    for k in [int(x) for x in sys.argv[2].split(',')]:
        d = P / '1-segmentation/reference_segmentation' / f'segment_{k:02d}'
        m = np.load(d / 'motion.npz'); start, end = int(m['start']), int(m['end'])
        ref = np.load(d / REF); ta = start + (end - start - 1) // 2
        for name, off in (('no offsets', None), ('offsets', m['global_offsets'])):
            s = single_volume_sharpness(f, ref, ta, start, end, n_mean=end - start, offsets=off)
            print(P.name[:40], k, name, {q: round(s[q], 3) for q in ('single_med', 'single_p10', 'floor_med', 'floor_p10')},
                  'anchor offset', m['global_offsets'][ta - start].tolist(), flush=True)


if __name__ == '__main__':
    main()

"""Per recording and step-4 variant (step4_variants/): voxel-count changes (% of neuron-volumes with |dA| / A > 2%
between consecutive volumes, both present), big_steps of F / A (compare_variants' definition), big_steps of
F - offset * A (offset: camera_offset, constant per recording; not comparable to F: the offset no longer pads the
denominator), and for 'recomputed' its agreement with the final1 traces.
    PYTHONPATH=<flow2> python step4_extra.py PROJECT  -> appends step4_extra.csv"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.simplefilter('ignore')
J = Path(__file__).parent


def load(f):
    d = pd.read_hdf(f); A = d.xs('area', axis=1, level=1)
    return d.xs('intensity_image', axis=1, level=1).astype(float).where(A > 0), A.where(A > 0).astype(float)


def big(F):
    pre = F.rolling(3, min_periods=3).median(); post = F[::-1].rolling(3, min_periods=3).median()[::-1].shift(-1)
    S = np.abs(np.log(post / pre)); return round(100 * float((S > .05).sum().sum() / max(S.notna().sum().sum(), 1)), 3)


def main():
    from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore
    from wbfm.utils.segmentation.util.utils_reference_segmentation_segments import camera_offset
    sys.path.insert(1, str(J)); from step4_variants import video_of
    P = Path(sys.argv[1])
    off = camera_offset(zarr_reader_folder_or_zipstore(video_of(P)))
    F0, A0 = load(P / '4-traces/red_traces.h5')
    keep = F0.columns[F0.notna().mean() >= .5]
    rows = []
    for v in ['old', 'recomputed', 'sub_pervol', 'rnd_fixed', 'sub_fixed', 'blur_fixed']:
        f = P / '4-traces/red_traces.h5' if v == 'old' else J / 'step4_variants' / P.name / v / 'red_traces.h5'
        if not f.exists():
            continue
        F, A = load(f); F, A = F[keep], A[keep]
        dA = (A.diff().abs() / A.shift()).where(A.notna() & A.shift().notna())
        r = dict(rec=P.name[11:45], variant=v, offset=round(off, 1), offset_share=round(float(np.nanmedian((off * A / F).values)), 3),
                 area_change_pct=round(100 * float((dA > .02).sum().sum() / dA.notna().sum().sum()), 3),
                 big_steps=big(F), big_steps_mean=big(F / A), big_steps_offset_sub=big(F - off * A))
        if v == 'recomputed':
            d = ((F - F0[keep]).abs() / F0[keep]).values
            fin = np.isfinite(d)
            r['agree_frac_exact'] = round(float(np.mean(d[fin] < 1e-9)), 5); r['agree_max_rel'] = float(np.nanmax(d))
            r['agree_neurons_differing'] = int(((np.nan_to_num(d) > 1e-9).sum(0) > 0).sum())
            r['presence_equal'] = round(float(((A > 0) == (A0[keep] > 0)).values.mean()), 5)
        rows.append(r); print(r, flush=True)
    f = J / 'step4_extra.csv'
    pd.DataFrame(rows).to_csv(f, mode='a', header=not f.exists(), index=False)


if __name__ == '__main__':
    main()

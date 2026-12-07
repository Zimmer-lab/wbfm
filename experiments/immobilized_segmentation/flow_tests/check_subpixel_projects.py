"""Check the sub-pixel projects (final1_subpixel/, leifer_final1_subpixel/) against their sources and the reviewed
recomputation (jumps/step4_variants/<recording>/sub_fixed/red_traces.h5):

    python -I check_subpixel_projects.py      -> subpixel_projects_check.csv

Per project: build log says the source is unchanged; red traces equal the recomputation (intensity, area); red and
green present in the same neuron-volumes; for two-channel projects the green big_steps (compare_variants definition)
in the source (rounded) and the new traces; paper traces present."""
from pathlib import Path
import numpy as np, pandas as pd

D = Path(__file__).parent


def steps_pct(F, k=3):
    pre = F.rolling(k, min_periods=k).median()
    post = F[::-1].rolling(k, min_periods=k).median()[::-1].shift(-1)
    S = np.abs(np.log(post / pre))
    return round(100 * float((S > .05).sum().sum() / max(S.notna().sum().sum(), 1)), 3)


def chan(df, c):
    A = df.xs('area', axis=1, level=1)
    return df.xs(c, axis=1, level=1).astype(float).where(A > 0), A


rows = []
for base in ('final1', 'leifer_final1'):
    for P in sorted(p for p in (D / f'{base}_subpixel').glob('2026-*') if p.is_dir()):
        n = P.name
        log = D / f'{base}_subpixel' / f'{n}.traces.log'
        r = dict(set=base, recording=n, source_unchanged=log.exists() and 'source unchanged' in log.read_text(),
                 paper_traces=(P / '4-traces/paper_traces.h5').exists())
        try:
            red = pd.read_hdf(P / '4-traces/red_traces.h5')
            green = pd.read_hdf(P / '4-traces/green_traces.h5')
        except Exception as e:
            r['error'] = repr(e)[:120]
            rows.append(r)
            continue
        ref = D / 'jumps/step4_variants' / n / 'sub_fixed/red_traces.h5'
        if ref.exists():
            b = pd.read_hdf(ref)
            same = red.columns.equals(b.columns) and red.shape == b.shape
            for c in ('intensity_image', 'area'):
                x, y = red.xs(c, axis=1, level=1).values.astype(float), b.xs(c, axis=1, level=1).values.astype(float)
                same = same and np.allclose(x, y, equal_nan=True, rtol=1e-9, atol=0)
            r['red_equals_recompute'] = bool(same)
        Fr, Ar = chan(red, 'intensity_image')
        Fg, Ag = chan(green, 'intensity_image')
        r['red_green_same_presence'] = bool(((Ar > 0) == (Ag > 0)).values.all())
        r['two_channel'] = not np.allclose(Fr.values, Fg.values, equal_nan=True)
        pres = Fr.notna().mean()
        keep = list(pres.index[pres >= .5])
        r['n50'] = len(keep)
        r['big_red_new'] = steps_pct(Fr[keep])
        if r['two_channel']:
            src = pd.read_hdf(D / base / n / '4-traces/green_traces.h5')
            Fgo, _ = chan(src, 'intensity_image')
            ko = [k for k in keep if k in Fgo.columns]
            r['big_green_old'] = steps_pct(Fgo[ko])
            r['big_green_new'] = steps_pct(Fg[ko])
            r['corr_green_old_new_median'] = round(float(np.nanmedian([Fgo[k].corr(Fg[k]) for k in ko])), 3)
        rows.append(r)
        print(r, flush=True)
out = pd.DataFrame(rows)
out.to_csv(D / 'subpixel_projects_check.csv', index=False)
print(out.drop(columns=['recording']).describe(include='all').T.to_string())

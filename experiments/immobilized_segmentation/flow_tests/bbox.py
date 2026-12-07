import numpy as np, sys
from scipy import ndimage
for f in ['mips_2026-11-26_15-36_oh20916_L21_E.npy', 'mips_2026-11-27_05-20_oh20916_L21_E.npy']:
    m = np.load('../nmf_tests/' + f, mmap_mode='r')
    print(f, m.shape, m.dtype)
    for t in [0, m.shape[0]//2, m.shape[0]-5]:
        a = np.asarray(m[t:t+5]).astype(np.float32).mean(0)
        a = ndimage.gaussian_filter(a, 4)
        bg = np.median(a); hi = np.percentile(a, 99.5)
        fg = a > bg + 0.15 * (hi - bg)
        ys, xs = np.nonzero(fg)
        print(t, 'bg', bg, 'hi', hi, 'bbox y', ys.min(), ys.max(), 'x', xs.min(), xs.max(), 'frac', fg.mean())

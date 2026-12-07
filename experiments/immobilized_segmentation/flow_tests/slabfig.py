import sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import flow3d as X
X.NAME = 'worm1'; c = X.CFG['worm1']['crop']
flows = np.load('flows2d_worm1.npy', mmap_mode='r')
w0 = X.load_wm(0)
fig, ax = plt.subplots(2, 3, figsize=(15, 13))
for j, k in enumerate([66, 157, 248]):
    f = np.asarray(flows[k], np.float32)[:, c[0]:c[1], c[2]:c[3]]
    fl = np.stack([np.zeros(w0.shape, np.float32), np.broadcast_to(f[0], w0.shape), np.broadcast_to(f[1], w0.shape)])
    wk = X.warp3(X.load_wm(k), fl)
    for i, (a, b) in enumerate([(3, 9), (12, 20)]):
        g = w0[a:b].max(0); m = wk[a:b].max(0)
        n = lambda v: np.clip((v - np.percentile(v, 50)) / (np.percentile(v, 99.7) - np.percentile(v, 50)), 0, 1)
        ax[i, j].imshow(np.stack([n(m), n(g), n(m)], -1)[100:450]); ax[i, j].set_title(f'planes {a}-{b}: window 0 (green) vs {k} warped by 2D flow (magenta)')
        ax[i, j].axis('off')
plt.tight_layout(); plt.savefig('slabs_worm1.png', dpi=70)

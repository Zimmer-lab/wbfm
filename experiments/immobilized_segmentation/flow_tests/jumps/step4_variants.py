"""Step-4 trace variants from the saved shifts (blend_segment_traces of the flow2 worktree), on a final1 project,
read-only: the final1 red_traces.h5 is the skeleton (and the 'old' baseline); each variant's traces go to
jumps/step4_variants/<project>/<variant>/red_traces.h5 with a copy of segments.npz (for compare_variants.py).
  recomputed : rounded, per-volume voxels, all volumes (must equal the final1 traces)
  sub_pervol : sub-pixel placement, per-volume voxels
  rnd_fixed  : rounded placement, fixed voxels
  sub_fixed  : sub-pixel placement, fixed voxels
  blur_fixed : control - rounded, fixed voxels, on the video blurred in y, x by a Gaussian of sigma 0.41 px (the
               mean smoothing of linear interpolation: variance f (1 - f) averaged over the fraction f = 1/6)
    PYTHONPATH=<flow2> python step4_variants.py PROJECT VARIANT [VARIANT ...]"""
import sys, os, shutil, time, logging, yaml
from pathlib import Path
import numpy as np, pandas as pd

VARIANTS = dict(recomputed=dict(placement='rounded', voxels='per_volume', all_volumes=True),
                sub_pervol=dict(placement='subpixel', voxels='per_volume'),
                rnd_fixed=dict(placement='rounded', voxels='fixed'),
                sub_fixed=dict(placement='subpixel', voxels='fixed'),
                blur_fixed=dict(placement='rounded', voxels='fixed'))


def video_of(P):
    f = yaml.safe_load(open(P / 'dat/preprocessing_config.yaml'))['preprocessed_red_fname']
    if not os.path.exists(f):
        c = yaml.safe_load(open(P / 'project_config.yaml'))['subfolder_configs']['preprocessing'].strip()
        f = str(Path(c).parent / Path(f).name)
    return f


class Blurred:
    def __init__(self, v, sigma):
        self.v, self.sigma, self.shape = v, sigma, v.shape

    def __getitem__(self, t):
        from scipy import ndimage
        return ndimage.gaussian_filter(np.asarray(self.v[t]).astype(np.float32), (0, self.sigma, self.sigma))


def main():
    logging.basicConfig(level=logging.INFO)
    from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore
    import wbfm.utils.segmentation.util.utils_reference_segmentation_segments as S
    assert 'dlc_for_wbfm_flow2/' in S.__file__, S.__file__
    P = Path(sys.argv[1]); R = P / '1-segmentation/reference_segmentation'
    cfg = yaml.safe_load(open(P / '1-segmentation/segment_config.yaml'))['reference_segmentation_params']
    video = zarr_reader_folder_or_zipstore(video_of(P))
    df0 = pd.read_hdf(P / '4-traces/red_traces.h5')
    for v in sys.argv[2:]:
        out = Path(__file__).parent / 'step4_variants' / P.name / v
        if (out / 'red_traces.h5').exists():
            print('exists', out); continue
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        vid = Blurred(video, np.sqrt(1 / 6)) if v == 'blur_fixed' else video
        df, _ = S.blend_segment_traces(R, df0.copy(), None, vid, None, coords=('z', 'x', 'y'),
                                       max_dist=float(cfg.get('segment_blend_max_dist', 3.0)), n_workers=2,
                                       max_overlap_fraction=float(cfg.get('max_overlap_fraction', 0.5)),
                                       min_kept_fraction=float(cfg.get('min_kept_fraction', 0.5)), **VARIANTS[v])
        df.to_hdf(out / 'red_traces.h5', key='df_with_missing')
        shutil.copyfile(R / 'segments.npz', out / 'segments.npz')
        print(P.name, v, 'done in %.0f s' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()

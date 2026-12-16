"""
Tiny but valid synthetic wbfm project, for tests that need a project on disk without cluster data.

The project is built from the templates in wbfm/new_project_defaults and contains everything up to (not including)
step 4 (traces):
    - preprocessed zarr videos (dat/red.zarr, dat/green.zarr; one shared dat/data.zarr if single-channel)
    - raw segmentation 1-segmentation/masks.zarr (label i + 1 is neuron i, fixed positions) and its metadata
    - final tracks 3-tracking/postprocessing/combined_3d_tracks.h5 (layout of the real tracking output:
      MultiIndex columns (neuron_XXX, [z, x, y, likelihood, raw_segmentation_id, volume]); x = image axis 1,
      y = image axis 2)

Signal model (per neuron i, volume t), integrated over the neuron's mask:
    green / single channel:  brightness_i * activity_i(t) * bleach(t)
    red (two-channel only):  brightness_i * bleach_red(t)
plus a constant background of `background_per_pixel` per pixel (subtracted again by the trace calculation) and noise.
`activity` (num_frames x num_neurons, positive) is the ground truth that dF/F (dR/R) modes should recover.

Usage:
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    sp = make_synthetic_project(tmp_path, single_channel=True)
    project_data = ProjectData.load_final_project_data(sp.project_config_fname)
"""
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import List, Union

import numpy as np
import pandas as pd
import zarr


@dataclass
class SyntheticProject:
    project_dir: Path
    project_config_fname: Path
    single_channel: bool
    neuron_names: List[str]
    activity: pd.DataFrame  # Ground truth (num_frames x neurons), positive; dF/F target is activity / F0 - 1
    bleach: np.ndarray  # Multiplicative bleaching of the activity channel, per volume
    bleach_red: np.ndarray  # Multiplicative bleaching of the red channel (two-channel only)
    masks: np.ndarray  # (num_frames, z, x, y) uint16 labels


def _template_dir() -> Path:
    # Do not use get_location_of_new_project_defaults: it points at the installed (possibly other) checkout
    import wbfm
    return Path(wbfm.__file__).resolve().parent / 'new_project_defaults'


def _write_zarr(fname: Path, data: np.ndarray):
    z = zarr.open(str(fname), mode='w', shape=data.shape, chunks=(1,) + data.shape[1:], dtype=data.dtype)
    z[:] = data
    return z


def make_synthetic_activity(num_frames: int, num_neurons: int, rng: np.random.Generator) -> np.ndarray:
    """Positive, roughly zero-trend activity: sum of a few sines with neuron-specific phases and amplitudes."""
    t = np.arange(num_frames)
    activity = np.zeros((num_frames, num_neurons))
    for i in range(num_neurons):
        period = num_frames / (4 + i % 3)  # Several cycles, so that the exponential bleach fit is not biased much
        phase = rng.uniform(0, 2 * np.pi)
        amplitude = 0.2 + 0.05 * (i % 4)
        activity[:, i] = 1 + amplitude * np.sin(2 * np.pi * t / period + phase)
    return activity


def make_synthetic_project(parent_dir: Union[str, Path],
                           single_channel: bool = False,
                           num_frames: int = 30,
                           num_slices: int = 4,
                           shape_xy: tuple = (64, 64),
                           num_neurons: int = 6,
                           bleach_tau: float = 40.0,
                           bleach_tau_red: float = 60.0,
                           background_per_pixel: float = 75.0,
                           brightness: float = 800.0,
                           noise_std: float = 0.5,
                           project_name: str = None,
                           seed: int = 0) -> SyntheticProject:
    """
    Create a synthetic project in parent_dir/project_name (default: 'synthetic_single' or 'synthetic_two_channel').

    Single-channel projects follow the convention of docs/single_channel_design.md: dataset_params.single_channel (the
    bool key of old projects, still read; there is no raw channel folder to put in single_channel_folder) is True and
    preprocessed_red_fname and preprocessed_green_fname point to the same zarr.
    """
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    from wbfm.utils.segmentation.util.utils_metadata import calc_metadata_full_video

    rng = np.random.default_rng(seed)
    if project_name is None:
        project_name = 'synthetic_single' if single_channel else 'synthetic_two_channel'
    project_dir = Path(parent_dir) / project_name
    shutil.copytree(_template_dir(), project_dir)
    project_config_fname = project_dir / 'project_config.yaml'

    # --- Geometry: neurons on a grid, each spans two planes ---
    nx, ny = shape_xy
    xx, yy = np.meshgrid(np.arange(nx), np.arange(ny), indexing='ij')
    n_side = int(np.ceil(np.sqrt(num_neurons)))
    spacing_x, spacing_y = nx / (n_side + 1), ny / (n_side + 1)
    mask_vol = np.zeros((num_slices, nx, ny), dtype=np.uint16)
    profile = np.zeros((num_neurons, num_slices, nx, ny))
    sigma = 2.0
    radius = 4
    for i in range(num_neurons):
        cx = spacing_x * (1 + i % n_side)
        cy = spacing_y * (1 + i // n_side)
        z0 = i % max(num_slices - 1, 1)
        g2d = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
        in_disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
        for dz, w in zip([0, 1], [1.0, 0.6]):
            z = min(z0 + dz, num_slices - 1)
            profile[i, z] += w * g2d * in_disk
            mask_vol[z][in_disk] = i + 1
    # Normalize so that brightness is the integrated signal per neuron
    profile /= profile.reshape(num_neurons, -1).sum(axis=1)[:, None, None, None]
    profile *= brightness
    masks = np.repeat(mask_vol[None], num_frames, axis=0)

    # --- Time courses ---
    t = np.arange(num_frames)
    activity = make_synthetic_activity(num_frames, num_neurons, rng)
    bleach = np.exp(-t / bleach_tau)
    bleach_red = np.exp(-t / bleach_tau_red)

    def _render(scale):  # scale: (num_frames, num_neurons)
        vid = np.einsum('tn,nzxy->tzxy', scale, profile) + background_per_pixel
        vid += rng.normal(0, noise_std, vid.shape)
        return np.clip(np.round(vid), 0, 65535).astype(np.uint16)

    green = _render(activity * bleach[:, None])

    dat_dir = project_dir / 'dat'
    if single_channel:
        data_fname = dat_dir / 'data.zarr'
        _write_zarr(data_fname, green)
        red_rel, green_rel = 'dat/data.zarr', 'dat/data.zarr'
    else:
        red = _render(np.ones_like(activity) * bleach_red[:, None])
        _write_zarr(dat_dir / 'red.zarr', red)
        _write_zarr(dat_dir / 'green.zarr', green)
        red_rel, green_rel = 'dat/red.zarr', 'dat/green.zarr'

    # --- Configs ---
    cfg = ModularProjectConfig(str(project_config_fname))
    cfg.config['project_path'] = str(project_config_fname)
    cfg.config['project_dir'] = str(project_dir)
    cfg.config['dataset_params']['single_channel'] = bool(single_channel)
    cfg.config['deprecated_dataset_params']['num_frames'] = int(num_frames)
    cfg.config['deprecated_dataset_params']['num_slices'] = int(num_slices)
    cfg.config['physical_units']['exposure_time'] = 12
    cfg.config['physical_units']['volumes_per_second'] = 3.5
    cfg.update_self_on_disk()
    cfg = ModularProjectConfig(str(project_config_fname))

    prep_cfg = cfg.get_preprocessing_config()
    prep_cfg.config['preprocessed_red_fname'] = red_rel
    prep_cfg.config['preprocessed_green_fname'] = green_rel
    prep_cfg.config['raw_number_of_planes'] = int(num_slices)
    prep_cfg.config['reset_background_per_pixel'] = float(background_per_pixel)
    prep_cfg.update_self_on_disk()

    # --- Segmentation (raw masks + metadata) ---
    seg_cfg = cfg.get_segmentation_config()
    masks_fname = Path(seg_cfg.resolve_relative_path_from_config('output_masks'))
    masks_z = _write_zarr(masks_fname, masks)
    video_for_metadata = zarr.open(str(project_dir / red_rel), mode='r')
    calc_metadata_full_video(list(range(num_frames)), masks_z, video_for_metadata,
                             seg_cfg.resolve_relative_path_from_config('output_metadata'))

    # --- Final tracks (same layout as combined_3d_tracks.h5) ---
    from skimage.measure import regionprops
    props = {p.label: p for p in regionprops(mask_vol)}
    neuron_names = [f"neuron_{i + 1:03d}" for i in range(num_neurons)]
    cols, data = [], []
    for i, name in enumerate(neuron_names):
        p = props[i + 1]
        cz, c1, c2 = p.centroid
        values = dict(z=cz, x=c1, y=c2, likelihood=1.0, raw_segmentation_id=float(i + 1), volume=float(p.area))
        for c, v in values.items():
            cols.append((name, c))
            data.append(np.full(num_frames, v, dtype=float))
    df_tracks = pd.DataFrame(np.array(data).T, index=np.arange(num_frames),
                             columns=pd.MultiIndex.from_tuples(cols, names=[None, 'coords']))
    track_cfg = cfg.get_tracking_config()
    tracks_rel = track_cfg.config['final_3d_postprocessing']['output_df_fname']
    tracks_fname = Path(track_cfg.resolve_relative_path(tracks_rel, prepend_subfolder=False))
    tracks_fname.parent.mkdir(parents=True, exist_ok=True)
    df_tracks.to_hdf(tracks_fname, key='df_with_missing')
    track_cfg.config['final_3d_tracks_df'] = tracks_rel
    track_cfg.update_self_on_disk()

    return SyntheticProject(project_dir=project_dir,
                            project_config_fname=project_config_fname,
                            single_channel=single_channel,
                            neuron_names=neuron_names,
                            activity=pd.DataFrame(activity, columns=neuron_names),
                            bleach=bleach,
                            bleach_red=bleach_red,
                            masks=masks)

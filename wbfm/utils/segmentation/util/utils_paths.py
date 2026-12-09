import os.path as osp
from datetime import datetime
from pathlib import Path


def get_output_fnames(video_path, output_folder, mask_fname, metadata_fname, create_folder=True):
    if output_folder is None:
        output_folder = osp.split(video_path)[0]
        subfolder = datetime.now().strftime("%Y_%m_%d-%I_%M_%p")
        output_folder = osp.join(output_folder, subfolder)
        if create_folder:
            Path(output_folder).mkdir(parents=True, exist_ok=True)

    # Actual masks
    if not mask_fname:
        fname = 'masks.zarr'
        mask_fname = osp.join(output_folder, fname)

    # Metadata
    if not metadata_fname:
        fname = 'metadata.pickle'
        metadata_fname = osp.join(output_folder, fname)

    return mask_fname, metadata_fname


def project_owns_path(project_dir, path):
    return Path(project_dir).resolve() in Path(path).resolve().parents


def segmentation_output_paths(segment_cfg):
    """The directory, ZIP and metadata paths that step 1 may replace."""
    from wbfm.utils.external.utils_zarr import get_unzipped_zarr_path, get_zipped_zarr_path
    folder = segment_cfg.config.get('output_folder') or '1-segmentation'
    masks, metadata = get_output_fnames(None, folder, segment_cfg.config.get('output_masks'),
                                        segment_cfg.config.get('output_metadata'))
    masks = segment_cfg.resolve_relative_path(masks)
    return get_unzipped_zarr_path(masks), get_zipped_zarr_path(masks), segment_cfg.resolve_relative_path(metadata)


def check_owned_segmentation_outputs(project_dir, segment_cfg, paths):
    for path in (*paths, segment_cfg.absolute_self_path):
        if not project_owns_path(project_dir, path):
            raise ValueError(f"Step 1 output {path} is outside the invoking project {project_dir}")

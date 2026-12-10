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


def owns_segmentation_outputs(project_dir, segment_cfg):
    """Step 1 can run only if the workflow owns all the paths it may replace."""
    paths = [*segmentation_output_paths(segment_cfg), segment_cfg.absolute_self_path]
    if segment_cfg.config.get('segmentation_type') == 'reference_propagation':
        from wbfm.utils.segmentation.util.utils_reference_segmentation import (
            has_reference_runs, reference_segmentation_dir)
        refdir = reference_segmentation_dir(segment_cfg)
        paths.append(refdir)
        if has_reference_runs(segment_cfg.config):
            paths.append(refdir / 'segments.npz')
    return all(project_owns_path(project_dir, path) for path in paths)


def check_owned_segmentation_outputs(project_dir, segment_cfg, paths):
    for path in (*paths, segment_cfg.absolute_self_path):
        if not project_owns_path(project_dir, path):
            raise ValueError(f"Step 1 output {path} is outside the invoking project {project_dir}")


def trace_output_paths(traces_cfg):
    """The products of the raw trace rule, resolved against the traces config's project."""
    from wbfm.utils.external.utils_zarr import get_zipped_zarr_path
    return (traces_cfg.resolve_relative_path_from_config('all_matches'),
            traces_cfg.resolve_relative_path('4-traces/red_traces.h5'),
            traces_cfg.resolve_relative_path('4-traces/green_traces.h5'),
            get_zipped_zarr_path(traces_cfg.resolve_relative_path_from_config('reindexed_masks')))


def owns_trace_outputs(project_dir, traces_cfg, paper_only=False):
    """
    Whether the trace products belong to project_dir. With paper_only, only the destinations of the paper traces (the
    traces folder and the cache): their inputs may be shared raw HDFs selected by absolute path
    """
    from wbfm.utils.external.utils_zarr import get_unzipped_zarr_path
    if paper_only:
        return all(project_owns_path(project_dir, path) for path in
                   (traces_cfg.absolute_self_path, traces_cfg.absolute_subfolder, Path(project_dir) / '.cache'))
    products = trace_output_paths(traces_cfg)
    paths = [*products, get_unzipped_zarr_path(products[-1]), traces_cfg.absolute_self_path,
             traces_cfg.absolute_subfolder, Path(project_dir) / '.cache']
    # Raw HDFs selected per channel (e.g. shared ones, docs/nwb_format.md) are inputs: extraction writes the canonical
    # files in the traces folder and then selects those
    return all(project_owns_path(project_dir, path) for path in paths)

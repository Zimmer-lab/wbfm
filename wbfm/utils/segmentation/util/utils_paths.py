import logging
import os
import os.path as osp
import shutil
from datetime import datetime
from pathlib import Path
from zipfile import BadZipFile

import zarr

from wbfm.utils.external.utils_zarr import get_unzipped_zarr_path, get_zipped_zarr_path


def get_output_fnames(video_path, output_folder, mask_fname, metadata_fname):
    """Choose output names for a standalone video or a supplied project output folder."""
    if output_folder is None:
        subfolder = datetime.now().strftime("%Y_%m_%d-%I_%M_%p")
        output_folder = osp.join(osp.dirname(video_path), subfolder)
        Path(output_folder).mkdir(parents=True, exist_ok=True)
    if mask_fname is None:
        mask_fname = osp.join(output_folder, 'masks.zarr')
    if metadata_fname is None:
        metadata_fname = osp.join(output_folder, 'metadata.pickle')
    return mask_fname, metadata_fname


def resolve_segmentation_output_paths(seg):
    """Step 1 always publishes to deterministic paths relative to its owning project."""
    mask, metadata = get_output_fnames(None, seg.config.get('output_folder') or '1-segmentation',
                                       seg.config.get('output_masks'), seg.config.get('output_metadata'))
    return seg.resolve_output_path(mask), seg.resolve_output_path(metadata)


def require_mask_store(path):
    """Only allow replacement of a step-1 label array (time, z, x, y)."""
    error = f"Refusing to remove {path}: expected a four-dimensional integer Zarr mask store."
    if osp.islink(path):
        raise ValueError(error)
    try:
        store = zarr.DirectoryStore(path) if osp.isdir(path) else zarr.ZipStore(path, mode='r')
        with store:
            array = zarr.open_array(store, mode='r')
            if array.ndim == 4 and array.dtype.kind in 'ui':
                return
    except (OSError, ValueError, zarr.errors.MetadataError, BadZipFile) as exc:
        raise ValueError(error) from exc
    raise ValueError(error)


class SegmentationOutputs:
    """The files that step 1 publishes and the project Snakefiles track."""

    def __init__(self, project_config, *, validate_existing=True):
        seg = project_config.get_segmentation_config()
        mask, self.metadata = resolve_segmentation_output_paths(seg)
        self.folder = get_unzipped_zarr_path(mask)
        self.archive = get_zipped_zarr_path(mask)
        # A copied project can read another project's segmentation. Declaring those paths as
        # outputs would let Snakemake delete the owner's data before the step-1 script starts.
        root = Path(project_config.project_dir).resolve()
        paths = (seg.absolute_self_path, self.folder, self.archive, self.metadata)
        self.local = (Path(seg.project_dir).resolve() == root and
                      all(root in Path(p).resolve().parents and not osp.islink(p) for p in paths))
        # Also protect existing project copies of the templates that instantiate this helper.
        if self.local and validate_existing:
            self.validate_existing_masks()

    def masks_input(self):
        if not osp.isfile(self.archive) and osp.isdir(self.folder) and osp.isfile(self.metadata):
            # Step 1 can replace a local legacy folder mid-run. Its metadata is already an
            # input of these rules and orders them after the producer in either storage format.
            return [] if self.local else [self.folder]
        return [self.archive]

    def validate_existing_masks(self):
        """Check both paths before Snakemake can remove the published outputs."""
        if not self.local:
            raise ValueError(f"Cannot replace segmentation owned by another project: {self.archive}")
        if osp.lexists(self.archive):
            require_mask_store(self.archive)
        if osp.lexists(self.folder):
            require_mask_store(self.folder)

    def remove_leftovers(self):
        """Snakemake removes the declared ZIP before rerunning step 1."""
        self.validate_existing_masks()
        if osp.isdir(self.folder):
            logging.warning(f"Removing previous unzipped segmentation at {self.folder} before re-running segmentation. "
                            f"Snakemake may rerun downstream jobs once more when their recorded inputs change. "
                            f"To ignore input changes use --rerun-triggers mtime params software-env code")
            shutil.rmtree(self.folder)
        if osp.exists(self.archive + '.partial'):
            os.remove(self.archive + '.partial')
        if osp.isdir(self.folder + '.partial'):
            shutil.rmtree(self.folder + '.partial')


def optional_segmentation_inputs(project_config):
    """Alternative workflows can run behavior with no segmentation config."""
    try:
        outputs = SegmentationOutputs(project_config)
    except FileNotFoundError as exc:
        message = f"Missing segmentation configuration: {exc}"

        def missing_config(wildcards):
            raise ValueError(message)

        return None, [], missing_config
    return outputs, outputs.masks_input(), outputs.metadata

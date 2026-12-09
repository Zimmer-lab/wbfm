import logging
import os
import os.path as osp
import shutil
from datetime import datetime
from pathlib import Path

from wbfm.utils.external.utils_zarr import get_unzipped_zarr_path, get_zipped_zarr_path


def get_output_fnames(video_path, output_folder, mask_fname, metadata_fname):
    if output_folder is None:
        output_folder = osp.split(video_path)[0]
        subfolder = datetime.now().strftime("%Y_%m_%d-%I_%M_%p")
        output_folder = osp.join(output_folder, subfolder)
        Path(output_folder).mkdir(parents=True, exist_ok=True)
    else:
        output_folder = output_folder

    # Actual masks
    if mask_fname is None:
        fname = 'masks.zarr'
        mask_fname = osp.join(output_folder, fname)

    # Metadata
    if metadata_fname is None:
        fname = 'metadata.pickle'
        metadata_fname = osp.join(output_folder, fname)

    return mask_fname, metadata_fname


class SegmentationOutputs:
    """The files that step 1 publishes and the project Snakefiles track."""

    def __init__(self, project_config):
        seg = project_config.get_segmentation_config()
        mask, metadata = get_output_fnames(None, seg.config.get('output_folder') or '1-segmentation',
                                           seg.config.get('output_masks'), seg.config.get('output_metadata'))
        mask = seg.resolve_output_path(mask)
        self.folder = get_unzipped_zarr_path(mask)
        self.archive = get_zipped_zarr_path(mask)
        self.metadata = seg.resolve_output_path(metadata)
        # A copied project can read another project's segmentation. Declaring those paths as
        # outputs would let Snakemake delete the owner's data before the step-1 script starts.
        root = Path(project_config.project_dir).resolve()
        paths = (seg.absolute_self_path, self.folder, self.archive, self.metadata)
        self.local = all(root in Path(p).resolve().parents and not osp.islink(p) for p in paths)

    def masks_input(self):
        if not osp.isfile(self.archive) and osp.isdir(self.folder) and osp.isfile(self.metadata):
            # Step 1 can replace a local legacy folder mid-run. Its metadata is already an
            # input of these rules and orders them after the producer in either storage format.
            return [] if self.local else [self.folder]
        return [self.archive]

    def remove_leftovers(self):
        """Snakemake removes the declared ZIP before rerunning step 1."""
        if osp.isdir(self.folder):
            logging.warning(f"Removing previous unzipped segmentation at {self.folder} before re-running segmentation. "
                            f"Snakemake may rerun downstream jobs once more when their recorded inputs change. "
                            f"To ignore input changes use --rerun-triggers mtime params software-env code")
            shutil.rmtree(self.folder)
        if osp.exists(self.archive + '.partial'):
            os.remove(self.archive + '.partial')
        if osp.isdir(self.folder + '.partial'):
            shutil.rmtree(self.folder + '.partial')

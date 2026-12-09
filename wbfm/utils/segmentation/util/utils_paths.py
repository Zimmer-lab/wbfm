import logging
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


def is_project_output(path, root):
    """A writable output must be inside root without crossing into a nested project."""
    if osp.islink(path):
        return False
    for parent in Path(path).resolve().parents:
        if parent == root:
            return True
        if (parent / 'project_config.yaml').is_file():
            return False
    return False


def check_preprocessed_paths(project, mask, metadata, preprocessing=None):
    """Step 1 must never replace a fluorescence channel, even if it looks like a mask array."""
    if preprocessing is None:
        try:
            preprocessing = project.get_preprocessing_config()
        except FileNotFoundError:
            pass  # Older projects keep the channel paths in project_config.yaml.
    outputs = {osp.realpath(p) for p in (get_unzipped_zarr_path(mask), get_zipped_zarr_path(mask), metadata)}
    for channel in ('red', 'green'):
        path = preprocessing and preprocessing.resolve_relative_path_from_config(f'preprocessed_{channel}_fname')
        path = path or project.resolve_relative_path_from_config(f'preprocessed_{channel}')
        if path and osp.realpath(path) in outputs:
            raise ValueError(f"Refusing to overwrite preprocessed {channel} data at {path}")


def require_configured_mask_folder(configured_mask, folder):
    if osp.realpath(configured_mask) != osp.realpath(folder):
        raise ValueError(f"Refusing to remove {folder}: the configured mask store is {configured_mask}")
    require_mask_store(folder)


def require_archived_mask_leftover(folder, archive):
    """A crash during rmtree can leave any subset of the configured ZIP's files."""
    root = Path(folder)
    error = f"Refusing to remove {folder}: its contents differ from the configured mask store {archive}"
    if root.is_symlink() or not root.is_dir():
        raise ValueError(error)
    with zarr.ZipStore(archive, mode='r') as store:
        for path in root.rglob('*'):
            if path.is_symlink():
                raise ValueError(error)
            if path.is_dir():
                continue
            key = path.relative_to(root).as_posix()
            if not path.is_file() or key not in store or path.read_bytes() != store[key]:
                raise ValueError(error)


class SegmentationOutputs:
    """The files that step 1 publishes and the project Snakefiles track."""

    def __init__(self, project_config, *, validate_existing=True):
        self.project = project_config
        self.seg = project_config.get_segmentation_config()
        self.mask, self.metadata = resolve_segmentation_output_paths(self.seg)
        self.folder = get_unzipped_zarr_path(self.mask)
        self.archive = get_zipped_zarr_path(self.mask)
        # Older project copies lack the job preflight. Protect the file they declare as output.
        if validate_existing and osp.lexists(self.archive) and self.local:
            require_mask_store(self.archive)

    @property
    def local(self):
        # A copied project can read another project's segmentation. Snakemake may only delete
        # outputs owned by this project, both at rule declaration and when step 1 actually runs.
        root = Path(self.project.project_dir).resolve()
        paths = (self.seg.absolute_self_path, self.folder, self.archive, self.metadata)
        return Path(self.seg.project_dir).resolve() == root and all(is_project_output(p, root) for p in paths)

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
        check_preprocessed_paths(self.project, self.mask, self.metadata)
        if osp.lexists(self.archive):
            require_mask_store(self.archive)
        if osp.lexists(self.folder):
            if osp.isfile(self.archive) and osp.realpath(self.mask) == osp.realpath(self.archive):
                # Step 1 died after publishing the ZIP but before deleting its folder (e.g. --rerun-incomplete)
                require_archived_mask_leftover(self.folder, self.archive)
            else:
                require_configured_mask_folder(self.mask, self.folder)

    def remove_leftovers(self):
        """Snakemake removes the declared ZIP before rerunning step 1."""
        self.validate_existing_masks()
        if osp.isdir(self.folder):
            logging.warning(f"Removing previous unzipped segmentation at {self.folder} before re-running segmentation. "
                            f"Snakemake may rerun downstream jobs once more when their recorded inputs change. "
                            f"To ignore input changes use --rerun-triggers mtime params software-env code")
            shutil.rmtree(self.folder)
        remove_interrupted_zip_staging(self.archive)


def remove_interrupted_zip_staging(archive):
    """
    Remove staging directories that zip_raw_data_zarr / unzip_zarr leave behind when a job is killed (e.g. a SLURM
    timeout). Only directories named for this archive whose single entry is the partial payload are removed; one
    Snakemake controller per project means no other job is (un)zipping the same archive meanwhile.
    """
    archive = Path(archive)
    parent = archive.parent
    if not parent.is_dir():
        return
    entries = {f'.wbfm-zip-{archive.name}': archive.name,
               f'.wbfm-unzip-{Path(get_unzipped_zarr_path(archive)).name}': 'store'}
    for stage in parent.iterdir():
        entry = entries.get(stage.name.rpartition('-')[0])
        if entry is None or stage.is_symlink() or not stage.is_dir():
            continue
        if [p.name for p in stage.iterdir()] != [entry]:
            continue
        logging.warning(f"Removing staging folder left by an interrupted (un)zip: {stage}")
        shutil.rmtree(stage)


def optional_segmentation_inputs(project_config, *, validate_existing=True):
    """Alternative workflows can run behavior with no segmentation config."""
    try:
        outputs = SegmentationOutputs(project_config, validate_existing=validate_existing)
    except (FileNotFoundError, PermissionError) as exc:
        message = f"Missing segmentation configuration: {exc}"

        def missing_config(wildcards):
            raise ValueError(message)

        return None, [], missing_config
    return outputs, outputs.masks_input(), outputs.metadata

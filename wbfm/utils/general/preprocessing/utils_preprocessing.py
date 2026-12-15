import concurrent
import concurrent.futures
import copy
import dataclasses
import hashlib
import logging
import os
import pickle
import re
from contextlib import contextmanager, nullcontext
from pathlib import Path
import threading
from dataclasses import dataclass, field
from typing import List, Optional
from skimage.transform import resize

from imutils import MicroscopeDataReader
from methodtools import lru_cache

import dask.array as da
import numpy as np
import zarr
from backports.cached_property import cached_property
from ruamel.yaml import YAML
from scipy import ndimage as ndi
from tifffile import tifffile
from tqdm.auto import tqdm
from types import SimpleNamespace

from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore
from wbfm.utils.external.custom_errors import MustBeFiniteError, TiffFormatError, BackgroundSubtractionError
from wbfm.utils.general.preprocessing.deconvolution import ImageScaler, CustomPSF, sharpen_volume_using_dog, \
    sharpen_volume_using_bilateral
from wbfm.utils.external.utils_rigid_alignment import align_stack_to_middle_slice, \
    cumulative_alignment_of_stack, apply_alignment_matrix_to_stack, calculate_alignment_matrix_two_stacks, \
    estimate_camera_alignment_tiles, check_camera_alignment, CameraAlignmentFitError
from wbfm.utils.projects.project_config_classes import ModularProjectConfig, ConfigFileWithProjectContext
from wbfm.utils.general.utils_filenames import add_name_suffix, find_background_in_channel_folder, \
    get_single_channel_background_fname, is_behavior_folder_name, raw_channel_index_from_fname, warn_missing_background
from wbfm.utils.external.utils_yaml import edit_config
from wbfm.utils.general.video_and_data_conversion.import_video_as_array import get_single_volume
from wbfm.utils.projects.utils_project import RawFluorescenceData


@contextmanager
def preprocessing_lock(cfg, *, write=False):
    """Lock the existing YAML, which edit_config updates in place. Borrowers need only read access."""
    if cfg is None or not cfg.has_valid_self_path:
        yield  # Standalone arrays and NWB handles have no project outputs.
        return
    path = Path(cfg.get_preprocessing_config_filename()).resolve()
    with path.open('r+b' if write else 'rb') as stream:
        try:
            if os.name == 'nt':
                import msvcrt
                # Windows byte locks are mandatory. Serialize access well past the end of the YAML.
                stream.seek(1 << 30)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                mode = fcntl.LOCK_EX if write else fcntl.LOCK_SH
                fcntl.flock(stream, mode | fcntl.LOCK_NB)
        except (BlockingIOError, PermissionError) as error:
            raise RuntimeError(f"Another preprocessing write or video read is in progress for {path}") from error
        yield path


@contextmanager
def preprocessing_writer(cfg, settings=None):
    """Keep the same exclusive lock from reading the project settings through publishing the videos."""
    with preprocessing_lock(cfg, write=True) as path:
        if settings is None or path is None:
            yield
            return
        # Explicit settings can outlive a different writer. Alpha and path updates write the entire YAML.
        if settings.cfg_project is None:
            settings.cfg_project = cfg
        elif Path(settings.cfg_project.get_preprocessing_config_filename()).resolve() != path:
            raise ValueError(f"Preprocessing settings belong to a different project than {path}")
        current = cfg.get_preprocessing_config()
        cached = settings.cfg_preprocessing.config if settings.cfg_preprocessing is not None else {}
        # Keep explicit overrides, but never let a stale selection overwrite a newer one.
        changed = {}
        for channel, _ in settings._channels():
            key = f'background_fname_{channel}'
            previous, selected = cached.get(key), current.config.get(key)
            if selected == previous:
                continue
            if getattr(settings, key) not in (previous, selected):
                raise BackgroundSubtractionError(f"{key} changed on disk and in memory. Reload preprocessing settings "
                                                 "before selecting backgrounds again")
            changed[key] = selected
        if changed:
            for key, selected in changed.items():
                setattr(settings, key, selected)
            settings._clear_cached_backgrounds()
        settings.cfg_preprocessing = current
        # Even a recording at the same path can change between direct writes.
        settings._backgrounds_validated = False
        requested = settings.do_background_subtraction
        try:
            yield
        finally:
            settings._backgrounds_validated = False
            settings.do_background_subtraction = requested


def read_background(background_fname, num_frames, num_slices) -> List[np.ndarray]:
    """
    The first num_frames volumes (z, y, x) of a background recording: a .btf file (num_slices planes per volume) or an
    NDTiff folder. Raises BackgroundSubtractionError (with the path) if it is missing, unreadable or empty
    """
    try:
        if background_fname is None or not Path(background_fname).exists():
            raise BackgroundSubtractionError(f"the background {background_fname} does not exist")
        if Path(background_fname).is_dir():
            background_video_list = _read_ndtiff_background_volumes(background_fname, num_frames)
        else:
            background_video_list = []
            with tifffile.TiffFile(background_fname) as background_tiff:
                for i in tqdm(range(num_frames)):
                    try:
                        background_volume = get_single_volume(background_tiff, i, num_slices, dtype='uint16')
                    except IndexError:
                        # Short recordings are valid only if the last volume is complete.
                        if len(background_tiff.pages) > i * num_slices:
                            raise BackgroundSubtractionError(f"incomplete BigTIFF background {background_fname} "
                                                             f"at volume {i}")
                        break
                    background_video_list.append(background_volume)
    except BackgroundSubtractionError:
        raise
    except Exception as e:
        # E.g. ndstorage raises a plain Exception for an empty NDTiff.index, struct.error for a truncated one
        raise BackgroundSubtractionError(f"could not read the background {background_fname} ({e!r})") from e
    if len(background_video_list) == 0:
        raise BackgroundSubtractionError(f"the background {background_fname} has no volumes")
    logging.info(f"Read background of shape: {background_video_list[0].shape} ({len(background_video_list)} volumes)")
    return background_video_list


def _read_ndtiff_background_volumes(background_folder, num_frames) -> List[np.ndarray]:
    """Read by indexed coordinates. ndstorage's as_array() fills missing images with zeros."""
    from ndstorage import Dataset

    with Dataset(str(background_folder)) as dataset:
        axes = dataset.axes
        unknown = set(axes) - {'time', 'z', 'position', 'channel'}
        if unknown:
            raise BackgroundSubtractionError(f"unsupported axes {sorted(unknown)} in NDTiff background "
                                             f"{background_folder}")
        fixed = {}
        for axis in ('position', 'channel'):
            if axis in axes:
                if len(axes[axis]) != 1:
                    raise BackgroundSubtractionError(f"expected one {axis} in NDTiff background {background_folder}, "
                                                     f"got {len(axes[axis])}")
                fixed[axis] = next(iter(axes[axis]))

        # An omitted time or z axis means one volume or one plane. None omits the coordinate in ndstorage.
        times = sorted(axes.get('time', [None]))
        planes = sorted(axes.get('z', [None]))
        volumes = []
        for i, t in enumerate(times):
            images = []
            for z in planes:
                if not dataset.has_image(time=t, z=z, **fixed):
                    raise BackgroundSubtractionError(f"incomplete NDTiff background {background_folder}: "
                                                     f"missing image at time={t}, z={z}")
                if i < num_frames:
                    images.append(dataset.read_image(time=t, z=z, **fixed))
            if images:
                volumes.append(np.asarray(images, dtype='uint16'))
        return volumes


def is_background_channel_folder(name: str, channel_index: int) -> bool:
    """
    A subfolder of the day's background folder with the background of raw channel channel_index (0: red, 1: green, as
    for the raw data); behavior (BH) folders are not
    Examples: 2022-11-27_17-55_background_Ch0 (.btf inside), 2025-06-18_16-06_background_Ch0 (NDTiff),
    background-channel-0
    """
    if is_behavior_folder_name(name) or 'background' not in name:
        return False
    # Two-channel projects also allow _Ch<i> before 'background'. Require the complete index in either layout.
    return re.search(rf'(?:_Ch|background-channel-){channel_index}(?!\d)', name) is not None


def find_background_for_channel(folder_for_background, channel_index: int, *,
                                on_missing=warn_missing_background) -> Optional[str]:
    """The background (.btf file or NDTiff folder) of raw channel channel_index in the day's background folder.
    Report a missing recording and raise BackgroundSubtractionError for multiple recordings."""
    folder_for_background = Path(folder_for_background)
    if not folder_for_background.exists():
        return on_missing(f"no background folder {folder_for_background}")
    candidates = [s for s in sorted(folder_for_background.iterdir())
                  if s.is_dir() and is_background_channel_folder(s.name, channel_index)]
    if not candidates:
        return on_missing(f"no Ch{channel_index} background folder in {folder_for_background}")
    found = [f for f in (find_background_in_channel_folder(s) for s in candidates) if f is not None]
    if not found:
        return on_missing(f"no Ch{channel_index} background file (.btf) or NDTiff recording in "
                          f"{[str(s) for s in candidates]}")
    if len(found) > 1:
        raise BackgroundSubtractionError(f"{len(found)} Ch{channel_index} backgrounds in {folder_for_background}: "
                                         f"{found}; choose one with background_fname_red / background_fname_green")
    return found[0]


@dataclass
class PreprocessingSettings(RawFluorescenceData):
    """
    Holds settings that will be applied to a video (.tiff or .btf)

    Designed to be used with the ReferenceFrame class
    """

    # Path to bounding boxes
    bounding_boxes_fname: str = None

    # Plane removal, especially flyback
    raw_number_of_planes: int = None
    starting_plane: int = None
    rescale_to_target_z: int = None

    # Filtering
    do_filtering: bool = False
    filter_opt: List = field(default_factory=lambda: {'high_freq': 2.0, 'low_freq': 5000.0})

    # Requested in the config. Missing recordings disable subtraction for this run only, with a warning.
    # background_subtraction_applied: written by the preprocessing step, whether the saved preprocessed data had the
    # background subtracted (None: preprocessed before this was recorded, i.e. before 2026-12, so not subtracted; or a
    # preprocessing run that did not finish)
    do_background_subtraction: bool = True
    background_fname_red: str = None
    background_fname_green: str = None
    background_subtraction_applied: bool = None
    background_offsets: dict = None
    # Only set when the raw handles are an already calibrated NWB CalciumImageSeries.
    _raw_background_offsets: dict = None
    red_background_fingerprint: dict = None
    # Set by prepare_background_subtraction for the current run; the offset each loaded background keeps
    _backgrounds_validated: bool = False
    _background_offset_kept: dict = field(default_factory=dict)

    reset_background: bool = True
    reset_background_per_pixel: int = 75

    # Mini max
    do_mini_max_projection: bool = False
    mini_max_size: int = 3

    # Mirroring, usually between green and red channels
    do_mirroring: bool = False

    # Rigid alignment (slices to each other)
    do_rigid_alignment: bool = False

    # Rigid alignment (green to red channel)
    # camera_alignment_method: 'data' (default): a similarity transform (rotation, scale, translation) fit with RANSAC
    #   to local tile shifts between max projections of the two channels (estimate_camera_alignment_tiles), checked
    #   against bounds (camera_alignment_qc; a warning if it fails them); 'data_ecc': the previous method, one ECC fit
    #   of a full affine model (gauss_filt_sigma, max_project_across_time apply only to it); 'dots' / 'grid':
    #   calibration recordings
    align_green_red_cameras: bool = True
    camera_alignment_method: str = 'data'
    _camera_alignment_matrix: np.array = None
    path_to_camera_alignment_matrix: str = None
    gauss_filt_sigma: float = None
    max_project_across_time: bool = True
    camera_alignment_qc: dict = field(default_factory=dict)

    # Deconvolution and other things (experimental)
    do_deconvolution: bool = False
    do_sharpening: bool = False
    do_sharpening_bilateral: bool = False

    sharpening_kwargs: dict = field(default_factory=dict)

    # Datatypes and scaling
    initial_dtype: str = 'uint16'  # Filtering etc. will act on this
    final_dtype: str = 'uint16'
    uint8_only_for_opencv: bool = True
    alpha: float = 0.15  # Deprecated

    alpha_red: float = None
    alpha_green: float = None

    # For updating self on disk
    cfg_preprocessing: ConfigFileWithProjectContext = None
    cfg_project: ModularProjectConfig = None

    # Load results of a separate preprocessing step, if available
    to_save_warp_matrices: bool = True
    to_use_previous_warp_matrices: bool = False
    path_to_previous_warp_matrices: str = None  # This file may not exist, and will be written the first time

    # Temporary variable to store warp matrices across time
    all_warp_matrices: dict = field(default_factory=dict)

    # Final output (preprocessed data)
    preprocessed_red_fname: str = None
    preprocessed_green_fname: str = None

    verbose: int = 0

    def __post_init__(self):
        if not self.alpha_is_ready:
            if self.cfg_preprocessing is not None:
                self.cfg_preprocessing.logger.warning("Alpha is not set in the yaml; will have to be calculated from data")

    @property
    def is_single_channel(self) -> bool:
        """
        True if the project has only one fluorescence channel (see ModularProjectConfig.is_single_channel)

        In that case the one channel is processed as 'red', and the red and green keys (background, alpha, preprocessed
        data) hold the same values
        """
        if self.cfg_project is None:
            return False
        return self.cfg_project.is_single_channel

    def prepare_background_subtraction(self, do_background_subtraction: bool = None, *, cfg_preprocessing=None,
                                       videos=None, _writer_locked=False):
        """
        Before preprocessing: sets do_background_subtraction (None: the value in the preprocessing config, default
        True) and, if it is on, finds, loads and validates the backgrounds of both channels against the raw data.

        Search the day's background folder only for channels without a configured recording. If any are absent,
        warn and skip subtraction for both channels. Ambiguous or invalid recordings and missing configured paths
        raise BackgroundSubtractionError before writing output.

        Note: the settings object cached by ModularProjectConfig.get_preprocessing_class may have been created by a
        reader with background subtraction off (e.g. ProjectData.load_final_project_data). Config-driven runs pass
        the current preprocessing config so edits since the reader was opened are also respected.
        """
        if cfg_preprocessing is not None:
            self.cfg_preprocessing = cfg_preprocessing
            for key in ('background_fname_red', 'background_fname_green', 'reset_background',
                        'reset_background_per_pixel', 'background_subtraction_applied', 'background_offsets',
                        'red_background_fingerprint'):
                setattr(self, key, cfg_preprocessing.config.get(key, getattr(PreprocessingSettings, key)))
        if do_background_subtraction is None:
            config = self.cfg_preprocessing.config if self.cfg_preprocessing is not None else {}
            do_background_subtraction = config.get('do_background_subtraction', True)
        if not isinstance(do_background_subtraction, bool):
            raise BackgroundSubtractionError("do_background_subtraction must be true or false")
        self.do_background_subtraction = do_background_subtraction
        self._clear_cached_backgrounds()
        if not do_background_subtraction:
            logging.info("Background subtraction is off (do_background_subtraction: false)")
            return
        try:
            if not self._resolve_background_files(validate=True, videos=videos):
                return
        except BackgroundSubtractionError:
            raise
        except Exception as e:
            # Raw reader errors can also surface lazily while sampling volumes for the brightness check.
            raise BackgroundSubtractionError(f"could not validate backgrounds {self.background_fname_red}, "
                                             f"{self.background_fname_green} against the raw data ({e!r})") from e
        self._save_background_filenames(writer_locked=_writer_locked)
        self._backgrounds_validated = True

    def _channels(self):
        return [('red', True)] if self.is_single_channel else [('red', True), ('green', False)]

    def background_settings_for_run(self):
        """Snapshot the validated offsets and the exact red correction independently of editable config keys."""
        offsets = self._raw_background_offsets
        if self.do_background_subtraction:
            offsets = {channel: self._background_offset_kept[self.get_background_fname(channel)]
                       for channel in ('red', 'green')}
        elif offsets is not None and self.is_single_channel:
            offsets = dict.fromkeys(('red', 'green'), offsets['red'])
        fingerprint = dict(applied=self.do_background_subtraction,
                           filename=self.background_fname_red if self.do_background_subtraction else None,
                           reset_background=self.reset_background,
                           reset_background_per_pixel=self.reset_background_per_pixel,
                           retained_offset=offsets['red'] if offsets else None,
                           # A recording can also be replaced in place.
                           image_sha256=hashlib.sha256(self.background_red.tobytes()).hexdigest()
                           if self.do_background_subtraction else None)
        return offsets, fingerprint

    @property
    def incomplete_marker(self):
        # A separate marker is also visible to readers that cached the config before an overwrite.
        return Path(self.cfg_preprocessing.absolute_self_path).with_suffix('.incomplete')

    def record_background_subtraction(self, applied, offsets=None, fingerprint=None):
        """Keep reader-cached settings and the on-disk record of the saved volumes in sync."""
        if applied is None:
            self.incomplete_marker.touch()
        self.background_subtraction_applied = applied
        self.background_offsets = offsets
        self.red_background_fingerprint = fingerprint
        self.cfg_preprocessing.config.update(background_subtraction_applied=applied, background_offsets=offsets,
                                             red_background_fingerprint=fingerprint)
        self.cfg_preprocessing.update_self_on_disk(raise_error_if_failed=True)
        if applied is not None:
            # Only a complete preprocessing run can publish the pair and its calibration.
            self.incomplete_marker.unlink()

    def invalidate_if_overwriting_channel(self, out_fname, *, replacing_channel=False):
        """A direct write cannot certify the background or alignment of the pair."""
        if self.cfg_project is None or self.incomplete_marker.exists():
            return
        target = Path(out_fname).resolve()
        for red in (True, False):
            published = self.get_path_to_preprocessed_data(red_not_green=red)
            if replacing_channel or (published and Path(published).resolve() == target):
                self.record_background_subtraction(None)
                logging.warning(f"Writing {target}. Run preprocessing to publish both channels together.")
                return

    def validate_backgrounds_against_data(self, num_volumes: int = 3, *, videos=None):
        """
        Use the supplied videos by channel, opening the project recording only for other channels.
        Raises BackgroundSubtractionError unless each available background has the shape of the raw volumes and is not
        brighter than the data's empty pixels: after subtracting it, the 5th percentile of a few raw volumes (most of
        the field of view is empty) should be near the offset that the background keeps (reset_background_per_pixel,
        or 0 if reset_background is false). A background recorded under other conditions (e.g. the barlow test data:
        its green background is ~85 counts brighter than the recording's empty pixels) would push most of the data to
        0, and the traces' per-voxel subtraction of reset_background_per_pixel below 0
        """
        for which_channel, red_not_green in self._channels():
            if self.cfg_project is None and videos is not None and which_channel not in videos:
                continue  # Standalone batches supply only the channel being written.
            fname = self.get_background_fname(which_channel)
            if fname is None:
                continue  # Discovery reports missing channels after checking all available recordings.
            background = self.get_background(which_channel)
            try:
                if videos is not None and which_channel in videos:
                    video = videos[which_channel]
                else:
                    video = self.open_raw_data_as_4d_dask(red_not_green=red_not_green)
            except FileNotFoundError as e:
                video, error = None, e
            else:
                error = None
            if video is None:
                raise BackgroundSubtractionError(f"could not open the {which_channel} raw data to check the background "
                                                 f"{fname} against it ({error!r})")
            if tuple(background.shape) != tuple(video.shape[-2:]):
                raise BackgroundSubtractionError(f"the {which_channel} background {fname} has shape "
                                                 f"{background.shape}, which does not match the raw volumes "
                                                 f"{tuple(video.shape)}")
            ts = np.unique(np.linspace(0, video.shape[0] - 1, num_volumes + 2).astype(int)[1:-1])
            levels = []
            for t in ts:
                # perform_preprocessing discards flyback planes before subtracting the background.
                vol = np.asarray(video[t, self.starting_plane:])
                if not np.any(vol):
                    continue  # Empty (dropped) volume
                levels.append(np.percentile(vol[:, ::4, ::4].astype(float) - background[::4, ::4].astype(float), 5))
            if not levels:
                raise BackgroundSubtractionError(f"the sampled {which_channel} raw volumes {ts.tolist()} are empty; "
                                                 f"can not check the background {fname} against them")
            level = float(np.median(levels))
            kept = self._background_offset_kept[fname]
            min_level = kept - max(kept / 2, 10)
            if level < min_level:
                raise BackgroundSubtractionError(
                    f"the {which_channel} background {fname} is brighter than the empty pixels of the data: after "
                    f"subtracting it, their level (5th percentile) would be {level:.0f}, instead of about {kept:.0f} "
                    f"(the offset the background keeps; minimum {min_level:.0f}). Was it recorded under other "
                    f"conditions?")
            logging.info(f"The {which_channel} background matches the data (empty pixels at {level:.0f} after "
                         f"subtracting it; expected about {kept:.0f})")

    def get_background_fname(self, which_channel: str):
        return self.background_fname_red if which_channel == 'red' else self.background_fname_green

    def _clear_cached_backgrounds(self):
        # A background read before its filename was set is cached as None
        self._backgrounds_validated = False
        self.__dict__.pop('background_red', None)
        self.__dict__.pop('background_green', None)
        self._background_offset_kept.clear()

    def get_background(self, which_channel: str):
        """The background image (2d, already reduced by reset_background_per_pixel) for this channel, or None if
        background subtraction is off"""
        if not self.do_background_subtraction:
            return None
        if which_channel == 'red':
            return self.background_red
        elif which_channel == 'green':
            return self.background_green
        raise NotImplementedError(f"Unrecognized channel: {which_channel}")

    def check_background_for_volumes(self, which_channel: str, volume_shape, *, video=None,
                                     _writer_locked=False) -> bool:
        """
        Before preprocessing all volumes of a channel (before any output is written, and before the threads): if
        background subtraction is on, makes sure the backgrounds were validated for this run (for a project:
        prepare_background_subtraction, which warns on absence and raises for invalid recordings), and that this
        channel's background fits volumes of volume_shape (z, y, x)

        Returns whether the background will be subtracted
        """
        if self.do_background_subtraction and not self._backgrounds_validated:
            channel = 'red' if self.is_single_channel else which_channel
            videos = {channel: video} if video is not None else None
            if self.cfg_project is not None:
                self.prepare_background_subtraction(True, videos=videos, _writer_locked=_writer_locked)
            elif videos is not None and self.get_background_fname(channel) is not None:
                self.validate_backgrounds_against_data(videos=videos)
        if not self.do_background_subtraction:
            logging.info(f"Background subtraction is off for channel {which_channel}")
            return False
        background = self._background_for_volume(which_channel, volume_shape)
        if background is None:
            return False
        logging.info(f"Subtracting the {which_channel} background (mean {np.mean(background):.1f}, min "
                     f"{np.min(background)}) from every volume")
        return True

    def _background_for_volume(self, which_channel, volume_shape):
        background = self.get_background(which_channel)
        if background is None:
            # A standalone caller may supply a path on the next call. Do not cache the failed lookup.
            self.__dict__.pop(f'background_{which_channel}', None)
            warn_missing_background(f"no {which_channel} background supplied (background_fname_{which_channel} "
                                    "is unset)")
        elif tuple(background.shape) != tuple(volume_shape[-2:]):
            raise BackgroundSubtractionError(f"the {which_channel} background has shape {background.shape}, which "
                                             f"does not match the volumes {tuple(volume_shape)}")
        return background

    @cached_property
    def deconvolution_scaler(self):
        return ImageScaler(self.reset_background_per_pixel)

    @cached_property
    def psf(self):
        return CustomPSF()

    @cached_property
    def background_red(self):
        if self.background_fname_red is None:
            return None
        return self.load_background(self.background_fname_red)

    @cached_property
    def background_green(self):
        if self.is_single_channel:
            return self.background_red
        if self.background_fname_green is None:
            return None
        return self.load_background(self.background_fname_green)

    def find_background_files_from_raw_data_path(self, force_search=False):
        """
        Finds the backgrounds in the background folder of the recording day (next to the raw data folder; see
        ModularProjectConfig.get_folder_with_background) and saves their names in the preprocessing config.
        Each background is a .btf file in a <...>background<...>_Ch<i>
        subfolder, or that subfolder itself if it is an NDTiff recording

        Single-channel projects use one background for both channels. A dormant Ch1 selection stays on disk.

        Warns if a background is missing. Ambiguous recordings raise BackgroundSubtractionError.
        """
        self._clear_cached_backgrounds()
        if self._resolve_background_files(force_search):
            self._save_background_filenames()

    def _resolve_background_files(self, force_search=False, *, validate=False, videos=None) -> bool:
        # Leave explicit paths for read_background to validate, even if discovery fails on the other channel.
        names = {channel: None if force_search else self.get_background_fname(channel)
                 for channel, _ in self._channels()}
        try:
            missing = self._discover_background_files(names) if None in names.values() else []
        except OSError as e:
            raise BackgroundSubtractionError(f"could not search for backgrounds ({e})") from e
        previous = self.background_fname_red, self.background_fname_green
        self.background_fname_red = names['red']
        self.background_fname_green = names.get('green', names['red'])
        if validate:
            self.validate_backgrounds_against_data(videos=videos)
        if missing:
            warn_missing_background("\n".join(missing))
            self.do_background_subtraction = False
            self.background_fname_red, self.background_fname_green = previous
            self._clear_cached_backgrounds()
            return False
        return True

    def _discover_background_files(self, names):
        """Fill unset paths and collect missing recordings for one warning after validation."""
        if self.cfg_project is None:
            return [f"no {channel} background configured and no project to search for it"
                    for channel, path in names.items() if path is None]
        if self._raw_red_data is not None and self.cfg_project.get_raw_data_fname(True)[0] is None:
            return ["The NWB input has no raw channel folder to search for a background recording."]
        # An unknown channel is an error even when the day's background folder is absent.
        indices = {channel: self._single_channel_raw_index(red) for channel, red in self._channels()
                   if names[channel] is None}
        try:
            folder = self.cfg_project.get_folder_with_background()
        except FileNotFoundError as e:
            return [str(e)]
        missing = []
        lookup = get_single_channel_background_fname if self.is_single_channel else find_background_for_channel
        for channel, index in indices.items():
            names[channel] = lookup(folder, index, on_missing=missing.append)
        return missing

    def _save_background_filenames(self, *, writer_locked=False):
        if self.cfg_preprocessing is None:
            return
        names = dict(background_fname_red=self.background_fname_red)
        # A two-camera project may temporarily use just Ch0. Only persist an alias for a shared raw file.
        if not self.is_single_channel or (
                self.cfg_preprocessing.config.get('background_fname_green') is None
                and self.cfg_project.get_raw_data_fname(True) == self.cfg_project.get_raw_data_fname(False)):
            names['background_fname_green'] = self.background_fname_green
        cached = self.cfg_preprocessing.config
        changes = {k: v for k, v in names.items() if cached.get(k) != v}
        if not changes:
            return
        # Discovery can run on a settings object cached before another step 0b published its outputs.
        with nullcontext() if writer_locked else preprocessing_lock(self.cfg_project, write=True):
            current = self.cfg_project.get_preprocessing_config()
            for key, value in changes.items():
                if current.config.get(key) not in (cached.get(key), value):
                    raise BackgroundSubtractionError(f"{key} changed during discovery. Reload preprocessing settings "
                                                     "before selecting backgrounds again")
            if any(current.config.get(k) != v for k, v in changes.items()):
                edit_config(current.absolute_self_path, changes, allow_new_creation=False)
                current.config.update(changes)
            cached.update(current.config)

    def _single_channel_raw_index(self, red_not_green=True) -> int:
        """Camera index for one background. Direct BigTIFFs can assign either camera to either color."""
        fname, is_btf = self.cfg_project.get_raw_data_fname(red_not_green=red_not_green)
        if not is_btf and not self.is_single_channel:
            return 0 if red_not_green else 1  # Two-channel NDTiff discovery fixes the channel order.
        index = raw_channel_index_from_fname(fname, is_btf) if fname is not None else None
        if index is None:
            raise BackgroundSubtractionError(f"cannot identify the background for raw channel {fname} because its "
                                             "name does not end in _Ch<i> or the file and folder indices disagree")
        return index

    def load_background(self, background_fname):
        """
        The mean image of the first 10 volumes of the background recording, minus reset_background_per_pixel (if
        reset_background; less if the background is darker than that somewhere), so that this offset is kept in the
        subtracted data. Raises BackgroundSubtractionError (with the path) if it can not be read
        """
        requested = self.reset_background_per_pixel
        if self.reset_background and (isinstance(requested, bool)
                                      or not isinstance(requested, (int, float, np.integer, np.floating))
                                      or not np.isfinite(requested) or requested < 0):
            raise BackgroundSubtractionError(f"reset_background_per_pixel must be finite and nonnegative, "
                                             f"got {requested!r}")
        num_frames = 10
        # Keep the configured name portable, resolving it only for the read (including mounted paths).
        path = background_fname
        if self.cfg_preprocessing is not None:
            path = self.cfg_preprocessing.resolve_relative_path(background_fname)
        background_video_list = read_background(path, num_frames, self.raw_number_of_planes)
        # Get a single image, because that's the physical camera
        background_video_mean = np.mean(np.mean(background_video_list, axis=0), axis=0)
        if self.reset_background:
            # Use whole counts for both the correction image and the level retained in the uint16 video.
            new_background = np.floor(min(self.reset_background_per_pixel, np.min(background_video_mean)))
            if new_background < self.reset_background_per_pixel:
                logging.warning(f"Requested background of {self.reset_background_per_pixel} counts exceeds the "
                                f"available whole counts. Keeping {new_background} instead.")
            background_video_mean -= new_background
        else:
            new_background = 0
        self._background_offset_kept[background_fname] = float(new_background)

        background_video_mean = background_video_mean.astype(self.initial_dtype)
        logging.info(f"Loaded background with mean: {np.mean(background_video_mean)}")

        return background_video_mean

    @property
    def alpha_is_ready(self):
        if self.is_single_channel:
            # Only one channel; the green alpha is a copy of the red one
            return self.alpha_red is not None
        if self.alpha_red is not None and self.alpha_green is not None:
            return True
        else:
            return False

    def calculate_alpha_from_data(self, video, which_channel='red', num_volumes_to_load=None):
        # Note that this doesn't take into account background subtraction
        # Note: dask isn't faster than just numpy, but manages memory much better
        logging.info(f"Calculating alpha from data for channel {which_channel}; may take ~2 minutes per video")
        if num_volumes_to_load is None:
            # Load the entire video; only really works with zarr
            current_max_value = da.from_zarr(video).max().compute()
            targeted_max_value = 254.0
        else:
            # Assumed to be tiff files; note that the stack axis doesn't matter
            # Requires setting an estimated maximum, to give clipping room
            this_dat = np.vstack([self.get_single_volume(video, i) for i in range(num_volumes_to_load)])
            current_max_value = np.max(this_dat)
            targeted_max_value = 200.0

        alpha = float(targeted_max_value / current_max_value)
        logging.info(f"Calculated alpha={alpha} for channel {which_channel}")

        if which_channel == 'red':
            self.alpha_red = alpha
            self.cfg_preprocessing.config['alpha_red'] = alpha
            if self.is_single_channel:
                # Same data under both names
                self.alpha_green = alpha
                self.cfg_preprocessing.config['alpha_green'] = alpha
        elif which_channel == 'green':
            self.alpha_green = alpha
            self.cfg_preprocessing.config['alpha_green'] = alpha

        self.cfg_preprocessing.update_self_on_disk()

    @staticmethod
    def load_from_yaml(fname, do_background_subtraction=None):
        with open(fname, 'r') as f:
            preprocessing_dict = YAML().load(f)
        if do_background_subtraction is not None:
            preprocessing_dict['do_background_subtraction'] = do_background_subtraction
        return PreprocessingSettings(**preprocessing_dict)

    @property
    def camera_alignment_matrix(self):
        if self._camera_alignment_matrix is None:
            return None
        else:
            return self._camera_alignment_matrix
        # warp_mat = get_precalculated_camera_alignment_matrix()

    def calculate_warp_mat(self, project_config):
        self.camera_alignment_qc = {}
        if self.is_single_channel:
            logging.info("Single-channel project; there is no camera alignment to calculate")
            self._camera_alignment_matrix = None
            return
        valid_methods = ['data', 'data_ecc', 'dots', 'grid']
        assert self.camera_alignment_method in valid_methods, \
            f"Invalid method found {self.camera_alignment_method}, must be one of {valid_methods}"
        if not self.align_green_red_cameras:
            logging.info("align_green_red_cameras is False; not calculating a camera alignment")
            return

        mirrored = False
        if project_config is not None:
            mirrored = bool(project_config.config.get('dataset_params', {}).get('red_and_green_mirrored', False))
        if self.camera_alignment_method == 'data':
            try:
                self.calculate_warp_mat_from_tiles(green_is_mirrored=mirrored)
            except CameraAlignmentFitError as e:
                # Too little common structure in the two channels (e.g. a very dim green): keep the pipeline running
                # with the previous method, but loudly
                logging.warning(f"CHECK THE CAMERA ALIGNMENT: the tile-based fit failed ({e}); falling back to the "
                                f"single ECC fit ('data_ecc'), which is not validated")
                self.calculate_warp_mat_from_btf_files(green_is_mirrored=mirrored)
                self.camera_alignment_qc = dict(problems=[f"tile-based fit failed ({e}); used 'data_ecc'"])
        elif self.camera_alignment_method == 'data_ecc':
            self.calculate_warp_mat_from_btf_files(green_is_mirrored=mirrored)
        elif self.camera_alignment_method == 'dots':
            self.calculate_warp_mat_from_dot_overlay(project_config)
        if self.camera_alignment_method == 'grid':
            self.calculate_warp_mat_from_grid_overlay(project_config)

        # Check basic validity
        if np.isnan(self.camera_alignment_matrix).any():
            raise MustBeFiniteError(self.camera_alignment_matrix)

    def calculate_warp_mat_from_dot_overlay(self, project_config):
        # Find calibration videos, if present
        red_btf_fname, green_btf_fname = project_config.get_red_and_green_dot_alignment_bigtiffs()
        if red_btf_fname is None or green_btf_fname is None:
            raise NotImplementedError("Tried to calculate alignment from dot overlay, but it wasn't found.")
            # self.calculate_warp_mat_from_data(project_data.red_data, project_data.green_data)
            # return

        green_align = tifffile.imread(green_btf_fname)
        red_align = tifffile.imread(red_btf_fname)

        warp_mat = calculate_alignment_matrix_two_stacks(red_align, green_align)

        # Save in this object
        self._camera_alignment_matrix = warp_mat

    def calculate_warp_mat_from_grid_overlay(self, project_config):
        # Find calibration videos, if present
        red_btf_fnames, green_btf_fnames = project_config.get_red_and_green_grid_alignment_bigtiffs()
        if red_btf_fnames is None or green_btf_fnames is None:
            raise NotImplementedError("Tried to calculate alignment from dot overlay, but it wasn't found.")

        red_align = None
        # The num_slices shouldn't matter too
        tiff_opt = dict(which_vol=0, num_slices=22, dtype='uint16')
        for fname in red_btf_fnames:
            if red_align is None:
                red_align = get_single_volume(fname, **tiff_opt)
            else:
                red_align += get_single_volume(fname, **tiff_opt)

        green_align = None
        for fname in green_btf_fnames:
            if green_align is None:
                green_align = get_single_volume(fname, **tiff_opt)
            else:
                green_align += get_single_volume(fname, **tiff_opt)

        warp_mat = calculate_alignment_matrix_two_stacks(red_align, green_align)

        # Save in this object
        self._camera_alignment_matrix = warp_mat

    def calculate_warp_mat_from_data(self, red_data, green_data):
        """
        Calculate a matrix for aligning two channels of data (designed to change second input matrix)

        Does NOT apply the matrix

        Parameters
        ----------
        red_data
        green_data

        Returns
        -------
        Nothing

        """
        # Get representative volumes (in theory) and max project
        tspan = np.arange(10, red_data.shape[0], 250, dtype=int)
        red_vol_subset = np.array([np.max(red_data[t], axis=0) for t in tspan])
        green_vol_subset = np.array([np.max(green_data[t], axis=0) for t in tspan])

        # Calculate (average over above volumes)
        warp_mat = calculate_alignment_matrix_two_stacks(red_vol_subset, green_vol_subset,
                                                         use_only_first_pair=False)

        # Save in this object
        self._camera_alignment_matrix = warp_mat

    def calculate_warp_mat_from_tiles(self, green_is_mirrored: bool = False, every_n_volumes: int = 50,
                                      max_volumes: int = 20):
        """
        Camera alignment from the data: max projections (over z) of up to max_volumes volumes, every every_n_volumes;
        local tile shifts between red and green, one similarity transform fit to all of them with RANSAC
        (estimate_camera_alignment_tiles). The green images are mirrored first if the green channel will be mirrored
        in preprocessing (red_and_green_mirrored), because the matrix is applied to the mirrored green volumes.

        The quality (rotation, scale, residual, inliers) is kept in camera_alignment_qc; a warning if it is outside
        the bounds of check_camera_alignment.
        """
        red_dat = self.open_raw_data_as_4d_dask(red_not_green=True)
        green_dat = self.open_raw_data_as_4d_dask(red_not_green=False)
        num_frames = red_dat.shape[0]
        tspan = np.arange(min(10, num_frames - 1), num_frames, every_n_volumes, dtype=int)[:max_volumes]
        red_mips = [np.asarray(np.max(red_dat[t], axis=0), dtype=np.float32) for t in tspan]
        green_mips = [np.asarray(np.max(green_dat[t], axis=0), dtype=np.float32) for t in tspan]
        if green_is_mirrored:
            green_mips = [np.flip(g, axis=-1) for g in green_mips]
        warp_mat, qc = estimate_camera_alignment_tiles(red_mips, green_mips)
        qc['volumes'] = [int(t) for t in tspan]
        qc['problems'] = check_camera_alignment(qc)
        self._camera_alignment_matrix = warp_mat
        self.camera_alignment_qc = qc
        msg = (f"Camera alignment (tiles): rotation {qc['rotation_deg']:.3f} deg, scale {qc['scale']:.4f}, "
               f"translation ({qc['translation_x']:.2f}, {qc['translation_y']:.2f}) px, residual median / p90 "
               f"{qc['residual_median_px']:.2f} / {qc['residual_p90_px']:.2f} px, {qc['n_tiles']} tiles "
               f"({100 * qc['inlier_fraction']:.0f}% inliers)")
        if qc['problems']:
            logging.warning(msg + "; CHECK THE ALIGNMENT: " + "; ".join(qc['problems']))
        else:
            logging.info(msg)

    def calculate_warp_mat_from_btf_files(self, green_is_mirrored: bool = False):
        """The previous camera alignment from the data (camera_alignment_method 'data_ecc'): one ECC fit of a full
        affine model to max projections; unvalidated, and pulled by content that differs between the channels.
        Green is mirrored first if it will be in preprocessing (the matrix is applied to the mirrored volume)"""
        # Directly read and subsample
        red_dat = self.open_raw_data_as_4d_dask(red_not_green=True)
        green_dat = self.open_raw_data_as_4d_dask(red_not_green=False)
        num_frames = red_dat.shape[0]

        tspan = np.arange(min(10, num_frames - 1), num_frames, 50, dtype=int)

        # Max project across z
        red_vol_subset = np.array(np.max(red_dat[tspan], axis=1))
        green_vol_subset = np.array(np.max(green_dat[tspan], axis=1))
        if green_is_mirrored:
            green_vol_subset = np.flip(green_vol_subset, axis=-1)

        if self.max_project_across_time:
            # Alignment is more stable for large misalignments if we max project across time as well as z
            red_vol_subset = [np.max(red_vol_subset, axis=0)]
            green_vol_subset = [np.max(green_vol_subset, axis=0)]

        # Calculate (average over above volumes)
        warp_mat = calculate_alignment_matrix_two_stacks(red_vol_subset, green_vol_subset,
                                                         use_only_first_pair=False,
                                                         gauss_filt_sigma=self.gauss_filt_sigma)

        # Save in this object
        self._camera_alignment_matrix = warp_mat

    def write_to_yaml(self, fname):
        edit_config(fname, dataclasses.asdict(self))

    def save_all_warp_matrices(self, save_per_volume=True):
        if save_per_volume:
            with open(self.path_to_previous_warp_matrices, 'wb') as f:
                pickle.dump(self.all_warp_matrices, f)
        if self.path_to_camera_alignment_matrix is not None:
            # Not set for single-channel projects, which have no camera alignment
            with open(self.path_to_camera_alignment_matrix, 'wb') as f:
                pickle.dump(self.camera_alignment_matrix, f)
            if self.camera_alignment_qc:
                p = Path(self.path_to_camera_alignment_matrix)
                qc_fname = p.with_name(p.stem + '_qc.yaml')
                with open(qc_fname, 'w') as f:
                    YAML().dump(dict(self.camera_alignment_qc), f)

    def load_all_warp_matrices(self):
        """
        Loads warp matrices from disk

        Note that if the same preprocessing_settings object is used to process multiple files, then this is not needed
        """
        with open(self.path_to_previous_warp_matrices, 'rb') as f:
            self.all_warp_matrices = pickle.load(f)

    def get_single_volume(self, video_dat_4d, i_time: int, num_slices=None):
        if num_slices is not None:
            raise NotImplementedError("Should set PreprocessingSettings.raw_number_of_planes")
        raw_volume = get_single_volume(video_dat_4d, i_time, self.raw_number_of_planes, dtype=self.initial_dtype)
        return raw_volume

    @lru_cache(maxsize=4)
    def _open_raw_data(self, red_not_green=True, actually_open=True, DEBUG=False) -> Optional[MicroscopeDataReader]:
        """
        Open the raw data file, which used to be a .btf file but is now an ndtiff folder

        Note: this returns a MicroscopeDataReader object, and the user should call .dask_array to get the data
            BUT: this is 6d, not 4d

        Parameters
        ----------
        red_not_green - if True, opens the red file, else the green file

        Returns
        -------

        """
        # First check filename style
        if self.cfg_project is not None:
            fname, is_btf = self.cfg_project.get_raw_data_fname(red_not_green)
        else:
            fname, is_btf = None, False

        # If not found, check if the data is directly loaded to this class
        if fname is None:
            if red_not_green and self._raw_red_data is not None:
                return SimpleNamespace(dask_array=self._raw_red_data)
            elif not red_not_green and self._raw_green_data is not None:
                return SimpleNamespace(dask_array=self._raw_green_data)
            else:
                raise FileNotFoundError("Could not find raw data file")

        # Open using the new DataReader
        if is_btf:
            z_slices = self.num_slices
            if z_slices is None:
                raise TiffFormatError("Could not find number of z slices in config file; "
                                      "Required if using .btf files")
            if actually_open:
                try:
                    dat = MicroscopeDataReader(fname, as_raw_tiff=True, raw_tiff_num_slices=z_slices,
                                            verbose=0)
                except KeyError:
                    logging.warning(f"Could not open {fname} as a MicroscopeDataReader; "
                                    f"possibly it is not a valid ndtiff folder")
                    dat = None
            else:
                dat = None
        else:
            # Has metadata already
            if actually_open:
                try:
                    dat = MicroscopeDataReader(fname, as_raw_tiff=False, verbose=0)
                    if DEBUG:
                        print(f"Opened {fname} as a MicroscopeDataReader with shape {dat.dask_array.shape}")
                except (KeyError, tifffile.TiffFileError):
                    logging.warning(f"Could not open {fname} as a MicroscopeDataReader; "
                                    f"possibly it is not a valid ndtiff folder")
                    dat = None
            else:
                dat = None

        return dat

    def open_raw_data_as_4d_dask(self, red_not_green=True, DEBUG=False) -> Optional[da.Array]:
        """Opens the raw fluorescence data as a 4d dask array, with shape (time, z, y, x)"""
        # NWB arrays have already been split and transposed to TZXY. T and Z may be singleton.
        nwb_data = self._raw_red_data if red_not_green else self._raw_green_data
        if nwb_data is not None:
            return nwb_data
        dat = self._open_raw_data(red_not_green, DEBUG=DEBUG)
        if dat is None:
            return None
        dat_out = da.squeeze(dat.dask_array)
        if dat_out.ndim != 4:
            raise ValueError(f"Expected 4d data, got {dat_out.ndim}d data")
        return dat_out

    @property
    def has_raw_data(self):
        try:
            return self.open_raw_data_as_4d_dask() is not None
        except FileNotFoundError:
            return False

    @property
    def num_slices(self):
        """Just for backwards compability: Checks for either the old or new key"""
        num_slices = self.cfg_project.config['dataset_params'].get('num_slices', None)
        if num_slices is None and 'deprecated_dataset_params' in self.cfg_project.config:
            num_slices = self.cfg_project.config['deprecated_dataset_params'].get('num_slices', None)
        return num_slices

    def get_num_slices_robust(self):
        """
        Tries to read from the config file, but if that fails then read the raw data file

        Returns
        -------

        """
        num_slices = self.num_slices
        if num_slices is None:
            dat = self.open_raw_data_as_4d_dask()
            num_slices = dat.shape[1]
        return num_slices

    @property
    def start_volume(self):
        """Just for backwards compability: Checks for either the old or new key"""

        num_slices = self.cfg_project.config['dataset_params'].get('start_volume', 0)
        if num_slices is None and 'deprecated_dataset_params' in self.cfg_project.config:
            num_slices = self.cfg_project.config['deprecated_dataset_params'].get('start_volume', 0)
        return num_slices

    @property
    def num_frames(self):
        # Checks for either the old or new key
        num_frames = self.cfg_project.config['dataset_params'].get('num_frames', None)
        if num_frames is None and 'deprecated_dataset_params' in self.cfg_project.config:
            num_frames = self.cfg_project.config['deprecated_dataset_params'].get('num_frames', None)
        return num_frames

    def get_num_frames_robust(self):
        """
        Tries to read from the config file, but if that fails then read the raw data file

        If the raw data file is not found, then raises FileNotFoundError

        Returns
        -------

        """
        num_slices = self.num_frames
        if num_slices is None:
            dat = self.open_raw_data_as_4d_dask()
            num_slices = dat.shape[0]
        return num_slices

    def get_path_to_preprocessed_data(self, red_not_green=True, DEBUG=False) -> Optional[str]:
        """
        Like get_raw_data_fname, but for preprocessed data

        Was previously just a direct config file lookup, but it has been moved and now checks both places

        Returns None if neither the new nor the old style key is set (previously this returned the string "None")
        For single-channel projects, both channels point to the same file

        Parameters
        ----------
        red_not_green

        Returns
        -------

        """
        if self.incomplete_marker.exists():
            logging.warning(f"Preprocessing is incomplete ({self.incomplete_marker}). Rerun preprocessing before "
                            "using the videos.")
            return None
        if red_not_green:
            fname = self.cfg_preprocessing.resolve_relative_path_from_config('preprocessed_red_fname')
        else:
            fname = self.cfg_preprocessing.resolve_relative_path_from_config('preprocessed_green_fname')

        if fname is None:
            if DEBUG:
                self.cfg_preprocessing.logger.warning(f"Could not find preprocessed data for channel {red_not_green}; "
                                                      f"Checking old style")
            # Then check old style
            if red_not_green:
                fname = self.cfg_project.resolve_relative_path_from_config('preprocessed_red')
            else:
                fname = self.cfg_project.resolve_relative_path_from_config('preprocessed_green')
        else:
            if DEBUG:
                self.cfg_preprocessing.logger.warning(f"Found preprocessed data using new style at {fname}")

        if fname is None:
            return None
        return str(fname)

    def __repr__(self):
        return f"========================================================= \n\
Preprocessing settings object with settings: \n\
    Data settings: \n\
        raw_number_of_planes = {self.raw_number_of_planes} \n\
        starting_plane = {self.starting_plane} \n\
    Filtering:  \n\
        do_background_subtraction = {self.do_background_subtraction} \n\
        reset_background = {self.reset_background} \n\
        reset_background_per_pixel = {self.reset_background_per_pixel} \n\
    Rigid alignment (slices to each other): \n\
        do_rigid_alignment = {self.do_rigid_alignment} \n\
        Rigid alignment (green to red channel) \n\
        align_green_red_cameras = {self.align_green_red_cameras} \n\
        camera_alignment_method = {self.camera_alignment_method} \n\
    Deconvolution and other things (experimental): \n\
        do_sharpening = {self.do_sharpening} \n\
        sharpening_kwargs = {self.sharpening_kwargs} \n\
    Has raw data: \n\
         {self.has_raw_data}\n\
"


def perform_preprocessing(single_volume_raw: np.ndarray,
                          preprocessing_settings: PreprocessingSettings,
                          which_frame: int = None,
                          which_channel: str = 'red') -> np.ndarray:
    """
    Performs all preprocessing as set by the fields of preprocessing_settings

    See PreprocessingSettings for valid options

    Parameters
    ----------
    single_volume_raw
    preprocessing_settings
    which_frame
    which_channel

    Returns
    -------
    numpy array

    """

    s = preprocessing_settings
    if s is None:
        return single_volume_raw
    if s.final_dtype == 'uint8':
        logging.warning("This dtype should be uint16, not uint8. For now, it is ignored")

    if which_channel not in ('red', 'green'):
        raise NotImplementedError(f"Unrecognized channel: {which_channel}")

    if s.starting_plane is not None:
        single_volume_raw = single_volume_raw[s.starting_plane:, ...]

    if s.do_background_subtraction:
        # Legacy single-volume callers can bypass the batch validation.
        background = s._background_for_volume(which_channel, single_volume_raw.shape)
        if background is not None:
            single_volume_raw = uint_safe_subtraction(single_volume_raw, background)

    if s.do_filtering:
        raise NotImplementedError
        # single_volume_raw = filter_stack(single_volume_raw, s.filter_opt)

    if s.do_mirroring:
        single_volume_raw = np.flip(single_volume_raw, axis=-1)

    if s.align_green_red_cameras and which_channel == 'green':
        # Matrix should be precalculated. First, before the per-plane rigid alignment: the matrix maps the green
        # camera onto the red one (it was fit on raw images), and the rigid per-plane matrices were computed on red,
        # in red's frame
        alignment_mat = s.camera_alignment_matrix
        if alignment_mat is None:
            logging.warning("Requested red-green alignment, but no matrix was found")
        else:
            single_volume_raw = apply_alignment_matrix_to_stack(single_volume_raw, alignment_mat)

    if s.do_rigid_alignment:
        if not s.to_use_previous_warp_matrices:
            import cv2
            try:
                single_volume_raw, warp_matrices_dict = align_stack_to_middle_slice(single_volume_raw)
            except cv2.error as e:
                logging.warning(f"When rigidly aligning in z, encountered opencv error {e}; leaving unaligned")
                warp_matrices_dict = {}
            if s.to_save_warp_matrices:
                s.all_warp_matrices[which_frame] = warp_matrices_dict
        else:
            assert len(s.all_warp_matrices) > 0, ("No warp matrices found, but to_use_previous_warp_matrices is True... "
                                                  "Possibly the red channel was not processed first, or the code crashed"
                                                  " before saving the matrices. Try deleting any preprocessed data in "
                                                  "the dat folder and rerunning preprocessing")
            warp_matrices_dict = s.all_warp_matrices[which_frame]
            if len(warp_matrices_dict) > 0:
                single_volume_raw = cumulative_alignment_of_stack(single_volume_raw, warp_matrices_dict)

    # if s.do_deconvolution:
    #     single_volume_raw = s.psf.deconvolve_single_volume_2d(single_volume_raw)
    #     s.psf.scaler.reset()

    if s.do_sharpening:
        scaler = ImageScaler()
        single_volume_raw = sharpen_volume_using_dog(scaler.scale_volume(single_volume_raw), s.sharpening_kwargs,
                                                     verbose=0)
        single_volume_raw = scaler.unscale_volume(single_volume_raw)

    if s.do_sharpening_bilateral:
        scaler = ImageScaler()
        single_volume_raw = sharpen_volume_using_bilateral(scaler.scale_volume(single_volume_raw))
        single_volume_raw = scaler.unscale_volume(single_volume_raw)

    if s.do_mini_max_projection:
        mini_max_size = s.mini_max_size
        single_volume_raw = ndi.maximum_filter(single_volume_raw, size=(mini_max_size, 1, 1))

    if s.rescale_to_target_z is not None:
        target_shape = (s.rescale_to_target_z, single_volume_raw.shape[1], single_volume_raw.shape[2])
        single_volume_raw = resize(single_volume_raw, target_shape, order=3, preserve_range=True)

    # Do not actually change datatype
    if not s.uint8_only_for_opencv:
        raise DeprecationWarning("uint8 should not be saved directly, but converted on demand for opencv")

    return single_volume_raw


def preprocess_all_frames_using_config(config: ModularProjectConfig,
                                       preprocessing_settings: PreprocessingSettings = None, which_frames: list = None,
                                       which_channel: str = None, out_fname: str = None, verbose: int = 0,
                                       DEBUG: bool = False) -> zarr.Array:
    """
    Preprocesses all frames that will be analyzed as per config

    NOTE: expects 'preprocessing_config' and 'dataset_params' to be in config
    OR for the PreprocessingSettings object to be passed directly

    Loads but does not process frames before config['dataset_params']['start_volume']
        (to keep the indices the same as the original dataset)

    Parameters
    ----------
    config: config class loaded from yaml
    preprocessing_settings: class with preprocessing settings
    which_frames: list of frames to analyze. Optional
    which_channel: red or green
    out_fname: filename of output video
    verbose
    DEBUG

    Returns
    -------

    """
    with preprocessing_writer(config, preprocessing_settings):
        return _preprocess_channel_from_config(config, preprocessing_settings, which_channel, out_fname)


def _preprocess_channel_from_config(config, preprocessing_settings, which_channel, out_fname):
    """Caller owns the project writer lock through any subsequent path updates."""
    if preprocessing_settings is None:
        p = config.get_preprocessing_class()
        # A project reader may have cached settings with subtraction disabled. Standalone NWB handles have no YAML.
        if p.cfg_project is not None:
            p.prepare_background_subtraction(cfg_preprocessing=config.get_preprocessing_config(), _writer_locked=True)
    else:
        p = preprocessing_settings

    video_dat_4d = p.open_raw_data_as_4d_dask(red_not_green=(which_channel == 'red'))
    return _preprocess_all_frames(video_dat_4d, p, which_channel, out_fname)


def preprocess_all_frames(video_dat_4d: da, p: PreprocessingSettings, which_channel: str, out_fname: str,
                          DEBUG: bool = False) -> zarr.Array:
    """
    Preprocesses all frames using multithreading, saving directly to an output zarr file

    Parameters
    ----------
    DEBUG
    p
    which_channel - Needed to get the correct alpha and warp matrices
    out_fname

    Returns
    -------

    """
    with preprocessing_writer(p.cfg_project, p):
        return _preprocess_all_frames(video_dat_4d, p, which_channel, out_fname)


def _preprocess_all_frames(video_dat_4d, p, which_channel, out_fname):
    total_sz = video_dat_4d.shape
    if p.rescale_to_target_z is not None:
        total_sz = list(total_sz)
        total_sz[1] = p.rescale_to_target_z
        total_sz = tuple(total_sz)

    chunk_sz = (1,) + total_sz[1:]

    # Validate (and load) the background once, before the output is created (overwrite=True would destroy an existing
    # output) and before the threads. A missing recording produces one warning for the batch.
    subtract = p.check_background_for_volumes(which_channel, video_dat_4d.shape, video=video_dat_4d,
                                              _writer_locked=True)

    try:
        store = zarr.DirectoryStore(path=out_fname)
    except AttributeError:
        store = zarr.storage.LocalStore(path=out_fname)
    logging.info(f"Preprocessing all frames and saving to {out_fname}, with settings: "
                 f"total_sz={total_sz}, chunk_sz={chunk_sz}")
    if p.final_dtype == np.uint8:
        raise DeprecationWarning("uint16 should be saved directly")
    p.invalidate_if_overwriting_channel(out_fname)
    preprocessed_dat = zarr.zeros(total_sz, chunks=chunk_sz, dtype=p.initial_dtype,
                                  synchronizer=zarr.ThreadSynchronizer(),
                                  store=store, overwrite=True)
    read_lock = threading.Lock()

    max_workers = 32
    if p.do_deconvolution:
        max_workers = 1
    # Load data and preprocess
    num_total_frames = video_dat_4d.shape[0]
    frame_list = list(range(num_total_frames))

    # Note: this saves alpha to disk
    p.calculate_alpha_from_data(video_dat_4d, which_channel=which_channel, num_volumes_to_load=min(10, num_total_frames))
    if p.do_background_subtraction and not subtract:
        # Standalone arrays have no config to restore the requested setting on the next run.
        p = copy.copy(p)
        p.do_background_subtraction = False
    start_volume = 0

    with tqdm(total=num_total_frames) as pbar:
        def parallel_func(i):
            preprocessed_dat[i, ...] = get_and_preprocess(i, p, start_volume, video_dat_4d,
                                                          which_channel, read_lock)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(parallel_func, i): i for i in frame_list}
            for future in concurrent.futures.as_completed(futures):
                future.result()
                pbar.update(1)

    return preprocessed_dat


def _get_video_options(config, video_fname):
    import tifffile
    if video_fname.endswith('.tif') or video_fname.endswith('.btf'):
        with tifffile.TiffFile(video_fname) as tif:
            sz = tif.pages[0].shape
    elif video_fname.endswith('.zarr'):
        sz = zarr.open(video_fname).shape[2:]
    else:
        raise FileNotFoundError("Must pass .zarr or .tif or .btf file")
    # vid_opt = {'fps': config['dataset_params']['fps'],
    #            'frame_height': sz[0],
    #            'frame_width': sz[1],
    #            'is_color': False}
    # if 'training_data_2d' in config:
    #     vid_opt['is_color'] = config['training_data_2d'].get('is_color', False)
    return sz


def get_and_preprocess(i, p, start_volume, video_dat_4d, which_channel, read_lock=None):
    """
    See perform_preprocessing

    Note: the preprocessing class must know the number of planes in a volume

    Parameters
    ----------
    i: frame index (time)
    p: preprocessing class
    start_volume
    video_dat_4d
    which_channel
    read_lock

    Returns
    -------

    """
    if read_lock is None:
        single_volume_raw = p.get_single_volume(video_dat_4d, i)
    else:
        with read_lock:
            single_volume_raw = p.get_single_volume(video_dat_4d, i)
    # Don't preprocess data that we didn't even segment!
    if i >= start_volume:
        return perform_preprocessing(single_volume_raw, p, i, which_channel=which_channel)
    else:
        return single_volume_raw


def uint_safe_subtraction(vol_raw, background):
    """
    Subtracts uint values with clipping instead of overflow

    Assumes uint16

    Parameters
    ----------
    vol_raw
    background

    Returns
    -------

    """
    vol_int = vol_raw.astype(int) - background

    max_val = 65536
    vol_int = np.clip(vol_int, 0, max_val).astype('uint16')
    return vol_int

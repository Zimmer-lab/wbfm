import concurrent
import concurrent.futures
import copy
import dataclasses
import logging
import pickle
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
from pathlib import Path

from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore
from wbfm.utils.external.custom_errors import MustBeFiniteError, TiffFormatError
from wbfm.utils.general.preprocessing.deconvolution import ImageScaler, CustomPSF, sharpen_volume_using_dog, \
    sharpen_volume_using_bilateral
from wbfm.utils.external.utils_rigid_alignment import align_stack_to_middle_slice, \
    cumulative_alignment_of_stack, apply_alignment_matrix_to_stack, calculate_alignment_matrix_two_stacks, \
    estimate_camera_alignment_tiles, check_camera_alignment, CameraAlignmentFitError
from wbfm.utils.projects.project_config_classes import ModularProjectConfig, ConfigFileWithProjectContext
from wbfm.utils.general.utils_filenames import add_name_suffix, is_folder_ndtiff_format
from wbfm.utils.external.utils_yaml import edit_config
from wbfm.utils.general.video_and_data_conversion.import_video_as_array import get_single_volume
from wbfm.utils.projects.utils_project import RawFluorescenceData


def background_subtract_single_channel(raw_fname, background_fname, num_frames, num_slices, preprocessing_settings,
                                       DEBUG=False):

    raw_data = zarr_reader_folder_or_zipstore(raw_fname)
    background_video_list = read_background(background_fname, num_frames, num_slices,
                                            preprocessing_settings)
    # Add a new truly constant background value, to keep anything from going negative
    new_background = preprocessing_settings.reset_background_per_pixel
    # Get a single image, because that's the physical camera
    background_video_mean = np.mean(np.mean(background_video_list, axis=0), axis=0) - new_background
    # Don't try to modify the data as read; it is read-only
    fname_subtracted = add_name_suffix(raw_fname, '_background_subtracted')
    logging.info(f"Creating data copy at {fname_subtracted}")
    store = zarr.DirectoryStore(fname_subtracted)
    background_subtracted = zarr.zeros_like(raw_data, store=store)
    # Loop so that not all is loaded in memory... should I use dask?
    for i, volume in enumerate(tqdm(raw_data)):
        background_subtracted[i, ...] = np.array(np.maximum(volume - background_video_mean, 0), dtype=volume.dtype)
        if DEBUG and i > 5:
            break
    # zarr.save_array(background_subtracted, fname_subtracted)

    return fname_subtracted


def read_background(background_fname, num_frames, num_slices, preprocessing_settings=None):
    if preprocessing_settings is not None and preprocessing_settings.do_background_subtraction:
        # Preprocess the background like the data, but do not subtract the background from itself
        preprocessing_settings = copy.copy(preprocessing_settings)
        preprocessing_settings.do_background_subtraction = False
    if not Path(background_fname).exists():
        raise FileNotFoundError(f"Background not found: {background_fname}")
    background_video_list = []
    if Path(background_fname).is_dir():
        # NDTiff: the background is the channel folder (with NDTiff.index), read like the raw data
        for i, background_volume in enumerate(_read_ndtiff_background_volumes(background_fname, num_frames)):
            if preprocessing_settings is not None:
                background_volume = perform_preprocessing(background_volume, preprocessing_settings, i)
            background_video_list.append(background_volume)
    else:
        with tifffile.TiffFile(background_fname) as background_tiff:
            for i in tqdm(range(num_frames)):
                try:
                    background_volume = get_single_volume(background_tiff, i, num_slices, dtype='uint16')
                except IndexError:
                    # The file should be found, but isn't long enough
                    break
                # Note: this will do rigid rotation
                background_volume = perform_preprocessing(background_volume, preprocessing_settings, i)
                background_video_list.append(background_volume)
    if len(background_video_list) == 0:
        raise IndexError(f"The background {background_fname} has no volumes")
    logging.info(f"Read background of shape: {background_video_list[0].shape} ({len(background_video_list)} volumes)")
    return background_video_list


def _read_ndtiff_background_volumes(background_folder, num_frames) -> List[np.ndarray]:
    """The first num_frames volumes (z, y, x) of an NDTiff background recording, read with the raw data reader"""
    dat = MicroscopeDataReader(str(background_folder), as_raw_tiff=False, verbose=0).dask_array
    dat = da.squeeze(dat)
    if dat.ndim == 2:
        dat = dat[None, None]
    elif dat.ndim == 3:
        # One volume (or one plane over time): any of them is the same physical camera image
        dat = dat[None]
    if dat.ndim != 4:
        raise ValueError(f"Expected a 4d NDTiff background (time, z, y, x) in {background_folder}, got {dat.shape}")
    return [np.asarray(dat[i], dtype='uint16') for i in range(min(num_frames, dat.shape[0]))]


def is_background_channel_folder(name: str, channel_index: int) -> bool:
    """
    A subfolder of the day's background folder with the background of raw channel channel_index (0: red, 1: green, as
    for the raw data); behavior (BH) folders are not
    Examples: 2022-11-27_17-55_background_Ch0 (.btf inside), 2025-06-18_16-06_background_Ch0 (NDTiff),
    background-channel-0
    """
    if 'BH' in name:
        return False
    return ('background' in name and f'_Ch{channel_index}' in name) or (f'background-channel-{channel_index}' in name)


def find_background_in_channel_folder(subfolder) -> Optional[str]:
    """The background in a background channel folder: a .btf file with 'background' in its name, or else the folder
    itself if it is an NDTiff recording; None if there is neither"""
    subfolder = Path(subfolder)
    for file in sorted(subfolder.iterdir()):
        if file.is_file() and 'background' in file.name and file.name.endswith('.btf'):
            return str(file)
    if is_folder_ndtiff_format(subfolder):
        return str(subfolder)
    return None


def find_background_for_channel(folder_for_background, channel_index: int) -> str:
    """The background (.btf file or NDTiff folder) of raw channel channel_index in the day's background folder; raises
    FileNotFoundError if there is none"""
    candidates = [s for s in sorted(Path(folder_for_background).iterdir())
                  if s.is_dir() and is_background_channel_folder(s.name, channel_index)]
    if not candidates:
        raise FileNotFoundError(f"Could not find a Ch{channel_index} background folder in {folder_for_background}")
    found = [f for f in (find_background_in_channel_folder(s) for s in candidates) if f is not None]
    if not found:
        raise FileNotFoundError(f"Could not find a Ch{channel_index} background file (.btf) or NDTiff recording in "
                                f"{[str(s) for s in candidates]}")
    if len(found) > 1:
        logging.warning(f"Found {len(found)} Ch{channel_index} backgrounds in {folder_for_background}; using the "
                        f"first: {found}")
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

    # do_background_subtraction: requested (the preprocessing step turns it off with a warning if there is no
    # background); background_subtraction_applied: written by the preprocessing step, whether the saved preprocessed
    # data had the background subtracted (None: preprocessed before this was recorded, i.e. before 2026-12: not
    # subtracted)
    do_background_subtraction: bool = True
    background_fname_red: str = None
    background_fname_green: str = None
    background_subtraction_applied: bool = None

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

    @property
    def background_is_ready(self):
        if not self.do_background_subtraction:
            return True
        else:
            return self.background_red is not None

    def find_background_or_disable(self, do_background_subtraction: bool = None):
        """
        Sets do_background_subtraction (if None: the value in the preprocessing config, default True) and, if it is
        on, finds and loads the backgrounds; turns it off with a warning if they are not found, can not be read, or
        are brighter than the data (background_matches_data)

        Call before preprocessing: the settings object cached by ModularProjectConfig.get_preprocessing_class may have
        been created by a reader with background subtraction off (e.g. ProjectData.load_final_project_data)
        """
        if do_background_subtraction is None:
            config = self.cfg_preprocessing.config if self.cfg_preprocessing is not None else {}
            do_background_subtraction = bool(config.get('do_background_subtraction', True))
        self.do_background_subtraction = do_background_subtraction
        if not do_background_subtraction:
            return
        if self.cfg_project is None and self.background_fname_red is None:
            logging.warning("No project config to find the background with; turning off background subtraction")
            self.do_background_subtraction = False
            return
        self._clear_cached_backgrounds()
        try:
            if not self._backgrounds_loaded():
                self.find_background_files_from_raw_data_path(force_search=True)
        except FileNotFoundError as e:
            logging.warning(f"Did not find a background recording ({e}); the preprocessed data will NOT be background "
                            f"subtracted (turning off background subtraction)")
            self.do_background_subtraction = False
            return
        if not self._backgrounds_loaded():
            logging.warning(f"Background files ({self.background_fname_red}, {self.background_fname_green}) could not "
                            f"be loaded; the preprocessed data will NOT be background subtracted (turning off "
                            f"background subtraction)")
            self.do_background_subtraction = False
            return
        if not self.background_matches_data():
            self.do_background_subtraction = False

    def _backgrounds_loaded(self) -> bool:
        return self.background_red is not None and (self.is_single_channel or self.background_green is not None)

    def background_matches_data(self, num_volumes: int = 3) -> bool:
        """
        Checks that the backgrounds are not brighter than the dark part of the data: after subtracting the background
        (which keeps reset_background_per_pixel), the 5th percentile of a few raw volumes (most of the field of view
        is empty) should be near reset_background_per_pixel. A background recorded under other conditions (e.g. the
        barlow test data: the green background is ~85 counts brighter than the recording's empty pixels) would push
        most of the data to 0, and the traces' per-voxel subtraction of reset_background_per_pixel below 0.

        Returns False (with a warning) if any channel's level is below half of reset_background_per_pixel; True if
        they match or the raw data can not be read here
        """
        min_level = self.reset_background_per_pixel / 2
        channels = [('red', True)] if self.is_single_channel else [('red', True), ('green', False)]
        for which_channel, red_not_green in channels:
            background = self.get_background(which_channel)
            try:
                video = self.open_raw_data_as_4d_dask(red_not_green=red_not_green)
            except (FileNotFoundError, TiffFormatError, ValueError) as e:
                logging.info(f"Not checking the {which_channel} background against the raw data ({e!r})")
                continue
            if video is None or background is None:
                continue
            ts = np.unique(np.linspace(0, video.shape[0] - 1, num_volumes + 2).astype(int)[1:-1])
            levels = []
            for t in ts:
                vol = np.asarray(video[t])
                if not np.any(vol) or tuple(vol.shape[-2:]) != tuple(background.shape):
                    continue  # Empty (dropped) volume; the shape is checked before preprocessing
                levels.append(np.percentile(vol[:, ::4, ::4].astype(float) - background[::4, ::4].astype(float), 5))
            if not levels:
                continue
            level = float(np.median(levels))
            if level < min_level:
                logging.warning(f"The {which_channel} background ({self.get_background_fname(which_channel)}) is "
                                f"brighter than the empty pixels of the data: after subtracting it, their level would "
                                f"be {level:.0f} instead of about reset_background_per_pixel "
                                f"({self.reset_background_per_pixel}); was it recorded under other conditions? The "
                                f"preprocessed data will NOT be background subtracted (turning off background "
                                f"subtraction for both channels)")
                return False
            logging.info(f"The {which_channel} background matches the data (empty pixels at {level:.0f} after "
                         f"subtracting it)")
        return True

    def get_background_fname(self, which_channel: str):
        return self.background_fname_red if which_channel == 'red' else self.background_fname_green

    def _clear_cached_backgrounds(self):
        # A background read before its filename was set is cached as None
        self.__dict__.pop('background_red', None)
        self.__dict__.pop('background_green', None)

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

    def check_background_for_volumes(self, which_channel: str, volume_shape):
        """
        Before preprocessing all volumes of a channel (and before any threads): load the background and check that it
        can be subtracted from volumes of volume_shape (z, y, x). Warns if background subtraction is on but there is
        no background (perform_preprocessing then skips it); raises ValueError if the background is the wrong shape

        Returns whether the background will be subtracted
        """
        if not self.do_background_subtraction:
            logging.info(f"Background subtraction is off for channel {which_channel}")
            return False
        background = self.get_background(which_channel)
        if background is None and self.cfg_project is not None:
            # Not searched yet (e.g. this object came from get_preprocessing_class, which does not load backgrounds)
            self.find_background_or_disable(True)
            background = self.get_background(which_channel)
        if background is None:
            logging.warning(f"Background subtraction is on, but there is no {which_channel} background; NOT "
                            f"subtracting a background")
            return False
        if tuple(background.shape) != tuple(volume_shape[-2:]):
            raise ValueError(f"The {which_channel} background has shape {background.shape}, which does not match the "
                             f"volumes {tuple(volume_shape)}")
        logging.info(f"Subtracting the {which_channel} background (mean {np.mean(background):.1f}, min "
                     f"{np.min(background)}, after keeping reset_background_per_pixel) from every volume")
        return True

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
        try:
            return self.load_background(self.background_fname_red)
        except FileNotFoundError:
            return None

    @cached_property
    def background_green(self):
        if self.background_fname_green is None:
            return None
        try:
            return self.load_background(self.background_fname_green)
        except FileNotFoundError:
            return None

    def find_background_files_from_raw_data_path(self, force_search=False):
        """
        Finds the backgrounds in the background folder of the recording day (next to the raw data folder; see
        ModularProjectConfig.get_folder_with_background), saves their names in the preprocessing config, and loads
        them. Raw channel Ch0 is red and Ch1 green, as for the raw data. Each background is a .btf file in a
        <...>background<...>_Ch<i> subfolder, or that subfolder itself if it is an NDTiff recording

        Single-channel projects: only the background of the one raw channel, stored under both the red and green keys
        """
        if self.background_fname_red is not None:
            logging.info(f"Already has background at {self.background_fname_red}")
            if not force_search:
                return

        folder_for_background = self.cfg_project.get_folder_with_background()
        logging.info(f"Attempting to find new background files in parent folder {folder_for_background}")
        if self.is_single_channel:
            channel_index = self._single_channel_raw_index()
            background_fname_red = find_background_for_channel(folder_for_background, channel_index)
            background_fname_green = background_fname_red
            logging.info(f"Found single-channel (Ch{channel_index}) background at: {background_fname_red}")
        else:
            background_fname_red = find_background_for_channel(folder_for_background, 0)
            background_fname_green = find_background_for_channel(folder_for_background, 1)
            logging.info(f"Found red (Ch0) background at: {background_fname_red}")
            logging.info(f"Found green (Ch1) background at: {background_fname_green}")

        # Also update the preprocessing file on disk
        self.background_fname_red = background_fname_red
        self.background_fname_green = background_fname_green
        self.cfg_preprocessing.config['background_fname_red'] = background_fname_red
        self.cfg_preprocessing.config['background_fname_green'] = background_fname_green
        self.cfg_preprocessing.update_self_on_disk()

        # Actually load data (single channel: only once; the green background is the same file)
        self._clear_cached_backgrounds()
        _ = self.background_red
        if not self.is_single_channel:
            _ = self.background_green

    def _single_channel_raw_index(self) -> int:
        """Which raw channel (0 or 1) a single-channel project uses; read from the raw data name (default 0)"""
        fname, is_btf = self.cfg_project.get_raw_data_fname(red_not_green=True)
        if fname is None:
            return 0
        fname = Path(fname)
        # ndtiff: the raw 'filename' is the channel folder; btf: the file is inside the channel folder
        names = [fname.name, fname.parent.name] if is_btf else [fname.name]
        for n in names:
            if n.endswith('_Ch1') or '_Ch1bigtiff' in n or '_Ch1_bigtiff' in n:
                return 1
        return 0

    def load_background(self, background_fname):
        num_frames = 10
        try:
            background_video_list = read_background(background_fname, num_frames, self.raw_number_of_planes,
                                                    preprocessing_settings=None)
        except IndexError:
            logging.warning(f"Found the background file at {background_fname}, but it was empty")
            return None
        except (KeyError, ValueError, tifffile.TiffFileError) as e:
            logging.warning(f"Found the background at {background_fname}, but could not read it: {e!r}")
            return None
        # Add a new truly constant background value, to keep anything from going negative
        new_background = self.reset_background_per_pixel
        # Get a single image, because that's the physical camera
        background_video_mean = np.mean(np.mean(background_video_list, axis=0), axis=0)
        if self.reset_background:
            min_background_val = np.min(background_video_mean)
            if new_background > min_background_val:
                logging.warning(f"Can't set new background value to requested {new_background}, "
                                f"because some values would be negative. Using {min_background_val} instead")
                new_background = min_background_val

            background_video_mean -= new_background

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
        # Note: this must not change the settings object, which is shared by the threads and both channels; the
        # background is checked once before all volumes (check_background_for_volumes). Skipped if there is none
        background = s.get_background(which_channel)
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
    if preprocessing_settings is None:
        p = config.get_preprocessing_class()
    else:
        p = preprocessing_settings

    video_dat_4d = p.open_raw_data_as_4d_dask(red_not_green=(which_channel == 'red'))
    return preprocess_all_frames(video_dat_4d, p, which_channel, out_fname, DEBUG=DEBUG)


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

    total_sz = video_dat_4d.shape
    if p.rescale_to_target_z is not None:
        total_sz = list(total_sz)
        total_sz[1] = p.rescale_to_target_z
        total_sz = tuple(total_sz)

    chunk_sz = (1,) + total_sz[1:]

    try:
        store = zarr.DirectoryStore(path=out_fname)
    except AttributeError:
        store = zarr.storage.LocalStore(path=out_fname)
    logging.info(f"Preprocessing all frames and saving to {out_fname}, with settings: "
                 f"total_sz={total_sz}, chunk_sz={chunk_sz}")
    if p.final_dtype == np.uint8:
        raise DeprecationWarning("uint16 should be saved directly")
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

    # Load the background once, before the threads; raises if it is the wrong shape
    p.check_background_for_volumes(which_channel, video_dat_4d.shape)

    # Note: this saves alpha to disk
    p.calculate_alpha_from_data(video_dat_4d, which_channel=which_channel, num_volumes_to_load=min(10, num_total_frames))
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

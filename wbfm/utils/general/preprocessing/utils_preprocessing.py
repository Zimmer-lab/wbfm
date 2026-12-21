import concurrent
import concurrent.futures
import dataclasses
import logging
import pickle
import warnings
from pathlib import Path
import threading
import zipfile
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
from wbfm.utils.general.utils_filenames import find_background_for_channel, raw_channel_index_from_fname
from wbfm.utils.external.utils_yaml import edit_config
from wbfm.utils.general.video_and_data_conversion.import_video_as_array import get_single_volume
from wbfm.utils.projects.utils_project import RawFluorescenceData


PREPROCESSED_ATTR_REMOVED_VOLUMES = 'num_raw_volumes_removed_at_start'


def read_background(background_fname, num_frames, num_slices) -> np.ndarray:
    """
    The first num_frames volumes of a background recording, as an array (..., y, x): a .btf file (num_slices planes
    per volume) or an NDTiff folder (one channel)
    """
    if Path(background_fname).is_dir():
        dat = da.squeeze(MicroscopeDataReader(str(background_fname), as_raw_tiff=False, verbose=0).dask_array)
        if dat.ndim > 4:
            raise BackgroundSubtractionError(f"expected a single-channel NDTiff background, got shape {dat.shape} in "
                                             f"{background_fname}")
        return np.asarray(dat[:num_frames] if dat.ndim >= 3 else dat, dtype='uint16')
    background_video_list = []
    with tifffile.TiffFile(background_fname) as background_tiff:
        for i in tqdm(range(num_frames)):
            try:
                background_video_list.append(get_single_volume(background_tiff, i, num_slices, dtype='uint16'))
            except IndexError:
                # The file should be found, but isn't long enough
                break
    return np.array(background_video_list)


def warn_missing_background(reason: str):
    banner = '!' * 80
    message = (f"\n{banner}\nWARNING: the preprocessed data will NOT be background subtracted: {reason}\n"
               f"Record a background for each channel in <day>/background/<...>background_Ch<i>, or set "
               f"background_fname_red / background_fname_green in dat/preprocessing_config.yaml.\n"
               f"To silence this warning, set do_background_subtraction: false in that file.\n{banner}")
    logging.warning(message)
    warnings.warn(message, RuntimeWarning)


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

    # See prepare_background_subtraction. background_subtraction_applied: written by the preprocessing step (None:
    # preprocessed before this was recorded)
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
    pad_to_align_with_original: bool = False  # Keep the first bigtiff_start_volume volumes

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
        if self.background_fname_green is None:
            return None
        if self.background_fname_green == self.background_fname_red:
            return self.background_red
        return self.load_background(self.background_fname_green)

    def prepare_background_subtraction(self):
        """
        Call before preprocessing (before anything is written). Sets do_background_subtraction to the value in the
        preprocessing config: this object is cached, and readers turn subtraction off (e.g.
        ProjectData.load_final_project_data). If it is on, uses background_fname_red / background_fname_green, or else
        finds the backgrounds in the day's background folder (raw channel Ch0: red, Ch1: green; a single-channel project
        uses the background of its raw channel for both), then loads them and checks them against the raw data.

        If no background is found for a channel: a loud warning, and no channel is background subtracted.
        Raises BackgroundSubtractionError if a configured background does not exist, or a background is ambiguous,
        unreadable, the wrong shape, or brighter than the data
        """
        if self.cfg_project is not None:
            self.do_background_subtraction = bool(self.cfg_preprocessing.config.get('do_background_subtraction', True))
        if not self.do_background_subtraction:
            logging.info("Background subtraction is off (do_background_subtraction: false)")
            return
        if not self.reset_background:
            raise BackgroundSubtractionError("reset_background: false is not supported, because the traces assume "
                                             "that reset_background_per_pixel is kept in the subtracted data")
        channels = ['red'] if self.is_single_channel else ['red', 'green']
        fnames = {}
        for channel in channels:
            fname = getattr(self, f'background_fname_{channel}')
            if fname is None:
                fname = self._find_background(channel)
            elif not Path(self._background_path(fname)).exists():
                raise BackgroundSubtractionError(f"background_fname_{channel} {fname} does not exist")
            fnames[channel] = fname
        missing = [c for c in channels if fnames[c] is None]
        if missing:
            folder = self._background_folder() or 'the background folder of the day (not found)'
            warn_missing_background(f"no {' or '.join(missing)} background found in {folder}")
            self.do_background_subtraction = False
            return
        self.background_fname_red = fnames['red']
        self.background_fname_green = fnames.get('green', fnames['red'])
        # A background read before (e.g. before its filename was set) is cached
        self.__dict__.pop('background_red', None)
        self.__dict__.pop('background_green', None)
        for channel in channels:
            self._check_background_matches_data(channel)
        self.cfg_preprocessing.config['background_fname_red'] = self.background_fname_red
        self.cfg_preprocessing.config['background_fname_green'] = self.background_fname_green
        self.cfg_preprocessing.update_self_on_disk()
        logging.info(f"Subtracting the backgrounds {self.background_fname_red}, {self.background_fname_green}")

    def _background_path(self, fname):
        """Resolve mounts and project-relative paths without rewriting the configured filename."""
        if self.cfg_project is None:
            return fname
        try:
            return self.cfg_project.resolve_relative_path(fname)
        except OSError as e:
            raise BackgroundSubtractionError(f"could not resolve background {fname}: {e}") from e

    def _background_folder(self) -> Optional[Path]:
        if self.cfg_project is None:
            return None
        try:
            return self.cfg_project.get_folder_with_background()
        except FileNotFoundError:
            return None

    def _find_background(self, channel: str) -> Optional[str]:
        """The background of the raw channel in the day's background folder (see find_background_for_channel)"""
        folder = self._background_folder()
        if folder is None:
            return None
        index = self._single_channel_raw_index() if self.is_single_channel else {'red': 0, 'green': 1}[channel]
        return find_background_for_channel(folder, index)

    def _single_channel_raw_index(self) -> int:
        """
        Which raw channel (Ch<i>) a single-channel project uses, i.e. whose background to use: read from the end of the
        raw channel folder (or bigtiff) name. Raises BackgroundSubtractionError if the index is unknown.
        """
        fname, is_btf = self.cfg_project.get_raw_data_fname(red_not_green=True)
        index = raw_channel_index_from_fname(fname, is_btf) if fname is not None else None
        if index is None:
            raise BackgroundSubtractionError(f"cannot identify the background for raw channel {fname} of this "
                                             f"single-channel project because its name does not end in _Ch<i>")
        return index

    def _check_background_matches_data(self, channel: str, num_volumes: int = 3):
        """
        The background must have the shape of the raw images, and must not be brighter than the data: after
        subtracting it (which keeps reset_background_per_pixel), the 5th percentile of a few raw volumes (mostly empty
        pixels) should be near reset_background_per_pixel, not below half of it
        """
        fname = getattr(self, f'background_fname_{channel}')
        background = getattr(self, f'background_{channel}')
        video = self.open_raw_data_as_4d_dask(red_not_green=(channel == 'red'))
        if video is None:
            raise BackgroundSubtractionError(f"could not open the {channel} raw data to check the background against")
        if tuple(background.shape) != tuple(video.shape[-2:]):
            raise BackgroundSubtractionError(f"the {channel} background {fname} has shape {background.shape}, but the "
                                             f"raw volumes have shape {tuple(video.shape[1:])}")
        times = np.unique(np.linspace(0, video.shape[0] - 1, num_volumes).astype(int))
        level = np.median([np.percentile(np.asarray(video[t][:, ::4, ::4], dtype=float) - background[::4, ::4], 5)
                           for t in times])
        if level < self.reset_background_per_pixel / 2:
            raise BackgroundSubtractionError(
                f"the {channel} background {fname} is brighter than the data: after subtracting it, the empty pixels "
                f"would be at {level:.0f} instead of about reset_background_per_pixel "
                f"({self.reset_background_per_pixel}); was it recorded under other conditions?")

    def load_background(self, background_fname):
        """
        The mean image of the first 10 volumes of the background recording, minus reset_background_per_pixel (less if
        the background is darker than that somewhere), so that this offset is kept in the subtracted data
        """
        try:
            background_video = read_background(self._background_path(background_fname), 10, self.raw_number_of_planes)
        except BackgroundSubtractionError:
            raise
        except Exception as e:
            raise BackgroundSubtractionError(f"could not read the background {background_fname} ({e!r})") from e
        if background_video.size == 0:
            raise BackgroundSubtractionError(f"the background {background_fname} is empty")
        # Add a new truly constant background value, to keep anything from going negative
        new_background = self.reset_background_per_pixel
        # Get a single image, because that's the physical camera
        background_video_mean = np.mean(background_video.reshape((-1,) + background_video.shape[-2:]), axis=0)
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
        # The microscope reader normally returns PTCZYX. Squeezing all singleton
        # dimensions would also remove T or Z for one-volume or one-plane recordings.
        video = dat.dask_array
        if video.ndim == 6 and video.shape[0] == video.shape[2] == 1:
            return video[0, :, 0, ...]
        # NDTiff writers can omit singleton axes. Keep Y and X intact and use
        # the saved depth to distinguish a single stack from a time series.
        singleton_axes = tuple(i for i, size in enumerate(video.shape[:-2]) if size == 1)
        dat_out = da.squeeze(video, axis=singleton_axes)
        if dat_out.ndim == 2 and self.num_slices == 1:
            return dat_out[None, None, ...]
        if dat_out.ndim == 3:
            if self.num_slices == 1:
                return dat_out[:, None, ...]
            if self.num_slices == dat_out.shape[0]:
                return dat_out[None, ...]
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
        Tries to read from the config file, then the raw data file, then the preprocessed red data

        The preprocessed data is only used if it was not rescaled in z (rescale_to_target_z), because otherwise it has
        a different number of planes than the raw data. It is needed if the raw data was deleted after the pipeline ran

        Returns
        -------

        """
        num_slices = self.num_slices
        if num_slices is None:
            shape = self._shape_of_raw_data()
            if shape is None and self.rescale_to_target_z is None:
                shape = self.shape_of_preprocessed_data()
            if shape is None:
                raise FileNotFoundError("num_slices is not in the config, and neither the raw nor the (unrescaled) "
                                        "preprocessed data could be opened")
            num_slices = shape[1]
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
        Tries to read from the config file, then the raw data file, then the preprocessed red data

        Restore the leading volumes removed during preprocessing. Older stores lack the removal count, so we
        assume their padding and bigtiff_start_volume settings have not changed. start_volume affects neither length.

        If none of these are found, then raises FileNotFoundError

        Returns
        -------

        """
        num_frames = self.num_frames
        if num_frames is None:
            shape = self._shape_of_raw_data()
            if shape is None:
                shape = self.shape_of_preprocessed_data(include_removed_volumes=True)
            if shape is None:
                raise FileNotFoundError("num_frames is not in the config, and neither the raw nor the "
                                        "preprocessed data could be opened")
            num_frames = shape[0]
        return num_frames

    @property
    def _configured_removed_volumes(self) -> int:
        """Mirror the writer's trimming rule for stores without a recorded count."""
        if self.pad_to_align_with_original:
            return 0
        deprecated = self.cfg_project.config.get('deprecated_dataset_params') or {}
        return max(0, deprecated.get('bigtiff_start_volume') or 0)

    def _shape_of_raw_data(self) -> Optional[tuple]:
        """
        Shape (time, z, y, x) of the raw red data, or None if it can't be opened

        For example, it was deleted, or it is a (legacy) bigtiff and num_slices is not in the config: a bigtiff can't be
        reshaped without it (TiffFormatError, raised before checking if the file exists)
        """
        try:
            dat = self.open_raw_data_as_4d_dask()
        except (FileNotFoundError, TiffFormatError) as e:
            logging.debug(f"Could not open the raw data: {e}")
            return None
        if dat is None:
            return None
        return tuple(dat.shape)

    def shape_of_preprocessed_data(self, red_not_green=True, *, include_removed_volumes=False) -> Optional[tuple]:
        """
        Return the stored (time, z, y, x) shape, optionally restoring the original time dimension.

        Missing or unreadable stores return None so ProjectData can still infer the length from traces.
        """
        if self.cfg_preprocessing is None:
            return None
        fname = self.get_path_to_preprocessed_data(red_not_green=red_not_green)
        try:
            if fname is None or not Path(fname).exists():
                return None
            dat = zarr_reader_folder_or_zipstore(fname)
            if getattr(dat, 'ndim', None) != 4:
                raise ValueError("Expected a four-dimensional video")
            shape = tuple(dat.shape)
            if not include_removed_volumes:
                return shape
            # Zarr loads attributes lazily, so reading them can fail even if the array opened.
            removed = dat.attrs.get(PREPROCESSED_ATTR_REMOVED_VOLUMES)
            if removed is not None and (not isinstance(removed, int) or removed < 0):
                raise ValueError(f"Invalid removed volume count {removed!r}")
        except (zipfile.BadZipFile, OSError, KeyError, ValueError, zarr.errors.MetadataError, NotImplementedError) as e:
            logging.warning(f"Could not read the preprocessed data {fname}: {e!r}")
            return None
        if removed is None:
            removed = self._configured_removed_volumes
        return (shape[0] + removed, *shape[1:])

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
        # Every volume: the settings object is shared by all volumes and both channels, so it must not be changed here
        background = s.background_red if which_channel == 'red' else s.background_green
        if background is None:
            raise BackgroundSubtractionError(f"no {which_channel} background is loaded; call "
                                             f"PreprocessingSettings.prepare_background_subtraction() first")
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
                                       DEBUG: bool = False, *, backgrounds_prepared: bool = False) -> zarr.Array:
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
    backgrounds_prepared: step 0b already checked both channels before writing either one

    Returns
    -------

    """
    if preprocessing_settings is None:
        p = config.get_preprocessing_class()
    else:
        p = preprocessing_settings

    if not backgrounds_prepared:
        p.prepare_background_subtraction()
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

    n_frames, raw_z, height, width = video_dat_4d.shape
    first = 0 if p.starting_plane is None else p.starting_plane
    if isinstance(first, bool) or not isinstance(first, (int, np.integer)) or not 0 <= first < raw_z:
        raise ValueError(f"starting_plane must be an integer from 0 to {raw_z - 1} for {raw_z} saved planes")
    # perform_preprocessing trims the leading planes before optional resampling.
    output_z = raw_z - first if p.rescale_to_target_z is None else p.rescale_to_target_z
    total_sz = (n_frames, output_z, height, width)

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

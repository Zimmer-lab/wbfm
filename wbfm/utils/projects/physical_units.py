import logging
from dataclasses import dataclass
import numpy as np
import pandas as pd
from wbfm.utils.external.custom_errors import IncompleteConfigFileError


def discarded_flyback_planes(raw: dict) -> int:
    """Only add exposures that are absent from the stored volume."""
    saved = raw.get('flyback_saved', False)
    if not isinstance(saved, bool):
        raise IncompleteConfigFileError("flyback_saved must be true or false in the raw data config")
    if saved:
        return 0
    count = raw.get('num_flyback_planes_discarded')
    if not str(count).isdecimal():
        raise IncompleteConfigFileError("Set num_flyback_planes_discarded to a non-negative integer in the "
                                        "acquisition config, or flyback_saved to true if all planes were saved")
    return int(count)


def acquisition_plane_counts(project_cfg):
    """Return saved and additional camera frames per volume, independent of later z cropping or resampling."""
    planes = project_cfg.get_num_slices_robust()
    if planes is None or planes < 1:
        raise IncompleteConfigFileError("Expected a positive number of saved z planes")
    units = project_cfg.config.get('physical_units', {})
    if units.get('num_flyback_planes_discarded') is not None:
        return planes, discarded_flyback_planes(units)

    # Older projects did not record the flyback count in physical_units.
    raw = project_cfg.get_raw_data_config()
    if not raw.has_valid_self_path:
        # Without metadata, retain the historical convention for projects cropped after acquisition.
        original = project_cfg.get_preprocessing_config().config.get('raw_number_of_planes')
        counts = (original, 0) if original and original != planes else (planes, 2)
        logging.warning(f"No raw data config found. Assuming {sum(counts)} camera frames per volume.")
        return counts
    discarded = discarded_flyback_planes(raw.config)
    if raw.config.get('flyback_saved'):
        # Some older projects counted only the retained planes (e.g. 22 of 24).
        original = raw.config.get('num_z_planes')
        if original is None:
            original = project_cfg.get_preprocessing_config().config.get('raw_number_of_planes')
        if original is not None:
            planes = max(int(original), planes)
    return planes, discarded


@dataclass
class PhysicalUnitConversion:
    """Converts from pixels to micrometers, but also to Leifer-specific scaling"""

    zimmer_fluroscence_um_per_pixel_xy: float = 0.325
    zimmer_behavior_um_per_pixel_xy: float = 2.4
    zimmer_um_per_pixel_z: float = 1.5
    zimmer_um_per_pixel_z_neuropal: float = 0.2

    leifer_um_per_unit: float = 84

    volumes_per_second: float = None
    exposure_time: int = None  # Only used if volumes_per_second is not specified

    num_z_slices: int = None
    num_flyback_planes_discarded: int = None  # This should give an error if not properly set

    @property
    def frames_per_second(self):
        return self.volumes_per_second * self.frames_per_volume

    @property
    def frames_per_volume(self):
        if self.num_flyback_planes_discarded is None:
            raise IncompleteConfigFileError("num_flyback_planes_discarded not found; "
                                            "cannot calculate frames_per_volume")
        return self.num_z_slices + self.num_flyback_planes_discarded

    @property
    def time_delta_frame(self):
        return 1 / self.frames_per_second

    @property
    def time_delta_volume(self):
        return 1 / self.volumes_per_second

    @property
    def z_to_xy_ratio(self):
        return self.zimmer_um_per_pixel_z / self.zimmer_fluroscence_um_per_pixel_xy

    @property
    def grid_spacing(self):
        return np.array([self.zimmer_fluroscence_um_per_pixel_xy, self.zimmer_fluroscence_um_per_pixel_xy,
                         self.zimmer_um_per_pixel_z])

    def zimmer2physical_fluorescence(self, vol0_zxy: np.ndarray) -> np.ndarray:
        """
        Assumes that z is the 0th column, and x/y are 1, 2

        Parameters
        ----------
        vol0_zxy - shape is N x 3, where N=number of neurons (or objects)

        Returns
        -------
        zxy_in_phyical - shape is same as input

        """
        # xy, then z
        xy_in_um = vol0_zxy[:, [1, 2]] * self.zimmer_fluroscence_um_per_pixel_xy
        xy_in_physical = xy_in_um

        z_in_um = vol0_zxy[:, [0]] * self.zimmer_um_per_pixel_z
        z_in_physical = z_in_um

        zxy_in_phyical = np.hstack([z_in_physical, xy_in_physical])

        return zxy_in_phyical
    
    def zimmer2physical_final_tracks(self, df_tracks: pd.DataFrame) -> pd.DataFrame:
        """
        Converts the tracks from zimmer coordinates to physical coordinates.
        Assumes that the DataFrame has multiindex columns; top level is the neuron, and second level contains (at least) 'z', 'x', 'y' in pixel space.

        Parameters
        ----------
        df_tracks : pd.DataFrame
            DataFrame containing tracks with columns 'z', 'x', 'y'.

        Returns
        -------
        pd.DataFrame
            DataFrame with converted coordinates in physical units.
        """
        # Convert z, x, y columns to physical units
        df_tracks = df_tracks.copy()
        df_tracks.loc[:, (slice(None), 'z')] *= self.zimmer_um_per_pixel_z
        df_tracks.loc[:, (slice(None), 'x')] *= self.zimmer_fluroscence_um_per_pixel_xy
        df_tracks.loc[:, (slice(None), 'y')] *= self.zimmer_fluroscence_um_per_pixel_xy

        return df_tracks

    def zimmer2physical_fluorescence_single_column(self, dat0: np.ndarray, which_col=0) -> np.ndarray:
        """Converts just a single column, in place"""

        dat0[:, which_col] *= self.z_to_xy_ratio
        return dat0

    def zimmer2physical_behavior(self, frame0_xy: np.ndarray) -> np.ndarray:
        # Assume no z coordinate
        xy_in_um = frame0_xy * self.zimmer_behavior_um_per_pixel_xy

        return xy_in_um

    def zimmer2leifer(self, vol0_zxy: np.ndarray) -> np.ndarray:
        """ Target: 1 unit = 84 um, and xyz from zxy"""

        # xy, then z
        xy_in_um = vol0_zxy[:, [1, 2]] * self.zimmer_fluroscence_um_per_pixel_xy
        xy_in_leifer = xy_in_um / self.leifer_um_per_unit

        z_in_um = vol0_zxy[:, [0]] * self.zimmer_um_per_pixel_z
        z_in_leifer = z_in_um / self.leifer_um_per_unit

        zxy_in_leifer = np.hstack([z_in_leifer, xy_in_leifer])
        xyz_in_leifer = zxy_in_leifer[:, [2, 1, 0]]

        xyz_in_leifer -= np.mean(xyz_in_leifer, axis=0)

        return xyz_in_leifer

    def leifer2zimmer(self, vol0_xyz_leifer: np.ndarray) -> np.ndarray:
        """Tries to invert zimmer2leifer, but does not know the original mean value"""

        # xy, then z
        xy_in_um = vol0_xyz_leifer[:, [0, 1]] * self.leifer_um_per_unit
        xy_in_zimmer = xy_in_um / self.zimmer_fluroscence_um_per_pixel_xy

        z_in_um = vol0_xyz_leifer[:, [2]] * self.leifer_um_per_unit
        z_in_zimmer = z_in_um / self.zimmer_um_per_pixel_z

        zxy_in_zimmer = np.hstack([z_in_zimmer, xy_in_zimmer])
        xyz_in_zimmer = zxy_in_zimmer[:, [2, 1, 0]]

        xyz_in_zimmer -= np.min(xyz_in_zimmer, axis=0)

        return xyz_in_zimmer

    @staticmethod
    def load_from_config(project_cfg, DEBUG=False, volume_only=False):

        if 'physical_units' not in project_cfg.config:
            project_cfg.logger.warning("Using default physical unit conversions")
            return PhysicalUnitConversion()

        opt = project_cfg.config['physical_units'].copy()
        camera_fps = opt.pop('camera_fps', 1000)
        if volume_only and opt.get('volumes_per_second') is not None:
            # Paper traces use volume time and voxel spacing. Flyback only affects camera-frame time.
            return PhysicalUnitConversion(**opt)

        if opt.get('volumes_per_second') is None and opt.get('exposure_time') in (None, ''):
            # Older projects may have an exposure only in the acquisition config.
            try:
                opt['exposure_time'] = project_cfg.get_raw_data_config().config.get('exposure_time')
            except (AttributeError, FileNotFoundError, IncompleteConfigFileError):
                pass
            if opt.get('exposure_time') in (None, ''):
                raise IncompleteConfigFileError("exposure_time is required when volumes_per_second is unspecified "
                                                f"({project_cfg.config.get('project_dir', '')})")

        opt['num_z_slices'], opt['num_flyback_planes_discarded'] = acquisition_plane_counts(project_cfg)
        units = PhysicalUnitConversion(**opt)
        if units.volumes_per_second is None:
            units.volumes_per_second = camera_fps / units.exposure_time / units.frames_per_volume
        if DEBUG:
            print(f"Using {units.volumes_per_second} volumes per second and {units.frames_per_volume} "
                  "camera frames per volume")
        return units

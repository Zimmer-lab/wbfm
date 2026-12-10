import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics.pairwise import euclidean_distances, nan_euclidean_distances
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

from wbfm.utils.general.compute_resources import usable_cpus
from wbfm.utils.general.high_performance_pandas import get_names_from_df
from wbfm.utils.tracklets.ppca_reconstruction import reconstruct_distances


def _normalize_over_time(all_dist):
    mean = np.nanmean(all_dist, axis=0)
    std = np.nanstd(all_dist, axis=0)
    return (all_dist - mean) / std


def normalize_3d(all_dist):
    with warnings.catch_warnings():
        warnings.simplefilter(action='ignore', category=RuntimeWarning)
        return _normalize_over_time(all_dist)


def _frame_distances(positions):
    # A missing detection usually lacks all three coordinates. Keep sklearn's squared distances and
    # its divide/multiply rounding even for complete pairs. Partially observed points need the general metric.
    if positions.dtype not in (np.float32, np.float64):
        return nan_euclidean_distances(positions)
    # sklearn's missing-value correction also multiplies squared coordinates by zero. Preserve its
    # nonfinite results on inputs where those squares can overflow in the original dtype.
    if np.any(np.abs(positions) > np.sqrt(np.finfo(positions.dtype).max / positions.shape[1])):
        return nan_euclidean_distances(positions)
    missing = np.isnan(positions)
    absent = missing.all(axis=1)
    if np.any(missing.any(axis=1) != absent):
        return nan_euclidean_distances(positions)
    points = positions.copy(order='K')
    points[absent] = 0
    squared = euclidean_distances(points, squared=True)
    squared[absent, :] = np.nan
    squared[:, absent] = np.nan
    squared /= points.shape[1]
    squared *= points.shape[1]
    return np.sqrt(squared, out=squared)


@dataclass
class OutlierRemoval:
    names: List[str]

    ppca_dimension: int = 3  # Chosen via swaps on ground truth tracks
    learning_rate: float = 1.0
    std_threshold_min: float = 2.0
    std_threshold_factor: float = 3.0
    immediate_removal_threshold: float = 6.0

    num_outliers_tol: int = 20

    verbose: int = 1

    all_zxy_3d_original: np.ndarray = None
    df_traces: pd.DataFrame = None

    _all_zxy_3d: np.ndarray = None
    _distance_positions: np.ndarray = field(default=None, init=False, repr=False)
    _all_dist_flattened: np.ndarray = None
    _all_dist: np.ndarray = None
    _all_dist_diff: np.ndarray = None
    total_matrix_to_remove: np.ndarray = None

    all_matrices_to_remove: List[np.ndarray] = None
    all_outlier_values: List[np.ndarray] = None
    cpu_limit: Optional[int] = None

    def __post_init__(self):
        self.all_matrices_to_remove = []
        self.all_outlier_values = []

    def _pool_size(self, maximum):
        workers = min(usable_cpus(), maximum)
        return min(workers, self.cpu_limit) if self.cpu_limit is not None else workers

    @staticmethod
    def load_from_project(project_data, names=None, min_nonnan=None, verbose=0, **kwargs):

        from wbfm.utils.general.utils_paper import channel_mode_for_project
        from wbfm.utils.projects.utils_project_status import available_trace_table, trace_neuron_names

        channel_mode = channel_mode_for_project('ratio', getattr(project_data, 'is_single_channel', False))
        available = trace_neuron_names(project_data, channel_mode)
        if not available:
            channel_mode = 'green' if project_data.green_traces is not None else 'red'
            available = trace_neuron_names(project_data, channel_mode)
        traces = available_trace_table(project_data, channel_mode)
        if names is None:
            names = available
            if min_nonnan is not None:
                # Ordinary projects use the reference table for tracking coverage.
                coverage = traces if 'has_project_neuron_ids' in traces.attrs else available_trace_table(project_data)
                tracked = project_data.well_tracked_neuron_names(min_nonnan=min_nonnan, traces=coverage)
                names = [name for name in names if name in tracked]
        df_traces = project_data.calc_default_traces(channel_mode=channel_mode, neuron_names=tuple(names))
        return OutlierRemoval.load_project_positions(project_data, names, traces, df_traces, verbose, **kwargs)

    @staticmethod
    def load_project_positions(project_data, names, traces=None, df_traces=None, verbose=0, **kwargs):
        from wbfm.utils.projects.utils_project_status import available_trace_table, trace_tables_share_neuron_ids

        coords = ['z', 'x', 'y']
        if traces is None:
            traces = available_trace_table(project_data)
        names = sorted(names)  # load_from_arrays groups coordinates in column-name order.
        columns = pd.MultiIndex.from_product([names, coords])
        # final_tracks is loaded lazily and can be large.
        for field in ('red_traces', 'green_traces', 'final_tracks'):
            table = getattr(project_data, field, None)
            if not trace_tables_share_neuron_ids(traces, table):
                continue
            if any(all((name, coord) in table for coord in coords) for name in names):
                # Keep cache columns aligned with neuron_names even when a centroid is absent.
                all_zxy = table.reindex(columns=columns)
                break
        else:
            raise ValueError("No measured xyz positions for the selected neurons")

        units = project_data.physical_unit_conversion
        if units is not None:
            all_zxy.loc[:, (slice(None), 'z')] *= units.z_to_xy_ratio
        return OutlierRemoval.load_from_arrays(all_zxy, coords, df_traces, names, verbose, **kwargs)

    @staticmethod
    def load_from_arrays(all_zxy, coords, df_traces, names, verbose, **kwargs):
        all_zxy = all_zxy.sort_index(axis='columns')
        all_zxy_3d = all_zxy.to_numpy().reshape(all_zxy.shape[0], -1, len(coords))
        # Removing a detection writes NaN. Keep the original precision of floating-point tracks.
        if np.issubdtype(all_zxy_3d.dtype, np.integer):
            all_zxy_3d = all_zxy_3d.astype(float)
        # Save
        obj = OutlierRemoval(names,
                             verbose=verbose,
                             df_traces=df_traces,
                             all_zxy_3d_original=all_zxy_3d.copy(),
                             _all_zxy_3d=all_zxy_3d,
                             **kwargs)
        obj.get_pairwise_distances()
        return obj

    @staticmethod
    def load_from_df(df_tracks, df_traces=None, verbose=0, **kwargs):

        coords = ['z', 'x', 'y']
        names = get_names_from_df(df_tracks, to_sort=False)

        all_zxy = df_tracks.loc[:, (names, coords)].copy()
        obj = OutlierRemoval.load_from_arrays(all_zxy, coords, df_traces, names, verbose, **kwargs)
        return obj

    def get_pairwise_distances(self):
        positions = self._all_zxy_3d
        if not len(positions):
            raise ValueError("At least one time point is required for pairwise distances")
        first = _frame_distances(positions[0])
        all_dist = np.empty((len(positions),) + first.shape, dtype=first.dtype)
        all_dist[0] = first

        def fill_frame(t):
            all_dist[t] = _frame_distances(positions[t])

        # Each BLAS product has only three coordinates. Parallelize over frames and avoid nested BLAS pools.
        with threadpool_limits(limits=1, user_api='blas'), ThreadPoolExecutor(self._pool_size(8)) as pool:
            list(pool.map(fill_frame, range(1, len(positions))))
        self._distance_positions = positions.copy()
        all_dist_flattened = all_dist.reshape(all_dist.shape[0], -1)
        self._all_dist_flattened = all_dist_flattened
        self._all_dist = all_dist
        return all_dist, all_dist_flattened

    def calc_outlier_indices_using_ppca(self) -> np.ndarray:
        ppca_dimension = self.ppca_dimension
        learning_rate = self.learning_rate
        verbose = self.verbose

        all_dist_flattened = self._all_dist_flattened
        all_dist = self._all_dist
        names = self.names

        if verbose > 1:
            print("Building low dimensional manifold...")
        scaler = StandardScaler()
        scaler.fit(all_dist_flattened)
        dat_normalized = scaler.transform(all_dist_flattened)

        # PPCA.fit silently drops columns (neuron pairs) with fewer than min_obs observations, e.g. two tracks that are
        # never present at the same time; its reconstruction then has fewer columns than the scaler, which used to
        # raise and skip outlier removal for the whole project. Fit on the kept columns and leave the others NaN.
        min_obs = 10
        valid_columns = np.sum(~np.isnan(dat_normalized), axis=0) >= min_obs
        if np.count_nonzero(valid_columns & (scaler.var_ > 0)) < ppca_dimension:
            # There are too few observed, varying pair distances to fit the manifold.
            matrix = np.zeros(all_dist.shape[:2], dtype=bool)
            self.all_matrices_to_remove.append(matrix)
            self.all_outlier_values.append(np.full(matrix.shape, np.nan))
            if self.total_matrix_to_remove is None:
                self.total_matrix_to_remove = matrix.copy()
            return matrix

        with warnings.catch_warnings():
            warnings.simplefilter(action='ignore', category=RuntimeWarning)
            reconstruction = reconstruct_distances(dat_normalized, valid_columns, ppca_dimension, verbose > 1)
        if valid_columns.all():
            full_time_reconstruction = reconstruction
        else:
            full_time_reconstruction = np.full(dat_normalized.shape, np.nan)
            full_time_reconstruction[:, valid_columns] = reconstruction
        del reconstruction, dat_normalized
        all_dist_imputed = scaler.inverse_transform(full_time_reconstruction, copy=False).reshape(all_dist.shape)

        # Each pair normalizes independently along time. Working on a few complete neurons at a time
        # keeps the temporary distance and median arrays bounded, including for recordings with many NaNs.
        all_dist_diff = np.empty_like(all_dist_imputed)
        dat_outliers = np.empty(all_dist.shape[:2], dtype=all_dist_diff.dtype)
        bytes_per_neuron = all_dist.shape[0] * all_dist.shape[1] * all_dist_imputed.itemsize
        group_size = max(1, min(8, 96 * 1024**2 // bytes_per_neuron))

        def score_group(start):
            group = slice(start, start + group_size)
            diff = _normalize_over_time(all_dist_imputed[:, group]) - _normalize_over_time(all_dist[:, group])
            diff = _normalize_over_time(np.abs(diff, out=diff))
            all_dist_diff[:, group] = diff
            dat_outliers[:, group] = np.nanmedian(diff, axis=2, overwrite_input=True)

        with warnings.catch_warnings():
            warnings.simplefilter(action='ignore', category=RuntimeWarning)
            with ThreadPoolExecutor(self._pool_size(4)) as pool:
                list(pool.map(score_group, range(0, all_dist.shape[1], group_size)))

        # Get individual outliers, and decide which to remove in this iteration
        with warnings.catch_warnings():
            warnings.simplefilter(action='ignore', category=RuntimeWarning)
            all_thresholds = self.std_threshold_factor * np.nanstd(dat_outliers, axis=0)
            all_thresholds = np.stack([all_thresholds, self.std_threshold_min * np.ones(len(all_thresholds))])
            all_thresholds = np.max(all_thresholds, axis=0)

        matrix_to_remove = np.zeros_like(dat_outliers, dtype=bool)
        for i, name in enumerate(names):
            these_values = dat_outliers[:, i]
            # First immediately remove some
            ind_immediate = np.where(these_values - np.nanmean(these_values) > self.immediate_removal_threshold)[0]
            if len(ind_immediate) > 0:
                matrix_to_remove[ind_immediate, i] = True
                these_values[ind_immediate] = np.nan

            # Take the top percentage of the time points over the threshold
            num_outliers = np.sum(these_values - np.nanmean(these_values) > all_thresholds[i])
            if num_outliers == 0:
                continue
            num_to_remove = int(num_outliers*learning_rate)
            if num_to_remove == 0:
                num_to_remove = 1
            ind_sort = np.argsort(-these_values)
            ind_to_remove = ind_sort[:num_to_remove]

            matrix_to_remove[ind_to_remove, i] = True

            # if name == 'neuron_060':
            #     print(num_outliers, num_to_remove)

        self.all_matrices_to_remove.append(matrix_to_remove)
        self.all_outlier_values.append(dat_outliers)
        self._all_dist_diff = all_dist_diff
        if self.total_matrix_to_remove is None:
            self.total_matrix_to_remove = matrix_to_remove.copy()
        else:
            self.total_matrix_to_remove = self.total_matrix_to_remove | matrix_to_remove

        return matrix_to_remove

    def remove_outliers_from_zxy(self):
        matrix_to_remove = self.all_matrices_to_remove[-1]
        self._all_zxy_3d[matrix_to_remove, :] = np.nan

    def iteratively_remove_outliers_using_ppca(self, max_iter=8, DEBUG=False, DEBUG_name='neuron_017'):
        """

        Parameters
        ----------
        max_iter: Chosen based on ground truth swaps
        DEBUG
        DEBUG_name

        Returns
        -------

        """
        if max_iter <= 0:
            return
        # Also support callers that changed the coordinates since loading or fitting the last time.
        if (self._distance_positions is None or self._all_zxy_3d.dtype.kind not in 'fi'
                or not np.array_equal(self._all_zxy_3d, self._distance_positions, equal_nan=True)):
            self.get_pairwise_distances()
        for iteration in tqdm(range(max_iter), leave=False):
            if iteration:
                # The only change was removing whole detections. All other pair distances are still exact.
                removed = self.all_matrices_to_remove[-1]
                self._all_dist[removed] = np.nan
                self._all_dist.swapaxes(1, 2)[removed] = np.nan
                self._distance_positions[removed] = np.nan
            self.calc_outlier_indices_using_ppca()
            self.remove_outliers_from_zxy()

            if DEBUG:
                # self.plot_outlier_all_lines(DEBUG_name)
                self.plot_outlier_values(DEBUG_name)

            num_removed = np.sum(self.all_matrices_to_remove[-1])

            if self.verbose > 0:
                print(f"Removed {num_removed} outliers "
                      f"(total={np.sum(self.total_matrix_to_remove)})")

            if num_removed <= self.num_outliers_tol:
                if self.verbose > 0:
                    print("Reached tolerance")
                break
        else:
            if self.verbose > 0:
                print("Outlier removal ended before convergence (this is normal)")

    def plot_before_after(self, neuron_name, z_not_traces=True):
        i_trace = self.names.index(neuron_name)

        mask_remove = self.total_matrix_to_remove[:, i_trace]
        ind_remove = np.where(mask_remove)[0]

        if z_not_traces:
            y0 = self.all_zxy_3d_original[:, i_trace, 0]
            y1 = self._all_zxy_3d[:, i_trace, 0]
        else:
            y0 = self.df_traces[neuron_name]
            y1 = y0.copy()
            y1[mask_remove] = np.nan
        df = pd.DataFrame([y0, y1], index=['Original', 'Filtered']).T
        y_remove = y0[mask_remove]

        fig = px.line(df, title=f"Num removed = {len(ind_remove)}")
        # print(ind_remove)
        fig.add_trace(go.Scatter(x=ind_remove, y=y_remove, mode='markers'))
        fig.show()

    def plot_outlier_values(self, neuron_name):
        i_trace = self.names.index(neuron_name)

        trace = self.all_outlier_values[0][:, i_trace].copy()
        trace -= np.nanmean(trace)

        fig = px.line(trace)
        fig.add_hline(np.max([self.std_threshold_factor * np.nanstd(trace), self.std_threshold_min]))

        # Show which points were removed in which iteration
        for i, iteration_mask_remove in enumerate(self.all_matrices_to_remove):
            mask_remove = iteration_mask_remove[:, i_trace]
            y_remove = trace[mask_remove]
            ind_remove = np.where(mask_remove)[0]
            fig.add_trace(go.Scatter(x=ind_remove, y=y_remove, mode='markers', name=f'iteration {i}'))

        fig.show()

    def plot_outlier_all_lines(self, neuron_name):
        i_trace = self.names.index(neuron_name)

        trace_mat = self._all_dist_diff[:, i_trace, :].copy()
        trace_mat = trace_mat - np.nanmean(trace_mat, axis=0)
        trace_mat = pd.DataFrame(trace_mat, columns=self.names)

        mask_remove = self.total_matrix_to_remove[:, i_trace]
        y_remove = trace_mat[neuron_name][mask_remove]
        ind_remove = np.where(mask_remove)[0]

        fig = px.line(trace_mat, title=f"Num removed = {len(ind_remove)}")
        fig.add_hline(self.std_threshold_min)
        fig.add_trace(go.Scatter(x=ind_remove, y=y_remove, mode='markers'))
        fig.show()

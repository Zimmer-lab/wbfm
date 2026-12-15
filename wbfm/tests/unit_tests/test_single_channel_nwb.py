"""
NWB export / import of single-channel projects (dataset_params.single_channel), plus a two-channel regression test.

Everything is built in memory (a few neurons, a handful of tiny volumes) and written to tmp_path; no cluster data.
The ProjectData attributes used by nwb_using_project_data are provided by a small stand-in object, following the
single-channel convention: red and green are the same data and two-channel trace modes raise ValueError.
"""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import dask.array as da
import h5py
import numpy as np
import pandas as pd
import pytest

import wbfm.utils.nwb.utils_nwb_export as nwb_export
from wbfm.utils.nwb.utils_nwb_export import (SINGLE_CHANNEL_DFF_TRACE_MODE, TWO_CHANNEL_DFF_TRACE_MODE,
                                             get_nwb_paper_trace_modes, nwb_calcium_data_to_red_green,
                                             nwb_using_project_data)
from wbfm.utils.projects.finished_project_data import ProjectData

# Distinct sizes > 1, so axis mix-ups and squeezes are caught
T, Z, X, Y = 6, 3, 8, 10
NEURONS = ['neuron_001', 'neuron_002', 'neuron_003']
SINGLE_CHANNEL_MODES = ('red', 'green', SINGLE_CHANNEL_DFF_TRACE_MODE)


class _Activity(dict):
    @property
    def data_interfaces(self):
        return self


def _tracking_df(rng, intensity_scale):
    """Traces dataframe as in red_traces / green_traces: columns (neuron, feature), index = time."""
    cols = {}
    for i, name in enumerate(NEURONS):
        cols[(name, 'area')] = rng.integers(5, 20, T).astype(float)
        cols[(name, 'intensity_image')] = intensity_scale * rng.random(T)
        cols[(name, 'label')] = np.full(T, i + 1, dtype=float)
        cols[(name, 'x')] = np.full(T, 1.0 + i)
        cols[(name, 'y')] = np.full(T, 2.0 + i)
        cols[(name, 'z')] = np.full(T, 1.0)
    df = pd.DataFrame(cols)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df


def _final_tracks():
    cols = {}
    for i, name in enumerate(NEURONS):
        cols[(name, 'x')] = np.full(T, 1.0 + i)
        cols[(name, 'y')] = np.full(T, 2.0 + i)
        cols[(name, 'z')] = np.full(T, 1.0)
        cols[(name, 'likelihood')] = np.ones(T)
        cols[(name, 'raw_segmentation_id')] = np.full(T, i + 1, dtype=float)
    df = pd.DataFrame(cols)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df


def _paper_traces(rng, offset):
    return pd.DataFrame({name: offset + rng.random(T) for name in NEURONS})


class _FakeProjectData:
    """The subset of ProjectData that nwb_using_project_data uses."""

    def __init__(self, single_channel: bool, seed=0):
        rng = np.random.default_rng(seed)
        self.is_single_channel = single_channel
        self.shortened_name = 'synthetic_single' if single_channel else 'synthetic_two'
        self.raw_data_dir = '/data/ZIM2165_Gcamp7b_worm1/2022-11-27_15-14_ZIM2165_worm1_GC7b'
        self.project_config = SimpleNamespace(
            is_single_channel=single_channel,
            get_nwb_config=self._no_nwb_config,
            get_raw_data_config=lambda: SimpleNamespace(has_valid_self_path=False),
            get_preprocessing_class=lambda: self.preprocessing,
        )
        self.physical_unit_conversion = SimpleNamespace(grid_spacing=[0.3, 0.3, 1.5], volumes_per_second=3.5,
                                                        frames_per_second=10.0)
        self.data_cacher = SimpleNamespace(raise_if_caches_stale=lambda: None)
        self.worm_posture_class = SimpleNamespace(has_full_kymograph=False)

        green_video = rng.integers(0, 1000, (T, Z, X, Y)).astype(np.uint16)
        self.green_data = green_video
        self.green_traces = _tracking_df(rng, 100.0)
        if single_channel:
            # Convention: one channel aliased to both names
            self.red_data = self.green_data
            self.red_traces = self.green_traces
        else:
            self.red_data = rng.integers(0, 1000, (T, Z, X, Y)).astype(np.uint16)
            self.red_traces = _tracking_df(rng, 50.0)

        seg = np.zeros((T, Z, X, Y), dtype=np.uint8)
        for i in range(len(NEURONS)):
            seg[:, 1, 1 + i, 2 + i] = i + 1
        self.segmentation = seg
        self.final_tracks = _final_tracks()

        modes = SINGLE_CHANNEL_MODES if single_channel else ('red', 'green', TWO_CHANNEL_DFF_TRACE_MODE)
        self.paper_traces = {mode: _paper_traces(rng, 10.0 * (j + 1)) for j, mode in enumerate(modes)}
        self.paper_trace_calls = []

        raw_red = da.from_array(self.red_data + 1)
        raw_green = raw_red if single_channel else da.from_array(self.green_data + 1)
        self.preprocessing = SimpleNamespace(
            background_offsets=None, reset_background_per_pixel=75,
            open_raw_data_as_4d_dask=lambda red_not_green=True: raw_red if red_not_green else raw_green)

    @staticmethod
    def _no_nwb_config():
        raise FileNotFoundError("no nwb config in this synthetic project")

    def neuron_name_to_manual_id_mapping(self, **kwargs):
        return {}

    def calc_paper_traces(self, channel_mode='dr_over_r_50', **kwargs):
        self.paper_trace_calls.append(channel_mode)
        if channel_mode not in self.paper_traces:
            raise ValueError(f"channel_mode {channel_mode} not valid for this (synthetic) project")
        return self.paper_traces[channel_mode].copy()


@pytest.fixture
def full_export(monkeypatch):
    monkeypatch.setattr(nwb_export, 'check_all_needed_data_for_step', lambda *args, **kwargs: True)

    def _export(project, output_folder, include_image_data=True, **kwargs):
        _, fname = nwb_using_project_data(project, include_image_data=include_image_data,
                                          output_folder=str(output_folder), **kwargs)
        return fname
    return _export


def _load(fname):
    project = ProjectData.load_final_project_data_from_nwb(fname)
    return project


def _close(project):
    if getattr(project, '_nwb_io', None) is not None:
        project._nwb_io.close()


def _expected_trace_matrix(project, mode):
    return project.paper_traces[mode][NEURONS].to_numpy()


# ---------------------------------------------------------------------------------------------------------------
# Single channel
# ---------------------------------------------------------------------------------------------------------------

def test_paper_trace_modes_per_channel():
    assert get_nwb_paper_trace_modes(False) == {'red': 'red', 'green': 'green', 'ratio': TWO_CHANNEL_DFF_TRACE_MODE}
    assert get_nwb_paper_trace_modes(True) == {'green': 'green', 'ratio': SINGLE_CHANNEL_DFF_TRACE_MODE}


def test_single_channel_export_structure(tmp_path, full_export):
    project = _FakeProjectData(single_channel=True)
    fname = full_export(project, tmp_path)

    # Only single-channel trace modes are requested (two-channel modes would raise on a real project)
    assert sorted(set(project.paper_trace_calls)) == sorted(['green', SINGLE_CHANNEL_DFF_TRACE_MODE])

    with h5py.File(fname, 'r') as f:
        # One channel, stored once: TXYZC with C = 1
        dat = f['acquisition/CalciumImageSeries/data']
        assert dat.shape == (T, X, Y, Z, 1)
        np.testing.assert_array_equal(dat[..., 0], project.green_data.transpose((0, 2, 3, 1)))

        module = f['processing/CalciumActivity']
        assert 'ReferenceFluorescence' not in module
        assert 'SignalFluorescence' in module
        assert 'SignalDFoF' in module
        assert list(module['order_optical_channels/channels'][:].astype(str)) == ['488.0-525.0-50.0m']

        # Signal = background-subtracted channel trace, DFoF = single-channel dF/F
        signal = module['SignalFluorescence/SignalCalciumImResponseSeries/data'][:]
        dff = module['SignalDFoF/SignalCalciumImResponseSeries/data'][:]
        np.testing.assert_allclose(signal, _expected_trace_matrix(project, 'green'))
        np.testing.assert_allclose(dff, _expected_trace_matrix(project, SINGLE_CHANNEL_DFF_TRACE_MODE))
        description = module['SignalDFoF/SignalCalciumImResponseSeries'].attrs['description']
        assert 'dF/F' in description and SINGLE_CHANNEL_DFF_TRACE_MODE in description

        # One optical channel (the GCaMP signal) on the imaging volume
        optical = [k for k in f['general/optophysiology/CalciumImVol'].keys() if k not in ('order_optical_channels',)]
        assert 'GFP-GCaMP' in optical and 'mScarlet' not in optical


def test_single_channel_export_uses_measured_red_video_and_offset(tmp_path, full_export):
    # Step 4 can measure just red even when both preprocessed videos exist.
    project = _FakeProjectData(single_channel=True)
    project.red_data = np.full_like(project.green_data, 51)
    project.green_data[:] = 83
    project.preprocessing.background_offsets = {'red': 40, 'green': 60}
    with h5py.File(full_export(project, tmp_path), 'r') as f:
        np.testing.assert_array_equal(f['scratch/wbfm_background_offsets'][:], [40])
        np.testing.assert_array_equal(f['acquisition/CalciumImageSeries/data'][:], 51)


def test_single_channel_export_without_image_data(tmp_path, full_export):
    project = _FakeProjectData(single_channel=True)
    fname = full_export(project, tmp_path, include_image_data=False)
    with h5py.File(fname, 'r') as f:
        assert 'CalciumImageSeries' not in f['acquisition']
        module = f['processing/CalciumActivity']
        assert 'ReferenceFluorescence' not in module
        assert list(module['order_optical_channels/channels'][:].astype(str)) == ['488.0-525.0-50.0m']


@pytest.mark.parametrize('channel_mode,calculation_mode,rate', [('green', 'integration', 3.5),
                                                              ('SignalDFoF', 'stored', 7.0)])
def test_no_images_high_pass_uses_response_rate(tmp_path, full_export, channel_mode, calculation_mode, rate):
    project = _FakeProjectData(single_channel=True)
    fname = full_export(project, tmp_path, include_image_data=False)
    if channel_mode == 'SignalDFoF':
        with h5py.File(fname, 'r+') as f:
            f['processing/CalciumActivity/SignalDFoF/SignalCalciumImResponseSeries/starting_time'].attrs['rate'] = rate
    loaded = _load(fname)
    try:
        options = dict(channel_mode=channel_mode, calculation_mode=calculation_mode, neuron_name=NEURONS[0],
                       bleach_correct=False, high_pass_bleach_correct=True, high_pass_sigma_seconds=0.25)
        _, expected = loaded.calculate_traces(**options, volumes_per_second=rate)
        _, filtered = loaded.calculate_traces(**options)
        assert loaded.physical_unit_conversion.volumes_per_second == 3.5
        pd.testing.assert_series_equal(filtered, expected)
    finally:
        _close(loaded)


def _remove_project_ids(fname):
    with h5py.File(fname, 'r+') as f:
        rois = f['processing/CalciumActivity/CalciumSeriesSegmentationCoords/Seg_tpoint_0']
        if 'project_neuron_id' in rois:
            del rois['project_neuron_id']
            rois.attrs['colnames'] = [col for col in rois.attrs['colnames'] if col != 'project_neuron_id']


def _load_hybrid(tmp_path, fname, project, local_traces=True, local_tracks=True, **reader_options):
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project

    sp = make_synthetic_project(tmp_path, single_channel=project.project_config.is_single_channel,
                                num_frames=T, num_neurons=len(NEURONS))
    local = ProjectData.load_final_project_data_from_config(str(sp.project_config_fname))
    if local_traces:
        local.red_traces, local.green_traces = project.red_traces, project.green_traces
    if not local_tracks:
        local.final_tracks = None
    nc = local.project_config.get_nwb_config()
    nc.config['nwb_filename'] = str(fname)
    nc.update_self_on_disk()
    return ProjectData.load_final_project_data(local, allow_hybrid_loading=True, initialization_kwargs=reader_options)


@pytest.mark.parametrize('kept,legacy,manual_ids', [(NEURONS[1:], False, {'neuron_003': 'AVAL'}),
                                                   (NEURONS[2:], False, {'neuron_003': 'AVAL'}),
                                                   (NEURONS[1:], True, {}), (NEURONS[1:], True, {'neuron_003': 'AVAL'})])
def test_hybrid_filtered_dff_keeps_project_neuron_ids(tmp_path, full_export, kept, legacy, manual_ids):
    project = _FakeProjectData(single_channel=True)
    project.neuron_name_to_manual_id_mapping = lambda **kwargs: manual_ids
    expected = project.paper_traces[SINGLE_CHANNEL_DFF_TRACE_MODE][kept]
    project.paper_traces = {mode: df[kept].rename(columns=manual_ids)
                            for mode, df in project.paper_traces.items()}
    fname = full_export(project, tmp_path, include_image_data=False)
    if legacy:
        _remove_project_ids(fname)

    loaded = _load_hybrid(tmp_path, fname, project, local_traces=len(kept) > 1)
    try:
        if legacy and manual_ids:
            assert loaded.nwb_dff_traces is None
        else:
            pd.testing.assert_frame_equal(loaded.nwb_dff_traces.sort_index(axis=1), expected)
        if len(kept) == 1:
            name, = kept
            for feature in ('x', 'label'):
                np.testing.assert_array_equal(loaded.green_traces[name, feature], project.green_traces[name, feature])
    finally:
        _close(loaded)


def test_single_channel_round_trip(tmp_path, full_export):
    project = _FakeProjectData(single_channel=True)
    fname = full_export(project, tmp_path)

    loaded = _load(fname)
    try:
        # The loader duplicates the one channel into red and green, in pipeline order (TZXY)
        assert loaded.red_data.shape == (T, Z, X, Y)
        np.testing.assert_array_equal(np.asarray(loaded.red_data), project.green_data)
        np.testing.assert_array_equal(np.asarray(loaded.green_data), project.green_data)

        # Fluorescence and its exported normalization remain distinct after loading.
        green = loaded.green_traces.xs('intensity_image', level=1, axis=1)[NEURONS].to_numpy()
        red = loaded.red_traces.xs('intensity_image', level=1, axis=1)[NEURONS].to_numpy()
        np.testing.assert_allclose(green, _expected_trace_matrix(project, 'green'))
        np.testing.assert_allclose(loaded.nwb_dff_traces[NEURONS], _expected_trace_matrix(project, SINGLE_CHANNEL_DFF_TRACE_MODE))
        np.testing.assert_allclose(red, green)

        assert loaded.segmentation.shape == (T, Z, X, Y)
        np.testing.assert_array_equal(np.asarray(loaded.segmentation), project.segmentation)
        assert loaded.physical_unit_conversion.volumes_per_second == pytest.approx(3.5)
        assert set(loaded.final_tracks.columns.get_level_values(0)) >= set(NEURONS)
    finally:
        _close(loaded)


def test_single_channel_paper_traces_neuron_sets_must_match(tmp_path, full_export):
    project = _FakeProjectData(single_channel=True)
    project.paper_traces[SINGLE_CHANNEL_DFF_TRACE_MODE] = project.paper_traces[SINGLE_CHANNEL_DFF_TRACE_MODE][
        NEURONS[:2]]
    with pytest.raises(ValueError, match='Neuron sets differ'):
        full_export(project, tmp_path)


# ---------------------------------------------------------------------------------------------------------------
# Two channels (regression: structure must not change)
# ---------------------------------------------------------------------------------------------------------------

def test_two_channel_export_structure(tmp_path, full_export):
    project = _FakeProjectData(single_channel=False)
    fname = full_export(project, tmp_path)

    assert sorted(set(project.paper_trace_calls)) == sorted(['red', 'green', TWO_CHANNEL_DFF_TRACE_MODE])

    with h5py.File(fname, 'r') as f:
        dat = f['acquisition/CalciumImageSeries/data']
        assert dat.shape == (T, X, Y, Z, 2)
        np.testing.assert_array_equal(dat[..., 0], project.red_data.transpose((0, 2, 3, 1)))
        np.testing.assert_array_equal(dat[..., 1], project.green_data.transpose((0, 2, 3, 1)))
        assert f['acquisition/CalciumImageSeries'].attrs['comments'] == \
            "GFP-GCaMP channel is the GCaMP signal, mScarlet is the reference signal"

        module = f['processing/CalciumActivity']
        assert set(module.keys()) == {'CalciumSeriesSegmentation', 'CalciumSeriesSegmentationCoords', 'NeuronIDs',
                                      'NeuronCentroids', 'NeuronSegmentationID', 'ReferenceFluorescence',
                                      'SignalDFoF', 'SignalFluorescence', 'order_optical_channels'}
        assert list(module['order_optical_channels/channels'][:].astype(str)) == \
            ['561.0-617.0-73.0m', '488.0-525.0-50.0m']

        ref = module['ReferenceFluorescence/ReferenceCalciumImResponseSeries/data'][:]
        signal = module['SignalFluorescence/SignalCalciumImResponseSeries/data'][:]
        dff = module['SignalDFoF/SignalCalciumImResponseSeries/data'][:]
        np.testing.assert_allclose(ref, _expected_trace_matrix(project, 'red'))
        np.testing.assert_allclose(signal, _expected_trace_matrix(project, 'green'))
        np.testing.assert_allclose(dff, _expected_trace_matrix(project, TWO_CHANNEL_DFF_TRACE_MODE))
        assert module['SignalDFoF/SignalCalciumImResponseSeries'].attrs['description'] == \
            'dR/R50 fluorescence activity for calcium imaging data'

        optical = list(f['general/optophysiology/CalciumImVol'].keys())
        assert 'GFP-GCaMP' in optical and 'mScarlet' in optical


def test_two_channel_round_trip(tmp_path, full_export):
    project = _FakeProjectData(single_channel=False)
    fname = full_export(project, tmp_path)

    loaded = _load(fname)
    try:
        np.testing.assert_array_equal(np.asarray(loaded.red_data), project.red_data)
        np.testing.assert_array_equal(np.asarray(loaded.green_data), project.green_data)
        red = loaded.red_traces.xs('intensity_image', level=1, axis=1)[NEURONS].to_numpy()
        np.testing.assert_allclose(red, _expected_trace_matrix(project, 'red'))
    finally:
        _close(loaded)


# ---------------------------------------------------------------------------------------------------------------
# Raw-data-only export (incomplete projects) and the channel splitting helper for import
# ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('single_channel', [True, False])
def test_raw_only_export(tmp_path, monkeypatch, single_channel):
    monkeypatch.setattr(nwb_export, 'check_all_needed_data_for_step', lambda *args, **kwargs: False)
    project = _FakeProjectData(single_channel=single_channel)
    _, fname = nwb_using_project_data(project, include_image_data=True, output_folder=str(tmp_path))

    n_channels = 1 if single_channel else 2
    with h5py.File(fname, 'r') as f:
        dat = f['acquisition/RawCalciumImageSeries/data']
        assert dat.shape == (T, X, Y, Z, n_channels)
        np.testing.assert_array_equal(dat[..., 0], (project.red_data + 1).transpose((0, 2, 3, 1)))
        if not single_channel:
            np.testing.assert_array_equal(dat[..., 1], (project.green_data + 1).transpose((0, 2, 3, 1)))
        assert len(f['processing/CalciumActivity/order_optical_channels/channels']) == n_channels

    loaded = _load(fname)
    try:
        assert loaded.is_single_channel == single_channel
        assert loaded.physical_unit_conversion.volumes_per_second == pytest.approx(3.5)
        prep = loaded.project_config.get_preprocessing_class()
        np.testing.assert_array_equal(np.asarray(prep.open_raw_data_as_4d_dask()), project.red_data + 1)
        np.testing.assert_array_equal(np.asarray(prep.open_raw_data_as_4d_dask(False)), project.green_data + 1)
    finally:
        _close(loaded)


@pytest.mark.parametrize('complete', [True, False], ids=['with_traces', 'raw_only'])
@pytest.mark.parametrize('experimenter, expected', [
    (None, None),
    ('Rey, Ulises', ['Rey, Ulises']),
    (['Rey, Ulises', 'Doe, Jane'], ['Rey, Ulises', 'Doe, Jane']),
], ids=['none', 'str', 'list'])
def test_export_experimenter(tmp_path, monkeypatch, complete, experimenter, expected):
    # Both file-creating paths of nwb_using_project_data (full export and raw-data-only) write the experimenter,
    # and only when one is given
    monkeypatch.setattr(nwb_export, 'check_all_needed_data_for_step', lambda *args, **kwargs: complete)
    project = _FakeProjectData(single_channel=False)
    kwargs = {} if experimenter is None else dict(experimenter=experimenter)
    _, fname = nwb_using_project_data(project, include_image_data=False, output_folder=str(tmp_path), **kwargs)

    with h5py.File(fname, 'r') as f:
        # The raw-only path writes no traces
        assert ('RawCalciumImageSeries' in f['acquisition']) != complete
        if expected is None:
            assert 'experimenter' not in f['general']
        else:
            assert [v.decode() if isinstance(v, bytes) else v for v in f['general/experimenter'][:]] == expected

    from pynwb import NWBHDF5IO
    with NWBHDF5IO(fname, 'r') as io:
        nwbfile = io.read()
        assert (None if nwbfile.experimenter is None else list(nwbfile.experimenter)) == expected
        assert nwbfile.lab == 'Zimmer lab'


@pytest.mark.parametrize('shape', [(T, X, Y, Z, 1), (T, X, Y, Z), (1, X, Y, 1, 1), (T, X, Y, Z, 2)])
def test_nwb_calcium_data_to_red_green(shape):
    rng = np.random.default_rng(1)
    dat = rng.integers(0, 100, shape).astype(np.uint16)
    red, green, n_channels = nwb_calcium_data_to_red_green(dat)

    expected_tzxy = (shape[0], shape[3], shape[1], shape[2])
    assert red.shape == expected_tzxy and green.shape == expected_tzxy
    dat_5d = dat if len(shape) == 5 else dat[..., np.newaxis]
    assert n_channels == dat_5d.shape[-1]
    np.testing.assert_array_equal(np.asarray(red), dat_5d[..., 0].transpose((0, 3, 1, 2)))
    green_index = 1 if n_channels > 1 else 0
    np.testing.assert_array_equal(np.asarray(green), dat_5d[..., green_index].transpose((0, 3, 1, 2)))


def test_single_channel_export_warns_about_assumed_optics(tmp_path, full_export, caplog):
    full_export(_FakeProjectData(single_channel=True), tmp_path)
    assert any('assum' in record.message.lower() and '488' in record.message for record in caplog.records)


@pytest.mark.parametrize('single_channel,fallback', [(True, None), (False, None), (True, 0), (False, 23)])
def test_retained_video_offsets_survive_nwb_reextraction(tmp_path, full_export, monkeypatch, single_channel, fallback):
    from wbfm.pipeline import project_initialization, traces
    from wbfm.tests.unit_tests.test_single_channel_creation import WORKTREE_DEFAULTS, make_config
    from wbfm.utils.nwb.utils_nwb_unpack import unpack_nwb_to_project_structure
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig

    project = _FakeProjectData(single_channel)
    offsets = {'red': 0., 'green': 0. if single_channel else 50.}
    if fallback is None:
        project.preprocessing.background_offsets = offsets
    else:
        project.preprocessing.reset_background_per_pixel = fallback
        offsets = dict.fromkeys(('red', 'green'), fallback)
    project.background_per_pixel = 0.  # Already corrected paper traces are independent of the stored videos.
    for channel, offset in offsets.items():
        getattr(project, f'{channel}_data')[:] = 11 + offset
    fname = full_export(project, tmp_path)
    monkeypatch.setattr(project_initialization, 'get_location_of_new_project_defaults', lambda: WORKTREE_DEFAULTS)
    path = project_initialization.build_project_structure_from_nwb_file(
        make_config(tmp_path, tmp_path), fname, copy_nwb_file=True)
    cfg = ModularProjectConfig(str(path))
    pre = cfg.get_preprocessing_config()
    assert pre.config['background_offsets'] == offsets
    # Also exercise a hybrid project that only has an NWB path, without imported calibration in YAML.
    pre.config['background_offsets'] = None
    pre.update_self_on_disk()
    unpack_nwb_to_project_structure(str(path))
    loaded = ProjectData.load_final_project_data(str(path))
    assert loaded.project_config.get_preprocessing_class().background_offsets == offsets
    traces.extract_traces_using_config(loaded)
    result = ProjectData.load_final_project_data(str(path))
    for channel in offsets:
        _, y = result.calculate_traces(channel, 'integration', NEURONS[0], bleach_correct=False)
        np.testing.assert_allclose(y, 11.)  # One voxel per mask


@pytest.mark.parametrize('has_raw,legacy', [(False, False), (True, False), (False, True)])
def test_preprocessing_keeps_only_source_video_offsets(tmp_path, full_export, monkeypatch, has_raw, legacy):
    from wbfm.pipeline import project_initialization
    from wbfm.tests.unit_tests.test_single_channel_creation import WORKTREE_DEFAULTS, make_config
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig

    project = _FakeProjectData(single_channel=True)
    offsets = {'red': 0., 'green': 0.}
    project.preprocessing.background_offsets = offsets
    if has_raw:
        convert = nwb_export.convert_calcium_videos_to_nwb

        def add_both(nwbfile, videos, *args, **kwargs):
            convert(nwbfile, videos, *args, **kwargs)
            convert(nwbfile, {'green': project.green_data + 75}, *args, raw_videos=True)

        monkeypatch.setattr(nwb_export, 'convert_calcium_videos_to_nwb', add_both)
    fname = full_export(project, tmp_path)
    monkeypatch.setattr(project_initialization, 'get_location_of_new_project_defaults', lambda: WORKTREE_DEFAULTS)
    path = project_initialization.build_project_structure_from_nwb_file(
        make_config(tmp_path, tmp_path), fname, copy_nwb_file=True)
    cfg = ModularProjectConfig(str(path))
    pre = cfg.get_preprocessing_config()
    pre.config['do_rigid_alignment'] = False
    if legacy:
        pre.config.update(do_background_subtraction=True, background_offsets=None)
    pre.update_self_on_disk()
    with pytest.warns(RuntimeWarning, match='NWB input') if legacy else nullcontext():
        project_initialization.preprocess_fluorescence_data(cfg, to_zip_zarr_using_7z=False)
    loaded = ProjectData.load_final_project_data(str(path))
    np.testing.assert_array_equal(loaded.red_data[:], project.red_data + (75 if has_raw else 0))
    assert loaded.project_config.get_preprocessing_class().background_offsets == (None if has_raw else offsets)
    if legacy:
        saved = cfg.get_preprocessing_config().config
        assert saved['do_background_subtraction'] is True
        assert saved['background_subtraction_applied'] is False


def test_export_reads_current_video_and_offsets_under_lock(tmp_path, full_export, monkeypatch):
    import zarr
    from wbfm.pipeline import traces
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.utils.general.preprocessing.utils_preprocessing import preprocessing_writer
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig

    sp = make_synthetic_project(tmp_path, num_frames=12, shape_xy=(24, 24), project_name='2026-01-01_12-00_synthetic')
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    traces.full_step_4_make_traces_from_config(cfg, allow_only_global_tracker=True, make_paper_traces=False)
    cached = ProjectData.load_final_project_data(cfg)
    monkeypatch.setattr(cached, 'calc_paper_traces', lambda **kwargs: sp.activity.copy())
    other = ModularProjectConfig(str(sp.project_config_fname))
    pre = other.get_preprocessing_config()
    pre.config.update(background_offsets={'red': 40, 'green': 60})
    for channel, offset in pre.config['background_offsets'].items():
        zarr.open(str(sp.project_dir / f'dat/{channel}.zarr'), mode='r+')[:] = offset + 11
    pre.update_self_on_disk()

    write = nwb_export.NWBHDF5IO.write

    def write_while_locked(*args, **kwargs):
        with pytest.raises(RuntimeError, match='preprocessing.*in progress'):
            with preprocessing_writer(other):
                pass
        return write(*args, **kwargs)

    monkeypatch.setattr(nwb_export.NWBHDF5IO, 'write', write_while_locked)
    fname = full_export(cached, tmp_path)
    with h5py.File(fname, 'r') as f:
        np.testing.assert_array_equal(f['scratch/wbfm_background_offsets'][:], [40, 60])
        video = f['acquisition/CalciumImageSeries/data'][:]
        np.testing.assert_array_equal(video - [40, 60], 11)

    # Losing a channel must not cause the export to reuse the previously open handle.
    pre.config['preprocessed_green_fname'] = None
    pre.update_self_on_disk()
    with pytest.raises(FileNotFoundError, match='green video is missing'):
        full_export(cached, tmp_path)


def test_hybrid_legacy_video_uses_local_fallback_only_for_imported_channel(tmp_path, full_export):
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.utils.projects.finished_project_data import video_background_offsets
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig

    fname = full_export(_FakeProjectData(single_channel=False), tmp_path)
    with h5py.File(fname, 'r+') as f:
        del f['scratch/wbfm_background_offsets']
    sp = make_synthetic_project(tmp_path, num_frames=T, num_neurons=len(NEURONS), background_per_pixel=67)
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    pre = cfg.get_preprocessing_config()
    green = sp.project_dir / pre.config['preprocessed_green_fname']
    unavailable = green.rename(tmp_path / 'offline.zarr')
    pre.config.update(background_offsets={'red': 13, 'green': 0})
    pre.update_self_on_disk()
    nc = cfg.get_nwb_config()
    nc.config['nwb_filename'] = str(fname)
    nc.update_self_on_disk()
    loaded = ProjectData.load_final_project_data(cfg, allow_hybrid_loading=True)
    try:
        assert loaded.green_data is not None
        assert cfg.get_preprocessing_class().background_offsets == {'red': 13, 'green': 67}
        unavailable.rename(green)
        local = ProjectData.load_final_project_data(cfg)
        assert video_background_offsets(local) == {'red': 13, 'green': 0}
        assert cfg.get_preprocessing_class(refresh=True).background_offsets == {'red': 13, 'green': 0}
        assert video_background_offsets(loaded) == {'red': 13, 'green': 67}
    finally:
        _close(loaded)


def test_malformed_video_offsets_raise(tmp_path, full_export):
    project = _FakeProjectData(single_channel=False)
    project.preprocessing.background_offsets = {'red': 0., 'green': 50.}
    fname = full_export(project, tmp_path)
    with h5py.File(fname, 'r+') as f:
        f['scratch/wbfm_background_offsets'][1] = np.nan
    with pytest.raises(ValueError, match='wbfm_background_offsets'):
        _load(fname)


@pytest.mark.parametrize('single_channel', [True, False])
def test_hybrid_inherits_channel_count_from_acquisition(tmp_path, full_export, single_channel):
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    from wbfm.pipeline.project_initialization import _fill_physical_units_from_nwb_file
    fname = full_export(_FakeProjectData(single_channel=single_channel), tmp_path)
    sp = make_synthetic_project(tmp_path, single_channel=False, num_frames=T)
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    cfg.config['dataset_params']['single_channel'] = not single_channel
    cfg.update_self_on_disk()
    prep = cfg.get_preprocessing_config()
    prep.config.update(preprocessed_red_fname=None, preprocessed_green_fname=None, do_rigid_alignment=False)
    prep.update_self_on_disk()
    nc = cfg.get_nwb_config()
    nc.config['nwb_filename'] = str(fname)
    nc.update_self_on_disk()
    p = ProjectData.load_final_project_data(str(sp.project_config_fname), allow_hybrid_loading=True)
    try:
        assert p.is_single_channel == single_channel
        assert p.project_config.get_preprocessing_class().do_rigid_alignment is False
    finally:
        _close(p)
    _fill_physical_units_from_nwb_file(cfg, fname)
    assert ModularProjectConfig(str(sp.project_config_fname)).is_single_channel == single_channel


@pytest.mark.parametrize('marker_mode,stores,override', [
    ('absent', (), False), ('rng_only', (), False), ('saved', (), False),
    ('absent', ('red', 'green'), True), ('absent', ('red',), False),
    ('step4', ('red', 'green'), False), ('absent', ('red', 'green'), False), ('step4', ('green',), False),
], ids=['nwb-only', 'rng-only', 'saved-mode-offline', 'explicit-single', 'red-store',
        'step4-offline', 'legacy-unpacked', 'green-store-step4'])
def test_paper_retry_channel_mode_with_nwb_video(tmp_path, full_export, monkeypatch, marker_mode, stores, override):
    import zarr
    from wbfm.pipeline import traces
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.utils.external.utils_zarr import zip_raw_data_zarr
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig

    sp = make_synthetic_project(tmp_path, single_channel=True, num_frames=24, shape_xy=(24, 24))
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    marker = sp.project_dir / '4-traces/raw_traces_complete.npz'
    if marker_mode != 'step4':
        traces.full_step_4_make_traces_from_config(cfg, allow_only_global_tracker=True, make_paper_traces=False)
        if marker_mode == 'rng_only':
            with np.load(marker) as state:
                rng = {k: state[k] for k in state.files if k != 'single_channel'}
            np.savez(marker, **rng)
        elif marker_mode != 'saved':
            marker.unlink()

    if override or stores:
        # The unpacker used to leave the template's false flag in place.
        cfg.config['dataset_params']['single_channel'] = override
    else:
        del cfg.config['dataset_params']['single_channel']
    cfg.update_self_on_disk()
    prep = cfg.get_preprocessing_config()
    prep.config.update(preprocessed_red_fname=None, preprocessed_green_fname=None)
    signal = np.asarray(zarr.open(str(sp.project_dir / 'dat/data.zarr'), mode='r'))
    for color in stores:
        path = sp.project_dir / 'dat' / f'preprocessed_{color}.zarr'
        zarr.save(str(path), signal)
        prep.config[f'preprocessed_{color}_fname'] = str(zip_raw_data_zarr(path).relative_to(sp.project_dir))
    prep.update_self_on_disk()
    project = _FakeProjectData(single_channel=not override)
    project.red_data = project.green_data
    filename = full_export(project, tmp_path)
    nc = cfg.get_nwb_config()
    nc.config['nwb_filename'] = str(filename)
    nc.update_self_on_disk()
    if marker_mode == 'step4':
        monkeypatch.setattr(traces, 'make_default_summary_plots_using_config', lambda _: None)
        traces.full_step_4_make_traces_from_config(ModularProjectConfig(str(sp.project_config_fname)),
                                                   allow_only_global_tracker=True, allow_hybrid_loading=True)
        assert np.ptp(pd.read_hdf(sp.project_dir / '4-traces/paper_traces.h5').iloc[:, 0]) > 0.1
    if marker_mode in ('step4', 'saved'):
        # The retry and the next reader must both work from the mode recorded at extraction.
        Path(filename).unlink()
    traces.finish_step_4_paper_traces(ModularProjectConfig(str(sp.project_config_fname)))
    paper = pd.read_hdf(sp.project_dir / '4-traces/paper_traces.h5')
    assert np.ptp(paper.iloc[:, 0]) > 0.1
    if marker_mode == 'saved':
        # The cache and marker remain readable after the raw tables have been archived.
        for color in ('red', 'green'):
            (sp.project_dir / '4-traces' / f'{color}_traces.h5').unlink()
    reopened = ProjectData.load_final_project_data(str(sp.project_config_fname))
    pd.testing.assert_frame_equal(reopened.calc_paper_traces('df_over_f_50'), paper)
    with pytest.raises(ValueError, match='single-channel'):
        reopened.calc_paper_traces('dr_over_r_50')
    if marker_mode == 'absent' and len(stores) == 2 and not override:
        # The batch rebuild and NWB export are also consumers of the local paper cache.
        from wbfm.scripts.hardcoded_protocols.trace_exporting.create_paper_traces import load_project_and_create_traces
        rebuilt = load_project_and_create_traces(str(sp.project_config_fname), keep_old_traces=False)
        pd.testing.assert_frame_equal(rebuilt['result']['paper_traces'], paper)
        # A synthetic project has no dated raw data or project name, so its identity is passed explicitly
        from datetime import datetime, timezone
        exported = full_export(reopened, tmp_path, include_image_data=False, subject_id='synthetic_single',
                               session_start_time=datetime(2022, 11, 27, 15, 14, tzinfo=timezone.utc))
        with h5py.File(exported, 'r') as f:
            dff = f['processing/CalciumActivity/SignalDFoF/SignalCalciumImResponseSeries/data']
            np.testing.assert_allclose(dff[:], paper)


@pytest.mark.parametrize('optical_list,single_channel', [(True, False), (False, False), (False, True)])
def test_paper_retry_reads_traces_only_nwb_metadata(tmp_path, full_export, monkeypatch, optical_list, single_channel):
    from pynwb import NWBHDF5IO
    from wbfm.utils.projects.finished_project_data import _nwb_paper_channel_count
    fname = full_export(_FakeProjectData(single_channel=single_channel), tmp_path, include_image_data=False)
    with h5py.File(fname, 'r+') as f:
        activity = f['processing/CalciumActivity']
        if optical_list:
            del activity['ReferenceFluorescence']  # A two-channel list takes precedence over signal-only traces.
        else:
            del activity['order_optical_channels']
    monkeypatch.setattr(NWBHDF5IO, 'read', lambda *_: pytest.fail('constructed the entire NWBFile'))
    assert _nwb_paper_channel_count(fname) == (1 if single_channel else 2)


def test_two_channel_images_with_only_signal_traces(tmp_path, full_export):
    fname = full_export(_FakeProjectData(single_channel=True), tmp_path)
    # This file has a dual acquisition, but only its signal was analyzed.
    with h5py.File(fname, 'r+') as f:
        acquisition = f['acquisition/CalciumImageSeries']
        old = acquisition['data']
        values, attrs = old[:], dict(old.attrs)
        del acquisition['data']
        acquisition.create_dataset('data', data=np.repeat(values, 2, axis=-1)).attrs.update(attrs)
        # The second video channel also needs a second calibration entry.
        key = 'scratch/wbfm_background_offsets'
        offsets, attrs = f[key][:], dict(f[key].attrs)
        del f[key]
        f.create_dataset(key, data=np.repeat(offsets, 2)).attrs.update(attrs)
    p = _load(fname)
    try:
        assert not p.is_single_channel
        assert p.red_traces is None
    finally:
        _close(p)


def test_normalized_only_nwb_keeps_signal_out_of_intensity():
    from wbfm.utils.nwb.utils_nwb_export import convert_nwb_to_trace_dataframe

    values = np.array([[-0.4, 0.1], [0.2, 0.0]])
    activity = _Activity(SignalDFoF={'SignalCalciumImResponseSeries': SimpleNamespace(data=values)})
    result = convert_nwb_to_trace_dataframe(SimpleNamespace(processing={'CalciumActivity': activity}))
    assert 'Signal' not in result
    np.testing.assert_array_equal(result['SignalDFoF'][NEURONS[:2]], values)


@pytest.mark.parametrize('region', [[5], [5, 2]])
@pytest.mark.parametrize('stored_ids', [False, True])
def test_nwb_response_uses_roi_region_order(region, stored_ids):
    from hdmf.common import DynamicTable
    from wbfm.utils.nwb.utils_nwb_export import convert_nwb_to_trace_dataframe

    table = DynamicTable(name='rois', description='Response ROIs', id=list(range(6)))
    names = [f'neuron_{i + 1:03d}' for i in range(6)]
    if stored_ids:
        names = names[::-1]
        table.add_column(name='project_neuron_id', description='Project IDs', data=names)
    values = np.arange(4 * len(region)).reshape(4, len(region))
    series = SimpleNamespace(data=values.squeeze(), rois=SimpleNamespace(data=np.array(region), table=table))
    activity = _Activity(SignalDFoF={'SignalCalciumImResponseSeries': series},
                        SignalFluorescence={'SignalCalciumImResponseSeries': series})
    result = convert_nwb_to_trace_dataframe(SimpleNamespace(processing={'CalciumActivity': activity}))
    expected = [names[i] for i in region]
    for df in (result['SignalDFoF'], result['Signal'].xs('intensity_image', level=1, axis=1)):
        assert list(df.columns) == expected
        np.testing.assert_array_equal(df, values)


def _roi_project(tmp_path, signal_rois=(1, 2), independent=False, identified=True):
    from hdmf.common import DynamicTable
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig

    def roi_table():
        table = DynamicTable(name='rois', description='Response ROIs', id=[71, 93, 82])
        if identified:
            table.add_column(name='project_neuron_id', description='Project IDs', data=NEURONS)
        return table

    reference = np.arange(2 * T).reshape(T, 2) + 10.
    signal = np.arange(T * len(signal_rois)).reshape(T, -1) + 30.
    activity = _Activity()
    table = roi_table()
    for channel, rois, values in [('Reference', [0, 1], reference), ('Signal', signal_rois, signal)]:
        if independent and channel == 'Signal':
            table = roi_table()
        series = SimpleNamespace(data=values, rois=SimpleNamespace(data=np.array(rois), table=table))
        activity[channel + 'Fluorescence'] = {channel + 'CalciumImResponseSeries': series}
    tables = nwb_export.convert_nwb_to_trace_dataframe(SimpleNamespace(processing={'CalciumActivity': activity}))
    project = ProjectData(str(tmp_path), ModularProjectConfig(None),
                          red_traces=tables['Reference'], green_traces=tables['Signal'])
    project.num_frames = T
    project.final_tracks = _tracking_df(np.random.default_rng(1), 50.)[NEURONS[:2]]
    return project, reference, signal


@pytest.mark.parametrize('signal_rois', [[1, 2], [2]], ids=['overlap', 'disjoint'])
def test_explorer_plots_channel_roi_memberships(tmp_path, monkeypatch, signal_rois):
    from unittest.mock import Mock
    from PyQt5.QtWidgets import QApplication
    from wbfm.gui.utils.napari_trace_explorer import NapariTraceExplorer

    project, reference, signal = _roi_project(tmp_path, signal_rois, identified=False)
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    app = QApplication.instance() or QApplication([])
    ui = NapariTraceExplorer(project, app)
    try:
        # Build the controls and compute their plot without opening a napari window.
        viewer = Mock(layers={}, dims=Mock(current_step=(0, 0, 0, 0)))
        ui.setup_ui(viewer)
        overlap = 1 in signal_rois
        assert ui.changeChannelDropdown.currentText() == ('ratio' if overlap else 'green')
        assert ('ratio' in ui.trace_channels) == overlap
        ui.changeBleachCorrectionCheckBox.setChecked(False)
        ui.changeTraceFilteringDropdown.setCurrentText('no_filtering')
        ui.changeTraceOutlierCheckBox.setChecked(False)

        views = [('red', NEURONS[:2], reference),
                 ('green', [NEURONS[i] for i in signal_rois], signal)]
        if overlap:
            views.insert(0, ('ratio', [NEURONS[1]], signal[:, :1] / reference[:, 1:]))
        for channel, names, expected in views:
            ui.changeChannelDropdown.setCurrentText(channel)
            assert [ui.changeNeuronDropdown.itemText(i) for i in range(ui.changeNeuronDropdown.count())] == names
            for i, name in enumerate(names):
                ui.select_neuron(name)
                np.testing.assert_allclose(ui.trace_line.get_ydata(), expected[:, i])
                ui.changeReferenceTrace.setCurrentText(name)
                np.testing.assert_allclose(ui.reference_line.get_ydata(), expected[:, i])
        ui.changeChannelDropdown.setCurrentText('red')
        assert ui.changeReferenceTrace.currentText() == 'None'

        # A fluorescence ROI can also be absent from the spatial overlay.
        ui.changeChannelDropdown.setCurrentText('green')
        ui.select_neuron(NEURONS[2])
        viewer.layers['final_track'] = Mock()
        ui.update_track_layers()
        assert len(ui.final_track_layer.data) == 0
    finally:
        ui.close()


def test_explorer_ppca_uses_signal_positions(tmp_path, monkeypatch):
    from matplotlib.figure import Figure
    from wbfm.gui.utils.napari_trace_explorer import NapariTraceExplorer
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    from wbfm.utils.tracklets.postprocess_tracking import OutlierRemoval

    sp = make_synthetic_project(tmp_path, num_frames=T)
    signal = _tracking_df(np.random.default_rng(7), 100.)
    project = ProjectData(str(sp.project_dir), ModularProjectConfig(str(sp.project_config_fname)),
                          green_traces=signal, physical_unit_conversion=SimpleNamespace(z_to_xy_ratio=5.))
    project.data_cacher.ppca_cpu_limit = 2
    expected_mask = np.zeros((T, len(NEURONS)), dtype=bool)
    expected_mask[1, 2] = True

    def check_ppca_input(removal, max_iter):
        assert removal.names == NEURONS
        xyz = np.stack([signal.xs(c, axis=1, level=1) for c in ('x', 'y', 'z')], axis=2)
        np.testing.assert_array_equal(removal.all_zxy_3d_original, xyz * [1., 1., 5.])
        removal.total_matrix_to_remove = expected_mask

    monkeypatch.setattr(OutlierRemoval, 'iteratively_remove_outliers_using_ppca', check_ppca_input)
    np.testing.assert_array_equal(project.calc_indices_to_remove_using_ppca(), expected_mask)
    for i, neuron in enumerate(NEURONS):
        y = signal[neuron, 'intensity_image']
        plot = SimpleNamespace(dat=project, tspan=signal.index, y_min_max_on_plot=(y, y), logger=project.logger,
                               static_ax=Figure().subplots(), remove_tracking_outliers_from_plot=lambda: None,
                               changeNeuronDropdown=SimpleNamespace(currentText=lambda: neuron),
                               changeChannelDropdown=SimpleNamespace(currentText=lambda: 'green'))
        NapariTraceExplorer.add_tracking_outliers_to_plot(plot)
        if expected_mask[:, i].any():
            np.testing.assert_array_equal(plot.outlier_line.get_ydata(), y[expected_mask[:, i]])
        else:
            assert not any(len(line.get_ydata()) for line in plot.static_ax.lines)


def test_nwb_raw_handle_keeps_singleton_axes():
    from wbfm.utils.general.preprocessing.utils_preprocessing import PreprocessingSettings
    raw = da.ones((1, 1, 8, 10))
    prep = PreprocessingSettings()
    prep._raw_red_data = raw
    assert prep.open_raw_data_as_4d_dask().shape == raw.shape


def test_short_raw_only_nwb_preprocessing(tmp_path, monkeypatch):
    from wbfm.utils.general.preprocessing.utils_preprocessing import preprocess_all_frames_using_config

    monkeypatch.setattr(nwb_export, 'check_all_needed_data_for_step', lambda *args, **kwargs: False)
    project = _FakeProjectData(single_channel=True)
    raw = np.arange(8 * Z * X * Y, dtype='uint16').reshape(8, Z, X, Y)
    project.preprocessing.open_raw_data_as_4d_dask = lambda **kwargs: da.from_array(raw)
    _, fname = nwb_using_project_data(project, output_folder=str(tmp_path))
    loaded = _load(fname)
    try:
        prep = loaded.project_config.get_preprocessing_class()
        prep.cfg_preprocessing = SimpleNamespace(config={}, update_self_on_disk=lambda: None)
        prep.do_background_subtraction = False
        result = preprocess_all_frames_using_config(loaded.project_config, which_channel='red',
                                                    out_fname=str(tmp_path / 'short.zarr'))
        assert prep.alpha_red == pytest.approx(200 / raw.max())
        np.testing.assert_array_equal(result[:], raw)
    finally:
        _close(loaded)


@pytest.mark.parametrize('ambiguous', [False, True])
def test_nwb_nonstandard_response_name_preserves_fluorescence(ambiguous):
    from wbfm.utils.nwb.utils_nwb_export import convert_nwb_to_trace_dataframe
    values = np.arange(6).reshape(3, 2)
    dff = {'RoiResponseSeries': SimpleNamespace(data=values / 10)}
    if ambiguous:
        dff['AnotherRegion'] = SimpleNamespace(data=values / 20)
    interfaces = {'SignalDFoF': SimpleNamespace(roi_response_series=dff),
                  'SignalFluorescence': {'SignalCalciumImResponseSeries': SimpleNamespace(data=values)}}

    result = convert_nwb_to_trace_dataframe(SimpleNamespace(processing={'CalciumActivity': _Activity(interfaces)}))
    np.testing.assert_array_equal(result['Signal'].xs('intensity_image', level=1, axis=1), values)
    if ambiguous:
        assert 'SignalDFoF' not in result
    else:
        np.testing.assert_array_equal(result['SignalDFoF'], values / 10)


@pytest.mark.parametrize('source', ['local_tracks', 'embedded_tracks', 'standalone'])
def test_unresolved_responses_with_named_tracks(tmp_path, full_export, source, caplog):
    project = _FakeProjectData(single_channel=False)
    manual_ids = {NEURONS[1]: 'AVAL', NEURONS[2]: 'AVAR'}
    project.neuron_name_to_manual_id_mapping = lambda **kwargs: manual_ids
    project.paper_traces = {mode: df[NEURONS[1:]].rename(columns=manual_ids)
                            for mode, df in project.paper_traces.items()}
    fname = full_export(project, tmp_path, include_image_data=False)
    _remove_project_ids(fname)
    if source == 'local_tracks':
        with h5py.File(fname, 'r+') as f:
            activity = f['processing/CalciumActivity']
            del activity['NeuronCentroids']
    loaded = (_load(fname) if source == 'standalone' else
              _load_hybrid(tmp_path, fname, project, local_traces=False, local_tracks=source == 'local_tracks'))
    try:
        assert set(loaded.final_tracks.columns.get_level_values(0)) == set(NEURONS)
        assert loaded.red_traces is None and loaded.green_traces is None
        assert loaded.nwb_dff_traces is None
        assert 'ROI' in caplog.text and 're-export' in caplog.text.lower()
    finally:
        _close(loaded)


@pytest.mark.parametrize('case', ['gap', 'unselected_manual', 'conflicting', 'reused_label'])
@pytest.mark.parametrize('full_read', [True, False])
def test_legacy_selected_roi_identity(tmp_path, full_export, case, full_read):
    project = _FakeProjectData(single_channel=True)
    fname = full_export(project, tmp_path, include_image_data=False)
    _remove_project_ids(fname)
    with h5py.File(fname, 'r+') as f:
        activity = f['processing/CalciumActivity']
        response = activity['SignalDFoF/SignalCalciumImResponseSeries']
        # Only the last ROI is selected. Its data and table reference keep the same column order.
        for key in ('rois', 'data'):
            ds = response[key]
            values, attrs = ds[...], dict(ds.attrs)
            del response[key]
            response.create_dataset(key, data=values[..., -1:]).attrs.update(attrs)
        coords = activity['CalciumSeriesSegmentationCoords']
        if case == 'unselected_manual':
            coords['Seg_tpoint_0/ID_labels'][0] = 'AVAL'
        else:
            coords['Seg_tpoint_0/ID_labels'][2] = ''
            if case == 'conflicting':
                coords['Seg_tpoint_2/ID_labels'][2] = 'neuron_999'
            if case == 'reused_label':
                # A later table reuses a row ID for a different, already named cell.
                for t in range(1, T):
                    coords[f'Seg_tpoint_{t}/ID_labels'][:] = [NEURONS[2], NEURONS[1], NEURONS[0]]
    ambiguous = case in ('conflicting', 'reused_label')
    if ambiguous:
        loaded = ProjectData.load_final_project_data_from_nwb(fname, full_pynwb_read=full_read)
    else:
        loaded = _load_hybrid(tmp_path, fname, project, full_pynwb_read=full_read)
    try:
        if ambiguous:
            assert loaded.nwb_dff_traces is None
        else:
            expected = project.paper_traces[SINGLE_CHANNEL_DFF_TRACE_MODE][NEURONS[2:]]
            pd.testing.assert_frame_equal(loaded.nwb_dff_traces, expected)
    finally:
        _close(loaded)


def test_batch_uses_selected_response_neurons(tmp_path, full_export):
    project = _FakeProjectData(single_channel=True)
    project.paper_traces = {mode: df[NEURONS[1:]] for mode, df in project.paper_traces.items()}
    fname = full_export(project, tmp_path, include_image_data=False)
    loaded = _load_hybrid(tmp_path, fname, project)
    try:
        df = loaded.calc_default_traces(channel_mode='SignalDFoF', calculation_mode='stored',
                                        filter_mode='no_filtering', remove_outliers=False,
                                        remove_invalid_neurons=False, remove_tail_neurons=False)
        pd.testing.assert_frame_equal(df, project.paper_traces[SINGLE_CHANNEL_DFF_TRACE_MODE])
    finally:
        _close(loaded)


@pytest.mark.parametrize('stride', [2, 0.5])
def test_stored_response_time_axis(tmp_path, full_export, stride):
    project = _FakeProjectData(single_channel=True)
    fname = full_export(project, tmp_path)
    with h5py.File(fname, 'r+') as f:
        response = f['processing/CalciumActivity/SignalDFoF/SignalCalciumImResponseSeries']
        ds = response['data']
        values = ds[::2] if stride == 2 else np.repeat(ds[:], 2, axis=0)
        attrs = dict(ds.attrs)
        del response['data']
        response.create_dataset('data', data=values).attrs.update(attrs)
        response['starting_time'][()] = 1.25
        response['starting_time'].attrs['rate'] = 3.5 / stride
    loaded = _load(fname)
    try:
        opts = dict(channel_mode='SignalDFoF', calculation_mode='stored')
        t, y = loaded.calculate_traces(neuron_name=NEURONS[1], **opts)
        np.testing.assert_array_equal(y, values[:, 1])
        np.testing.assert_array_equal(t, np.arange(len(y)))
        df = loaded.calc_default_traces(**opts, use_physical_time=True, filter_mode='no_filtering',
                                        remove_outliers=False, remove_tail_neurons=False, remove_invalid_neurons=False)
        np.testing.assert_array_equal(df, values)
        np.testing.assert_allclose(df.index, 1.25 + np.arange(len(values)) / (3.5 / stride))
    finally:
        _close(loaded)


@pytest.mark.parametrize('source', ['hybrid', 'images', 'timestamps', 'irregular'])
def test_filter_uses_selected_response_timebase(tmp_path, full_export, source):
    project = _FakeProjectData(single_channel=True)
    fname = full_export(project, tmp_path, include_image_data=source in ('images', 'irregular'))
    with h5py.File(fname, 'r+') as f:
        response = f['processing/CalciumActivity/SignalDFoF/SignalCalciumImResponseSeries']
        if source in ('timestamps', 'irregular'):
            del response['starting_time']
            times = np.arange(T) / 7
            if source == 'irregular':
                times[-1] += 0.1
            response.create_dataset('timestamps', data=times).attrs.update(interval=1, unit='seconds')
        else:
            response['starting_time'].attrs['rate'] = 7.
    loaded = _load_hybrid(tmp_path, fname, project) if source == 'hybrid' else _load(fname)
    try:
        opt = dict(channel_mode='SignalDFoF', calculation_mode='stored', neuron_name=NEURONS[1],
                   high_pass_bleach_correct=True, high_pass_sigma_seconds=0.25)
        if source == 'irregular':
            with pytest.raises(ValueError, match='volumes_per_second|uniform'):
                loaded.calculate_traces(**opt)
        else:
            _, expected = loaded.calculate_traces(**opt, volumes_per_second=7.)
            _, actual = loaded.calculate_traces(**opt)
            np.testing.assert_allclose(actual, expected)
    finally:
        _close(loaded)


def test_one_original_neuron_centroid_round_trip(tmp_path, full_export):
    project = _FakeProjectData(single_channel=True)
    neuron = NEURONS[2]
    project.final_tracks = project.final_tracks[[neuron]]
    project.red_traces = project.green_traces = project.green_traces[[neuron]]
    project.paper_traces = {mode: df[[neuron]] for mode, df in project.paper_traces.items()}
    loaded = _load(full_export(project, tmp_path))
    try:
        assert loaded.neuron_names == [neuron]
        np.testing.assert_array_equal(loaded.final_tracks[neuron][['x', 'y', 'z']],
                                      project.final_tracks[neuron][['x', 'y', 'z']])
    finally:
        _close(loaded)


def test_sparse_positions_align_with_segmentation_ids(tmp_path, full_export):
    from wbfm.utils.external.utils_pandas import build_tracks_from_dataframe

    fname = full_export(_FakeProjectData(single_channel=True), tmp_path)
    with h5py.File(fname, 'r+') as f:
        activity = f['processing/CalciumActivity']
        # Retain the shared table reference before removing the raw series.
        response = activity['SignalDFoF/SignalCalciumImResponseSeries']
        rois = response['rois']
        del response['rois']
        response['rois'] = rois
        del activity['SignalFluorescence'], activity['NeuronCentroids']
        del activity['CalciumSeriesSegmentationCoords/Seg_tpoint_1']
    loaded = _load(fname)
    try:
        tracks = loaded.final_tracks[NEURONS[2]]
        points, _, _ = build_tracks_from_dataframe(tracks)
        np.testing.assert_array_equal(points[:, 0], [0, 2, 3, 4, 5])
        np.testing.assert_array_equal(tracks['raw_segmentation_id'], [3] * T)
    finally:
        _close(loaded)


@pytest.mark.parametrize('identified', [False, True])
def test_separate_roi_tables_require_correspondence(tmp_path, identified):
    from wbfm.gui.utils.napari_trace_explorer import _trace_explorer_modes

    p, red, green = _roi_project(tmp_path, independent=True, identified=identified)
    modes, default, _ = _trace_explorer_modes(p)
    opt = dict(channel_mode='ratio', calculation_mode='integration', neuron_name=NEURONS[1], bleach_correct=False)
    if identified:
        assert default == 'ratio'
        np.testing.assert_array_equal(p.calculate_traces(**opt)[1], green[:, 0] / red[:, 1])
    else:
        assert default == 'green'
        assert 'ratio' not in modes and 'dr_over_r_20' not in modes
        with pytest.raises(ValueError, match='ROI|neuron'):
            p.calculate_traces(**opt)


@pytest.mark.parametrize('button', ['current', 'reference'])
def test_correlation_colormap_matches_labels_by_name(tmp_path, open_explorer, button):
    p, _, _ = _roi_project(tmp_path)
    p.red_traces[NEURONS[1], 'label'] = 87
    p.segmentation = np.broadcast_to(np.array([1, 87]), (T, 2, 2, 2))
    ui = open_explorer(p)
    ui.viewer.add_points([[0, 1, 1, 2]], name='Manual IDs')
    if button == 'current':
        ui.add_layer_colored_by_correlation_to_current_neuron()
    else:
        ui.changeReferenceTrace.setCurrentText(NEURONS[1])
        ui.add_layer_colored_by_correlation_to_reference_trace()
    layer = next(layer for layer in ui.viewer.layers if layer.name.startswith('correlation'))
    colors = layer.colormap.color_dict if hasattr(layer.colormap, 'color_dict') else layer.color
    assert set(colors) - {0, None} == {87}


_RAW_OPTIONS = dict(bleach_correct=False, remove_outliers=False, filter_mode='no_filtering',
                    remove_tail_neurons=False, remove_invalid_neurons=False, min_nonnan=None)


@pytest.mark.parametrize('api', ['project', 'plotter'])
def test_batch_ratio_uses_common_neurons(tmp_path, api):
    from wbfm.utils.projects.plotting_classes import TracePlotter

    p, red, green = _roi_project(tmp_path)
    for mode, names, expected in [('green', NEURONS[1:], green), ('ratio', NEURONS[1:2], green[:, :1] / red[:, 1:])]:
        if api == 'project':
            result = p.calc_default_traces(channel_mode=mode, **_RAW_OPTIONS)
        else:
            plotter = TracePlotter(p.red_traces, p.green_traces, p.final_tracks, mode, 'integration',
                                   bleach_correct=False)
            result = plotter.calculate_traces_full_dataframe()
        assert list(result) == names
        np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize('names', [None, NEURONS[1:]])
def test_outlier_loader_uses_analyzed_channel(tmp_path, names):
    from wbfm.utils.tracklets.postprocess_tracking import OutlierRemoval

    p, _, _ = _roi_project(tmp_path)
    p.red_traces = None
    p.physical_unit_conversion = SimpleNamespace(z_to_xy_ratio=1.)
    p.final_tracks = _final_tracks()
    removal = OutlierRemoval.load_from_project(p, names=names, cpu_limit=2)
    assert removal.names == NEURONS[1:]
    assert list(removal.df_traces) == NEURONS[1:]
    np.testing.assert_array_equal(removal.all_zxy_3d_original[:, :, 0],
                                  p.final_tracks.xs('x', axis=1, level=1)[NEURONS[1:]])


def test_cached_ppca_mask_applies_to_shared_green_neurons(tmp_path):
    from wbfm.utils.general.utils_paper import PaperDataCache

    p, _, signal = _roi_project(tmp_path)
    p.data_cacher = PaperDataCache(p)
    mask = np.zeros((T, 2), dtype=bool)
    mask[1, 1] = True
    np.save(p.data_cacher.invalid_indices_cache_fname(), mask)
    result = p.calc_default_traces(channel_mode='green', nan_using_ppca_manifold=True, **_RAW_OPTIONS)
    expected = signal.copy()
    expected[1, 0] = np.nan
    np.testing.assert_array_equal(result, expected)


def test_pca_residual_with_one_shared_neuron(tmp_path):
    p, _, _ = _roi_project(tmp_path)
    result = p.calc_default_traces(channel_mode='ratio', residual_mode='pca', neuron_names=(NEURONS[1],),
                                   **_RAW_OPTIONS)
    assert list(result) == NEURONS[1:2]
    np.testing.assert_allclose(result, 0., atol=1e-12)


@pytest.fixture
def open_explorer():
    from unittest.mock import Mock
    from napari.components import ViewerModel
    from PyQt5.QtWidgets import QApplication
    from wbfm.gui.utils.napari_trace_explorer import NapariTraceExplorer

    app = QApplication.instance() or QApplication([])
    windows = []

    def open_ui(project, **kwargs):
        model = ViewerModel()
        viewer = Mock(wraps=model, window=Mock())
        viewer.layers, viewer.dims = model.layers, model.dims
        ui = NapariTraceExplorer(project, app, **kwargs)
        windows.append(ui)
        ui.setup_ui(viewer)
        ui.changeBleachCorrectionCheckBox.setChecked(False)
        ui.changeTraceFilteringDropdown.setCurrentText('no_filtering')
        ui.changeTraceOutlierCheckBox.setChecked(False)
        return ui

    yield open_ui
    for ui in windows:
        ui.close()


@pytest.mark.parametrize('control', ['predictors', 'measurements'])
def test_measurements_follow_selected_channel(tmp_path, open_explorer, control):
    p, _, signal = _roi_project(tmp_path)
    for name in NEURONS[:2]:
        p.red_traces[name, 'area'] = 12.
    ui = open_explorer(p)
    if control == 'predictors':
        assert 'linear_model' not in ui.trace_channels  # Missing x and y predictors.
        return
    ui.changeChannelDropdown.setCurrentText('red')
    ui.changeTraceCalculationDropdown.setCurrentText('volume')
    np.testing.assert_array_equal(ui.trace_line.get_ydata(), np.full(T, 12.))
    ui.changeChannelDropdown.setCurrentText('green')
    assert ui.changeTraceCalculationDropdown.findText('volume') < 0
    assert ui.changeTraceCalculationDropdown.currentText() == 'integration'
    np.testing.assert_array_equal(ui.trace_line.get_ydata(), signal[:, 0])


@pytest.mark.parametrize('overlay', ['missing_coords', 'optional_tracks', 'layer_error'])
def test_trace_redraw_with_unavailable_track(tmp_path, open_explorer, monkeypatch, overlay):
    from PyQt5.QtCore import QSignalBlocker

    from wbfm.utils.projects.physical_units import PhysicalUnitConversion

    p, _, signal = _roi_project(tmp_path)
    p.physical_unit_conversion = PhysicalUnitConversion()
    tracks = p.final_tracks[NEURONS[1]][['x', 'y', 'z']].astype(int)
    # The selected ROI is tracked. The next one has only fluorescence.
    p.final_tracks = pd.concat({NEURONS[1]: tracks}, axis=1)
    if overlay == 'missing_coords':
        p.final_tracks[NEURONS[2], 'label'] = 3
    ui = open_explorer(p, use_track_of_point=overlay == 'optional_tracks')
    np.testing.assert_allclose(ui.final_track_layer.data[:, 1], tracks['z'] * p.physical_unit_conversion.z_to_xy_ratio)
    np.testing.assert_array_equal(p.final_tracks[NEURONS[1], 'z'], tracks['z'])
    ui.changeChannelDropdown.setCurrentText('green')
    if overlay == 'layer_error':
        def unavailable(*args):
            raise RuntimeError("Layer unavailable")
        monkeypatch.setattr(ui, 'update_track_layers', unavailable)
    if overlay == 'optional_tracks':
        ui.track_of_point_layer.visible = True
    # Invoke the Qt slot directly so failures surface as Python exceptions.
    with QSignalBlocker(ui.changeNeuronDropdown):
        ui.changeNeuronDropdown.setCurrentText(NEURONS[2])
    ui._select_neuron_using_dropdown()
    np.testing.assert_array_equal(ui.trace_line.get_ydata(), signal[:, 1])
    if overlay != 'layer_error':
        assert len(ui.final_track_layer.data) == 0
    if overlay == 'optional_tracks':
        assert 'track_of_point' not in ui.viewer.layers or not ui.track_of_point_layer.visible
        ui.select_neuron(NEURONS[1])
        assert ui.track_of_point_layer.visible
        np.testing.assert_array_equal(ui.track_of_point_layer.data[:, 1], np.arange(T))


def test_tracklet_switch_keeps_editable_green_neuron(tmp_path, open_explorer, monkeypatch):
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.tests.unit_tests.test_reference_segmentation_tracklets import _load_like_gui, _run_step_1

    sp = make_synthetic_project(tmp_path)
    _run_step_1(sp, monkeypatch)
    p = _load_like_gui(sp)
    intensity = pd.concat({'intensity_image': sp.activity + 100}, axis=1).swaplevel(axis=1)
    p.red_traces, p.green_traces = intensity[NEURONS[:2]], intensity[NEURONS[1:]]
    ui = open_explorer(p, load_tracklets=True)
    ui.changeChannelDropdown.setCurrentText('green')
    ui.select_neuron(NEURONS[2])
    attached = p.tracklet_annotator.combined_global2tracklet_dict
    assert attached[NEURONS[2]]
    ui.changeTraceTrackletDropdown.setCurrentText('tracklets')
    assert ui.current_neuron_name == p.tracklet_annotator.current_neuron == NEURONS[2]
    assert set(ui.y_tracklets_dict) == set(attached[NEURONS[2]])
    assert [ui.changeNeuronDropdown.itemText(i) for i in range(ui.changeNeuronDropdown.count())] == sorted(attached)


def _signal_with_displacements():
    rng = np.random.default_rng(42)
    n, frames = 12, 80
    names = [f'neuron_{i+1:03d}' for i in range(n)]
    xyz = rng.integers(30, 60, (1, n, 3)) + rng.integers(-2, 3, (frames, n, 3))
    xyz[np.arange(5, frames, 10), np.arange(8)] += 40
    coords = pd.DataFrame(xyz.reshape(frames, -1), columns=pd.MultiIndex.from_product([names, ['x', 'y', 'z']]))
    signal = pd.DataFrame(rng.random((frames, n)), columns=names)
    return coords, signal


def _check_displacements(project):
    state = np.random.get_state()
    try:
        np.random.seed(123)
        mask = project.calc_indices_to_remove_using_ppca()
    finally:
        np.random.set_state(state)
    assert mask.shape == (80, 12)
    assert mask[np.arange(5, 80, 10), np.arange(8)].all()
    return mask


@pytest.mark.parametrize('cache_state', ['fresh', 'legacy_empty', 'failed_fit'])
def test_real_signal_ppca_flags_displaced_roi(tmp_path, monkeypatch, cache_state):
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    from wbfm.utils.general.utils_paper import PaperDataCache

    coords, signal = _signal_with_displacements()
    signal = pd.concat({'intensity_image': signal}, axis=1).swaplevel(axis=1).join(coords)
    p = ProjectData(str(tmp_path), ModularProjectConfig(None), green_traces=signal,
                    physical_unit_conversion=SimpleNamespace(z_to_xy_ratio=5.))
    p.data_cacher = PaperDataCache(p)
    p.data_cacher.ppca_cpu_limit = 2
    path = p.data_cacher.invalid_indices_cache_fname()
    if cache_state == 'legacy_empty':
        np.save(path, np.array([]))
    elif cache_state == 'failed_fit':
        from wbfm.utils.tracklets.postprocess_tracking import OutlierRemoval
        from pathlib import Path

        def failed_fit(*args, **kwargs):
            raise ValueError("Fit failed")

        with monkeypatch.context() as patch:
            patch.setattr(OutlierRemoval, 'iteratively_remove_outliers_using_ppca', failed_fit)
            assert not p.calc_indices_to_remove_using_ppca().size
        assert not Path(path).exists()
    mask = _check_displacements(p)
    np.testing.assert_array_equal(np.load(path), mask)


@pytest.fixture(scope='module')
def signal_centroids_nwb(tmp_path_factory):
    from datetime import datetime, timezone
    from pynwb import NWBFile, NWBHDF5IO, TimeSeries
    from pynwb.behavior import Position
    from pynwb.ophys import Fluorescence, ImageSegmentation, OpticalChannel, RoiResponseSeries

    coords, signal = _signal_with_displacements()
    f = NWBFile('signal fluorescence and separate centroids', 'signal', datetime.now(timezone.utc))
    plane = f.create_imaging_plane('plane', OpticalChannel('green', 'signal', 520.), 'sample',
                                   f.create_device('scope'), 488., 'GCaMP', 'head', grid_spacing=[1., 1., 5.])
    f.add_acquisition(TimeSeries(name='CalciumImageSeries', data=np.zeros((80, 1, 1, 1, 2)), unit='counts', rate=1.))
    activity = f.create_processing_module('CalciumActivity', 'measured signal')
    segmentation = ImageSegmentation(name='SignalROIs')
    activity.add(segmentation)
    table = segmentation.create_plane_segmentation('measured ROIs', plane)
    table.add_column('project_neuron_id', 'Project IDs')
    for i, name in enumerate(signal):
        table.add_roi(pixel_mask=[(i, 1, 1.)], project_neuron_id=name)
    region = table.create_roi_table_region(region=list(range(len(signal.columns))), description='signal neurons')
    series = RoiResponseSeries(name='SignalCalciumImResponseSeries', data=signal.to_numpy(), unit='counts',
                               rate=1., rois=region)
    activity.add(Fluorescence(name='SignalFluorescence', roi_response_series=series))
    position = Position(name='NeuronCentroids')
    for name in ['neuron_000', *reversed(signal.columns)]:
        xyz = coords[name].to_numpy() if name in coords else np.ones((len(signal), 3))
        position.create_spatial_series(name=name, data=xyz, reference_frame='volume', timestamps=np.arange(len(xyz), dtype=float))
    activity.add(position)
    path = tmp_path_factory.mktemp('centroids') / 'signal.nwb'
    with NWBHDF5IO(str(path), 'w') as io:
        io.write(f)
    return path


@pytest.mark.parametrize('standalone', [True, False])
def test_signal_ppca_uses_named_centroids(tmp_path, signal_centroids_nwb, standalone):
    if standalone:
        p = ProjectData.load_final_project_data_from_nwb(signal_centroids_nwb, full_pynwb_read=False)
    else:
        p = _load_hybrid(tmp_path, signal_centroids_nwb, _FakeProjectData(False), local_traces=False,
                         local_tracks=False, full_pynwb_read=False)
    try:
        assert p.red_traces is None
        assert 'z' not in p.green_traces[NEURONS[0]]
        _check_displacements(p)
        if standalone:
            assert list(signal_centroids_nwb.parent.iterdir()) == [signal_centroids_nwb]
    finally:
        _close(p)


def test_short_signal_ppca_returns_no_flags(tmp_path):
    from wbfm.utils.general.utils_paper import PaperDataCache

    p, _, _ = _roi_project(tmp_path)
    p.red_traces = None
    coords, signal = _signal_with_displacements()
    p.green_traces = coords.join(pd.concat({'intensity_image': signal}, axis=1).swaplevel(axis=1)).iloc[:T]
    p.physical_unit_conversion = SimpleNamespace(z_to_xy_ratio=5.)
    p.data_cacher = PaperDataCache(p)
    result = p.calc_indices_to_remove_using_ppca()
    np.testing.assert_array_equal(result, np.zeros((T, len(signal.columns)), dtype=bool))

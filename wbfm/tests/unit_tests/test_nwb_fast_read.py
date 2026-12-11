"""
The fast NWB read path (utils_nwb_read) must give the same ProjectData contents as a full pynwb read.

Uses a small synthetic file written by the real writer (nwb_with_traces_from_components), which creates one
PlaneSegmentation per time point like the exported Zimmer files.
"""
import types
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from dateutil import tz
from pynwb import NWBHDF5IO

from wbfm.utils.nwb import utils_nwb_read
from wbfm.utils.nwb.utils_nwb_export import nwb_with_traces_from_components, convert_nwb_to_trace_dataframe
from wbfm.utils.nwb.utils_nwb_read import (single_type_map_copy, NWBHDF5IOSkipPerTimepointTables,
                                           read_plane_segmentation_voxel_masks)

N_TIMES, N_NEURONS = 6, 4


def _trace_df(rng, with_gaps=True):
    names = [f"neuron_{i + 1:03d}" for i in range(N_NEURONS)]
    cols = {}
    for i, n in enumerate(names):
        xyz = rng.uniform(1, 50, size=(N_TIMES, 3))
        if with_gaps:
            xyz[i % N_TIMES] = np.nan  # a tracking gap per neuron
        cols[(n, 'x')], cols[(n, 'y')], cols[(n, 'z')] = xyz.T
        cols[(n, 'intensity_image')] = rng.uniform(10, 100, size=N_TIMES)
        cols[(n, 'label')] = np.full(N_TIMES, i + 1.0)
    return pd.DataFrame(cols)


@pytest.fixture(scope='module')
def synthetic_nwb(tmp_path_factory):
    rng = np.random.default_rng(0)
    gce_quant_dict = {k: _trace_df(rng) for k in ['red', 'green', 'ratio']}
    # Same positions in all channels, like the real export
    for k in ['green', 'ratio']:
        for col in gce_quant_dict['red'].columns:
            if col[1] != 'intensity_image':
                gce_quant_dict[k][col] = gce_quant_dict['red'][col]
    # The exporter passes (feature, neuron) columns (see nwb_using_project_data)
    gce_quant_dict = {k: v.swaplevel(i=0, j=1, axis=1) for k, v in gce_quant_dict.items()}
    physical_units = types.SimpleNamespace(grid_spacing=[0.3, 0.3, 1.5], volumes_per_second=3.0)
    out = tmp_path_factory.mktemp('nwb') / 'synthetic.nwb'
    _, fname = nwb_with_traces_from_components(
        calcium_video_dict={'red': None, 'green': None}, segmentation_video=None, gce_quant_dict=gce_quant_dict,
        session_start_time=datetime(2022, 12, 10, tzinfo=tz.gettz('Europe/Vienna')), subject_id='w1', strain='test',
        physical_units_class=physical_units, behavior_video=None, behavior_time_series_dict=None, df_tracking=None,
        output_fname=str(out), include_image_data=False)
    return str(fname)


def _read(path, io_class):
    io = io_class(path, mode='r', load_namespaces=True)
    return io, io.read()


def test_skip_io_leaves_out_only_unreferenced_tables(synthetic_nwb):
    io, nwb = _read(synthetic_nwb, NWBHDF5IOSkipPerTimepointTables)
    try:
        coords = nwb.processing['CalciumActivity']['CalciumSeriesSegmentationCoords']
        assert list(coords.plane_segmentations) == ['Seg_tpoint_0']
        assert sorted(io.skipped_per_timepoint_tables) == sorted(f'Seg_tpoint_{t}' for t in range(1, N_TIMES))
        # References into the kept table still resolve
        rois = nwb.processing['CalciumActivity']['SignalFluorescence']['SignalCalciumImResponseSeries'].rois
        assert rois.table is coords.plane_segmentations['Seg_tpoint_0']
    finally:
        io.close()


def test_voxel_masks_and_traces_match_full_read(synthetic_nwb):
    io_full, nwb_full = _read(synthetic_nwb, NWBHDF5IO)
    io_fast, nwb_fast = _read(synthetic_nwb, NWBHDF5IOSkipPerTimepointTables)
    try:
        act_full, act_fast = (n.processing['CalciumActivity'] for n in (nwb_full, nwb_fast))
        vm_full = read_plane_segmentation_voxel_masks(act_full['CalciumSeriesSegmentationCoords'], io_full)
        vm_fast = read_plane_segmentation_voxel_masks(act_fast['CalciumSeriesSegmentationCoords'], io_fast)
        assert list(vm_full) == list(vm_fast)
        for k in vm_full:
            assert vm_full[k].dtype == vm_fast[k].dtype
            np.testing.assert_array_equal(vm_full[k], vm_fast[k])

        traces_full = convert_nwb_to_trace_dataframe(nwb_full)
        traces_fast = convert_nwb_to_trace_dataframe(nwb_fast)
        assert set(traces_full) == {'Signal', 'Reference', 'SignalDFoF'} == set(traces_fast)
        for k in traces_full:
            pd.testing.assert_frame_equal(traces_full[k], traces_fast[k], check_exact=True)
            width = N_NEURONS if k == 'SignalDFoF' else N_NEURONS * 6
            assert traces_full[k].shape == (N_TIMES, width)
    finally:
        io_full.close()
        io_fast.close()


def test_single_voxel_tracking_gaps_remain_missing(synthetic_nwb):
    io, nwb = _read(synthetic_nwb, NWBHDF5IO)
    try:
        table = convert_nwb_to_trace_dataframe(nwb)['Signal']
        for i in range(N_NEURONS):
            xyz = table[f'neuron_{i + 1:03d}'][['x', 'y', 'z']]
            assert xyz.iloc[i].isna().all()
            assert xyz.drop(index=i).notna().all().all()
    finally:
        io.close()


def test_project_data_identical_with_and_without_full_read(synthetic_nwb, monkeypatch):
    from wbfm.utils.projects.finished_project_data import ProjectData
    monkeypatch.delenv('WBFM_NWB_FULL_READ', raising=False)
    with monkeypatch.context() as stable:
        def unexpected_experimental_read(path):
            pytest.fail("Default loader entered the experimental read path")
        stable.setattr(utils_nwb_read, 'read_experimental_nwb', unexpected_experimental_read)
        p_full = ProjectData.load_final_project_data_from_nwb(synthetic_nwb)
    try:
        assert type(p_full._nwb_io) is NWBHDF5IO
        coords = p_full._nwb_obj.processing['CalciumActivity']['CalciumSeriesSegmentationCoords']
        assert len(coords.plane_segmentations) == N_TIMES
        p_fast = ProjectData.load_final_project_data_from_nwb(synthetic_nwb, full_pynwb_read=False)
        try:
            assert p_fast._nwb_io.skipped_per_timepoint_tables
            for attr in ['red_traces', 'green_traces', 'final_tracks']:
                pd.testing.assert_frame_equal(getattr(p_full, attr), getattr(p_fast, attr), check_exact=True)
        finally:
            p_fast._nwb_io.close()
    finally:
        p_full._nwb_io.close()


def test_nwb_reader_and_constructor_options(synthetic_nwb):
    from wbfm.utils.projects.finished_project_data import ProjectData
    options = dict(load_traces=False, full_pynwb_read=False, lazy_segmentation=True, set_up_tracklet_interactivity=False)
    project = ProjectData.load_final_project_data(synthetic_nwb, initialization_kwargs=options)
    try:
        assert project.red_traces is None and project.green_traces is None
        assert project._nwb_io.skipped_per_timepoint_tables
        assert project.set_up_tracklet_interactivity is False
    finally:
        project._nwb_io.close()


def test_single_type_map_copy_restores_methods():
    import pynwb.core
    import hdmf.container
    before = (vars(pynwb.core.NWBMixin)['_get_type_map'], vars(hdmf.container.AbstractContainer)['_get_type_map'])
    with single_type_map_copy():
        with single_type_map_copy():
            assert vars(pynwb.core.NWBMixin)['_get_type_map'] is not before[0]
        # Still patched until the outermost context exits
        assert vars(pynwb.core.NWBMixin)['_get_type_map'] is not before[0]
    after = (vars(pynwb.core.NWBMixin)['_get_type_map'], vars(hdmf.container.AbstractContainer)['_get_type_map'])
    assert before == after
    assert utils_nwb_read._patch_depth == 0


def test_h5_file_with_path_references(synthetic_nwb):
    import h5py
    from wbfm.utils.nwb.utils_nwb_read import open_h5_file_for_reading
    with open_h5_file_for_reading(synthetic_nwb) as f, h5py.File(synthetic_nwb, 'r') as f_plain:
        spec_ref = f.attrs['.specloc']
        spec = f[spec_ref]
        assert spec.id == f_plain[spec_ref].id
        assert spec.name == f_plain[spec_ref].name == '/specifications'
        # Non-root targets are returned as h5py returns them
        rois = f['processing/CalciumActivity/SignalFluorescence/SignalCalciumImResponseSeries/rois']
        table = f[rois.attrs['table']]
        assert table.id == f['processing/CalciumActivity/CalciumSeriesSegmentationCoords/Seg_tpoint_0'].id
        # Plain paths are unaffected
        assert f['processing'].name == '/processing'


def test_hybrid_loads_normalization_without_rebuilding_local_fluorescence(synthetic_nwb, tmp_path, monkeypatch):
    from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
    from wbfm.utils.nwb import utils_nwb_export
    from wbfm.utils.projects.finished_project_data import ProjectData
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig

    project = make_synthetic_project(tmp_path, num_frames=N_TIMES, num_neurons=N_NEURONS)
    cfg = ModularProjectConfig(str(project.project_config_fname))
    nwb_cfg = cfg.get_nwb_config()
    nwb_cfg.config['nwb_filename'] = synthetic_nwb
    nwb_cfg.update_self_on_disk()
    trace_cfg = cfg.get_traces_config()
    for channel in ('red', 'green'):
        name = f'4-traces/{channel}_traces.h5'
        project.activity.to_hdf(project.project_dir / name, key='df')
        trace_cfg.config['traces'][channel] = name
    trace_cfg.update_self_on_disk()
    with NWBHDF5IO(synthetic_nwb, mode='r', load_namespaces=True) as io:
        expected = utils_nwb_export.convert_nwb_to_trace_dataframe(io.read())['SignalDFoF']

    def unexpected_fluorescence_read(*args):
        pytest.fail('Hybrid loading rebuilt existing fluorescence and positions')

    monkeypatch.setattr(utils_nwb_export, 'convert_nwb_to_trace_dataframe', unexpected_fluorescence_read)
    loaded = ProjectData.load_final_project_data(str(project.project_config_fname), allow_hybrid_loading=True)
    pd.testing.assert_frame_equal(loaded.nwb_dff_traces, expected)
    pd.testing.assert_frame_equal(loaded.red_traces, project.activity)


@pytest.mark.parametrize('series,default', [('SignalDFoF', 'SignalDFoF'), ('SignalFluorescence', 'green')])
def test_explorer_selects_and_plots_signal_only_nwb(synthetic_nwb, tmp_path, series, default):
    import shutil
    import h5py
    from napari.components import ViewerModel
    from PyQt5.QtWidgets import QApplication
    from unittest.mock import Mock
    from wbfm.gui.utils.napari_trace_explorer import napari_trace_explorer
    from wbfm.utils.projects.finished_project_data import ProjectData
    from wbfm.utils.projects.utils_project_status import check_traces_and_segmentation_sanity

    path = tmp_path / 'signal_only.nwb'
    shutil.copyfile(synthetic_nwb, path)
    with h5py.File(path, 'r+') as f:
        activity = f['processing/CalciumActivity']
        # The writer shares one ROI table region. Retain it when removing the reference series.
        response = activity[series]['SignalCalciumImResponseSeries']
        rois = response['rois']
        del response['rois']
        response['rois'] = rois
        for name in ('SignalDFoF', 'ReferenceFluorescence', 'SignalFluorescence'):
            if name != series:
                del activity[name]
        response['data'][0, 0] = 0.0  # A measured zero must survive initialization of the spatial layers.
        expected = response['data'][:]
        coords = activity['CalciumSeriesSegmentationCoords']
        for t in range(N_TIMES):
            mask = coords[f'Seg_tpoint_{t}/voxel_mask']
            mask[1] = (10 + t, 20 + t, 1, 1)
    data = ProjectData.load_final_project_data_from_nwb(str(path))
    try:
        assert data.red_traces is None
        assert check_traces_and_segmentation_sanity(data) == []
        assert data.neuron_names == [f'neuron_{i+1:03d}' for i in range(N_NEURONS)]
        assert data.final_tracks is not None
        np.testing.assert_array_equal(data.final_tracks['neuron_002', 'x'], 10 + np.arange(N_TIMES))
        # Exercise the real controls and plot with a headless layer model.
        app = QApplication.instance() or QApplication([])
        model = ViewerModel()
        viewer = Mock(wraps=model, window=Mock())
        viewer.layers, viewer.dims = model.layers, model.dims
        ui, _ = napari_trace_explorer(data, app=app, viewer=viewer)
        try:
            if series == 'SignalDFoF':
                assert 'final_track' in viewer.layers
                assert ui.max_time == N_TIMES - 1
                ui.zoom_next()
                ui.zoom_previous()
            assert ui.changeChannelDropdown.currentText() == default
            assert 'red' not in ui.trace_channels and 'ratio' not in ui.trace_channels
            assert ui.traces_mode_calculation_options == (['stored'] if series == 'SignalDFoF' else ['integration', 'z'])
            ui.changeBleachCorrectionCheckBox.setChecked(False)
            ui.changeTraceFilteringDropdown.setCurrentText('no_filtering')
            ui.changeTraceOutlierCheckBox.setChecked(False)
            for i, neuron in enumerate(data.neuron_names):
                ui.select_neuron(neuron)
                assert ui.current_neuron_name == neuron
                np.testing.assert_array_equal(ui.trace_line.get_ydata(), expected[:, i])
                if neuron == 'neuron_002':
                    np.testing.assert_array_equal(viewer.layers['final_track'].data[:, 2], 10 + np.arange(N_TIMES))
            np.testing.assert_array_equal(ui.tspan, np.arange(N_TIMES))
        finally:
            ui.close()
    finally:
        data._nwb_io.close()


def _normalized_mask_file(tmp_path, volumes, region):
    from pynwb import NWBFile
    from pynwb.ophys import DfOverF, OpticalChannel, ImageSegmentation, RoiResponseSeries

    nwb = NWBFile(session_description='ROI time series', identifier='roi-test',
                  session_start_time=datetime(2022, 12, 10, tzinfo=tz.tzutc()))
    activity = nwb.create_processing_module(name='CalciumActivity', description='calcium response series')
    seg = ImageSegmentation(name='CalciumSeriesSegmentationCoords')
    activity.add(seg)
    plane = nwb.create_imaging_plane(name='testplane', optical_channel=OpticalChannel(
        name='green', description='green', emission_lambda=500.), description='test',
        device=nwb.create_device(name='microscope'), excitation_lambda=488., indicator='GCaMP', location='head')
    for t, (mask_type, rows) in volumes.items():
        table = seg.create_plane_segmentation(name=f'Seg_tpoint_{t}', description='cell positions', imaging_plane=plane)
        for roi_id, name, mask in rows:
            table.add_roi(id=roi_id, **{mask_type: mask})
        if any(name for _, name, _ in rows):
            table.add_column(name='ID_labels', description='tracked cells', data=[name for _, name, _ in rows])
        if t == 0:
            rois = table.create_roi_table_region(region=region, description='selected cells')
    values = np.arange((max(volumes) + 1) * len(region)).reshape(-1, len(region))
    response = RoiResponseSeries(name='SignalCalciumImResponseSeries', data=values, unit='dF/F', rois=rois, rate=3.5)
    activity.add(DfOverF(name='SignalDFoF', roi_response_series=response))
    path = tmp_path / 'normalized.nwb'
    with NWBHDF5IO(str(path), 'w') as io:
        io.write(nwb)
    return path, values


@pytest.mark.parametrize('full_read', [True, False])
def test_normalized_pixel_mask_can_open(tmp_path, full_read):
    from wbfm.utils.projects.finished_project_data import ProjectData
    rows = [(0, '', [(2, 3, 1.)]), (1, '', [(4, 5, 1.)])]
    path, values = _normalized_mask_file(tmp_path, {t: ('pixel_mask', rows) for t in range(3)}, [1, 0])
    project = ProjectData.load_final_project_data_from_nwb(path, full_pynwb_read=full_read)
    try:
        np.testing.assert_array_equal(project.nwb_dff_traces[['neuron_002', 'neuron_001']], values)
        assert project.final_tracks is None
    finally:
        project._nwb_io.close()


@pytest.mark.parametrize('full_read', [True, False])
def test_volume_tracks_follow_roi_labels(tmp_path, full_read):
    from wbfm.utils.projects.finished_project_data import ProjectData
    rows = [(0, 'neuron_002', [(1, 2, 1, 1.)]), (1, 'neuron_004', [(4, 3, 1, 1.)])]
    # Row IDs are local to each PlaneSegmentation. Here only the labels track cells through a reorder.
    swapped = [(0, rows[1][1], rows[1][2]), (1, rows[0][1], rows[0][2])]
    path, _ = _normalized_mask_file(tmp_path, {0: ('voxel_mask', rows), 1: ('voxel_mask', swapped)}, [0, 1])
    project = ProjectData.load_final_project_data_from_nwb(path, full_pynwb_read=full_read)
    try:
        np.testing.assert_array_equal(project.final_tracks['neuron_002', 'x'], [1, 1])
        np.testing.assert_array_equal(project.final_tracks['neuron_004', 'x'], [4, 4])
    finally:
        project._nwb_io.close()


@pytest.mark.parametrize('full_read', [True, False])
def test_ragged_voxel_masks_have_one_centroid_per_roi(tmp_path, full_read):
    from wbfm.utils.projects.finished_project_data import ProjectData
    rows = [(0, '', [(2, 3, 1, 0.25), (4, 3, 1, 0.75)]), (1, '', [(20, 7, 1, 1.)])]
    path, _ = _normalized_mask_file(tmp_path, {t: ('voxel_mask', rows) for t in range(2)}, [0, 1])
    project = ProjectData.load_final_project_data_from_nwb(path, full_pynwb_read=full_read)
    try:
        assert set(project.final_tracks.columns.get_level_values(0)) == {'neuron_001', 'neuron_002'}
        np.testing.assert_array_equal(project.final_tracks['neuron_001', 'x'], [3.5, 3.5])
        np.testing.assert_array_equal(project.final_tracks['neuron_002', 'x'], [20, 20])
    finally:
        project._nwb_io.close()


@pytest.mark.parametrize('missing_volume', [False, True])
def test_viewer_tracks_keep_zero_planes_and_volume_indices(tmp_path, missing_volume):
    from wbfm.utils.external.utils_pandas import build_tracks_from_dataframe
    from wbfm.utils.projects.finished_project_data import ProjectData
    times = [0, 2, 3] if missing_volume else [0, 1, 2, 3]
    z = 1 if missing_volume else 0
    volumes = {t: ('voxel_mask', [(0, 'neuron_001', [(t + 1, 2, z, 1.)])]) for t in times}
    path, _ = _normalized_mask_file(tmp_path, volumes, [0])
    project = ProjectData.load_final_project_data_from_nwb(path)
    try:
        points, _, _ = build_tracks_from_dataframe(project.final_tracks['neuron_001'])
        np.testing.assert_array_equal(points, [[t, z, t + 1, 2] for t in times])
    finally:
        project._nwb_io.close()

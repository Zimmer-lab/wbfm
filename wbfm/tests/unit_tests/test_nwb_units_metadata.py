"""
NWB export metadata: segmentation loading edge cases, recording identity, physical units per lab.

Everything is synthetic and tiny; no cluster data.
"""
import numpy as np
import pytest

from wbfm.utils.projects.finished_project_data import _nwb_segmentation_to_tzxy


@pytest.mark.parametrize('lazy', [True, False])
@pytest.mark.parametrize('shape', [(1, 4, 5, 3), (6, 4, 5, 1), (1, 4, 5, 1), (1, 4, 5, 1, 1), (6, 4, 5, 3, 1)])
def test_nwb_segmentation_keeps_singleton_time_and_z(shape, lazy):
    rng = np.random.default_rng(0)
    dat = rng.integers(0, 5, shape).astype(np.uint16)
    out = _nwb_segmentation_to_tzxy(dat, lazy=lazy)
    t, x, y, z = shape[:4]
    assert out.shape == (t, z, x, y)
    np.testing.assert_array_equal(np.asarray(out), dat.reshape(shape[:4]).transpose((0, 3, 1, 2)))


def test_nwb_segmentation_rejects_multichannel():
    with pytest.raises(ValueError, match='single-channel'):
        _nwb_segmentation_to_tzxy(np.zeros((2, 4, 5, 3, 2)), lazy=True)


# ---------------------------------------------------------------------------------------------------------------
# Zimmer recording identity
# ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('name,expected_subject,expected_strain,expected_time', [
    ('/lisc/data/work/ulises/20221127/data/ZIM2165_Gcamp7b_worm1/2022-11-27_15-14_ZIM2165_worm1_GC7b_Ch0/'
     '2022-11-27_15-14_ZIM2165_worm1_GC7b_Ch0bigtiff.btf', '2022-11-27_15-14_ZIM2165_worm1_GC7b', 'ZIM2165',
     (2022, 11, 27, 15, 14)),
    ('2023-11-21_12-39_wt_worm1_again2_Ch0_bigtiff.btf', '2023-11-21_12-39_wt_worm1_again2', None,
     (2023, 11, 21, 12, 39)),
    ('2023-11-13_11-28_gcy9_gcy31_gcy35_lite1_worm1_again_Ch0', '2023-11-13_11-28_gcy9_gcy31_gcy35_lite1_worm1_again',
     None, (2023, 11, 13, 11, 28)),
    ('2024-09-30_11-31_ZIM2165_immob_o2_worm1', '2024-09-30_11-31_ZIM2165_immob_o2_worm1', 'ZIM2165',
     (2024, 9, 30, 11, 31)),
    ('2022-11-27_15-14_ZIM2165_worm1_GC7b_Ch0-BH', '2022-11-27_15-14_ZIM2165_worm1_GC7b', 'ZIM2165',
     (2022, 11, 27, 15, 14)),
])
def test_parse_zimmer_recording_name(name, expected_subject, expected_strain, expected_time):
    from wbfm.utils.nwb.utils_nwb_export import parse_zimmer_recording_name
    session_start_time, subject_id, strain = parse_zimmer_recording_name(name)
    assert (session_start_time.year, session_start_time.month, session_start_time.day,
            session_start_time.hour, session_start_time.minute) == expected_time
    assert session_start_time.tzinfo is not None
    assert subject_id == expected_subject
    assert strain == expected_strain


@pytest.mark.parametrize('name', ['ZIM2165_Gcamp7b_worm1', '2022-11-23_worm11', 'not_a_parseable_name', '', None,
                                  '2022-13-27_15-14_worm1'])
def test_parse_zimmer_recording_name_rejects(name):
    from wbfm.utils.nwb.utils_nwb_export import parse_zimmer_recording_name
    assert parse_zimmer_recording_name(name) is None


def _project(config=None, raw_data_dir=None, shortened_name='project'):
    from types import SimpleNamespace
    return SimpleNamespace(project_config=SimpleNamespace(config=config or {}), raw_data_dir=raw_data_dir,
                           shortened_name=shortened_name)


def test_zimmer_identity_prefers_raw_data_file():
    from pathlib import Path
    from wbfm.utils.nwb.utils_nwb_export import zimmer_recording_identity
    # Folder for all channels has no date; the file name does. The project name time differs: the file wins.
    project = _project(
        config={'red_bigtiff_fname': '/d/2023-11-21_19-50_gcy9_worm2/2023-11-21_15-42_gcy9_worm2_Ch0/'
                                     '2023-11-21_15-42_gcy9_worm2_Ch0_bigtiff.btf'},
        raw_data_dir=Path('/d/ZIM2165_Gcamp7b_worm2'), shortened_name='2023-11-21_19-50_gcy9_worm2-2023-11-21')
    start, subject, _ = zimmer_recording_identity(project)
    assert (start.hour, start.minute) == (15, 42)
    assert subject == '2023-11-21_15-42_gcy9_worm2'


def test_zimmer_identity_distinct_per_recording():
    from wbfm.utils.nwb.utils_nwb_export import zimmer_recording_identity
    names = ['2022-11-27_15-14_ZIM2165_worm1_GC7b_Ch0', '2022-11-27_15-59_ZIM2165_worm3_GC7b_Ch0']
    ids = [zimmer_recording_identity(_project(config={'red_fname': f'/d/{n}'})) for n in names]
    assert ids[0][0] != ids[1][0] and ids[0][1] != ids[1][1]


def test_zimmer_identity_raises_without_parseable_name():
    from datetime import datetime
    from wbfm.utils.nwb.utils_nwb_export import zimmer_recording_identity
    project = _project(config={'red_bigtiff_fname': ''}, raw_data_dir=None, shortened_name='2022-11-23_worm11')
    with pytest.raises(ValueError, match='session_start_time and subject_id'):
        zimmer_recording_identity(project)
    # Explicit values are used as given
    start = datetime(2022, 11, 23, 16, 0)
    assert zimmer_recording_identity(project, session_start_time=start, subject_id='worm11')[:2] == (start, 'worm11')


@pytest.mark.parametrize('channel,fluor,excitation', [('red', 'mScarlet', 561.0), ('green', 'GFP-GCaMP', 488.0)])
def test_laser_description_names_its_own_channel(channel, fluor, excitation):
    from wbfm.utils.nwb.utils_nwb_export import laser_properties
    description = laser_properties(channel)[3]
    assert description.startswith(f'{fluor} channel, {excitation} nm excitation')
    assert 'f5' not in description and 'f4' not in description
    if channel == 'red':
        assert 'GCaMP' not in description


# ---------------------------------------------------------------------------------------------------------------
# Centroid timing: written as volume / rate seconds, read back as volume indices
# ---------------------------------------------------------------------------------------------------------------

def test_centroids_written_with_rate_and_read_as_volumes(tmp_path):
    import pandas as pd
    from datetime import datetime
    from pynwb import NWBFile, NWBHDF5IO
    from wbfm.utils.nwb.utils_nwb_export import df_to_nwb_tracking, load_per_neuron_position

    volumes = [2, 3, 5]  # gap at 4: filled with NaN
    cols = {('n1', c): np.arange(3, dtype=float) + k for k, c in enumerate('xyz')}
    cols[('n1', 'raw_segmentation_id')] = np.array([1.0, 2.0, 3.0])
    df = pd.DataFrame(cols, index=volumes)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    position, dt = df_to_nwb_tracking(df, rate=2.0)

    nwb = NWBFile(session_description='t', identifier='t', session_start_time=datetime(2024, 1, 1))
    module = nwb.create_processing_module(name='CalciumActivity', description='t')
    module.add(position)
    module.add(dt)
    fname = str(tmp_path / 'centroids.nwb')
    with NWBHDF5IO(fname, 'w') as io:
        io.write(nwb)

    with NWBHDF5IO(fname, 'r') as io:
        activity = io.read().processing['CalciumActivity']
        series = activity['NeuronCentroids']['n1']
        assert series.timestamps is None
        assert series.rate == 2.0 and series.starting_time == pytest.approx(1.0)  # volume 2 at 2 / 2.0 s
        df_read = load_per_neuron_position(activity['NeuronCentroids'])
        assert list(df_read.index) == [2, 3, 4, 5]
        assert np.isnan(df_read.loc[4, ('n1', 'x')])
        np.testing.assert_array_equal(df_read.loc[[2, 3, 5], ('n1', 'x')], [0, 1, 2])
        assert list(activity['NeuronSegmentationID'].id[:]) == [2, 3, 4, 5]


def test_legacy_centroid_timestamps_are_kept():
    import pandas as pd
    from wbfm.utils.nwb.utils_nwb_export import df_to_nwb_tracking, load_per_neuron_position
    df = pd.DataFrame({('n1', c): np.arange(4, dtype=float) for c in 'xyz'})
    df[('n1', 'raw_segmentation_id')] = 1.0
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    position, _ = df_to_nwb_tracking(df)
    np.testing.assert_array_equal(position['n1'].timestamps, np.arange(4))
    assert list(load_per_neuron_position(position).index) == [0, 1, 2, 3]


def test_legacy_centroid_timestamps_read_from_file(tmp_path):
    # Older files store the volume indices as explicit timestamps; they must read back unchanged
    from datetime import datetime
    from pynwb import NWBFile, NWBHDF5IO
    from pynwb.behavior import Position, SpatialSeries
    from wbfm.utils.nwb.utils_nwb_export import load_per_neuron_position
    nwb = NWBFile(session_description='t', identifier='t', session_start_time=datetime(2024, 1, 1).astimezone())
    position = Position(name='NeuronCentroids')
    position.add_spatial_series(SpatialSeries(name='n1', data=np.ones((3, 3)), reference_frame='r',
                                              timestamps=np.array([4.0, 5.0, 6.0])))
    nwb.create_processing_module(name='CalciumActivity', description='t').add(position)
    fname = str(tmp_path / 'legacy.nwb')
    with NWBHDF5IO(fname, 'w') as io:
        io.write(nwb)
    with NWBHDF5IO(fname, 'r') as io:
        df = load_per_neuron_position(io.read().processing['CalciumActivity']['NeuronCentroids'])
        assert list(df.index) == [4, 5, 6]


def test_centroid_series_without_time_axis_raises_value_error():
    from types import SimpleNamespace
    from wbfm.utils.nwb.utils_nwb_export import _spatial_series_volume_index
    with pytest.raises(ValueError, match='neither timestamps nor a positive rate'):
        _spatial_series_volume_index(SimpleNamespace(name='n1', timestamps=None, rate=None), 3)
    with pytest.raises(ValueError, match='3 timestamps for 4 rows'):
        _spatial_series_volume_index(SimpleNamespace(name='n1', timestamps=np.arange(3)), 4)


# ---------------------------------------------------------------------------------------------------------------
# Zimmer export: label spaces of the two segmentations, grid spacing and rate
# ---------------------------------------------------------------------------------------------------------------

# Zimmer acquisition settings: camera frames per second (load_from_config's default; projects do not set it),
# exposure (ms), saved planes (+ 2 flyback planes per volume)
ZIMMER_CAMERA_FPS, ZIMMER_EXPOSURE_MS, ZIMMER_SAVED_PLANES = 1000, 12, 22


def _zimmer_project_config():
    """The parts of a project config that PhysicalUnitConversion.load_from_config reads."""
    from types import SimpleNamespace
    return SimpleNamespace(
        config={'physical_units': {'exposure_time': ZIMMER_EXPOSURE_MS}},
        logger=SimpleNamespace(debug=lambda *a, **k: None, warning=lambda *a, **k: None),
        get_num_slices_robust=lambda: ZIMMER_SAVED_PLANES,
        get_preprocessing_config=lambda: SimpleNamespace(config={}),
        get_raw_data_config=lambda: SimpleNamespace(has_valid_self_path=False))


@pytest.fixture
def zimmer_export(tmp_path, monkeypatch):
    import wbfm.utils.nwb.utils_nwb_export as nwb_export
    from wbfm.tests.unit_tests.test_single_channel_nwb import _FakeProjectData, NEURONS
    from wbfm.utils.projects.physical_units import PhysicalUnitConversion
    monkeypatch.setattr(nwb_export, 'check_all_needed_data_for_step', lambda *args, **kwargs: True)

    project = _FakeProjectData(single_channel=False)
    # Units as a real project derives them from its config (Zimmer defaults: 0.325 um xy, 1.5 um z)
    project.physical_unit_conversion = PhysicalUnitConversion.load_from_config(_zimmer_project_config())
    # Raw masks use per-volume IDs (here 10 + 2 * neuron index), unlike the tracked labels 1..N
    raw = np.zeros_like(project.segmentation, dtype=np.uint16)
    for i in range(len(NEURONS)):
        raw[project.segmentation == i + 1] = 10 + 2 * i
    project.raw_segmentation = raw
    for i, name in enumerate(NEURONS):
        project.final_tracks[(name, 'raw_segmentation_id')] = float(10 + 2 * i)
    _, fname = nwb_export.nwb_using_project_data(project, include_image_data=True, output_folder=str(tmp_path))
    return project, fname


def test_zimmer_export_writes_raw_segmentation_for_segmentation_ids(zimmer_export):
    import h5py
    from wbfm.tests.unit_tests.test_single_channel_nwb import NEURONS
    from wbfm.utils.projects.finished_project_data import ProjectData
    project, fname = zimmer_export
    with h5py.File(fname, 'r') as f:
        activity = f['processing/CalciumActivity']
        assert {'CalciumSeriesSegmentation', 'CalciumSeriesSegmentationUntracked'} <= set(activity.keys())
        assert activity['CalciumSeriesSegmentationUntracked/data'].attrs['unit'] == 'label ID'
        raw = activity['CalciumSeriesSegmentationUntracked/data'][:]
        for name in NEURONS:
            ids = activity[f'NeuronSegmentationID/{name}'][:]
            # Every stored raw ID exists in the raw segmentation, at each volume
            assert all((raw[t] == ids[t]).any() for t in range(len(ids)))

    loaded = ProjectData.load_final_project_data_from_nwb(fname)
    try:
        np.testing.assert_array_equal(np.asarray(loaded.raw_segmentation), project.raw_segmentation)
        np.testing.assert_array_equal(np.asarray(loaded.segmentation), project.segmentation)
        assert list(loaded.final_tracks.index) == list(range(project.segmentation.shape[0]))
    finally:
        loaded._nwb_io.close()


def test_tracked_alias_is_not_written_as_untracked(tmp_path, monkeypatch):
    import h5py
    import wbfm.utils.nwb.utils_nwb_export as nwb_export
    from wbfm.tests.unit_tests.test_single_channel_nwb import _FakeProjectData
    from wbfm.utils.projects.finished_project_data import ProjectData
    monkeypatch.setattr(nwb_export, 'check_all_needed_data_for_step', lambda *args, **kwargs: True)

    # 1. raw_segmentation is the same object as segmentation (the NWB reader's stand-in)
    project = _FakeProjectData(single_channel=False)
    project.raw_segmentation = project.segmentation
    _, fname = nwb_export.nwb_using_project_data(project, include_image_data=True, output_folder=str(tmp_path))
    with h5py.File(fname, 'r') as f:
        assert 'CalciumSeriesSegmentation' in f['processing/CalciumActivity']
        assert 'CalciumSeriesSegmentationUntracked' not in f['processing/CalciumActivity']

    # 2. Read back: the stand-in is flagged, so a re-export does not write it either, even as a different object
    loaded = ProjectData.load_final_project_data_from_nwb(fname)
    try:
        assert loaded.raw_segmentation_is_tracked
        assert nwb_export.untracked_segmentation_or_none(loaded) is None
    finally:
        loaded._nwb_io.close()
    project.raw_segmentation = np.array(project.segmentation)
    project.raw_segmentation_is_tracked = True
    assert nwb_export.untracked_segmentation_or_none(project) is None
    project.raw_segmentation_is_tracked = False
    assert nwb_export.untracked_segmentation_or_none(project) is project.raw_segmentation


def test_untracked_segmentation_always_loads_lazily(zimmer_export, monkeypatch):
    import wbfm.utils.projects.finished_project_data as fpd
    from wbfm.utils.projects.finished_project_data import ProjectData
    _, fname = zimmer_export
    calls = []
    original = fpd._nwb_segmentation_to_tzxy

    def spy(dat, lazy):
        calls.append((dat.name.split('/')[-2], lazy))
        return original(dat, lazy)
    monkeypatch.setattr(fpd, '_nwb_segmentation_to_tzxy', spy)
    loaded = ProjectData.load_final_project_data_from_nwb(fname, lazy_segmentation=False)
    try:
        assert ('CalciumSeriesSegmentation', False) in calls
        assert ('CalciumSeriesSegmentationUntracked', True) in calls
    finally:
        loaded._nwb_io.close()


@pytest.mark.parametrize('error', [TypeError, ValueError])
def test_project_load_survives_unreadable_centroids(zimmer_export, monkeypatch, error):
    import wbfm.utils.nwb.utils_nwb_export as nwb_export
    from wbfm.utils.projects.finished_project_data import ProjectData
    _, fname = zimmer_export

    def broken(module):
        raise error("no time axis")
    monkeypatch.setattr(nwb_export, 'load_per_neuron_position', broken)
    loaded = ProjectData.load_final_project_data_from_nwb(fname)
    try:
        assert loaded.segmentation is not None and loaded.final_tracks is not None
    finally:
        loaded._nwb_io.close()


def test_zimmer_export_grid_spacing_and_rate(zimmer_export):
    from pynwb import NWBHDF5IO
    project, fname = zimmer_export
    # The rate comes from the project's acquisition settings: camera fps / exposure / camera frames per volume
    expected_rate = ZIMMER_CAMERA_FPS / ZIMMER_EXPOSURE_MS / (ZIMMER_SAVED_PLANES + 2)
    assert expected_rate == pytest.approx(3.47, abs=0.01)
    assert project.physical_unit_conversion.volumes_per_second == pytest.approx(expected_rate)
    with NWBHDF5IO(fname, 'r', load_namespaces=True) as io:
        nwb = io.read()
        series = nwb.acquisition['CalciumImageSeries']
        np.testing.assert_allclose(series.imaging_volume.grid_spacing[:], [0.325, 0.325, 1.5])  # x, y, z
        assert series.imaging_volume.grid_spacing_unit == 'um'
        assert series.rate == pytest.approx(expected_rate)
        activity = nwb.processing['CalciumActivity']
        assert activity['CalciumSeriesSegmentation'].rate == pytest.approx(expected_rate)
        assert series.scan_line_rate is None and activity['CalciumSeriesSegmentation'].scan_line_rate is None
        centroid = next(iter(activity['NeuronCentroids'].spatial_series.values()))
        assert centroid.rate == pytest.approx(expected_rate) and centroid.timestamps is None
        assert nwb.session_start_time.year == 2022 and nwb.subject.subject_id == '2022-11-27_15-14_ZIM2165_worm1_GC7b'
        # The Zimmer optics, with the laser description written into each channel
        channels = {c.name: c for c in series.imaging_volume.optical_channel_plus}
        assert channels['mScarlet'].excitation_lambda == pytest.approx(561.0)
        assert channels['mScarlet'].description.startswith('mScarlet channel, 561.0 nm excitation, 617.0/73.0 nm')
        assert channels['GFP-GCaMP'].description.startswith('GFP-GCaMP channel, 488.0 nm excitation')


# ---------------------------------------------------------------------------------------------------------------
# Flavell converter
# ---------------------------------------------------------------------------------------------------------------

FLAVELL_SHAPE = (6, 5, 4)  # x, y, z as stored in the NRRD files


def _write_flavell_dir(base_dir, spacing=0.54, missing_green=(2,), name='2022-03-31-01'):
    import json
    import nrrd
    rng = np.random.default_rng(0)
    (base_dir / 'NRRD_cropped').mkdir(parents=True)
    (base_dir / 'img_roi_watershed').mkdir()
    header = {'space': 'left-posterior-superior', 'space directions': np.diag([spacing] * 3)}
    for t in (1, 2, 3):
        for ch in (1, 2):
            if ch == 1 and t in missing_green:
                continue
            data = rng.integers(1, 500, FLAVELL_SHAPE).astype(np.uint16)
            nrrd.write(str(base_dir / 'NRRD_cropped' / f'{name}_t{t:04d}_ch{ch}.nrrd'), data, header)
        seg = np.zeros(FLAVELL_SHAPE, dtype=np.uint16)
        seg[1:3, 1:3, 1:3] = 7
        seg[4:6, 3:5, 2:4] = 9
        nrrd.write(str(base_dir / 'img_roi_watershed' / f'{t}.nrrd'), seg, header)
    tracking = {'101': {str(t): [7] for t in (1, 2, 3)}, '102': {str(t): [9] for t in (1, 2, 3)}}
    (base_dir / f'{name}_inv_map.json').write_text(json.dumps(tracking))


@pytest.fixture
def flavell_nwb(tmp_path):
    from wbfm.utils.nwb.convert_flavell_data import convert_flavell_to_nwb
    base_dir = tmp_path / 'flavell'
    _write_flavell_dir(base_dir)
    fname = str(tmp_path / 'flavell.nwb')
    convert_flavell_to_nwb(str(base_dir), fname)
    return fname


def _assert_unknown_optics(imaging_volume):
    """Channels without recorded optics: NaN wavelengths, and the description says so."""
    channels = list(imaging_volume.optical_channel_plus)
    assert {c.name for c in channels} == {'red', 'green'}
    for c in channels:
        assert np.isnan(c.excitation_lambda) and np.isnan(c.emission_lambda)
        assert np.isnan(c.excitation_range[:]).all() and np.isnan(c.emission_range[:]).all()
        assert 'wavelengths are unknown' in c.description
    assert list(imaging_volume.order_optical_channels.channels[:]) == ['red: wavelengths unknown',
                                                                       'green: wavelengths unknown']


def test_flavell_grid_spacing_and_rate(flavell_nwb):
    from pynwb import NWBHDF5IO
    with NWBHDF5IO(flavell_nwb, 'r', load_namespaces=True) as io:
        nwb = io.read()
        series = nwb.acquisition['CalciumImageSeries']
        np.testing.assert_allclose(series.imaging_volume.grid_spacing[:], [0.54, 0.54, 0.54])  # from the NRRD header
        assert series.rate == pytest.approx(1.7)
        activity = nwb.processing['CalciumActivity']
        assert activity['CalciumSeriesSegmentationUntracked'].rate == pytest.approx(1.7)
        assert activity['CalciumSeriesSegmentationUntracked'].unit == 'label ID'
        # No scan line rate: the source data do not give one
        assert series.scan_line_rate is None
        assert activity['CalciumSeriesSegmentationUntracked'].scan_line_rate is None
        centroid = next(iter(activity['NeuronCentroids'].spatial_series.values()))
        assert centroid.rate == pytest.approx(1.7) and centroid.timestamps is None
        # Lab-neutral device and channel names
        assert 'Zeiss' not in (series.device.description or '')
        _assert_unknown_optics(series.imaging_volume)


def test_flavell_identity_from_recording_name(flavell_nwb):
    from pynwb import NWBHDF5IO
    with NWBHDF5IO(flavell_nwb, 'r', load_namespaces=True) as io:
        nwb = io.read()
        assert nwb.identifier == '2022-03-31-01'
        start = nwb.session_start_time
        assert (start.year, start.month, start.day, start.hour, start.minute) == (2022, 3, 31, 0, 0)
        assert start.utcoffset() is not None
        assert '2022-03-31-01' in nwb.session_description
        assert 'time of day is unknown' in nwb.session_description
        # No invented placeholder imaging plane: the only one is the volume built from the NRRD headers
        assert set(nwb.imaging_planes) == {'CalciumImVol'}


def test_flavell_requires_start_time_without_dated_name(tmp_path):
    from datetime import datetime, timezone
    from pynwb import NWBHDF5IO
    from wbfm.utils.nwb.convert_flavell_data import convert_flavell_to_nwb
    base_dir = tmp_path / 'flavell'
    _write_flavell_dir(base_dir, name='worm_a')
    fname = str(tmp_path / 'flavell.nwb')
    with pytest.raises(ValueError, match='session_start_time'):
        convert_flavell_to_nwb(str(base_dir), fname)
    with pytest.raises(ValueError, match='time zone'):
        convert_flavell_to_nwb(str(base_dir), fname, session_start_time=datetime(2022, 3, 31, 14))
    start = datetime(2022, 3, 31, 14, 5, tzinfo=timezone.utc)
    convert_flavell_to_nwb(str(base_dir), fname, session_start_time=start)
    with NWBHDF5IO(fname, 'r', load_namespaces=True) as io:
        nwb = io.read()
        assert nwb.identifier == 'worm_a' and nwb.session_start_time == start
        assert 'unknown' not in nwb.session_description


@pytest.mark.parametrize('name,expected', [('2022-03-16-03', (2022, 3, 16)), ('2022-13-16-03', None),
                                           ('2022-03-16', None), ('worm_a', None)])
def test_flavell_session_start_time(name, expected):
    from wbfm.utils.nwb.convert_flavell_data import flavell_session_start_time
    start = flavell_session_start_time(name)
    assert (start if start is None else (start.year, start.month, start.day)) == expected


def test_flavell_recording_name_must_match_nrrd_names(tmp_path):
    from wbfm.utils.nwb.convert_flavell_data import flavell_recording_name
    base_dir = tmp_path / 'flavell'
    _write_flavell_dir(base_dir)
    assert flavell_recording_name(str(base_dir)) == '2022-03-31-01'
    (base_dir / '2022-03-31-01_inv_map.json').rename(base_dir / '2022-03-30-02_inv_map.json')
    with pytest.raises(ValueError, match='differs from the NRRD file names'):
        flavell_recording_name(str(base_dir))


def test_flavell_missing_volumes_keep_dtype_and_are_recorded(flavell_nwb):
    import h5py
    with h5py.File(flavell_nwb, 'r') as f:
        series = f['acquisition/CalciumImageSeries']
        data = series['data']
        assert data.dtype == np.uint16
        assert data.shape == (3,) + FLAVELL_SHAPE + (2,)
        assert not data[1, ..., 1].any() and data[0, ..., 1].any()  # green of t=2 (volume 1) is missing
        assert 'no green source file, written as zeros: [1]' in series.attrs['comments']
        assert 'no red source file, written as zeros: []' in series.attrs['comments']


def test_flavell_grid_spacing_rejects_inconsistent_headers(tmp_path):
    import nrrd
    from wbfm.utils.nwb.convert_flavell_data import read_flavell_grid_spacing
    base_dir = tmp_path / 'flavell'
    _write_flavell_dir(base_dir)
    assert read_flavell_grid_spacing(str(base_dir)) == pytest.approx((0.54, 0.54, 0.54))
    seg = base_dir / 'img_roi_watershed' / '1.nrrd'
    data, header = nrrd.read(str(seg))
    header['space directions'] = np.diag([0.3] * 3)
    nrrd.write(str(seg), data, header)
    with pytest.raises(ValueError, match='differ'):
        read_flavell_grid_spacing(str(base_dir))
    header['space directions'] = np.array([[0.3, 0.1, 0], [0, 0.3, 0], [0, 0, 0.3]])
    nrrd.write(str(seg), data, header)
    with pytest.raises(ValueError, match='axis-aligned'):
        read_flavell_grid_spacing(str(base_dir))
    with pytest.raises(FileNotFoundError, match='No NRRD files'):
        read_flavell_grid_spacing(str(tmp_path / 'empty'))


# ---------------------------------------------------------------------------------------------------------------
# Samuel (Harvard) converter
# ---------------------------------------------------------------------------------------------------------------

HARVARD_T, HARVARD_N, HARVARD_FRAME = 4, 3, (2, 6, 5, 4)  # frame: channel, x, y, z


@pytest.fixture
def harvard_h5(tmp_path):
    import h5py
    rng = np.random.default_rng(0)
    fname = tmp_path / 'sample.h5'
    with h5py.File(fname, 'w') as f:
        f['ci_int'] = rng.random((HARVARD_N, HARVARD_T, 12))
        f['points'] = rng.integers(0, 4, (HARVARD_T, HARVARD_N, 3)).astype(float)
        for t in range(HARVARD_T):
            f[f'{t}/frame'] = rng.integers(1, 500, HARVARD_FRAME).astype(np.uint16)
    return str(fname)


def _convert_harvard(harvard_h5, tmp_path, monkeypatch, **kwargs):
    import dask.array as da
    import wbfm.utils.nwb.convert_harvard_data as harvard
    # The watershed needs a dask cluster; the segmentation values do not matter here
    monkeypatch.setattr(harvard, 'segment_from_centroids_using_watershed',
                        lambda points, video, **kw: da.zeros((HARVARD_T,) + HARVARD_FRAME[1:], dtype=np.uint16))
    fname = str(tmp_path / 'sample.nwb')
    harvard.convert_harvard_to_nwb(harvard_h5, output_path=fname, **kwargs)
    return fname


def test_harvard_session_start_time(harvard_h5, tmp_path, monkeypatch):
    # Default: the publication date of Susoy et al. 2021, stated in the session description (never the conversion time)
    from pynwb import NWBHDF5IO
    with NWBHDF5IO(_convert_harvard(harvard_h5, tmp_path, monkeypatch), 'r', load_namespaces=True) as io:
        nwb = io.read()
        start = nwb.session_start_time
        assert (start.year, start.month, start.day) == (2021, 9, 16)
        assert 'publication date' in nwb.session_description
    from datetime import datetime
    with pytest.raises(ValueError, match='time zone'):
        _convert_harvard(harvard_h5, tmp_path, monkeypatch, session_start_time=datetime(2019, 5, 14, 13, 20))


def test_harvard_grid_spacing_rate_and_metadata(harvard_h5, tmp_path, monkeypatch):
    from datetime import datetime, timezone
    from pynwb import NWBHDF5IO
    start = datetime(2019, 5, 14, 13, 20, tzinfo=timezone.utc)
    fname = _convert_harvard(harvard_h5, tmp_path, monkeypatch, session_start_time=start)
    with NWBHDF5IO(fname, 'r', load_namespaces=True) as io:
        nwb = io.read()
        series = nwb.acquisition['CalciumImageSeries']
        np.testing.assert_allclose(series.imaging_volume.grid_spacing[:], [0.45, 0.45, 1.75])  # x, y, z
        assert series.rate == pytest.approx(10.0)
        assert nwb.session_start_time == start
        assert nwb.lab == 'Samuel lab' and nwb.institution == 'Harvard University'
        assert list(nwb.experimenter) == ['unknown'] and nwb.subject.description == 'unknown'
        assert nwb.identifier == 'samuel_lab_sample' and 'sample' in nwb.session_description
        activity = nwb.processing['CalciumActivity']
        assert activity['CalciumSeriesSegmentation'].rate == pytest.approx(10.0)
        assert activity['CalciumSeriesSegmentation'].unit == 'label ID'
        # No scan line rate: the source data do not give one
        assert series.scan_line_rate is None and activity['CalciumSeriesSegmentation'].scan_line_rate is None
        centroid = activity['NeuronCentroids']['neuron_001']
        assert centroid.unit == 'voxels' and centroid.rate == pytest.approx(10.0) and centroid.timestamps is None
        _assert_unknown_optics(series.imaging_volume)


# ---------------------------------------------------------------------------------------------------------------
# Session start times given by the user, and the generic export script
# ---------------------------------------------------------------------------------------------------------------

def test_parse_session_start_time_requires_time_zone():
    from wbfm.utils.nwb.utils_nwb_export import parse_session_start_time
    value = parse_session_start_time('2022-11-27T15:14:00+01:00')
    assert value.utcoffset().total_seconds() == 3600
    with pytest.raises(ValueError, match='time zone'):
        parse_session_start_time('2022-11-27T15:14:00')
    with pytest.raises(ValueError, match='ISO 8601'):
        parse_session_start_time('27.11.2022')


def test_export_script_passes_identity(monkeypatch):
    import importlib.util
    from pathlib import Path
    import wbfm
    script = Path(wbfm.__file__).parent / 'scripts' / 'postprocessing' / '4+export_as_nwb.py'
    spec = importlib.util.spec_from_file_location('export_as_nwb_script', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    calls = {}
    monkeypatch.setattr(module.ProjectData, 'load_final_project_data', staticmethod(lambda *a, **k: 'project'))
    monkeypatch.setattr(module, 'nwb_using_project_data', lambda project, **kwargs: calls.update(kwargs))
    module.ex.run(config_updates=dict(project_path='p', session_start_time='2022-11-23T16:00:00+01:00',
                                      subject_id='worm11', experimenter='Rey, Ulises'))
    assert calls['subject_id'] == 'worm11'
    assert (calls['session_start_time'].hour, calls['session_start_time'].utcoffset().total_seconds()) == (16, 3600)
    assert calls['experimenter'] == 'Rey, Ulises'
    # Defaults: parsed from the recording names; no experimenter
    module.ex.run(config_updates=dict(project_path='p'))
    assert calls['session_start_time'] is None and calls['subject_id'] is None
    assert calls['experimenter'] is None

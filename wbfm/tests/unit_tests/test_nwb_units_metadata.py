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

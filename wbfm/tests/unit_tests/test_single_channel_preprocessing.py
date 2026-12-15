"""
Step 0b (preprocessing) for single-channel recordings, on tiny synthetic videos in tmp_path

The raw data reader is replaced by small in-memory dask arrays (PreprocessingSettings.open_raw_data_as_4d_dask); the
rest of preprocess_fluorescence_data runs as usual. See docs/single_channel_design.md
"""
from pathlib import Path

import dask.array as da
import numpy as np
import pytest
import tifffile

import wbfm.pipeline.project_initialization as project_initialization
from wbfm.pipeline.project_initialization import build_project_structure_from_config, preprocess_fluorescence_data, \
    zip_zarr_using_config
from wbfm.utils.external.custom_errors import BackgroundSubtractionError
from wbfm.utils.external.utils_zarr import zarr_reader_folder_or_zipstore
from wbfm.utils.general.preprocessing.utils_preprocessing import PreprocessingSettings
from wbfm.utils.general.utils_filenames import generate_output_data_names
from wbfm.utils.projects.project_config_classes import ModularProjectConfig
from wbfm.tests.unit_tests.test_single_channel_creation import make_raw_folder, make_config, create_from_parent, \
    WORKTREE_DEFAULTS, DATASET_NAME

NUM_VOLUMES, NUM_PLANES, SZ = 12, 5, 32  # Note: alpha is calculated from the first 10 volumes


@pytest.fixture(autouse=True)
def use_local_project_defaults(monkeypatch):
    monkeypatch.setattr(project_initialization, 'get_location_of_new_project_defaults', lambda: WORKTREE_DEFAULTS)


def synthetic_video(seed):
    """Small video with a few bright blobs, so that bounding boxes and alignment have something to work with"""
    rng = np.random.default_rng(seed)
    vid = rng.integers(90, 110, size=(NUM_VOLUMES, NUM_PLANES, SZ, SZ)).astype('uint16')
    vid[:, :, 10:14, 10:14] += 1000
    vid[:, :, 20:23, 18:22] += 2000
    return vid


@pytest.fixture
def fake_raw_data(monkeypatch):
    """Replace the raw (ndtiff) reader; records which channels were opened"""
    videos = {True: synthetic_video(0), False: synthetic_video(1)}
    opened = []

    def fake_open(self, red_not_green=True, DEBUG=False):
        opened.append(red_not_green)
        return da.from_array(videos[red_not_green], chunks=(1, NUM_PLANES, SZ, SZ))

    monkeypatch.setattr(PreprocessingSettings, 'open_raw_data_as_4d_dask', fake_open)
    return videos, opened


@pytest.fixture
def warp_mat_spy(monkeypatch):
    """Camera alignment on synthetic data is not what is tested here; use identity, and record calls"""
    calls = []

    def fake_calculate_warp_mat(self, project_config):
        calls.append(project_config)
        self._camera_alignment_matrix = np.eye(2, 3, dtype=np.float32)

    monkeypatch.setattr(PreprocessingSettings, 'calculate_warp_mat', fake_calculate_warp_mat)
    return calls


def create_project(tmp_path, channels):
    parent = make_raw_folder(tmp_path, channels=channels)
    config = make_config(parent, tmp_path)
    project_fname = build_project_structure_from_config(config)
    cfg = ModularProjectConfig(str(project_fname))
    # Skip rigid alignment and silence the missing-background warning for these synthetic videos.
    pre = cfg.get_preprocessing_config()
    pre.config['do_rigid_alignment'] = False
    pre.config['do_background_subtraction'] = False
    pre.update_self_on_disk()
    return ModularProjectConfig(str(project_fname))


def run_preprocessing(cfg, zip_zarr):
    preprocess_fluorescence_data(cfg, to_zip_zarr_using_7z=zip_zarr)
    # Reload from disk, like the next pipeline step would
    return ModularProjectConfig(cfg.absolute_self_path)


@pytest.mark.parametrize('zip_zarr', [True, False])
def test_single_channel_preprocessing(tmp_path, fake_raw_data, warp_mat_spy, zip_zarr):
    videos, opened = fake_raw_data
    cfg = create_project(tmp_path, channels=(0,))
    assert cfg.is_single_channel

    red_out, green_out = generate_output_data_names(cfg)
    assert red_out == green_out

    cfg = run_preprocessing(cfg, zip_zarr)

    # No camera alignment, and only the (one) red channel was ever opened
    assert warp_mat_spy == []
    assert set(opened) == {True}

    p = cfg.get_preprocessing_class()
    red_fname = p.get_path_to_preprocessed_data(red_not_green=True)
    green_fname = p.get_path_to_preprocessed_data(red_not_green=False)
    assert red_fname is not None
    assert red_fname == green_fname
    pre_config = cfg.get_preprocessing_config().config
    assert pre_config['preprocessed_red_fname'] == pre_config['preprocessed_green_fname']
    if zip_zarr:
        assert red_fname.endswith('.zarr.zip')

    # Exactly one video written to dat/
    dat_folder = Path(cfg.project_dir) / 'dat'
    written = [f.name for f in dat_folder.iterdir() if '.zarr' in f.name]
    assert len(written) == 1, written

    # Content: the one channel, unmirrored (only background reset / no other changes are configured)
    dat = np.array(zarr_reader_folder_or_zipstore(red_fname))
    assert dat.shape == videos[True].shape

    # Alpha ready from the one channel, same value under both keys
    assert p.alpha_is_ready
    assert pre_config['alpha_red'] is not None
    assert pre_config['alpha_red'] == pre_config['alpha_green']

    # Per-volume warp matrices saved, but no camera alignment file
    assert not list(dat_folder.glob('*camera_alignment*'))

    # Bounding boxes as before
    assert Path(cfg.get_preprocessing_config().resolve_relative_path_from_config('bounding_boxes_fname')).exists()


def test_two_channel_preprocessing_unchanged(tmp_path, fake_raw_data, warp_mat_spy):
    videos, opened = fake_raw_data
    cfg = create_project(tmp_path, channels=(0, 1))
    assert not cfg.is_single_channel

    red_out, green_out = generate_output_data_names(cfg)
    assert red_out != green_out
    assert Path(red_out).name == f'{DATASET_NAME}_Ch0_preprocessed.zarr'
    assert Path(green_out).name == f'{DATASET_NAME}_Ch1_preprocessed.zarr'

    cfg = run_preprocessing(cfg, zip_zarr=True)

    assert len(warp_mat_spy) == 1
    assert set(opened) == {True, False}

    p = cfg.get_preprocessing_class()
    red_fname = p.get_path_to_preprocessed_data(red_not_green=True)
    green_fname = p.get_path_to_preprocessed_data(red_not_green=False)
    assert red_fname != green_fname
    assert red_fname.endswith('Ch0_preprocessed.zarr.zip')
    assert green_fname.endswith('Ch1_preprocessed.zarr.zip')
    np.testing.assert_array_equal(np.array(zarr_reader_folder_or_zipstore(red_fname)), videos[True])
    # Identity camera alignment: green content survives as well
    green = np.array(zarr_reader_folder_or_zipstore(green_fname))
    assert green.shape == videos[False].shape

    dat_folder = Path(cfg.project_dir) / 'dat'
    assert len(list(dat_folder.glob('*camera_alignment*'))) == 1
    assert p.alpha_is_ready


def test_zip_two_files_zips_both(tmp_path, fake_raw_data, warp_mat_spy):
    cfg = create_project(tmp_path, channels=(0, 1))
    cfg = run_preprocessing(cfg, zip_zarr=False)
    p = cfg.get_preprocessing_class()
    assert not p.get_path_to_preprocessed_data(red_not_green=True).endswith('.zip')
    zip_zarr_using_config(p)
    cfg = ModularProjectConfig(cfg.absolute_self_path)
    p = cfg.get_preprocessing_class()
    assert p.get_path_to_preprocessed_data(red_not_green=True).endswith('Ch0_preprocessed.zarr.zip')
    assert p.get_path_to_preprocessed_data(red_not_green=False).endswith('Ch1_preprocessed.zarr.zip')


def test_path_to_preprocessed_data_unset_is_none(tmp_path):
    parent = make_raw_folder(tmp_path, channels=(0,))
    cfg = ModularProjectConfig(str(build_project_structure_from_config(make_config(parent, tmp_path))))
    p = cfg.get_preprocessing_class()
    assert p.get_path_to_preprocessed_data(red_not_green=True) is None
    assert p.get_path_to_preprocessed_data(red_not_green=False) is None


@pytest.mark.parametrize('with_background', [True, False])
def test_step_0b_rejects_missing_channel_suffix_before_writing(tmp_path, fake_raw_data, with_background):
    """ProjectData loads with subtraction off, but step 0b must honor the default in the preprocessing config."""
    parent = make_raw_folder(tmp_path, channels=(0, 1))
    (parent / f'{DATASET_NAME}_Ch1').rename(parent / f'{DATASET_NAME}_GCaMP')
    if with_background:
        background = parent.parent / 'background' / 'background_Ch0'
        background.mkdir(parents=True)
        tifffile.imwrite(str(background / 'background.btf'), np.full((44, SZ, SZ), 100, dtype='uint16'))
    cfg = create_from_parent(parent, tmp_path, 'GCaMP')
    assert cfg.get_preprocessing_config().config['do_background_subtraction'] is True
    configs = [Path(cfg.absolute_self_path), Path(cfg.get_preprocessing_config_filename())]
    before = [path.read_bytes() for path in configs]

    with pytest.raises(BackgroundSubtractionError, match='GCaMP.*does not end in _Ch<i>'):
        preprocess_fluorescence_data(cfg, to_zip_zarr_using_7z=False)

    assert not list((Path(cfg.project_dir) / 'dat').glob('*.zarr*'))
    assert [path.read_bytes() for path in configs] == before


def test_step_0b_does_not_save_unreadable_single_channel_background(tmp_path, fake_raw_data):
    parent = make_raw_folder(tmp_path, channels=(0, 2))
    cfg = create_from_parent(parent, tmp_path, 'Ch2')
    background = parent.parent / 'background' / 'background_Ch2'
    background.mkdir(parents=True)
    (background / 'NDTiff.index').touch()  # Discovered, but unreadable
    config = Path(cfg.get_preprocessing_config_filename())
    before = config.read_bytes()

    with pytest.raises(BackgroundSubtractionError, match=str(background)):
        preprocess_fluorescence_data(cfg, to_zip_zarr_using_7z=False)

    assert config.read_bytes() == before
    assert not list((Path(cfg.project_dir) / 'dat').glob('*.zarr*'))


def test_single_channel_background_lookup(tmp_path):
    """Only the one channel's background is required, and it is stored under both keys"""
    # Layout: <day>/data/<dataset>/<channels>, and <day>/background/<background channel folders>
    day = tmp_path / 'day'
    day.mkdir()
    cfg_parent = make_raw_folder(day, channels=(1,))  # creates day/raw/<dataset>
    background = day / 'raw' / 'background'
    for c in (1,):
        sub = background / f'2026-01-01_background_Ch{c}'
        sub.mkdir(parents=True)
        # Two volumes of the default 22 planes
        tifffile.imwrite(str(sub / f'2026-01-01_background_Ch{c}bigtiff.btf'),
                         np.full((44, 8, 8), 100, dtype='uint16'))
    cfg = ModularProjectConfig(str(build_project_structure_from_config(make_config(cfg_parent, tmp_path))))
    assert cfg.is_single_channel

    p = PreprocessingSettings.load_from_yaml(cfg.get_preprocessing_config_filename())
    p.cfg_preprocessing = cfg.get_preprocessing_config()
    p.cfg_project = cfg
    assert p._single_channel_raw_index() == 1
    p.find_background_files_from_raw_data_path()
    expected = str(background / '2026-01-01_background_Ch1' / '2026-01-01_background_Ch1bigtiff.btf')
    assert p.background_fname_red == expected
    assert p.background_fname_green == expected
    on_disk = cfg.get_preprocessing_config().config
    assert on_disk['background_fname_red'] == expected
    assert on_disk['background_fname_green'] == expected


@pytest.mark.parametrize('prefix', ['2026-01-01_background_Ch', 'background-channel-'])
def test_single_channel_background_matches_complete_index(tmp_path, prefix, fake_raw_data):
    parent = make_raw_folder(tmp_path, channels=(0, 2))
    cfg = create_from_parent(parent, tmp_path, 'Ch2')
    background = parent.parent / 'background'
    ch20 = background / f'{prefix}20'
    ch20.mkdir(parents=True)
    tifffile.imwrite(str(ch20 / 'background.btf'), np.full((44, SZ, SZ), 100, dtype='uint16'))

    p = cfg.get_preprocessing_class()
    with pytest.warns(RuntimeWarning, match='no Ch2 background folder') as caught:
        p.prepare_background_subtraction()
    assert ch20.name in str(caught[0].message)
    assert not p.do_background_subtraction
    pre = cfg.get_preprocessing_config().config
    assert pre['background_fname_red'] is pre['background_fname_green'] is None

    ch2 = background / f'{prefix}2'
    ch2.mkdir()
    with pytest.warns(RuntimeWarning, match='no Ch2 background file'):
        p.find_background_files_from_raw_data_path()
    expected = ch2 / 'background.btf'
    tifffile.imwrite(str(expected), np.full((44, SZ, SZ), 100, dtype='uint16'))
    p.prepare_background_subtraction()
    assert p.do_background_subtraction
    assert p.background_fname_red == p.background_fname_green == str(expected)
    assert p.background_green is p.background_red


@pytest.mark.parametrize('separate_folders', [False, True])
def test_ambiguous_single_channel_background_lists_candidates(tmp_path, separate_folders):
    parent = make_raw_folder(tmp_path, channels=(1,))
    cfg = create_from_parent(parent, tmp_path)
    background = parent.parent / 'background'
    first = background / 'background_Ch1'
    second = background / 'background-channel-1' if separate_folders else first
    first.mkdir(parents=True)
    second.mkdir(exist_ok=True)
    (first / 'background_a.btf').touch()
    (second / 'background_b.btf').touch()
    with pytest.raises(BackgroundSubtractionError, match='Ch1') as e:
        cfg.get_preprocessing_class().prepare_background_subtraction()
    candidates = [first.name, second.name] if separate_folders else ['background_a.btf', 'background_b.btf']
    assert all(name in str(e.value) for name in candidates)


@pytest.mark.parametrize('channels', [(0,), (0, 1)])
def test_crop_zarr(tmp_path, fake_raw_data, warp_mat_spy, channels):
    cfg = create_project(tmp_path, channels=channels)
    cfg = run_preprocessing(cfg, zip_zarr=False)
    cfg.config['deprecated_dataset_params']['num_frames'] = 3
    cfg.update_self_on_disk()
    project_initialization.crop_zarr_using_config(cfg)

    cfg = ModularProjectConfig(cfg.absolute_self_path)
    p = cfg.get_preprocessing_class()
    red_fname = p.get_path_to_preprocessed_data(red_not_green=True)
    green_fname = p.get_path_to_preprocessed_data(red_not_green=False)
    assert '-num_frames3' in red_fname and '-num_frames3' in green_fname
    assert (red_fname == green_fname) == (len(channels) == 1)
    assert zarr_reader_folder_or_zipstore(red_fname).shape[0] == 3
    assert zarr_reader_folder_or_zipstore(green_fname).shape[0] == 3


def test_reuse_unzipped_video_preserves_per_volume_alignment(tmp_path, fake_raw_data, warp_mat_spy):
    import pickle
    cfg = run_preprocessing(create_project(tmp_path, channels=(0,)), zip_zarr=False)
    matrices_path, = (Path(cfg.project_dir) / 'dat').glob('*_preprocessed.pickle')
    matrices = {3: np.eye(2, 3)}
    with matrices_path.open('wb') as f:
        pickle.dump(matrices, f, protocol=2)
    saved = matrices_path.read_bytes()
    run_preprocessing(cfg, zip_zarr=False)
    assert matrices_path.read_bytes() == saved
    with matrices_path.open('rb') as f:
        restored = pickle.load(f)
    np.testing.assert_array_equal(restored[3], matrices[3])


def test_legacy_missing_bounding_box_path(tmp_path, fake_raw_data, warp_mat_spy):
    cfg = create_project(tmp_path, channels=(0,))
    prep = cfg.get_preprocessing_config()
    prep.config['bounding_boxes_fname'] = None
    prep.update_self_on_disk()
    cfg = run_preprocessing(cfg, zip_zarr=False)
    assert Path(cfg.get_preprocessing_config().resolve_relative_path_from_config('bounding_boxes_fname')).is_file()

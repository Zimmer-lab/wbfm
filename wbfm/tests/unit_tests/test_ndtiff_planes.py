"""Plane counts and acquisition timing through project creation, reload and preprocessing (#1208)."""
from pathlib import Path

import numpy as np
import pytest
from ndstorage import NDTiffDataset

from wbfm.pipeline import project_initialization as init
from wbfm.tests.unit_tests.test_single_channel_creation import DATASET_NAME, WORKTREE_DEFAULTS, make_config, make_raw_folder
from wbfm.utils.external.custom_errors import IncompleteConfigFileError, RawDataFormatError
from wbfm.utils.general.postures.centerline_classes import get_behavior_fluorescence_fps_conversion
from wbfm.utils.general.preprocessing.utils_preprocessing import preprocess_all_frames_using_config
from wbfm.utils.projects.physical_units import PhysicalUnitConversion
from wbfm.utils.projects.project_config_classes import ModularProjectConfig


@pytest.fixture(autouse=True)
def use_worktree_defaults(monkeypatch):
    monkeypatch.setattr(init, 'get_location_of_new_project_defaults', lambda: WORKTREE_DEFAULTS)


def write_channel(parent, z, channel=0, nt=3, metadata=None, last_depth=None, omit_axes=()):
    folder = parent / f'{DATASET_NAME}_Ch{channel}'
    # A different intensity per plane makes missing, reordered or repeated planes visible.
    data = np.broadcast_to(np.arange(nt * z, dtype=np.uint16).reshape(nt, z, 1, 1) + 100, (nt, z, 16, 16)).copy()
    with NDTiffDataset(dataset_path=str(folder), writable=True, summary_metadata={}) as dataset:
        for t, volume in enumerate(data):
            for i, image in enumerate(volume[:last_depth] if t == nt - 1 else volume):
                md = metadata(t, i) if metadata else {}
                axes = dict(position=0, time=t, channel=0, z=i)
                dataset.put_image({k: v for k, v in axes.items() if k not in omit_axes}, image, md)
        dataset.finish()
    return data


def create(tmp_path, parent, metadata, **units):
    (parent / 'config.yaml').write_text('exposure_time: 12\n' + metadata)
    config = make_config(parent, tmp_path)
    config['physical_units'].update(units)
    return ModularProjectConfig(str(init.build_project_structure_from_config(config)))


@pytest.mark.parametrize('z, saved, discarded, frames', [
    (22, False, 2, 24), (14, False, 2, 16), (14, False, 1, 15), (14, False, 0, 14),
    (14, True, 2, 14), (24, True, 2, 24),
])
def test_saved_depth_and_camera_timing(tmp_path, z, saved, discarded, frames):
    parent = make_raw_folder(tmp_path, channels=(1,))
    write_channel(parent, z, channel=1)
    cfg = create(tmp_path, parent, f'num_z_planes: {z}\nflyback_saved: {saved}\n'
                 f'num_flyback_planes_discarded: {discarded}\n')
    assert cfg.is_single_channel
    assert cfg.config['deprecated_dataset_params']['num_slices'] == z
    assert cfg.get_preprocessing_config().config['raw_number_of_planes'] == z
    assert cfg.get_preprocessing_config().config['starting_plane'] == 0
    assert cfg.get_raw_data_config().config['num_flyback_planes_discarded'] == discarded
    assert cfg.get_num_slices_robust() == z
    units = PhysicalUnitConversion.load_from_config(cfg)
    assert units.frames_per_volume == get_behavior_fluorescence_fps_conversion(cfg) == frames
    assert units.time_delta_volume == pytest.approx(frames * .012)
    assert units.frames_per_second == pytest.approx(1000 / 12)


@pytest.mark.parametrize('z, nt, start, rescale', [
    (14, 3, 0, None), (14, 3, 1, None), (14, 3, 2, 5), (1, 3, 0, None), (14, 1, 0, None),
])
def test_ndtiff_to_zarr(tmp_path, z, nt, start, rescale):
    parent = make_raw_folder(tmp_path, channels=(0,))
    data = write_channel(parent, z, nt=nt)
    cfg = create(tmp_path, parent, 'flyback_saved: false\nnum_flyback_planes_discarded: 1\n')
    prep = cfg.get_preprocessing_config()
    prep.config.update(do_rigid_alignment=False, do_background_subtraction=False, starting_plane=start,
                       rescale_to_target_z=rescale)
    prep.update_self_on_disk()
    output = preprocess_all_frames_using_config(cfg, which_channel='red', out_fname=str(tmp_path / 'out.zarr'))
    assert output.shape == (nt, rescale or z - start, 16, 16)
    if rescale is None:
        np.testing.assert_array_equal(output[:], data[:, start:])
    assert PhysicalUnitConversion.load_from_config(cfg).frames_per_volume == z + 1


@pytest.mark.parametrize('nt, z, omitted', [
    (1, 14, ('position', 'channel')),
    (1, 14, ('position', 'channel', 'time')),
    (1, 1, ('position', 'channel')),
    (1, 1, ('position', 'channel', 'z')),
    (3, 1, ('channel', 'z')),
    (3, 14, ('position', 'channel')),
])
def test_ndtiff_missing_singleton_axes(tmp_path, nt, z, omitted):
    parent = make_raw_folder(tmp_path, channels=(0,))
    data = write_channel(parent, z, nt=nt, omit_axes=omitted)
    cfg = create(tmp_path, parent, 'flyback_saved: true\n')
    video = cfg.get_preprocessing_class().open_raw_data_as_4d_dask()
    np.testing.assert_array_equal(video.compute(), data)


@pytest.mark.parametrize('start', [-1, 14, 0.5, True])
def test_invalid_crop_rejected_before_output(tmp_path, start):
    parent = make_raw_folder(tmp_path, channels=(0,))
    write_channel(parent, 14)
    cfg = create(tmp_path, parent, 'flyback_saved: true\n')
    cfg.get_preprocessing_class().starting_plane = start
    path = tmp_path / 'out.zarr'
    with pytest.raises(ValueError, match='starting_plane'):
        preprocess_all_frames_using_config(cfg, which_channel='red', out_fname=str(path))
    assert not path.exists()


def test_index_wins_over_stale_config_and_rate_override_survives(tmp_path, caplog):
    parent = make_raw_folder(tmp_path)
    for channel in (0, 1):
        write_channel(parent, 14, channel)
    cfg = create(tmp_path, parent, 'num_z_planes: 22\nflyback_saved: true\n',
                 volumes_per_second=3.0, exposure_time=20)
    assert 'num_z_planes=22' in caplog.text
    units = PhysicalUnitConversion.load_from_config(cfg)
    assert units.frames_per_volume == cfg.get_num_slices_robust() == 14
    assert units.volumes_per_second == 3.0
    assert units.exposure_time == 20
    # Reading the copied acquisition config still shows the original values.
    assert Path(cfg.get_local_raw_data_config_filename()).read_bytes() == (parent / 'config.yaml').read_bytes()


def test_inconsistent_channel_depths_rejected(tmp_path):
    parent = make_raw_folder(tmp_path)
    write_channel(parent, 14)
    write_channel(parent, 22, channel=1)
    with pytest.raises(RawDataFormatError, match='different numbers of z planes'):
        create(tmp_path, parent, 'flyback_saved: true\n')


def test_selected_channel_supplies_depth_and_timing(tmp_path, monkeypatch):
    parent = make_raw_folder(tmp_path)
    write_channel(parent, 22)
    write_channel(parent, 14, channel=1, metadata=lambda t, z: {
        'ImageNumber': t * 15 + z, 'ElapsedTime-ms': (t * 15 + z) * 12,
    })
    monkeypatch.chdir(parent)
    config = make_config(Path('..') / parent.name, tmp_path, single_channel_folder='Ch1')
    cfg = ModularProjectConfig(init.build_project_structure_from_config(config))
    assert cfg.config['red_fname'] == cfg.config['green_fname'] == str(parent / f'{DATASET_NAME}_Ch1')
    assert cfg.get_preprocessing_config().config['raw_number_of_planes'] == 14
    assert PhysicalUnitConversion.load_from_config(cfg).frames_per_volume == 15


def test_multiple_recordings_in_one_folder_are_ambiguous(tmp_path):
    parent = make_raw_folder(tmp_path, channels=(0,))
    other = parent / 'other_worm_Ch0'
    other.mkdir()
    (other / 'NDTiff.index').touch()
    with pytest.raises(RawDataFormatError, match='Multiple Ch0 recordings'):
        init.build_project_structure_from_config(make_config(parent, tmp_path))


def test_empty_index_uses_acquisition_config(tmp_path, caplog):
    parent = make_raw_folder(tmp_path, channels=(0,))
    cfg = create(tmp_path, parent, 'num_z_planes: 14\nflyback_saved: false\nnum_flyback_planes_discarded: 2\n')
    assert 'Using num_z_planes=14' in caplog.text
    assert cfg.get_preprocessing_config().config['raw_number_of_planes'] == 14
    assert PhysicalUnitConversion.load_from_config(cfg).frames_per_volume == 16


@pytest.mark.parametrize('saved, frames, raw', [
    # The Barlow test recording stores 23 planes despite reporting 22 saved and two discarded.
    (23, 24, 'num_z_planes: 22\nflyback_saved: false\nnum_flyback_planes_discarded: 2'),
    (14, 16, 'num_z_planes: 14'),
    (14, 14, 'flyback_saved: true'),
])
def test_camera_metadata_fills_missing_or_stale_flyback_count(tmp_path, saved, frames, raw):
    parent = make_raw_folder(tmp_path, channels=(0,))
    write_channel(parent, saved, metadata=lambda t, z: {
        'ImageNumber': t * frames + z + 1, 'ElapsedTime-ms': (t * frames + z) * 12,
    })
    cfg = create(tmp_path, parent, raw)
    assert cfg.get_num_slices_robust() == saved
    assert cfg.config['physical_units']['num_flyback_planes_discarded'] == frames - saved
    assert PhysicalUnitConversion.load_from_config(cfg).frames_per_volume == frames


def test_short_green_recording_with_incomplete_final_volume(tmp_path, caplog):
    """The recording from #1211 has 20 full volumes, followed by only 4 planes."""
    parent = make_raw_folder(tmp_path, channels=(0,))
    write_channel(parent, 14, nt=21, last_depth=4, metadata=lambda t, z: {
        'ImageNumber': t * 15 + z, 'ElapsedTime-ms': (t * 15 + z) * 20,
    })
    (parent / 'config.yaml').write_text('exposure_time: 20\n')
    cfg = ModularProjectConfig(init.build_project_structure_from_config(make_config(parent, tmp_path)))
    assert 'only 4 of 14 planes' in caplog.text
    assert cfg.is_single_channel
    assert cfg.get_num_slices_robust() == 14
    assert cfg.get_preprocessing_config().config['starting_plane'] == 0
    assert PhysicalUnitConversion.load_from_config(cfg).time_delta_volume == pytest.approx(.3)


def test_inconsistent_channel_timing_rejected(tmp_path):
    parent = make_raw_folder(tmp_path)
    for channel, frames in enumerate((15, 16)):
        write_channel(parent, 14, channel, metadata=lambda t, z: {
            'ImageNumber': t * frames + z, 'ElapsedTime-ms': (t * frames + z) * 12,
        })
    with pytest.raises(RawDataFormatError, match='different camera frames'):
        create(tmp_path, parent, 'flyback_saved: false\nnum_flyback_planes_discarded: 2')


def test_renumbered_saved_images_are_not_camera_frames(tmp_path, caplog):
    parent = make_raw_folder(tmp_path, channels=(0,))
    write_channel(parent, 14, metadata=lambda t, z: {
        'ImageNumber': t * 14 + z, 'ElapsedTime-ms': (t * 16 + z) * 12,
    })
    cfg = create(tmp_path, parent, 'flyback_saved: false\nnum_flyback_planes_discarded: 2')
    assert 'Check exposure_time' in caplog.text
    assert PhysicalUnitConversion.load_from_config(cfg).frames_per_volume == 16


@pytest.mark.parametrize('metadata, key', [
    ('flyback_saved: true', 'num_z_planes'),
    ('num_z_planes: 14\nflyback_saved: false', 'num_flyback_planes_discarded'),
    ('num_z_planes: 14\nnum_flyback_planes_discarded: -1', 'num_flyback_planes_discarded'),
    ('num_z_planes: 14\nflyback_saved: "False"', 'flyback_saved'),
])
def test_unusable_metadata_never_falls_back_to_22(tmp_path, metadata, key):
    parent = make_raw_folder(tmp_path, channels=(0,))
    with pytest.raises(IncompleteConfigFileError, match=key):
        create(tmp_path, parent, metadata)
    assert not list((tmp_path / 'projects').glob('*/project_config.yaml'))
    assert list((tmp_path / 'projects').glob('*/project_config.incomplete.yaml'))


def test_immobilized_dry_run_without_behavior_metadata(tmp_path, monkeypatch):
    """The quick start should work with a fluorescence-only acquisition config."""
    import shutil
    snakemake = pytest.importorskip('snakemake')
    parent = make_raw_folder(tmp_path, channels=(0,))
    write_channel(parent, 14)
    cfg = create(tmp_path, parent, 'flyback_saved: false\nnum_flyback_planes_discarded: 2\n')
    package = Path(WORKTREE_DEFAULTS).parent
    project = Path(cfg.project_dir)
    shutil.copy(package / 'alternative_project_defaults/immobilized_reference/segment_config.yaml',
                project / '1-segmentation')
    from wbfm.pipeline.seed_traces import seed_trace_options
    assert seed_trace_options(cfg.get_traces_config(), cfg.get_segmentation_config().config)['enabled']
    monkeypatch.setenv('WBFM_CONFIG_PATH', str(package / 'utils/projects/wbfm_config.yaml'))
    monkeypatch.chdir(project / 'snakemake')
    assert snakemake.snakemake('pipeline.smk', targets=['traces'], cores=1, dryrun=True)

    # The same acquisition lacks the side needed to sign curvature, even with a finished spline.
    behavior = Path(cfg.get_behavior_config().absolute_subfolder)
    (behavior / 'skeleton_spline_K__equi_dist_segment_2D_smoothed.csv').touch()
    messages = []
    assert not snakemake.snakemake('pipeline.smk', targets=['invert_curvature_sign'], cores=1, dryrun=True,
                                   log_handler=[messages.append])
    assert any('NOTFOUND_ventral_in_raw_data_config' in m['msg'] for m in messages if m['level'] == 'error')


def test_existing_num_slices_override_and_archived_acquisition(tmp_path, monkeypatch):
    parent = make_raw_folder(tmp_path, channels=(0,))
    write_channel(parent, 14)
    config = make_config(parent, tmp_path)
    config['dataset_params']['num_slices'] = 22
    (parent / 'config.yaml').write_text('exposure_time: 8\nflyback_saved: true\n')
    cfg = ModularProjectConfig(str(init.build_project_structure_from_config(config)))
    assert cfg.get_num_slices_robust() == 14
    monkeypatch.setattr(cfg, 'get_raw_data_config', lambda: pytest.fail('Reopened the raw acquisition config'))
    assert PhysicalUnitConversion.load_from_config(cfg).time_delta_volume == pytest.approx(.112)


@pytest.mark.parametrize('metadata, slices, expected', [
    ('num_z_planes: 24\nflyback_saved: true', 22, 24),
    ('flyback_saved: true', 22, 24),
    ('num_z_planes: 14\nflyback_saved: false\nnum_flyback_planes_discarded: 1', 14, 15),
])
def test_legacy_config_without_project_flyback_count(tmp_path, metadata, slices, expected):
    parent = make_raw_folder(tmp_path, channels=(0,))
    if 'num_z_planes' not in metadata:
        write_channel(parent, 24)
    cfg = create(tmp_path, parent, metadata)
    del cfg.config['physical_units']['num_flyback_planes_discarded']
    cfg.config['deprecated_dataset_params']['num_slices'] = slices
    cfg.update_self_on_disk()
    cfg = ModularProjectConfig(cfg.absolute_self_path)
    units = PhysicalUnitConversion.load_from_config(cfg)
    assert units.frames_per_volume == get_behavior_fluorescence_fps_conversion(cfg) == expected
    assert units.time_delta_volume == pytest.approx(.012 * expected)


def test_does_not_change_borrowed_preprocessing_config(tmp_path):
    parent = make_raw_folder(tmp_path, channels=(0,))
    config = make_config(parent, tmp_path)
    borrowed = tmp_path / 'other' / 'dat' / 'preprocessing_config.yaml'
    borrowed.parent.mkdir(parents=True)
    borrowed.write_text('raw_number_of_planes: 14\n')
    config['subfolder_configs']['preprocessing'] = str(borrowed)
    with pytest.raises(ValueError, match="another project's preprocessing config"):
        init.build_project_structure_from_config(config)
    assert borrowed.read_text() == 'raw_number_of_planes: 14\n'

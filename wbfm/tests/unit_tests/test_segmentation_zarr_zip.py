"""
Raw segmentation masks are written as a zarr folder during segmentation, then zipped (masks.zarr.zip)

These tests use small synthetic arrays, and do not need a project on disk
"""
import os
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import zarr
from ruamel.yaml import YAML

from wbfm.utils.external.utils_zarr import zip_raw_data_zarr, unzip_zarr, zarr_reader_folder_or_zipstore, \
    get_unzipped_zarr_path, get_zipped_zarr_path
from wbfm.utils.projects.project_config_classes import SubfolderConfigFile
from wbfm.utils.segmentation.util.utils_pipeline import _prepare_unzipped_mask_folder, \
    zip_mask_folder_and_update_config, _create_or_continue_zarr


def _make_masks_folder(fname, num_frames=3):
    masks = _create_or_continue_zarr(str(fname), num_frames=num_frames, num_slices=2, x_sz=5, y_sz=6, mode='w-')
    expected = np.zeros(masks.shape, dtype=np.uint16)
    for t in range(num_frames):
        expected[t, :, t, :] = t + 1
        masks[t, ...] = expected[t]
    return expected


def _make_segment_cfg(project_dir: Path, output_masks='1-segmentation/masks.zarr') -> SubfolderConfigFile:
    seg_dir = project_dir / '1-segmentation'
    seg_dir.mkdir(parents=True, exist_ok=True)
    (project_dir / 'log').mkdir(exist_ok=True)
    cfg_fname = seg_dir / 'segment_config.yaml'
    config = {'output_masks': output_masks, 'output_metadata': '1-segmentation/metadata.pickle'}
    with open(cfg_fname, 'w') as f:
        YAML().dump(config, f)
    return SubfolderConfigFile(_self_path=str(cfg_fname), _config=config, project_dir=str(project_dir),
                               subfolder='1-segmentation')


def _load_yaml(fname):
    with open(fname) as f:
        return YAML().load(f)


def test_zarr_path_helpers():
    assert get_unzipped_zarr_path('a/masks.zarr.zip') == 'a/masks.zarr'
    assert get_unzipped_zarr_path('a/masks.zarr') == 'a/masks.zarr'
    assert get_unzipped_zarr_path(Path('a/masks.zarr.zip')) == 'a/masks.zarr'
    assert get_zipped_zarr_path('a/masks.zarr') == 'a/masks.zarr.zip'
    assert get_zipped_zarr_path('a/masks.zarr.zip') == 'a/masks.zarr.zip'
    # A trailing slash must not put the zip inside the folder
    assert get_zipped_zarr_path('a/masks.zarr/') == 'a/masks.zarr.zip'
    assert get_unzipped_zarr_path('a/masks.zarr/') == 'a/masks.zarr'


def test_zip_roundtrip_is_readonly(tmp_path):
    folder = tmp_path / 'masks.zarr'
    expected = _make_masks_folder(folder)

    out = zip_raw_data_zarr(str(folder))
    assert str(out) == str(tmp_path / 'masks.zarr.zip')
    assert not folder.exists()
    assert not (tmp_path / 'masks.zarr.zip.partial').exists()

    # Both str and Path should work
    for fname in [str(out), Path(out)]:
        dat = zarr_reader_folder_or_zipstore(fname)
        np.testing.assert_array_equal(dat[:], expected)
        assert dat.chunks == (1, 2, 5, 6)
        with pytest.raises(zarr.errors.ReadOnlyError):
            dat[0, ...] = 0
    # Still unchanged
    np.testing.assert_array_equal(zarr_reader_folder_or_zipstore(out)[:], expected)


def test_folder_reader_is_readonly(tmp_path):
    folder = tmp_path / 'masks.zarr'
    _make_masks_folder(folder)
    dat = zarr_reader_folder_or_zipstore(folder)
    with pytest.raises(zarr.errors.ReadOnlyError):
        dat[0, ...] = 0


def test_failed_zip_leaves_no_partial_file(tmp_path, monkeypatch):
    folder = tmp_path / 'masks.zarr'
    _make_masks_folder(folder)

    def _fail(*args, **kwargs):
        raise RuntimeError("Simulated crash while zipping")
    monkeypatch.setattr(zarr, 'copy_store', _fail)

    with pytest.raises(RuntimeError):
        zip_raw_data_zarr(str(folder))
    assert list(tmp_path.iterdir()) == [folder]


def test_unzip_roundtrip(tmp_path):
    folder = tmp_path / 'masks.zarr'
    expected = _make_masks_folder(folder)
    zip_fname = zip_raw_data_zarr(str(folder))

    out = unzip_zarr(str(zip_fname))
    assert out == str(folder)
    assert zip_fname.exists()
    writable = zarr.open(out, mode='r+')
    np.testing.assert_array_equal(writable[:], expected)
    writable[0, ...] = 7

    with pytest.raises(AssertionError):
        unzip_zarr(str(zip_fname))
    nested = tmp_path / 'new' / 'subdir' / 'labels.zarr'
    assert unzip_zarr(zip_fname, nested) == str(nested)
    np.testing.assert_array_equal(zarr.open_array(str(nested), mode='r')[:], expected)


def test_staging_preserves_custom_partial_siblings(tmp_path):
    folder = tmp_path / 'custom.zarr'
    expected = _make_masks_folder(folder)
    partial_zip = tmp_path / 'custom.zarr.zip.partial'
    partial_zip.write_bytes(b'other output')
    partial_folder = tmp_path / 'custom.zarr.partial'
    partial_folder.mkdir()
    annotation = partial_folder / 'notes'
    annotation.write_text('keep')
    archive = zip_raw_data_zarr(folder)
    unzip_zarr(archive, folder)
    np.testing.assert_array_equal(zarr.open_array(str(folder), mode='r')[:], expected)
    assert partial_zip.read_bytes() == b'other output'
    assert annotation.read_text() == 'keep'


def test_segmentation_writes_folder_then_zip(tmp_path):
    segment_cfg = _make_segment_cfg(tmp_path)

    mask_dir = _prepare_unzipped_mask_folder(segment_cfg, segment_cfg.config['output_masks'], None)
    assert mask_dir == str((tmp_path / '1-segmentation' / 'masks.zarr').resolve())
    assert segment_cfg.config['output_masks'] == '1-segmentation/masks.zarr'
    expected = _make_masks_folder(mask_dir)

    mask_zip = zip_mask_folder_and_update_config(segment_cfg, mask_dir)
    assert mask_zip == mask_dir + '.zip'
    assert not os.path.exists(mask_dir)
    # Config is updated both in memory and on disk, as a relative path
    assert segment_cfg.config['output_masks'] == '1-segmentation/masks.zarr.zip'
    assert _load_yaml(segment_cfg.absolute_self_path)['output_masks'] == '1-segmentation/masks.zarr.zip'

    dat = zarr_reader_folder_or_zipstore(segment_cfg.resolve_relative_path_from_config('output_masks'))
    np.testing.assert_array_equal(dat[:], expected)


def test_segmentation_refuses_to_overwrite_finished_zip(tmp_path):
    segment_cfg = _make_segment_cfg(tmp_path)
    mask_dir = _prepare_unzipped_mask_folder(segment_cfg, segment_cfg.config['output_masks'], None)
    _make_masks_folder(mask_dir)
    zip_mask_folder_and_update_config(segment_cfg, mask_dir)

    # Config now points to the zip; either form of the path should be refused
    for fname in ['1-segmentation/masks.zarr.zip', '1-segmentation/masks.zarr']:
        with pytest.raises(FileExistsError):
            _prepare_unzipped_mask_folder(segment_cfg, fname, None)


def test_continue_segmentation_from_zip(tmp_path):
    segment_cfg = _make_segment_cfg(tmp_path)
    mask_dir = _prepare_unzipped_mask_folder(segment_cfg, segment_cfg.config['output_masks'], None)
    expected = _make_masks_folder(mask_dir)
    zip_mask_folder_and_update_config(segment_cfg, mask_dir)

    # Continuing unzips, and points the config back at the folder (which becomes the only copy)
    new_dir = _prepare_unzipped_mask_folder(segment_cfg, segment_cfg.config['output_masks'], 1)
    assert new_dir == mask_dir
    assert os.path.isdir(new_dir)
    assert not os.path.exists(new_dir + '.zip')
    assert segment_cfg.config['output_masks'] == '1-segmentation/masks.zarr'

    masks = _create_or_continue_zarr(new_dir, num_frames=3, num_slices=2, x_sz=5, y_sz=6, mode='r+')
    masks[2, ...] = 9
    expected[2, ...] = 9

    zip_mask_folder_and_update_config(segment_cfg, new_dir)
    assert not os.path.exists(new_dir)
    dat = zarr_reader_folder_or_zipstore(new_dir + '.zip')
    np.testing.assert_array_equal(dat[:], expected)


def test_continue_segmentation_from_crashed_folder(tmp_path):
    segment_cfg = _make_segment_cfg(tmp_path)
    mask_dir = _prepare_unzipped_mask_folder(segment_cfg, segment_cfg.config['output_masks'], None)
    _make_masks_folder(mask_dir)
    # No zip exists, so the existing folder is used directly
    assert _prepare_unzipped_mask_folder(segment_cfg, segment_cfg.config['output_masks'], 1) == mask_dir
    assert not os.path.exists(mask_dir + '.zip')


def test_config_points_at_zip_before_folder_is_deleted(tmp_path, monkeypatch):
    """If the job dies while deleting the folder, the config on disk must already point at the (complete) zip"""
    import wbfm.utils.segmentation.util.utils_pipeline as utils_pipeline
    segment_cfg = _make_segment_cfg(tmp_path)
    mask_dir = _prepare_unzipped_mask_folder(segment_cfg, segment_cfg.config['output_masks'], None)
    segment_cfg.update_self_on_disk()
    expected = _make_masks_folder(mask_dir)

    def _crash(*args, **kwargs):
        raise RuntimeError("Simulated crash while deleting the folder")
    monkeypatch.setattr(utils_pipeline, 'shutil', Mock(rmtree=_crash))
    with pytest.raises(RuntimeError):
        zip_mask_folder_and_update_config(segment_cfg, mask_dir)

    on_disk = _load_yaml(segment_cfg.absolute_self_path)['output_masks']
    assert on_disk == '1-segmentation/masks.zarr.zip'
    dat = zarr_reader_folder_or_zipstore(segment_cfg.resolve_relative_path(on_disk))
    np.testing.assert_array_equal(dat[:], expected)
    dat.store.close()
    monkeypatch.undo()
    os.remove(os.path.join(mask_dir, '.zarray'))  # rmtree had already removed part of the store.
    resumed = _prepare_unzipped_mask_folder(segment_cfg, on_disk, 1)
    np.testing.assert_array_equal(zarr.open_array(resumed, mode='r')[:], expected)
    assert _load_yaml(segment_cfg.absolute_self_path)['output_masks'] == '1-segmentation/masks.zarr'
    assert not os.path.exists(mask_dir + '.zip')


def test_outdated_project_snakefile_is_refused(tmp_path):
    segment_cfg = _make_segment_cfg(tmp_path)
    smk_dir = tmp_path / 'snakemake'
    smk_dir.mkdir()
    snakefile = smk_dir / 'pipeline.smk'

    snakefile.write_text('masks=directory(os.path.join(project_dir, "1-segmentation/masks.zarr"))\n')
    with pytest.raises(RuntimeError, match='outdated'):
        _prepare_unzipped_mask_folder(segment_cfg, segment_cfg.config['output_masks'], None)

    # The current template is accepted
    template = Path(__file__).parents[2] / 'new_project_defaults' / 'snakemake' / 'pipeline.smk'
    snakefile.write_text(template.read_text())
    _prepare_unzipped_mask_folder(segment_cfg, segment_cfg.config['output_masks'], None)


def test_continue_segmentation_prefers_zip_over_leftover_folder(tmp_path):
    """A folder next to the zip may be partially deleted (crash during cleanup), so the zip must be used"""
    segment_cfg = _make_segment_cfg(tmp_path)
    mask_dir = _prepare_unzipped_mask_folder(segment_cfg, segment_cfg.config['output_masks'], None)
    expected = _make_masks_folder(mask_dir)
    mask_zip = zip_raw_data_zarr(mask_dir, delete_original=False)
    # Simulate a partially deleted folder
    damaged = zarr.open(mask_dir, mode='r+')
    damaged[1, ...] = 0
    del damaged.store['0.0.0.0']
    assert '0.0.0.0' not in damaged.store

    new_dir = _prepare_unzipped_mask_folder(segment_cfg, str(mask_zip), 2)
    assert new_dir == mask_dir
    assert not os.path.exists(mask_zip)
    np.testing.assert_array_equal(zarr.open(new_dir, mode='r')[:], expected)
    # Config on disk points at the folder, which is now the only copy
    assert _load_yaml(segment_cfg.absolute_self_path)['output_masks'] == '1-segmentation/masks.zarr'


def test_continue_segmentation_preserves_unrelated_sibling(tmp_path):
    seg = _make_segment_cfg(tmp_path, '1-segmentation/manual.zip')
    folder = tmp_path / '1-segmentation/manual'
    _make_masks_folder(folder)
    archive = zip_raw_data_zarr(folder)
    folder.mkdir()
    backup = folder / 'annotations'
    backup.write_text('keep')
    with pytest.raises(ValueError, match='mask store'):
        _prepare_unzipped_mask_folder(seg, str(archive), 1)
    assert backup.read_text() == 'keep'
    assert archive.is_file()


def test_continue_from_zip_preserves_unconfigured_integer_store(tmp_path):
    seg = _make_segment_cfg(tmp_path, '1-segmentation/custom.zip')
    folder = tmp_path / '1-segmentation/custom'
    _make_masks_folder(folder)
    archive = zip_raw_data_zarr(folder)
    other_data = _make_masks_folder(folder, num_frames=1)
    with pytest.raises(ValueError, match='configured mask store'):
        _prepare_unzipped_mask_folder(seg, str(archive), 0)
    np.testing.assert_array_equal(zarr.open_array(str(folder), mode='r')[:], other_data)
    assert archive.is_file()


def test_publishing_masks_preserves_unrelated_zip(tmp_path):
    from zipfile import ZipFile
    seg = _make_segment_cfg(tmp_path)
    folder = Path(seg.resolve_relative_path_from_config('output_masks'))
    _make_masks_folder(folder)
    archive = Path(get_zipped_zarr_path(folder))
    with ZipFile(archive, 'w') as backup:
        backup.writestr('annotations', 'keep')
    with pytest.raises(ValueError, match='mask store'):
        zip_mask_folder_and_update_config(seg, str(folder))
    with ZipFile(archive) as backup:
        assert backup.read('annotations') == b'keep'
    assert folder.is_dir()


def test_postprocessed_masks_do_not_reuse_segmentation_folder_name(tmp_path):
    from wbfm.utils.segmentation.util.utils_postprocessing import _get_new_masks_folder_name
    folder = tmp_path / 'masks.zarr'
    _make_masks_folder(folder)
    # Old-style unzipped masks: same naming as before
    assert _get_new_masks_folder_name(str(folder)) == str(tmp_path / 'masks-1.zarr')

    # Zipped masks: never masks.zarr, which is reserved for the segmentation step itself
    zip_fname = str(zip_raw_data_zarr(str(folder)))
    assert _get_new_masks_folder_name(zip_fname) == str(tmp_path / 'masks-1.zarr')
    _make_masks_folder(tmp_path / 'masks-1.zarr')
    new_name = _get_new_masks_folder_name(zip_fname)
    assert new_name not in (str(folder), str(tmp_path / 'masks-1.zarr'))
    assert not os.path.exists(new_name)


def test_postprocessing_reserves_archived_suffixes(tmp_path):
    from wbfm.utils.segmentation.util.utils_postprocessing import _get_new_masks_folder_name

    for name in ('masks.zarr', 'masks-1.zarr'):
        _make_masks_folder(tmp_path / name)
        zip_raw_data_zarr(tmp_path / name)
    _make_masks_folder(tmp_path / 'masks-2.zarr')

    for name in ('masks.zarr.zip', 'masks-1.zarr.zip'):
        assert _get_new_masks_folder_name(tmp_path / name) == str(tmp_path / 'masks-3.zarr')


def test_zip_with_missing_keys_keeps_original(tmp_path, monkeypatch):
    """If the zip does not contain everything, the original folder must not be deleted"""
    folder = tmp_path / 'masks.zarr'
    _make_masks_folder(folder)
    real_copy_store = zarr.copy_store
    # Simulate an incomplete copy: one chunk is not written to the zip
    monkeypatch.setattr(zarr, 'copy_store',
                        lambda source, dest, **kwargs: real_copy_store(source, dest, excludes=[r'^0\.0\.0\.0$']))

    with pytest.raises(IOError, match='missing'):
        zip_raw_data_zarr(str(folder))
    assert folder.is_dir()
    assert not (tmp_path / 'masks.zarr.zip').exists()
    assert not (tmp_path / 'masks.zarr.zip.partial').exists()


def test_migration_script_finds_projects_two_levels_down(tmp_path):
    from wbfm.utils.projects.utils_project import iter_project_configs

    def _project(*parts):
        folder = tmp_path.joinpath(*parts)
        folder.mkdir(parents=True)
        (folder / 'project_config.yaml').write_text('')
        return folder / 'project_config.yaml'

    top = _project('proj_top')
    in_group = _project('group', 'proj_in_group')
    _project('group', 'subgroup', 'proj_too_deep')
    _project('.hidden', 'proj_hidden')
    _project('group', 'something.zarr', 'proj_in_zarr')
    # Projects inside projects are not searched
    _project('proj_top', 'nested', 'proj_nested')
    # The same project twice via a symlink
    (tmp_path / 'link_to_group').symlink_to(tmp_path / 'group')

    found = list(iter_project_configs(tmp_path, max_depth=2))
    assert sorted(found) == sorted([in_group.resolve(), top.resolve()])
    assert len(found) == 2

    found_deeper = list(iter_project_configs(tmp_path, max_depth=3))
    assert tmp_path / 'group' / 'subgroup' / 'proj_too_deep' / 'project_config.yaml' in found_deeper
    assert list(iter_project_configs(tmp_path, max_depth=1)) == [top.resolve()]
    # A single project, as a folder or its config file
    assert list(iter_project_configs(top.parent)) == [top.resolve()]
    assert list(iter_project_configs(top)) == [top.resolve()]


def test_failed_config_update_restores_config_on_disk(tmp_path, monkeypatch):
    """E.g. disk full while writing the yaml: the file is truncated, and must be restored to point to the folder"""
    import wbfm.utils.segmentation.util.utils_pipeline as utils_pipeline
    segment_cfg = _make_segment_cfg(tmp_path)
    mask_dir = _prepare_unzipped_mask_folder(segment_cfg, segment_cfg.config['output_masks'], None)
    expected = _make_masks_folder(mask_dir)

    real_update = SubfolderConfigFile.update_self_on_disk
    calls = []

    def _truncate_then_fail(self, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            open(self.absolute_self_path, 'w').close()
            raise OSError(28, "No space left on device")
        return real_update(self, **kwargs)
    monkeypatch.setattr(SubfolderConfigFile, 'update_self_on_disk', _truncate_then_fail)

    with pytest.raises(OSError):
        utils_pipeline.zip_mask_folder_and_update_config(segment_cfg, mask_dir)
    assert os.path.isdir(mask_dir)
    assert not os.path.exists(mask_dir + '.zip')
    on_disk = _load_yaml(segment_cfg.absolute_self_path)
    assert on_disk['output_masks'] == '1-segmentation/masks.zarr'
    assert on_disk['output_metadata'] == '1-segmentation/metadata.pickle'
    np.testing.assert_array_equal(zarr_reader_folder_or_zipstore(mask_dir)[:], expected)


def test_update_output_masks_in_config_points_to_existing_zip(tmp_path):
    from wbfm.utils.segmentation.util.utils_pipeline import update_output_masks_in_config
    segment_cfg = _make_segment_cfg(tmp_path)
    mask_dir = _prepare_unzipped_mask_folder(segment_cfg, segment_cfg.config['output_masks'], None)
    _make_masks_folder(mask_dir)
    mask_zip = zip_raw_data_zarr(mask_dir)

    update_output_masks_in_config(segment_cfg, str(mask_zip))
    assert _load_yaml(segment_cfg.absolute_self_path)['output_masks'] == '1-segmentation/masks.zarr.zip'


def test_folder_is_kept_if_config_is_not_updated_on_disk(tmp_path, monkeypatch):
    """Some config save failures are silent (e.g. read-only config of a remote project): the folder must survive"""
    segment_cfg = _make_segment_cfg(tmp_path)
    mask_dir = _prepare_unzipped_mask_folder(segment_cfg, segment_cfg.config['output_masks'], None)
    expected = _make_masks_folder(mask_dir)
    monkeypatch.setattr(SubfolderConfigFile, 'update_self_on_disk', lambda self, **kwargs: None)

    with pytest.raises(IOError, match='not updated'):
        zip_mask_folder_and_update_config(segment_cfg, mask_dir)
    assert os.path.isdir(mask_dir)
    assert not os.path.exists(mask_dir + '.zip')
    assert segment_cfg.config['output_masks'] == '1-segmentation/masks.zarr'
    np.testing.assert_array_equal(zarr_reader_folder_or_zipstore(mask_dir)[:], expected)


def test_failed_config_update_keeps_zip_if_config_may_point_to_it(tmp_path, monkeypatch):
    """If the config on disk can't be confirmed to point to the folder, neither copy may be deleted"""
    import wbfm.utils.segmentation.util.utils_pipeline as utils_pipeline
    segment_cfg = _make_segment_cfg(tmp_path)
    mask_dir = _prepare_unzipped_mask_folder(segment_cfg, segment_cfg.config['output_masks'], None)
    _make_masks_folder(mask_dir)

    def _save_zip_path_then_fail(self, **kwargs):
        # The new value is saved, but e.g. the check fails, and so does the restore
        with open(self.absolute_self_path, 'w') as f:
            YAML().dump({'output_masks': '1-segmentation/masks.zarr.zip'}, f)
        raise OSError("failed")
    monkeypatch.setattr(SubfolderConfigFile, 'update_self_on_disk', _save_zip_path_then_fail)

    with pytest.raises(OSError):
        utils_pipeline.zip_mask_folder_and_update_config(segment_cfg, mask_dir)
    assert os.path.isdir(mask_dir)
    assert os.path.isfile(mask_dir + '.zip')


def test_edit_config_refuses_partial_edit_of_empty_file(tmp_path):
    from wbfm.utils.external.utils_yaml import edit_config
    fname = tmp_path / 'config.yaml'
    fname.write_text('')
    with pytest.raises(ValueError, match='empty'):
        edit_config(fname, {'a': 1})
    edit_config(fname, {'a': 1, 'b': 2}, allow_empty_file=True)
    assert dict(_load_yaml(fname)) == {'a': 1, 'b': 2}


def test_project_search_refuses_bad_target(tmp_path):
    from wbfm.utils.projects.utils_project import iter_project_configs
    with pytest.raises(FileNotFoundError):
        list(iter_project_configs(tmp_path / 'does_not_exist'))
    (tmp_path / 'other.yaml').write_text('a: 1\n')
    with pytest.raises(ValueError):
        list(iter_project_configs(tmp_path / 'other.yaml'))


class _FakeSnakemakeWorkflow:
    """Like snakemake.workflow.Workflow (7.32), which runs the top level of the snakefile within include()"""
    def __init__(self, snakefile: Path, config: dict, mode: int):
        self.main_snakefile = str(snakefile)
        self.basedir = str(snakefile.parent)
        self.config = config
        self.mode = mode

    def include(self, parse_snakefile):
        return parse_snakefile()


@pytest.fixture
def fake_running_snakemake(monkeypatch):
    """Pretends that snakemake runs <project>/snakemake/<snakefile_name>; use .include(func) to pretend to parse it"""
    import sys
    import types

    def _start(project_dir: Path, snakefile_text: str, config: dict = None, mode: int = 0,
               snakefile_name: str = 'pipeline.smk') -> _FakeSnakemakeWorkflow:
        smk_dir = project_dir / 'snakemake'
        smk_dir.mkdir(parents=True, exist_ok=True)
        snakefile = smk_dir / snakefile_name
        snakefile.write_text(snakefile_text)
        module = types.ModuleType('snakemake.workflow')
        module.workflow = _FakeSnakemakeWorkflow(snakefile, config if config is not None else {}, mode)
        monkeypatch.setitem(sys.modules, 'snakemake.workflow', module)
        return module.workflow
    return _start


OLD_SNAKEFILE = 'masks=directory(os.path.join(project_dir, "1-segmentation/masks.zarr"))\n'


def _make_project(project_dir: Path, segmentation: str) -> Path:
    """segmentation: 'zipped', 'folder', 'unfinished' (folder without metadata) or 'none'"""
    seg_dir = project_dir / '1-segmentation'
    seg_dir.mkdir(parents=True)
    (project_dir / 'project_config.yaml').write_text('project_dir: .\n')
    if segmentation == 'zipped':
        (seg_dir / 'masks.zarr.zip').write_text('')
    if segmentation in ('folder', 'unfinished'):
        (seg_dir / 'masks.zarr').mkdir()
    if segmentation in ('zipped', 'folder'):
        (seg_dir / 'metadata.pickle').write_text('')
    return project_dir


def test_outdated_snakefile_crashes_snakemake(tmp_path, fake_running_snakemake):
    from wbfm.utils.projects.utils_snakemake_compatibility import OutdatedSnakefileError
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    # Including a finished segmentation in the old folder: snakemake re-runs segmentation e.g. if project_config.yaml
    # was changed, which would delete it
    for segmentation, error in [('zipped', 'zipped'), ('none', 'did not run'), ('unfinished', 'unfinished'),
                                ('folder', 'could be deleted')]:
        project_dir = _make_project(tmp_path / segmentation, segmentation)
        workflow = fake_running_snakemake(project_dir, OLD_SNAKEFILE)
        with pytest.raises(OutdatedSnakefileError, match=error):
            workflow.include(lambda: ModularProjectConfig(str(project_dir)))


def test_snakefile_check_after_snakemake_finished_within_python(tmp_path, fake_running_snakemake):
    """snakemake keeps its last workflow after returning (if run within python, e.g. via its API)"""
    from wbfm.utils.projects.utils_snakemake_compatibility import OutdatedSnakefileError
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    project_dir = _make_project(tmp_path, 'zipped')

    # E.g. parsing failed before creating the project config: loading the project afterwards must still work
    fake_running_snakemake(project_dir, OLD_SNAKEFILE)
    ModularProjectConfig(str(project_dir))
    # A later snakemake run is checked again
    workflow = fake_running_snakemake(project_dir, OLD_SNAKEFILE)
    with pytest.raises(OutdatedSnakefileError):
        workflow.include(lambda: ModularProjectConfig(str(project_dir)))
    ModularProjectConfig(str(project_dir))


def test_snakefile_check_only_in_main_snakemake_process(tmp_path, fake_running_snakemake):
    """Jobs run snakemake again (mode 1 or 2), after the main process may have removed their outputs"""
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    project_dir = _make_project(tmp_path, 'zipped')
    for mode in [1, 2]:
        workflow = fake_running_snakemake(project_dir, OLD_SNAKEFILE, mode=mode)
        workflow.include(lambda: ModularProjectConfig(str(project_dir)))


def test_current_snakefiles_are_compatible(tmp_path, fake_running_snakemake):
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    templates = [Path(__file__).parents[2] / 'new_project_defaults' / 'snakemake' / 'pipeline.smk'] + \
        sorted((Path(__file__).parents[2] / 'alternative_project_defaults').glob('*/pipeline.smk'))
    assert len(templates) >= 3
    for template in templates:
        project_dir = _make_project(tmp_path / template.parent.name, 'none')
        workflow = fake_running_snakemake(project_dir, template.read_text())
        workflow.include(lambda: ModularProjectConfig(str(project_dir)))


def test_snakefile_check_does_nothing_outside_of_snakemake(tmp_path, monkeypatch):
    import sys
    from wbfm.utils.projects.utils_snakemake_compatibility import check_running_snakefile_is_compatible
    monkeypatch.delitem(sys.modules, 'snakemake.workflow', raising=False)
    check_running_snakefile_is_compatible(str(_make_project(tmp_path, 'zipped')))


def test_very_old_snakefile_with_masks_path_in_config_is_checked(tmp_path, fake_running_snakemake):
    """Snakefiles from before 2024-02 read the masks folder from snakemake_config.yaml (output_1_dir)"""
    from wbfm.utils.projects.utils_snakemake_compatibility import check_running_snakefile_is_compatible, \
        raise_if_project_snakefile_is_outdated, OutdatedSnakefileError
    project_dir = _make_project(tmp_path, 'zipped')
    snakefile_text = "masks=directory(expand('{dir}/{output}', output=config['output_1_dir'], dir=project_dir))\n"
    config = {'output_1_dir': ['1-segmentation/masks.zarr']}
    workflow = fake_running_snakemake(project_dir, snakefile_text, config=config)
    with pytest.raises(OutdatedSnakefileError, match='zipped'):
        workflow.include(lambda: check_running_snakefile_is_compatible(str(project_dir)))
    with pytest.raises(OutdatedSnakefileError):
        raise_if_project_snakefile_is_outdated(str(project_dir))
    # Without snakemake: from the snakemake_config.yaml next to the snakefile
    (project_dir / 'snakemake' / 'snakemake_config.yaml').write_text('output_1_dir:\n  - 1-segmentation/masks.zarr\n')
    fake_running_snakemake(tmp_path / 'other', '')
    with pytest.raises(OutdatedSnakefileError):
        raise_if_project_snakefile_is_outdated(str(project_dir))


def test_segmentation_checks_the_running_snakefile(tmp_path, fake_running_snakemake):
    """E.g. snakemake -s other.smk: segmentation must also refuse to run with that snakefile"""
    from wbfm.utils.projects.utils_snakemake_compatibility import raise_if_project_snakefile_is_outdated, \
        OutdatedSnakefileError
    project_dir = _make_project(tmp_path, 'none')
    template = Path(__file__).parents[2] / 'new_project_defaults' / 'snakemake' / 'pipeline.smk'
    (project_dir / 'snakemake').mkdir()
    (project_dir / 'snakemake' / 'pipeline.smk').write_text(template.read_text())
    raise_if_project_snakefile_is_outdated(str(project_dir))
    fake_running_snakemake(project_dir, OLD_SNAKEFILE, mode=1, snakefile_name='other.smk')
    with pytest.raises(OutdatedSnakefileError, match='other.smk'):
        raise_if_project_snakefile_is_outdated(str(project_dir))

    # Only the running snakefile matters, not an old pipeline.smk next to it
    (project_dir / 'snakemake' / 'pipeline.smk').write_text(OLD_SNAKEFILE)
    fake_running_snakemake(project_dir, template.read_text(), mode=1, snakefile_name='current.smk')
    raise_if_project_snakefile_is_outdated(str(project_dir))


def test_snakefile_check_only_for_the_project_of_the_snakefile(tmp_path, fake_running_snakemake):
    from wbfm.utils.projects.utils_snakemake_compatibility import OutdatedSnakefileError
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    zipped_project = _make_project(tmp_path / 'zipped', 'zipped')
    other_project = _make_project(tmp_path / 'other', 'none')

    def _parse():
        # E.g. a pipeline that also loads another project: only its own project is checked
        ModularProjectConfig(str(other_project))
        with pytest.raises(OutdatedSnakefileError, match='zipped'):
            ModularProjectConfig(str(zipped_project / 'project_config.yaml'))
        return True
    workflow = fake_running_snakemake(zipped_project, OLD_SNAKEFILE)
    assert workflow.include(_parse)

    # Snakefiles from 2024-01-23..29 use the project_dir of their snakemake_config.yaml, e.g. of a copied project
    workflow = fake_running_snakemake(other_project, OLD_SNAKEFILE, config={'project_dir': str(zipped_project)})
    with pytest.raises(OutdatedSnakefileError, match='zipped'):
        workflow.include(lambda: ModularProjectConfig(str(zipped_project)))


def test_refresh_snakemake_folder_of_old_project(tmp_path, monkeypatch):
    """The remedy in the OutdatedSnakefileError message must give a runnable project"""
    import wbfm.utils.general.utils_filenames as utils_filenames
    from wbfm.utils.projects.utils_project import refresh_snakemake_folder
    from wbfm.utils.projects.utils_snakemake_compatibility import get_raw_masks_folders_expected_by_snakefile
    package_dir = Path(__file__).parents[2]
    monkeypatch.setattr(utils_filenames, 'get_location_of_new_project_defaults',
                        lambda: str(package_dir / 'new_project_defaults'))
    monkeypatch.setattr(utils_filenames, 'get_location_of_alternative_project_defaults',
                        lambda: str(package_dir / 'alternative_project_defaults'))
    project_dir = _make_project(tmp_path / 'project', 'zipped')
    smk_dir = project_dir / 'snakemake'
    smk_dir.mkdir()
    (smk_dir / 'pipeline.smk').write_text(OLD_SNAKEFILE)
    # E.g. from before keys were added to the template; an existing value must be kept
    (smk_dir / 'snakemake_config.yaml').write_text('project_dir: /old/location\ndelete_intermediate_files: 12345\n')
    (smk_dir / 'cluster_config.yaml').write_text("__default__:\n    time: 9-00:00:00\n")

    refresh_snakemake_folder(project_dir, verbose=0)
    template_config = _load_yaml(package_dir / 'new_project_defaults' / 'snakemake' / 'snakemake_config.yaml')
    new_config = _load_yaml(smk_dir / 'snakemake_config.yaml')
    assert set(template_config) - {'pca_model', 'head_tail_dlc_project'} <= set(new_config)
    assert new_config['delete_intermediate_files'] == 12345
    assert new_config['project_dir'] == str(project_dir.resolve())
    assert get_raw_masks_folders_expected_by_snakefile(str(smk_dir / 'pipeline.smk')) == []
    assert (smk_dir / 'pipeline.smk.bak').read_text() == OLD_SNAKEFILE

    # Keys that otherwise come from wbfm_config.yaml must not be added, which would change their values
    assert 'pca_model' not in new_config and 'head_tail_dlc_project' not in new_config
    # Custom cluster settings (e.g. of long videos) are kept
    assert _load_yaml(smk_dir / 'cluster_config.yaml')['__default__']['time'] == '9-00:00:00'
    assert set(_load_yaml(package_dir / 'new_project_defaults' / 'snakemake' / 'cluster_config.yaml')) <= \
        set(_load_yaml(smk_dir / 'cluster_config.yaml'))

    # E.g. refreshing again with the right alternative pipeline must not overwrite the first backups
    refresh_snakemake_folder(project_dir, verbose=0, alternative_pipeline='barlow_tracklets')
    assert (smk_dir / 'pipeline.smk').read_text() == \
        (package_dir / 'alternative_project_defaults' / 'barlow_tracklets' / 'pipeline.smk').read_text()
    assert (smk_dir / 'pipeline.smk.bak').read_text() == OLD_SNAKEFILE
    assert (smk_dir / 'pipeline.smk.bak1').read_text() == \
        (package_dir / 'new_project_defaults' / 'snakemake' / 'pipeline.smk').read_text()
    with pytest.raises(FileNotFoundError):
        refresh_snakemake_folder(project_dir, verbose=0, alternative_pipeline='does_not_exist')


def test_outdated_barlow_snakefile_suggests_barlow_pipeline(tmp_path, fake_running_snakemake):
    from wbfm.utils.projects.utils_snakemake_compatibility import OutdatedSnakefileError
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    project_dir = _make_project(tmp_path, 'zipped')
    workflow = fake_running_snakemake(project_dir, OLD_SNAKEFILE + 'tracks = "3-tracking/df_tracks_embedding.h5"\n')
    with pytest.raises(OutdatedSnakefileError, match="alternative_pipeline='barlow_tracklets'"):
        workflow.include(lambda: ModularProjectConfig(str(project_dir)))


def _load_zip_script():
    import importlib.util
    script = Path(__file__).parents[2] / 'scripts' / 'hardcoded_protocols' / 'fix_old_projects' / \
        'zip_raw_segmentation.py'
    spec = importlib.util.spec_from_file_location('zip_raw_segmentation', script)
    zip_script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(zip_script)
    return zip_script


def _make_old_project_with_snakemake_records(project_dir: Path, masks='masks.zarr', metadata='metadata.pickle',
                                             output_folder='1-segmentation'):
    """A project segmented by an old snakefile, with snakemake's record of the inputs of a later step"""
    import json
    project_dir.mkdir(exist_ok=True)
    (project_dir / 'project_config.yaml').write_text(
        'project_dir: .\nsubfolder_configs:\n  segmentation: 1-segmentation/segment_config.yaml\n')
    segment_cfg = _make_segment_cfg(project_dir, f'{output_folder}/{masks}')
    segment_cfg.config['output_metadata'] = f'{output_folder}/{metadata}'
    segment_cfg.update_self_on_disk()
    mask_dir = project_dir / output_folder / masks
    expected = _make_masks_folder(mask_dir)
    metadata_fname = project_dir / output_folder / metadata
    metadata_fname.write_text('')
    # As in real projects: snakemake touches the folder's timestamp just after segmentation wrote the metadata
    os.utime(metadata_fname, (1e9 - 1, 1e9 - 1))
    # Snakemake uses this file as the time of a directory() output
    timestamp_fname = mask_dir / '.snakemake_timestamp'
    timestamp_fname.write_text('')
    os.utime(timestamp_fname, (1e9, 1e9))
    zip_script = _load_zip_script()
    record_dir = project_dir / 'snakemake' / '.snakemake' / 'metadata'
    record_dir.mkdir(parents=True)
    # Records are named by the (encoded) path of the output
    record_fname = Path(zip_script._get_record_fname(str(project_dir), str(project_dir / '2-training_data' / 'raw' /
                                                                          'frame_dat.pickle')))
    inputs = sorted([str(mask_dir), str(metadata_fname), str(project_dir / 'project_config.yaml')])
    record_fname.write_text(json.dumps({'rule': 'build_frame_objects', 'input': inputs, 'params': []}))
    # The segmentation job, with the checksum of its input
    segmentation_record = {'rule': 'segmentation', 'input': [str(project_dir / 'project_config.yaml')],
                           'input_checksums': {str(project_dir / 'project_config.yaml'): 'abc'}}
    Path(zip_script._get_record_fname(str(project_dir), str(mask_dir))).write_text(json.dumps(segmentation_record))
    return segment_cfg, mask_dir, expected, record_fname


def test_migration_script_keeps_snakemake_from_rerunning_later_steps(tmp_path):
    """Otherwise snakemake would re-run every step that uses the masks, e.g. tracking (barlow_tracklets pipeline)"""
    import json
    zip_script = _load_zip_script()
    segment_cfg, mask_dir, expected, record_fname = _make_old_project_with_snakemake_records(tmp_path)

    status = zip_script.zip_raw_segmentation_of_project(tmp_path / 'project_config.yaml', dryrun=True)
    assert 'would change: snakemake output records: 1, snakemake input records: 1' in status, status
    assert mask_dir.exists()

    status = zip_script.zip_raw_segmentation_of_project(tmp_path / 'project_config.yaml')
    assert status.startswith('zipped') and \
        'changed: time of the zip, snakemake output records: 1, snakemake input records: 1' in status, status
    mask_zip = Path(get_zipped_zarr_path(mask_dir))
    assert not mask_dir.exists()
    # The time that snakemake had for the folder, and the zip instead of the folder in the input records
    assert os.stat(mask_zip).st_mtime == 1e9
    assert json.loads(record_fname.read_text())['input'] == \
        sorted([str(mask_zip), str(tmp_path / '1-segmentation' / 'metadata.pickle'),
                str(tmp_path / 'project_config.yaml')])
    # The record of segmentation (e.g. input checksums) is also needed for the zip
    zip_script_module = _load_zip_script()
    zip_record = Path(zip_script_module._get_record_fname(str(tmp_path), str(mask_zip)))
    assert json.loads(zip_record.read_text())['input_checksums'] == {str(tmp_path / 'project_config.yaml'): 'abc'}
    assert _load_yaml(segment_cfg.absolute_self_path)['output_masks'] == '1-segmentation/masks.zarr.zip'
    np.testing.assert_array_equal(zarr_reader_folder_or_zipstore(mask_zip)[:], expected)

    # Running it again changes nothing
    for dryrun in [True, False]:
        status = zip_script.zip_raw_segmentation_of_project(tmp_path / 'project_config.yaml', dryrun=dryrun)
        assert status == f"skipped: already zipped ({mask_zip})", status
    assert os.stat(mask_zip).st_mtime == 1e9


def test_migration_script_finishes_after_crash(tmp_path, monkeypatch):
    import json
    import shutil
    import wbfm.utils.segmentation.util.utils_pipeline as utils_pipeline
    zip_script = _load_zip_script()

    # Crash while deleting the folder (e.g. job time limit): the zip already has its time and the records
    segment_cfg, mask_dir, _, record_fname = _make_old_project_with_snakemake_records(tmp_path / 'a')
    def _crash(*args, **kwargs):
        raise KeyboardInterrupt
    monkeypatch.setattr(utils_pipeline, 'shutil', Mock(rmtree=_crash))
    with pytest.raises(KeyboardInterrupt):
        zip_script.zip_raw_segmentation_of_project(tmp_path / 'a' / 'project_config.yaml')
    monkeypatch.undo()
    mask_zip = Path(get_zipped_zarr_path(mask_dir))
    assert os.stat(mask_zip).st_mtime == 1e9
    assert str(mask_zip) in json.loads(record_fname.read_text())['input']
    status = zip_script.zip_raw_segmentation_of_project(tmp_path / 'a' / 'project_config.yaml')
    assert status.startswith('skipped, PROBLEM: already zipped, but a leftover folder'), status

    # Crash before setting the time and the records (simulated): running again finishes it
    segment_cfg, mask_dir, _, record_fname = _make_old_project_with_snakemake_records(tmp_path / 'b')
    mask_zip = zip_raw_data_zarr(str(mask_dir))
    from wbfm.utils.segmentation.util.utils_pipeline import update_output_masks_in_config
    update_output_masks_in_config(segment_cfg, str(mask_zip))
    status = zip_script.zip_raw_segmentation_of_project(tmp_path / 'b' / 'project_config.yaml')
    assert status.startswith('finished conversion') and 'time of the zip' in status, status
    # The time of the metadata, which is an input of the later steps
    assert os.stat(mask_zip).st_mtime == 1e9 - 1
    assert str(mask_zip) in json.loads(record_fname.read_text())['input']


def test_migration_script_updates_nested_snakemake_records(tmp_path):
    """Snakemake stores records of long output paths in subfolders"""
    import json
    zip_script = _load_zip_script()
    _, mask_dir, _, record_fname = _make_old_project_with_snakemake_records(tmp_path)
    nested_dir = record_fname.parent / '@abc' / '@def'
    nested_dir.mkdir(parents=True)
    nested_fname = nested_dir / 'ghi'
    os.replace(record_fname, nested_fname)

    status = zip_script.zip_raw_segmentation_of_project(tmp_path / 'project_config.yaml')
    assert 'snakemake input records: 1' in status, status
    assert str(mask_dir) + '.zip' in json.loads(nested_fname.read_text())['input']


def test_migration_script_refuses_broken_records_and_running_snakemake(tmp_path):
    zip_script = _load_zip_script()
    _, mask_dir, _, record_fname = _make_old_project_with_snakemake_records(tmp_path)
    lock_dir = tmp_path / 'snakemake' / '.snakemake' / 'locks'
    lock_dir.mkdir()
    (lock_dir / '0.input.lock').write_text('')
    status = zip_script.zip_raw_segmentation_of_project(tmp_path / 'project_config.yaml')
    assert status.startswith('skipped, PROBLEM: snakemake may be running'), status
    assert mask_dir.exists()
    os.replace(lock_dir / '0.input.lock', tmp_path / 'moved_lock')

    # E.g. truncated: snakemake would re-run the later steps, so this must not be reported as finished
    record_fname.write_text('{"input": [')
    with pytest.raises(IOError, match='snakemake record'):
        zip_script.zip_raw_segmentation_of_project(tmp_path / 'project_config.yaml')
    assert mask_dir.exists()
    assert not os.path.exists(str(mask_dir) + '.zip')
    assert _load_yaml(tmp_path / '1-segmentation' / 'segment_config.yaml')['output_masks'] == '1-segmentation/masks.zarr'


def test_migration_script_handles_windows_style_config_path(tmp_path):
    zip_script = _load_zip_script()
    segment_cfg, mask_dir, expected, _ = _make_old_project_with_snakemake_records(tmp_path)
    with open(segment_cfg.absolute_self_path, 'w') as f:
        YAML().dump({'output_masks': '1-segmentation\\masks.zarr',
                     'output_metadata': '1-segmentation/metadata.pickle'}, f)
    status = zip_script.zip_raw_segmentation_of_project(tmp_path / 'project_config.yaml')
    assert status.startswith('zipped'), status
    assert _load_yaml(segment_cfg.absolute_self_path)['output_masks'] == '1-segmentation/masks.zarr.zip'


@pytest.mark.parametrize('metadata_only', [True, False])
def test_snakemake_records_use_windows_forward_slashes(tmp_path, monkeypatch, metadata_only):
    import json
    import ntpath
    from wbfm.utils.projects import utils_snakemake_records as records

    record = tmp_path / 'record'
    folder = 'C:/project/labels/masks.zarr'
    metadata = 'C:/project/labels/metadata.pickle'
    inputs = [metadata] if metadata_only else [folder, metadata]
    record.write_text(json.dumps({'rule': 'build_frame_objects', 'input': inputs}))
    monkeypatch.setattr(records, 'os', Mock(wraps=os, path=ntpath, sep=ntpath.sep))
    monkeypatch.setattr(records, '_iter_snakemake_record_files', lambda _: [str(record)])
    records.update_snakemake_input_records('C:/project', ntpath.normpath(folder),
                                           metadata_fname=ntpath.normpath(metadata))
    assert json.loads(record.read_text())['input'] == sorted([folder + '.zip', metadata])


def test_migration_skips_relative_symlink_to_local_masks(tmp_path):
    seg, folder, expected, record = _make_old_project_with_snakemake_records(tmp_path)
    link = folder.with_name('linked.zarr')
    link.symlink_to(folder.name, target_is_directory=True)
    seg.config['output_masks'] = '1-segmentation/linked.zarr/'
    seg.update_self_on_disk()
    original_record = record.read_bytes()

    status = _load_zip_script().zip_raw_segmentation_of_project(tmp_path / 'project_config.yaml')
    assert 'symlink' in status, status
    np.testing.assert_array_equal(zarr.open(str(link), mode='r')[:], expected)
    assert not folder.with_suffix('.zarr.zip').exists()
    assert _load_yaml(seg.absolute_self_path)['output_masks'] == '1-segmentation/linked.zarr/'
    assert record.read_bytes() == original_record


def test_step_4_rerun_replaces_existing_zip(tmp_path, monkeypatch):
    import shutil
    import pickle
    import pandas as pd

    from wbfm.pipeline import traces
    from wbfm.utils.projects import finished_project_data
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    from wbfm.utils.projects.utils_project_status import check_segmentation

    root = tmp_path / 'project'
    shutil.copytree(Path(__file__).parents[2] / 'new_project_defaults', root)
    cfg = ModularProjectConfig(str(root / 'project_config.yaml'))
    cfg.config['physical_units']['volumes_per_second'] = 3.5
    cfg.config['dataset_params']['num_frames'] = 3
    cfg.update_self_on_disk()
    track_cfg = cfg.get_tracking_config()
    track_cfg.config['final_3d_tracks_df'] = '3-tracking/postprocessing/tracks.h5'
    tracks = pd.DataFrame([7, 9], columns=pd.MultiIndex.from_tuples([('neuron_001', 'raw_segmentation_id')]))
    tracks.to_hdf(track_cfg.resolve_relative_path_from_config('final_3d_tracks_df'), key='tracks')
    track_cfg.update_self_on_disk()
    seg = cfg.get_segmentation_config()
    raw_folder = seg.resolve_relative_path_from_config('output_masks')
    expected_raw = _make_masks_folder(raw_folder)
    zip_raw_data_zarr(raw_folder)  # Manually zipped, config still names the directory.
    Path(seg.resolve_relative_path_from_config('output_metadata')).write_bytes(pickle.dumps({}))
    assert check_segmentation(cfg)
    trace_cfg = cfg.get_traces_config()
    folder = Path(trace_cfg.resolve_relative_path_from_config('reindexed_masks'))
    _make_masks_folder(folder)
    archive = zip_raw_data_zarr(folder)
    trace_cfg.config['reindexed_masks'] = trace_cfg.unresolve_absolute_path(str(archive))
    trace_cfg.update_self_on_disk()

    # Model Windows file sharing while using real ProjectData, ZipStores and publication.
    readers = []
    def read_masks(path):
        array = zarr_reader_folder_or_zipstore(path)
        if Path(path) == archive:
            readers.append(array.store)
        return array

    replace = os.replace
    def windows_replace(src, dst):
        if Path(dst) == archive and any(store.zf.fp is not None for store in readers):
            raise PermissionError(f'Cannot replace an open archive: {dst}')
        return replace(src, dst)

    def reindex(project_data):
        np.testing.assert_array_equal(project_data.raw_segmentation[:], expected_raw)
        matches_fname = trace_cfg.resolve_relative_path_from_config('all_matches')
        with open(matches_fname, 'rb') as f:
            matches = pickle.load(f)
        assert sorted(matches) == [0, 1]
        np.testing.assert_array_equal(matches[1], [[1, 9, 1]])
        _make_masks_folder(folder, num_frames=2)
        return str(folder)

    def extract(project_data, **kwargs):
        assert project_data.segmentation.shape[0] == 2

    monkeypatch.setattr(finished_project_data, 'zarr_reader_folder_or_zipstore', read_masks)
    monkeypatch.setattr(os, 'replace', windows_replace)
    monkeypatch.setattr(traces, 'reindex_segmentation_using_config', reindex)
    monkeypatch.setattr(traces, 'extract_traces_using_config', extract)
    monkeypatch.setattr(traces, 'calc_paper_traces_using_config', lambda project_data: None)
    monkeypatch.setattr(traces, 'make_default_summary_plots_using_config', lambda project_data: None)
    traces.full_step_4_make_traces_from_config(cfg, allow_only_global_tracker=True, allow_hybrid_loading=True)


def test_migration_script_checks_records_before_updating_config(tmp_path):
    """Folder already zipped (e.g. by hand), config not updated, and a broken snakemake record"""
    zip_script = _load_zip_script()
    segment_cfg, mask_dir, _, record_fname = _make_old_project_with_snakemake_records(tmp_path)
    zip_raw_data_zarr(str(mask_dir))
    record_fname.write_text('{"input": [')
    with pytest.raises(IOError, match='snakemake record'):
        zip_script.zip_raw_segmentation_of_project(tmp_path / 'project_config.yaml')
    assert _load_yaml(segment_cfg.absolute_self_path)['output_masks'] == '1-segmentation/masks.zarr'


def test_migration_script_checks_permissions_before_changing_anything(tmp_path):
    zip_script = _load_zip_script()
    segment_cfg, mask_dir, _, record_fname = _make_old_project_with_snakemake_records(tmp_path)
    metadata_dir = tmp_path / 'snakemake' / '.snakemake' / 'metadata'
    os.chmod(metadata_dir, 0o555)
    try:
        if os.access(metadata_dir, os.W_OK):
            pytest.skip("Running as a user that ignores permissions")
        with pytest.raises(PermissionError, match='snakemake records'):
            zip_script.zip_raw_segmentation_of_project(tmp_path / 'project_config.yaml')
    finally:
        os.chmod(metadata_dir, 0o755)
    assert mask_dir.exists() and not os.path.exists(str(mask_dir) + '.zip')
    assert _load_yaml(segment_cfg.absolute_self_path)['output_masks'] == '1-segmentation/masks.zarr'


def test_migration_script_ignores_temporary_record_files(tmp_path):
    """E.g. left by snakemake if it was killed while writing a record"""
    zip_script = _load_zip_script()
    _, mask_dir, _, record_fname = _make_old_project_with_snakemake_records(tmp_path)
    (record_fname.parent / 'tmpabcd.efgh1234').write_text('{"input": [')
    status = zip_script.zip_raw_segmentation_of_project(tmp_path / 'project_config.yaml')
    assert status.startswith('zipped'), status


def test_outdated_snakefile_with_unzipped_segmentation_says_to_zip_first(tmp_path, fake_running_snakemake):
    from wbfm.utils.projects.utils_snakemake_compatibility import OutdatedSnakefileError
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    project_dir = _make_project(tmp_path / 'folder', 'folder')
    workflow = fake_running_snakemake(project_dir, OLD_SNAKEFILE)
    with pytest.raises(OutdatedSnakefileError, match=r'zip_raw_segmentation --target.*Then.*refresh_snakemake_folder'):
        workflow.include(lambda: ModularProjectConfig(str(project_dir)))
    # Not if there is nothing to zip
    project_dir = _make_project(tmp_path / 'zipped', 'zipped')
    workflow = fake_running_snakemake(project_dir, OLD_SNAKEFILE)
    with pytest.raises(OutdatedSnakefileError) as e:
        workflow.include(lambda: ModularProjectConfig(str(project_dir)))
    assert 'zip_raw_segmentation' not in str(e.value)


def test_refresh_snakemake_folder_refuses_unzipped_segmentation(tmp_path, monkeypatch):
    """The new pipeline has no snakemake record of masks.zarr.zip: it would re-run segmentation, deleting the folder"""
    import wbfm.utils.general.utils_filenames as utils_filenames
    from wbfm.utils.projects.utils_project import refresh_snakemake_folder
    package_dir = Path(__file__).parents[2]
    monkeypatch.setattr(utils_filenames, 'get_location_of_new_project_defaults',
                        lambda: str(package_dir / 'new_project_defaults'))
    for segmentation in ['folder', 'unfinished', 'none']:
        project_dir = _make_project(tmp_path / segmentation, segmentation)
        smk_dir = project_dir / 'snakemake'
        smk_dir.mkdir()
        (smk_dir / 'pipeline.smk').write_text(OLD_SNAKEFILE)
        if segmentation == 'folder':
            with pytest.raises(RuntimeError, match='zip_raw_segmentation --target'):
                refresh_snakemake_folder(project_dir, verbose=0)
            assert (smk_dir / 'pipeline.smk').read_text() == OLD_SNAKEFILE
            assert sorted(os.listdir(smk_dir)) == ['pipeline.smk']
        else:
            # Segmentation is re-run anyway
            refresh_snakemake_folder(project_dir, verbose=0)
            assert (smk_dir / 'pipeline.smk').read_text() != OLD_SNAKEFILE

    # E.g. the snakemake folder was passed: must not create snakemake/snakemake
    with pytest.raises(FileNotFoundError, match='project_config.yaml'):
        refresh_snakemake_folder(tmp_path / 'none' / 'snakemake', verbose=0)
    assert not (tmp_path / 'none' / 'snakemake' / 'snakemake').exists()


def test_migration_script_checks_locks_of_the_project_that_owns_the_masks(tmp_path):
    """Remote segmentation: the masks folder of the other project may be read by a running snakemake"""
    zip_script = _load_zip_script()
    _, mask_dir, _, _ = _make_old_project_with_snakemake_records(tmp_path / 'owner')
    user_dir = tmp_path / 'user'
    user_dir.mkdir()
    (user_dir / 'project_config.yaml').write_text(
        f"project_dir: .\nsubfolder_configs:\n  segmentation: {tmp_path / 'owner' / '1-segmentation' / 'segment_config.yaml'}\n")
    lock_dir = tmp_path / 'owner' / 'snakemake' / '.snakemake' / 'locks'
    lock_dir.mkdir()
    (lock_dir / '0.input.lock').write_text('')
    status = zip_script.zip_raw_segmentation_of_project(user_dir / 'project_config.yaml')
    assert status.startswith('skipped, PROBLEM: snakemake may be running on') and 'owner' in status, status
    assert mask_dir.exists()


def _use_package_project_defaults(monkeypatch):
    import wbfm.utils.general.utils_filenames as utils_filenames
    package_dir = Path(__file__).parents[2]
    monkeypatch.setattr(utils_filenames, 'get_location_of_new_project_defaults',
                        lambda: str(package_dir / 'new_project_defaults'))


def test_refresh_snakemake_folder_refuses_zip_without_snakemake_records(tmp_path, monkeypatch):
    """E.g. zipped via another project that uses this segmentation: snakemake has no record of the zip yet"""
    from wbfm.utils.projects.utils_project import refresh_snakemake_folder
    _use_package_project_defaults(monkeypatch)
    zip_script = _load_zip_script()
    _, mask_dir, _, _ = _make_old_project_with_snakemake_records(tmp_path / 'owner')
    user_dir = tmp_path / 'user'
    user_dir.mkdir()
    (user_dir / 'project_config.yaml').write_text(
        f"project_dir: .\nsubfolder_configs:\n  segmentation: {tmp_path / 'owner' / '1-segmentation' / 'segment_config.yaml'}\n")
    status = zip_script.zip_raw_segmentation_of_project(user_dir / 'project_config.yaml')
    assert status.startswith('zipped') and f"NOTE: these masks belong to {tmp_path / 'owner'}" in status, status
    assert not mask_dir.exists()

    with pytest.raises(RuntimeError, match="records were not updated.*zip_raw_segmentation --target"):
        refresh_snakemake_folder(tmp_path / 'owner', verbose=0)
    assert not (tmp_path / 'owner' / 'snakemake' / 'pipeline.smk').exists()
    status = zip_script.zip_raw_segmentation_of_project(tmp_path / 'owner' / 'project_config.yaml')
    assert status.startswith('finished conversion'), status
    refresh_snakemake_folder(tmp_path / 'owner', verbose=0)
    assert (tmp_path / 'owner' / 'snakemake' / 'pipeline.smk').exists()


def test_refresh_snakemake_folder_refuses_interrupted_conversion(tmp_path, monkeypatch):
    """Zipped, but crashed before snakemake's records were updated (the folder still exists)"""
    from wbfm.utils.projects.utils_project import refresh_snakemake_folder
    from wbfm.utils.segmentation.util.utils_pipeline import update_output_masks_in_config
    _use_package_project_defaults(monkeypatch)
    segment_cfg, mask_dir, _, _ = _make_old_project_with_snakemake_records(tmp_path)
    update_output_masks_in_config(segment_cfg, str(zip_raw_data_zarr(str(mask_dir))))
    with pytest.raises(RuntimeError, match="records were not updated"):
        refresh_snakemake_folder(tmp_path, verbose=0)


def test_refresh_checks_configured_masks_metadata_and_records(tmp_path, monkeypatch):
    from wbfm.utils.projects.utils_project import refresh_snakemake_folder
    from wbfm.utils.projects.utils_snakemake_records import segmentation_records_need_zip_conversion
    _use_package_project_defaults(monkeypatch)
    seg, folder, _, _ = _make_old_project_with_snakemake_records(tmp_path, 'custom.zarr', 'detections.pickle')
    snakefile = tmp_path / 'snakemake/pipeline.smk'
    snakefile.write_text(OLD_SNAKEFILE)
    with pytest.raises(RuntimeError, match='unzipped segmentation.*custom.zarr'):
        refresh_snakemake_folder(tmp_path, verbose=0)
    assert snakefile.read_text() == OLD_SNAKEFILE
    archive = zip_raw_data_zarr(folder)
    seg.config['output_masks'] = seg.unresolve_absolute_path(str(archive))
    seg.update_self_on_disk()
    assert segmentation_records_need_zip_conversion(str(tmp_path))
    with pytest.raises(RuntimeError, match='records were not updated.*custom.zarr.zip'):
        refresh_snakemake_folder(tmp_path, verbose=0)
    assert snakefile.read_text() == OLD_SNAKEFILE
    _load_zip_script().zip_raw_segmentation_of_project(tmp_path / 'project_config.yaml')
    assert not segmentation_records_need_zip_conversion(str(tmp_path))
    refresh_snakemake_folder(tmp_path, verbose=0)
    assert snakefile.read_text() != OLD_SNAKEFILE


def test_migration_and_refresh_share_metadata_fallback(tmp_path, monkeypatch):
    from wbfm.utils.projects.utils_project import refresh_snakemake_folder
    _use_package_project_defaults(monkeypatch)
    seg, folder, expected, _ = _make_old_project_with_snakemake_records(tmp_path, output_folder='labels')
    labels = folder.parent
    seg.config.update(output_folder='labels', output_masks='labels/masks.zarr', output_metadata=None)
    seg.update_self_on_disk()
    with pytest.raises(RuntimeError, match='unzipped segmentation'):
        refresh_snakemake_folder(tmp_path)
    status = _load_zip_script().zip_raw_segmentation_of_project(tmp_path / 'project_config.yaml')
    assert status.startswith('zipped'), status
    assert _load_yaml(seg.absolute_self_path)['output_metadata'] == 'labels/metadata.pickle'
    with zarr.ZipStore(str(labels / 'masks.zarr.zip'), mode='r') as store:
        np.testing.assert_array_equal(zarr.open_array(store, mode='r')[:], expected)
    refresh_snakemake_folder(tmp_path)


def test_already_zipped_migration_saves_missing_metadata(tmp_path, monkeypatch):
    seg, folder, _, _ = _make_old_project_with_snakemake_records(tmp_path)
    migrate = _load_zip_script().zip_raw_segmentation_of_project
    config = tmp_path / 'project_config.yaml'
    assert migrate(config).startswith('zipped')
    saved = _load_yaml(seg.absolute_self_path)
    seg.config.update(output_masks=saved['output_masks'], output_metadata=None)
    seg.update_self_on_disk()
    archive = Path(get_zipped_zarr_path(folder))
    mtime = archive.stat().st_mtime_ns
    assert 'would change: output_metadata' in migrate(config, dryrun=True)
    assert _load_yaml(seg.absolute_self_path)['output_metadata'] is None
    with monkeypatch.context() as patch:
        patch.setattr(SubfolderConfigFile, 'update_self_on_disk', lambda *args, **kwargs: None)
        with pytest.raises(IOError, match='output_metadata was not saved'):
            migrate(config)
    assert 'changed: output_metadata' in migrate(config)
    assert _load_yaml(seg.absolute_self_path) == saved
    assert migrate(config).startswith('skipped: already zipped')
    assert archive.stat().st_mtime_ns == mtime


@pytest.mark.parametrize(('rule', 'record_suffix'), [('segmentation', ''), ('build_frame_objects', '.zip'),
                                                    ('match_frame_pairs', '')])
def test_migration_refuses_conflicting_masks(tmp_path, monkeypatch, rule, record_suffix):
    import json
    from wbfm.utils.projects.utils_project import refresh_snakemake_folder
    _use_package_project_defaults(monkeypatch)
    script = _load_zip_script()
    seg, old, _, consumer = _make_old_project_with_snakemake_records(tmp_path)
    producer = Path(script._get_record_fname(str(tmp_path), str(old)))
    if rule == 'segmentation':
        consumer.unlink()
    else:
        producer.unlink()
        consumer.write_text(json.dumps({'rule': rule, 'input': [str(old) + record_suffix,
                                                                 str(old.parent / 'metadata.pickle')]}))
    folder = old.with_name('masks-1.zarr')
    _make_masks_folder(folder)
    seg.config.update(output_masks=seg.unresolve_absolute_path(str(folder)), output_metadata=None)
    seg.update_self_on_disk()

    def snapshot():
        return {p: (p.read_bytes(), p.stat().st_mtime_ns) for root in (folder.parent, producer.parent)
                for p in root.rglob('*') if p.is_file()}

    for zipped in (False, True):
        if zipped:
            archive = zip_raw_data_zarr(folder)
            seg.config['output_masks'] = seg.unresolve_absolute_path(str(archive))
            seg.update_self_on_disk()
        before = snapshot()
        for dryrun in (True, False):
            status = script.zip_raw_segmentation_of_project(tmp_path / 'project_config.yaml', dryrun=dryrun)
            assert status.startswith('skipped, PROBLEM:') and str(old) in status and str(folder) in status
        with pytest.raises(RuntimeError, match='masks-1.zarr'):
            refresh_snakemake_folder(tmp_path)
        assert snapshot() == before
        assert not (tmp_path / 'snakemake/pipeline.smk').exists()


@pytest.mark.parametrize('template', ['barlow_tracklets', 'non_equidistant_kymograph'])
def test_refresh_missing_segmentation_yaml_checks_legacy_defaults(tmp_path, monkeypatch, template):
    from wbfm.utils.general import utils_filenames
    from wbfm.utils.projects.utils_project import refresh_snakemake_folder
    _use_package_project_defaults(monkeypatch)
    alternatives = Path(__file__).parents[2] / 'alternative_project_defaults'
    monkeypatch.setattr(utils_filenames, 'get_location_of_alternative_project_defaults', lambda: str(alternatives))
    seg, folder, _, _ = _make_old_project_with_snakemake_records(tmp_path)
    Path(seg.absolute_self_path).unlink()
    with pytest.raises(RuntimeError, match='unzipped segmentation'):
        refresh_snakemake_folder(tmp_path, alternative_pipeline=template)
    (folder.parent / 'metadata.pickle').unlink()
    refresh_snakemake_folder(tmp_path, alternative_pipeline=template)
    assert (tmp_path / 'snakemake/pipeline.smk').read_bytes() == (alternatives / template / 'pipeline.smk').read_bytes()


def test_unlistable_snakemake_records_are_not_treated_as_missing(tmp_path, monkeypatch):
    """Records in a folder that can't be listed would be missed; snakemake may still read them by name"""
    from wbfm.utils.projects.utils_project import refresh_snakemake_folder
    from wbfm.utils.segmentation.util.utils_pipeline import update_output_masks_in_config
    _use_package_project_defaults(monkeypatch)
    zip_script = _load_zip_script()
    segment_cfg, mask_dir, _, _ = _make_old_project_with_snakemake_records(tmp_path)
    update_output_masks_in_config(segment_cfg, str(zip_raw_data_zarr(str(mask_dir))))
    # E.g. created by another user with umask 077: the folder itself, or its parent
    for locked_dir, mode in [(tmp_path / 'snakemake' / '.snakemake' / 'metadata', 0o100),
                             (tmp_path / 'snakemake' / '.snakemake', 0o600)]:
        os.chmod(locked_dir, mode)
        try:
            if os.access(locked_dir, os.R_OK | os.X_OK):
                pytest.skip("Permissions are not enforced (e.g. running as root)")
            with pytest.raises(RuntimeError, match="could not check snakemake's records"):
                refresh_snakemake_folder(tmp_path, verbose=0)
            with pytest.raises(IOError, match='Could not list'):
                zip_script.zip_raw_segmentation_of_project(tmp_path / 'project_config.yaml')
        finally:
            os.chmod(locked_dir, 0o755)
    status = zip_script.zip_raw_segmentation_of_project(tmp_path / 'project_config.yaml')
    assert status.startswith('finished conversion'), status


def test_snakemake_records_behind_dangling_link_are_not_treated_as_missing(tmp_path):
    """E.g. .snakemake links to storage that is not mounted: its records still exist"""
    from wbfm.utils.projects.utils_snakemake_records import segmentation_records_need_zip_conversion
    (tmp_path / 'project' / 'snakemake').mkdir(parents=True)
    assert not segmentation_records_need_zip_conversion(str(tmp_path / 'project'))
    os.symlink(tmp_path / 'not_mounted', tmp_path / 'project' / 'snakemake' / '.snakemake')
    with pytest.raises(IOError, match='Could not list'):
        segmentation_records_need_zip_conversion(str(tmp_path / 'project'))
    # Also the snakemake folder itself
    os.symlink(tmp_path / 'not_mounted', tmp_path / 'other_project_snakemake')
    (tmp_path / 'other').mkdir()
    os.replace(tmp_path / 'other_project_snakemake', tmp_path / 'other' / 'snakemake')
    with pytest.raises(IOError, match='Could not list'):
        segmentation_records_need_zip_conversion(str(tmp_path / 'other'))


def test_resolve_zarr_path_uses_the_newer_of_folder_and_zip(tmp_path):
    from wbfm.utils.external.utils_zarr import resolve_zarr_path
    folder = tmp_path / 'masks-1.zarr'
    _make_masks_folder(folder)
    archive = zip_raw_data_zarr(folder, delete_original=False)
    # The ZIP was made from the folder (or the folder is a leftover of the ZIP): use the ZIP
    for configured in (folder, archive):
        assert resolve_zarr_path(configured) == archive
    # A folder written after an older ZIP of the same name (reused postprocessing suffix): use the folder
    later = archive.stat().st_mtime + 10
    os.utime(folder / '.zarray', (later, later))
    for configured in (folder, archive):
        assert resolve_zarr_path(configured) == folder
    # Partly deleted folder without its header: use the ZIP
    (folder / '.zarray').unlink()
    assert resolve_zarr_path(folder) == archive
    # Only one of them
    archive.unlink()
    assert resolve_zarr_path(archive) == folder

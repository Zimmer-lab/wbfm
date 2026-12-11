from pathlib import Path

from ruamel.yaml import YAML


def _make_project(project_dir: Path) -> Path:
    (project_dir / '1-segmentation').mkdir(parents=True)
    (project_dir / 'project_config.yaml').write_text(
        'project_dir: .\nsubfolder_configs:\n  segmentation: 1-segmentation/segment_config.yaml\n')
    (project_dir / '1-segmentation' / 'segment_config.yaml').write_text('output_masks: x\nzoom: 1\n')
    return project_dir


def test_update_variable_in_subfolder_config(tmp_path):
    from wbfm.utils.projects.project_config_classes import update_variable_in_config, rename_variable_in_config
    project_dir = _make_project(tmp_path)
    update_variable_in_config(str(project_dir), {'segmentation': {'zoom': 2}})
    segment_fname = project_dir / '1-segmentation' / 'segment_config.yaml'
    assert YAML().load(segment_fname.read_text())['zoom'] == 2

    rename_variable_in_config(str(project_dir), {'segmentation': {'zoom': 'new_zoom'}})
    assert YAML().load(segment_fname.read_text())['new_zoom'] == 2

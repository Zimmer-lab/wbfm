import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from wbfm.utils.projects.finished_project_data import ProjectData
from wbfm.utils.projects.project_config_classes import ModularProjectConfig


@pytest.fixture
def local_config(tmp_path):
    project_dir = tmp_path / 'project'
    shutil.copytree(Path(__file__).parents[2] / 'new_project_defaults', project_dir)
    cfg = ModularProjectConfig(str(project_dir))
    cfg.config['physical_units']['exposure_time'] = 12
    (project_dir / 'nwb' / 'nwb_config.yaml').write_text('nwb_filename: nwb/test.nwb\n')
    (project_dir / 'nwb' / 'test.nwb').touch()
    return cfg


@pytest.fixture
def nwb_reader(local_config, monkeypatch):
    # Stub only the NWB read. Use the real local loader and hybrid merge.
    nwb_data = SimpleNamespace(project_config=local_config, intermediate_global_tracks=pd.DataFrame({'x': [1]}),
                               _nwb_obj=SimpleNamespace(processing={}), _is_single_channel=None, green_traces=None)
    reader = Mock(return_value=nwb_data)
    monkeypatch.setattr(ProjectData, 'load_final_project_data_from_nwb', reader)
    return reader


@pytest.mark.parametrize('allow_hybrid_loading', [True, False])
def test_config_reader_and_constructor_options(local_config, nwb_reader, allow_hybrid_loading):
    reader_options = dict(load_traces=False, lazy_segmentation=True, full_pynwb_read=False)
    options = dict(reader_options, set_up_tracklet_interactivity=False)
    project = ProjectData.load_final_project_data(local_config, allow_hybrid_loading=allow_hybrid_loading,
                                                  initialization_kwargs=options)
    assert project.set_up_tracklet_interactivity is False
    assert options == dict(reader_options, set_up_tracklet_interactivity=False)
    if allow_hybrid_loading:
        nwb_path = Path(local_config.project_dir) / 'nwb' / 'test.nwb'
        nwb_reader.assert_called_once_with(str(nwb_path), **reader_options)
        assert project.intermediate_global_tracks is nwb_reader.return_value.intermediate_global_tracks
    else:
        nwb_reader.assert_not_called()


@pytest.mark.parametrize('options', [{}, dict(load_traces=True, lazy_segmentation=False)])
def test_hybrid_reader_defaults_with_complete_local_data(local_config, nwb_reader, options):
    project = ProjectData(local_config.project_dir, local_config, all_used_fnames=[])
    project.red_traces = project.green_traces = project.final_tracks = pd.DataFrame({'x': [1]})
    project.segmentation = project.raw_segmentation = object()
    ProjectData.load_final_project_data(project, allow_hybrid_loading=True, initialization_kwargs=options)
    nwb_path = Path(local_config.project_dir) / 'nwb' / 'test.nwb'
    expected = options or dict(load_traces=False, lazy_segmentation=True)
    nwb_reader.assert_called_once_with(str(nwb_path), **expected)

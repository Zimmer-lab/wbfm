from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wbfm.pipeline import traces
from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
from wbfm.utils.general.preprocessing.utils_preprocessing import PreprocessingSettings
from wbfm.utils.projects.finished_project_data import PAPER_TRACE_FILENAMES, ProjectData
from wbfm.utils.projects.project_config_classes import ModularProjectConfig


@pytest.fixture
def completed_project(tmp_path):
    sp = make_synthetic_project(tmp_path, num_frames=24, shape_xy=(24, 24))
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    traces.full_step_4_make_traces_from_config(cfg, allow_only_global_tracker=True, make_paper_traces=False)
    prep = cfg.get_preprocessing_config()
    prep.config.update(preprocessed_red_fname=None, preprocessed_green_fname=None)
    prep.update_self_on_disk()
    cfg.config['deprecated_dataset_params']['num_frames'] = None
    cfg.update_self_on_disk()
    return ModularProjectConfig(str(sp.project_config_fname))


@pytest.mark.parametrize('limit,expected', [(None, 24), (20, 20), (30, 24)])
def test_paper_retry_uses_raw_hdf_frame_count(completed_project, monkeypatch, limit, expected):
    cfg = completed_project
    cfg.config['dataset_params']['num_frames'] = limit
    cache = Path(cfg.project_dir) / '.cache'
    (cache / 'paper_traces_f20.h5').touch()

    def offline(*args, **kwargs):
        raise PermissionError('NDTiff index is inaccessible')
    monkeypatch.setattr(PreprocessingSettings, 'open_raw_data_as_4d_dask', offline)

    traces.finish_step_4_paper_traces(cfg)
    for name in PAPER_TRACE_FILENAMES:
        paper = pd.read_hdf(Path(cfg.project_dir) / '4-traces' / name)
        pd.testing.assert_frame_equal(paper, pd.read_hdf(cache / name))
        assert paper.shape == (expected, 6)
        np.testing.assert_allclose(paper.index, np.arange(expected) / 3.5)
    assert pd.read_hdf(cache / 'paper_traces_r20.h5').shape == (expected, 6)
    assert not (cache / 'paper_traces_f20.h5').exists()


def test_paper_retry_limits_empty_traces(completed_project):
    cfg = completed_project
    cfg.config['dataset_params']['num_frames'] = 5
    folder = Path(cfg.project_dir) / '4-traces'
    for channel in ('red', 'green'):
        pd.DataFrame(index=range(10, 34)).to_hdf(folder / f'{channel}_traces.h5', key='df', mode='w')
    traces.finish_step_4_paper_traces(cfg)
    paper = pd.read_hdf(folder / 'paper_traces.h5')
    assert paper.shape == (5, 0)
    np.testing.assert_allclose(paper.index, np.arange(5) / 3.5)


@pytest.mark.parametrize('failure', ['calculation', 'write', 'publication'])
def test_failed_paper_retry_restores_full_cache(completed_project, monkeypatch, failure):
    cfg = completed_project
    cache = Path(cfg.project_dir) / '.cache'
    folder = Path(cfg.project_dir) / '4-traces'
    # Include the inactive mode and PPCA mask, both cleared by paper recalculation.
    cache_names = (*PAPER_TRACE_FILENAMES, 'paper_traces_r20.h5', 'paper_traces_f20.h5',
                   'paper_traces_residual.h5', 'paper_traces_global.h5', 'paper_traces_global_1.h5')
    for name in cache_names:
        pd.DataFrame({'old': [name]}).to_hdf(cache / name, key='df')
    np.save(cache / 'invalid_indices.npy', np.array([3]))
    (cache / 'paper_traces_before_curation.h5').write_bytes(b'curated')
    for name in PAPER_TRACE_FILENAMES:
        (folder / name).write_bytes((cache / name).read_bytes())
    paths = [*cache.iterdir(), *(folder / name for name in PAPER_TRACE_FILENAMES)]
    before = {path: path.read_bytes() for path in paths}

    def fail(project):
        Path(project.data_cacher.paper_traces_cache_fname_r20()).write_bytes(b'partial')
        assert (cache / 'paper_traces_r20.h5').read_bytes() == before[cache / 'paper_traces_r20.h5']
        raise OSError('paper calculation interrupted')

    to_hdf = pd.DataFrame.to_hdf

    def fail_write(table, path, *args, **kwargs):
        if Path(path).name == 'paper_traces_r20.h5':
            Path(path).write_bytes(b'partial')
            raise PermissionError('paper write interrupted')
        return to_hdf(table, path, *args, **kwargs)

    replace = Path.replace

    def fail_publish(src, dest):
        if dest == cache / 'paper_traces_residual.h5' and src.name == dest.name:
            raise OSError('paper publication interrupted')
        return replace(src, dest)

    if failure == 'calculation':
        monkeypatch.setattr(ProjectData, 'calc_all_paper_traces', fail)
    elif failure == 'write':
        monkeypatch.setattr(pd.DataFrame, 'to_hdf', fail_write)
    else:
        # A previous interruption can leave both the old cache and an incomplete replacement.
        old = cache / 'paper_traces_global.h5'
        old.replace(cache / 'paper_traces_global.h5.previous')
        old.write_bytes(b'partial')
        monkeypatch.setattr(Path, 'replace', fail_publish)
    with pytest.raises(OSError, match=f'paper {failure} interrupted'):
        traces.finish_step_4_paper_traces(cfg)
    for path, data in before.items():
        assert path.is_file() and path.read_bytes() == data, path
    assert set(cache.iterdir()) == {path for path in before if path.parent == cache}

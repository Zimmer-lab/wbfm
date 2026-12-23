"""Suggested neuron IDs at the end of step 4 (traces). The networks are replaced: see test_neuron_id_suggestions.py"""
import importlib
import shutil

import numpy as np
import pandas as pd
import pytest
from ruamel.yaml import YAML

from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
from wbfm.utils.general import utils_hardcoded
from wbfm.utils.general.utils_hardcoded import neuron_id_networks_path
from wbfm.utils.nn_utils import neuron_id_suggestions
from wbfm.utils.nn_utils.neuron_id_suggestions import suggestions_table

step_4 = importlib.import_module('wbfm.scripts.4-make_final_traces')
script = importlib.import_module('wbfm.scripts.postprocessing.4+suggest_neuron_ids')


@pytest.fixture
def networks(tmp_path, monkeypatch):
    fname = tmp_path / 'networks.pt'
    fname.write_text('replaced by the test')
    for module in (step_4, script):
        monkeypatch.setattr(module, 'neuron_id_networks_path', lambda: str(fname))
    monkeypatch.setattr(neuron_id_suggestions, 'load_neuron_id_networks', lambda path, _: open(path).name)

    def suggest(project_data, networks, *_):
        assert networks == str(fname)
        assert project_data.final_tracks is not None
        p = np.array([[.8, .1, .1], [.3, .3, .4]])
        return suggestions_table(['neuron_001', 'neuron_002'], p, ['AVAL', 'AVAR'], {}), None, None

    monkeypatch.setattr(neuron_id_suggestions, 'suggest_neuron_ids', suggest)
    monkeypatch.setattr('torch.cuda.is_available', lambda: True)
    return fname


@pytest.fixture
def project(tmp_path, monkeypatch):
    sp = make_synthetic_project(tmp_path)
    # The traces themselves are tested elsewhere
    traces = []
    monkeypatch.setattr(step_4, 'full_step_4_make_traces_from_config', lambda *args, **kwargs: traces.append(args))
    sp.traces = traces
    return sp


def _run(experiment, project, **config):
    experiment.ex.run(config_updates=dict(project_path=str(project.project_config_fname), **config))


def _tables(project):
    return sorted(p.name for p in (project.project_dir / '3-tracking').glob('suggested_neuron_ids*'))


def test_step_4_suggests_ids(project, networks):
    _run(step_4, project)
    assert len(project.traces) == 1
    first = project.project_dir / '3-tracking' / 'suggested_neuron_ids.xlsx'
    table = pd.read_excel(first, na_filter=False)
    assert table['ID1'].tolist() == ['AVAL', '']
    # A second run keeps the first table, which the user may have edited
    table.assign(ID2='edited').to_excel(first, index=False)
    _run(step_4, project)
    assert _tables(project) == ['suggested_neuron_ids-1.xlsx', 'suggested_neuron_ids.xlsx']
    assert set(pd.read_excel(first)['ID2']) == {'edited'}


def test_step_4_debug_run_suggests_nothing(project, networks):
    _run(step_4, project, DEBUG=True)
    assert _tables(project) == []


@pytest.mark.parametrize('missing, message', [
    ('setting', 'Did not suggest neuron IDs: red_channel_networks is not set'),
    ('file', 'Could not suggest neuron IDs'),
    ('gpu', 'Did not suggest neuron IDs: there is no GPU'),
    ('own tracking', 'Did not suggest neuron IDs: the tracking belongs to another project')])
def test_step_4_without_suggestions(project, networks, monkeypatch, tmp_path, missing, message):
    if missing == 'file':
        networks.unlink()
    elif missing == 'setting':
        monkeypatch.setattr(step_4, 'neuron_id_networks_path', lambda: None)
    elif missing == 'gpu':
        monkeypatch.setattr('torch.cuda.is_available', lambda: False)
    else:
        owner = tmp_path / 'other_project' / '3-tracking'
        shutil.copytree(project.project_dir / '3-tracking', owner)
        config = YAML().load(project.project_config_fname)
        config['subfolder_configs']['tracking'] = str(owner / 'tracking_config.yaml')
        with open(project.project_config_fname, 'w') as f:
            YAML().dump(config, f)
    _run(step_4, project)
    assert len(project.traces) == 1 and _tables(project) == []
    assert not list(tmp_path.glob('other_project/3-tracking/suggested*'))
    assert message in (project.project_dir / 'log' / 'step_4.log').read_text()


def test_error_does_not_stop_step_4(project, networks, monkeypatch):
    def fail(*_):
        raise ValueError('too few neurons')

    monkeypatch.setattr(neuron_id_suggestions, 'suggest_neuron_ids', fail)
    _run(step_4, project)
    assert 'too few neurons' in (project.project_dir / 'log' / 'step_4.log').read_text()
    # But a user who runs the script should see it
    with pytest.raises(ValueError, match='too few neurons'):
        _run(script, project)


def test_script_needs_the_networks(project, networks, monkeypatch):
    _run(script, project)
    assert _tables(project) == ['suggested_neuron_ids.xlsx']
    assert 'Suggested IDs for 1 of 2' in (project.project_dir / 'log' / 'step_4_suggest_neuron_ids.log').read_text()
    monkeypatch.setattr(script, 'neuron_id_networks_path', lambda: None)
    with pytest.raises(ValueError, match='red_channel_networks'):
        _run(script, project)
    _run(script, project, networks_path=str(networks))
    assert len(_tables(project)) == 2


@pytest.mark.parametrize('config, expected', [(dict(neuron_id_paths=dict(red_channel_networks='/a/b.pt')), '/a/b.pt'),
                                              (dict(neuron_id_paths=dict(red_channel_networks=None)), None),
                                              (dict(neuron_id_paths=None), None), ({}, None)])
def test_path_of_the_networks(monkeypatch, config, expected):
    """Config files made before this step existed don't have this section"""
    monkeypatch.setattr(utils_hardcoded, 'load_hardcoded_neural_network_paths', lambda: config)
    assert neuron_id_networks_path() == expected


def test_activity_is_only_used_if_asked(project, networks, monkeypatch, tmp_path):
    used = []
    suggest = neuron_id_suggestions.suggest_neuron_ids

    def record(project_data, networks, num_volumes, min_confidence, patterns):
        used.append(patterns)
        table, *sides = suggest(project_data, networks)
        return (table if patterns is None else table.assign(**{'ID1 without activity': ['AVAR', '']}), *sides)

    monkeypatch.setattr(neuron_id_suggestions, 'suggest_neuron_ids', record)
    monkeypatch.setattr(neuron_id_suggestions, 'load_activity_patterns', lambda path: path)
    monkeypatch.setattr(script, 'neuron_id_activity_patterns_path', lambda: 'from the config file')
    _run(step_4, project)
    _run(script, project)
    assert used == [None, None]
    _run(script, project, use_activity=True)
    _run(script, project, use_activity=True, activity_patterns_path='from the user')
    assert used[2:] == ['from the config file', 'from the user']
    # It is visible in the file
    columns = [list(pd.read_excel(project.project_dir / '3-tracking' / name).columns) for name in
               ('suggested_neuron_ids.xlsx', 'suggested_neuron_ids-2.xlsx')]
    assert columns[1] == columns[0] + ['ID1 without activity']
    with pytest.raises(ValueError, match='use_activity=True'):
        _run(script, project, activity_patterns_path='from the user')
    monkeypatch.setattr(script, 'neuron_id_activity_patterns_path', lambda: None)
    with pytest.raises(ValueError, match='activity_patterns_path'):
        _run(script, project, use_activity=True)

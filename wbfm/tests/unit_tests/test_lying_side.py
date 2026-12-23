"""The side of the worm at the higher z planes, from the ventral cord; and the checks of the manual IDs and `ventral`"""
import importlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ruamel.yaml import YAML

from wbfm.tests.fixtures.synthetic_project import make_synthetic_project
from wbfm.utils.projects.finished_project_data import ProjectData
from wbfm.utils.projects.project_config_classes import ModularProjectConfig
from wbfm.utils.segmentation.util.utils_lying_side import (LyingSide, SideFromCord, find_lying_side,
                                                          find_side_from_cord, left_minus_right_depth)

UM_PER_PIXEL = np.array([1.5, 0.325, 0.325])


def make_worm(left_is_higher=True, bend=0., angle=0., cord=True, seed=0):
    """
    Nuclei (z, x, y) in um. Before the rotation, the worm points to -x (posterior is +x). As in our recordings, dorsal is
    then at +y if the left side is at the higher z planes, and at -y otherwise
    """
    rng = np.random.default_rng(seed)
    head = np.column_stack([rng.uniform(8, 25, 90), rng.normal(0, 11, 90), rng.uniform(-14, 14, 90)])
    nuclei = [head]
    s = np.arange(25, 150, 9.)
    if cord:
        nuclei.append(np.column_stack([rng.normal(16, 1, len(s)), s, rng.normal(-14, 0.7, len(s))]))
    # Lateral and dorsal cells of the body
    nuclei.append(np.column_stack([rng.choice([4, 28], 22), rng.uniform(25, 150, 22), rng.uniform(-7, 12, 22)]))
    zxy = np.vstack(nuclei)
    zxy[:, 2] *= 1 if left_is_higher else -1
    zxy[:, 2] += bend * np.maximum(zxy[:, 1], 0) ** 2
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    zxy[:, 1:] = zxy[:, 1:] @ np.array([[c, s], [-s, c]]) + 200
    return zxy


@pytest.mark.parametrize('angle', [0, 100, 215])
@pytest.mark.parametrize('bend', [0, 0.002, -0.002])
@pytest.mark.parametrize('side', ['left', 'right'])
def test_side_does_not_depend_on_the_pose(side, bend, angle):
    volumes = [make_worm(side == 'left', bend, angle, seed=seed) for seed in range(5)]
    result = find_side_from_cord(volumes)
    assert result.higher_side == side
    assert abs(result.score) > 0.5
    assert result.num_volumes == 5


def test_cannot_tell_without_ventral_cord():
    head_only = [make_worm(cord=False, seed=seed)[:90] for seed in range(5)]
    assert find_side_from_cord(head_only) == SideFromCord(None, 0., 0, 5)
    too_few_nuclei = [make_worm()[:10]]
    assert find_side_from_cord(too_few_nuclei) == SideFromCord(None, 0., 0, 0)
    assert find_side_from_cord([]).higher_side is None


def test_contradicting_volumes_give_no_side():
    volumes = [make_worm(side, seed=seed) for seed in range(3) for side in (True, False)]
    assert find_side_from_cord(volumes).higher_side is None


def test_pairs_of_manual_ids():
    ids = {'neuron_001': 'AVAL', 'neuron_002': 'AVAR',
           'neuron_003': 'SMDVL_', 'neuron_004': 'SMDVR?',  # Uncertain
           'neuron_005': 'RMEL', 'neuron_006': 'RMER',  # At nearly the same depth
           'neuron_007': 'BAGL', 'neuron_008': 'BAGR', 'neuron_009': 'BAGL',  # Given twice
           'neuron_010': 'AVL', 'neuron_011': 'AQR', 'neuron_012': 'RIML', 'neuron_013': 'VB02',
           'neuron_014': 'URXL', 'neuron_015': 'URXR', 'neuron_016': '',
           'neuron_017': 'AVFL', 'neuron_018': 'AVFR'}  # At the midline
    depth = {f'neuron_{i:03d}': float(i) for i in range(1, 19)}
    depth.update(neuron_001=20., neuron_002=5., neuron_003=4., neuron_004=11., neuron_015=np.nan, neuron_018=9.)
    assert left_minus_right_depth(ids, depth) == {'AVA': 15., 'SMDV': -7.}


@pytest.mark.parametrize('pairs, mirrored, wrong', [
    ({'AVA': 9, 'AVE': 8, 'RIV': 7}, False, []),
    ({'AVA': 9, 'AVE': 8, 'RIV': 7, 'SIAV': -6}, False, ['SIAV']),
    ({'AVA': -9, 'AVE': -8, 'RIV': -7, 'BAG': -9, 'SIAV': 6}, True, ['AVA', 'AVE', 'BAG', 'RIV']),
    ({'AVA': -9, 'AVE': -8, 'RIV': 7}, False, ['AVA', 'AVE']),  # Mixed, not mirrored
    ({'AVA': -9, 'AVE': -8}, None, ['AVA', 'AVE']),  # Not enough pairs
    ({}, None, []),
])
def test_check_of_manual_ids(pairs, mirrored, wrong):
    result = LyingSide(SideFromCord('left', 0.9, 20, 20), pairs)
    assert result.ids_look_mirrored is mirrored
    assert result.disagreeing_pairs == wrong
    assert any('mirrored' in w for w in result.warnings) == bool(mirrored)
    assert bool(result.warnings) == bool(wrong)
    # Without a side from the cord there is nothing to compare to
    unknown = LyingSide(SideFromCord(None, 0.1, 3, 20), pairs, ventral_setting='left')
    assert unknown.ids_look_mirrored is None and unknown.warnings == []


@pytest.mark.parametrize('setting, warn', [('left', True), ('right', False), (None, False)])
def test_check_of_ventral_setting(setting, warn):
    result = LyingSide(SideFromCord('right', -0.9, 20, 20), ventral_setting=setting)
    assert any('`ventral`' in w for w in result.warnings) == warn


@pytest.fixture
def worm_project(tmp_path):
    """A synthetic project in which the segmentation metadata, tracks and IDs are of a worm with the right side up"""
    sp = make_synthetic_project(tmp_path, num_frames=6)
    cfg = ModularProjectConfig(str(sp.project_config_fname))
    volume = make_worm(left_is_higher=False)
    metadata = {t: pd.DataFrame({'neuron_volume': 100, 'centroids': [tuple(c) for c in volume / UM_PER_PIXEL],
                                 'total_brightness': 1., 'label': np.arange(1, len(volume) + 1)}) for t in range(6)}
    pd.to_pickle(metadata, cfg.get_segmentation_config().resolve_relative_path_from_config('output_metadata'))

    tracking = cfg.get_tracking_config()
    fname = tracking.resolve_relative_path_from_config('final_3d_tracks_df')
    tracks = pd.read_hdf(fname)
    for i, neuron in enumerate(sp.neuron_names):
        tracks[(neuron, 'z')] = [2., 4.5][i % 2]  # Planes: 3.75 um apart
    tracks.to_hdf(fname, key='df_with_missing', mode='w')

    # Mirrored: the left neurons are at the higher z planes
    names = ['AVAR', 'AVAL', 'AVER', 'AVEL', 'RIVR', 'RIVL']
    excel = ProjectData.load_final_project_data(str(sp.project_config_fname)).get_default_manual_annotation_fname()
    Path(excel).parent.mkdir(exist_ok=True, parents=True)
    pd.DataFrame({'Neuron ID': sp.neuron_names, 'ID1': names, 'Certainty': 0}).to_excel(excel, index=False)
    return sp, Path(excel)


def _write_ventral(sp, ventral):
    from wbfm.utils.general.utils_hardcoded import default_raw_data_config
    YAML().dump(dict(default_raw_data_config(), ventral=ventral), sp.project_dir / 'behavior' / 'raw_data_config.yaml')


def test_script_writes_result_and_warnings(worm_project):
    sp, excel = worm_project
    _write_ventral(sp, 'left')
    before = excel.read_bytes()
    script = importlib.import_module('wbfm.scripts.postprocessing.1+find_lying_side')
    script.ex.run(config_updates=dict(project_path=str(sp.project_config_fname)))

    result = YAML(typ='safe').load(sp.project_dir / '1-segmentation' / 'lying_side.yaml')
    assert result['higher_side'] == 'right' and result['score'] < -0.5
    assert result['ventral_setting'] == 'left'
    assert result['ids_look_mirrored'] is True
    assert result['num_id_pairs'] == 3 and result['disagreeing_id_pairs'] == ['AVA', 'AVE', 'RIV']
    assert len(result['warnings']) == 2
    log = (sp.project_dir / 'log' / 'step_1_lying_side.log').read_text()
    assert all(warning in log for warning in result['warnings'])
    assert excel.read_bytes() == before


def test_default_ventral_is_not_a_setting(worm_project):
    """Without the raw data, the project returns hardcoded defaults"""
    sp, _ = worm_project
    project_data = ProjectData.load_final_project_data(str(sp.project_config_fname))
    assert find_lying_side(project_data).ventral_setting is None


def test_centroids_of_several_channels(worm_project):
    sp, _ = worm_project
    fname = sp.project_dir / '1-segmentation' / 'metadata.pickle'
    expected = find_lying_side(ProjectData.load_final_project_data(str(sp.project_config_fname))).cord
    metadata = pd.read_pickle(fname)
    for df in metadata.values():
        df['centroids'] = [np.column_stack([np.array(c) - 0.5, np.array(c) + 0.5]) for c in df['centroids']]
    pd.to_pickle(metadata, fname)
    cord = find_lying_side(ProjectData.load_final_project_data(str(sp.project_config_fname))).cord
    assert cord.higher_side == expected.higher_side == 'right'
    assert cord.score == pytest.approx(expected.score)


def test_error_does_not_stop_the_pipeline(worm_project, monkeypatch):
    from wbfm.utils.segmentation.util import utils_lying_side

    def fail(*args):
        raise KeyError('z')
    monkeypatch.setattr(utils_lying_side, 'find_lying_side', fail)
    sp, _ = worm_project
    utils_lying_side.find_lying_side_using_config(ModularProjectConfig(str(sp.project_config_fname)))
    result = YAML(typ='safe').load(sp.project_dir / '1-segmentation' / 'lying_side.yaml')
    assert result['higher_side'] is None
    assert len(result['warnings']) == 1 and "KeyError: 'z'" in result['warnings'][0]


def test_missing_metadata_gives_no_side(worm_project):
    sp, _ = worm_project
    (sp.project_dir / '1-segmentation' / 'metadata.pickle').unlink()
    result = find_lying_side(ProjectData.load_final_project_data(str(sp.project_config_fname)))
    assert result.cord == SideFromCord(None, 0., 0, 0)


@pytest.mark.parametrize('template', ['default', 'barlow_tracklets', 'non_equidistant_kymograph'])
def test_finished_project_only_runs_this_step(worm_project, monkeypatch, template):
    """For a project that finished before this step existed, the pipeline must not repeat the earlier steps"""
    snakemake = pytest.importorskip('snakemake')
    from wbfm.utils.general import utils_hardcoded
    sp, _ = worm_project
    monkeypatch.chdir(sp.project_dir / 'snakemake')
    package = Path(utils_hardcoded.__file__).parents[2]
    monkeypatch.setattr(utils_hardcoded, 'load_hardcoded_neural_network_paths',
                        lambda: YAML().load(package / 'utils' / 'projects' / 'wbfm_config.yaml'))
    if template != 'default':
        shipped = package / 'alternative_project_defaults' / template / 'pipeline.smk'
        Path('pipeline.smk').write_text(shipped.read_text())
    for name in ('all_matches.pickle', 'red_traces.h5', 'green_traces.h5', 'reindexed_masks.zarr.zip'):
        (sp.project_dir / '4-traces' / name).touch()
    if template == 'default':
        # A segmentation older than the config would be repeated by any rule that depends on it. (In the alternative
        # templates, the traces depend on it already)
        for path in (sp.project_dir / '1-segmentation').iterdir():
            os.utime(path, (1e9, 1e9))
    # Record the finished traces, as Snakemake would
    rule = 'extract_full_traces'
    assert snakemake.snakemake('pipeline.smk', targets=[rule], allowed_rules=[rule], forcerun=[rule], cores=1,
                               touch=True, no_hooks=True)

    def planned():
        messages = []
        # All rules are allowed here, to see if segmentation or tracking would be repeated
        assert snakemake.snakemake('pipeline.smk', targets=['traces'], cores=1, dryrun=True,
                                   log_handler=[messages.append])
        return sorted(m['name'] for m in messages if m['level'] == 'job_info')

    assert planned() == ['lying_side', 'traces']
    assert snakemake.snakemake('pipeline.smk', targets=['lying_side'], allowed_rules=['lying_side'], cores=1,
                               force_use_threads=True)
    assert YAML(typ='safe').load(sp.project_dir / '1-segmentation' / 'lying_side.yaml')['higher_side'] == 'right'
    assert planned() == []

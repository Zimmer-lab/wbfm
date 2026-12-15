import logging
import os
import stat
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from ruamel.yaml import YAML

import wbfm.utils.general.utils_laser_metadata as laser_metadata
from wbfm.utils.general.utils_laser_metadata import (RAW_DATA_CONFIG_KEY, NoLaserMetadataError,
                                                     laser_states_from_user_data,
                                                     summarize_laser_states, laser_states_to_config_entry,
                                                     laser_states_from_config_entry, stored_excitation_lasers,
                                                     write_laser_states_to_raw_data_config,
                                                     excitation_lasers_of_project, store_excitation_lasers_in_project)


def _user_data(obis_on=True, lbx5_on=False, lbx6_on=False, obis_power='27.000000'):
    s = lambda v: {'scalar': v, 'type': 'STRING'}
    return {
        'Obis laser source 3-Emission': s('ON' if obis_on else 'OFF'),
        'Obis laser source 3-Power set point': s(obis_power),
        'LBX laser source 5-Emission': s('ON' if lbx5_on else 'OFF'),
        'LBX laser source 5-Power set point': s('4.900000'),
        'LBX laser source 6-Emission': s('ON' if lbx6_on else 'OFF'),
        'Shutter 1-State': s('Open'),
    }


def test_states_table():
    df = laser_states_from_user_data(_user_data(lbx5_on=True))
    assert list(df.source) == ['LBX laser source 5', 'LBX laser source 6', 'Obis laser source 3']
    assert list(df.emission) == [True, False, True]
    assert df.power_set_point.iloc[2] == 27.0 and np.isnan(df.power_set_point.iloc[1])


def test_561_only_and_dual():
    one = summarize_laser_states(laser_states_from_user_data(_user_data()))
    assert one['lasers_on'] == [561] and one['unknown_sources_on'] == [] and one['constant']
    two = summarize_laser_states(laser_states_from_user_data(_user_data(lbx5_on=True)))
    assert two['lasers_on'] == [488, 561]


def test_unknown_source_is_reported():
    out = summarize_laser_states(laser_states_from_user_data(_user_data(lbx6_on=True)))
    assert out['lasers_on'] == [561] and out['unknown_sources_on'] == ['LBX laser source 6']


def _with_power(user_data, source, power):
    user_data[f'{source}-Power set point'] = {'scalar': power, 'type': 'STRING'}
    return user_data


def test_source_on_at_set_point_zero_is_off():
    # Known source: ON at 0 is off, ON at > 0 is on
    off = summarize_laser_states(laser_states_from_user_data(
        _with_power(_user_data(lbx5_on=True), 'LBX laser source 5', '0.000000')))
    assert off['lasers_on'] == [561]
    on = summarize_laser_states(laser_states_from_user_data(
        _with_power(_user_data(lbx5_on=True), 'LBX laser source 5', '0.100000')))
    assert on['lasers_on'] == [488, 561]
    # Unknown source at 0 (as LBX laser source 6 in the 2024-04 immobilized recording): not flagged
    quiet = summarize_laser_states(laser_states_from_user_data(
        _with_power(_user_data(lbx6_on=True), 'LBX laser source 6', '0.0')))
    assert quiet['unknown_sources_on'] == [] and quiet['lasers_on'] == [561]
    loud = summarize_laser_states(laser_states_from_user_data(
        _with_power(_user_data(lbx6_on=True), 'LBX laser source 6', '2.0')))
    assert loud['unknown_sources_on'] == ['LBX laser source 6']


def test_set_point_zero_kept_in_stored_entry():
    states = laser_states_from_user_data(_with_power(_user_data(lbx6_on=True), 'LBX laser source 6', '0.0'))
    lasers = summarize_laser_states(states)
    lasers['states'] = states
    entry = laser_states_to_config_entry(lasers)
    assert entry['unknown_sources_on'] == []
    # The raw device state is still stored, and reads back as off
    assert entry['sources']['LBX laser source 6'] == dict(wavelength_nm=None, emission=True, power_set_point=0.0)
    assert summarize_laser_states(laser_states_from_config_entry(entry))['unknown_sources_on'] == []


def test_change_during_recording_is_flagged():
    a = laser_states_from_user_data(_user_data()).assign(time=0)
    b = laser_states_from_user_data(_user_data(obis_power='20.0')).assign(time=100)
    assert not summarize_laser_states(pd.concat([a, b]))['constant']
    c = laser_states_from_user_data(_user_data()).assign(time=100)
    assert summarize_laser_states(pd.concat([a, c]))['constant']


# ---------------------------------------------------------------------------------------------------------------
# Storing the laser states with the project (behavior/raw_data_config.yaml)
# ---------------------------------------------------------------------------------------------------------------

RAW_CONFIG_TEXT = ("# Parameters\n\nnum_z_planes: 22\nflyback_saved: False\n#laser power in uW\nlaser_561: 260\n"
                   "laser_488: 985\nstrain: ZIM2165\n")


def _lasers(*volume_kwargs, times=None):
    """excitation_lasers-like output, for one _user_data(**kwargs) per sampled volume"""
    times = times or [100 * i for i in range(len(volume_kwargs))]
    states = pd.concat([laser_states_from_user_data(_user_data(**kw)).assign(time=t)
                        for t, kw in zip(times, volume_kwargs)], ignore_index=True)
    states = states[['time', 'source', 'emission', 'power_set_point']]
    out = summarize_laser_states(states)
    out['states'] = states
    return out


def _states_equal(a, b):
    key = ['time', 'source']
    a = a.sort_values(key).reset_index(drop=True)
    b = b.sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_dtype=False)


def test_config_entry_constant():
    lasers = _lasers(dict(lbx5_on=True), dict(lbx5_on=True), dict(lbx5_on=True), times=[0, 5, 9])
    entry = laser_states_to_config_entry(lasers, read_from='/raw/worm_Ch0')
    assert entry['lasers_on_nm'] == [488, 561] and entry['constant'] is True
    assert entry['sampled_volumes'] == [0, 5, 9] and entry['read_from'] == '/raw/worm_Ch0'
    assert entry['sources']['Obis laser source 3'] == dict(wavelength_nm=561, emission=True, power_set_point=27.0)
    # Unknown source: no wavelength; no power set point saved: null (not NaN, which is awkward in yaml)
    assert entry['sources']['LBX laser source 6'] == dict(wavelength_nm=None, emission=False, power_set_point=None)
    _states_equal(laser_states_from_config_entry(entry), lasers['states'])


def test_config_entry_changing_states_round_trip():
    lasers = _lasers(dict(), dict(obis_power='20.0', lbx5_on=True))
    entry = laser_states_to_config_entry(lasers)
    assert entry['constant'] is False and 'read_from' not in entry
    assert entry['sources']['Obis laser source 3']['power_set_point'] == [27.0, 20.0]
    assert entry['sources']['LBX laser source 5']['emission'] == [False, True]
    _states_equal(laser_states_from_config_entry(entry), lasers['states'])
    assert not summarize_laser_states(laser_states_from_config_entry(entry))['constant']


def _write_and_read(tmp_path, entry, text=RAW_CONFIG_TEXT):
    fname = tmp_path / 'raw_data_config.yaml'
    fname.write_text(text)
    write_laser_states_to_raw_data_config(fname, entry)
    return fname, fname.read_text()


def test_write_appends_and_keeps_experimenter_text(tmp_path):
    entry = laser_states_to_config_entry(_lasers(dict()), read_from='/raw/worm_Ch0')
    fname, text = _write_and_read(tmp_path, entry)
    # The experimenter's file is unchanged, including comments and the spelling of values
    assert text.startswith(RAW_CONFIG_TEXT)
    cfg = YAML().load(text)
    assert cfg['laser_561'] == 260 and cfg['laser_488'] == 985 and cfg['flyback_saved'] is False
    assert cfg[RAW_DATA_CONFIG_KEY]['lasers_on_nm'] == [561]
    _states_equal(laser_states_from_config_entry(cfg[RAW_DATA_CONFIG_KEY]), _lasers(dict())['states'])
    assert sorted(os.listdir(tmp_path)) == ['raw_data_config.yaml']  # No temporary file left


def test_write_replaces_existing_entry(tmp_path):
    fname, _ = _write_and_read(tmp_path, laser_states_to_config_entry(_lasers(dict())))
    write_laser_states_to_raw_data_config(fname, laser_states_to_config_entry(_lasers(dict(lbx5_on=True))))
    text = fname.read_text()
    assert text.count(RAW_DATA_CONFIG_KEY) == 1 and '#laser power in uW' in text
    cfg = YAML().load(text)
    assert cfg[RAW_DATA_CONFIG_KEY]['lasers_on_nm'] == [488, 561] and cfg['laser_561'] == 260


@pytest.mark.parametrize('text', ['', '{num_z_planes: 22, strain: ZIM2165}\n'])
def test_write_to_empty_or_flow_style_file(tmp_path, text):
    _, out = _write_and_read(tmp_path, laser_states_to_config_entry(_lasers(dict())), text=text)
    cfg = YAML().load(out)
    assert cfg[RAW_DATA_CONFIG_KEY]['lasers_on_nm'] == [561]
    if text:
        assert cfg['num_z_planes'] == 22


def test_write_refuses_non_mapping(tmp_path):
    with pytest.raises(ValueError, match='not a mapping'):
        _write_and_read(tmp_path, laser_states_to_config_entry(_lasers(dict())), text='- a\n- b\n')


class _FakeProjectConfig:
    """The subset of ModularProjectConfig used here: the local raw data config file, and the raw data folder"""

    def __init__(self, folder, raw_ndtiff=None, with_local_config=True):
        self.project_dir = str(folder)
        self.local = folder / 'raw_data_config.yaml'
        if with_local_config:
            self.local.write_text(RAW_CONFIG_TEXT)
        self.raw_ndtiff = raw_ndtiff

    def get_local_raw_data_config_filename(self):
        if not self.local.exists():
            raise FileNotFoundError(self.local)
        return str(self.local)

    def get_raw_data_config(self):
        # Like ModularProjectConfig: without a local file, a default config
        config = YAML().load(self.local.read_text()) if self.local.exists() else {'laser_561': 260}
        return SimpleNamespace(config=config)

    def get_raw_data_fname(self, red_not_green=True):
        return self.raw_ndtiff, False


@pytest.fixture
def fake_raw_reader(monkeypatch):
    """excitation_lasers that does not need NDTiff files; records the folders it was asked to read"""
    calls = []

    def fake(folder, laser_sources=None, n_samples=3):
        calls.append(str(folder))
        return _lasers(dict(), dict())
    monkeypatch.setattr(laser_metadata, 'excitation_lasers', fake)
    monkeypatch.setattr(laser_metadata, '_as_project_config', lambda cfg: cfg)
    return calls


def test_stored_excitation_lasers_missing(tmp_path):
    assert stored_excitation_lasers(_FakeProjectConfig(tmp_path)) is None
    assert stored_excitation_lasers(_FakeProjectConfig(tmp_path, with_local_config=False)) is None
    # Raw data config object without a config (as in synthetic stand-ins)
    assert stored_excitation_lasers(SimpleNamespace(get_raw_data_config=lambda: SimpleNamespace())) is None


def test_store_and_read_back_without_raw_data(tmp_path, fake_raw_reader):
    raw = tmp_path / 'worm_Ch0'
    raw.mkdir()
    cfg = _FakeProjectConfig(tmp_path, raw_ndtiff=str(raw))
    entry = store_excitation_lasers_in_project(cfg, dry_run=True)
    assert entry['lasers_on_nm'] == [561] and stored_excitation_lasers(cfg) is None  # dry run: nothing written
    entry = store_excitation_lasers_in_project(cfg)
    assert entry['read_from'] == str(raw) and fake_raw_reader == [str(raw)] * 2
    # Already stored: not read again unless overwrite
    assert store_excitation_lasers_in_project(cfg) is None and len(fake_raw_reader) == 2

    # The raw data is deleted: the stored copy is used
    raw.rmdir()
    out = excitation_lasers_of_project(cfg)
    assert out['stored'] is True and out['lasers_on'] == [561] and out['constant']
    assert out['read_from'] == str(raw) and len(fake_raw_reader) == 2
    # A different wavelength mapping is applied to the stored states
    assert excitation_lasers_of_project(cfg, laser_sources={'Obis laser source 3': 560})['lasers_on'] == [560]


def test_excitation_lasers_of_project_falls_back_to_raw(tmp_path, fake_raw_reader):
    raw = tmp_path / 'worm_Ch0'
    raw.mkdir()
    out = excitation_lasers_of_project(_FakeProjectConfig(tmp_path, raw_ndtiff=str(raw)))
    assert out['stored'] is False and fake_raw_reader == [str(raw)]
    # Neither stored nor raw data
    with pytest.raises(FileNotFoundError, match='NDTiff'):
        excitation_lasers_of_project(_FakeProjectConfig(tmp_path, raw_ndtiff=str(tmp_path / 'deleted')))


def test_store_needs_local_config(tmp_path, fake_raw_reader):
    with pytest.raises(FileNotFoundError):
        store_excitation_lasers_in_project(_FakeProjectConfig(tmp_path, raw_ndtiff=str(tmp_path),
                                                              with_local_config=False))


# Project creation


def test_creation_hook_stores_entry(tmp_path, fake_raw_reader):
    from wbfm.pipeline.project_initialization import _store_excitation_lasers_at_creation
    fname = tmp_path / 'raw_data_config.yaml'
    fname.write_text(RAW_CONFIG_TEXT)
    entry = _store_excitation_lasers_at_creation(str(fname), '/raw/worm_Ch0', is_btf=False)
    assert entry['lasers_on_nm'] == [561] and fake_raw_reader == ['/raw/worm_Ch0']
    assert YAML().load(fname.read_text())[RAW_DATA_CONFIG_KEY]['read_from'] == '/raw/worm_Ch0'


def test_creation_hook_skips_bigtiff_and_survives_errors(tmp_path, monkeypatch, caplog):
    from wbfm.pipeline.project_initialization import _store_excitation_lasers_at_creation
    fname = tmp_path / 'raw_data_config.yaml'
    fname.write_text(RAW_CONFIG_TEXT)

    def broken(*args, **kwargs):
        raise KeyError('UserData')
    monkeypatch.setattr(laser_metadata, 'excitation_lasers', broken)
    assert _store_excitation_lasers_at_creation(str(fname), '/raw/file.btf', is_btf=True) is None
    with caplog.at_level(logging.WARNING):
        assert _store_excitation_lasers_at_creation(str(fname), '/raw/worm_Ch0', is_btf=False) is None
    assert 'Could not store the excitation laser states' in caplog.text
    assert fname.read_text() == RAW_CONFIG_TEXT


# Review follow-ups


def _states(rows):
    return pd.DataFrame(rows, columns=['time', 'source', 'emission', 'power_set_point'])


def test_source_missing_from_some_volumes_stays_aligned():
    # LBX 5: OFF, not reported, ON
    rows = [(t, 'Obis laser source 3', True, 5.0) for t in (0, 1, 2)]
    rows += [(0, 'LBX laser source 5', False, 3.0), (2, 'LBX laser source 5', True, 3.0)]
    states = _states(rows)
    lasers = summarize_laser_states(states)
    lasers['states'] = states
    assert not lasers['constant']  # not observed in every volume
    entry = laser_states_to_config_entry(lasers)
    assert entry['sources']['LBX laser source 5']['emission'] == [False, None, True]
    assert entry['sources']['LBX laser source 5']['power_set_point'] == [3.0, None, 3.0]
    assert entry['sources']['Obis laser source 3'] == dict(wavelength_nm=561, emission=True, power_set_point=5.0)
    # Read back without the unreported volume, and the same summary
    _states_equal(laser_states_from_config_entry(entry), states)
    back = summarize_laser_states(laser_states_from_config_entry(entry))
    assert back['lasers_on'] == [488, 561] and not back['constant']


def test_source_missing_with_same_values_is_not_made_constant():
    # Same values where reported: still a list, so the missing volumes are not filled in
    rows = [(t, 'Obis laser source 3', True, 5.0) for t in (0, 1, 2)] + [(0, 'LBX laser source 5', True, 3.0)]
    states = _states(rows)
    lasers = summarize_laser_states(states)
    lasers['states'] = states
    entry = laser_states_to_config_entry(lasers)
    assert entry['sources']['LBX laser source 5']['emission'] == [True, None, None]
    _states_equal(laser_states_from_config_entry(entry), states)


def test_stored_list_of_wrong_length_is_an_error():
    entry = dict(sampled_volumes=[0, 1, 2], sources={'Obis laser source 3': dict(emission=[True, False])})
    with pytest.raises(ValueError, match='2 values for 3 sampled volumes'):
        laser_states_from_config_entry(entry)


def test_no_laser_states_in_metadata_is_not_stored(tmp_path, monkeypatch):
    empty = _states([])
    lasers = summarize_laser_states(empty)
    lasers['states'] = empty
    with pytest.raises(NoLaserMetadataError):
        laser_states_to_config_entry(lasers)

    # An existing entry is kept, also with overwrite
    monkeypatch.setattr(laser_metadata, '_as_project_config', lambda cfg: cfg)
    raw = tmp_path / 'worm_Ch0'
    raw.mkdir()
    cfg = _FakeProjectConfig(tmp_path, raw_ndtiff=str(raw))
    write_laser_states_to_raw_data_config(cfg.local, laser_states_to_config_entry(_lasers(dict())))
    before = cfg.local.read_text()
    monkeypatch.setattr(laser_metadata, 'excitation_lasers', lambda *a, **k: lasers)
    with pytest.raises(NoLaserMetadataError):
        store_excitation_lasers_in_project(cfg, overwrite=True)
    assert cfg.local.read_text() == before


def test_missing_raw_data_config_falls_back_to_raw(tmp_path, fake_raw_reader):
    # As ModularProjectConfig.get_raw_data_config without any config file: defaults, without a valid path
    from wbfm.utils.projects.project_config_classes import SubfolderConfigFile
    raw = tmp_path / 'worm_Ch0'
    raw.mkdir()
    cfg = _FakeProjectConfig(tmp_path, raw_ndtiff=str(raw), with_local_config=False)
    cfg.get_raw_data_config = lambda: SubfolderConfigFile(_self_path=None, _config={'laser_561': 260},
                                                          project_dir=str(tmp_path))
    assert stored_excitation_lasers(cfg) is None
    out = excitation_lasers_of_project(cfg)
    assert out['stored'] is False and out['lasers_on'] == [561]


def test_stored_wavelength_mapping_is_used(tmp_path):
    cfg = _FakeProjectConfig(tmp_path)
    states = laser_states_from_user_data(_user_data(lbx5_on=True))
    lasers = summarize_laser_states(states, {'Obis laser source 3': 560, 'LBX laser source 5': 490})
    lasers['states'] = states
    entry = laser_states_to_config_entry(lasers)
    assert entry['sources']['Obis laser source 3']['wavelength_nm'] == 560
    write_laser_states_to_raw_data_config(cfg.local, entry)
    out = stored_excitation_lasers(cfg)
    assert out['lasers_on'] == [490, 560]
    assert out['laser_sources'] == {'Obis laser source 3': 560, 'LBX laser source 5': 490}


def test_write_keeps_file_permissions(tmp_path):
    fname = tmp_path / 'raw_data_config.yaml'
    fname.write_text(RAW_CONFIG_TEXT)
    os.chmod(fname, 0o600)
    write_laser_states_to_raw_data_config(fname, laser_states_to_config_entry(_lasers(dict())))
    assert stat.S_IMODE(os.stat(fname).st_mode) == 0o600
    os.chmod(fname, 0o640)  # Replacing an existing entry (round-trip edit)
    write_laser_states_to_raw_data_config(fname, laser_states_to_config_entry(_lasers(dict(lbx5_on=True))))
    assert stat.S_IMODE(os.stat(fname).st_mode) == 0o640


def test_backfill_script_goes_on_after_a_failed_project(tmp_path, monkeypatch):
    import wbfm.scripts.hardcoded_protocols.fix_old_projects.store_laser_states_from_raw_folder as script
    for name in ('a_unreadable', 'b_good', 'c_no_metadata'):
        (tmp_path / name).mkdir()
        (tmp_path / name / 'project_config.yaml').write_text('project_dir: x\n')

    def fake_store(project_fname, overwrite=False, dry_run=False):
        name = os.path.basename(os.path.dirname(project_fname))
        if name == 'a_unreadable':
            raise Exception('Cannot find NDTiff index')  # what the ndtiff reader raises
        if name == 'c_no_metadata':
            raise NoLaserMetadataError('no laser device states')
        return laser_states_to_config_entry(_lasers(dict()))
    monkeypatch.setattr(script, 'store_excitation_lasers_in_project', fake_store)
    results = script.store_all(str(tmp_path), dry_run=True)
    assert results['a_unreadable'].startswith('FAILED') and 'Cannot find NDTiff index' in results['a_unreadable']
    assert results['b_good'].startswith('would store (lasers on: [561] nm')
    assert results['c_no_metadata'].startswith('skipped, nothing stored')


# Second review


ENTRY_561 = {'sampled_volumes': [0], 'sources': {
    'Obis laser source 3': {'wavelength_nm': 561, 'emission': True, 'power_set_point': 5.0}}}


def _template_project(tmp_path):
    """A real (empty) project folder, copied from the new-project template"""
    import shutil
    import wbfm
    project = tmp_path / 'proj'
    shutil.copytree(os.path.join(os.path.dirname(wbfm.__file__), 'new_project_defaults'), project)
    return project


def test_relative_project_path_finds_stored_entry(tmp_path, monkeypatch):
    project = _template_project(tmp_path)
    raw_config = project / 'behavior' / 'raw_data_config.yaml'
    raw_config.write_text(RAW_CONFIG_TEXT)
    write_laser_states_to_raw_data_config(raw_config, ENTRY_561)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(laser_metadata, 'excitation_lasers', lambda *a, **k: pytest.fail('raw data read'))
    out = excitation_lasers_of_project('proj/project_config.yaml')
    assert out['stored'] is True and out['lasers_on'] == [561]


def test_missing_behavior_and_raw_config_falls_back_to_raw(tmp_path, monkeypatch):
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    project = _template_project(tmp_path)
    os.remove(project / 'behavior' / 'behavior_config.yaml')
    cfg = ModularProjectConfig(str(project / 'project_config.yaml'), log_to_file=False)
    assert stored_excitation_lasers(cfg) is None  # Not an error
    monkeypatch.setattr(laser_metadata, 'raw_ndtiff_folder_of_project', lambda cfg: '/raw/worm_Ch0')
    monkeypatch.setattr(laser_metadata, 'excitation_lasers', lambda *a, **k: _lasers(dict()))
    out = excitation_lasers_of_project(str(project / 'project_config.yaml'))
    assert out['stored'] is False and out['lasers_on'] == [561]


def test_volume_without_laser_states_is_kept(tmp_path, monkeypatch):
    # Volume 1 has no laser states in its metadata at all; 0 and 2 agree
    rows = [(t, s, e, p) for t in (0, 2) for s, e, p in [('Obis laser source 3', True, 5.0),
                                                          ('LBX laser source 5', True, 3.0)]]
    states = _states(rows)
    monkeypatch.setattr(laser_metadata, 'read_laser_states',
                        lambda *a, return_times=False, **k: (states, [0, 1, 2]) if return_times else states)
    lasers = laser_metadata.excitation_lasers('/raw/worm_Ch0')
    assert lasers['sampled_volumes'] == [0, 1, 2] and not lasers['constant']
    entry = laser_states_to_config_entry(lasers)
    assert entry['sampled_volumes'] == [0, 1, 2] and entry['constant'] is False
    assert entry['sources']['Obis laser source 3']['emission'] == [True, None, True]

    cfg = _FakeProjectConfig(tmp_path)
    write_laser_states_to_raw_data_config(cfg.local, entry)
    out = stored_excitation_lasers(cfg)
    assert out['sampled_volumes'] == [0, 1, 2] and not out['constant'] and out['lasers_on'] == [488, 561]


@pytest.mark.parametrize('emission', ['false', 'OFF', 'on', 1])
def test_non_boolean_stored_emission_is_malformed(tmp_path, monkeypatch, caplog, emission):
    entry = {'sampled_volumes': [0], 'sources': {
        'LBX laser source 5': {'wavelength_nm': 488, 'emission': emission, 'power_set_point': 3.0},
        'Obis laser source 3': {'wavelength_nm': 561, 'emission': True, 'power_set_point': 5.0}}}
    with pytest.raises(ValueError, match='emission must be true or false'):
        laser_states_from_config_entry(entry)
    # Hand-edited into a project: a warning, and the raw data is read instead
    cfg = _FakeProjectConfig(tmp_path, raw_ndtiff=str(tmp_path))
    write_laser_states_to_raw_data_config(cfg.local, entry)
    with pytest.raises(ValueError):
        stored_excitation_lasers(cfg)
    monkeypatch.setattr(laser_metadata, '_as_project_config', lambda c: c)
    monkeypatch.setattr(laser_metadata, 'excitation_lasers', lambda *a, **k: _lasers(dict()))
    with caplog.at_level(logging.WARNING):
        out = excitation_lasers_of_project(cfg)
    assert out['stored'] is False and 'malformed' in caplog.text


def test_non_numeric_stored_power_is_malformed():
    entry = {'sampled_volumes': [0], 'sources': {
        'Obis laser source 3': {'wavelength_nm': 561, 'emission': True, 'power_set_point': 'high'}}}
    with pytest.raises(ValueError, match='power_set_point must be a number'):
        laser_states_from_config_entry(entry)


def test_entry_summary_uses_the_mapping_it_stores():
    # Summary made with the default mapping, entry written with a swapped one: the summary fields follow the entry
    lasers = _lasers(dict())  # Only the Obis source (slot 3) on
    swapped = {'Obis laser source 3': 488, 'LBX laser source 5': 561}
    entry = laser_states_to_config_entry(lasers, laser_sources=swapped)
    assert entry['lasers_on_nm'] == [488] and entry['sources']['Obis laser source 3']['wavelength_nm'] == 488
    back = summarize_laser_states(laser_states_from_config_entry(entry),
                                  laser_metadata.laser_sources_of_config_entry(entry))
    assert back['lasers_on'] == entry['lasers_on_nm']


def test_atomic_write_uses_a_unique_temp_file_and_cleans_up(tmp_path, monkeypatch):
    fname = tmp_path / 'raw_data_config.yaml'
    fname.write_text(RAW_CONFIG_TEXT)
    other = tmp_path / 'raw_data_config.yaml.tmp'  # e.g. another writer's file: not touched
    other.write_text('not mine')
    write_laser_states_to_raw_data_config(fname, ENTRY_561)
    assert other.read_text() == 'not mine'
    assert sorted(os.listdir(tmp_path)) == ['raw_data_config.yaml', 'raw_data_config.yaml.tmp']

    # A failure before the replace: the original is unchanged and the temporary file removed
    before = fname.read_text()

    def broken(*args, **kwargs):
        raise OSError('disk full')
    monkeypatch.setattr(laser_metadata.shutil, 'copymode', broken)
    with pytest.raises(OSError, match='disk full'):
        write_laser_states_to_raw_data_config(fname, laser_states_to_config_entry(_lasers(dict(lbx5_on=True))))
    assert fname.read_text() == before
    assert sorted(os.listdir(tmp_path)) == ['raw_data_config.yaml', 'raw_data_config.yaml.tmp']


# Third review


@pytest.fixture
def five_volume_ndtiff(tmp_path, monkeypatch):
    """488 nm is on only at volume 1, missed by the default samples 0, 2, 4."""
    import ndtiff

    class FakeDataset:
        axes = {'time': range(5), 'z': [0, 1]}

        def read_metadata(self, time, **kwargs):
            return {'UserData': _user_data(lbx5_on=time == 1)}

    monkeypatch.setattr(ndtiff, 'Dataset', lambda folder: FakeDataset())
    raw = tmp_path / 'worm_Ch0'
    raw.mkdir()
    return raw


def test_explicit_sampling_reads_raw_data_if_available(tmp_path, five_volume_ndtiff, monkeypatch, caplog):
    cfg = _FakeProjectConfig(tmp_path, raw_ndtiff=str(five_volume_ndtiff))
    monkeypatch.setattr(laser_metadata, '_as_project_config', lambda c: c)
    entry = store_excitation_lasers_in_project(cfg)
    assert entry['sampled_volumes'] == [0, 2, 4] and entry['lasers_on_nm'] == [561]
    for n_samples in (None, 2, 3):
        assert excitation_lasers_of_project(cfg, n_samples=n_samples)['stored'] is True

    out = excitation_lasers_of_project(cfg, n_samples=5)
    assert out['stored'] is False and out['sampled_volumes'] == [0, 1, 2, 3, 4]
    assert out['lasers_on'] == [488, 561]

    # A denser read leaves the stored copy intact, including after raw data deletion.
    cfg.raw_ndtiff = None
    with caplog.at_level(logging.WARNING):
        out = excitation_lasers_of_project(cfg, n_samples=5)
    assert out['stored'] is True and out['sampled_volumes'] == [0, 2, 4]
    assert '5 volumes' in caplog.text and 'Using the stored laser states from 3 sampled volumes' in caplog.text


def test_relative_project_config_object_finds_stored_entry(tmp_path, monkeypatch, five_volume_ndtiff):
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    project = _template_project(tmp_path)
    raw_config = project / 'behavior' / 'raw_data_config.yaml'
    raw_config.write_text(RAW_CONFIG_TEXT)
    write_laser_states_to_raw_data_config(raw_config, ENTRY_561)
    monkeypatch.chdir(tmp_path)
    cfg = ModularProjectConfig('proj/project_config.yaml', log_to_file=False)
    out = excitation_lasers_of_project(cfg)
    assert out['stored'] is True and out['lasers_on'] == [561]
    assert stored_excitation_lasers(cfg)['stored'] is True  # NWB uses this directly
    cfg.config['red_fname'] = str(five_volume_ndtiff)  # Preserve in-memory changes
    assert excitation_lasers_of_project(cfg, n_samples=5)['lasers_on'] == [488, 561]


@pytest.mark.parametrize('entry', [
    'not a mapping',
    {'sampled_volumes': [0], 'sources': 'not a mapping'},
    {'sampled_volumes': 5, 'sources': ENTRY_561['sources']},
    {'sampled_volumes': ['a'], 'sources': ENTRY_561['sources']},
    {'sampled_volumes': [], 'sources': ENTRY_561['sources']},
    {'sampled_volumes': [0], 'sources': {}},  # No device states
    {'sampled_volumes': [0, 1], 'sources': {'Obis laser source 3': {'emission': [None, None]}}},
], ids=['entry', 'sources', 'scalar_volumes', 'string_volumes', 'empty_volumes', 'empty', 'all_unreported'])
def test_malformed_stored_entry_falls_back_to_raw(tmp_path, fake_raw_reader, caplog, entry):
    cfg = _FakeProjectConfig(tmp_path, raw_ndtiff=str(tmp_path))
    cfg.get_raw_data_config = lambda: SimpleNamespace(config={RAW_DATA_CONFIG_KEY: entry})
    with pytest.raises(ValueError):
        stored_excitation_lasers(cfg)
    with caplog.at_level(logging.WARNING):
        assert excitation_lasers_of_project(cfg)['stored'] is False
    assert fake_raw_reader == [str(tmp_path)] and 'malformed' in caplog.text


def test_read_laser_states_with_a_one_shot_iterable(five_volume_ndtiff):
    states, times = laser_metadata.read_laser_states(five_volume_ndtiff, times=iter([0, 2]), return_times=True)
    assert times == [0, 2] and sorted(states.time.unique()) == [0, 2]

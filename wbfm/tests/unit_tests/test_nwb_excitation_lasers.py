"""
NWB export of the excitation lasers stored with a project (behavior/raw_data_config.yaml, see utils_laser_metadata).

Uses the synthetic stand-in project of test_single_channel_nwb; no cluster data.
"""
import logging
from datetime import datetime, timezone
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from pynwb import NWBFile

import wbfm.utils.nwb.utils_nwb_export as nwb_export
from wbfm.tests.unit_tests.test_laser_metadata import _lasers
from wbfm.tests.unit_tests.test_single_channel_nwb import _FakeProjectData, _load, _close, full_export  # noqa: F401
from wbfm.utils.general.utils_laser_metadata import RAW_DATA_CONFIG_KEY
from wbfm.utils.nwb.utils_nwb_export import nwb_using_project_data, zimmer_excitation_optics

DEFAULT_ORDER = ['561.0-617.0-73.0m', '488.0-525.0-50.0m']
DEFAULT_VOLUME_DESCRIPTION = 'Imaging plane used to acquire calcium imaging data'


def _entry(lbx5_on=True, lbx6_on=False, lbx5_power=5.6, lbx6_power=0.0):
    # lasers_on_nm / unknown_sources_on are only for human readers; they are recomputed from 'sources' when read
    return {
        'lasers_on_nm': [488, 561] if lbx5_on else [561],
        'unknown_sources_on': ['LBX laser source 6'] if lbx6_on else [],
        'constant': True,
        'sampled_volumes': [0, 3, 5],
        'sources': {
            'LBX laser source 5': {'wavelength_nm': 488, 'emission': lbx5_on, 'power_set_point': lbx5_power},
            'LBX laser source 6': {'wavelength_nm': None, 'emission': lbx6_on, 'power_set_point': lbx6_power},
            'Obis laser source 3': {'wavelength_nm': 561, 'emission': True, 'power_set_point': 30.0},
        },
        'read_from': '/raw/worm_Ch0',
    }


def _project(single_channel=False, entry=None):
    project = _FakeProjectData(single_channel=single_channel)
    config = {'strain': 'ZIM2165'}
    if entry is not None:
        config[RAW_DATA_CONFIG_KEY] = entry
    project.project_config.get_raw_data_config = lambda: SimpleNamespace(has_valid_self_path=False, config=config)
    return project


def _optics(fname):
    """session description, imaging volume description, channel order, and {channel: (excitation, description)}"""
    with h5py.File(fname, 'r') as f:
        volume = f['general/optophysiology/CalciumImVol']
        channels = {k: (float(volume[k]['excitation_lambda'][()]), volume[k]['description'][()].decode())
                    for k in volume if isinstance(volume[k], h5py.Group)
                    and volume[k].attrs.get('neurodata_type') == 'OpticalChannelPlus'}
        order = list(f['processing/CalciumActivity/order_optical_channels/channels'][:].astype(str))
        comments = None
        for name in ('CalciumImageSeries', 'RawCalciumImageSeries'):
            if name in f['acquisition']:
                comments = f['acquisition'][name].attrs['comments']
        return (f['session_description'][()].decode(), volume['description'][()].decode(), order, channels,
                comments)


def _default_channels():
    return {'mScarlet': (561.0, 'mScarlet channel, 561.0 nm excitation, 617.0/73.0 nm emission; '
                                'emission filter Chroma ET 617.0/73.0'),
            'GFP-GCaMP': (488.0, 'GFP-GCaMP channel, 488.0 nm excitation, 525.0/50.0 nm emission; '
                                 'emission filter Chroma ET 525.0/50.0')}


def test_without_stored_lasers_optics_unchanged_and_noted(tmp_path, full_export):
    fname = full_export(_project(), tmp_path)
    session, volume, order, channels, comments = _optics(fname)
    assert order == DEFAULT_ORDER and channels == _default_channels()
    assert volume == DEFAULT_VOLUME_DESCRIPTION
    assert comments == "GFP-GCaMP channel is the GCaMP signal, mScarlet is the reference signal"
    assert session.startswith('Add a description for the experiment/session')
    assert 'Excitation lasers: not recorded' in session and '561 nm for mScarlet, 488 nm for GFP-GCaMP' in session


def test_both_lasers_on_optics_unchanged_and_described(tmp_path, full_export):
    fname = full_export(_project(entry=_entry(lbx6_on=True, lbx6_power=1.5)), tmp_path)
    session, volume, order, channels, comments = _optics(fname)
    assert order == DEFAULT_ORDER and channels == _default_channels()
    assert comments == "GFP-GCaMP channel is the GCaMP signal, mScarlet is the reference signal"
    for text in (session, volume):
        assert 'Excitation lasers on (Micro-Manager device states in the raw NDTiff metadata, at 3 volumes' in text
        assert ': 488 and 561 nm.' in text
        assert '488 nm (LBX laser source 5) 5.6, 561 nm (Obis laser source 3) 30' in text
        assert 'Also on, with unknown wavelength: LBX laser source 6.' in text
        assert 'was off' not in text and 'not recorded' not in text
    assert volume.startswith(DEFAULT_VOLUME_DESCRIPTION)


def test_561_only_green_channel_has_561_excitation(tmp_path, full_export):
    fname = full_export(_project(entry=_entry(lbx5_on=False)), tmp_path)
    session, volume, order, channels, comments = _optics(fname)
    # The red channel is unchanged; the green channel was excited at 561 nm, not 488 nm
    assert order == ['561.0-617.0-73.0m', '561.0-525.0-50.0m']
    assert channels['mScarlet'] == _default_channels()['mScarlet']
    excitation, description = channels['GFP-GCaMP']
    assert excitation == 561.0
    assert 'the 488 nm laser was off in this recording (excitation: 561 nm), so GFP-GCaMP was not excited' \
        in description
    assert '488.0 nm excitation' not in description
    for text in (session, volume):
        assert ': 561 nm.' in text and 'LBX laser source 5' not in text
        assert 'The 488 nm laser was off, so GFP-GCaMP was not excited' in text
    assert 'the excitation laser of GFP-GCaMP was off' in comments


def test_sources_on_at_set_point_zero_count_as_off(tmp_path, full_export):
    # The unknown source at 0 is not mentioned, and the 488 nm source at 0 makes the green channel 561 nm excited
    fname = full_export(_project(entry=_entry(lbx6_on=True, lbx5_power=0.0)), tmp_path)
    session, volume, order, channels, _ = _optics(fname)
    assert order == ['561.0-617.0-73.0m', '561.0-525.0-50.0m'] and channels['GFP-GCaMP'][0] == 561.0
    for text in (session, volume):
        assert ': 561 nm.' in text and 'LBX laser source' not in text and 'unknown wavelength' not in text
        assert 'The 488 nm laser was off' in text

    # Unknown source at 0 next to both lasers: optics and text as without it
    (tmp_path / 'both').mkdir()
    fname = full_export(_project(entry=_entry(lbx6_on=True)), tmp_path / 'both')
    session, _, order, channels, _ = _optics(fname)
    assert order == DEFAULT_ORDER and channels == _default_channels()
    assert ': 488 and 561 nm.' in session and 'LBX laser source 6' not in session


@pytest.mark.parametrize('single_channel', [False, True])
def test_raw_only_export_uses_stored_lasers(tmp_path, monkeypatch, single_channel):
    monkeypatch.setattr(nwb_export, 'check_all_needed_data_for_step', lambda *args, **kwargs: False)
    project = _project(single_channel=single_channel, entry=_entry(lbx5_on=False))
    _, fname = nwb_using_project_data(project, include_image_data=True, output_folder=str(tmp_path))
    session, volume, order, channels, comments = _optics(fname)
    assert order[-1] == '561.0-525.0-50.0m' and channels['GFP-GCaMP'][0] == 561.0
    assert len(order) == (1 if single_channel else 2)
    assert 'The 488 nm laser was off' in session and 'was off' in comments

    loaded = _load(fname)
    try:
        assert loaded.is_single_channel == single_channel
    finally:
        _close(loaded)


def test_unreadable_stored_lasers_export_as_not_recorded(tmp_path, full_export):
    # e.g. a hand-edited entry
    fname = full_export(_project(entry={'sources': 'not a mapping'}), tmp_path)
    session, _, order, _, _ = _optics(fname)
    assert order == DEFAULT_ORDER and 'Excitation lasers: not recorded' in session


def test_excitation_optics_without_known_lasers():
    # Only an unknown source is on: neither channel's laser, and the actual wavelength is unknown (NaN)
    lasers = _lasers(dict(obis_on=False, lbx6_on=True))
    channel_metadata, note, off = zimmer_excitation_optics(['red', 'green'], lasers)
    assert off == ['red', 'green']
    assert all(wave.startswith('nan-') for _, _, wave in channel_metadata)
    assert 'none of the known lasers' in note and 'LBX laser source 6' in note
    # Non-constant states are flagged
    changing = _lasers(dict(lbx5_on=True), dict(lbx5_on=True, obis_power='20.0'))
    channel_metadata, note, off = zimmer_excitation_optics(['red', 'green'], changing)
    assert channel_metadata is None and off == []
    assert 'not the same in all sampled volumes' in note and '561 nm (Obis laser source 3) 27/20' in note
    # The NaN wavelengths are written as such
    nwbfile = NWBFile(session_description='t', identifier='t', session_start_time=datetime(2024, 1, 1, tzinfo=timezone.utc))
    volume, _ = nwb_export.build_optical_channel_objects(
        nwbfile.create_device(name='d'), [0.3, 0.3, 1.5], ['red', 'green'],
        channel_metadata=zimmer_excitation_optics(['red', 'green'], lasers)[0])
    assert all(np.isnan(c.excitation_lambda) for c in volume.optical_channel_plus)


def _summary(user_data, laser_sources=None):
    from wbfm.utils.general.utils_laser_metadata import laser_states_from_user_data, summarize_laser_states
    states = laser_states_from_user_data(user_data)
    lasers = summarize_laser_states(states, laser_sources)
    lasers['states'] = states
    return lasers


def test_unreported_laser_is_not_taken_as_off(tmp_path, full_export):
    from wbfm.tests.unit_tests.test_laser_metadata import _user_data
    # Only the 561 nm source is in the metadata: the 488 nm state is unknown, not off
    user_data = {k: v for k, v in _user_data().items() if not k.startswith('LBX laser source 5')}
    channel_metadata, note, off = zimmer_excitation_optics(['red', 'green'], _summary(user_data))
    assert channel_metadata is None and off == []
    assert 'The state of the 488 nm laser is not in the metadata' in note and 'was off' not in note

    # Same in a full export of a stored entry without the 488 nm source
    entry = _entry(lbx5_on=False)
    del entry['sources']['LBX laser source 5']
    fname = full_export(_project(entry=entry), tmp_path)
    session, _, order, channels, _ = _optics(fname)
    assert order == DEFAULT_ORDER and channels == _default_channels()
    assert 'The state of the 488 nm laser is not in the metadata' in session and 'was off' not in session


def test_unknown_source_on_leaves_the_excitation_unknown(tmp_path, full_export):
    # 561 nm on, 488 nm off, and a source of unknown wavelength on: the green channel's excitation is unknown
    fname = full_export(_project(entry=_entry(lbx5_on=False, lbx6_on=True, lbx6_power=1.5)), tmp_path)
    session, _, order, channels, _ = _optics(fname)
    assert order[0] == '561.0-617.0-73.0m' and order[1] == 'nan-525.0-50.0m'
    assert channels['mScarlet'][0] == 561.0 and np.isnan(channels['GFP-GCaMP'][0])
    assert '(excitation: unknown)' in channels['GFP-GCaMP'][1]
    assert 'Also on, with unknown wavelength: LBX laser source 6.' in session


def test_wavelength_mapping_is_used_consistently():
    from wbfm.tests.unit_tests.test_laser_metadata import _user_data
    # A setup where slot 3 is the 488 nm laser and slot 5 the 561 nm one (only slot 3 on)
    mapping = {'Obis laser source 3': 488, 'LBX laser source 5': 561}
    channel_metadata, note, off = zimmer_excitation_optics(['red', 'green'], _summary(_user_data(), mapping))
    assert ': 488 nm.' in note and '488 nm (Obis laser source 3) 27' in note and '561 nm (Obis' not in note
    assert off == ['red'] and 'The 561 nm laser was off' in note
    assert [wave for _, _, wave in channel_metadata] == ['488.0-617.0-73.0m', '488.0-525.0-50.0m']

    # The mapping stored with a project's entry (wavelength_nm) is the one used in the export
    entry = _entry(lbx5_on=False)
    entry['sources']['Obis laser source 3']['wavelength_nm'] = 488
    entry['sources']['LBX laser source 5']['wavelength_nm'] = 561
    from wbfm.utils.nwb.utils_nwb_export import _stored_excitation_lasers_or_none
    lasers = _stored_excitation_lasers_or_none(_project(entry=entry))
    assert lasers['lasers_on'] == [488] and lasers['laser_sources']['Obis laser source 3'] == 488
    assert '488 nm (Obis laser source 3) 30' in zimmer_excitation_optics(['red', 'green'], lasers)[1]


def test_empty_wavelength_mapping_is_not_replaced_by_the_default():
    from wbfm.tests.unit_tests.test_laser_metadata import _user_data
    # No source has a known wavelength: the Obis source is an unknown source, and no laser is called off
    lasers = _summary(_user_data(), laser_sources={})
    assert lasers['laser_sources'] == {} and lasers['unknown_sources_on'] == ['Obis laser source 3']
    channel_metadata, note, off = zimmer_excitation_optics(['red', 'green'], lasers)
    assert channel_metadata is None and off == []
    assert 'Also on, with unknown wavelength: Obis laser source 3.' in note
    assert '561 nm (Obis' not in note and 'was off' not in note
    assert 'The state of the 561 nm laser is not in the metadata' in note

    # The same from a stored entry whose wavelengths are all null
    entry = _entry()
    for source in entry['sources'].values():
        source['wavelength_nm'] = None
    from wbfm.utils.nwb.utils_nwb_export import _stored_excitation_lasers_or_none
    stored = _stored_excitation_lasers_or_none(_project(entry=entry))
    assert stored['laser_sources'] == {} and stored['lasers_on'] == []
    assert 'was off' not in zimmer_excitation_optics(['red', 'green'], stored)[1]


def test_hand_edited_string_emission_exports_as_not_recorded(tmp_path, full_export):
    entry = _entry(lbx5_on=False)
    entry['sources']['LBX laser source 5']['emission'] = 'false'  # e.g. typed by hand; would read as on
    fname = full_export(_project(entry=entry), tmp_path)
    session, _, order, channels, _ = _optics(fname)
    assert order == DEFAULT_ORDER and channels == _default_channels()
    assert 'Excitation lasers: not recorded' in session


def test_note_counts_volumes_without_laser_states():
    lasers = _lasers(dict(lbx5_on=True))
    lasers['sampled_volumes'] = [0, 100, 200]  # Only volume 0 had laser states
    note = zimmer_excitation_optics(['red', 'green'], lasers)[1]
    assert 'at 3 volumes sampled' in note


# Third review


def test_laser_reported_off_in_only_some_volumes_is_not_taken_as_off(tmp_path, full_export):
    entry = _entry(lbx5_on=False)
    entry['sources']['LBX laser source 5']['emission'] = [False, None, None]
    entry['sources']['LBX laser source 5']['power_set_point'] = [5.6, None, None]
    fname = full_export(_project(entry=entry), tmp_path)
    session, volume, order, channels, comments = _optics(fname)
    assert order == DEFAULT_ORDER and channels == _default_channels()
    for text in (session, volume):
        assert 'The state of the 488 nm laser is incomplete' in text
        assert 'was off' not in text and 'was not excited' not in text
    assert 'was off' not in comments


def test_off_observations_from_distinct_sources_do_not_fill_each_others_gaps():
    entry = _entry(lbx5_on=False)
    entry['sources']['LBX laser source 5']['emission'] = [False, None, None]
    entry['sources']['second source'] = {'wavelength_nm': 488, 'emission': [None, False, False]}
    lasers = nwb_export._stored_excitation_lasers_or_none(_project(entry=entry))
    channel_metadata, note, off = zimmer_excitation_optics(['red', 'green'], lasers)
    assert channel_metadata is None and off == []
    assert '488 nm laser is incomplete' in note


def test_single_channel_with_laser_off_still_warns(tmp_path, full_export, caplog):
    with caplog.at_level(logging.WARNING):
        fname = full_export(_project(single_channel=True, entry=_entry(lbx5_on=False)), tmp_path)
    assert _optics(fname)[3]['GFP-GCaMP'][0] == 561.0
    assert 'Single-channel NWB export assumes GFP-GCaMP and its emission filter' in caplog.text
    assert '488 nm excitation' not in caplog.text

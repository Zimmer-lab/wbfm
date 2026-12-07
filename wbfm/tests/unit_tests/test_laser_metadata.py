import numpy as np
import pandas as pd

from wbfm.utils.general.utils_laser_metadata import laser_states_from_user_data, summarize_laser_states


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


def test_change_during_recording_is_flagged():
    a = laser_states_from_user_data(_user_data()).assign(time=0)
    b = laser_states_from_user_data(_user_data(obis_power='20.0')).assign(time=100)
    assert not summarize_laser_states(pd.concat([a, b]))['constant']
    c = laser_states_from_user_data(_user_data()).assign(time=100)
    assert summarize_laser_states(pd.concat([a, c]))['constant']

"""
Which excitation lasers were on in a recording, from the Micro-Manager device states saved in the raw NDTiff metadata.

Two camera channels (Ch0 / Ch1) do not mean that both colors were excited: a camera records whatever reaches it. The
device states (image metadata 'UserData') tell which laser sources were emitting, and at which power set point.

The metadata names the laser sources by their slot in the laser combiner, not by wavelength. LASER_SOURCES maps them
for the Zimmer lab CMOS / EMCCD setup (Oxxius combiner), checked on the 2026-11 recordings
(/lisc/.../yadav/pinky_first_trial): the OBIS source in slot 3 is the 561 nm laser (its power set point equals the
"L.." number in every folder name, and it is on in all recordings), and the LBX source in slot 5 is the 488 nm laser
(on exactly in the recordings the experimenter listed as 561 + 488 nm, off in all 561-only ones). Pass another mapping
for a different setup.

Example:
    excitation_lasers('/path/to/raw/worm_folder/worm_Ch0')
    -> {'lasers_on': [488, 561], 'unknown_sources_on': [], 'constant': True,
        'states': DataFrame (one row per source and sampled volume: emission, power set point)}
"""
import contextlib
import io
import logging
from pathlib import Path
from typing import Dict, Iterable, Optional, Union

import numpy as np
import pandas as pd

LASER_SOURCES = {'Obis laser source 3': 561, 'LBX laser source 5': 488}


def laser_states_from_user_data(user_data: dict) -> pd.DataFrame:
    """
    One row per laser source in a Micro-Manager 'UserData' dict (device properties of one image): the source name,
    whether it is emitting ('<source>-Emission' == 'ON') and its power set point (NaN if not saved).
    """
    def scalar(key):
        v = user_data.get(key)
        return v.get('scalar') if isinstance(v, dict) else v
    sources = sorted({k[:-len('-Emission')] for k in user_data if k.endswith('-Emission')})
    rows = []
    for s in sources:
        power = scalar(f'{s}-Power set point')
        try:
            power = float(power)
        except (TypeError, ValueError):
            power = np.nan
        rows.append(dict(source=s, emission=str(scalar(f'{s}-Emission')).upper() == 'ON', power_set_point=power))
    return pd.DataFrame(rows, columns=['source', 'emission', 'power_set_point'])


def summarize_laser_states(states: pd.DataFrame, laser_sources: Dict[str, int] = None) -> dict:
    """
    From laser_states_from_user_data rows (with a 'time' column when several volumes were sampled): the wavelengths
    whose source is on in any sampled volume, sources that are on but not in laser_sources, and whether the states
    (emission and power) are the same in all sampled volumes.
    """
    laser_sources = LASER_SOURCES if laser_sources is None else laser_sources
    on = states[states.emission]
    lasers_on = sorted({laser_sources[s] for s in on.source if s in laser_sources})
    unknown = sorted({s for s in on.source if s not in laser_sources})
    constant = True
    if 'time' in states and states.time.nunique() > 1:
        per_source = states.groupby('source')[['emission', 'power_set_point']].nunique(dropna=False)
        constant = bool((per_source <= 1).all().all())
    return dict(lasers_on=lasers_on, unknown_sources_on=unknown, constant=constant)


def read_laser_states(ndtiff_folder: Union[str, Path], times: Optional[Iterable[int]] = None,
                      n_samples: int = 3) -> pd.DataFrame:
    """
    Laser states saved with the raw NDTiff recording in ndtiff_folder (a channel folder, e.g. ..._Ch0), at the given
    volumes (default: n_samples volumes spread over the recording, including the first and last). Reads only the
    metadata of the first plane of each sampled volume.
    """
    from ndtiff import Dataset
    with contextlib.redirect_stdout(io.StringIO()):   # the reader prints its indexing progress
        d = Dataset(str(ndtiff_folder))
    axes = d.axes
    all_times = sorted(axes['time'])
    if times is None:
        idx = np.unique(np.linspace(0, len(all_times) - 1, max(n_samples, 1)).round().astype(int))
        times = [all_times[i] for i in idx]
    other = {k: min(v) for k, v in axes.items() if k != 'time' and len(v)}
    out = []
    for t in times:
        md = d.read_metadata(time=t, **other)
        df = laser_states_from_user_data(md.get('UserData', {}))
        df.insert(0, 'time', t)
        out.append(df)
    if hasattr(d, 'close'):
        d.close()
    return pd.concat(out, ignore_index=True)


def excitation_lasers(ndtiff_folder: Union[str, Path], laser_sources: Dict[str, int] = None,
                      n_samples: int = 3) -> dict:
    """
    Which excitation lasers were on in the recording in ndtiff_folder (see the module docstring). Returns a dict with
    'lasers_on' (wavelengths in nm), 'unknown_sources_on' (sources on but not in laser_sources), 'constant' (same
    states in all sampled volumes) and 'states' (the per-source table).
    """
    states = read_laser_states(ndtiff_folder, n_samples=n_samples)
    out = summarize_laser_states(states, laser_sources)
    if not out['constant']:
        logging.warning(f"Laser states change during the recording {ndtiff_folder}; see the 'states' table")
    if out['unknown_sources_on']:
        logging.warning(f"Laser sources on that are not in the wavelength mapping: {out['unknown_sources_on']}")
    out['states'] = states
    return out


def excitation_lasers_of_project(project_config, laser_sources: Dict[str, int] = None, n_samples: int = 3) -> dict:
    """excitation_lasers for the raw (red channel) data of a project; project_config: path or ModularProjectConfig."""
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    cfg = project_config if isinstance(project_config, ModularProjectConfig) else ModularProjectConfig(str(project_config))
    fname, is_btf = cfg.get_raw_data_fname(red_not_green=True)
    if fname is None or is_btf:
        raise FileNotFoundError(f"No raw NDTiff folder found for {cfg.project_dir} (laser states are only saved "
                                f"in NDTiff metadata)")
    return excitation_lasers(fname, laser_sources=laser_sources, n_samples=n_samples)

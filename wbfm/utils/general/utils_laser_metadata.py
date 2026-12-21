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

The raw data may be deleted once a project is finished, so project creation also stores the laser states in the
project's behavior/raw_data_config.yaml, under RAW_DATA_CONFIG_KEY (format: laser_states_to_config_entry).
excitation_lasers_of_project prefers that stored copy unless denser sampling is requested. For projects
created before this was stored: store_excitation_lasers_in_project (needs the raw data).
"""
import contextlib
import io
import logging
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import Dict, Iterable, Optional, Union

import numpy as np
import pandas as pd

LASER_SOURCES = {'Obis laser source 3': 561, 'LBX laser source 5': 488}
# Key in the project's behavior/raw_data_config.yaml. The experimenter's own laser_561 / laser_488 entries (power at
# the sample in uW) are a different quantity and are never changed
RAW_DATA_CONFIG_KEY = 'excitation_lasers_metadata'


class NoLaserMetadataError(ValueError):
    """The raw metadata has no laser device states at all (not the same as all lasers off)"""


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


def emitting(states: pd.DataFrame) -> pd.Series:
    """
    Per row of a laser states table: whether the source was really on, i.e. emission ON and a power set point that
    is not 0. A source reported as ON at set point 0 emits nothing, so it counts as off. A set point that was not
    saved (NaN) does not make an ON source off.
    """
    return states.emission.astype(bool) & (states.power_set_point != 0)


def summarize_laser_states(states: pd.DataFrame, laser_sources: Dict[str, int] = None,
                           sampled_volumes: Optional[Iterable[int]] = None) -> dict:
    """
    From laser_states_from_user_data rows (with a 'time' column when several volumes were sampled): the wavelengths
    whose source is on (see emitting: ON at a set point of 0 is off) in any sampled volume, sources that are on but
    not in laser_sources, and whether the states (emission and power) are the same in all sampled volumes (not the
    case if a source is missing from some of them).

    sampled_volumes: the volumes that were sampled, if some may have no rows at all (no laser states in their
    metadata); default: the times in states. 'laser_sources' in the result is the wavelength mapping that was used,
    'sampled_volumes' the sampled volumes.
    """
    laser_sources = dict(LASER_SOURCES if laser_sources is None else laser_sources)
    if sampled_volumes is None:
        sampled_volumes = sorted(int(t) for t in states.time.unique()) if 'time' in states else []
    sampled_volumes = [int(t) for t in sampled_volumes]
    on = states[emitting(states)]
    lasers_on = sorted({laser_sources[s] for s in on.source if s in laser_sources})
    unknown = sorted({s for s in on.source if s not in laser_sources})
    constant = True
    if 'time' in states and len(sampled_volumes) > 1:
        per_source = states.groupby('source')[['emission', 'power_set_point']].nunique(dropna=False)
        observed = states.groupby('source').time.apply(lambda t: set(int(x) for x in t))
        observed_everywhere = all(obs >= set(sampled_volumes) for obs in observed)
        constant = bool((per_source <= 1).all().all()) and observed_everywhere
    return dict(lasers_on=lasers_on, unknown_sources_on=unknown, constant=constant, laser_sources=laser_sources,
                sampled_volumes=sampled_volumes)


def read_laser_states(ndtiff_folder: Union[str, Path], times: Optional[Iterable[int]] = None,
                      n_samples: int = 3, return_times=False):
    """
    Laser states saved with the raw NDTiff recording in ndtiff_folder (a channel folder, e.g. ..._Ch0), at the given
    volumes (default: n_samples volumes spread over the recording, including the first and last). Reads only the
    metadata of the first plane of each sampled volume.

    return_times: also return the sampled volumes, (states, times): a volume without laser states in its metadata
    has no rows in states.
    """
    from ndtiff import Dataset
    with contextlib.redirect_stdout(io.StringIO()):   # the reader prints its indexing progress
        d = Dataset(str(ndtiff_folder))
    axes = d.axes
    all_times = sorted(axes['time'])
    if times is None:
        idx = np.unique(np.linspace(0, len(all_times) - 1, max(n_samples, 1)).round().astype(int))
        times = [all_times[i] for i in idx]
    else:
        times = list(times)  # Also needed after reading the metadata when return_times is set
    other = {k: min(v) for k, v in axes.items() if k != 'time' and len(v)}
    out = []
    for t in times:
        md = d.read_metadata(time=t, **other)
        df = laser_states_from_user_data(md.get('UserData', {}))
        df.insert(0, 'time', t)
        out.append(df)
    if hasattr(d, 'close'):
        d.close()
    states = pd.concat(out, ignore_index=True)
    if return_times:
        return states, [int(t) for t in times]
    return states


def excitation_lasers(ndtiff_folder: Union[str, Path], laser_sources: Dict[str, int] = None,
                      n_samples: int = 3) -> dict:
    """
    Which excitation lasers were on in the recording in ndtiff_folder (see the module docstring). Returns a dict with
    'lasers_on' (wavelengths in nm), 'unknown_sources_on' (sources on but not in laser_sources), 'constant' (same
    states in all sampled volumes), 'states' (the per-source table), 'sampled_volumes' and 'laser_sources' (the
    mapping used).
    """
    states, times = read_laser_states(ndtiff_folder, n_samples=n_samples, return_times=True)
    out = summarize_laser_states(states, laser_sources, sampled_volumes=times)
    if not out['constant']:
        logging.warning(f"Laser states change during the recording {ndtiff_folder}; see the 'states' table")
    if out['unknown_sources_on']:
        logging.warning(f"Laser sources on that are not in the wavelength mapping: {out['unknown_sources_on']}")
    out['states'] = states
    return out


def laser_states_to_config_entry(lasers: dict, laser_sources: Dict[str, int] = None, read_from=None) -> dict:
    """
    The output of excitation_lasers as plain yaml data, as stored in a project's raw data config. Example:
        lasers_on_nm: [488, 561]        # wavelengths whose source is on in any sampled volume
        unknown_sources_on: []          # sources on that are not in the wavelength mapping
        constant: true                  # same states in all sampled volumes
        sampled_volumes: [0, 562, 1124]
        sources:                        # every source in the metadata, on or not
          LBX laser source 5: {wavelength_nm: 488, emission: true, power_set_point: 5.6}
          Obis laser source 3: {wavelength_nm: 561, emission: true, power_set_point: 30.0}
        read_from: /path/to/raw/worm_Ch0
    emission and power_set_point are single values if they are the same in all sampled volumes, otherwise lists (one
    value per sampled volume; null where the source is missing from that volume's metadata). power_set_point is in
    the laser controller's units (null if not saved). wavelength_nm is the mapping used (null for sources not in it);
    reading the entry back uses it. emission is the raw device state; a source with emission true at
    power_set_point 0 is kept here but counts as off (see emitting).

    sampled_volumes includes volumes without any laser states in their metadata (lasers['sampled_volumes']). The
    summary fields (lasers_on_nm, unknown_sources_on, constant) are recomputed from the states with the mapping used
    here, so that they agree with what reading the entry back gives.

    Raises NoLaserMetadataError if the metadata has no laser device states at all, which is not the same as all
    lasers off, so that nothing is stored.
    """
    laser_sources = lasers.get('laser_sources') if laser_sources is None else laser_sources
    laser_sources = LASER_SOURCES if laser_sources is None else laser_sources
    states = lasers['states']
    if states is None or len(states) == 0:
        raise NoLaserMetadataError("The raw metadata has no laser device states ('<source>-Emission' properties)")
    if 'time' not in states:
        states = states.assign(time=0)
    times = sorted({int(t) for t in states.time.unique()} | {int(t) for t in lasers.get('sampled_volumes') or []})
    summary = summarize_laser_states(states, laser_sources, sampled_volumes=times)

    def plain(values):
        values = [None if (isinstance(v, float) and math.isnan(v)) else v for v in values]
        return values[0] if len(set(values)) <= 1 else values

    sources = {}
    for source, df in states.groupby('source', sort=True):
        by_time = {int(t): row for t, row in zip(df.time, df.itertuples())}
        # One value per sampled volume, None where the source was not reported
        sources[str(source)] = dict(
            wavelength_nm=laser_sources.get(source),
            emission=plain([bool(by_time[t].emission) if t in by_time else None for t in times]),
            power_set_point=plain([float(by_time[t].power_set_point) if t in by_time else None for t in times]),
        )
    entry = dict(lasers_on_nm=[int(w) for w in summary['lasers_on']],
                 unknown_sources_on=[str(u) for u in summary['unknown_sources_on']],
                 constant=bool(summary['constant']),
                 sampled_volumes=times,
                 sources=sources)
    if read_from is not None:
        entry['read_from'] = str(read_from)
    return entry


def laser_states_from_config_entry(entry: dict) -> pd.DataFrame:
    """
    The 'states' table (as from read_laser_states) of an entry written by laser_states_to_config_entry. Volumes where
    a source was not reported have no row for it.

    Raises ValueError for malformed entries or entries without any device states. Each list must have one value
    per sampled volume. Emission must be true / false / null (strings such as "false" would read as on), and
    a saved power set point must be a number.
    """
    if not isinstance(entry, dict):
        raise ValueError(f"Stored laser states: expected a mapping, got {entry!r}")
    times = entry.get('sampled_volumes', [0])
    if not isinstance(times, (list, tuple)) or not times or any(
            isinstance(t, bool) or not isinstance(t, int) for t in times):
        raise ValueError(f"Stored laser states: sampled_volumes must be a nonempty list of integers, got {times!r}")
    sources = entry.get('sources')
    if not isinstance(sources, dict):
        raise ValueError(f"Stored laser states: sources must be a mapping, got {sources!r}")
    rows = []
    for source, d in sources.items():
        if not isinstance(d, dict):
            raise ValueError(f"Stored laser states of {source}: expected a mapping, got {d!r}")
        values = {}
        for key in ('emission', 'power_set_point'):
            v = d.get(key)
            if isinstance(v, (list, tuple)):
                if len(v) != len(times):
                    raise ValueError(f"Stored laser states of {source}: {key} has {len(v)} values for "
                                     f"{len(times)} sampled volumes")
                values[key] = list(v)
            else:
                values[key] = [v] * len(times)
        for t, emission, power in zip(times, values['emission'], values['power_set_point']):
            if emission is None:
                continue  # Not reported in this volume
            if not isinstance(emission, (bool, np.bool_)):
                raise ValueError(f"Stored laser states of {source}: emission must be true or false, got {emission!r}")
            if power is not None and (isinstance(power, (bool, np.bool_)) or not isinstance(power, (int, float))):
                raise ValueError(f"Stored laser states of {source}: power_set_point must be a number, got {power!r}")
            rows.append(dict(time=int(t), source=str(source), emission=bool(emission),
                             power_set_point=np.nan if power is None else float(power)))
    if not rows:
        raise ValueError("Stored laser metadata contains no device states")
    return pd.DataFrame(rows, columns=['time', 'source', 'emission', 'power_set_point'])


def laser_sources_of_config_entry(entry: dict) -> Dict[str, int]:
    """The wavelength mapping stored with an entry (wavelength_nm of each source); sources without one are unmapped"""
    return {str(s): int(d['wavelength_nm']) for s, d in (entry.get('sources') or {}).items()
            if isinstance(d, dict) and d.get('wavelength_nm') is not None}


def stored_excitation_lasers(project_config, laser_sources: Dict[str, int] = None) -> Optional[dict]:
    """
    excitation_lasers as stored in the project's raw data config (see laser_states_to_config_entry), or None if they
    are not stored (or there is no raw data config). The wavelengths are recomputed from the stored states with
    laser_sources, by default the mapping stored with them (wavelength_nm). The result also has 'stored': True and
    'read_from' (the raw folder the states were read from). Raises ValueError for a malformed entry, including one
    without any device states.
    """
    from wbfm.utils.external.custom_errors import IncompleteConfigFileError
    try:
        raw_cfg = project_config.get_raw_data_config()
        config = getattr(raw_cfg, 'config', None) or {}
    except (FileNotFoundError, IncompleteConfigFileError):
        # No local or raw-folder config file: the project config falls back to defaults without a file
        return None
    entry = config.get(RAW_DATA_CONFIG_KEY)
    if entry is None:
        return None
    states = laser_states_from_config_entry(entry)
    if laser_sources is None:
        laser_sources = laser_sources_of_config_entry(entry)
    out = summarize_laser_states(states, laser_sources, sampled_volumes=entry.get('sampled_volumes') or None)
    out['states'] = states
    out['stored'] = True
    out['read_from'] = entry.get('read_from')
    return out


def _as_project_config(project_config):
    from wbfm.utils.projects.project_config_classes import ModularProjectConfig
    if isinstance(project_config, ModularProjectConfig):
        return project_config
    # Absolute: with a relative path, the project config would resolve its subfolder configs relative to it twice
    return ModularProjectConfig(os.path.abspath(str(project_config)), log_to_file=False)


def raw_ndtiff_folder_of_project(cfg) -> str:
    """The raw (red channel) NDTiff folder of a project; FileNotFoundError if there is none (or only bigtiff)."""
    fname, is_btf = cfg.get_raw_data_fname(red_not_green=True)
    if fname is None or is_btf or not Path(fname).exists():
        raise FileNotFoundError(f"No raw NDTiff folder found for {cfg.project_dir} (laser states are only saved "
                                f"in NDTiff metadata)")
    return str(fname)


def excitation_lasers_of_project(project_config, laser_sources: Dict[str, int] = None,
                                 n_samples: Optional[int] = None) -> dict:
    """
    excitation_lasers of a project; project_config: path or ModularProjectConfig.

    Uses the copy stored in the project's raw data config (written at project creation, see stored_excitation_lasers)
    if there is one, otherwise reads the raw (red channel) NDTiff; also if the stored copy is malformed (with a
    warning). The result has 'stored' True or False to say which. Raises FileNotFoundError if neither exists.

    n_samples: volumes to sample from the raw data (default 3). An explicit request for more volumes than stored
    reads the raw data again. If it is unavailable, the stored copy is returned with a warning.
    """
    cfg = _as_project_config(project_config)
    try:
        stored = stored_excitation_lasers(cfg, laser_sources=laser_sources)
    except ValueError as e:
        logging.warning(f"Stored laser states of {cfg.project_dir} are malformed ({e}); reading the raw data instead")
        stored = None
    if stored is not None and (n_samples is None or n_samples <= len(stored['sampled_volumes'])):
        return stored
    try:
        out = excitation_lasers(raw_ndtiff_folder_of_project(cfg), laser_sources=laser_sources,
                                n_samples=3 if n_samples is None else n_samples)
    except Exception as e:  # NDTiff can raise a plain Exception for an unreadable index
        if stored is None:
            raise
        logging.warning(f"Could not sample {n_samples} volumes from the raw data of {cfg.project_dir} ({e}). "
                        f"Using the stored laser states from {len(stored['sampled_volumes'])} sampled volumes.")
        return stored
    out['stored'] = False
    return out


def write_laser_states_to_raw_data_config(raw_data_config_fname: Union[str, Path], entry: dict) -> None:
    """
    Add (or replace) RAW_DATA_CONFIG_KEY in a raw data config yaml file, keeping the experimenter's keys and
    comments: a new entry is appended to the file text, which is otherwise unchanged; an existing entry is replaced by
    a round-trip edit.
    """
    from ruamel.yaml import YAML
    from ruamel.yaml.comments import CommentedMap, CommentedSeq
    fname = Path(raw_data_config_fname)
    yaml = YAML()
    yaml.width = 4096  # Do not wrap long paths
    text = fname.read_text()
    cfg = yaml.load(text)
    if cfg is None:
        cfg = CommentedMap()
    if not isinstance(cfg, CommentedMap):
        raise ValueError(f"Raw data config {fname} is not a mapping; not adding the laser states")

    def flow(node):
        node.fa.set_flow_style()
        return node

    # Lists and the per-source maps on one line each, so the block stays short
    block = CommentedMap()
    for k, v in entry.items():
        if k == 'sources':
            v = CommentedMap((s, flow(CommentedMap(d))) for s, d in v.items())
        elif isinstance(v, (list, tuple)):
            v = flow(CommentedSeq(v))
        block[k] = v

    def dump(data):
        out = io.StringIO()
        yaml.dump(data, out)
        return out.getvalue()

    new_text = None
    if RAW_DATA_CONFIG_KEY not in cfg:
        new = CommentedMap([(RAW_DATA_CONFIG_KEY, block)])
        new.yaml_set_start_comment(
            "Excitation laser states from the raw NDTiff metadata (Micro-Manager device states), added by wbfm.\n"
            "power_set_point is in the laser controller's units, not the uW of laser_561 / laser_488")
        new_text = (text.rstrip('\n') + '\n\n' if text.strip() else '') + dump(new)
        try:
            appended = YAML().load(new_text)
            if not (isinstance(appended, dict) and RAW_DATA_CONFIG_KEY in appended and len(appended) == len(cfg) + 1):
                new_text = None
        except Exception:
            new_text = None  # e.g. a flow-style file; fall back to the round-trip edit
    if new_text is None:
        cfg[RAW_DATA_CONFIG_KEY] = block
        new_text = dump(cfg)
    # Atomic replace via a unique temporary file in the same folder (so that concurrent writers don't share it),
    # keeping the permissions of the original file (a new file would get the umask's)
    fd, tmp = tempfile.mkstemp(prefix=f".{fname.name}.", suffix='.tmp', dir=str(fname.parent))
    try:
        with os.fdopen(fd, 'w') as f:
            f.write(new_text)
        shutil.copymode(fname, tmp)
        os.replace(tmp, fname)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def store_excitation_lasers_in_project(project_config, ndtiff_folder: Union[str, Path] = None, overwrite=False,
                                       laser_sources: Dict[str, int] = None, n_samples: int = 3,
                                       dry_run=False) -> Optional[dict]:
    """
    Read the laser states from the raw NDTiff and store them in the project's local behavior/raw_data_config.yaml
    (see laser_states_to_config_entry). ndtiff_folder: default the project's raw red channel folder.

    Returns the entry (also with dry_run, which writes nothing), or None if one is already stored and overwrite is
    False. Raises FileNotFoundError if the project has no local raw data config, or no raw NDTiff (e.g. deleted, or
    bigtiff), and NoLaserMetadataError if the NDTiff metadata has no laser states; nothing is written then (an
    existing entry is kept, also with overwrite).
    """
    cfg = _as_project_config(project_config)
    raw_data_config_fname = cfg.get_local_raw_data_config_filename()
    if not overwrite and stored_excitation_lasers(cfg, laser_sources=laser_sources) is not None:
        return None
    if ndtiff_folder is None:
        ndtiff_folder = raw_ndtiff_folder_of_project(cfg)
    lasers = excitation_lasers(ndtiff_folder, laser_sources=laser_sources, n_samples=n_samples)
    entry = laser_states_to_config_entry(lasers, laser_sources=laser_sources, read_from=ndtiff_folder)
    if not dry_run:
        write_laser_states_to_raw_data_config(raw_data_config_fname, entry)
    return entry

"""
Seed traces in a project (opt-in): traces of the neurons detected in the first reference-segmentation run, with a
value in every volume and neighbours demixed. See utils/traces/seed_footprints.py (footprints and tracking) and
utils/traces/seed_traces.py (per-volume solve and stitching) for the method, and
docs/immobilized_reference_segmentation.md for how they compare with the mask traces.

Turned on by the traces config (seed_traces: {enabled: true}) at the end of step 4, or run on a finished project
with scripts/postprocessing/4+calc_seed_traces.py. Needs a reference segmentation in runs (segmentation_type
reference_propagation with segment_volumes). Writes, in 4-traces/:

    red_seed_traces.h5, green_seed_traces.h5    volumes x neuron_XXX (step 1's identities): the stitched levels
                                                (amplitude x the mean of the brightest half of
                                                the footprint's box);
                                                single-channel projects: two identical files
    seed_traces/footprints_kXX.npz              each run's fitted footprints (seeds first, then nuisance ones)
    seed_traces/amplitudes_kXX.npz              each run's per-volume amplitudes and levels, before stitching
    seed_traces/seed_tracks.npz                 the seeds' fitted centres, radii and anchoring per run
    seed_traces/qc_seed_tracking.csv            per run: anchored / re-acquired seeds, nuisance footprints,
                                                unexplained fraction of the mean image, moves, merged pairs
    seed_traces/qc_seed_stitching.csv           per seed and run: the scale applied at stitching
"""
import logging
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

SEED_TRACE_DEFAULTS = dict(enabled=False, device='auto', n_workers=8, min_overlap=20, tracking={})


def seed_trace_options(traces_cfg) -> dict:
    """The traces config's seed_traces block over SEED_TRACE_DEFAULTS (missing or empty: all defaults)."""
    given = traces_cfg.config.get('seed_traces')
    if given is None:
        given = {}
    if not isinstance(given, dict):
        raise ValueError(f"seed_traces in the traces config must be a mapping (e.g. {{enabled: true}}), not {given!r}")
    unknown = set(given) - set(SEED_TRACE_DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown seed_traces options: {sorted(unknown)} (known: {sorted(SEED_TRACE_DEFAULTS)})")
    opts = {**SEED_TRACE_DEFAULTS, **given}
    if not isinstance(opts['enabled'], bool):
        raise ValueError("seed_traces.enabled must be a YAML boolean")
    if opts['device'] not in ('auto', 'cpu', 'cuda'):
        raise ValueError(f"seed_traces.device must be auto, cpu or cuda, not {opts['device']!r}")
    for key in ('n_workers', 'min_overlap'):
        if isinstance(opts[key], bool) or not isinstance(opts[key], int) or opts[key] < 1:
            raise ValueError(f"seed_traces.{key} must be a positive integer, not {opts[key]!r}")
    from wbfm.utils.traces.seed_footprints import SeedTrackingOptions
    opts['tracking'] = SeedTrackingOptions.from_dict(opts['tracking'])
    return opts


def _write_hdf(df: pd.DataFrame, fname: Path):
    from wbfm.utils.general.utils_filenames import atomic_output_path
    with atomic_output_path(fname) as temporary:
        df.to_hdf(temporary, key='df_with_missing', mode='w')


def calc_seed_traces(refseg_dir, videos: Dict[str, object], out_folder, n_volumes: int, single_channel: bool,
                     options: Optional[dict] = None, logger: Optional[logging.Logger] = None) -> Dict[str, Path]:
    """
    Seed traces of one recording. refseg_dir: the reference segmentation folder (segments.npz, segment_XX/);
    videos: red (and green unless single_channel) -> preprocessed video; out_folder: the traces folder (4-traces);
    n_volumes: the rows of the traces (step 1's n_total, as the mask traces). options: as seed_trace_options.
    Returns channel -> the HDF written.
    """
    from wbfm.utils.traces.seed_footprints import SeedTrackingOptions, run_mean_images, track_seeds
    from wbfm.utils.traces.seed_traces import run_seed_amplitudes, stitch_runs
    log = logger or logging.getLogger(__name__)
    opts = {**SEED_TRACE_DEFAULTS, **(options or {})}
    tracking = opts['tracking'] if isinstance(opts['tracking'], SeedTrackingOptions) else \
        SeedTrackingOptions.from_dict(opts['tracking'])
    refseg_dir, out_folder = Path(refseg_dir), Path(out_folder)
    work = out_folder / 'seed_traces'
    work.mkdir(parents=True, exist_ok=True)
    channels = ['red'] if single_channel else ['red', 'green']
    videos = {c: videos[c] for c in channels}
    with np.load(refseg_dir / 'segments.npz') as s:
        ranges = [tuple(int(v) for v in r[:2]) for r in s['ranges']]
        # step 1's name width (neuron_XXX), as the mask traces
        width = int(s['neuron_name_width']) if 'neuron_name_width' in s.files else \
            max(3, len(str(int(s['n_global'])))) if 'n_global' in s.files else 3

    def mean_images(k):
        log.info(f"Seed traces: mean images of run {k}")
        means = run_mean_images(refseg_dir / f'segment_{k:02d}', videos, n_workers=opts['n_workers'])
        # the footprints are fitted on red + green; a single-channel project counts its channel twice, as the
        # experiment scripts did (green aliased red there)
        return means if not single_channel else dict(red=means['red'], green=means['red'])

    per_run = {}

    def solve(k, footprints, means):
        log.info(f"Seed traces: solving run {k}")
        out = run_seed_amplitudes(refseg_dir / f'segment_{k:02d}', footprints, videos,
                                  means={c: means[c] for c in channels}, n_workers=opts['n_workers'])
        np.savez_compressed(work / f'amplitudes_k{k:02d}.npz', **out)
        per_run[k] = out

    _, qc = track_seeds(refseg_dir, mean_images, out_dir=work, options=tracking, device=opts['device'], logger=log,
                        after_run=solve)
    pd.DataFrame(qc).to_csv(work / 'qc_seed_tracking.csv', index=False)
    runs = sorted(per_run)
    gids = per_run[runs[0]]['gids']
    names = [f"neuron_{int(g):0{width}d}" for g in gids]
    written, stitching = {}, []
    for channel in channels:
        traces, factors = stitch_runs([per_run[k]['t'] for k in runs], [per_run[k][f'level_{channel}'] for k in runs],
                                      [ranges[k] for k in runs], n_volumes, min_overlap=opts['min_overlap'])
        df = pd.DataFrame(traces, columns=names)
        df.index.name = 'volume'
        stitching.append(pd.DataFrame(factors, columns=names).assign(run=runs, channel=channel)
                         .melt(id_vars=['run', 'channel'], var_name='neuron', value_name='scale'))
        written[channel] = out_folder / f'{channel}_seed_traces.h5'
        _write_hdf(df, written[channel])
    if single_channel:
        written['green'] = out_folder / 'green_seed_traces.h5'
        _write_hdf(pd.read_hdf(written['red']), written['green'])
    pd.concat(stitching).to_csv(work / 'qc_seed_stitching.csv', index=False)
    log.info(f"Seed traces: {len(names)} neurons x {n_volumes} volumes written to {', '.join(map(str, written.values()))}")
    return written


def calc_seed_traces_using_config(project_cfg, device: Optional[str] = None,
                                  n_workers: Optional[int] = None) -> Dict[str, Path]:
    """
    calc_seed_traces for a project (whether or not seed_traces.enabled is set); device / n_workers override the
    traces config. The traces folder must belong to the project (not borrowed); one writer at a time
    (.seed-traces.lock in the project folder).
    """
    from filelock import FileLock
    from wbfm.pipeline.traces import _require_owned_traces
    from wbfm.utils.projects.finished_project_data import resolve_trace_channel_mode
    from wbfm.utils.segmentation.util.utils_reference_segmentation import (
        check_reference_step1_marker, has_reference_runs, reference_segmentation_dir)
    traces_cfg = project_cfg.get_traces_config()
    opts = seed_trace_options(traces_cfg)
    if device is not None:
        opts['device'] = device
    if n_workers is not None:
        opts['n_workers'] = int(n_workers)
    segment_cfg = project_cfg.get_segmentation_config()
    if not has_reference_runs(segment_cfg.config):
        raise ValueError("Seed traces need a reference segmentation in runs (segmentation_type "
                         "reference_propagation with segment_volumes)")
    _require_owned_traces(project_cfg, traces_cfg)
    refseg_dir = reference_segmentation_dir(segment_cfg)
    check_reference_step1_marker(refseg_dir)
    single_channel = resolve_trace_channel_mode(project_cfg, for_extraction=True)
    prep = project_cfg.get_preprocessing_class(do_background_subtraction=False)
    videos = dict(red=prep.get_path_to_preprocessed_data(red_not_green=True))
    if not single_channel:
        videos['green'] = prep.get_path_to_preprocessed_data(red_not_green=False)
    for channel, fname in videos.items():
        if fname is None or not Path(fname).exists():
            raise FileNotFoundError(f"Seed traces need the preprocessed {channel} video: {fname}")
    with np.load(Path(refseg_dir) / 'segments.npz') as s:
        n_volumes = int(s['n_total'])
    with FileLock(str(Path(project_cfg.project_dir) / '.seed-traces.lock')):
        return calc_seed_traces(refseg_dir, videos, traces_cfg.absolute_subfolder, n_volumes, single_channel, opts,
                                project_cfg.logger)

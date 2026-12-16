"""Fit the first reference run's neurons and publish a volume-by-neuron table for each channel.

See docs/immobilized_method_details.md for the mask intermediates and seed diagnostics.
"""
import logging
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, Optional

import numpy as np
import pandas as pd

SEED_TRACE_DEFAULTS = dict(enabled=False, device='auto', n_workers=8, min_overlap=20, tracking={})


def seed_trace_options(traces_cfg, segment_config=None) -> dict:
    """An explicit trace setting overrides the default supplied by the reference preset."""
    given = traces_cfg.config.get('seed_traces')
    if given is None:
        given = {}
    if not isinstance(given, dict):
        raise ValueError(f"seed_traces in the traces config must be a mapping, not {given!r}")
    unknown = set(given) - set(SEED_TRACE_DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown seed_traces options: {sorted(unknown)} (known: {sorted(SEED_TRACE_DEFAULTS)})")
    default = (segment_config or {}).get('seed_traces_default', False)
    opts = {**SEED_TRACE_DEFAULTS, 'enabled': default, **given}
    if not isinstance(opts['enabled'], bool):
        raise ValueError("seed_traces.enabled must be a YAML boolean")
    if opts['enabled'] and segment_config is not None:
        from wbfm.utils.segmentation.util.utils_reference_segmentation import has_reference_runs
        if not has_reference_runs(segment_config):
            raise ValueError("Seed traces need a reference segmentation in runs (reference_propagation with segment_volumes)")
    if opts['device'] not in ('auto', 'cpu', 'cuda'):
        raise ValueError(f"seed_traces.device must be auto, cpu or cuda, not {opts['device']!r}")
    for key in ('n_workers', 'min_overlap'):
        if isinstance(opts[key], bool) or not isinstance(opts[key], int) or opts[key] < 1:
            raise ValueError(f"seed_traces.{key} must be a positive integer, not {opts[key]!r}")
    from wbfm.utils.traces.seed_footprints import SeedTrackingOptions
    opts['tracking'] = SeedTrackingOptions.from_dict(opts['tracking'])
    return opts


def _trace_pair(folder, suffix='traces'):
    return {c: Path(folder) / f'{c}_{suffix}.h5' for c in ('red', 'green')}


def _is_seed_table(table, path):
    if not isinstance(table, pd.DataFrame):
        raise ValueError(f"Expected a trace table in {path}")
    if isinstance(table.columns, pd.MultiIndex) or not len(table.columns):
        return False
    if not table.columns.is_unique or not all(str(name).startswith('neuron_') for name in table):
        raise ValueError(f"Unrecognized trace columns in {path}")
    return True


def _published_seed_mode(folder):
    """Check the files themselves, even if a preset or the trace settings have since changed."""
    modes = set()
    for path in _trace_pair(folder).values():
        if path.exists():
            try:
                table = pd.read_hdf(path, stop=1)
            except Exception as exc:
                raise ValueError(f"Cannot identify existing traces in {path}. Restore the file before rerunning.") from exc
            modes.add(_is_seed_table(table, path))
    if len(modes) > 1:
        raise ValueError(f"Mixed seed and mask trace files in {folder}. Restore a matching pair.")
    return next(iter(modes), None)


def read_seed_traces(folder) -> Dict[str, pd.DataFrame]:
    """Load both seed tables, including old projects with masks at the standard paths."""
    paths = _trace_pair(folder)
    legacy = _trace_pair(folder, 'seed_traces')
    published = _published_seed_mode(folder)
    if any(p.exists() for p in legacy.values()):
        if published is True:
            raise ValueError(f"Found both current and legacy seed traces in {folder}. Keep only one seed pair here.")
        paths = legacy
        logging.getLogger(__name__).info("Reading legacy seed trace files in %s", folder)
    tables = {}
    for channel, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing {channel} seed traces at {path}. Finish step 4.")
        table = pd.read_hdf(path)
        if not _is_seed_table(table, path):
            raise ValueError(f"Expected a volume-by-neuron seed table in {path}")
        tables[channel] = table
    red, green = tables['red'], tables['green']
    if not red.index.equals(green.index) or not red.columns.equals(green.columns):
        raise ValueError(f"Seed traces have different volumes or neuron names in {folder}")
    return tables


def _check_seed_destinations(folder, published):
    if published is False:
        raise ValueError(f"Refusing to overwrite mask traces in {folder}. Use a fresh reference project.")
    if any(p.exists() for p in _trace_pair(folder, 'seed_traces').values()):
        raise ValueError(f"Legacy seed traces already exist in {folder}. Use a fresh reference project.")


def check_trace_mode(traces_cfg, segment_config, *, after_curation=False):
    """Return whether masks need separate paths. Never repurpose a finished project's files."""
    enabled = seed_trace_options(traces_cfg, segment_config)['enabled']
    folder = traces_cfg.absolute_subfolder
    published = _published_seed_mode(folder)
    if enabled and any(path.is_symlink() for path in _trace_pair(folder, 'mask_traces').values()):
        raise ValueError(f"Refusing to write through a mask trace symlink in {folder}. Restore local mask files.")
    if after_curation and enabled:
        # Legacy projects have both canonical masks and separate seed files. Keep that layout.
        read_seed_traces(folder)
        return published is True
    if enabled:
        _check_seed_destinations(folder, published)
    elif published:
        raise ValueError(f"Refusing to overwrite seed traces in {folder}. "
                         "Restore the original seed_traces.enabled setting or use a fresh project.")
    return enabled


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
    _check_seed_destinations(out_folder, _published_seed_mode(out_folder))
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
    tables, stitching = {}, []
    for channel in channels:
        traces, factors = stitch_runs([per_run[k]['t'] for k in runs], [per_run[k][f'level_{channel}'] for k in runs],
                                      [ranges[k] for k in runs], n_volumes, min_overlap=opts['min_overlap'])
        df = pd.DataFrame(traces, columns=names)
        df.index.name = 'volume'
        stitching.append(pd.DataFrame(factors, columns=names).assign(run=runs, channel=channel)
                         .melt(id_vars=['run', 'channel'], var_name='neuron', value_name='scale'))
        tables[channel] = df
    if single_channel:
        tables['green'] = tables['red']
    written = _trace_pair(out_folder)
    # Stage both channels before replacing either. Green is Snakemake's completion target.
    with TemporaryDirectory(dir=out_folder) as tmp:
        staged = _trace_pair(tmp)
        for channel, path in staged.items():
            tables[channel].to_hdf(path, key='df_with_missing', mode='w')
        pd.concat(stitching).to_csv(work / 'qc_seed_stitching.csv', index=False)
        written['green'].unlink(missing_ok=True)
        for channel, path in staged.items():
            path.replace(written[channel])
    log.info(f"Seed traces: {len(names)} neurons x {n_volumes} volumes written to {', '.join(map(str, written.values()))}")
    return written


def calc_seed_traces_using_config(project_cfg, device: Optional[str] = None,
                                  n_workers: Optional[int] = None, *, locked=False) -> Dict[str, Path]:
    """Run from step 4 or as a standalone retry under the same project lock."""
    from filelock import FileLock
    from wbfm.pipeline.traces import _require_owned_traces
    from wbfm.utils.projects.finished_project_data import resolve_trace_channel_mode
    from wbfm.utils.segmentation.util.utils_reference_segmentation import (
        check_reference_step1_marker, has_reference_runs, reference_segmentation_dir)
    segment_cfg = project_cfg.get_segmentation_config()
    if not has_reference_runs(segment_cfg.config):
        raise ValueError("Seed traces need a reference segmentation in runs (reference_propagation with segment_volumes)")
    traces_cfg = project_cfg.get_traces_config()
    _require_owned_traces(project_cfg, traces_cfg)
    opts = seed_trace_options(traces_cfg, segment_cfg.config)
    if not opts['enabled']:
        raise ValueError("Seed traces are disabled for this project. Check the reference preset and seed_traces.enabled.")
    if device is not None:
        opts['device'] = device
    if n_workers is not None:
        opts['n_workers'] = int(n_workers)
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
    lock = nullcontext() if locked else FileLock(str(Path(project_cfg.project_dir) / '.paper-traces.lock'))
    with lock:
        return calc_seed_traces(refseg_dir, videos, traces_cfg.absolute_subfolder, n_volumes, single_channel, opts,
                                project_cfg.logger)

"""
The top level function for getting final traces from 3d tracks and neuron masks
"""

from pathlib import Path

# Experiment tracking
import sacred

from wbfm.pipeline.traces import full_step_4_make_traces_from_config
from wbfm.pipeline.tracking import match_tracks_and_tracklets_using_config
from wbfm.pipeline.tracklets import consolidate_tracklets_using_config
from sacred import Experiment
from sacred import SETTINGS
from wbfm.utils.external.monkeypatch_json import using_monkeypatch
from wbfm.utils.projects.project_config_classes import ModularProjectConfig
from wbfm.utils.projects.utils_snakemake_compatibility import recording_curated_traces

import cgitb
cgitb.enable(format='text')

SETTINGS.CONFIG.READ_ONLY_CONFIG = False

# Initialize sacred experiment
ex = Experiment(save_git_info=False)
ex.add_config(project_path=None, DEBUG=False)


@ex.config
def cfg(project_path, DEBUG):
    # Manually load yaml files
    cfg = ModularProjectConfig(project_path)
    cfg.setup_logger('step_after_manual_annotation.log')

    if not DEBUG:
        using_monkeypatch()


def _record_curated_traces(cfg, selected_tracks):
    """Touch only the extraction that declares the tracks and products of the completed direct run."""
    from snakemake import snakemake
    from wbfm.utils.segmentation.util.utils_paths import trace_output_paths

    workflow_dir = Path(cfg.project_dir).resolve() / 'snakemake'
    rule = 'extract_full_traces'
    options = dict(snakefile=str(workflow_dir / 'pipeline.smk'), workdir=str(workflow_dir), targets=[rule],
                   allowed_rules=[rule], forcetargets=True, cores=1, no_hooks=True, notemp=True)
    messages = []
    if not snakemake(**options, dryrun=True, log_handler=[messages.append]):
        raise RuntimeError(f"could not plan {rule} in {workflow_dir}")
    jobs = [m for m in messages if m['level'] == 'job_info']
    if len(jobs) != 1 or jobs[0]['name'] != rule:
        raise ValueError(f"expected only {rule} in the workflow plan")
    inputs = {(workflow_dir / p).resolve() for p in jobs[0]['input']}
    if selected_tracks is None or Path(selected_tracks).resolve() not in inputs:
        raise ValueError(f"{rule} does not declare the selected tracks {selected_tracks}")
    outputs = {(workflow_dir / p).resolve() for p in jobs[0]['output']}
    published = {Path(p).resolve() for p in trace_output_paths(cfg.get_traces_config())}
    if outputs != published or not all(p.is_file() for p in published):
        raise ValueError(f"{rule} declares different outputs from the published trace products")
    if not snakemake(**options, touch=True, keep_incomplete=True):
        raise RuntimeError(f"Snakemake could not record {rule} in {workflow_dir} (see its diagnostic above)")


@ex.automain
def main(_config, _run):
    sacred.commands.print_config(_run)

    DEBUG = _config['DEBUG']
    cfg = _config['cfg']

    # Only do an update of the manually annotated tracklets, not the entire matching pipeline
    track_config = cfg.get_tracking_config()
    track_config.config['final_3d_postprocessing']['only_use_previous_matches'] = True
    track_config.update_self_on_disk()

    # 3b
    debug_tracks = None
    if DEBUG:
        debug_tracks = match_tracks_and_tracklets_using_config(cfg, to_save=False, DEBUG=True)[0]
    else:
        match_tracks_and_tracklets_using_config(cfg)

    training_cfg = cfg.get_training_config()
    z_threshold = training_cfg.config['pairwise_matching_params']['z_threshold']
    consolidate_tracklets_using_config(cfg, z_threshold=z_threshold, DEBUG=DEBUG)

    selected = full_step_4_make_traces_from_config(cfg, DEBUG=DEBUG, debug_tracks=debug_tracks, after_curation=True,
                                                 allow_hybrid_loading=True)
    if DEBUG:
        return
    token = recording_curated_traces.set(str(Path(cfg.project_dir).resolve()))
    try:
        _record_curated_traces(cfg, selected)
    except Exception as e:
        cfg.logger.warning(f"Curated traces are complete. Could not record them in Snakemake: {e}. "
                           "Expect the next workflow run to repeat step 4.")
    finally:
        recording_curated_traces.reset(token)

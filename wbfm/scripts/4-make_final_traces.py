"""
The top level function for getting final traces from 3d tracks and neuron masks
"""

# Experiment tracking
import sacred
from sacred import Experiment
from sacred import SETTINGS
# main function
from wbfm.utils.external.monkeypatch_json import using_monkeypatch
from wbfm.utils.general.utils_hardcoded import neuron_id_networks_path
from wbfm.utils.projects.utils_project_status import check_all_needed_data_for_step
from wbfm.utils.segmentation.util.utils_paths import project_owns_path
from wbfm.pipeline.traces import full_step_4_make_traces_from_config
from wbfm.utils.projects.project_config_classes import ModularProjectConfig

import cgitb
cgitb.enable(format='text')

SETTINGS.CONFIG.READ_ONLY_CONFIG = False

# Initialize sacred experiment
ex = Experiment(save_git_info=False)
# Add single variable so that the cfg() function works
ex.add_config(project_path=None, allow_only_global_tracker=False, match_using_indices=True, allow_hybrid_loading=True,
              make_paper_traces=True, cpu_limit=None, DEBUG=False)


@ex.config
def cfg(project_path, allow_only_global_tracker, DEBUG):
    # Manually load yaml files
    cfg = ModularProjectConfig(project_path, log_to_file=True)
    cfg.setup_logger('step_4.log')

    # check_all_needed_data_for_step(cfg, 4, training_data_required=False)

    if not DEBUG:
        using_monkeypatch()
        # log_dir = cfg.get_log_dir()
        # ex.observers.append(TinyDbObserver(log_dir))


def suggest_neuron_ids_if_possible(project_cfg):
    """
    Optional last part of this step, because it has a GPU on the cluster. Never raises an error: the traces are finished

    Snakemake deletes the traces if this job is stopped, so this should be quick: only with a GPU
    """
    logger = project_cfg.logger
    try:
        import torch
        networks_path = neuron_id_networks_path()
        reason = None
        if networks_path is None:
            reason = "red_channel_networks is not set in the wbfm config file"
        elif not torch.cuda.is_available():
            reason = "there is no GPU. Run scripts/postprocessing/4+suggest_neuron_ids.py if you want suggestions"
        elif not project_owns_path(project_cfg.project_dir, project_cfg.get_tracking_config().absolute_self_path):
            reason = "the tracking belongs to another project"
        if reason is not None:
            logger.info(f"Did not suggest neuron IDs: {reason}")
            return
        logger.info("The traces are finished. Suggesting neuron IDs (about 1 minute); please do not stop this job")
        from wbfm.utils.nn_utils.neuron_id_suggestions import suggest_neuron_ids_using_config
        suggest_neuron_ids_using_config(project_cfg, networks_path)
    except Exception as e:
        logger.exception(f"Could not suggest neuron IDs (the traces are fine): {e}")


@ex.automain
def main(_config, _run):
    sacred.commands.print_config(_run)

    DEBUG = _config['DEBUG']
    project_cfg = _config['cfg']
    allow_only_global_tracker = _config['allow_only_global_tracker']

    full_step_4_make_traces_from_config(project_cfg, allow_only_global_tracker, 
                                        allow_hybrid_loading=_config['allow_hybrid_loading'], 
                                        match_using_indices=_config['match_using_indices'],
                                        make_paper_traces=_config['make_paper_traces'], cpu_limit=_config['cpu_limit'],
                                        DEBUG=DEBUG)

    if not DEBUG:
        suggest_neuron_ids_if_possible(project_cfg)

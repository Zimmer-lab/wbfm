"""
Seed traces for a finished project with a reference segmentation in runs (wbfm/pipeline/seed_traces.py): writes
4-traces/red_seed_traces.h5 and green_seed_traces.h5 (and 4-traces/seed_traces/), whether or not the traces config
turns them on in step 4. Needs step 1 and the preprocessed videos only (not tracking or step 4).

Usage: python 4+calc_seed_traces.py with project_path=/path/to/project_config.yaml [device=cuda] [n_workers=16]
"""

# Experiment tracking
import sacred
from sacred import Experiment
from sacred import SETTINGS
# main function
from wbfm.utils.external.monkeypatch_json import using_monkeypatch
from wbfm.pipeline.seed_traces import calc_seed_traces_using_config
from wbfm.utils.projects.project_config_classes import ModularProjectConfig

import cgitb
cgitb.enable(format='text')

SETTINGS.CONFIG.READ_ONLY_CONFIG = False

# Initialize sacred experiment
ex = Experiment(save_git_info=False)
# Add single variable so that the cfg() function works
ex.add_config(project_path=None, device=None, n_workers=None, DEBUG=False)


@ex.config
def cfg(project_path, DEBUG):
    # Manually load yaml files
    cfg = ModularProjectConfig(project_path, log_to_file=True)
    cfg.setup_logger('step_4_seed_traces.log')

    if not DEBUG:
        using_monkeypatch()


@ex.automain
def main(_config, _run):
    sacred.commands.print_config(_run)

    calc_seed_traces_using_config(_config['cfg'], device=_config['device'], n_workers=_config['n_workers'])

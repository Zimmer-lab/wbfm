"""Find which side of the worm (left or right) is at the higher z planes, from the positions of the segmented nuclei.

Also checks the left / right labels of the manual IDs, and the setting `ventral` of the raw data config. Writes
1-segmentation/lying_side.yaml. Never changes the IDs or the settings. The pipeline runs this once, so run it again
after adding IDs.

Usage: python 1+find_lying_side.py with project_path=/path/to/project_config.yaml

See docs/lying_side.md
"""

# Experiment tracking
import sacred
from sacred import Experiment
from sacred import SETTINGS
# main function
from wbfm.utils.external.monkeypatch_json import using_monkeypatch
from wbfm.utils.projects.project_config_classes import ModularProjectConfig
from wbfm.utils.segmentation.util.utils_lying_side import NUM_VOLUMES, find_lying_side_using_config

import cgitb
cgitb.enable(format='text')

SETTINGS.CONFIG.READ_ONLY_CONFIG = False

# Initialize sacred experiment
ex = Experiment(save_git_info=False)
# Add single variable so that the cfg() function works
ex.add_config(project_path=None, num_volumes=NUM_VOLUMES, DEBUG=False)


@ex.config
def cfg(project_path, DEBUG):
    # Manually load yaml files
    cfg = ModularProjectConfig(project_path, log_to_file=True)
    cfg.setup_logger('step_1_lying_side.log')

    if not DEBUG:
        using_monkeypatch()


@ex.automain
def main(_config, _run):
    sacred.commands.print_config(_run)

    find_lying_side_using_config(_config['cfg'], num_volumes=_config['num_volumes'])

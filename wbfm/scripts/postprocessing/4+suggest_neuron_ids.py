"""Suggest an ID (e.g. AVAL) for each tracked neuron, and tell which side the worm is lying on.

Writes 3-tracking/suggested_neuron_ids.xlsx, or suggested_neuron_ids-1.xlsx etc. if it exists. Never changes the
manual annotation file. The pipeline also does this at the end of step 4 (traces), if the networks are set in the wbfm
config file.

Run with: python 4+suggest_neuron_ids.py with project_path=/path/to/project_config.yaml [num_volumes=8]
       [min_confidence=0.5] [networks_path=/path/to/red_channel_neuron_ids.pt] [device=cuda]

See docs/red_channel_neuron_ids.md
"""

# Experiment tracking
import sacred
from sacred import Experiment
from sacred import SETTINGS
# main function
from wbfm.utils.external.monkeypatch_json import using_monkeypatch
from wbfm.utils.general.utils_hardcoded import neuron_id_networks_path
from wbfm.utils.nn_utils.neuron_id_suggestions import suggest_neuron_ids_using_config
from wbfm.utils.projects.project_config_classes import ModularProjectConfig

import cgitb
cgitb.enable(format='text')

SETTINGS.CONFIG.READ_ONLY_CONFIG = False

# Initialize sacred experiment
ex = Experiment(save_git_info=False)
# Add single variable so that the cfg() function works
ex.add_config(project_path=None, networks_path=None, num_volumes=8, min_confidence=0.5, device=None, DEBUG=False)


@ex.config
def cfg(project_path, DEBUG):
    # Manually load yaml files
    cfg = ModularProjectConfig(project_path, log_to_file=True)
    cfg.setup_logger('step_4_suggest_neuron_ids.log')

    if not DEBUG:
        using_monkeypatch()


@ex.automain
def main(_config, _run):
    sacred.commands.print_config(_run)

    networks_path = _config['networks_path'] or neuron_id_networks_path()
    if networks_path is None:
        raise ValueError("Pass networks_path=/path/to/red_channel_neuron_ids.pt, or set red_channel_networks in the "
                         "section neuron_id_paths of the wbfm config file (~/.wbfm/config.yaml)")
    suggest_neuron_ids_using_config(_config['cfg'], networks_path, num_volumes=_config['num_volumes'],
                                    min_confidence=_config['min_confidence'], device=_config['device'])

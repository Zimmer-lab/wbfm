"""Suggest an ID (e.g. AVAL) for each tracked neuron, and tell which side the worm is lying on.

Writes 3-tracking/suggested_neuron_ids.xlsx, or suggested_neuron_ids-1.xlsx etc. if it exists. Never changes the
manual annotation file.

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
from wbfm.utils.general.utils_filenames import get_sequential_filename
from wbfm.utils.general.utils_hardcoded import load_hardcoded_neural_network_paths
from wbfm.utils.nn_utils.neuron_id_suggestions import describe_side, load_neuron_id_networks, suggest_neuron_ids
from wbfm.utils.projects.finished_project_data import ProjectData

import cgitb
cgitb.enable(format='text')

SETTINGS.CONFIG.READ_ONLY_CONFIG = False

# Initialize sacred experiment
ex = Experiment(save_git_info=False)
# Add single variable so that the cfg() function works
ex.add_config(project_path=None, networks_path=None, num_volumes=8, min_confidence=0.5, device=None, DEBUG=False)


@ex.config
def cfg(DEBUG):
    if not DEBUG:
        using_monkeypatch()


@ex.automain
def main(_config, _run):
    sacred.commands.print_config(_run)

    networks_path = _config['networks_path']
    if networks_path is None:
        networks_path = (load_hardcoded_neural_network_paths().get('neuron_id_paths') or {}).get('red_channel_networks')
    if networks_path is None:
        raise ValueError("Pass networks_path=/path/to/red_channel_neuron_ids.pt, or set red_channel_networks in the "
                         "section neuron_id_paths of the wbfm config file (~/.wbfm/config.yaml)")
    networks = load_neuron_id_networks(networks_path, _config['device'])

    project_data = ProjectData.load_final_project_data(_config['project_path'])
    table, side, manual_side = suggest_neuron_ids(project_data, networks, num_volumes=_config['num_volumes'],
                                                  min_confidence=_config['min_confidence'])
    fname = project_data.project_config.get_tracking_config().resolve_relative_path(
        'suggested_neuron_ids.xlsx', prepend_subfolder=True)
    fname = get_sequential_filename(fname, verbose=0)  # the user may have edited an earlier one
    table.to_excel(fname, index=False)
    print(f"Suggested IDs for {(table['ID1'] != '').sum()} of {len(table)} neurons: {fname}")
    for line in describe_side(side, manual_side):
        print(line)

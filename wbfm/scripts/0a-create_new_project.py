import os
import sys

from sacred import Experiment
from sacred import SETTINGS
import cgitb
from wbfm.utils.general.utils_filenames import get_location_of_new_project_defaults

cgitb.enable(format='text')
from wbfm.pipeline.project_initialization import build_project_structure_from_config, \
    raise_if_legacy_single_channel_argument, check_preset_argument

SETTINGS.CONFIG.READ_ONLY_CONFIG = False
# The old key is not in the project template, so sacred would reject it with a message that does not say what to use
raise_if_legacy_single_channel_argument(sys.argv[1:])

ex = Experiment(save_git_info=False)
path = get_location_of_new_project_defaults()
ex.add_config(os.path.join(path, 'project_config.yaml'))
ex.add_config(red_bigtiff_fname=None, green_bigtiff_fname=None, preset=None)


@ex.command
def check_preset(preset):
    """Validate the preset before dispatching background jobs or previewing a batch."""
    check_preset_argument(sys.argv[1:], preset)


@ex.automain
def main(_config, _log):
    """
    Example:
    python 0a-create_new_project.py with
        parent_data_folder='/scratch/neurobiology/zimmer/ulises/wbfm/20220824/data/ZIM2319_worm2'
        project_dir='/scratch/neurobiology/zimmer/fieseler/wbfm_projects/exposure_12ms'
        task_name=gfp
        experimenter=C
        # OPTIONAL:
        preset=immobilized_reference
        neuropal_path='/scratch/neurobiology/zimmer/ulises/wbfm/20220824/data/ZIM2319_worm2/20220824_ZIM2319_worm2_gfp_neuropal.h5'

    Single-channel recordings: if the parent folder contains only one channel (*_Ch0 or *_Ch1), the project is
    created as single-channel automatically (red_fname == green_fname, and dataset_params.single_channel_folder is
    set to that folder's name). To use only one channel of a two-channel recording, pass a string contained in the
    name of exactly one raw channel folder (behavior folders are ignored); it is kept in project_config.yaml:
        dataset_params.single_channel_folder=Ch1
    The string must match exactly one folder, otherwise creation fails and lists the folders. The old bool
    dataset_params.single_channel is not accepted here (it is still read in existing projects).
    See docs/single_channel_design.md
    """
    check_preset_argument(sys.argv[1:], _config['preset'])
    # Keep unused CLI defaults out of the project config for NDTiff recordings.
    for key in ('red_bigtiff_fname', 'green_bigtiff_fname'):
        if _config[key] is None:
            del _config[key]
    project_fname = build_project_structure_from_config(_config, _log)
    _log.info(f"Created project at {project_fname}")

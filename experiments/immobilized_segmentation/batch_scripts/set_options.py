"""Set segmentation_type: reference_propagation (and optionally the green-channel flag) on a project."""
import sys
import os; sys.path.insert(0, os.environ.get('REPO', '/home/charles/Current_work/repos/dlc_for_wbfm'))
from wbfm.utils.projects.project_config_classes import ModularProjectConfig
cfg = ModularProjectConfig(sys.argv[1]); on_green = sys.argv[2] == 'green'
cfg.config['dataset_params']['segment_and_track_on_green_channel'] = on_green
cfg.update_self_on_disk()
seg = cfg.get_segmentation_config()
seg.config['segmentation_type'] = 'reference_propagation'
seg.config.setdefault('postprocessing_params', {})['max_number_of_objects'] = 220
seg.update_self_on_disk()
print(sys.argv[1], 'green' if on_green else 'red')

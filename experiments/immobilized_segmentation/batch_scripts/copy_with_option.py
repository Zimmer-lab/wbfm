"""Config copy of an existing (preprocessed) project, switched to segmentation_type: reference_propagation."""
import sys
import os; sys.path.insert(0, os.environ.get('REPO', '/home/charles/Current_work/repos/dlc_for_wbfm'))
from pathlib import Path
from wbfm.utils.projects.project_config_classes import make_project_like, ModularProjectConfig
src, parent, suffix = sys.argv[1], sys.argv[2], sys.argv[3]
num_frames = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] != 'None' else None
make_project_like(str(Path(src) / 'project_config.yaml'), parent, steps_to_keep=['preprocessing'], target_suffix=suffix, verbose=0)
new = Path(parent) / (Path(src).name + suffix) / 'project_config.yaml'
cfg = ModularProjectConfig(str(new))
if num_frames is not None:
    cfg.config.setdefault('deprecated_dataset_params', {})['num_frames'] = num_frames
    cfg.update_self_on_disk()
seg = cfg.get_segmentation_config()
seg.config['segmentation_type'] = 'reference_propagation'
seg.config.setdefault('postprocessing_params', {})['max_number_of_objects'] = 220
seg.update_self_on_disk()
print(new)

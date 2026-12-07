#!/bin/bash
# 2026-11-26_02-45 dual_E20 worm9 (561 + 488 nm, cmos): single-channel (Ch0) end to end with reference_propagation.
# Raw config mirror with the exposure corrected to 20 ms; only the first 1050 volumes (the worm leaves the field after
# ~volume 1050). Code: the dlc_for_wbfm working tree (includes the per-volume jump removal and the mask overlap check).
set -o pipefail
REPO=/home/charles/Current_work/repos/dlc_for_wbfm; PY=/home/charles/anaconda3/envs/wbfm/bin/python
RAW=/home/charles/Current_work/raw_config_mirror/pinky_first_trial/cmos/2026-11-26_02-45_oh20916_dual_E20_worm9
P=/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/raw_e2e/cmos_dual; NAME=$(basename $RAW)
LOG=$P/logs/$NAME.log; cd $REPO; export PYTHONPATH=$REPO
{ echo "=== $(date) 0a (code $(git rev-parse --short HEAD) + working tree)"
  $PY wbfm/scripts/0a-create_new_project.py with parent_data_folder=$RAW project_dir=$P experimenter=$NAME dataset_params.single_channel=True; echo "0a exit $?"
  CFG=$(ls -d $P/${NAME}*/project_config.yaml | head -1); echo "project: $CFG"
  $PY -I /lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/single_channel_e2e/scripts/set_options.py $CFG red
  $PY -c "
import sys; sys.path.insert(0, '$REPO')
from wbfm.utils.projects.project_config_classes import ModularProjectConfig
c = ModularProjectConfig('$CFG'); c.config['dataset_params']['num_frames'] = 1050; c.update_self_on_disk()
print('num_frames', c.config['dataset_params']['num_frames'])"
  echo "=== $(date) 0b"; $PY wbfm/scripts/0b-preprocess_working_copy_of_data.py with project_path=$CFG; echo "0b exit $?"
  echo "=== $(date) step 1"; $PY wbfm/scripts/1-segment_video.py with project_path=$CFG; echo "step1 exit $?"
  echo "=== $(date) step 4"; $PY wbfm/scripts/4-make_final_traces.py with project_path=$CFG; echo "step4 exit $?"
  $PY -c "
import sys; sys.path.insert(0, '$REPO')
from wbfm.utils.projects.finished_project_data import ProjectData
p = ProjectData.load_final_project_data('$CFG', verbose=0)
print('volumes/s', p.physical_unit_conversion.volumes_per_second, 'num_frames', p.num_frames, 'single', p.is_single_channel)"
  echo "=== $(date) done"; } > $LOG 2>&1
echo "$NAME: $(grep -E 'exit' $LOG | tr '\n' ' ')"

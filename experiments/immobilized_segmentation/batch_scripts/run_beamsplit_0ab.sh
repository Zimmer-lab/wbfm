#!/bin/bash
# Beamsplit worm9/10 (single channel, Ch0 only): 0a + 0b only, sequentially; steps 1/4 later with the z-tracking code.
export REPO=/home/charles/Current_work/repos/dlc_for_wbfm_e2e2; PY=/home/charles/anaconda3/envs/wbfm/bin/python
P=/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/raw_e2e/cmos_beamsplit; mkdir -p $P/logs; cd $REPO; export PYTHONPATH=$REPO
for RAW in /home/charles/Current_work/raw_config_mirror/pinky_first_trial/20261126/cmos_beamsplit/*/; do RAW=${RAW%/}; NAME=$(basename $RAW); LOG=$P/logs/$NAME.log
  { echo "=== $(date) 0a (code $(git rev-parse --short HEAD))"
    $PY wbfm/scripts/0a-create_new_project.py with parent_data_folder=$RAW project_dir=$P experimenter=$NAME dataset_params.single_channel=True; echo "0a exit $?"
    CFG=$(ls -d $P/${NAME}*/project_config.yaml | head -1); echo "project: $CFG"
    $PY -I /lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/single_channel_e2e/scripts/set_options.py $CFG red
    echo "=== $(date) 0b"; $PY wbfm/scripts/0b-preprocess_working_copy_of_data.py with project_path=$CFG; echo "0b exit $?"
    echo "=== $(date) done 0ab"; } > $LOG 2>&1
  echo "$NAME: $(grep -E 'exit' $LOG | tr '\n' ' ')" >> /lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/batch_scripts/beamsplit_0ab_summary.txt
done; date > /lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/batch_scripts/BEAMSPLIT_0AB_DONE

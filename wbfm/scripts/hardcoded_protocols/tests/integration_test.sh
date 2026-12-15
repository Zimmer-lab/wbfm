#!/bin/bash

# Stop at the first failed command, instead of continuing to later steps (e.g. snakemake) with a broken project
set -euo pipefail

# Function to display a help message
function show_help {
    echo "Usage: $0 [-c] [-h]"
  echo "  -c: do NOT use cluster (default: false, i.e. run on cluster)"
}

# Get all user flags
USE_CLUSTER="True"

while getopts ch flag
do
    case "${flag}" in
        c) USE_CLUSTER="";;
        h) show_help
           exit 0;;
        *) echo "Error: Unknown flag"; exit 1;;
    esac
done

# Clean and run the integration test, i.e. shortened datasets. How to run it and check the results: docs/integration_test.md
PARENT_DATA_DIR="/lisc/data/scratch/neurobiology/zimmer/wbfm/test_data"
if [ -z "$USE_CLUSTER" ]; then
  echo "Running integration test without cluster"
  PARENT_PROJECT_DIR="/home/charles/Current_work/test_projects"
  CODE_DIR="/home/charles/Current_work/repos/dlc_for_wbfm/wbfm"
  RUNME_ARGS="-c"
else
  echo "Running integration test on the cluster"
  PARENT_PROJECT_DIR="/lisc/data/scratch/neurobiology/zimmer/wbfm/test_projects"
  CODE_DIR="/lisc/data/scratch/neurobiology/zimmer/wbfm/code/wbfm/wbfm"
  RUNME_ARGS=""
fi

# Define relevant subfolders
# immobilized_reference: the immobilized test data with reference segmentation (segmentation_type reference_propagation)
# immobilized_reference_seed: the same, with seed traces in step 4 (traces config seed_traces)
SUBFOLDERS=("freely_moving" "immobilized" "immobilized_reference" "immobilized_reference_seed" "barlow" "nwb")

# For each subfolder, remove any project folders
for f in "${SUBFOLDERS[@]}"; do
    PROJECT_PATH=$PARENT_PROJECT_DIR/$f
    if [ -d "$PROJECT_PATH" ]; then
        echo "Removing existing project in subfolder $PROJECT_PATH"
        for SUBFOLDER in "$PROJECT_PATH"/*; do
            if [ -d "$SUBFOLDER" ]; then
                rm -r "$SUBFOLDER"
            fi
        done
    fi
done

# Initialize projects, again for each subfolder
COMMAND=$CODE_DIR/"scripts/cluster/create_multiple_projects_from_data_parent_folder.sh"
NWB_COMMAND=$CODE_DIR/"scripts/0-create_new_project_from_nwb.py"
for f in "${SUBFOLDERS[@]}"; do
    
    PROJECT_PATH=$PARENT_PROJECT_DIR/$f
    echo "Creating new project in subfolder $PROJECT_PATH"
    # The nwb file is different; it is just the file, not the same project structure
    if [ "$f" == "nwb" ]; then
        NWB_FILE=$PARENT_DATA_DIR/$f/"test_data.nwb"
        python $NWB_COMMAND with project_dir="$PROJECT_PATH" nwb_file="$NWB_FILE" copy_nwb_file=True
    else
        # If there are multiple data folders, create a project for each
        DATA_DIR=$PARENT_DATA_DIR/$f
        if [ "$f" == "immobilized_reference" ] || [ "$f" == "immobilized_reference_seed" ]; then
            DATA_DIR=$PARENT_DATA_DIR/"immobilized"
        fi
        bash $COMMAND -t "$DATA_DIR" -p "$PROJECT_PATH" -b False
    fi
done

# Sleep, waiting for the projects to be created
echo "Projects should have been created... starting to run the integration test"

# Background subtraction is on by default, and preprocessing stops with an error without a matching background. The
# immobilized test data has no background folder, and the barlow test data's own green background is ~85 counts
# brighter than its recording (rejected), so these projects are preprocessed without background subtraction. The
# freely moving test data has a matching background (.btf); nwb projects are created with it off.
function turn_off_background_subtraction {
    local CONFIGS
    CONFIGS=$(find "$1" -path '*/dat/preprocessing_config.yaml')
    if [ -z "$CONFIGS" ] || ! grep -q '^do_background_subtraction: true$' $CONFIGS; then
        echo "Error: no 'do_background_subtraction: true' line to switch off in $1/*/dat/preprocessing_config.yaml"
        exit 1
    fi
    sed -i 's/^do_background_subtraction: true$/do_background_subtraction: false/' $CONFIGS
}
for f in "immobilized" "immobilized_reference" "immobilized_reference_seed" "barlow"; do
    turn_off_background_subtraction "$PARENT_PROJECT_DIR/$f"
done

# Modify snakemake slurm options to have very short jobs, then actually run
SLURM_UPDATE_COMMAND=$CODE_DIR/"scripts/folder_analysis/copy_config_file_to_multiple_projects.sh"
NEW_CONFIG=$CODE_DIR/"alternative_project_defaults/short_video/cluster_config.yaml"

# Command to actually run
COMMAND=$CODE_DIR/"scripts/cluster/run_all_projects_in_parent_folder.sh"

# Freely moving (behavior can't be run without cluster)
PROJECT_PATH=$PARENT_PROJECT_DIR/"freely_moving"
bash $SLURM_UPDATE_COMMAND -t "$PROJECT_PATH" -c "$NEW_CONFIG"
if [ -z "$USE_CLUSTER" ]; then
  bash $COMMAND -t "$PROJECT_PATH" -s traces $RUNME_ARGS
else
  bash $COMMAND -t "$PROJECT_PATH" -s traces_and_behavior $RUNME_ARGS
fi

# Immobilized
PROJECT_PATH=$PARENT_PROJECT_DIR/"immobilized"
bash $SLURM_UPDATE_COMMAND -t "$PROJECT_PATH" -c "$NEW_CONFIG"
bash $COMMAND -t "$PROJECT_PATH" -s traces $RUNME_ARGS

# Immobilized with reference segmentation: one motion-corrected reference per run, masks propagated by optical flow
# and linked across runs (step 1 also writes the identity tracks, so snakemake skips steps 2-3); short runs so that the
# 62-volume test recording has several runs to link and crossfade
PROJECT_PATH=$PARENT_PROJECT_DIR/"immobilized_reference"
REFERENCE_SEGMENT_CONFIG=$CODE_DIR/"scripts/hardcoded_protocols/tests/immobilized_reference/segment_config.yaml"
bash $SLURM_UPDATE_COMMAND -t "$PROJECT_PATH" -c "$NEW_CONFIG"
bash $SLURM_UPDATE_COMMAND -t "$PROJECT_PATH" -c "$REFERENCE_SEGMENT_CONFIG"
bash $COMMAND -t "$PROJECT_PATH" -s traces $RUNME_ARGS

# The same with seed traces (wbfm/pipeline/seed_traces.py): step 4 also writes 4-traces/red_seed_traces.h5 and
# green_seed_traces.h5. The project's own traces config is switched on (not replaced, so it keeps the current defaults).
# 150 fit iterations instead of 800: the step-4 jobs may have no GPU (~1 s per iteration on the CPU); this checks that
# the path runs, not the fit quality.
PROJECT_PATH=$PARENT_PROJECT_DIR/"immobilized_reference_seed"
bash $SLURM_UPDATE_COMMAND -t "$PROJECT_PATH" -c "$NEW_CONFIG"
bash $SLURM_UPDATE_COMMAND -t "$PROJECT_PATH" -c "$REFERENCE_SEGMENT_CONFIG"
SEED_TRACES_CONFIGS=$(find "$PROJECT_PATH" -path '*/4-traces/traces_config.yaml')
if [ -z "$SEED_TRACES_CONFIGS" ] || ! grep -q '^seed_traces: {}$' $SEED_TRACES_CONFIGS; then
    echo "Error: no 'seed_traces: {}' line to switch on in $PROJECT_PATH/*/4-traces/traces_config.yaml"
    exit 1
fi
sed -i 's/^seed_traces: {}$/seed_traces: {enabled: true, tracking: {iterations: 150}}/' $SEED_TRACES_CONFIGS
bash $COMMAND -t "$PROJECT_PATH" -s traces $RUNME_ARGS
# Step 4 only logs a seed-trace failure (the mask and paper traces are kept), so a finished job does not mean they ran
echo "After the jobs finish, check the seed traces (both must hold):"
echo "  ls $PROJECT_PATH/*/4-traces/red_seed_traces.h5 $PROJECT_PATH/*/4-traces/green_seed_traces.h5"
echo "  ! grep -rl 'seed traces FAILED' $PROJECT_PATH/*/log"

# Barlow, which needs the original and an additional config change (behavior can't be run without cluster)
NEW_BARLOW_CONFIG=$CODE_DIR/"alternative_project_defaults/barlow/snakemake_config.yaml"

PROJECT_PATH=$PARENT_PROJECT_DIR/"barlow"
bash $SLURM_UPDATE_COMMAND -t "$PROJECT_PATH" -c "$NEW_CONFIG"
bash $SLURM_UPDATE_COMMAND -t "$PROJECT_PATH" -c "$NEW_BARLOW_CONFIG"
if [ -z "$USE_CLUSTER" ]; then
  bash $COMMAND -t "$PROJECT_PATH" -s traces $RUNME_ARGS
else
  bash $COMMAND -t "$PROJECT_PATH" -s traces_and_behavior $RUNME_ARGS
fi

# NWB, which is also barlow but needs a special snakemake file as well
PROJECT_PATH=$PARENT_PROJECT_DIR/"nwb"
# NEW_NWB_CONFIG=$CODE_DIR/"alternative_project_defaults/start_from_nwb_segmentation/pipeline.smk"

PROJECT_PATH=$PARENT_PROJECT_DIR/"nwb"
bash $SLURM_UPDATE_COMMAND -t "$PROJECT_PATH" -c "$NEW_CONFIG"
bash $SLURM_UPDATE_COMMAND -t "$PROJECT_PATH" -c "$NEW_BARLOW_CONFIG"
# bash $SLURM_UPDATE_COMMAND -t "$PROJECT_PATH" -c "$NEW_NWB_CONFIG"

bash $COMMAND -t "$PROJECT_PATH" -s traces $RUNME_ARGS

# Immobilized with barlow-generated tracklets
# PROJECT_PATH=$PARENT_PROJECT_DIR/"immobilized_barlow_tracklets"
# BARLOW_TRACKLET_CONFIG=$CODE_DIR/"alternative_project_defaults/barlow_tracklets/training_data_config.yaml"
# bash $SLURM_UPDATE_COMMAND -t "$PROJECT_PATH" -c "$NEW_CONFIG"
# bash $SLURM_UPDATE_COMMAND -t "$PROJECT_PATH" -c "$BARLOW_TRACKLET_CONFIG"
# bash $COMMAND -t "$PROJECT_PATH" -s traces $RUNME_ARGS

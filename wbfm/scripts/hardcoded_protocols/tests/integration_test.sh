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
# immobilized_single_channel: green only, 14 planes, production reference preset and seed traces (#1211)
SUBFOLDERS=("freely_moving" "immobilized" "immobilized_reference" "immobilized_reference_seed" "immobilized_single_channel" "barlow" "nwb")

# Check the single-channel fixture before removing any existing projects.
SINGLE_RAW="$PARENT_DATA_DIR/immobilized_single_channel/worm3"
CHANNELS=("$SINGLE_RAW"/*_Ch[01])
CHANNEL=${CHANNELS[0]}
if [[ ${#CHANNELS[@]} -ne 1 || "$CHANNEL" != *_g_Ch0 || ! -s "$SINGLE_RAW/config.yaml" ||
      ! -s "$CHANNEL/NDTiff.index" || ! -s "$CHANNEL/${CHANNEL##*/}_NDTiffStack.tif" ]]; then
    echo "Missing single-channel test recording or acquisition config in $SINGLE_RAW" >&2
    exit 1
fi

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

# Check the acquisition settings before preprocessing. A job can finish with the wrong timestamps.
python - "$PARENT_PROJECT_DIR/immobilized_single_channel" <<'PY'
import math
import sys
from pathlib import Path

from wbfm.utils.projects.physical_units import PhysicalUnitConversion
from wbfm.utils.projects.project_config_classes import ModularProjectConfig

path, = Path(sys.argv[1]).glob('*/project_config.yaml')
project = ModularProjectConfig(str(path), log_to_file=False)
prep = project.get_preprocessing_config().config
units = PhysicalUnitConversion.load_from_config(project)
assert project.is_single_channel and project.config['red_fname'] == project.config['green_fname'], path
assert project.get_num_slices_robust() == prep['raw_number_of_planes'] == 14 and prep['starting_plane'] == 0, path
assert units.exposure_time == 20 and units.frames_per_volume == 15, units
assert math.isclose(units.time_delta_volume, 0.3), units
PY

# Sleep, waiting for the projects to be created
echo "Projects should have been created... starting to run the integration test"

# Immobilized projects exercise the warning for a missing background. Only barlow needs an override.
# Its green background fails the brightness check at ~85 counts above the recording's empty pixels.
function turn_off_background_subtraction {
    local CONFIGS
    CONFIGS=$(find "$1" -path '*/dat/preprocessing_config.yaml')
    if [ -z "$CONFIGS" ] || ! grep -q '^do_background_subtraction: true$' $CONFIGS; then
        echo "Error: no 'do_background_subtraction: true' line to switch off in $1/*/dat/preprocessing_config.yaml"
        exit 1
    fi
    sed -i 's/^do_background_subtraction: true$/do_background_subtraction: false/' $CONFIGS
}
turn_off_background_subtraction "$PARENT_PROJECT_DIR/barlow"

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

# Use short fits for these smoke tests. The single-channel fixture inherits the production seed default.
for f in immobilized_reference_seed immobilized_single_channel; do
    PROJECT_PATH="$PARENT_PROJECT_DIR/$f"
    SEGMENT_CONFIG="$REFERENCE_SEGMENT_CONFIG"
    if [ "$f" = "immobilized_single_channel" ]; then
        # Exercise the documented preset directly on the short green-only recording.
        SEGMENT_CONFIG="$CODE_DIR/alternative_project_defaults/immobilized_reference/segment_config.yaml"
    fi
    bash "$SLURM_UPDATE_COMMAND" -t "$PROJECT_PATH" -c "$NEW_CONFIG"
    bash "$SLURM_UPDATE_COMMAND" -t "$PROJECT_PATH" -c "$SEGMENT_CONFIG"
    for config in "$PROJECT_PATH"/*/4-traces/traces_config.yaml; do
        grep -qx 'seed_traces:' "$config" || { echo "Missing seed settings in $config" >&2; exit 1; }
        sed -i '/^seed_traces:$/a\  tracking:\n    iterations: 150' "$config"
        if [ "$f" = "immobilized_reference_seed" ]; then
            # The short-run preset also serves the mask-only test above.
            sed -i '/^seed_traces:$/a\  enabled: true' "$config"
        fi
    done
    bash "$COMMAND" -t "$PROJECT_PATH" -s traces $RUNME_ARGS
done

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

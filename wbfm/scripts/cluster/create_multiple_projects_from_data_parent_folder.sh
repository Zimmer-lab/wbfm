#!/bin/bash

# Create new projects from a folder of data subfolders
# This script is meant to be run on the cluster, or on a local machine with the data mounted
# Note that if you initialize projects on a non-linux machine, you may need to change the paths to the data and
# project directories (thus cluster is suggested)
#
# Usage:
#   bash create_multiple_projects_from_data_parent_folder.sh -t <DATA_PARENT_FOLDER> -p <PROJECT_PARENT_FOLDER> [preset=NAME]
#
# Example:
#   bash create_multiple_projects_from_data_parent_folder.sh -t /lisc/data/scratch/neurobiology/zimmer/wbfm/data -p/lisc/data/scratch/neurobiology/zimmer/wbfm/projects

function usage {
  echo "Usage: $0 -t DATA_PARENT_FOLDER -p PROJECT_PARENT_FOLDER [-n is_dry_run] [-b run_in_background] [preset=NAME]"
  echo "  -t: parent folder of data (required)"
  echo "  -p: parent folder of projects (required)"
  echo "  -n: dry run of this script (default: false)"
  echo "  -b: run in background (default: True)"
  echo "  preset=NAME: same segmentation preset as single project creation, e.g. preset=immobilized_reference"
  echo "  -h: display help (this message)"
  exit 1
}

# Get all user flags
run_in_background="True"
while getopts t:p:n:b:h flag
do
    case "${flag}" in
        t) DATA_PARENT_FOLDER=${OPTARG};;
        p) PROJECT_PARENT_FOLDER=${OPTARG};;
        n) is_dry_run=${OPTARG};;
        b) run_in_background=${OPTARG};;
        h) usage;;
        *) echo "Error: Unknown flag"; exit 1;;
    esac
done
shift $((OPTIND - 1))

if [ -z "$DATA_PARENT_FOLDER" ] || [ -z "$PROJECT_PARENT_FOLDER" ]; then
    usage
fi
if [[ $# -gt 1 || ( $# -eq 1 && $1 != preset=* ) ]]; then
    echo "Expected at most one preset=NAME after the flags, got: $*" >&2
    exit 1
fi

COMMAND="$(dirname "${BASH_SOURCE[0]}")/../0a-create_new_project.py"

# Only direct child directories are recordings. The parent itself may be named "worms".
# Folders of single channels (*_Ch0, *_Ch1, *_Ch0-BH, *_BH) are part of a recording
readarray -d '' -t folders < <(find "$DATA_PARENT_FOLDER" -mindepth 1 -maxdepth 1 -type d \
    \( -name '*worm*' -o -name '*animal*' \) -not -name '*_Ch[0-9]' -not -name '*[_-]BH' -print0)
channel_folders=$(find "$DATA_PARENT_FOLDER" -mindepth 1 -maxdepth 1 -type d \
    \( -name '*_Ch[0-9]' -o -name '*[_-]BH' \) -printf '  %f\n')
if [ -n "$channel_folders" ]; then
    echo "Skipping folders of single channels in $DATA_PARENT_FOLDER:" >&2
    echo "$channel_folders" >&2
fi
if [ "${#folders[@]}" -eq 0 ] && [ -n "$channel_folders" ]; then
    echo "$DATA_PARENT_FOLDER looks like one recording, but -t needs the folder that contains the recordings:" >&2
    echo "  -t $(dirname "$DATA_PARENT_FOLDER")" >&2
    echo "To create a project only for this recording, use 0a-create_new_project.py" >&2
    exit 1
fi
if [ "${#folders[@]}" -eq 0 ]; then
    echo "No recording folders matching *worm* or *animal* in $DATA_PARENT_FOLDER" >&2
    exit 1
fi
echo "Found ${#folders[@]} folders in $DATA_PARENT_FOLDER matching *worm* or *animal*"

# Foreground creation already returns the first error. Otherwise check the name before dispatch.
if [[ $# -eq 1 && ( "$run_in_background" == "True" || -n "$is_dry_run" ) ]]; then
    python "$COMMAND" check_preset with "$1" || exit 1
fi

for f in "${folders[@]}"; do
    EXPERIMENTER=${f##*/}
    ARGS=("project_dir=$PROJECT_PARENT_FOLDER" "experimenter=$EXPERIMENTER" "parent_data_folder=$f" "$@")
    if [ "$is_dry_run" ]; then
        echo "DRYRUN: Dispatching on folder: $f with EXPERIMENTER: $EXPERIMENTER"
    else
        echo "Dispatching on folder: $f with EXPERIMENTER: $EXPERIMENTER"
        if [ "$run_in_background" == "True" ]; then
            OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python "$COMMAND" with "${ARGS[@]}" &
            sleep 0.1 # Stagger the jobs slightly to avoid overwhelming the cluster scheduler
        else
            OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python "$COMMAND" with "${ARGS[@]}" || exit 1
        fi
    fi
done

if [ "$is_dry_run" ]; then
    exit 0
fi
if [ "$run_in_background" != "True" ]; then
    echo "Projects created: ${#folders[@]}"
    exit 0
fi

echo "===================================================================================="
echo "Dispatched ${#folders[@]} jobs in the background; they will finish in ~30 seconds if successful"
echo "Note that the jobs will print out their progress as they complete, and will mix messages"
echo "Expected message if successful:"
echo "INFO - 0a-create_new_project - Completed after 0:00:XX"
echo "===================================================================================="

# Running wbfm on the cluster of another lab

These steps set up the pipeline on a new SLURM cluster, from raw data to traces. For the analysis of behavior, see [the end of this page](#behavior).

**You need** a Linux cluster with SLURM, a folder that all nodes can see, and a GPU whose driver supports CUDA 12.1 or newer (see `CUDA Version` in the output of `nvidia-smi`). Without a cluster, skip step 3 and run the pipeline [on one computer](running_the_pipeline.md#actually-running-the-pipeline).

## 1. Install wbfm

```bash
git clone https://github.com/Zimmer-lab/wbfm.git /shared/wbfm
mamba env create -n wbfm -f /shared/wbfm/conda-environments/wbfm.yaml
conda activate wbfm
pip install --no-deps -e /shared/wbfm   # Uses the code in this folder, so that you can update it with "git pull"
```

## 2. Get the neural networks

They are not part of the code. Ask the Zimmer lab for these three, and copy them to a folder that all nodes can see:

| File or folder | For |
|---|---|
| `Students_and_Lukas_3d_zarr` (folder) | Segmentation |
| `superglue_neurons_5_datasets_07_08_uint16.ckpt` | Tracking |
| `superglue_neurons_5_datasets_adjacent_07_11_uint16.ckpt` | Tracking of adjacent volumes |

Then copy the file with the paths, and change `model_parent_folder` in `segmentation_paths` and in `tracking_paths`:

```bash
mkdir /shared/wbfm_settings
cp /shared/wbfm/wbfm/utils/projects/wbfm_config.yaml /shared/wbfm_settings/
```

Also delete the value of `red_channel_networks` there, unless you have the [networks that suggest neuron IDs](red_channel_neuron_ids.md).

## 3. Settings for SLURM

Our default settings contain names that only exist in Vienna. Copy the template for other clusters:

```bash
cp -r /shared/wbfm/wbfm/alternative_project_defaults/other_cluster /shared/wbfm_settings/new_project_defaults
```

Change `snakemake/cluster_config.yaml` in this folder. The comments in the file say how to find the names. Usually you only need:

- the partition and type of the GPUs, in `gpu_steps`
- less `mem` and `cpus_per_task`, if your nodes are smaller

New projects use this file. To use it in a project that already exists, copy it to the folder `snakemake` of the project, and then [refresh the project](updating_existing_projects.md#refreshing-the-snakemake-folder-of-an-old-project) to update its `RUNME.sh`.

## 4. One file with all settings

Create `/shared/wbfm_settings/activate.sh`:

```bash
. /path/to/conda/etc/profile.d/conda.sh
conda activate wbfm
export WBFM_CONDA_SETUP=". /shared/wbfm_settings/activate.sh"  # Used by cluster jobs
export WBFM_CONFIG_PATH=/shared/wbfm_settings/wbfm_config.yaml
export WBFM_NEW_PROJECT_DEFAULTS=/shared/wbfm_settings/new_project_defaults
# Remove the "#" at the start of a line if your cluster needs this setting. They are used for all jobs that have no other
# setting in cluster_config.yaml. The time is only for the job that controls the pipeline (normally 3 days)
# export SBATCH_PARTITION=general
# export SBATCH_ACCOUNT=my_lab
# export SBATCH_TIMELIMIT=1-00:00:00
```

Everybody runs `source /shared/wbfm_settings/activate.sh` before using wbfm.

## 5. Check everything

```bash
python -m wbfm.scripts.check_installation
```

This checks the environment, the networks, and if SLURM would accept each step. It does not start any jobs. At the end, it shows a command to check the GPU in a short job. Login nodes often have no GPU, so a check there says nothing.

## 6. Run one recording first

1. Create one project, from [microscope files](running_the_pipeline_zimmer_lab.md#before-creating-a-project) or from [NWB](running_the_pipeline.md#creating-a-project).
2. In its folder `snakemake`, check the steps with `bash RUNME.sh -n`, then start them with `bash RUNME.sh -s traces`. Keep the terminal open, e.g. with tmux.
3. Look at the time and memory that each job used, and adjust `cluster_config.yaml`:

   ```bash
   sacct -u $USER -S now-7days --format=JobName%40,State,Elapsed,MaxRSS,ReqMem
   ```

For many recordings, see [Creating multiple projects](running_the_pipeline_zimmer_lab.md#creating-multiple-projects). There, `-t` is the folder that contains the recordings, not a recording.

## Optional: the Barlow tracker

The [Barlow tracker](https://github.com/Zimmer-lab/barlow_track) (`use_barlow_tracker: true`) needs more packages and its own network. For the versions of pytorch and CUDA in `wbfm.yaml`:

```bash
pip install torch-geometric==2.6.1
pip install torch-scatter==2.1.2 torch-sparse==0.6.18 -f https://data.pyg.org/whl/torch-2.1.2+cu121.html
pip install --no-deps git+https://github.com/Zimmer-lab/barlow_track@main
python -m wbfm.scripts.check_installation --barlow
```

Set the path of the network as `barlow_model_path`, in `snakemake/snakemake_config.yaml` of each project. To change it for all new projects, copy this file from `/shared/wbfm/wbfm/new_project_defaults/snakemake` to `/shared/wbfm_settings/new_project_defaults/snakemake`, and change it there.

## Common problems

| Message or problem | Solution |
|---|---|
| `Invalid generic resource (gres)`, `Invalid feature specification`, `invalid partition` | Step 3. Projects have their own copy of `cluster_config.yaml` |
| `ml: command not found`, or an error about `p7zip` | Ignore it: 7z is not needed anymore. If a step stops there, delete the line with `ml p7zip` in the `pipeline.smk` of the project |
| `no setting gres for the step` | The project is from an old version. Copy the current `cluster_config.yaml` to it (step 3) |
| Tensorflow finds no GPU | Ignore it. The segmentation runs without a GPU, and all other steps to the traces use pytorch |
| Scripts for single steps (`*_step_dispatcher.sbatch`): invalid partition or qos | They have settings from Vienna. Set `SBATCH_PARTITION` and `SBATCH_QOS` |
| Changes in the code have no effect | The first line of the check (step 5) shows which copy of the code is used. If it's not yours, repeat the last command of step 1 |
| `threads` in `pipeline.smk` is larger than `cpus_per_task` | This is no problem. SLURM limits each job to `cpus_per_task` |

## Behavior

The targets `behavior` and `traces_and_behavior` do not work on other clusters without changes: the steps `sam2_segment`, `dlc_analyze_videos` and `coil_unet` in `pipeline.smk` load software from places that only exist in Vienna. You also need two more conda environments and the networks in the section `behavior_paths` of `wbfm_config.yaml`. If you want to use them, please [open an issue](https://github.com/Zimmer-lab/wbfm/issues).

# Fluorescence traces for immobilized worms

Use this workflow if the same neurons stay visible as the worm drifts. For a freely moving worm, follow the [tracking guide](running_the_pipeline.md).

## Quick start

Use these steps for one NDTiff recording with one channel or a stable red label. See [channel selection](#which-channel-should-i-use) if green is the stable label or the channels mark different cells. For [NWB files](#nwb-input) or [a batch of recordings](running_the_pipeline_zimmer_lab.md#creating-multiple-projects), use the linked creation instructions.

1. **Create a project with the immobilized preset.** [Activate the wbfm environment](../README.md#running-the-full-pipeline-zimmer-lab) and start in the repository folder. Replace the paths and `worm13` with your own values. Choose the [recording folder](data_folder_organization.md#ndtiff) that contains `config.yaml` and the channel folders. The software counts the planes automatically.

   ```bash
   python wbfm/scripts/0a-create_new_project.py with \
     project_dir=/path/to/projects \
     experimenter=worm13 \
     parent_data_folder=/path/to/recording \
     preset=immobilized_reference
   ```

2. **Run on the cluster.** The creation command prints the path to `project_config.yaml`. Use the folder containing that file as `/path/to/project` below. Keep the terminal open until the workflow finishes.

   ```bash
   cd /path/to/project/snakemake
   bash RUNME.sh -s traces
   ```

Find your results in **`4-traces/red_traces.h5`** and **`4-traces/green_traces.h5`**. With one channel, both files contain the same signal.

## Troubleshooting

### Which channel should I use?

With one channel, leave the settings alone. This includes green saved as Ch0. To check which recording the software used, open `project_config.yaml`. Under `dataset_params`, `single_channel_folder` identifies the folder. Both `red_fname` and `green_fname` should point to it.

With two channels, the software uses red to locate neurons and measures both signals. Check the images before starting the run.

- **Green stays visible throughout.** In `project_config.yaml`, set `segment_and_track_on_green_channel` to `true` under `dataset_params`.
- **The two labels mark different cells.** In `1-segmentation/segment_config.yaml`, set `sum_red_and_green_channels` to `true` under `segmentation_params`. Leave green-only selection off.
- **Only one channel is useful.** To use Ch1 alone, add `dataset_params.single_channel_folder=Ch1` to the creation command in step 1. The text must match [exactly one fluorescence folder](single_channel_design.md#choosing-the-channel). Both trace files will contain that signal.

### Background warning or error

For new NDTiff projects, preprocessing subtracts the background from every volume by default. If the automatic search finds no background for one of the channels, you’ll see a warning. Processing continues without subtraction for any channel. Check `background_subtraction_applied` in `dat/preprocessing_config.yaml` after the run.

Preprocessing stops with `BackgroundSubtractionError` if several recordings match, a path you supplied is missing or the background fails validation. Check the image size and camera settings. Set `background_fname_red` and `background_fname_green` in the same file to the correct paths. For one channel, use the same path for both. To skip subtraction deliberately, set `do_background_subtraction` to `false`.

### NWB input

For an NWB file, replace the first command with the command below. Then continue at step 2. Check the [NWB channel order and units](nwb_format.md) if the images look wrong.

```bash
python wbfm/scripts/0-create_new_project_from_nwb.py with \
  project_dir=/path/to/projects \
  nwb_file=/path/to/recording.nwb \
  copy_nwb_file=True \
  unpack_nwb=True \
  preset=immobilized_reference
```

### NDTiff planes and timing

Each recording can have a different number of planes. Compare the counts printed during project creation with the microscope settings.

- **Wrong depth.** The NDTiff index gives the number of saved planes. If it has no count, the software warns you and uses `num_z_planes` from the acquisition config. For an older project with the wrong depth, start a new project in a separate folder. Keep any manual edits in the original.
- **Timing warning.** Check `exposure_time` in milliseconds in the acquisition `config.yaml`. Count all exposures, including discarded planes. For example, 14 saved planes and one discarded plane at 20 ms each give 300 ms per volume.
- **Missing flyback count.** Flyback is the return trip between volumes. Set `flyback_saved` to `true` if every exposure was saved. Otherwise enter `num_flyback_planes_discarded` in the acquisition config. Zero is valid.
- **Wrong spacing.** If the microscope step differs from 1.5 µm, set `zimmer_um_per_pixel_z` under `physical_units` in `project_config.yaml`. The project does not import `z_step_size`.
- **Incomplete last volume.** The reader fills missing planes with zeros. Exclude that sample from analysis. To omit it from the run, set `num_frames` under `dataset_params` to the number of complete volumes before launching.
- **Unwanted planes at the start of each volume.** Set `starting_plane` in `dat/preprocessing_config.yaml` before preprocessing. Zero keeps all planes. One skips the first. Leave the detected plane counts alone.

### The job is slow or stops

Run one workflow per project. Check the queue with `squeue -u "$USER"`. Read the failed step's log in the project's `log/` folder and the job log in `snakemake/`. To preview the planned jobs, run `bash RUNME.sh -n -s traces` from `snakemake/`.

For a local run, use `bash RUNME.sh -c -s traces` from that folder. Segmentation needs enough memory for several volumes at once. Trace fitting uses a GPU when available. It can run on a CPU but takes longer. Check the time and memory limits in `snakemake/cluster_config.yaml` if the cluster stops the job.

### Neurons are missing or change identity

Check the channel, plane count and contrast first. Most recordings need no changes to segmentation. If the problem persists, see [Checking and repairing segmentation](immobilized_segmentation.md).

### The workflow cannot find the masks

Keep the mask ZIP files intact. If an older project expects a folder and the masks are now zipped, follow the migration command printed during [workflow refresh](updating_existing_projects.md). Run it in the project that reported the error. After an interrupted run, keep the masks, metadata and tracking files from the same run together.

### Trace fitting failed

Check the step 4 log. Once the job has stopped, fix the reported problem and repeat the run command in the [quick start](#quick-start). If the log reports a conflict between trace types, restore the original settings or start a separate project. Keep the existing results.

[Details of the method](immobilized_method_details.md) explains how the software measures fluorescence, what the files contain and how manual corrections affect the results.

# How the immobilized workflow measures fluorescence

The [quick start](immobilized_reference_segmentation.md#quick-start) uses the `immobilized_reference` preset. It divides the recording into overlapping time windows called runs. In each run, step 1 aligns the images, locates neurons and follows their motion. It also supplies the tracks, so the workflow skips the usual tracking steps.

By default, the workflow fits a signal for each neuron found in the first run. You can also [measure mask traces only](#mask-traces-only).

## Reading the results

Use `4-traces/red_traces.h5` and `4-traces/green_traces.h5`. Each row is a volume. Each column is a neuron detected in the first run, such as `neuron_003`. These neurons are called **seeds**. The values estimate fluorescence in each channel. They are separate measurements, even when both channels helped locate the neurons. For a single channel the two files are identical.

### How seed traces work

1. Step 1 gives each seed a fixed identity. A neuron first detected in a later run gets no new column.
2. The software averages aligned volumes within each run. It fits a blurred 3D shape to each neuron in the mean image. It also models nearby cells so their light can be separated from the seed's signal.
3. For each new run, the software predicts where each seed moved. A matching detection anchors the fit. Otherwise, the fit stays close to the prediction or uses a nearby unclaimed detection.
4. For each volume, the software estimates the brightness of all cells together. It fits the background separately in each plane. Brightness cannot be negative. Two touching neurons share the light in the overlap.
5. The software uses the shared volumes to scale each neuron's signal to the preceding run. By default, it needs 20 shared samples. A run with too few samples stays unscaled.

A value in every volume does not prove that the correct cell was followed. Check the images when two neurons appear to merge or a trace jumps between runs.

### What to keep

| Location | Contents |
|---|---|
| `1-segmentation/` | The masks and their metadata. Keep all of `reference_segmentation/`, including `segments.npz`, `tracks_stitched.h5` and every `segment_*/` folder. |
| `2-training_data/` and `3-tracking/` | Short sections of tracks called tracklets, their assignments and the combined tracks. |
| `4-traces/seed_traces/` | Fitted shapes, positions in `seed_tracks.npz` and brightness estimates before joining runs. Check `qc_seed_tracking.csv` for merged or recovered seeds and `qc_seed_stitching.csv` for scale changes. |
| `4-traces/red_mask_traces.h5` and `4-traces/green_mask_traces.h5` | Intermediate measurements from the masks. These include positions, voxel counts and intensity sums. Keep them for the explorer, curation, paper traces and NWB export. |
| `4-traces/all_matches.pickle` and `4-traces/reindexed_masks.zarr.zip` | Assignments between masks and tracks, and masks labelled by track. |
| `4-traces/paper_traces*.h5` | Processed signals derived from the mask measurements. The default is ΔF/F for one channel and ΔR/R for two. |

Step 4 records the intermediate mask paths in `traces.red` and `traces.green` in `4-traces/traces_config.yaml`. These paths let `ProjectData` and the tools that need positions continue to read the mask tables. The seed tables contain only fluorescence. The trace explorer and NWB export therefore show mask-based results.

### Existing projects

Older presets keep their original defaults. Older projects can have mask measurements in the standard files and seed measurements in separate files. Leave these files in place. The Python reader `wbfm.pipeline.seed_traces.read_seed_traces` takes the `4-traces/` folder and reads the seed pair in either layout. It rejects mixed or inconsistent tables.

You can still curate these projects. To fit seeds again, use a fresh project. The workflow stops before it can delete the original mask tables, even with an older copy of `pipeline.smk`.

### Mask traces only

This option keeps the same segmentation and skips the seed fit. The software sums the fluorescence inside each neuron's moving 3D mask. A missing mask can leave a gap in the trace. Light from a neighbour can enter the sum.

Use this method to compare with older mask traces or when you want manual track corrections to change the reported signals. Older projects with a single reference (`segment_volumes: null`) also need masks.

Create a separate project with `preset=immobilized_reference`. Before the first run, open `4-traces/traces_config.yaml` and add `enabled: false` under the existing `seed_traces` heading.

```yaml
seed_traces:
  device: auto
  enabled: false
```

Run the workflow as usual. This setting overrides the preset. The files `red_traces.h5` and `green_traces.h5` in `4-traces/` will contain the mask tables. The workflow stops if those files already contain seed traces.

## Curation and reruns

**Editing a track changes the mask measurements.** Seed identities come from the first run and stay fixed when you split or rename a track. The curation script rebuilds the mask and paper traces. It leaves the seed values alone.

Run these commands from the repository folder. Use the same project path throughout.

1. Open the explorer. Select the suspect mask and inspect the tracklets on each side of the change. Split or reassign the affected tracklet. Save the matches and reopen the project to check them.

   ```bash
   python wbfm/gui/trace_explorer.py -p /path/to/project/project_config.yaml --load_tracklets --force_tracklets_to_be_sparse
   ```

2. Apply the saved corrections.

   ```bash
   python wbfm/scripts/postprocessing/3b+update_after_manual_annotation.py with project_path=/path/to/project/project_config.yaml
   ```

The script records the completed extraction in Snakemake. If the workflow is locked or outdated, the script warns that the next workflow run may repeat step 4. Preview the jobs with `bash RUNME.sh -n -s traces` in the project's `snakemake/` folder.

### Repeating an extraction

After changing the trace settings or rerunning segmentation, run step 4. It rebuilds the mask measurements and, if enabled, the seed traces.

```bash
python wbfm/scripts/4-make_final_traces.py with project_path=/path/to/project/project_config.yaml
```

If only the seed fit needs repeating, use the following script in a project with seed traces enabled. It needs the step 1 files and the preprocessed videos. It refuses to overwrite a mask table.

```bash
python wbfm/scripts/postprocessing/4+calc_seed_traces.py with project_path=/path/to/project/project_config.yaml
```

A failed seed fit fails step 4. The file `raw_traces_complete.npz` records completion of the mask measurements only. Disabling paper traces still runs the seed fit.

After a workflow failure, Snakemake may remove `all_matches.pickle` and `reindexed_masks.zarr.zip`. The seed script only rebuilds the two channel files. The current workflow repeats step 4 if any of these four files is missing. Older workflows may check only the channel files. If a file is still missing, run the full step 4 command above.

If only the paper traces failed, the final channel files remain usable. Correct the logged error and rebuild the paper traces.

```bash
python wbfm/scripts/postprocessing/4+export_paper_traces.py with project_path=/path/to/project/project_config.yaml
```

The rebuild reads the mask tables and respects `num_frames`. It can run with the microscope offline if the volume rate and voxel spacing are stored locally. The marker stores the channel mode and the random state used for the paper calculation. Use the same BLAS thread count for exact numerical comparisons. A failed rebuild restores the previous paper files.

## How mask measurements work

### Why does a voxel sum over the GUI mask differ from my trace?

The explorer shows a mask at a whole-pixel position from one run. Step 4 usually measures a fixed 3D shape at a more precise position between pixels. It blends measurements from overlapping runs when the two positions agree. The seed fit estimates brightness separately from both.

For a fresh mask extraction, a cell must have at least one visible voxel in that volume. Removing the last voxel suppresses the measurement. Other edits leave the fitted mask sum alone if a run supplies it. For merged or hand-drawn labels without a run measurement, step 4 uses the displayed voxels.

The following calculation describes the mask measurement for one neuron and channel. Here `mask` selects the visible voxels. `run_sum` is the accepted measurement after offset subtraction, or `None` if unavailable.

```python
if not mask.any():
    signal = 0.0
elif run_sum is None:
    signal = image[mask].sum() - offset * mask.sum()
else:
    signal = run_sum
```

To measure exactly the displayed voxels, use these mask settings in `4-traces/traces_config.yaml`. Whole-pixel movements and changes between runs can then introduce jumps.

```yaml
reference_traces:
  placement: rounded
  voxels: per_volume
  crossfade: false
```

During curation, older mask tables can retain measurements made during gaps in the displayed masks. Direct extraction applies the current visible-voxel rule throughout.

### Offset

Step 4 estimates a camera offset for each channel. It subtracts this value from each voxel in a mask. It records the value in `traces.subtracted_offsets` so later steps do not subtract it again.

The calculation samples up to 20 volumes. It takes every plane and every fourth pixel along each image axis.

```python
import numpy as np

frames = np.linspace(0, len(video) - 1, min(20, len(video))).astype(int)
levels = []
for t in frames:
    sample = np.asarray(video[t], dtype=np.float32)[:, ::4, ::4]
    levels.append(np.nanpercentile(sample, 10))
offset = np.median([level for level in levels if np.isfinite(level)])
```

Step 4 stops if no finite estimate exists. To keep raw sums and subtract the preprocessing value `reset_background_per_pixel` later, use the following setting.

```yaml
reference_traces:
  offset: null
```

Curation preserves the original units of older sums unless you specify an offset.

### Differences between runs

Check `4-traces/qc_blend.csv` for the sampling method and the number of cells measured from only one run at a boundary. By default the software skips blending if the median distance between the two positions exceeds three pixels in the image plane.

The optional `level_match` setting under `reference_traces` scales each run to the middle run using the median signals in the overlap. It requires offset subtraction. It skips pairs with too few shared samples or a scale ratio above 1.25. Check large factors in `qc_level_match.csv` against the images. A large difference can mean the two runs followed different cells.

### Borrowing raw HDFs

For a paper-only rebuild, point the receiving project's `traces.red` and `traces.green` to the owner's **mask tables**. Use the same channel mode and volume calibration. If you copy the completion marker, use the one from those tables.

Copy the owner's `traces.subtracted_offsets` if present. Otherwise clear that entry and copy `reset_background_per_pixel` from the owner's preprocessing settings. This example shows the transfer for two `ModularProjectConfig` objects.

```python
offsets = owner.get_traces_config().config['traces'].get('subtracted_offsets')
target = borrower.get_traces_config()
if offsets:
    target.config['traces']['subtracted_offsets'] = offsets
else:
    target.config['traces'].pop('subtracted_offsets', None)
    prep = borrower.get_preprocessing_config()
    source = owner.get_preprocessing_class(do_background_subtraction=False)
    prep.config['reset_background_per_pixel'] = source.reset_background_per_pixel
    prep.update_self_on_disk()
target.update_self_on_disk()
```

## Acquisition and NWB details

For NDTiff, project creation compares the first two volume intervals with camera image numbers and the exposure time. When they agree, it infers the discarded exposures. Otherwise it keeps the configured timing. A supplied `physical_units.volumes_per_second` overrides the calculation. Cropping saved planes does not change the acquisition time.

For NWB, the file supplies the volume rate in Hz. Channel order follows the [NWB conventions](nwb_format.md). NWB imports start with background subtraction off because the file contains no separate background recording. For fewer than ten volumes, preprocessing uses every available volume to estimate the intensity scale.

NWB export records the original neuron name in `project_neuron_id`. The explorer matches channels by these IDs or by a shared table of regions of interest. Ratio traces use only matched neurons. If the channels cannot be matched, inspect each channel separately. Re-export older files when neuron labels are ambiguous.

For single-channel projects the paper calculation uses ΔF/F even if an NWB file contains two copies of the signal. Older imports without a saved channel mode use the channel count in the registered NWB file.

# Checking and repairing segmentation

Use this guide if neurons disappear, merge or change identity. Start with the [channel and acquisition checks](immobilized_reference_segmentation.md#troubleshooting). Keep a copy of any manual edits. Changing segmentation can change the neuron numbers.

## Locate the problem

Step 1 aligns the images in each run and builds a reference image. StarDist detects the cells in that image. The software moves the resulting masks with the worm and links cells between runs.

Open `1-segmentation/reference_segmentation/qc_runs.csv`. Run 1 corresponds to `segment_00/`. Volume numbers start at zero. Each run includes its start volume and stops just before its end volume.

| Observation | What to check |
|---|---|
| Few or no cells in a run | Inspect the raw planes, the reference channel and `diagnostics/maxproj.png`. Compare `single_p10` with `floor_p10` in `maxproj_summary.csv`. Check for a dim start or a sudden stage movement. |
| Dim cells missing | Compare the detection counts before and after the brightness cutoff. An older saved run may lack the first count. |
| Cells disappear within a run | Look for a drop in `mean_presence`, the fraction of expected mask observations that were present. Compare the raw images and the masks. |
| Many new identities at one boundary | Check how many cells linked to the previous run. Inspect the same cells on both sides of the boundary. A failed link can give one cell two names. |

A quality check accepts a small patch of image only if its brightness varies enough to measure motion. A flat patch cannot give a reliable correlation. An 8 × 8 patch can pass this check. A mask patch needs at least two pixels along each side.

## Change one setting at a time

Use a fresh project for a new segmentation of curated data. Apply the `immobilized_reference` preset first. The older `immobilized` preset uses a different method. The settings below belong under `reference_segmentation_params` in `1-segmentation/segment_config.yaml`.

| Problem | Setting |
|---|---|
| The worm drifts too far within a run | Shorten `segment_volumes` and `segment_overlap` together. Both start at 150. A run covers its own interval and extends into the next one. Leave at least three sampled volumes in each overlap for linking. |
| The job runs out of memory | Set `segment_parallel_runs` to 1 to process one run at a time. Automatic scheduling estimates memory and available CPUs. The log shows its estimate. Changing this setting can reuse finished runs. |
| The cutoff excluded real neurons | Increase `max_number_of_objects` from 220 after checking the dim detections. Dense recordings with two labels may need 400. The limit applies separately to each reference. |
| A neuron disappears for a few runs | Try `segment_carry_runs` of 2. The default is 0. Check each rescued identity. A link needs at least half the template voxels to remain usable throughout the gap. If a mask is carried, the mask measurements use rounded positions. |
| A cell jumps between planes | Check `segment_shared_centre` and `segment_shared_centre_tol`. With `chain_tight`, the previous position is used while the shared centre stays within 0.75 planes of the local detection. Otherwise the mask is centred locally. |

For a StarDist import or model error, check that the worker uses the same wbfm environment as the submitting machine. The preset requests `students_and_lukas_3d_zarr`. Check `segmentation_paths.model_parent_folder` in the [installation configuration](../README.md).

### Shallow recordings and motion estimates

With one or two planes the software estimates motion in the image plane only. Axial motion requires at least three overlapping planes. A three-plane recording therefore keeps its original plane positions. StarDist allows detections near the top and bottom when its usual border would exclude every score.

With nearest-plane interpolation, registration and mask placement use the same rounded axial shift. Fixed motion windows assign each shift to the middle of the window. A final window with one frame uses its full shift. Older runs without `motion_convention_version` in `motion.npz` retain their original convention when replayed.

### Optional checks for difficult links

Re-identification can compare cells with SuperGlue and Barlow networks. Both must agree to add a link or change an overlap match. The default vote thresholds are four for SuperGlue and five for Barlow. Fewer than five Barlow networks must agree unanimously. A custom list must contain at least one network.

SuperGlue uses a common intensity scale for both runs. For floating-point recordings it uses the preprocessing gain if it preserves contrast. For an uncalibrated channel or the sum of both channels it uses the sampled peak of the registration signal.

## Recover a run

Wait for the previous job to stop. If masks already exist, use the direct scripts below. Snakemake removes declared outputs before it starts a scheduled rule. The direct segmentation script verifies the replacement ZIP before removing an older mask directory.

- If `reference_segmentation/step1.incomplete` exists, rerun step 1. A successful retry clears it.
- If the log reports incompatible saved settings, move the named `segment_XX/` folder to a backup location. Leave the other runs in place. Do the same for an old run that missed cells after a dim opening.
- If restoring a backup, restore the masks, metadata, `reference_segmentation/` and automatic tracks from the same run.
- For borrowed masks, keep the owner's run folder next to the masks. If the owner stored it elsewhere, set `output_folder` to the absolute path of the folder containing `reference_segmentation/`.

Run step 1 from the repository folder. Keep `start_volume` at zero.

```bash
python wbfm/scripts/1-segment_video.py with project_path=/path/to/project/project_config.yaml
```

Once step 1 succeeds, repeat step 4. Use this sequence after changing the summed-channel setting too. Snakemake may miss that change.

```bash
python wbfm/scripts/4-make_final_traces.py with project_path=/path/to/project/project_config.yaml
```

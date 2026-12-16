# Reference segmentation for immobilized recordings

Use this mode for immobilized recordings, where neurons drift but stay recognizable over tens to hundreds of volumes. Step 1 segments overlapping runs of the recording and links the neurons across them; step 4 extracts traces. For freely moving animals, use the ordinary tracking workflow.

## Quick start

For a two-channel recording with a stable red label. Everything after this section is reference, for when something goes wrong or your recording differs.

1. Create the project:

   ```bash
   python wbfm/scripts/0a-create_new_project.py with project_dir=/path/to/projects \
     experimenter=worm13 parent_data_folder=/path/to/acquisition
   ```

2. Use the reference segmentation, with the project path the script printed:

   ```bash
   project=/path/to/created/project
   cp wbfm/alternative_project_defaults/immobilized_reference/segment_config.yaml "$project/1-segmentation/"
   ```

3. Turn on seed traces: in `$project/4-traces/traces_config.yaml`, change `seed_traces: {}` to `seed_traces: {enabled: true}`.

4. Run:

   ```bash
   cd "$project/snakemake"
   bash RUNME.sh
   ```

The traces are in `$project/4-traces/red_seed_traces.h5` and `green_seed_traces.h5`.

### Which traces to use

**For immobilized recordings, use the seed traces** (`red_seed_traces.h5` / `green_seed_traces.h5`). Step 4 also writes the mask traces (`red_traces.h5` / `green_traces.h5`, and the processed `paper_traces*.h5` made from them). Mask traces sum each neuron's mask, so they have no value in volumes where the neuron was not segmented or linked, and light from a touching neighbour spills in. Seed traces have a value for every neuron in every volume and share overlapping light between neighbours; see [Seed traces](#seed-traces-recommended) for how.

Seed traces are raw red and green brightness per volume (columns `neuron_XXX`, by step-1 identity). The paper traces, the GUI and NWB export still use the mask traces, and curation does not change the seed traces. Compute the ratio (green / red) and any normalization yourself.

## Create the project and choose the channel

Activate the wbfm environment and run these commands from the checkout containing the production preset. Check the imported package and model in that environment, including on SLURM workers. The lab model path is set by `segmentation_paths.model_parent_folder` in the [wbfm installation config](../README.md).

```bash
repo="$PWD"
python -c 'from wbfm.utils.segmentation.util import utils_reference_segmentation as r; print(r.__file__)'
CUDA_VISIBLE_DEVICES= python -c "from wbfm.utils.segmentation.util.utils_model import get_stardist_model; get_stardist_model('students_and_lukas_3d_zarr')"
```

Choose one creation command. Replace the example paths with your acquisition and destination.

```bash
# NDTiff acquisition folder containing *_Ch0 (red), *_Ch1 (green) and acquisition config.yaml
python wbfm/scripts/0a-create_new_project.py with project_dir=/path/to/projects \
  experimenter=worm13 parent_data_folder=/path/to/acquisition

# NWB with CalciumImageSeries or RawCalciumImageSeries, volume rate in Hz and axes T,X,Y,Z[,C]
python wbfm/scripts/0-create_new_project_from_nwb.py with project_dir=/path/to/projects \
  nwb_file=/path/to/recording.nwb copy_nwb_file=True unpack_nwb=True
```

For NDTiff, check the per-plane exposure in milliseconds (`physical_units.exposure_time`, normally from the raw config) and `dat/preprocessing_config.yaml` fields `raw_number_of_planes` and `starting_plane`. NWB channel order is positional. Inspect the preprocessed red and green layers and check which neurons stay visible through the recording. [NWB conventions](nwb_format.md)

For a raw NWB recording shorter than ten volumes, preprocessing uses all available volumes to estimate the intensity scale.

| Recording | Reference channel |
|---|---|
| Two channels, stable red label | Default red. Step 4 measures both fluorescence channels. |
| Two channels, stable green label | Set `dataset_params.segment_and_track_on_green_channel: true` in `project_config.yaml`. Segmentation metadata brightness still uses red. |
| One fluorescence channel | Project creation detects this and aliases both names to the one video. Verify `dataset_params.single_channel_folder` (the raw channel folder used, e.g. `..._Ch0` or the string given at creation such as `Ch1`; old projects: `single_channel: true`; see [single_channel_design.md](single_channel_design.md)) and the input filenames. Both raw trace HDFs contain the same signal. |
| Distinct neuron populations in red and green | Set `segmentation_params.sum_red_and_green_channels: true` in the segment config after installing the preset below (the copy resets it), and turn green-only selection off. Step 1 uses the voxel-wise sum for motion estimation and StarDist. Step 4 extracts red and green traces separately. Snakemake does not track this setting: after changing it in a finished project, rerun step 1 and then step 4 with the direct commands under [Curation, reruns and recovery](#curation-reruns-and-recovery). |

## Enable and tune

Use the new project path printed by the creation script. Install the production preset in a fresh project. Generic new projects start in `3d`. The ordinary `immobilized` preset also uses a different workflow.

```bash
project=/absolute/path/to/created/project
cfg="$project/project_config.yaml"
cp "$repo/wbfm/alternative_project_defaults/immobilized_reference/segment_config.yaml" \
   "$project/1-segmentation/segment_config.yaml"
cmp "$repo/wbfm/new_project_defaults/snakemake/pipeline.smk" "$project/snakemake/pipeline.smk"
```

In `1-segmentation/segment_config.yaml`, `segmentation_type: reference_propagation` selects the mode. Tune the sibling mapping `reference_segmentation_params`.

| Setting | Starting value and when to change it |
|---|---|
| `segment_volumes` / `segment_overlap` | **150 / 150**. Start a run every 150 core volumes and extend it into the next core by up to 150. A short tail joins the previous core. Shorten both for excessive drift within a run or to reduce peak memory. Keep enough overlap for at least three sampled volumes per link. |
| `segment_parallel_runs` | **auto** (also YAML `null`). Compute uncached first passes concurrently. A positive integer sets the maximum simultaneous runs. Set **1** for sequential execution. Changing this option reuses successful run caches. |
| `max_number_of_objects` | **220** brightest detections per reference, ranked by mean intensity. Inspect dim objects when the cap is hit. If they are real neurons in dense dual-label data, try **400**. A high recording-wide identity count can also come from broken links. |
| `segment_carry_runs` | **0**. Try **2** to bridge intermittent detections. For a gap link, step 1 keeps only the template voxels that fit inside the image and are free at every run placement, including carries. If fewer than half the template voxels remain, step 1 logs the rejected gap link and keeps separate identities. Step 4 then reports separate traces across that boundary. Check the recovered identities. If masks are actually carried, step 4 automatically uses rounded per-volume measurements with crossfading. |
| `segment_shared_centre` / `segment_shared_centre_tol` | **chain_tight / 0.75**. Chain placement from the previous run while the shared centroid stays within 0.75 z planes of the local detection. Otherwise recenter on the local mask. Inspect axial jumps at run switches. Changing the centre can reuse first-pass motion and detections. |
| `segment_link_reid` / `segment_link_reid_barlow_networks` | Re-identification is optional. SuperGlue uses one 8-bit intensity scale for both runs in a match. For float recordings it uses the selected channel’s preprocessing gain when it preserves contrast, or the sampled peak of the registration signal for an uncalibrated channel or a red–green sum. Adding a link or overriding an IoU partner requires both matchers to agree, with at least four SuperGlue votes and five Barlow votes. A Barlow ensemble with fewer than five networks requires unanimity. When Barlow is enabled, a custom list must contain at least one network. |

With one or two z planes, Step 1 tracks XY motion alone. Axial motion estimation needs at least three overlapping planes, so a three-plane recording keeps its original plane positions. For both reference detection and carry rescue, StarDist allows detections at the axial edges when its normal border would exclude every score inside the recording. With `flow_z_interp: nearest`, registration, mask placement and the optional depth gate use the same rounded axial displacement (for example, +0.5 rounds to 0 and +1.5 to +2).

With fixed motion windows (`flow_adaptive_step: null`), Step 1 assigns each measured displacement to the midpoint of the frames in that window. A final window containing a single frame applies its full measured displacement there. The twitch check uses neighbouring registered frames when available. New first passes record `motion_convention_version` in `motion.npz`. When the key is absent, carry and registered-movie replay use the historical window centres and nearest-plane rounding. To recompute one with the new conventions, archive its `segment_*/` directory before rerunning step 1.

A complete 8 × 8 motion tile or mask-matching patch can pass its quality gate when it has intensity variation. The matching patch (`flow_mask_patch`) must cover at least two image pixels. A flat patch has undefined correlation and fails the mask-quality gate even with local search enabled.

## Launch and monitor

From the project-local workflow, dry-run first, then choose one launch command. The default identity tracks let the `traces` target skip steps 2 and 3 and behavior. An older project's Snakefile may need refreshing. The default workflow accepts finished, unzipped masks borrowed from another project. If the owner has since zipped them and the borrower’s input records still name the directory, refresh stops and gives a migration command. Run it on the borrower, then retry the refresh. For alternative workflows with fixed local mask outputs, follow the command for the store named in the message. [Updating an existing project](updating_existing_projects.md)

```bash
cd "$project/snakemake"
bash RUNME.sh -n -s traces
bash RUNME.sh -c -s traces    # local
# or, from the cluster
bash RUNME.sh -s traces       # SLURM
```

Auto scheduling budgets up to four workers per simultaneous run. It uses CPU affinity, the workflow's thread allocation, `SLURM_CPUS_PER_TASK` and an explicitly configured `n_workers` as CPU ceilings. It fits the largest uncached run into 85% of available memory, accounting for host, cgroup and SLURM memory limits. The estimate includes the model, worker volumes and adaptive slab flow fields. Both segmentation rules request 40 threads. The standard, long-video and short-video SLURM profiles allocate 40 CPUs and 256 GiB for 36 hours, 60 hours and 1 hour, respectively. When refreshing an older profile, a missing `alt_segmentation` entry inherits the project’s `segmentation` settings. An explicit run count overrides the automatic memory limit. Check the estimated GiB and chosen concurrency in the project log.

On the short test recording (22 × 650 × 900 voxels, six slabs), three simultaneous first passes used 5.1–5.4 GiB each at peak, sampled as the summed resident size of a run process and its workers. The estimate was 9.7 GiB for the longest 40-volume run. At 300 volumes, one float16 flow field takes 3.92 GiB (300 × 6 slabs × 2 components × 650 × 900 × 2 bytes). The four-worker estimate is 23.3 GiB per run including temporaries, model and worker volumes.

Run only one controller per project. From another terminal, use `squeue -u "$USER"` on SLURM and read `snakemake/log_snakemake_step-<jobid>.out`. Both execution modes write project logs. Stage times and the first-pass ETA appear in the step-1 log. Linking, shared-mask propagation, stitching and metadata follow the first pass.

```bash
ls -t "$project"/log/step_{1,4}*.log
ls "$project"/1-segmentation/reference_segmentation/segment_*/run_params.json
tail -f "$(ls -t "$project"/log/step_1*.log | head -1)"  # Ctrl-C to stop watching
```

For comparison, a local CPU run on 62 volumes of 22 × 650 × 900 voxels took **16 min 45 s** from project creation through trace plots. It ran the first passes sequentially with the short 20/20 preset, three uncached runs, 24 available cores and four OpenMP threads. The slowest run's first pass took 4 min 11 s. Production 150/150 runs process more volumes per reference.

A later back-to-back check on the shared machine used the same short preset and CPU limits. The fresh sequential control took 1 h 36 min 53 s through trace plots. Three concurrent first passes with four workers each brought that to 54 min 18 s. The first passes themselves took 48 min 56 s sequentially and 21 min 58 s concurrently. Mask, track and trace arrays matched bitwise.

## Outputs and quality checks

- **Step 1.** `1-segmentation/segment_config.yaml` points to the stitched raw masks (normally `masks.zarr.zip`) and `metadata.pickle`. Keep the entire `reference_segmentation/` folder, including `segments.npz`, `tracks_stitched.h5` and every `segment_*/`. Step 4 needs the per-run measurements. Step 1 also writes `2-training_data/all_tracklets.pickle`, `3-tracking/global2tracklet.pickle` and `3-tracking/postprocessing/combined_3d_tracks.h5`.
- **Run QC.** Run 1 in `reference_segmentation/qc_runs.csv`, the max-projection table and figure, and the step-1 log corresponds to `segment_00/`. The project diagnostics table uses the same one-based `run` and also returns the zero-based `segment_index` for segmented runs. A single-reference run writes one QC row covering the full processed range. Volume numbers are zero-based. Each run includes its start index and excludes its end index. Compare detections before/after the cap, active tiles and `mean_presence` (fraction of run mask–volume pairs observed). A blank pre-cap count means an older saturated cache lacks that count. A drop in presence or many new identities next to few links warrants inspection. `carried` counts added masks. Check `diagnostics/maxproj.png` and compare low `single_p10` with `floor_p10` in `maxproj_summary.csv` for the same run. Compare older max-projection reports by start volume. Inspect raw planes and masks across the suspect switch.
- **Diagnostics.** Step 1 records the registration video or red–green pair in `run_params.json` for both single-reference and segmented runs. Project-local video paths travel with the owner when its directory moves. For borrowed masks, `save_reference_diagnostics_of_project` reads the owner's recorded channels and writes each run's diagnostics under the invoking project's `1-segmentation/reference_segmentation/`. For a borrowed run without provenance, call `save_reference_diagnostics` with the original video and a local `out_dir`. The optional `score_segmentation_proxies.py` scorer defaults to the project's `start_volume` and `num_frames`, including values in `deprecated_dataset_params` when the current keys are absent or null. An unset frame count uses the selected video's end. An explicit `--start` or exclusive `--end` must fit the video and any time-varying mask store. With fewer than two labels, the report still contains the available measurements and leaves pair correlations blank.
- **Step 4.** In `4-traces/`, `all_matches.pickle` records assignments, `reindexed_masks.zarr.zip` contains colored masks and `red_traces.h5` / `green_traces.h5` contain raw measurements. Read `qc_blend.csv` for the actual placement, voxels, and number of neurons excluded by the distance gate at each switch. `qc_level_match.csv` has the per-neuron level factors of each switch (see below). Those neurons use one run there. Check suspect identities against their raw traces. The separate `paper_traces*.h5` files contain processed traces. Step 4 writes `raw_traces_complete.npz` after closing both raw HDFs, then generates the paper traces in the same process. Look for both completion messages in the step-4 log.

NWB exports keep each retained neuron's original name in the `project_neuron_id` column of the response series' ROI table. Hybrid loading uses these IDs to match raw fluorescence and stored `SignalDFoF` after paper filtering. For older files, the reader checks the selected ROIs' labels and can recover a missing first-volume label from later volumes with a consistent identity. If a response still has ambiguous IDs, the reader warns and skips it when loading named tracks or fluorescence. Re-export the project to recover those matches.

Batch trace calculations use the neurons and samples in the selected response. A high-pass filter specified in seconds uses that response's rate or its uniform timestamp spacing, including on hybrid reload and in files with images. The explorer can show per-volume 3-D voxel-mask centroids from a normalized-only NWB. Track points keep their recorded volume numbers and can lie on plane zero. Files with only 2-D pixel masks still provide the stored fluorescence traces.

When a local segment config points to another project’s masks and metadata, the default lookup uses the `reference_segmentation/` directory beside the borrowed masks. If the owner stored its runs elsewhere, set `output_folder` to the absolute path of the directory containing `reference_segmentation/`. Track restoration and step 4 both use that location.

### Why does a voxel sum over the GUI mask differ from my trace?

**By default, step 4 samples the fixed 3-D footprint saved for each neuron in each run.** Step 1 builds these footprints from a shared template. Accepted gap links retain the same subset of template voxels across runs. Other links can lose edge or overlap voxels locally. Optical flow places each footprint at its subpixel lateral position in every volume (z defaults to the rounded plane). Step 4 crossfades the two measurements in an overlap where both pass the gate. The GUI raw and colored masks show one stitched run per volume, with the same placements rounded to within about half a pixel per axis. Rounded masks jump a pixel as the neuron drifts. Changes of placement and mask footprint at run switches can put steps into traces.

In a fresh extraction, a neuron needs at least one voxel in the displayed, reindexed mask for that volume. A neuron absent throughout may have no HDF columns. Removing its last voxel suppresses even a measurement supplied by a run. While the neuron remains displayed, editing its voxels leaves a run-supplied sum alone. Merged masks, hand-drawn labels outside the runs and labels missing from every contributing run use the displayed voxels as a fallback. Editing those voxels changes the fallback sum.

For one neuron and channel, let `mask` be its displayed boolean mask, `image` the channel volume, and `run_sum` the accepted, offset-corrected run measurement (or `None` for a fallback). For a fresh extraction, the stored intensity is

```python
if not mask.any():
    signal = 0.0
elif run_sum is None:
    signal = image[mask].sum() - offset * mask.sum()
else:
    signal = run_sum
```

Use zero for `offset` when extracting raw sums. Correct identities or tracklets and rebuild the matches to change the owner of a measurement. For voxel sums over **exactly the displayed masks**, set the following in `4-traces/traces_config.yaml` and rerun step 4. This brings back rounding and run-switch steps. With crossfading enabled, rounded per-volume measurements still mix both runs in the overlap.

```yaml
reference_traces: {placement: rounded, voxels: per_volume, crossfade: false}
```

When step 4 replays saved shifts, it uses each run’s `min_kept_fraction` and `max_overlap_fraction` from `run_params.json`. A missing threshold in the record takes the step-1 default of 0.5. For a run without a record, its propagated label video supplies the retained labels and their owned voxels, including when another project borrows the run.

### Offset

**By default, step 4 subtracts the camera offset per voxel** (`offset: auto`). For each channel it samples up to 20 evenly spaced volumes, taking every z plane and every fourth pixel along each XY axis starting at pixel zero. The following NumPy calculation reproduces the stored offset.

```python
import numpy as np

n = video.shape[0]
frames = np.linspace(0, n - 1, min(20, n)).astype(int)
levels = [np.nanpercentile(np.asarray(video[t], dtype=np.float32)[:, ::4, ::4], 10) for t in frames]
offset = np.median([level for level in levels if np.isfinite(level)])
```

Step 4 raises an error if every sampled percentile is nonfinite. The muscle-beads recording gave about 100 counts. `traces.subtracted_offsets` records the value, so later steps subtract nothing more; before, they subtracted the flat `reset_background_per_pixel` (75), which left about 25 counts per voxel in every mask and shrank ΔR/R by about 20%. For the raw sums with the old downstream subtraction, set:

```yaml
reference_traces: {offset: null}
```

The offset applies to every reference recording: single-reference projects, `crossfade: false` and the label-video fallback (carried masks) have it subtracted from their stitched sums. For traces extracted before this change, downstream processing subtracts the preprocessing config’s `reset_background_per_pixel` (default 75). Before comparing ΔR/R sizes across recordings, check this value whenever `traces.subtracted_offsets` is absent from `4-traces/traces_config.yaml`.

### Level matching (opt-in)

Two runs measure the same neuron at slightly different levels, since their shared shapes and placements differ, and the crossfade turns each difference into a ramp. `reference_traces: {level_match: true}` scales each run per neuron and channel to the middle run's level, using the ratio of the two runs' medians over the crossfade. Gated neurons, fewer than 10 shared volumes or a ratio beyond 1.25 leave a boundary unmatched. `4-traces/qc_level_match.csv` then lists every factor (one row per neuron × boundary, by step-1 stitched neuron, with its status).

It is off by default. On muscle beads (cap 400) and 561 worm1, the differences were small (median 1.4%, 90th percentile 8%) and the traces barely changed (single channels of cap 400: slow drift −8%; ratios and worm1: unchanged). The few neuron × boundaries with large factors had much less correlated runs, which can mean the two runs followed different cells. Matching would hide that jump, so check neurons with large factors in the trace explorer.

### Seed traces (recommended)

Mask traces sum each neuron's mask in each volume. They have two weaknesses: a neuron that was not segmented or linked in a volume has no value there, and light from a touching neighbour spills into its mask. Seed traces are a second set of traces that avoids both, written next to the mask traces (which are unchanged).

- **Seeds.** Each neuron detected in run 0 (its own detections, not carried masks) is a seed, followed through the whole recording with its step-1 identity fixed from the start.
- **Footprints.** In every run, each seed gets a fitted 3D shape: an ellipsoid blurred by the microscope's blur, with a position, three radii and an orientation in the plane. All footprints of a run are fitted jointly on the run's mean image (every volume of the run warped into its reference frame and averaged, red + green), which is much less noisy than a single volume. Detections that are not seeds get nuisance footprints, so seeds do not drift onto them.
- **Tracking.** From run to run, each seed is moved with step 1's motion. If the seed is detected with its own identity in the new run, it is anchored to that detection; otherwise it keeps the predicted position (and may move only 1 px / 0.5 planes), or is re-acquired by an unclaimed detection within 3 px. A seed is never dropped.
- **The trace.** Each volume is warped into its run's reference frame and explained as every footprint × its own brightness plus a tilted background per plane. All brightnesses are solved together and cannot be negative, so light where neighbours overlap is shared between them instead of counted twice, and every seed has a value in every volume.
- **Stitching.** Consecutive runs share half their volumes. Each run is scaled per seed to match the previous one on those shared volumes, so the traces do not jump at run switches.

They are off by default. Turn them on with `seed_traces: {enabled: true}` in `4-traces/traces_config.yaml` (as in the [Quick start](#quick-start)); step 4 then computes them after the paper traces, within the same job, which takes correspondingly longer (allow for it in the step-4 time limit). They depend only on step 1 and the preprocessed videos, so curation does not change them and the re-extraction after curation (`3b+update_after_manual_annotation.py`) does not redo them. For a finished project, run `wbfm/scripts/postprocessing/4+calc_seed_traces.py with project_path=...` instead. The footprint fits use torch on the GPU when one is visible (`device: auto`). On the CPU they are much slower: about 1 s per fit iteration with 150 footprints, and each run is fitted for 800 iterations. On a GPU (TITAN V), the muscle-beads recording (2250 volumes, 15 runs, 335 seeds) took 1 h 47 min. The SLURM profiles give step 4 (`extract_full_traces`) a GPU; existing projects keep their own `snakemake/cluster_config.yaml`, see [Updating an existing project](updating_existing_projects.md). A failure is logged and leaves the mask and paper traces in place.

Outputs, in `4-traces/`: `red_seed_traces.h5` and `green_seed_traces.h5` (volumes × `neuron_XXX`, named by step-1 identity as the mask traces; single-channel projects get two identical files), and in `seed_traces/` each run's footprints and unstitched amplitudes, the seeds' positions per run (`seed_tracks.npz`), `qc_seed_tracking.csv` (anchored and re-acquired seeds, nuisance footprints, the unexplained fraction of the mean image, seed pairs that merged) and `qc_seed_stitching.csv` (the scale applied to each seed and run). A seed trace is not tied to the curated tracks: a neuron renamed or split in curation keeps its run-0 seed here.

## Curation, reruns and recovery

Open the trace explorer from the checkout. Select the raw mask at the suspect switch, inspect the tracklets on both sides, split or reassign the affected tracklet, save the manual matches and reopen to verify.

For NWB recordings, the red and green trace views list the ROIs measured in each channel. Ratio and dR/R use neurons measured in both channels. The responses must refer to the same NWB ROI table or supply matching project neuron IDs. Row numbers are local to each table. When both channels have fluorescence and no ROIs can be matched, the explorer opens in green. The available measurements follow the selected channel.

**Show PPCA outliers** and **Remove PPCA outliers** use measured positions from the trace table or named centroids. With signal-only fluorescence, they use the signal neurons. With both channels, the reference mask applies to matching neurons in the selected view. Standalone NWB files keep the mask in memory. A pair of neurons needs at least ten joint observations to contribute to the fit.

```bash
cd "$repo"
python wbfm/gui/trace_explorer.py -p "$cfg" --load_tracklets --force_tracklets_to_be_sparse
# After saving tracklet corrections, rebuild final tracks and extract traces directly
python wbfm/scripts/postprocessing/3b+update_after_manual_annotation.py with project_path="$cfg"
# After changing only trace settings, with the intended final tracks already selected
python wbfm/scripts/4-make_final_traces.py with project_path="$cfg"
```

Older raw HDFs can contain measurements from a secondary run during a gap in the displayed mask. The curation command preserves these samples for their surviving owners. If the published sums used the old default without offset subtraction, curation keeps those units unless you explicitly set `reference_traces.offset`. Running step 4 directly applies the displayed-mask rule and the selected trace settings throughout.

After successful extraction, 3b checks that the project’s extraction rule declares the selected tracks and the four published trace files. It then uses Snakemake touch mode to record the run. If the workflow is locked or its rule is incompatible, 3b keeps the curated traces and warns that the next workflow run may repeat step 4. Check with `bash RUNME.sh -n -s traces` from the project’s `snakemake/` folder. With `DEBUG=True`, 3b saves the first two volumes’ matches beside the configured matches file (normally `4-traces/all_matches.debug.pickle`) and keeps the published tracks and traces.

After refreshing a finished project, use this dry-run to ignore changes to rule code and input filenames when deciding which jobs to rerun. Use the same option on the actual run if those changes are expected. Skipped jobs keep their original Snakemake records.

```bash
cd "$project/snakemake"
bash RUNME.sh -n -s traces --rerun-triggers mtime params software-env
```

After a timeout, confirm the previous job has stopped. If a finished mask store already exists, rerun step 1 directly. To recover from a backup, restore the mask store, metadata, `reference_segmentation/` directory and automatic tracking products from the same completed run. Snakemake 7.32 removes declared outputs before a scheduled rule starts. The direct script keeps existing per-run and stitched mask stores readable while it writes and verifies replacement ZIPs. If a retry finds both the stitched directory and ZIP, it keeps the selected masks through verification and removes the old directory after publishing the ZIP. It reuses first-pass runs with matching signatures. For a cache-settings mismatch, archive the affected run directory named in the error before retrying.

Middle-anchored runs select active tiles from both the first 20 volumes and the anchor window. They locate anchor-window signal after correcting stage jumps, in the coordinates used to build the reference. If an older cached run missed neurons after a dim opening, move its `reference_segmentation/segment_XX/` directory aside before rerunning steps 1 and 4 so that step 1 recomputes its reference.

```bash
python "$repo/wbfm/scripts/1-segment_video.py" with project_path="$cfg"
python "$repo/wbfm/scripts/4-make_final_traces.py" with project_path="$cfg"
```

An interrupted reference rerun leaves `reference_segmentation/step1.incomplete`. A successful step-1 retry clears it and allows extraction. For a verified older recording processed as a single reference, retain `segment_volumes: null` in its segment config. Step 4 logs its compatibility mode and measures the stitched masks. For empty runs, inspect channel, z planes and reference contrast before retuning. Use a fresh project when retuning curated data, since earlier manual matches may refer to different neuron numbers.

If only paper traces fail, the raw HDFs remain usable. Correct the logged error and retry from the checkout with the command below. Both this command and `4+refresh_paper_trace_cache.py` count frames from the completed raw HDFs and apply any configured `num_frames` limit. With a local volume rate and voxel spacing, the rebuild can run with the microscope offline. Concurrent rebuilds wait for the writer holding the project lock. A failed retry restores the previous paper cache and published HDFs.

When `raw_traces_complete.npz` exists, the retry uses its saved NumPy random state to reproduce the in-process PPCA initialization. Bitwise reproduction of the paper residual and global caches also requires the same BLAS thread count. Changing it can introduce differences around `1e-14`.

Step 4, the paper exporter and readers use dF/F for single-channel projects (`dataset_params.single_channel_folder`, or `single_channel: true` in old projects), including when the NWB contains two copies of the signal. The marker records the extraction mode for later use offline. For older NWB imports without a saved mode, either unpacker store (`preprocessed_red.zarr` or `preprocessed_green.zarr`, including ZIPs) identifies the import. The registered NWB supplies the channel count for these imports even when the old template left `single_channel` false. Rerun step 4 after changing the extraction mode.

```bash
python "$repo/wbfm/scripts/postprocessing/4+export_paper_traces.py" with project_path="$cfg"
```

### Borrowing raw HDFs

Point the receiving project's `traces.red` and `traces.green` at the owner's completed step-4 HDFs. Match the extraction channel mode and volume calibration. If you copy the raw completion marker, use the marker from those same HDFs.

Step 4 applies the `reference_traces` settings when it measures the masks. Placement, voxel selection, crossfading, level matching and `offset` are already reflected in the saved sums. To change those measurements, rerun raw extraction. For a paper-only rebuild, copy the owner's `traces.subtracted_offsets` entry if present. It tells the reader that step 4 already subtracted an offset. For raw sums with no recorded offsets, clear any inherited entry and copy `reset_background_per_pixel` from the owner's preprocessing config. The reader subtracts this background per voxel.

With the HDF paths selected, the following example transfers the background settings between two `ModularProjectConfig` objects.

```python
offsets = owner.get_traces_config().config['traces'].get('subtracted_offsets')
target = borrower.get_traces_config()
if offsets:
    target.config['traces']['subtracted_offsets'] = offsets
else:
    target.config['traces'].pop('subtracted_offsets', None)
    prep = borrower.get_preprocessing_config()
    prep.config['reset_background_per_pixel'] = owner.get_preprocessing_class(do_background_subtraction=False).reset_background_per_pixel
    prep.update_self_on_disk()
target.update_self_on_disk()
```

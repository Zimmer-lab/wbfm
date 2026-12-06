# Plan: better segmentation for immobilized recordings without a reference channel

Status (2026-11-30): Phase 0 implemented (`wbfm/utils/segmentation/util/utils_segmentation_proxies.py`,
script `wbfm/utils/segmentation/scripts/score_segmentation_proxies.py`); first Phase 1 probe done. See
"Phase 0 results" below. **Important correction:** the recordings are not fully still (see "Motion").

## Problem

In immobilized (or nearly immobilized) recordings the worm barely moves, but the pipeline still segments every
volume independently with StarDist. When the only signal is a time-varying (activity) channel, the set of detected
neurons follows activity: dim or quiet neurons drop in and out, masks change shape, and the tracker then has to
stitch together an unstable segmentation. Since the anatomy is essentially fixed, we can do much better by either
(a) segmenting a temporally pooled image (max / short-time max projection) instead of single volumes, or
(b) building consensus masks from the per-volume masks by agreement across time.

## What the data look like (measured 2026-11-30)

All numbers from sampled volumes. The "motion" column is a *global* phase cross-correlation of xy max projections
vs volume 0, which turned out to be misleading (see "Motion" below).

| Project | Volumes | Motion | Signal over time | Mask stability (foreground IoU, vol 100 -> 101 / 110 / 600) | Objects/volume |
|---|---|---|---|---|---|
| cmos `..._L30_E40_worm8` | 1125 | <= 0.5 px | bleaches ~50% (p99.9 317 -> 163), no loss | 0.86 / 0.75 / **0.23** | 170 -> 137 |
| cmos `..._dual_E20_worm9` | 2375 | <= 1 px in the good part | **signal lost from ~vol 1400-1550 on** | 0.87 / 0.82 / **0.32** | 165 -> 0 |
| emccd `..._L24_E40_worm5` | 1249 | jumps of 10-140 px (unverified, see below) | bleaches ~50% | 0.86 / 0.86 / 0.21 | 170 -> 146 |
| emccd `..._L24_E40_worm6` | 1249 | jumps of 5-100 px | bleaches ~60% | 0.86 / **0.18** / 0.16 | 171 -> 149 |
| emccd `..._L24_E40_worm7` | 1249 | jumps of 5-50 px | bleaches ~50% | 0.89 / 0.88 / 0.19 | 159 -> 165 |

Paths: cmos projects under `/lisc/data/scratch/neurobiology/zimmer/yadav/pinky_first_trial/cmos/project/`,
emccd projects under `/lisc/data/scratch/neurobiology/zimmer/yadav/pinky_first_trial/emccd/project/`.

Observations:
- **Only one real channel.** In worm5-8, Ch0 and Ch1 are identical (pixel correlation 1.0; `copy_ch0_to_ch1.sh`
  duplicated them). In worm9 ("dual") the two files correlate at 0.95 per pixel over time, consistent with the same
  activity image seen through two filters. So there is no static reference channel to fall back on.
- **Masks are unstable.** Foreground IoU after 600 volumes is 0.2-0.3. Part of this is real (non-rigid) motion, see
  below, but the per-volume segmentation also flickers.
- **worm9's "signal loss" is the worm crawling out of the field of view**: from ~volume 1050 on the kymograph shows
  it moving, and by ~1500 it is gone. This also makes step 4 fail ("All neurons were dropped with a threshold of
  0.75"). Use it only truncated to ~1000 volumes.
- **The emccd recordings have real jumps** (worm6: foreground IoU drops to 0.18 within 10 volumes), though some of
  the large phase-correlation shifts may be failures on activity-dominated images. They are the stress test for drift
  handling, not the first target.
- All recordings bleach substantially, so every proxy that uses intensity must be computed on detrended / dF/F traces.

### Motion (corrected after looking at kymographs)

Global registration said "< 1 px" because a large, nearly static bright region dominates the correlation. Kymographs
(max over z and x per row, for every 2nd volume) show:
- **worm8**: slow non-rigid drift, plus step events around volumes ~330 and ~500 where parts of the worm shift by
  ~40-50 px in y while the bright central band barely moves.
- **worm9**: nearly still until ~1000 apart from a step around volume ~330; from ~1050 the worm crawls away.
- Consequently the max-of-window-means image of worm9 (0-1400) is full of streaks, and static masks cannot be used
  without motion correction. **Motion correction (old Phase 3) has to move into Phase 1.** Motion checks must be
  local (patch-wise / kymograph-based), never a single global shift.

**Datasets to use:**
1. Development: **worm8** (cmos, single channel, no signal loss, but non-rigid drift and two step events).
2. Second dataset: **worm9, volumes 0-~1000** only.
3. Drift / stress test: **emccd worm5-7** (worm5 and worm7 also have a `neuropal/` folder, which may later give a
   partial identity check).
4. Raw data without projects also exist in `pinky_first_trial/20261126/{cmos,cmos_beamsplit,cmos_dual,emccd}`.

## Related code to reuse

- **eats-worm short-time max projection (tmip)**, https://github.com/focolab/eats-worm, `eats_worm/Extractor.py`,
  `BlobThreadTracker.calc_blob_threads` with `algorithm` containing `'tmip'`:
  per volume median + gaussian filter, optional phase-correlation registration to the previous volume (accumulated
  offset so all windows are aligned to t=0), then max over `window_size` (default 10) consecutive volumes, peak
  finding (`peak_local_max` with anisotropy, `min_distance` ~9) on each tmip, and linking of peaks across windows by
  distance with `Spool.reel` (`eats_worm/Threads.py`, with infill of missed detections and merging of colliding
  threads). Key idea to borrow: the detection unit is a short window, not a single volume, which makes neurons that
  are only briefly active visible while still tolerating slow drift.
- **BarlowTrack label propagation** (`barlow_track` repo):
  - `barlow_track/utils/utils_label_propagation.py`: `multi_seed_propagation` (kNN graph over all objects in all
    volumes, clamped label propagation from several seed volumes), `align_all`, `fuse_labels_per_time`.
  - `barlow_track/utils/utils_tracking.py`: `WormClusterTracker.track_using_label_propagation_clusterer` (full
    recipe with spectral synchronization into one consensus labeling and per-object confidence).
  - `barlow_track/utils/utils_consistency.py`: `labelprop_consistency` / `tracker_consistency`, GT-free metrics
    (`agree_mean`, `agree_p10`, `conf_mean`, `assigned_frac`, `dup_frac`, `complete_tracks_50/90`) that ranked
    networks by tracking accuracy with Spearman ~0.93 on Samuel recordings.
- This repo: `segment_video_using_config_3d` (`wbfm/utils/segmentation/util/utils_pipeline.py`), StarDist model
  `students_and_lukas_3d_zarr`, `perform_post_processing_3d` (keeps the brightest `max_number_of_objects`), and
  `calc_metadata_full_video` for the downstream metadata.

## Phase 0: GT-free evaluation harness (do first)

One script, `score_masks(project, masks, volumes=None) -> DataFrame`, that scores any per-volume mask array on any
project, so that the baseline and every new method are compared the same way. Restrict to volumes with signal.

Static masks would trivially win on "stability", so the core proxies must not reward that by construction:

1. **Split-half reproducibility.** Build masks from odd vs. even volumes (and from first vs. second half, which also
   tests drift / bleaching). Report matched-IoU distribution and the fraction of neurons found in both halves.
2. **Within-mask voxel coherence.** Correlation of each voxel's (detrended) time series with its mask's mean trace.
   Low median = mask includes background or a neighbour; a bimodal voxel-correlation structure = two merged neurons.
3. **Neighbour correlation.** Fraction of spatially adjacent mask pairs whose traces correlate > 0.9: likely one
   neuron split in two, or crosstalk.
4. **Trace noise.** High-frequency noise from first differences (MAD of diff / std of detrended trace). Flickering
   masks put jumps into traces; this is where per-volume segmentation should look worst.
5. **Coverage.** Number of neurons with >= 90% valid volumes, and fraction of the strongest temporal-std /
   local-correlation-image signal that falls outside every mask (missed neurons).
6. **Label-propagation consistency** (for the per-volume / per-window variants, Phase 2): `agree_mean`, `dup_frac`,
   `complete_tracks_90` from `utils_consistency`.
7. Optional cheap sanity check: hand-annotate a few crops of the reference image in napari (~30 neurons) and report
   IoU; use only if the proxies disagree.

Deliverable: baseline table for worm8 and worm9[0:1000] using the existing `4-traces/reindexed_masks` (the raw
per-volume masks have no identities, so the tracked, re-indexed masks are the honest baseline).

### Phase 0 results (2026-11-30)

Implemented as `compute_segmentation_proxies` in `wbfm/utils/segmentation/util/utils_segmentation_proxies.py`, CLI
`wbfm/utils/segmentation/scripts/score_segmentation_proxies.py` (~5 min per run with 8 workers; two streaming passes
over the video; also writes the mean / max-of-window-means / activity reference images and the raw traces).

First Phase 1 probe: StarDist (`students_and_lukas_3d_zarr`, unchanged thresholds) run once on a pooled image, the
masks then used unchanged for every volume, **without motion correction**.

| | worm8 baseline | worm8 static (mean img) | worm8 static (max of window means) | worm9[0:1000] baseline | worm9 static (mean) | worm9 static (max of window means) |
|---|---|---|---|---|---|---|
| labels | 171 | 198 | 220 (cap) | 163 | 107 | 167 |
| labels present >= 90% | 91 | 198 | 220 | 142 | 107 | 167 |
| centroid wander (um, median) | 1.6 | 0 | 0 | 2.6 | 0 | 0 |
| jump fraction (mean) | 0.012 | 0 | 0 | 0.006 | 0 | 0 |
| relative noise (median) | 0.029 | 0.018 | 0.041 | 0.024 | 0.018 | 0.022 |
| SNR (median) | 2.3 | 6.1 | 21.5 | 1.2 | 16.1 | 18.8 |
| voxel corr (median) | 0.10 | 0.43 | 0.63 | -0.01 | 0.56 | 0.70 |
| adjacent pairs corr > 0.9 | 0% | 3% | 4% | 0% | 0% | 6% |
| coverage, top-100 mean-image peaks | 0.67 | 0.93 | 0.80 | 0.55 | 0.53 | 0.10 |
| coverage, top-100 activity peaks | 0.42 | 0.71 | 0.68 | 0.54 | 0.45 | 0.30 |

Interpretation, including what the proxies get wrong:
- **Baseline identities mostly drift rather than jump.** The wander (1.6-2.6 um, i.e. most labels drift more than
  2 um) is mostly real motion: jumps > 2 um between consecutive volumes are rare (~1%). So the tracker is following
  the motion reasonably well, and the per-volume baseline problem is mainly mask flicker (noisy traces, labels
  missing in ~7% of volumes), not identity swaps.
- **Footprint-based proxies are confounded by motion.** Voxel coherence and split-half IoU need a fixed footprint;
  when a neuron moves by more than its size (worm9 baseline footprint = 0 voxels) they penalize the baseline for
  motion, and they favour static masks because motion artifacts are coherent across a mask's voxels. Likewise SNR:
  motion artifacts in static-mask traces inflate the "signal". These proxies are only fair in motion-corrected
  coordinates. Motion-robust ones: jump fraction, relative noise, presence, coverage.
- **Static masks without motion correction are not usable**, even though most traces agree with the tracked baseline
  (worm8: 100 static masks have a baseline label within 2 um; median trace correlation 0.96). Static traces are
  visibly smoother, but after the step events (~volumes 330 and 500) several decay towards 0 as the neuron drifts out
  of its mask, and one mask picks up a 13x transient from a neighbour drifting in (figure: scratch
  `proxies_v2/worm8_traces.png`).
- The mean image is a better pooled image than max-of-window-means where there is motion: the max smears moving
  neurons into streaks (worm9 coverage 0.10).

**Consequence for the plan:** motion correction is a prerequisite for Phase 1 and 2, not an add-on. Next step options
(cheapest first):
1. **Use the existing tracks as a motion field.** The baseline's tracked centroids rarely jump, so they are good
   control points: interpolate a per-volume displacement field (e.g. thin-plate spline or smoothed nearest-neighbour)
   and warp the static masks (or the volumes) per volume. Cheap, and reuses work the pipeline already did.
2. **Windowed references** (eats-worm style): segment a mean/tmip image per short window, where motion is small, and
   link windows by label propagation (Phase 2), then build consensus masks per window.
3. **Image-based non-rigid registration** of every volume to a reference (piecewise-rigid / optical flow on
   window means), then static masks in the reference frame.

### Phase 1 implemented (2026-11-30): local motion correction + mask propagation, no tracking

Code: `wbfm/utils/segmentation/util/utils_reference_segmentation.py` (`run_reference_segmentation`), CLI
`wbfm/utils/segmentation/scripts/segment_with_reference.py`. About 10-12 min per recording with 16 workers.

1. z max projections of all volumes (kept in memory, ~1.3 GB).
2. **Tile tracking**: overlapping 128 px xy tiles; a tile is "active" if it has >= 2 neuron-like DoG peaks that
   are also bright in the raw image (counting peaks rather than bright area keeps thin structures like the ventral
   cord; the raw-brightness check rejects alignment-padding edges). Each active tile is followed through 5-volume
   window means, searching around its previous position against a slowly updated template. A fixed anchor with
   whole-tile phase correlation failed (shifts up to ~50 px, i.e. half a tile; fixed-pattern noise locks it at 0).
3. **Per-volume refinement** of the tile shifts against the window mean: gives twitch detection.
4. **Motion-corrected reference**: every tile of every volume is read at its shifted position and blended
   (piecewise rigid; since 2026-12-02 also shifted in z per tile, see "State of the algorithm" below). Removes the
   streaks of the unregistered pooled images.
5. **StarDist once** on the registered mean (thresholds unchanged, brightest 220 kept; since 2026-12-03 set by
   `reference_segmentation_params.max_number_of_objects` [220], not the generic postprocessing setting, whose new
   project default of 180 is meant for moving recordings).
6. **Per-mask refinement**, sequential in time: prediction = previous shift + local tile motion; search only
   +-4 px around it with normalized template matching against the fixed reference patch. The small radius stops
   masks hopping to the next neuron in periodic structures (worm9 ventral cord: steps > 4 px dropped from 0.5% to
   0.1% of windows).
7. **Propagation**: masks moved rigidly into every volume; left out where the local match is poor (window quality
   < 0.5) or the nearest tile twitches in that volume (~0.2% of mask-volumes).
8. **Tracks**: labels are identities, exported as a final-tracks table (`tracks_propagated.h5`, columns z, x, y,
   likelihood, raw_segmentation_id, volume; x = image axis 1) so the traces step can match by index.

| | worm8 baseline | worm8 propagated | worm9[0:1000] baseline | worm9 propagated |
|---|---|---|---|---|
| neurons | 171 | 184 | 163 | 177 |
| present in >= 90% of volumes | 91 | 154 | 142 | 176 |
| jumps > 2 um between volumes (mean frac) | 0.012 | 0 | 0.006 | 0 |
| relative noise (median) | 0.029 | 0.013 | 0.024 | 0.008 |
| SNR (median, scale-free) | 2.3 | 3.6 | 1.2 | 2.0 |
| adjacent pairs corr > 0.9 | 0 | 0 | 0 | 0 |
| coverage top-100 mean / activity peaks | 0.67 / 0.42 | 0.70 / 0.42 | 0.55 / 0.54 | 0.57 / 0.55 |
| median mask size (voxels) | 533 | 667 | 619 | 694 |

Trace agreement with the tracked baseline (neurons matched within 2 um): worm8 median correlation 0.98 (118
neurons, same in every SNR tercile). worm9 only ~0.55, but worm9 has little activity in volumes 0-1000 (most traces
within +-10%), so correlation is dominated by slow trends and noise; mask overlays on the images (head and ventral
cord, volumes 50/320/600/950) show the propagated masks on the neurons.

**Through the real pipeline (step 4).** Test projects in
`/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/<project>_refseg` (made with
`create_project_from_reference_segmentation`: config copy via `make_project_like`, preprocessed videos read from the
original project, raw segmentation = propagated masks, final tracks = `tracks_propagated.h5`; worm9 with
`num_frames: 1000`). `4-make_final_traces.py` ran without errors on both, including paper traces.
Neurons with >= 50% valid volumes (`calc_default_traces`): worm8 158 -> 176 (median valid fraction 0.954 -> 0.999);
worm9 137 -> 176 (the original is evaluated over all 2375 volumes, so not a like-for-like comparison).

**Full motion correction (alternative to moving the masks).** `write_motion_corrected_video` warps every volume
into the reference frame with a dense per-pixel shift field interpolated from the tile shifts (not blended rigid
tiles, which would double neurons where neighbouring tiles move differently). worm8: 12 GB zarr in the test
project's `dat/`; its kymograph is flat through the steps at ~330 and ~500. Static reference masks on the corrected
video, scored in the corrected frame (where all proxies are valid):

| worm8 | baseline | propagated masks | corrected video + static masks | corrected + union masks |
|---|---|---|---|---|
| neurons / present >= 90% | 171 / 91 | 184 / 154 | 184 / 184 | 199 / 199 |
| relative noise | 0.029 | 0.013 | 0.014 | 0.015 |
| SNR | 2.3 | 3.6 | 3.4 | 3.3 |
| voxel corr (median / p10) | 0.10 / -0.01 | 0.18 / 0.06* | 0.31 / 0.15 | 0.31 / 0.16 |
| adjacent pairs corr > 0.9 | 0 | 0 | 0 | 3% |
| coverage top-100 / top-200 activity peaks | 0.42 / 0.24* | 0.42 / 0.23* | 0.54 / 0.50 | 0.55 / 0.52 |

\* computed in uncorrected coordinates, so confounded by motion.

Mask propagation and video correction give practically the same trace quality. Correction keeps every mask in
every volume (no twitch gaps), makes all proxies valid and can be inspected in napari, at the cost of ~12 GB per
recording. "Union masks" = mean-image masks plus 15 masks from the registered max-of-window-means image that do
not overlap them (for neurons that are only briefly active): a small coverage gain, but 3% of adjacent pairs then
correlate > 0.9, so some additions are probably duplicates; not adopted yet. Even in the corrected frame only
~54% of the top-100 activity peaks are inside a mask, which still needs a look (missed neurons vs non-neuronal
signal).

### Pipeline option and batch end-to-end runs (2026-11-30)

`segmentation_type: reference_propagation` in `segment_config.yaml` runs all of the above as step 1
(`segment_video_using_reference`): masks to `1-segmentation/masks.zarr` with the usual metadata, intermediates in
`1-segmentation/reference_segmentation/`, and identity tracks written to the tracking config's `final_3d_tracks_df`
(default `3-tracking/postprocessing/combined_3d_tracks.h5` for fresh projects), so step 4 runs directly after
step 1. Optional parameters under `reference_segmentation_params` (window, tile size/stride, quality thresholds,
n_workers, write_identity_tracks).

Batch in `/lisc/data/scratch/neurobiology/zimmer/fieseler/segmentation_for_immob/` (`batch_scripts/`, code pinned
in a git worktree): existing projects as config copies reusing their preprocessing (`existing_projects/`, steps 1
and 4), and raw recordings from scratch (`raw_e2e/`, 0a -> 0b -> 1 -> 4). Scores from the step-4 outputs (raw red
integration traces, `calc_default_traces(channel_mode='red', min_nonnan=None)`; script
`score_e2e.py`-style: valid fraction per neuron, relative noise = median |dF| / F):

| recording | neurons orig / refseg | valid >= 50% | valid >= 90% | relative noise |
|---|---|---|---|---|
| emccd worm5 | 164 / 180 | 163 / 179 | 114 / 146 | 0.030 / 0.010 |
| emccd worm6 | 169 / 208 | 165 / 151 | 67 / 88 | 0.032 / 0.011 |
| emccd worm7 | 160 / 158 | 155 / 157 | 114 / 140 | 0.035 / 0.009 |
| 20261126/cmos worm1 | 185 / 191 | 172 / 184 | 118 / 134 | 0.041 / 0.007 |
| 20261126/cmos worm2 | 198 / 209 | 187 / 207 | 129 / 184 | 0.037 / 0.007 |
| 20261126/cmos worm3 (after the jump fix) | 199 / 220 | 192 / 218 | 155 / 181 | 0.039 / 0.008 |
| 20261126/cmos worm4 | 179 / 192 | 174 / 181 | 121 / 126 | 0.037 / 0.007 |

**Single channel, from raw data** (`single_channel_e2e/`, 0a with `dataset_params.single_channel=True`, then 0b, 1,
4): cmos worm8's red integration traces are identical to the two-channel run's (all 176 neurons matched, r = 1.000);
`red_traces == green_traces`, the default mode is `df_over_f_50`, and `ratio` raises. 20261126/emccd worm1 keeps
fewer neurons than its tracked original (107 vs 142 >= 50% valid; relative noise 0.012 vs 0.031): the worm deforms
over the recording (see limitations).

**Is the mask quality gate right?** Replaying the per-mask stage on emccd worm1 and scoring placement by
centre-surround contrast in the window mean (positive = mask on a blob): kept mask-windows 0.27, dropped ones 0.00,
so the gate removes misplaced masks rather than dim or active ones. The per-mask refinement places masks much better
than the tiles alone (median contrast 0.125 vs 0.029), and neither a stricter refinement threshold nor leaking
towards the tile prediction helps. A gate relative to each mask's own typical quality would keep 174 instead of 109
masks but also many misplaced windows; not adopted.

Problems found and fixed on the way:
- **Stage jumps** (20261126/cmos worm3): a 50 px rigid jump at volume 35 moved every tile beyond the quarter-tile
  search range at once, and tile tracking never re-locked (tile quality ~0 for the rest of the recording; masks
  survived only through the per-mask search; 149 masks >= 50% valid, 218 after the fix). `track_tiles` now registers consecutive window means rigidly first
  and adds a large jump that clearly improves the match to every tile's prediction (`_global_step`); unit test
  `test_reference_segmentation_tracking.py`. Since 2026-12-03 whole-field jumps are first removed per volume
  (`global_offsets_per_volume`, before the window tracking), so jumps inside a 5-volume window are followed too; the
  window-level step still runs on the jump-corrected projections.
- **Transient CIFS read errors** (`OSError: [Errno 5]` reading the zipped zarr under parallel load; the file was
  fine when re-read): volume reads now retry with a reopened store.
- **Raw data config only inside the channel folders** (20261126/emccd): 0a now falls back to `*_Ch0/config.yaml`
  for two-channel data too.
- `20261126/cmos_dual` has no raw data `config.yaml` anywhere (exposure only in the folder name), so 0a refuses to
  create projects; skipped, as is `cmos_beamsplit` (different raw layout).

Known limitations / next steps:
- **Posture changes beyond the reference** (emccd worm6): from about volume 650 the masks' match against the single
  reference drops (window quality < 0.5 for 35-53% of masks vs ~9% before), so many masks are left out in the second
  half; the tracked original keeps more neurons >= 50% valid (165 vs 151). Same in 20261126/emccd worm1 (placement
  contrast halves in the second half; 107 vs 142). Needs several references (per epoch), linked e.g. by label
  propagation (Phase 2/3), or tile motion that follows the deformation better.
- **Local motion artifacts** (emccd worm5): ~10% of neurons have dips coupled to frame-to-frame motion (correlation
  with motion magnitude at the 10th percentile -0.22 vs -0.09 for the original; median ~0 for both, and none in
  20261126/cmos worm2). These show up as touching neighbour pairs with correlated high-passed traces (19 of 78 close
  pairs > 0.7). Possible fix: NaN volumes where a mask's local speed is high (extend `twitch_flags`).
- Masks are ~25% larger than the per-volume baseline (StarDist on a smoother image); check whether eroding them
  improves noise without losing signal.
- ~~z motion is not corrected~~ Corrected since 2026-12-02 (per-tile z path, masks moved in z); neurons leaving the
  imaged volume still fade instead of being flagged.
- `refine_per_volume` is single-threaded and takes 5-8 min; easy to parallelize over windows.

### State of the algorithm (2026-12-03, checked against the code)

`run_reference_segmentation`, in order (a full diagram with parameters and line numbers was made from the code on
2026-12-03):
1. z max projections (and per-plane 16 px block maxima for z) of every volume.
2. 128 px tiles at a 64 px stride; active = >= 2 DoG peaks in the mean of the first 20 projections.
3. **Whole-field jumps per volume** (`global_offsets_per_volume`): a consecutive-volume step counts if it is >= 8 px,
   improves the NCC by > 0.2, is better in >= 80% of the signal blocks, and the next 2 volumes agree (2 px); a single
   odd volume is skipped once. Result G[t], removed from the projections before step 4.
4. **Window tile tracking** (`track_tiles`, 5-volume windows, from window 0 as the frame): window-level
   `_global_step`, residual search capped at 32 px, neighbour regularization (> 8 px off and q < 0.3 -> neighbour
   median), template update (alpha 0.1, q >= 0.5).
5. **Per-volume refinement** (`refine_per_volume`): residual against the window mean (capped at 12 px); per-volume
   tile shifts = interpolated window shift + residual + G[t]; gives the per-volume quality and residual.
6. Inactive tiles filled from the 4 nearest active ones.
7. **z per tile**: z profiles of the window means against a template from the first 2 windows, correlations over
   +-4 planes, one continuous path over all windows (Viterbi, 0.15 per plane of change), neighbour check.
8. **Registered reference** from all volumes at the rounded (z, y, x) tile shifts (tiles with quality < 0.7 skipped),
   **StarDist once**, brightest 220 kept.
9. **Per-mask window shifts** (`mask_shifts_per_window`, jump-corrected frame): prediction from the tiles and the
   previous shift, +-4 px search against the reference patch, keeps the prediction below a match of 0.3.
10. **Per volume**: mask xy = window shifts interpolated in time + G[t]; z = the tile z path at the mask's reference
    centroid; left out where the window match < 0.5 or the nearest tile twitches (quality < 0.9 or residual > 1.5 px).
11. **Propagation with an overlap check** (since 2026-12-03, `place_masks_without_overlap`): voxels claimed by two
    moved masks belong to neither; a mask losing > 50% of its voxels to overlaps is left out of that volume (and the
    overlaps recomputed without it). A mask that keeps < 50% of its voxels in the end (e.g. moved mostly out of
    the volume) is left out as well (`min_kept_fraction`). The tracks' `volume` is the number of voxels kept.
12. Final tracks (likelihood = mask quality, raw_segmentation_id = label); tracklets split where a mask is left out.

Differences from the earlier description above, and open issues:
- There is **no second pass** (re-estimating the shifts against the corrected reference); the module docstring said
  so and has been corrected. The reference is only used as the template of the per-mask search.
- **Per-volume refinement does not move the masks**: mask xy comes only from interpolated window shifts plus G[t]. The
  per-volume tile shifts feed the reference, the z profiles and the twitch gate. So motion inside a window is followed
  for whole-field jumps only.
- **Quality gate half a window late (fixed 2026-12-03)**: the per-volume gate used `searchsorted(window centres, t)`,
  i.e. the first window centre at or after t, so the last two volumes of each window were gated by the next window's
  match; it now uses the window whose centre is nearest.
- Twitch and z lookups use the reference centroid, not the moved position; a tile with NaN quality never twitches.
- No volume is ever marked invalid as a whole; all gates are per mask and volume.
- Not on the pipeline path: `ref_wmax` (saved, not segmented), `write_motion_corrected_video`, `dense_shift_field`,
  `active_tiles_from_reference`.

### Reference diagnostics and epoch templates (2026-12-03)

`reference_segmentation_diagnostics.save_reference_diagnostics_of_project(project_dir)` builds references of 4 epochs
from the saved motion model and writes, to `<refseg>/diagnostics/`: epoch MIPs + RGB overlay (first/middle/last),
uncorrected mean, x-z / y-z views, per-tile residual shift of each epoch vs the full reference (tiles with structure;
tiles whose content does not match, DoG NCC < 0.5, are counted as "no match" instead of shifted), and the placement of
the propagated masks over time (mask / 2 px shell intensity, background-subtracted). Results:

| recording | epoch vs full residual (matched tiles) | tiles not matching, first vs last epoch | placement median (on reference) |
|---|---|---|---|
| emccd 2026-11-27 worm12 | 0-0.5 px | 5% | 2.63 -> 2.52 (2.62) |
| cmos_dual worm5 | 0-0.6 px | 50% | 1.96 -> 1.87 (1.70) |
| cmos_dual worm6 | 0.3-0.65 px | 50% | 1.94 -> 1.75 (2.06) |
| emccd 2026-11-26 worm1 | 0.3-1.1 px | 100% | 1.70 -> 1.49 (1.85) |

The correction is sub-pixel where the tissue keeps its shape, but over 15-20 min three of four worms slowly deform.

**Epoch templates** (`epoch_volumes`, off by default): the per-mask window search against references of overlapping
200-volume epochs (same corrected frame, one reference pass), each mask's place per epoch chained from its neighbour
(`mask_offsets_per_epoch`), tracklets split at uncertain epoch links (`epoch_split_volumes`). Compared with the full
reference on the same masks and motion (2D placement on the window MIPs, worm1 and worm6): where the two differ by
>= 1 px, the full reference places the mask better in 57-59% of the mask-windows (median ratio 1.55 vs 1.43; 2.25 vs
2.15), with or without chaining. The epoch templates mostly loosen the quality gate (more masks pass, good and bad).
So slow deformation is not what limits the placement. Instead, the poorly placed masks are mostly the same masks:
in worm1 39 of 173 masks are well placed (ratio >= 1.2) in < 20% of the windows, 61 in > 80% (worm6: 16 / 145 of
220); they look like neurons on the reference (ratio 1.69 vs 2.52) and the gate (64 px neighbourhood NCC) barely
separates them (pass rate 0.56 vs 0.62).

Masks that are well placed early and lost late (worm1: 32 masks, well placed in 0.93 / 0.73 / 0.40 / 0.07 of the
windows per quarter; worm6: 21 masks, 0.93 / 0.60 / 0.28 / 0.06): in crops of the window MIPs the neuron is mostly
still visible, 5-20 px from the mask (lost after a jump or a mismatch, never re-acquired); a few disappear (out of the
imaged planes). Their placed position ends darker than its surroundings (ratio 0.78 / 0.90). Variants of the per-mask
search on the same masks and motion (Q4, well placed: degrading / stable / all masks):

| variant | worm1 | worm6 |
|---|---|---|
| current (+-4 px from the prediction, full reference) | 0.07 / 0.98 / 0.53 | 0.06 / 0.98 / 0.77 |
| epoch templates | 0.17 / 0.81 / - | 0.30 / 0.92 / - |
| +-8 px, NCC - 0.01 per px of distance | 0.24 / 0.95 / 0.57 | 0.20 / 0.97 / 0.76 |
| +-12 px, NCC - 0.01 / px | 0.25 / 0.95 / 0.55 | 0.18 / 0.97 / 0.76 |

None is a clear improvement. **A reference of the part of the recording itself is**: step 1 run on only the last
quarter (its own motion model, reference, StarDist, propagation), placement in that quarter (3D, 40 volumes):

| | masks / volume | well placed (>= 1.2) | badly placed | median ratio |
|---|---|---|---|---|
| worm1, full-recording masks | 100 | 59 | 41 | 1.49 |
| worm1, last-quarter masks | 150 | 149 | 1 | 2.64 |
| worm6, full-recording masks | 182 | 143 | 40 | 1.75 |
| worm6, last-quarter masks | 220 | 217 | 3 | 2.00 |
| worm1, full-recording masks, first quarter | 109 | 74 | 34.5 | 1.70 |
| worm1, first-quarter masks | 143 | 134.5 | 9.5 | 2.19 |

The first quarter also gains a lot, so the full-recording reference is a poor blend throughout, not only late; the
losses are larger late, plausibly because the mean over a bleaching recording is dominated by the early, bright
volumes (the full reference has mostly the early shape).

**Segment-wise reference segmentation** (`utils_reference_segmentation_segments.py`, option
`reference_segmentation_params.segment_volumes`, off by default): segments of fixed length (default proposal 300
volumes, overlap 10), each run through `run_reference_segmentation`; neighbouring segments linked by the IoU of their
masks in the shared volumes (Hungarian, IoU >= 0.3), unlinked masks become new neurons; one label video and final
tracks in global labels; tracklets split at every segment boundary (the tracklet GUI is where the links are checked).
Test runs on config-only copies of four projects: `segmentation_for_immob/segment_wise_tests/`.

Linking uses all masks of both segments moved by their propagation shifts, **not** the gated label videos (first
version): at the end of worm1 segment 0, 39% of the masks are gated out, so only 54 of 151 linked. Links at the
boundaries (IoU >= 0.3, ungated): worm1 74/151, 115/145, 124/145; worm6 143/219, 156/220 (IoU >= 0.2 adds 22 / 11 /
2 and 8 / 15). Placement (3D ratio, middle overlap volume) of linked vs unlinked masks:

| boundary | prev seg linked: good / median | prev seg unlinked: good / median | next seg unlinked: good / median |
|---|---|---|---|
| worm1 0->1 | 0.96 / 2.65 | 0.51 / 1.23 | 0.92 / 2.00 |
| worm1 1->2 | 0.98 / 2.49 | 0.78 / 1.59 | 0.93 / 1.97 |
| worm1 2->3 | 1.00 / 2.52 | 0.42 / 1.02 | 0.62 / 1.50 |
| worm6 0->1 | 0.97 / 2.18 | 0.59 / 1.26 | 0.79 / 1.43 |
| worm6 1->2 | 0.99 / 2.19 | 0.67 / 1.40 | 0.97 / 1.58 |

So the unlinked masks are (a) masks that drifted off by the end of their segment (about half of them at worm1 0->1)
and (b) dimmer neurons that StarDist found in only one of the two segments; the unlinked masks' nearest neighbour in
the other segment is 5-14 px away (linked: ~2 px), so a centroid-distance rule would not add safe links. Kept IoU
>= 0.3: a missed link is a tracklet end the human joins, a wrong link is harder to find.

**Segment-wise runs, full recordings** (steps 1 and 4 on the copies, 300-volume segments; placement as above, per
quarter: median ratio / q25 ratio / masks per volume; single reference = batch 7 of 2026-12-03, edge rule and gate fix):

| recording | single reference Q1 -> Q4 | segment-wise Q1 -> Q4 |
|---|---|---|
| emccd worm1 | 1.70/1.13/108 -> 1.51/0.99/94 | 2.18/1.66/146 -> 2.63/1.94/143 |
| cmos worm6 | 1.91/1.35/200 -> 1.71/1.23/171 | 2.21/1.69/201 -> 1.96/1.63/220 |
| emccd worm12 (little deformation) | 2.62/1.95/170 -> 2.53/1.92/168 (previous run) | 2.69/2.02/174 -> 2.67/1.99/174 |
| cmos worm5 (tail next to head) | 1.42/1.10/35 -> 1.88/1.25/50 | 1.54/1.00/98 -> 2.07/1.56/167 |

Identities after linking (number of segments each global neuron is present in):

| recording | global neurons | in all segments | in one segment |
|---|---|---|---|
| emccd worm1 (4 segments) | 274 | 47 | 121 |
| cmos worm6 (3) | 357 | 119 | 177 |
| emccd worm12 (3) | 197 | 153 | 29 |
| cmos worm5 (3) | 440 | 58 | 278 |

So: much better placement and more masks in the deforming recordings, no loss in the stable one; the price is
fragmented identities where the worm deforms, which the tracklet GUI must join. cmos worm5 segment 0 (volumes 0-300)
has window-tracking quality 0.03-0.24 (tail moving next to the head) and stays weak.

**Batch 7 (2026-12-03 night, all 25 561 projects, single reference with the edge rule and gate fix): placement
unchanged (median ratio within -0.05 of before, same masks per volume) except cmos_dual worm5: 148 -> 44 masks per
volume, and only 2 neurons left in the traces (the 561 FFT figure failed on it).** Cause: in volumes 3-8 the whole
field slides ~108 px in x over 5 volumes; the per-volume jump removal (098d900b) takes only abrupt jumps, and the window
step in track_tiles now needed >= 80% of the signal blocks to agree, which failed (6 of 9: the tail moves relative to
the head), so the tiles never followed the slide (window quality 0.89 -> 0.39). The same explains the weak segment 0 of
the segment-wise copy. Fix (2026-12-04): track_tiles takes the window step without the every-block check, but only as
an extra search position per tile: each tile is matched around its previous shift and around previous + step, the
better NCC is kept (test: test_track_tiles_follows_a_large_slide_of_most_of_the_field). worm5 and its segment-wise
copy rerun with it.

### Tracklets, GUI and manual correction (2026-12-01)

Steps 2 and 3 are skipped, so step 1 now also writes what the tracklet machinery (trace explorer with tracklets,
manual correction, `3b+update_after_manual_annotation.py`) needs. Code: `write_reference_tracklets_using_config`
(`utils_reference_segmentation.py`) and `wbfm/utils/tracklets/utils_identity_tracklets.py`.

Files written at the end of step 1 (when `write_identity_tracks` is on, the default):
- **Tracklets**: training config `df_3d_tracklets` (default `2-training_data/all_tracklets.pickle`), sparse, same
  format as step 2 (z, x, y, likelihood, raw_neuron_ind_in_list, raw_segmentation_id, brightness_red, volume). One
  tracklet per neuron and run of volumes where its mask is present: a neuron is split wherever its mask is left out
  (`ok == False` in `mask_shifts.npz`: twitches and poorly matched windows). z, x, y, likelihood,
  raw_segmentation_id and volume are copied from the final tracks; raw_neuron_ind_in_list / brightness_red come from
  the segmentation metadata and are NaN where a propagated mask is completely covered by a neighbour or outside the
  image (~0.5% of present mask-volumes in 20261126/cmos worm2).
- **Matches**: tracking config `global2tracklet_matches_fname` (default `3-tracking/global2tracklet.pickle`),
  neuron -> its tracklets (every neuron is a key). Final tracks rebuilt from tracklets + matches equal the step-1
  final tracks exactly.
- `mask_shifts.npz` additionally stores `twitch` (already included in `ok`), the per-volume `quality` (the tracks'
  likelihood) and `window`.

Finished projects (step 1 not rerun): `python wbfm/scripts/postprocessing/1+tracklets_from_reference_segmentation.py
with project_path=<project_config.yaml>` rebuilds the step-1 identity tracks from `1-segmentation/reference_segmentation`
(masks_ref.npy, mask_shifts.npz, motion.npz; older files without `quality` work too), checks them against the current
final tracks (a warning if they differ, e.g. after correction) and writes tracklets + matches. Manual-correction
files are never touched; if they exist they keep precedence.

Correcting a project, same as for tracked projects:
1. `python wbfm/gui/trace_explorer.py -p <project_config.yaml> --load_tracklets --force_tracklets_to_be_sparse`;
   correct in "tracklets" mode (split a tracklet, remove it from a neuron, attach it to another neuron, ...) and
   save. This writes the manual-correction tracklets and matches (`manual_correction_tracklets_df_fname`,
   `manual_correction_global2tracklet_fname`), which take precedence when loading.
2. `python wbfm/scripts/postprocessing/3b+update_after_manual_annotation.py with project_path=...`: tracklets ->
   new final tracks (`combined_3d_tracks-1.h5`, `final_3d_tracks_df` updated; the step-1 file is kept), consolidated
   tracklets, then step 4. Without global tracks (no step 3a) 3b now uses the project's number of volumes; the full
   3b matching (without `only_use_previous_matches`) raises a clear error instead, since there is nothing to match
   against.

Checked on a copy of 20261126/cmos worm2 (`segmentation_for_immob/tracklet_tests/`): 582 tracklets for 211 neurons
written from the saved step-1 outputs (38 s); rebuilt identity tracks and tracks from tracklets + matches equal the
step-1 final tracks; step 4 rerun gives identical red / green traces, matches and paper traces. A GUI-backend
correction there (neuron_010 cut from volume 400 on), saved and propagated with the 3b update, changes only that
neuron's final tracks; the update drops the 2 neurons that are never present (no tracklets), as for tracked projects.

Notes: the ground-truth mismatch view of the GUI needs frame-pair matches from step 2 and is skipped. A tracklet
split alone does not mark the annotator as changed (pre-existing); the GUI's split buttons attach the new half to the
neuron, which does. Single-channel
projects now get single-channel trace modes in the GUI's channel dropdown (the default `ratio` raised).
Segmentation edits in the GUI (split / merge masks) use the usual mechanism and were not specifically tested here.

## Phase 1: Segment pooled images, then reuse the masks for every volume

Build reference volumes and run the existing StarDist model on them (tune `prob_thresh` / `nms_thresh`, since pooled
images are smoother and brighter than the training data):

- **A. Global max projection** over all good volumes. Simplest. Caveats: max is noise-biased (it grows with the
  number of volumes) and bleaching means early volumes dominate; mitigate with a high percentile (e.g. 99th) instead
  of the max, and by bleach-correcting first.
- **B. Max of short-window means:** average non-overlapping windows of ~5-10 volumes (denoise), then max over the
  window means. Keeps briefly active neurons, suppresses shot noise.
- **C. Temporal std / local correlation image** (CaImAn style), alone or stacked with A/B. Highlights active neurons
  that are dim at baseline.

Then copy the single mask volume into every volume of `masks.zarr` (same format, so metadata, tracking and traces run
unchanged). Because identity is now fixed, add a **"track by identity"** shortcut that writes the final tracks
directly from the mask centroids and skips tracklets / BarlowTrack entirely for still recordings.

Score A/B/C (and combinations) against the baseline with Phase 0.

## Phase 2: Consensus masks from agreement across time

Use either the existing per-volume masks (~1125 x 165 = 185k objects for worm8) or, cheaper and less noisy,
StarDist masks of **eats-worm-style tmip windows** (~110 windows x ~170 objects).

1. Nodes = objects; features = physical-unit centroid (x, y, z in um), plus optionally log-volume and intensity, or
   Barlow embeddings if a model is available. For still recordings the centroid alone may already be enough.
2. Run `multi_seed_propagation` + spectral synchronization (`track_using_label_propagation_clusterer`) to get one
   consensus label and a confidence per object.
3. For each consensus label, vote over its member masks voxel-wise and keep voxels present in >= q of the volumes
   where the label is present (q ~ 0.5, tune with Phase 0). Resolve overlaps between labels by the higher vote.
4. Report the consistency metrics; `dup_frac` directly flags over-segmentation (two objects with the same label in
   the same volume).
5. Sanity baseline: plain HDBSCAN on centroids. If it matches label propagation on worm8, keep the simpler method for
   still data and reserve label propagation for drifting data.

Also try the union of Phase 1 and Phase 2 masks: the consensus catches neurons that never stand out in a pooled image,
and the pooled image catches neurons StarDist misses in noisy single volumes.

## Phase 3: Drift handling (emccd worm5-7)

1. First get a per-volume motion trace (registration on all volumes, plus patch-wise shifts for non-rigid motion) and
   confirm which of the large phase-correlation shifts are real.
2. Options, in order of complexity:
   - per-window references (as in tmip, registered to t=0 with accumulated offsets) linked by label propagation
     (Phase 2) instead of a single global reference;
   - apply the per-volume rigid (or piecewise-rigid) shift to the fixed masks;
   - per-neuron local refinement: allow each fixed mask to shift by up to ~2 px per volume via local template
     matching.
3. Use the split-half and first-vs-second-half proxies to decide whether drift handling is needed at all.

## Phase 4: Pipeline integration

- New option in `segment_config.yaml`, e.g. `segmentation_type: static_reference` / `temporal_consensus`, with
  parameters (reference type, window size, vote threshold), dispatched from `segment_video_using_config_3d`.
- Output stays a per-volume `masks.zarr` plus metadata so all downstream steps work; plus the optional
  track-by-identity shortcut that writes `3-tracking` outputs directly.
- A project-level "valid volumes" range, so that signal loss (worm9) does not break step 4.
- Run on worm8, worm9 (truncated), then emccd worm5-7, and record the Phase 0 tables before/after.

## Open questions

- Recording duration / volume rate for worm8 and the emccd data (worm9 is ~2.1 volumes/s); sets the tmip window size.
- Are the large shifts in the emccd recordings real motion? (Phase 3, step 1.)
- ~~What caused the signal loss in worm9?~~ The worm crawls out of the field of view from ~volume 1050.

### Why masks drift: the tile motion model (2026-12-04)

Test scripts and outputs: `segmentation_for_immob/nmf_tests/`.

- Unlinked masks at segment boundaries (worm1): placed well at the start of their segment and drifting off by its end
  (96% -> 49% well placed); per-mask search variants (around the tiles, +-4..8 px, both candidates) do not help.
- Seeded NMF (footprints refit per 100 volumes in the single-reference frame): demixes neighbours (high-passed
  neighbour correlation 0.37 -> 0.08 worm12, 0.25 -> 0.13 worm1) but footprints wander to brighter neighbours (also in
  worm12, quiet neurons) and do not follow worm1's residual motion: not a tracking mechanism.
- Crops in the raw volumes (`crops_worm1.png`): late in worm1 the neuron is often 8-15 px from where the tile motion
  puts it; the segment-wise StarDist masks are on the neurons.
- Accuracy of the motion model without masks: window-mean MIP at t warped back to window 0, residual shift of 24x24
  patches at the neuron peaks of window 0 (median px, fraction <= 2 px):

| worm1 volume | 100 | 330 | 555 | 785 | 1010 | 1240 |
|---|---|---|---|---|---|---|
| no correction | 3.0 | 6.3 | 6.0 | 8.0 | 8.6 | 7.8 |
| tiles 128/64 (current) | 1.2 (0.65) | 5.2 (0.28) | 7.0 (0.20) | 8.3 (0.03) | 8.9 (0.06) | 9.0 (0.03) |
| tiles 64/32 | 0.8 (0.86) | 3.0 (0.41) | 4.7 (0.34) | 6.3 (0.17) | 6.8 (0.13) | 6.0 (0.11) |
| tiles 64/32, fixed template | 0.8 (0.86) | 2.2 (0.49) | 4.0 (0.39) | 5.5 (0.31) | 6.9 (0.23) | 7.8 (0.23) |
| optical flow, Farneback winsize 9, chained window to window | 0.2 (0.72) | 0.4 (0.72) | 0.6 (0.64) | 1.9 (0.51) | 4.3 (0.45) | 3.9 (0.40) |

  worm12 (little deformation), end of the recording: tiles 128/64 2.2 (0.43), flow 0.2 (0.82). The tile tracker in
  worm1 reports window quality 0.95 against its slowly updated template while the direct match of a tile against window
  0 is 20-60 px away from the tracked position late in the recording (template drift); the overlay of window 0 and late
  windows (`overlay_worm1.png`) shows the same brain, bent and compressed within the ganglion (~100-150 px across),
  which a patch-wise rigid model cannot follow.
- Conclusion: replace the xy tile motion by dense optical flow (window means of the MIPs, chained); within ~500
  volumes it is near perfect in worm1, later it degrades (z changes are not in a MIP flow).

### Optical flow motion model: 2D, 3D or slabs (2026-12-04)

Test scripts and outputs: `segmentation_for_immob/flow_tests/` (`flow3d.py`, results in `flow3d_results.csv`). All
motion models chained window to window on 5-volume window means, evaluated against window 0 at six volumes:
(a) the 3D residual shift of (8, 24, 24) DoG patches at the 3D neuron peaks of window 0 after warping the window mean
back, and (b) the 3D placement ratio of StarDist masks of the first 20 volumes moved by the motion (mean over the
mask's voxels, rounded), on the window mean (ratio >= 1.2 = well placed; 0.86 at window 0 for worm1, 0.92 worm12).

emccd worm1, fraction of masks well placed (median ratio at the end), volumes 100 / 330 / 555 / 785 / 1010 / 1240:

| motion | s / window pair | placement | 3D residual at the end, median xy px (<= 2 px) |
|---|---|---|---|
| tiles 128/64 + tile z (saved run) | - | 0.61 / 0.32 / 0.31 / 0.24 / 0.16 / 0.16 (0.92) | 8.4 (0.06) |
| 2D Farneback on MIPs + tile z | 0.08 | 0.81 / 0.66 / 0.59 / 0.56 / 0.49 / 0.52 (1.25) | 4.8 (0.32) |
| same, without z | 0.08 | 0.81 / 0.66 / 0.59 / 0.57 / 0.50 / 0.52 (1.25) | 5.0 (0.32) |
| 2D + z per 32 px block (3D DoG match after the xy warp) | 0.16 | 0.81 / 0.66 / 0.59 / 0.56 / 0.52 / 0.56 (1.29) | 4.9 (0.34) |
| 3D demons (SimpleITK, 2 levels) | 79 | 0.84 / 0.73 / 0.53 / 0.40 / 0.27 / 0.19 (1.00) | 2.5 (0.47) |
| 3D TV-L1 (skimage, xy pyramid) | 143 | 0.80 / 0.54 / 0.46 / 0.42 / 0.30 / 0.21 (0.99) | 7.8 (0.10) |
| 3D iLK (skimage, radius 4, xy pyramid) | 119 | 0.83 / 0.77 / 0.70 / 0.67 / 0.65 / 0.67 (1.46) | 2.8 (0.43) |
| 3D iLK at half xy resolution (radius 3) | 16 | 0.83 / 0.78 / 0.72 / 0.66 / 0.61 / 0.60 (1.36) | 4.3 (0.31) |
| **2D flow per slab of planes, 6 slabs** | 1.0 | 0.86 / 0.78 / 0.70 / 0.66 / 0.63 / 0.63 (1.41) | 4.0 (0.42) |
| 6 slabs + z per block | 1.2 | 0.86 / 0.80 / 0.72 / 0.67 / 0.64 / 0.63 (1.35) | 3.8 (0.42) |
| 4 slabs / 8 slabs + z per block | 0.9 / 1.4 | end 0.60 / 0.61 | |

worm12 (little deformation), same volumes spread over its 937 volumes: tiles 0.88 -> 0.73 (end median 1.48), MIP flow +
tile z 0.90 -> 0.78 (1.64), 6 slabs 0.91 -> 0.81 (1.72).

- Why slabs: after the MIP flow, the 3D residual of worm1 depends on depth (volume 330: median 4.5 px in planes 4-8,
  0.4 px in planes 12-20; `slabs_worm1.png`): parts of the worm at different depths move differently and one flow of
  the projection follows the bright deep layer. A flow per slab of planes (max projection of 7 planes, 6 overlapping
  slabs, interpolated per plane) costs ~6x the MIP flow and recovers most of what a 3D flow gains.
- Chaining variants of the MIP flow make no difference (steps of 1, 2 or 4 windows; per-window intensity scaling);
  re-anchoring every window to window 0 (residual flow against the first windows) is worse (end 0.42 / 0.28 well
  placed with winsize 15 / 41).
- The tile z model adds nothing to the MIP flow on these metrics; a z per block after the xy warp improves the z
  residual (fraction <= 1 plane at the end 0.62 -> 0.69) but not the placement.
- 3D flows: demons and TV-L1 align the DoG patterns (demons: best residual) but move the masks worse than 2D (they
  fit intensity changes); iLK is the best 3D method and slightly better than 6 slabs late (0.67 vs 0.63 at the end)
  at ~100x the cost (2 CPU-min per window pair, plus 3D window means in memory).
- Per-mask refinement on top of the flow (search of +-2 / +-4 px of a 32 px patch in the warped frame) changes nothing
  (end 0.51 / 0.52 well placed vs 0.51): the warped MIP already matches the reference; what is wrong is not visible
  in the MIP. The patch NCC after warping is high for good and bad masks alike (>= 0.5: 97% of the well placed,
  89% of the badly placed pass), so it is a weak gate.

**Implementation** (`utils_reference_segmentation_flow.py`; `reference_segmentation_params.motion_model: flow`, default
`tiles`; `flow_slabs` [6], `flow_mask_patch` [32], `flow_mask_search` [0]): whole-field jumps removed per volume as
before; Farneback (pyr 0.5, 5 levels, winsize 9, 5 iterations, poly_n 7, sigma 1.5; input blurred sigma 1, scaled by
each window's 50 / 99.8 percentiles) chained over the window means of the MIPs; the tile grid stays for the
per-volume quality (NCC / residual of each volume against its window mean, both warped into the reference frame ->
twitch flags and reference weights) and for the per-tile z model (fed with the flow at the tile centres). A second
pass over the video gives the window means of 6 slab max projections (7 planes each, jump offsets removed), each
with its own chained flow; per plane the field is interpolated between slab centres. The reference warps every
volume with its per-plane fields (time-interpolated between windows) plus the dense tile z; mask shifts are the
field averaged over the mask's voxels; the gate is the NCC of a 32 px DoG patch of the warped window-mean MIP against
the reference MIP (min_mask_quality 0.5). No per-mask search (it did not help, see above). Not combined with epochs.
Saved: `motion.npz` as before (tile shifts sampled from the flow, `motion_model`), `flow.npz` (window flows and slab
flows every 4th pixel). Tests: `test_reference_segmentation_flow.py` (an S-bend within a tile that the tile model
misses by 4.4 px median and the flow follows to 0.4 px; a twitch; two layers sliding apart, which one MIP flow
cannot follow but 4 slabs can; end-to-end runs).

**Real recordings** (steps 1 and 4 on config-only copies, `flow_tests/flow2d/` and `flow_tests/flow_segments/`;
placement_check, per quarter: median ratio / q25 ratio / masks per volume):

| recording | version | Q1 | Q2 | Q3 | Q4 |
|---|---|---|---|---|---|
| emccd worm1 | tiles, single reference (batch 7) | 1.70/1.13/108 | 1.64/1.05/103 | 1.63/1.04/103 | 1.51/0.99/94 |
| | **flow, single reference** | 2.46/1.74/146 | 2.17/1.53/142 | 2.05/1.40/127 | 1.96/1.36/119 |
| | tiles, segments of 300 | 2.18/1.66/146 | 2.46/1.85/151 | 2.50/1.89/139 | 2.63/1.94/143 |
| | **flow, segments of 300** | 2.49/1.86/150 | 2.45/1.84/156 | 2.51/1.86/146 | 2.58/1.87/145 |
| emccd worm12 | tiles, single reference (batch 7) | 2.60/1.90/169 | 2.66/1.96/168 | 2.60/1.95/167 | 2.48/1.89/165 |
| | **flow, single reference** | 2.57/1.99/165 | 2.49/1.94/165 | 2.42/1.86/164 | 2.35/1.79/162 |
| | tiles, segments of 300 | 2.69/2.02/174 | 2.75/2.03/168 | 2.75/2.00/172 | 2.67/1.99/174 |

- worm1, single reference: flow lifts the placement of the whole recording (Q1 1.70 -> 2.46, Q4 1.51 -> 1.96) and
  the masks per volume (94-108 -> 119-146), but still declines over time; late, 13% of the mask-volumes fail the
  gate and 5% the overlap check (Q4: 82% present), where the chained flow has drifted / compressed.
- worm1, segments: with flow the boundary links rise from 74 / 115 / 124 to 135 / 137 / 133 (of ~150 masks;
  median IoU 0.68-0.75), so 196 global neurons instead of 274; placement as with tiles (Q1 better: 2.49 vs 2.18).
- worm12 (almost no deformation): flow is slightly below tiles (Q4 2.35 vs 2.48 on this metric; on a single-volume
  3D ratio with a 5x5 ring at 16 volumes the two are equal: median 1.76 vs 1.75, 0.90 vs 0.88 well placed in Q4).
  Tiles with the per-mask search are already at the noise floor there; the chained flow accumulates a little drift.
- Runtime of step 1 (shared machine): worm12 15 min, worm1 18 min single reference, 22 min in segments.

## Why masks fail to link between segments, overlapping middle-anchored segments, re-ID links (2026-12-04)

Scripts and outputs: `flow_tests/link_analysis.py` (per unlinked mask: IoU partner, chained vs direct position,
placement, brightness, local rigidity, twitch / z jumps), `link_figures.py`, `reid_links.py` (SuperGlue),
`barlow_links.py` (zero-shot Barlow), `spot_check.py`, `chain_consistency.py`. "Direct" = the mask's neuron found
in the next segment's reference by matching a 32 px DoG patch of the previous reference (NCC >= 0.6).

**Causes of the unlinked masks** (both sides, all boundaries; primary cause, a mask can have several flags):

| cause | worm1 flow segs | worm1 tile segs | worm12 tile segs |
|---|---|---|---|
| neuron dim / absent in the other reference (activity, not segmented) | 51 | 102 | 33 |
| propagated mask > 3 px (or 2 planes) from its neuron (motion error) | 27 | 91 | 2 |
| neuron visible in the other reference but not segmented there | 8 | 33 | 8 |
| neuron not found in the other reference (NCC < 0.6) | 9 | 25 | 0 |
| partner within 3 px but IoU < 0.3; split / merge; Hungarian competition | 0 | 6 | 1 |
| unlinked / masks at the boundaries | 95 / 905 | 257 / 883 | 44 / 686 |

- The IoU linking itself is not the problem: almost no unlinked mask has a partner within 3 px (h, i, j: 0-6 masks);
  the unlinked rate is higher for small masks (smallest quartile 25% vs 4-8%), but that is because small masks are
  dim neurons that the other segment did not segment, not IoU fragility.
- Drift at the end of the chain (f) is the second cause and the main one with tiles: unlinked rate 4% when the
  propagated mask is < 1.5 px from its neuron, 22% at 3-6 px, 32% at > 6 px (flow); A's placement ratio in the
  overlap < 1.0: 100% unlinked. The chained error grows with the chain length (flow, worm1: median 0.5 / 0.8 /
  1.0 px and 0.4% / 7.5% / 21.6% of masks > 3 px after 50 / 150 / 300 volumes; worm12: 0.0 px, ~0.3%).
- Activity (g): unlinked masks are dim in the other segment's reference (median brightness percentile 0.20 vs 0.44
  for linked ones; next-segment masks without a link have a visible blob in the previous reference in only 11%).
  Single-channel GCaMP: a neuron that is inactive in one 300-volume segment is not in that segment's reference.
- Twitches / z jumps flag about half of all masks, linked or not: no association.
- Non-rigidity of the true motion (worm1, reference to reference over 300 volumes): median displacement 17-40 px;
  residual after one global translation 6-17 px, after a local translation of neighbours within 30 px 1.0-3.2 px
  (fraction <= 2 px 0.29-0.77), after a local affine (50 px) 1.0-9.1 px (unstable where the head bends). The chained
  flow predicts it better than any local rigid model (residual 0.9-1.3 px). worm12: 3-5 px displacement, residuals
  ~1 px. So the motion is not locally rigid at the 30-50 px scale on worm1; point-set registration of the centroids
  would not beat the flow.
- Caveat: the direct patch match is unreliable in the dense head (median NCC 0.70 at worm1 boundary 1); visual checks
  showed several "drifted" masks whose IoU link was right and the direct match wrong.

**Re-ID linking** (frames near each segment's own reference frame: the reference and 5 volumes; SuperGlue = the
pipeline's global matcher, link if >= 4 of 6 frame pairs; Barlow = zero-shot fused image + position networks of
round_shared_v1 trial 59, the 7 Zimmer networks, mean embedding over the 6 frames, Hungarian + mutual nearest
neighbour, link if >= 5 of 7 networks; keypoints normalised with the training volume's largest axis (900 px) so
that the position branch sees the same physical scale; z / xy voxel ratio 4.615 as in training):

| run, boundary | IoU | SuperGlue | Barlow ens. | IoU = SG (both link) | IoU = Barlow | Barlow image-only = IoU |
|---|---|---|---|---|---|---|
| worm12 tile segs 1 / 2 | 158 / 163 | 163 / 168 | 154 / 156 | 0.98 / 0.98 | 1.00 / 1.00 | 1.00 / 1.00 |
| worm1 flow segs 1 / 2 / 3 | 135 / 137 / 133 | 133 / 133 / 120 | 56 / 100 / 109 | 0.86 / 0.94 / 0.95 | 0.98 / 0.99 / 0.99 | 0.65 / 0.93 / 0.98 |

- Spot checks of 12 disputed worm1 links (crops of both references): IoU right in 8-9, ambiguous 2, wrong 1 (a mask
  8 px off at the end of its chain, where SuperGlue and Barlow agreed on the right partner). SuperGlue alone was
  wrong in most disputes (look-alike neighbours in the dense head). The Barlow ensemble rarely contradicts IoU
  (1 per boundary) and links few masks where IoU found none; the fused networks beat image-only clearly.
- Combined rule (implemented, `segment_link_reid: ['superglue', 'barlow']`): keep IoU links unless both re-ID
  methods agree on another partner; add links where both agree and the partner is free; flag IoU links that one
  method contradicts. worm1 flow segs: 2 overrides, 1 addition, ~30 flags of 405 links; worm12: 0 overrides,
  4 additions.

**Overlapping, middle-anchored segments** (`anchor: middle`, `segment_volumes: 150`, `segment_overlap: 150`: runs of
300 volumes every 150, flows chained forward and backward from each run's middle window, z template there; links by
IoU over 30 of the 150 shared volumes; stitched output from the run whose middle is nearest). Flow only (the tile
model has no anchor option). `flow_tests/flow_overlap/`:

| emccd worm1 | links per boundary (of ~150) | global neurons | in all segments | placement Q1 | Q2 | Q3 | Q4 |
|---|---|---|---|---|---|---|---|
| tiles, segments of 300 | 74 / 115 / 124 | 274 | 47 | 2.18/1.66/146 | 2.46/1.85/151 | 2.50/1.89/139 | 2.63/1.94/143 |
| flow, segments of 300 | 135 / 137 / 133 | 196 | 108 | 2.49/1.86/150 | 2.45/1.84/156 | 2.51/1.86/146 | 2.58/1.87/145 |
| flow, overlapping middle-anchored | 148 / 144 / 147 / 142 / 139 / 142 / 150 | 208 | 115 | 2.61/1.92/154 | 2.58/2.00/155 | 2.55/1.91/147 | 2.64/1.94/154 |

- Links: 94-97% of the masks per boundary (median IoU 0.75-0.82) instead of 87-93%; more boundaries, so the number
  of global neurons is not lower (208 vs 196), but more neurons span the whole recording (115 vs 108).
- Chains are consistent: for segments k and k + 2 (adjacent runs), direct IoU links between k's last and k + 2's
  first 5 volumes against the composed links k -> k + 1 -> k + 2: 798 consistent, 0 inconsistent, 28 only composed,
  11 only direct.
- Re-ID check of all 7 boundaries (SuperGlue + zero-shot Barlow): 0 overrides, 3 additions, 20 flags of 1012 links;
  the Barlow ensemble links 119-145 masks per boundary (56-109 with the 300-volume segments), almost all as IoU.
- Runtime of step 1: ~30 min (8 runs of 300 volumes) vs 22 min for 4 segments of 300 (shared machine).

| emccd worm12 (control) | links per boundary | global neurons | in all segments | placement Q1 | Q2 | Q3 | Q4 |
|---|---|---|---|---|---|---|---|
| tiles, segments of 300 | 158 / 163 | 197 | 153 | 2.69/2.02/174 | 2.75/2.03/168 | 2.75/2.00/172 | 2.67/1.99/174 |
| flow, single reference | - | - | - | 2.57/1.99/165 | 2.49/1.94/165 | 2.42/1.86/164 | 2.35/1.79/162 |
| flow, segments of 300 | 159 / 160 | 196 | 153 | 2.54/1.99/174 | 2.74/2.07/168 | 2.70/2.03/170 | 2.62/1.96/172 |
| flow, overlapping middle-anchored | 165 / 163 / 168 / 167 / 170 | 206 | 151 | 2.75/2.05/173 | 2.76/2.07/168 | 2.74/2.02/175 | 2.70/1.99/179 |

- worm12: links 94-98% per boundary, chains consistent (647 / 0 inconsistent), re-ID check 0 overrides, 2
  additions, 4 flags of 833 links; placement as tiles segments (the drift of the single flow reference is gone).
  Step 1: 22 min (6 runs) vs 13 min for flow segments of 300 and 15 min single reference (about 1.7x). On this
  easy recording the gain over segments of 300 is small (links 94-98% vs 92-95%, placement Q1 / Q4 2.75 / 2.70 vs
  2.54 / 2.62).

**Recommendation.** The links fail mostly because the neuron is not in the other segment's reference (activity /
segmentation differences), which no linker can fix, and second because the previous segment's masks have drifted by
the end of a 300-volume chain. Overlapping middle-anchored segments halve the chain and link over a long overlap:
more links, consistent chains, better placement, at ~1.4-1.7x the step-1 time. Keep IoU as the linker (the linking
mechanics are not the problem); use the SuperGlue + Barlow re-ID check as an option that mainly flags links for
review (on overlapping runs it changes almost nothing). A locally rigid / affine model would not help on worm1 (the
deformation is not rigid at 30-50 px).

## Trace artifacts of the segment-wise flow runs: shared mask shapes, contact gap (2026-12-04, branch flow-shared-masks)

Scripts and outputs: `segmentation_for_immob/flow_tests/` (`compare_methods.py`, `boundary_steps.py`,
`step_causes.py`, `z_steps.py`, `switch_diag.py`, `shared_variants.py`, `contact_gap_sim.py`, `agreement_fig.py`;
results `compare_*.csv`). GT-free trace metrics on step 4's `red_traces.h5` (raw intensity; masks left out = NaN):
large steps per neuron and 100 volumes (|log| of the 3-volume medians after / before > 5%: activity counts too, equally
for two methods on one recording; the difference is mask artifacts), step events (> 5% of neurons stepping > 15% at
once), crosstalk (median correlation of high-passed traces of neighbours < 8 px apart vs 15-30 px), coverage.

**Steps where the stitched output switches segments.** Each segment segments its own reference, so a neuron's mask
changes shape at every switch: on the flow overlapping runs the summed intensity stepped by median 3.7 / 5.2%
(p90 14 / 19%) at the switches against 0.6 / 0.8% elsewhere (worm12 / worm1); 20-24% of neurons stepped > 15% at
each switch, which made flow look worse than tiles on step events (8 / 10 vs 5 / 3).

**Mask area churn.** Masks are moved by rounded per-mask shifts; touching neighbours whose shifts round differently
overlap by a 1-px sliver in some volumes, and the overlap check takes those voxels from both. Large steps coincide
3-5x more often with an area change or a 1-px move of the mask than chance (mask z changes are rare: ~0.05 per
neuron and 100 volumes, 1% of the large steps). With flow, neighbours' shifts differ more than with tiles: voxel
count changes in 32% of mask-volumes (worm1; tiles 14%). Rounding toggles are not the cause (3-15% of the 1-px moves
reverse within 20 volumes; hysteresis changes nothing).

**Fixes** (`utils_reference_segmentation_segments.py`, `utils_reference_segmentation.py`):
- `segment_mask_shapes: shared` (default for segment-wise runs): after linking, every global neuron gets one shape
  (the median-sized of its segments' masks), placed in each segment so that at the switch volume it lands on the same
  voxels as in the previous segment (the previous placement + the two runs' rounded shifts there), unless that is more
  than 1 px / 1 plane from the segment's own mask (then on its own mask, which bounds the chained placement). Voxels
  claimed by two shapes go to neither. The stitched volumes are propagated again (`masks_shared.zarr`; the cached
  segment runs are reused, so a rerun of step 1 costs ~6 min).
- `contact_gap: true` (`remove_contact_voxels`): a 1-px gap between touching masks (voxels with another label among
  their 8 in-plane neighbours removed; a mask that would lose > 50% keeps all). In segment-wise runs the gap is cut
  once in each shape's source layout: cut per segment, it took different voxels at the switches (the two runs map
  their references onto a volume with slightly different deformations), 25% of linked neurons > 5% different vs 8%.
  Simulation on a worm1 segment: voxel-count changes from 16.6% to 0.6% of mask-volumes, 8% fewer voxels per mask.
- Worker pools started with 'spawn' (`process_pool`): forked workers of a segment-wise run (TensorFlow already
  running in the parent from the previous segment's StarDist) segfaulted in libc now and then (BrokenProcessPool in
  propagate_masks_to_zarr, 2 of ~40 segments; kernel log 16:53 and 17:47).

| | worm12 tiles | per-segment masks | shared | shared + continuous | + gap per segment | **+ gap at source** |
|---|---|---|---|---|---|---|
| large steps / neuron / 100 vol | 2.95 | 3.27 | 2.59 | 2.61 | 2.25 | **2.19** |
| step events | 5 | 8 | 5 | 5 | 5 | **4** |
| switch step median / p90 | - | 3.7 / 14% | 1.6 / 7.7% | 1.0 / 6.2% | 1.3 / 7.6% | **0.8 / 4.6%** |
| crosstalk near / far | 0.20 / 0.08 | 0.18 / 0.08 | 0.18 / 0.06 | 0.22 / 0.07 | 0.14 / 0.07 | 0.18 / 0.07 |

| | worm1 tiles | per-segment masks | + gap per segment | **+ gap at source** |
|---|---|---|---|---|
| large steps / neuron / 100 vol | 3.75 | 4.82 | 3.08 | **3.06** |
| step events | 3 | 10 | 8 | 8 (5 small ones at switches, 5-8% of neurons) |
| switch step median / p90 | - | 5.2 / 19% | 2.3 / 11% | **1.3 / 7.4%** |
| crosstalk near / far | 0.21 / 0.08 | 0.08 / 0.06 | 0.11 / 0.05 | 0.13 / 0.04 |
| neurons present >= 90% | 50 | 115 | 115 | 115 |

Remaining at the worm1 switches: neurons re-anchored on their own mask (~20%: the two runs disagree on the position
by > 1 px) and their neighbours. Agreement of matched neurons between tiles and flow is low on high-passed traces
(median r 0.4-0.6; 0.96 without high pass): the methods' slow fluctuations differ (see `agreement_worm12.png`:
rectangular steps in both), not their noise.

### Tiles with the gap, and a fair comparison on matched neurons (2026-12-04)

The contact gap also helps the single-reference tile runs (`flow_tests/tiles_gap/`), so flow vs tiles is compared
with the gap on both, on neurons matched 1:1 by median position (< 4 px, <= 1 plane), in volumes where both have them:

| | worm12 tiles | tiles + gap | flow (shared, gap) | worm1 tiles | tiles + gap | flow (shared, gap) |
|---|---|---|---|---|---|---|
| large steps / neuron / 100 vol (matched) | 2.83 | 2.58 | **2.12** | 3.55 | 2.99 | **2.29** |
| crosstalk 8-12 px | 0.16 | 0.10 | **0.086** | 0.33 | **0.13** | **0.13** |

Coverage: worm1 neurons present >= 90% tiles 50 vs flow 115 (presence p05 0.69 vs 0.88); worm12 tiles slightly
ahead (165 vs 151).

## Representative recordings with flow + overlapping segments + shared shapes (2026-12-04, flow_tests/rep_overlap)

Nine recordings of the 561 batch (emccd L21/L24/E40, cmos dual E20/E40, beamsplit), each a copy of its batch-7 tiles
project (`rep_summary.py` compares with that project; `rep_summary_v2.csv`). Red traces: the red channel is a
structural marker, so its large steps are artifacts (mask moves / area changes, motion), not activity.

| recording | valid >= 90% tiles / flow | large steps tiles / flow | matched | crosstalk tiles / flow | switch p90 / control p90 |
|---|---|---|---|---|---|
| L24 worm6 (36 px move at 675) | 115 / 87 | 6.8 / 2.9 | 5.3 / 2.7 (47) | 0.22 / 0.10 | 10.2 / 2.7% |
| dual E20 worm9 (2 vol/s) | 153 / 141 | 0.49 / 0.16 | 0.34 / 0.15 (121) | 0.32 / 0.10 | 2.6 / 1.1% |
| L21 worm13 | 126 / 144 | 5.8 / 2.0 | 3.9 / 1.4 (96) | 0.16 / 0.07 | 7.5 / 2.6% |
| L27 worm3 | 188 / 182 | 1.26 / 0.58 | 0.98 / 0.42 (128) | 0.36 / 0.07 | 3.6 / 1.2% |
| L27 worm4 | 127 / 170 | 2.2 / 0.66 | 1.19 / 0.35 (86) | 0.14 / 0.05 | 5.2 / 1.6% |
| dual 4_9 worm6 | 165 / 148 | 2.2 / 0.82 | 2.15 / 0.77 (84) | 0.26 / 0.10 | 5.5 / 1.5% |
| dual worm9 (degraded) | 59 / 75 | 1.5 / 0.98 | 0.34 / 0.58 (34) | 0.39 / 0.30 | 6.3 / 1.8% |
| dual 4_9 worm5 (tail moving) | 10 / 41 | 1.6 / 1.4 | 0.95 / 1.26 (37) | 0.14 / -0.02 | 10.8 / 1.9% |
| dual worm10 | 142 / 147 | 2.7 / 0.78 | 1.72 / 0.49 (93) | 0.37 / 0.27 | 4.0 / 1.1% |

- Large steps and crosstalk: flow lower in 9/9 and 8/9 (matched large steps: 7/9; the two exceptions are the
  degraded / moving-tail recordings with < 40 matched neurons).
- Neurons present per volume: flow >= tiles nearly everywhere (L24 worm6 after the move 178 vs 130; dual 4_9 worm5
  higher in 18 of 19 50-volume windows). Lower "valid >= 90%" counts come from identities split at segment
  boundaries (L24 worm6: 443 global neurons; dual 4_9 worm5: 465), not from fewer masks.
- L24 worm6: a 36-px move over ~10 volumes right at the switch 675 (segments 3/4). Only 99 of 185 masks link: some
  masks match the other run before the move and nothing after (or vice versa), with both gates on, i.e. one of the
  two runs followed the wrong neuron across the move (unknowable without ground truth). Linking with the IoU only over
  volumes where both masks pass their gate (`gated_overlap_iou`, now default `segment_link_gated: true`): 99 -> 110,
  and +0-5 links at other boundaries, no link changed partner.

### What is left at the switches, and what did not fix it

`switch_cause.py`: at every switch (volume c), each neuron's voxels at c-1 vs c and its summed red intensity in
c-5..c+4 straight from the data (control: c+37). worm13: 44% of neurons change voxel count at the switches (5% at
the controls) and those carry 111 of the 138 steps > 5%; neurons with identical voxels step no more than the control.
The shared shapes themselves differ in voxel count between neighbouring segments for ~45% of linked neurons: the
conflict rule and the 50% fallback act in each segment's reference layout, which differs (36% of neurons are
re-anchored on their own mask, max_dev 1 px).

Tried (options kept, not default):
- `segment_shared_overlap: volume`: propagate the full shared shapes and resolve overlaps only in the moved volumes
  (identical voxels for continuously placed neurons on both sides of a switch). Switch: same voxels 44 -> 56%, steps
  > 5% 138 -> 123; but large steps 2.02 -> 2.34: shapes from different source segments touch, and the overlap check
  flickers with the rounding of the shifts (area changes 5.1 -> 8.6% of mask-volumes).
- `volume` + a gap in all segments (`gap_all_segments`: cut from each shape every voxel that touches a neighbour in
  any segment's layout): area flicker gone (0.4%), switch area changes 374 -> 30, but masks 13% smaller and large
  steps 2.02 -> 2.98 (worm13), 2.91 -> 3.94 (L24 worm6): the smaller masks sit on the neurons' flanks, so the 1-px
  moves of normal tracking change the sums more (switch 'shift' steps: median 2.0 -> 3.6%).
- So mask size matters more for red stability than identical voxels at the switches; the switches carry only a small
  part of all steps. Default stays `reference` (shared shapes, gap at the source).
- `segment_shared_max_dev` (worm13, reference mode): how far the continuous placement may be from a segment's own
  mask before it is re-anchored. Larger values remove the 'shift' steps at the switches but let the chained
  placement drift off the neurons (mask placement ratio in the last quarter 1.99 -> 1.74):

  | max_dev (z, y, x) | 1,1,1 | 1,2,2 | 2,3,3 | 99 |
  |---|---|---|---|---|
  | re-anchored at the switches | 36% | | | 22% |
  | large steps (all / matched) | **2.02 / 1.40** | 2.07 / 1.58 | 2.26 / 1.55 | 2.51 / 1.70 |
  | switch steps > 5% (of 855) | 138 | 122 | 112 | 106 |
  | placement ratio, quarter 4 | 1.99 | 1.95 | 1.86 | 1.74 |

  Kept at 1 px. The voxel-count changes at the switches (~364 of 855) do not depend on it: they are conflicts,
  ~45% of the linked neurons lose voxels to an overlapping shape in one of the two segments (`area_cause.py`; the
  fallback to the own mask is rare).
- Gated links on L24 worm6 (default now): boundary 4 99 -> 110 links, global neurons 443 -> 425, valid >= 90%
  87 -> 94, matched large steps 2.71 -> 2.60; worm13 unchanged.

### Overlaps cut in all segments, and the final defaults on the 9 recordings (2026-12-05)

The voxel-count changes at the switches are overlap conflicts that differ between the segments' reference layouts. Fix
(`segment_shared_cut_overlaps: true`, default): every voxel of a global shape that overlaps another shape in ANY
segment's layout is cut from the shape once, for all segments (only if that removes <= 50% of the shape, else the full
shape is kept and the per-segment rule applies). Unlike `gap_all_segments` it cuts only overlaps, not contacts, so the
masks stay nearly as large. worm13: switch steps > 5% 138 -> 104, switch p90 0.075 -> 0.062, step events 2 -> 0,
large steps 2.02 -> 2.05 (matched 1.40 -> 1.39); L24 worm6: switch steps > 5% 171 -> 131, p90 0.103 -> 0.091,
large steps 2.85 -> 2.92.

Final defaults (flow slabs, 150-volume segments with 150 overlap anchored in the middle, shared shapes in `reference`
mode, overlaps cut in all segments, gated links, max_dev 1 px, contact gap), all 9 representative recordings
(`flow_tests/rep_summary_versions.csv`, tags final1 / cutov; before = shared_ref, `rep_summary_v2.csv`):

| recording | large steps tiles | flow before -> final | matched tiles / final (n) | switch p90 before -> final | ctrl p90 | xtalk tiles / final | valid90 tiles / final |
|---|---|---|---|---|---|---|---|
| dual E20 worm9 | 0.49 | 0.16 -> **0.12** | 0.34 / 0.12 (120) | 0.025 -> **0.016** | 0.011 | 0.32 / 0.10 | 153 / 141 |
| E40 L27 worm4 | 2.23 | 0.66 -> **0.60** | 1.22 / 0.38 (87) | 0.052 -> **0.027** | 0.016 | 0.14 / 0.06 | 127 / 170 |
| E40 L27 worm3 | 1.26 | 0.58 -> **0.52** | 0.96 / 0.39 (129) | 0.036 -> **0.022** | 0.012 | 0.36 / 0.05 | 188 / 182 |
| dual E40 L27 worm9 | 1.51 | 0.98 -> **0.91** | 0.33 / 0.54 (35) | 0.063 -> **0.037** | 0.018 | 0.39 / 0.31 | 59 / 75 |
| dual 4_9 worm6 | 2.20 | 0.82 -> **0.78** | 2.19 / 0.76 (82) | 0.055 -> **0.045** | 0.015 | 0.26 / 0.07 | 165 / 148 |
| dual 4_9 worm5 | 1.60 | 1.44 -> **1.31** | 0.78 / 1.10 (33) | 0.108 -> **0.081** | 0.018 | 0.14 / 0.01 | 10 / 41 |
| dual E40 L27 worm10 | 2.67 | 0.78 -> **0.74** | 2.12 / 0.58 (97) | 0.040 -> **0.023** | 0.011 | 0.37 / 0.25 | 142 / 147 |
| L21 E40 worm13 | 5.81 | 2.02 -> **2.04** | 3.65 / 1.39 (95) | 0.075 -> **0.062** | 0.027 | 0.16 / 0.07 | 126 / 144 |
| L24 E40 worm6 | 6.77 | 2.91 -> **2.92** | 5.05 / 2.98 (43) | 0.102 -> **0.091** | 0.028 | 0.21 / 0.10 | 115 / 94 |

- The cut lowers the switch p90 in 9/9 (by 10-48%) and the overall large steps in 7/9 (the other two +0.5%).
- Against tiles: large steps lower in 9/9 (2-4x on most), crosstalk lower in 9/9, matched large steps lower in 7/9
  (the two exceptions are the degraded dual recordings with < 40 matched neurons).
- The switches still step 1.5-3x more than the control volumes (p90). Neurons whose voxel count changes at a switch:
  44 -> 13% (worm13), 46 -> 16% (L24 worm6), 6-12% on the good recordings, 26% on dual 4_9 worm5. The switch steps
  > 5% that are left split about evenly between 'area' and 1-px 'shift' re-anchoring (e.g. worm13 40 / 48 of 104).
  (switch_cause.csv had a stale header from an older column order; repaired 2026-12-05, backup .bak_header.)
- Batch: the other 16 recordings with the 561 laser, `flow_tests/flow_all/`, run with a pinned copy of this code
  (`dlc_for_wbfm_flow2_snap_final1`).

## Crossfading the overlapping runs in the traces (2026-12-05)

At the control volumes the masks are mostly identical ('same') and still step > 5% for ~2% of the neurons on worm13 /
L24 worm6: those steps are in the red data, not the masks. So the mask artifact that is left is the switch: 11.8% of
the neurons step > 5% at each switch on worm13 (control 2.5%), all in the same volume, which is the worst kind for
population analyses.

Idea: every volume between two run middles is covered by both runs, so take the trace from both and crossfade (weight
1 at a run's middle, 0 at the neighbour's middle; `segment_blend_weights`) instead of switching at one volume. Offline
first (`flow_tests/blend_masks.py`: each run's shared masks propagated over the whole run; `blend_test.py`: red sums
per run and neuron, hard vs crossfaded, same metrics as compare_methods). worm13:

| red sums | large steps | switch > 5% | switch p90 | control > 5% | xtalk near / far | neurons >= 50% |
|---|---|---|---|---|---|---|
| hard switch (= the pipeline, 2.045) | 2.04 | 11.8% | 0.058 | 2.5% | 0.074 / 0.025 | 178 |
| crossfade | **1.46** | **0.9%** | 0.020 | 1.5% | 0.057 / 0.028 | 185 |
| crossfade, gate per volume 3 px | 1.59 | 1.9% | 0.021 | 1.8% | 0.054 / 0.026 | 185 |
| crossfade, gate per volume 5 px | 1.47 | 0.9% | 0.020 | 1.5% | 0.057 / 0.028 | 185 |
| crossfade, gate per neuron and boundary (median) 3 px | 1.47 | 0.9% | 0.020 | 1.5% | 0.057 / 0.028 | 185 |

- The switch steps are gone (below the control rate), and the large steps drop by 28% overall: averaging two
  independently tracked masks also halves each run's own 1-px mask moves. Crosstalk does not grow (near pairs lower).
- Gate: where the two runs place a neuron far apart they may follow different neurons (L24 worm6 volume 675); there
  only the dominant run is used. A per-volume gate at 3 px flickers (in and out of the blend) and costs part of the
  gain.

Implementation (branch flow-shared-masks): step 1 (`segment_blend_traces`, default true) propagates each segment's
shared masks over its whole run and marks segments.npz (`blend_traces`, `segment_masks`, `n_total`); step 4
(`extract_traces_using_config` -> `_blend_reference_segment_traces` -> `blend_segment_traces`) recomputes area, red /
green sums and weighted centroids per run in the overlap volumes (bincounts on the labelled voxels) and crossfades
them. The label video (reindexed masks, GUI) stays the stitched one.

L24 worm6 offline (red sums): hard 2.92 large steps, switch > 5% 11.9% (control 1.7%); crossfade 2.57 / 1.5%; gate
per volume 3 px 2.67 / 2.5%; gate per neuron and boundary 3 px **2.50 / 1.5%** (5 px: 2.58); near crosstalk 0.196 ->
0.184; neurons present >= 50% 129 -> 147. Default: gate per neuron and boundary, `segment_blend_max_dist` 3 px.
Far-pair correlation rises slightly (0.059 -> 0.071): with each run's independent mask noise averaged out, the shared
global component is a larger part of the high-passed traces; the near - far excess drops.

End to end on worm13 (steps 1 + 4, `rep_summary_versions.csv` blend1 = gate per volume, blend2 = per neuron and
boundary): large steps 2.045 (cutov) -> 1.596 -> **1.488**; matched 1.39 -> 1.19; switch p90 0.062 -> **0.0235**
(control 0.025); near crosstalk 0.072 -> 0.050; 11 neuron x boundary pairs not blended. The stitched label video is
unchanged (switch_cause identical). Step 1 propagates the shared shapes over ~2x the volumes (+~3 min).

E40 L27 worm4 offline (a good recording): large steps 0.604 -> 0.50 (crossfade, both gates), switch > 5% 5.6% ->
0.2% (control 1.3%). The near-pair crosstalk metric moved up here (0.042 -> 0.057-0.070), but it rests on ~30 pairs
and its pair set changes with the neurons kept; on the SAME pairs (`xtalk_paired.py`), the median change of the
high-passed correlation, crossfade vs hard: 8-12 px +0.014 / +0.008 / -0.002 (worm4 / worm13 / L24 worm6), 4-8 px
-0.006 / -0.017 / -0.006 (3-7 pairs), 15-30 px +0.001 / +0.005 / +0.004. So at most ~+0.01 for neighbours (tiles ->
flow was -0.1 to -0.3), possibly only because each trace's independent noise is smaller.

### Crossfade end to end on all 9 representative recordings (blend2, 2026-12-05)

Steps 1 + 4 with snapshot `dlc_for_wbfm_flow2_snap_blend2` (`flow_tests/rep_overlap/rerun_blend.sh`; cached segment
runs). `rep_summary_versions.csv` (flow vs tiles), and on the SAME neurons (present >= 50% in both versions, same
global label, < 2 px apart; `flow_tests/paired_versions.py` -> `paired_blend2.csv`):

| recording | large steps final1 -> blend2 (same neurons) | n | near xtalk change (same pairs) | far | switch p90 (control) | blend2 vs tiles: large steps / matched / xtalk |
|---|---|---|---|---|---|---|
| L24 worm6 | 2.95 -> 2.23 | 120 | +0.001 | +0.004 | 0.091 -> 0.031 (0.029) | 2.59 vs 6.77 / 2.25 vs 5.18 / 0.148 vs 0.215 |
| dual E20 worm9 | 0.113 -> 0.071 | 158 | -0.008 | +0.001 | 0.016 -> 0.009 (0.010) | 0.071 vs 0.49 / 0.078 vs 0.38 / 0.088 vs 0.324 |
| L21 worm13 | 1.82 -> 1.27 | 161 | +0.009 | +0.003 | 0.062 -> 0.024 (0.025) | 1.49 vs 5.81 / 1.19 vs 4.11 / 0.050 vs 0.162 |
| E40 L27 worm3 | 0.53 -> 0.45 | 213 | 0.000 | +0.002 | 0.022 -> 0.010 (0.011) | 0.45 vs 1.26 / 0.36 vs 1.11 / 0.073 vs 0.359 |
| E40 L27 worm4 | 0.60 -> 0.50 | 176 | +0.003 | +0.001 | 0.027 -> 0.011 (0.015) | 0.51 vs 2.24 / 0.36 vs 1.24 / 0.058 vs 0.142 |
| dual 4_9 worm5 | 1.20 -> 1.03 | 110 | -0.016 | +0.008 | 0.081 -> 0.032 (0.022) | 1.47 vs 1.60 / 0.73 vs 1.19 / -0.014 vs 0.142 |
| dual 4_9 worm6 | 0.76 -> 0.69 | 189 | +0.002 | +0.003 | 0.045 -> 0.023 (0.014) | 0.71 vs 2.20 / 0.84 vs 2.33 / 0.066 vs 0.257 |
| dual worm9 | 0.89 -> 0.84 | 121 | -0.009 | +0.006 | 0.037 -> 0.019 (0.018) | 0.91 vs 1.51 / 0.44 vs 0.50 / 0.309 vs 0.386 |
| dual worm10 | 0.75 -> 0.67 | 176 | +0.006 | +0.004 | 0.023 -> 0.011 (0.011) | 0.66 vs 2.67 / 0.47 vs 1.96 / 0.254 vs 0.370 |

(final1 = cutov for L24 worm6 and worm13.) On the same neurons the large steps drop in 9/9 (-5 to -37%), the
crosstalk of the same pairs is unchanged (within +-0.016, median +0.002), and the switch steps are at the control level
in 7/9 (dual 4_9 worm5 / worm6: 1.5x control, from 3-4x). Against tiles, flow now has fewer large steps, fewer large
steps on the matched neurons (9/9; was 7/9) and lower near crosstalk in 9/9. The summary-table crosstalk of L24 worm6
rose (0.099 -> 0.148) only because the neuron set changed (23 pairs; on the same pairs +0.001). Neurons present >= 90%
are equal or higher (dual 4_9 worm5 41 -> 55): where one run lacks a neuron the other run's trace fills in.

What is left: fragmented identities. Each run segments its own reference, and neurons dim (inactive) in a run's
reference are not segmented there (see "Why masks fail to link"): unlinked masks have no unlinked partner within 4 px
in the other run (0-4 per boundary). Neurons present >= 90%: 94 (L24 worm6, 425 global identities), 145 (worm13, 236),
55 (dual 4_9 worm5, 490). L24 worm6 volumes 674-676: almost no masks in either run (gated twitch); links_04 = 110.

## Carrying unlinked neurons into the runs that did not segment them (2026-12-05)

Scripts: `flow_tests/frag_stats.py`, `unlinked_near.py`, `carry_test.py` / `carry_test3.py` (carry accuracy),
`carry_dry.py` (counts, nothing written), `carry_validate.py` (leave-one-out traces).

Fragments that look like one neuron segmented again later at the same place (an identity ending and another starting
within 3 px, overlapping < 20%) are rare (0-5 pairs per recording), and an unlinked mask has an unlinked mask of the
other run within 4 px at its switch in 0-4 cases per boundary. So the identities end because the other run did not
segment the neuron (dim / inactive in that reference), not because a link was missed: the fix is to keep tracking the
neuron there, not a better linker.

Accuracy of carrying with the flow alone (`RunFlow`: each run's saved window / slab fields, every 4th px, float16;
applied to a run's own masks they reproduce its saved shifts to 0.01-0.06 px median), on the neurons both runs
segmented (carried place vs the segmented centroid; the segmented centroids themselves differ by ~0.3 px between runs):

| hops | worm13 xy median / p90 / > 2 px | z > 1 plane | L24 worm6 > 2 px | dual 4_9 worm5 > 2 px |
|---|---|---|---|---|
| 1 | 0.31 / 0.91 / 2% | 6% | 9% | 21% |
| 2 | 0.51 / 1.59 / 7% | 14% | 20% | 41% |
| 3 | 0.69 / 2.28 / 13% | 21% | 33% | 54% |

The errors are local and come in groups: Spearman 0.26-0.52 between a landmark's error and its 6 neighbours' median
error; where the neighbours agree to < 1 px only 1.4-3.3% are > 2 px off (10% on dual 4_9 worm5), where they are off
by >= 2 px 60-68%. L24 worm6 boundary 4 (the twitch at volume 675) has 42% > 2 px. Correcting by the neighbours'
median residual helps little (L24 > 2 px 10.4 -> 7.1%), but their agreement is a good gate.

`carry_unlinked_masks` (option `segment_carry_runs`, default 0 = off): forward and backward hops (median over 9
volumes around the switch), corrected by the 6 nearest landmarks' median residual, gated on their median error < 1 px
(`segment_carry_max_landmark_error`), up to `segment_carry_runs` hops from the nearest run that segmented the neuron;
the neuron's shared shape goes into the run's shared reference masks on free voxels if >= half of it is free; it moves
with the run's flow (`carried_mask_motion`: gate = twitch flags and the median quality of the 3 nearest own masks).

Leave-one-out (`carry_validate.py`: neurons both runs segmented, carried from run k-1 into k as if k had not segmented
them, the neuron itself left out of the landmarks; red sums over run k's stitched range vs the neuron's own shape in k):

| | n | voxel IoU | trace corr median / p10 | high-passed corr median / p10 | level ratio median / p10 |
|---|---|---|---|---|---|
| worm13, gate passed | 222 | 0.77 | 0.973 / 0.83 | 0.86 / 0.57 | 1.00 / 0.95 |
| worm13, gate failed | 123 | 0.79 | 0.980 / 0.89 | 0.89 / 0.60 | 1.00 / 0.97 |
| L24 worm6, gate passed | 172 | 0.77 | 0.985 / 0.85 | 0.89 / 0.51 | 1.00 / 0.94 |
| L24 worm6, gate failed | 135 | 0.76 | 0.973 / 0.65 | 0.85 / 0.37 | 1.00 / 0.77 |

Dry runs (2 hops, gate 1 px; 1.5 px changes little): neurons covering >= 90% of the volumes worm13 144 -> 159 (of 236
identities), L24 worm6 94 -> 97, dual 4_9 worm5 103 -> 113, dual worm10 147 -> 162; carried masks per run 5-19
(worm13: 82 placed, 48 hops refused, 19 not placed for lack of room). Step 1: +15-30 s.

End to end on worm13 (steps 1 + 4, `segment_carry_runs: 2`; carry2 = carried shapes on all free voxels, carry3 = with
a 1-px in-plane gap to the other masks, now the default of `carry_unlinked_masks`):

| worm13 | blend2 | carry2 | carry3 |
|---|---|---|---|
| neurons present >= 90% | 145 | 163 | 157 |
| large steps, all neurons present >= 50% | 1.49 | 2.26 | 1.83 |
| large steps, the same 169-171 neurons as blend2 | 1.28 / 1.30 | 1.34 | **1.30** |
| large steps, neurons matched to tiles | 1.19 | 1.43 | 1.19 |
| near / far crosstalk, same pairs | | +0.000 / +0.000 | +0.000 / +0.000 |
| carried neurons: steps in carried / native parts | | 8.1% / 5.8% | 5.7% / 4.5% |
| switch p90 (control) | 0.024 (0.025) | 0.026 (0.027) | 0.026 (0.026) |

- Without the gap the carried masks overlapped the run's own masks after 1-px moves (both move by the same field but
  rounded differently): the own masks' traces got 4% more steps. With the gap the own masks are unchanged.
- The large steps over all neurons rise because the carried neurons are dim (relative noise is larger): they step
  4.5% per 100 volumes where they are segmented, against ~1.3% for the others; the carried parts step a little more
  (5.7%). The summary metric now includes 48 such neurons (presence >= 50%) instead of 21.

carry3 (snapshot `dlc_for_wbfm_flow2_snap_carry3`) on four recordings, against blend2 (`flow_tests/carry_summary.py`,
`paired_versions.py`):

| recording | carried masks | neurons >= 90% | same neurons, large steps | carried neurons: steps carried / native parts | same-pair crosstalk | switch p90 (control) |
|---|---|---|---|---|---|---|
| L21 worm13 | 77 | 145 -> 157 | 1.298 -> 1.298 | 5.7% / 4.5% | +0.000 | 0.026 (0.026) |
| L24 worm6 | 68 (422 hops refused) | 94 -> 96 | 2.475 -> 2.500 | 7.2% / 7.6% | +0.000 | 0.032 (0.030) |
| dual 4_9 worm5 | 79 (479 refused) | 55 -> 56 | 1.390 -> 1.409 | 2.3% / 4.2% | +0.000 | 0.032 (0.021) |
| E40 L27 worm4 | 39 | 170 -> 174 | 0.503 -> 0.508 | 1.3% / 1.5% | +0.000 | 0.011 (0.016) |

- The own neurons' traces are unchanged (within 1.5%), the crosstalk of the same pairs too, and the carried parts of
  the traces are as clean as the same neurons' segmented parts. The gain is small except on worm13: +1 to +12 neurons
  that cover >= 90% of the recording.
- On the degraded recordings most hops are refused: L24 worm6 (the 24 px jump at volume 674; landmark error 2.7 px at
  that boundary) 255 for too few landmarks near the mask (< 3 within 30 px and 2 planes), 104 without a usable volume
  at the switch (gated); dual 4_9 worm5 (the tail moving next to the head) similar. That is the intended behaviour.
- The summary metric "large steps over all neurons present >= 50%" rises (worm13 1.49 -> 1.83) only because it then
  includes dim neurons, whose traces step more wherever they are tracked.

Decision for now: `segment_carry_runs` stays an option, default 0 (it changes which neurons enter population analyses;
the user should decide). The 561 figures are made from blend2 (no carry); the four projects were put back to blend2
(`rep_overlap/restore_blend2.sh`, steps 1 + 4 with snapshot blend2, traces checked identical to versions/blend2).

## Sub-pixel mask sums (offline only, 2026-12-05)

Large steps coincide 3-5x more often than chance with a 1-px move of the mask (the rounded shift changes). Test
(`flow_tests/subpix_test.py`): each run's shared shapes moved by its saved shifts, red summed (a) at the rounded shift
(as the pipeline, without its overlap check) or (b) bilinear in xy (the sums at the four integer shifts around the
fractional one, weighted: the image sampled at the fractional position); z rounded; runs crossfaded.

| recording | large steps rounded -> bilinear | same-pair crosstalk change 8-12 px / 15-30 px |
|---|---|---|
| E40 L27 worm3 | 0.300 -> 0.235 (-22%) | +0.015 / +0.014 |
| dual worm10 | 0.600 -> 0.487 (-19%) | +0.043 / +0.032 |
| dual E20 worm9 | 0.055 -> 0.053 | +0.018 / +0.004 |
| dual 4_9 worm6 | 0.598 -> 0.571 (-5%) | +0.032 / +0.003 |

The steps drop by up to a fifth (the 1-px moves become gradual; the total change over the move stays), but near pairs
correlate 0.00-0.03 more than far pairs afterwards: the bilinear sum reaches up to a pixel beyond the rounded mask, into
the contact gap and the neighbour's edge. Not implemented in the pipeline; an option to weigh (e.g. with the shapes
eroded by a pixel for the sums) if the steps matter more than the crosstalk. Implementation sketch: in
`blend_segment_traces`, over every volume of every run, the per-label fractional part of the saved shifts
(mask_shifts.npz; carried masks' shifts would have to be saved by step 1) and 4 gathers per labelled voxel.

## All 25 recordings with the 561 laser, blend2 (2026-12-05)

The 16 not in the representative set (`flow_tests/flow_all`, snapshot blend2: 7 run fresh, 9 first run with final1 and
then again with blend2 from their cached segment runs; `flow_all/summary_blend2.csv`, rep_summary.py against the tiles
project each copy was made from):

- Large steps lower than tiles in 16/16 (tiles 1.0-5.8, flow 0.03-2.6), on the matched neurons 16/16, near crosstalk
  16/16 (tiles 0.14-0.43, flow 0.01-0.16). Dropout volumes: dual E20 L11 worm8 119 -> 3, L21 worm1 26 -> 1.
- Switch steps at the control level in 15/16; L21 worm10 p90 0.054 vs control 0.026 is activity: at switches 1-3
  the two runs' sums of the stepping neurons are identical (same voxels) and fall smoothly over ~15 volumes (calcium
  decays of a population event; signed: mostly down at 225 and 375, up at 525), not a mask change.
- Neurons present >= 90%: flow lower than tiles in 9/16 (by 4-26; dual E20 L11 worm8 52 -> 30, L24 worm5 150 -> 124,
  L21 worm5 146 -> 125), higher in 7/16 (L21 worm1 50 -> 116). The identities that end where a run did not segment the
  neuron (see the carry section) are the main cost of the flow runs; `segment_carry_runs` recovers part of it.

## Where flow loses neurons, and carry v4 (2026-12-05)

Flow has fewer neurons present >= 90% than tiles in 9/16 batch recordings (`flow_tests/loss_cause.py`,
`frag_pairs.py`, `carry_bound.py`):
- The missing volumes of the neurons present 50-90% are almost all whole runs whose identity set lacks the neuron
  (typically 2 of 6-13 runs; L24 worm5 16879 volumes vs 418 gated inside runs that have it). Exception: dual E20 L11
  worm8, 6152 vs 4789.
- Hardly ever a missed link: complementary fragments within 3 px: 0-7 pairs per recording, none reaching 90% together.
  Each run picks its own 220 objects and marginal (dim) neurons drop in and out.
- Upper bound of carry (every unlinked neuron carried into all runs within 2 hops, no gate): L24 worm5 122 -> 164
  (tiles 150), L21 worm5 121 -> 153 (tiles 146), L21 worm10 123 -> 166 (tiles 130); +5 to +43 over the 16.
- carry3 reached a small part of that (dry run, L21 worm5: 52 carried of ~170 candidates; 41 refused for < 3
  landmarks within 30 px, 16 by the landmark error, 18 crowded).

Leave-one-out on the linked neurons, 1 hop (`gate_loo.py`, `gate_radius.py`, `template_loo.py`; L24 worm5, L21
worm5, L21 worm10, dual E20 L11 worm8):
- The landmark correction makes the place worse in every group: > 2 px from the segmented place where the gate
  passes 4.7 -> 6.1%, 5.0 -> 6.5%, 4.6 -> 5.9%, 7.9 -> 9.9% (flow only -> corrected). The magnitude of the
  neighbours' residuals is a useful gate; their median as a correction mostly adds their own centroid jitter.
- Landmark radius 60 px / +-3 planes instead of 30 / +-2: 86-89% of the neurons pass (57-68%), > 2 px in 4.4-7.0%
  (4.6-5.0%); the refused ones > 2 px in 22-27%. Few landmarks: 3-5% (dual E20 worm8 19%).
- A spread gate (median |residual - their median|) is no better than the magnitude.
- Template refinement (the neuron's patch in run a's reference mean matched in run b's, +-3 px, NCC, parabola
  sub-pixel): > 2 px 8.5 -> 6.5% but > 1 px 22.7 -> 27.2%; as a hybrid (template only where it disagrees with the
  flow by > T px) 7.2-7.9% / 22.5-23.5%. Not used.

carry v4 = flow-only place, gate radius 60 px / +-3 planes (`landmark_correction` option, default off). Dry run
(carried, neurons covering >= 90% of the volumes from the identity sets: native -> carry):

| recording | carry3 | carry v4 |
|---|---|---|
| L21 worm13 | 145 -> 157 (e2e) | 101 carried, 144 -> 158 |
| L21 worm5 | 52 carried, 121 -> 125 | 74 carried, 121 -> 127 |
| L24 worm5 | 49 carried, 122 -> 128 | 88 carried, 122 -> 130 |
| L21 worm10 | | 81 carried, 123 -> 130 |
| dual E20 L11 worm8 | | 197 carried, 66 -> 69 |

The remaining refusals are mostly crowded (31-63): a run's own masks hold >= 50% of the carried shape's voxels
(with min_free 0.3 or without the contact gap only 8-14 more pass). End to end on four recordings: `run_carry4.sh`.

### Linking across runs that lack the neuron (gap links, 2026-12-05)

Of the carried masks not placed for lack of room, 7-13 per recording (L21 worm5, L24 worm5, worm13) were blocked by
another carried mask whose identity never shares a run with theirs: one neuron, two identities on either side of a
run that did not segment it (links are only made between neighbouring runs). `link_across_gaps` (run before the
carry when segment_carry_runs > 0; carry_kwargs gap_links=False: off): a neuron of run a that a + 1 lacks is
carried with the flow up to carry_runs runs on; where it lands within 2 px / 1 plane of exactly one neuron whose
identity never shares a run with its own, and that one carried back lands on it the same way, the identities are
joined (then renumbered 1..n; segments.npz gap_links: the joined identities). Dry runs (`gaplink_check.py`,
`gaplink_dry.py`): 3-8 pairs (median 1.0-1.5 px, none ambiguous) in the four batch recordings; neurons covering
>= 90% of the volumes with carry + joins vs carry alone: L21 worm5 129 / 127, L24 worm5 135 / 130, L21 worm10 136 /
130, worm13 160 / 158. Dual E20 L11 worm8: 37 joins, >= 75% 74 -> 80 (joins alone). End to end (carry5 = carry v4 +
gap links): `run_carry4.sh` (runs carry5).

Neuron counts at the 561 analysis' threshold (present >= 75%, calc_default_traces), flow (blend2) vs tiles, all 25
recordings: flow >= tiles in 12, median difference -2 (at 90%: -4). Largest losses: dual E20 L11 worm8 68 -> 39,
L24 worm6 126 -> 96, dual 4_9 worm5 127 -> 102, L24 worm5 178 -> 164; largest gains L21 worm1 73 -> 131, E40 L26
worm1 148 -> 178, L21 worm2 132 -> 159.

L24 worm6 (126 -> 96) is one boundary (runs 3 -> 4: 110 of 185 masks linked, median IoU 0.62, elsewhere 151-168
and 0.75-0.82): a posture change at volume ~680, in the middle of the overlap (each run's mask quality 0.99 -> 0.91
on the far side of it). The field of view has a second cluster of neurons (x 280-380) besides the head (x 150-250),
joined by cords; the head shifts ~25 px (the flow follows it: linked neurons' residual 0.1-0.3 px) but the second
cluster moves and deforms on its own: of its neurons 5 are linked, 79 / 75 unlinked on either side, with no
counterpart within 25 px of the carried places and no common translation (best of +-50 px: 5 matches). Neither
carry nor gap links can recover it; re-ID (segment_link_reid: SuperGlue + Barlow) on such a boundary is untested.

### Motion artifacts: traces vs the worm's movement, all 25 recordings (blend2, 2026-12-05)

`flow_tests/motion_corr.py`: per neuron (present >= 75%), Spearman correlation of |diff log F| (red sum) with the
speed (median over neurons of the centroid displacement per volume), and |diff log F| in the 5% fastest volumes
relative to the rest. Each method's masks give a speed of their own, so both were used:

| speed from | flow's correlation lower than tiles' | median difference | fast-volume ratio lower |
|---|---|---|---|
| tiles tracks | 25 / 25 | -0.074 (tiles 0.07-0.34, flow 0.03-0.29) | 24 / 25 |
| flow tracks | 15 / 25 | ~0 | 14 / 25 |

Tiles traces follow the tiles masks' jumps (worm13 0.21 vs flow 0.04; L24 worm6 0.22 vs 0.07); against the flow's
motion both methods respond alike. No sign of motion artifacts added by flow; the largest correlations are in
recordings where both methods show them (E40 L27 worm3 0.29-0.34, dual 4_9 worm5 / worm6, dual E40 L27 worm9 /
worm10), consistent with activity that goes with movement. Exception: dual E40 L27 worm9 with the flow speed (flow
0.28, tiles 0.19; with the tiles speed 0.17 vs 0.22).

Dual E20 L11 4_9 worm8 (fewest neurons with both methods: present >= 75% tiles 68, flow 39): 41% of the neuron-volumes
inside runs that have the neuron are left out by the twitch gate (nearest tile's single-volume match quality < 0.9 or
residual > 1.5 px); mask quality is fine (< 0.5 in 1.5%). The share of tiles with quality < 0.8 changes from 0 to
48% between consecutive volumes (not constant, as noise would be): a worm that twitches throughout (tiles: 119
dropout volumes). Working as designed; a lower bar for the twitch gate would keep more of it, at the cost of
placing masks from window shifts in volumes with local motion.
Re-ID on that boundary (`flow_tests/reid_boundary.py`, segment_link_reid's rule: both methods agree): 11 links added
to the 110 IoU links (SuperGlue alone >= 4 votes on 44 pairs of IoU-unlinked masks, Barlow >= 5 on 13), none
replaced, 8 flagged; ~4 min. A candidate: re-ID only at boundaries where IoU links few of the masks (here 59%,
elsewhere 80-95%). Unchecked by eye.

### Carrying further (eats-worm comparison) and multi-hop accuracy (2026-12-05)

eats-worm (focolab; `Threads.py` Spool.reel) keeps every track alive: a neuron not detected in a frame moves by
the mean displacement of all neurons matched in that frame (one global "flocking" vector; greedy nearest-neighbour
matching to predictions within blob_merge_dist_thresh = 6 px). The flow carry here is the local version (flow
fields every 4 px), limited to max_runs hops with a landmark gate. More hops (carry v4 dry runs, neurons covering
>= 90% from the identity sets): L21 worm5 127 / 131 / 137 with 2 / 3 / 6 hops; dual 4_9 worm5 115 / 116 (3 / 6).

But the carried place drifts like a random walk (`multihop_loo.py`: neurons segmented in runs j and j + h carried
from j through the runs between as if absent there; flow only, no gate). Median xy error / > 2 px after h hops:

| recording | 1 | 2 | 3 | 4 | z > 1 plane, 4 hops |
|---|---|---|---|---|---|
| L24 worm5 | 0.59 / 8% | 0.89 / 15% | 1.11 / 20% | 1.28 / 25% | 21% |
| L21 worm5 | 0.62 / 9% | 0.96 / 15% | 1.09 / 20% | 1.18 / 23% | 17% |
| L21 worm9 | 0.50 / 4% | 0.74 / 9% | 0.92 / 14% | 1.01 / 14% | 7% |
| dual 4_9 worm5 | 0.96 / 32% | 2.09 / 52% | 2.90 / 62% | 3.57 / 74% | 40% |

Re-anchoring on the image at each hop (the neuron's patch in its own run's reference mean matched in the target
run's, +-3 px, yx only) does not stop it in the good recordings (median 0.73-0.83 at 1 hop, similar > 2 px later)
and helps partly in dual 4_9 worm5 (4 hops 3.6 -> 2.9 px). So max_runs stays 2; carrying further needs a detector
that anchors on the image in z as well (the Barlow embedding detector being prototyped:
`flow_tests/barlow_detector/`). The tail cluster of L24 worm6 (the boundary above) is blurred in the references
(user, 2026-12-05): its neurons are not worth recovering.

### Max-projection check of the motion correction (2026-12-05)

`flow_tests/maxproj_diag.py` -> `flow_tests/maxproj/<project>.png`, `blur_summary.csv`. Per run: max projections of
the raw mean over the run (every 5th volume), the corrected mean (ref_mean.npy: every volume of the run warped into
the reference with the flow, averaged over volumes with good tile quality), and the raw mean of 20 volumes at the
run middle. Blur map: per 16 px block with signal, the neuron-scale structure (DoG sigma 1-3) of the corrected
mean relative to the middle mean (< 1: blurred; > 1 where the middle window itself moved).
- L21 worm5, worm13: corrected / middle 0.98-1.08 (median per run), raw 0.40-0.77: motion fully corrected.
- L24 worm6: head sharp in every run; the tail cluster is smeared / ghosted in the corrected mean of runs 3-5
  (p10 of the map 0.81-0.84, vs 0.95-0.98 in runs 1 and 7): the tail moves on its own and the flow does not
  follow it.
- dual 4_9 worm5: runs 0-1 0.93 (p10 0.83-0.86).
All 25 recordings (175 runs): corrected / middle median per recording 0.98-1.03 (dual E20 1.13-1.29: noisy middle
windows); 10 runs have a 10th percentile < 0.85. Worst: E40 L27 worm3 run 0 (0.57: its middle window moves, the
corrected mean is sharp: the metric fails when the middle window is not still), L21 worm10 runs 1 / 4 / 2 (0.67 /
0.74 / 0.82: the tail cluster smeared, run 4 with a folded warp artifact; head sharp), dual 4_9 worm5 run 0 (0.69),
dual E40 L27 worm10 run 4 (0.73), L24 worm6 runs 3-5 (tail). The recurring failure is a tail that moves on its
own (fast, also within a volume: stripes in the raw middle mean of L21 worm10 run 0). Idea: a per-neuron QC flag
from the local blur map of its run (neurons in blocks < ~0.8 flagged / left out), with the run's own reference
window as the sharp reference instead of the raw middle.

## 561 figures from the flow projects (blend2, all 25; 2026-12-05)

`505_laser_wavelength/paper_figure_notebooks/fig_561_comparison-{const_hp100,const}-flow/` (LASER561_SEGMENTATION=flow;
`batch_scripts/figures_flow.sh` + `figures_flow_pass2.sh`: the activity check needs pc1_drift_scores.csv first).
Same 20 + 5 recordings in the statistics, same 3 inactive (dual E40 L27 worm9 / worm10, dual E20 L11 worm8).
561 (full) vs 488, medians (Mann-Whitney p), tiles -> flow:

| metric | const_hp100 tiles | flow | const tiles | flow | 488 |
|---|---|---|---|---|---|
| fraction of power in band | 0.284 (6e-4) | 0.282 (1e-4) | 0.229 (<1e-4) | 0.225 (<1e-4) | 0.41 |
| f50 (Hz) | 0.0019 (2e-4) | 0.0040 (<1e-4) | 0.0016 | 0.0028 | 0.0082 |
| PC1 variance explained | 0.376 (0.009) | 0.444 (0.22) | 0.379 (0.005) | 0.426 (0.13) | 0.54 |
| PC1 participation ratio | 11.6 (0.04) | 13.1 (0.16) | 5.8 (0.036) | 14.7 (0.46) | 18.4 |
| fraction of neurons PC1 r2 >= 0.2 | 0.285 (0.005) | 0.340 (0.063) | 0.290 (0.004) | 0.364 (0.081) | 0.45 |
| fraction PC1+2 r2 >= 0.4 | 0.246 (<1e-4) | 0.297 (0.002) | 0.314 (0.003) | 0.371 (0.019) | 0.45 |
| neurons | 158.5 | 160.5 | | | 124 |

- The spectral result stands: 561 has less power in the band and a much lower f50 than 488 / 505 with both
  segmentations. f50 roughly doubles with flow (tiles: f50 0.0000-0.0007 in 9 of 25 recordings, power piled at the
  lowest frequencies by steps).
- The population-structure results weaken: PC1 variance explained, its participation ratio and the fraction of
  neurons on PC1 are no longer significantly lower than 488 (p 0.06-0.46); PC1+2 r2 >= 0.4 still is. 561+488 PC1
  participation ratio tiles 6.0 -> flow 19.2 (488: 18.4): with tiles PC1 was carried by a few neurons (steps).

### Shorter runs for the tails (2026-12-05, running)

The tails move more than the head and on their own (L24 worm6, L21 worm10). The flow is estimated per 5-volume window
and chained window to window from each run's middle out to +-150 volumes (runs of 300). Halving the runs
(segment_volumes 75, overlap 75: runs of 150 every 75) halves the chain and keeps every volume closer to its
reference. Config-only copies in `flow_tests/short_runs/` (L24 worm6, L21 worm10; otherwise the blend2 config),
steps 1 + 4 with snapshot blend2. To compare with blend2: max-projection blur maps (tails), neuron counts, large
steps, switch steps, crosstalk.

## Chaining the flow along a similarity tree + a direct match to the reference (2026-12-05)

The chained window flow is the dense counterpart of tracklets: consecutive windows are matched, and an error at one
step (a twitch, a blurred window) is passed on to every later window. As in the original pipeline (tracklets from
adjacent matches, cut where not confident, re-identified with the time-independent template match), two options
(`flow_chain: tree`, `flow_refine: true`; utils_reference_segmentation_flow.window_tree / refine_to_anchor):
- tree: chain along a minimum spanning tree of the windows (edge weight 1 - NCC of the downsampled flow inputs, all
  pairs), rooted at the anchor. A twitch window becomes a leaf; the windows after it attach to the most similar one.
  Same number of Farneback calls as the time chain.
- refine: every window, warped with its chained field, matched directly to the anchor window (2 pyramid levels),
  the residual composed with the chain. One more Farneback per window.

Offline (`flow_tests/flow_variants.py`, MIPs only, one run each): NCC of every warped single volume with the reference
per 64 px tile; 10th percentile over volume-tiles (fraction below 0.5):

| run | w5 time chain (current) | w5 + refine | w5 tree | w5 tree + refine | w2 + refine | w1 + refine | w1 tree + refine |
|---|---|---|---|---|---|---|---|
| L21 worm10 run 1 | 0.78 (8.8%) | 0.83 | 0.94 | 0.95 (1.5%) | 0.95 | 0.95 | 0.97 (0%) |
| L21 worm10 run 2 | 0.92 (4.4%) | 0.95 | 0.96 | 0.97 (1.4%) | 0.96 | 0.97 | 0.98 (0%) |
| L21 worm10 run 4 | 0.81 (9.5%) | 0.81 | 0.98 | 0.98 (0.8%) | 0.87 | 0.96 | 0.98 (0%) |
| L24 worm6 run 3 | 0.43 (10.4%) | 0.58 | 0.51 | 0.73 (4.0%) | 0.77 | 0.89 | 0.97 (0.9%) |
| L24 worm6 run 4 | 0.63 (8.9%) | 0.83 | 0.75 | 0.83 (3.4%) | 0.85 | 0.96 | 0.97 (0.8%) |
| L24 worm6 run 5 | 0.95 | 0.95 | 0.96 | 0.96 | 0.95 | 0.96 | 0.97 |
| worm13 run 2 (calm) | 0.97 (0%) | 0.98 | 0.97 | 0.98 | 0.98 | 0.97 | 0.98 |

Time per 300-volume run (MIP only, 4 threads): w5 9 s, w5 tree + refine 17 s, w2 42 s, w1 85 s. The corrected mean
is sharper with shorter windows where the worm moves (L24 worm6 run 4: DoG / signal +11% with w1).
- tree + refine fixes most of L21 worm10 at no real cost; calm runs are unchanged.
- L24 worm6 runs 3-4 (independent tail motion, the posture change) also need time resolution: w1 tree + refine
  0.97 vs 0.73 / 0.83. Next: windows adapted to the motion (single volumes only where a window's volumes disagree),
  rather than w1 everywhere.
- End to end (running): `flow_tests/tree_runs/` (L24 worm6, L21 worm10; blend2 config + tree + refine; snapshot
  dlc_for_wbfm_flow2_snap_tree).

## carry5 end to end (carry v4 + gap links; 2026-12-05)

Four recordings, snapshot dlc_for_wbfm_flow2_snap_carry5 (segment_carry_runs 2), vs blend2 (versions/blend2, carry5):

| recording | >= 75% blend2 -> carry5 | >= 90% | same neurons: big steps | near / far xtalk change |
|---|---|---|---|---|
| L21 worm5 | 142 -> 159 | 125 -> 135 | 2.28 -> 2.29 | 0 / 0 |
| worm13 | 157 -> 179 | 145 -> 162 | 1.20 -> 1.19 | 0 / 0 |
| L21 worm10 | 137 -> 142 | 123 -> 132 | 2.44 -> 2.44 | 0 / 0 |
| L24 worm5 | 164 -> 175 | 124 -> 135 | 2.54 -> 2.59 | 0 / 0 |

Switch steps unchanged (L21 worm10's p90 0.057 was 0.054 in blend2: activity). The neurons gained at 75%
(`flow_tests/carry_gain.py`, carry_gain.csv) have about twice the big steps of the others (worm5 3.2 vs 2.2%, worm13
4.3 vs 1.1%, L24 worm5 4.2 vs 2.5%; L21 worm10 2.0 vs 2.4%), mostly in the carried volumes (worm13 4.5% there vs
1.7% in their own runs), with no more crosstalk (near 0.016 / 0.046 / 0.119 / 0.068 vs 0.009 / 0.055 / 0.113 /
0.103 for the others). A carried mask is the shape of another run at the flow's place, not an object of its own run:
the StarDist rescue (segment_carry_rescue_prob) is meant for that. The four projects are put back to blend2
(`flow_tests/restore_blend2.sh`; the 561 figures were made from blend2).

## Max-projection check in the pipeline (2026-12-05)

Step 1 (flow model) now writes the motion-correction check itself
(reference_segmentation_diagnostics.maxproj_check / save_maxproj_diagnostic):
- per run, `maxproj.npz`: max projections of the corrected mean (= ref_mean), of the uncorrected mean of the run and of
  the uncorrected mean of the 20 volumes around the run middle (both summed in the reference pass: no extra reading),
  and the blur map (DoG structure per 16 px block, corrected / middle; ~1 corrected, < 1 blurred);
- at the end of step 1, `reference_segmentation/diagnostics/maxproj.png` (a row per run: uncorrected, corrected,
  middle, blur map) and `maxproj_summary.csv` (median / 10th percentile per run); the log gives the worst run.
Projects from before this: `flow_tests/maxproj_diag.py` (reads the volumes again).

### End to end: 150-volume runs vs tree + refine (300-volume runs), L21 worm10 and L24 worm6

`flow_tests/compare_variants.py` (variants_compare.csv; matched = same neuron by position < 2 px, both present >= 50%)
and `maxproj_diag2.py` (blur_variants.csv; 10th percentile of the blur map per run). Baseline: versions/blend2.

| | L21 worm10 blend2 | 150-vol runs | tree + refine | L24 worm6 blend2 | 150-vol runs | tree + refine |
|---|---|---|---|---|---|---|
| runs | 6 | 12 | 6 | 8 | 17 | 8 |
| blur p10, worst runs | 0.67, 0.74, 0.82 | 0.82, 0.85, 0.89 | 0.92, 0.94, 0.96 | 0.81, 0.82, 0.84 | 0.79*, 0.85, 0.92 | 0.81, 0.84, 0.91 |
| neurons >= 75% / 90% | 137 / 123 | 131 / 117 | 156 / 122 | 96 / 94 | 98 / 95 | 112 / 103 |
| big steps (all, %) | 2.43 | 2.15 | 2.46 | 2.59 | 2.39 | 3.40 |
| big steps, matched (base -> variant) | | 2.27 -> 1.96 | 2.32 -> 2.26 | | 2.31 -> 2.26 | 2.47 -> 2.52 |
| near xtalk, matched pairs (base -> variant) | | 0.106 -> 0.133 | 0.100 -> 0.107 | | 0.137 -> 0.202 | 0.092 -> 0.057 |
| switch / control step p90 | 0.034 / 0.019 | 0.020 / 0.023 | 0.033 / 0.019 | 0.022 / 0.020 | 0.024 / 0.024 | 0.025 / 0.023 |

(* the middle volumes of that run move: blur ratio median 1.21, unreliable.)
- 150-volume runs remove most tail blur but raise near crosstalk on the same pairs (+0.03, +0.07): each reference
  averages half the volumes, so the masks are less precise. Not adopted.
- tree + refine: L21 worm10's tail fixed with 300-volume runs, +19 neurons at 75%, crosstalk unchanged. L24 worm6's
  tail (runs 3-4) still blurred, as the offline test predicted (needs time resolution: adaptive, running).

### End to end: adaptive time resolution (flow_adaptive_step 2.0, tree + refine, 300-volume runs)

Snapshot dlc_for_wbfm_flow2_snap_adaptive, `flow_tests/adapt_runs/`. 23-41 of 60 blocks split per run (L24 worm6),
7-41 (L21 worm10). Step 1 took 56 / 83 min (two in parallel; tree + refine 35 / 49 min).
Built-in max-projection check (diagnostics/maxproj_summary.csv), 10th percentile per run:
L21 worm10 0.94-0.97 (blend2 0.67-0.96), L24 worm6 0.95-0.98 (blend2 0.81-0.98; run 0 median 1.37: moving middle).

| | L21 worm10 blend2 | adaptive | L24 worm6 blend2 | adaptive |
|---|---|---|---|---|
| neurons >= 75% / 90% | 137 / 123 | 159 / 149 | 96 / 94 | 142 / 134 |
| matched: big steps | 2.35 | 2.29 | 2.38 | 2.54 |
| matched pairs: near / far xtalk | 0.101 / 0.070 | 0.100 / 0.053 | 0.095 / 0.078 | 0.054 / 0.067 |
| big steps, all neurons >= 50% | 2.43 | 3.07 | 2.59 | 3.52 |

The higher overall step rate (`new_neuron_steps.py`, `sync_check.py`): the new neurons step more (6.7% / 5.0% vs 2.3% /
2.8%); in L21 worm10 they are the tail (30 of 32 in the last x quintile, where blend2 had 5 neurons, also stepping
4.6%). Steps shared by > 10% of neurons in one volume: L24 worm6 54 volumes (blend2 9), in motion bouts (speed
0.59 vs 0.04 px / volume), mostly downward, where blend2 had gated 39% of the neurons. On the same neuron-volumes
(both measured) the step rates are equal: motion-bout volumes 8.1% blend2 vs 7.7% adaptive (L21 worm10 11.9 vs 12.1%),
elsewhere 2.25 vs 2.17% (1.70 vs 1.62%). The extra steps are in neuron-volumes blend2 left out (11.6% / 17.0%):
adaptive registers the motion bouts well enough to pass the gate, and those volumes have intensity changes with
either method (activity during movement, or blur within a volume). Not an artifact of the motion model; whether to
keep motion bouts is a trace-level choice (a speed flag).

## As sharp as one volume? (2026-12-05)

Model recap: xy = dense Farneback flow per pixel (window 9 px), on the max projections of 6 overlapping slabs of ~7
of the 24 planes, interpolated per plane (+ a whole-field jump offset per volume); z = one rigid shift per 128 px tile
(stride 64) and window, interpolated between tile centres; tiles also give the quality gate.

Measure (`flow_tests/sharp_single.py`; in step 1: reference_segmentation_diagnostics.single_volume_sharpness): per
16 px block over all planes, std of the per-plane DoG (sigma 1 - 3) with the noise part removed (noise model var =
a + b * intensity, from consecutive-volume differences), over the signal above background; reference / median of the
anchor volume +- 2 (reference frame). Floor = held-out single volumes against the same median. The old blur map
(vs the 20 middle volumes) was too lenient: that mean itself is blurred (10th percentile 0.43 - 0.98 vs one volume).

| L24 worm6 run 4 (adaptive) | median | p10 |
|---|---|---|
| floor (single vs single) | 0.998 | 0.956 |
| pipeline reference (linear z) | 0.963 | 0.886 |
| rebuilt from saved fields (every 4th px, upsampled: -2%) with tile z, linear | 0.942 | 0.873 |
| rebuilt, no z correction | 0.975 | 0.886 |
| rebuilt, z to the nearest plane | 0.964 | 0.889 |
| rebuilt, nearest plane, calm tile-volumes only (speed <= 0.5 px) | 0.968 | 0.896 |
| rebuilt, MIP flow for every plane (no slabs) | 0.945 | 0.866 |

L21 worm10 runs 1-5 (pipeline, linear z): median 0.965 - 0.980, p10 0.918 - 0.952; floor p10 0.963 - 0.975.
- xy is not the limit: residual shift of the warped single volumes vs the reference per 32 px block <= 0.1 px for
  90% (flow_variants.py resid_*), unchanged by a smaller Farneback window (5) in the refine or a per-volume refine.
- z is: linear z interpolation mixes planes (most shifts are 0.1 - 0.5 planes) and costs 2 - 3%; nearest-plane
  removes that (new option flow_z_interp: nearest). Blocks with a larger estimated z motion (0.3 - 0.6 planes) are
  less sharp also without correction (0.958) and whole-plane shifts do not fix them (-0.02): real sub-plane z motion
  the tile z model does not capture. Next: a finer z model (smaller tiles / per mask, sub-plane).
- Motion within a volume (sequential planes) is a minor part: excluding the fastest 2% of tile-volumes +0.007.
- Finer z model, offline (`flow_tests/z_fine.py`: per 32 px block, stride 16, per volume, sub-plane z from the block's
  plane profiles vs the no-z reference, smoothed +-2 volumes and 3x3 blocks): median |dz| 0.2, p90 0.4 planes; the
  rebuilt reference 0.962 / 0.878 (linear), 0.976 / 0.892 (nearest) vs no z 0.975 / 0.886: no gain. z estimation is
  not what keeps the worst blocks at ~0.89.
- The worst blocks themselves (`worst_blocks.py`, sharp_single/worst_*.png: reference, anchor and volumes early /
  late in the run warped into the reference, MIP and xz): aligned in xy and z over the run; what differs is content
  (a bright curved process passing through at t = 615 and gone later; sparse dim neurons changing intensity). The
  measure counts changing content as blur, so ~0.89 at p10 is partly not motion.
- End to end with flow_z_interp nearest (adaptive): `flow_tests/adaptz_runs/` (L24 worm6, L21 worm10), running.

## Shear between slabs: residual slab fields (2026-12-05)

The xy field is per slab (6 overlapping slabs of ~7 planes, each with its own chained flow; planes interpolated
between slab centres), with nothing tying the slabs together. Adjacent slab fields at signal pixels: median 0.15 -
0.44 px, but in L24 worm6 run 4 (adaptive) 79 of 300 volumes have a slab pair > 1 px apart (17 > 3 px; p99 over
pixels 30 - 45 px), all passing the quality gate (L21 worm10 run 1, worm13 run 2: none). Real depth-dependent motion
or error? (`flow_tests/slab_check.py`: in those volumes, each slab MIP warped with a field, NCC of the DoG with the
reference slab MIP, per 32 px block where the fields differ > 1 px; 40 volumes, 10717 blocks):

| field | NCC median | p10 |
|---|---|---|
| the slab's own chain | 0.797 | 0.091 |
| the neighbouring slab's | 0.727 | 0.067 |
| the common MIP field | 0.837 | 0.119 |
| MIP field + residual of the slab vs the reference slab (2 levels) | 0.891 | 0.140 |

(The reference was built with the slab fields, which favours them; the MIP field still wins.) The slab differences
are mostly error: shear. New option flow_slab_mode: residual (residual_slab_flows): every slab = the common field +
a small residual of its own against the anchor's slab mean; one 2-level match per slab and node instead of 6 chains.
End to end (adaptive + nearest z + residual slabs): `flow_tests/adaptzr_runs/` (queued after adaptz_runs).
- End to end, nearest-plane z (adaptive + flow_z_interp nearest, `flow_tests/adaptz_runs/`) vs adaptive: no gain;
  matched near crosstalk 0.100 -> 0.110 (L21 worm10), 0.054 -> 0.063 (L24 worm6), steps alike. Linear stays.

## Adaptive on more recordings: two diagnostics fixed, the twitch gate was off (2026-12-05)

`flow_tests/run_adapt_more.sh` (adaptive, snapshot before the fixes below):

- dual worm10: step-1 blur p10 0.73 in run 4 (600-900; single-volume sharpness 0.63 vs a floor of 0.88). The
  recording's known artifact (ARTIFACTS.md: 25 px y jump and x1.55 brightness step at volume 747, usable 0-742): the
  flow corrects the jump (warped volumes before / after agree with the reference), but the reference is in the frame
  without the jump offsets and the diagnostics compared it with unshifted volumes around the anchor (749, after the
  jump). Fixed: the middle volumes and the single volumes are moved by their jump offsets
  (shift_volume_xy; single_volume_sharpness(offsets=...)), and blocks within the shift + one block of the image edge
  are left out (the frame edge moves with the jump). Run 4: p10 0.63 -> 0.78 (floor 0.89); the rest of the gap is in
  the ventral cord and the brightness step at 747. All traces step +13% at 747 in both blend2 and adaptive (90% of
  neurons): the artifact, not the segmentation. Matched near crosstalk 0.203 -> 0.256 is 14 pairs (range 600-750
  0.61 / 0.72 in both, the step).
- dual 4_9 worm5 (tail beside the head, moving 20-110 px; ARTIFACTS.md): n75 102 -> 177, n90 55 -> 164; corrected
  means sharp in every run including the tail (uncorrected: a smear). Near crosstalk (red) up: all neurons -0.01 ->
  0.15, in still volumes near 0.128 vs far 0.062 (blend2 0.050 / 0.043). The top pairs (r 0.94 - 0.98) share dips
  in the motion bouts (70-100, 330-420, 550-600) that blend2 had as NaN. The dips are real: at the placed mask the
  signal falls by ~half and the best 5x5x3 box within 4 px / 1 plane recovers little (082: 9.7 -> 13.5 vs 22 calm),
  i.e. smear within the volume or z motion, not misplacement. Red-channel crosstalk counts retained motion volumes
  as crosstalk; the ratio should take out most of a shared dimming.
- Bug: with per-volume fields (adaptive) the per-volume tile quality was exactly 1 everywhere (each volume was
  compared with its own "window mean"), so twitch flags never fired. Fixed (flow_volume_quality: the mean of the 5
  volumes around it, each with its own field). On dual 4_9 worm5 run 2 the fixed quality is 0.999 at the dip volumes
  too (the baseline window model: 0.997 at 404-431; it flags 395-401 where its window field lags the motion): with
  per-volume fields neighbouring volumes do line up, and the gate flags failed fields, not real dimming.
- Single-volume sharpness on the CMOS recordings (dual worm10, dual 4_9 worm5): median ratios 1.1 - 1.27 in most runs
  (the reference "sharper than one volume"), which the measure should not give. Not the noise estimate (per block the
  median over the volume pairs instead of pooling: 1.245 -> 1.19), not smeared baseline volumes (the calmest 5-volume
  stretch of the run, warped into the reference frame with its fields, `flow_tests/sharp_calm.py`: the same or
  higher). Open; a lead: the reference shows a striped texture in the background (worst-block crops) that single
  volumes do not. On those recordings read the ratio only against its floor and with the images. EMCCD recordings:
  medians 0.96 - 1.0, p10 0.03 - 0.07 below the floor (unchanged by the fixes).

## Independent placement check: StarDist on single volumes (2026-12-05)

Prompted by a review of the evidence (crosstalk differences between variants were within noise: 6 - 60 matched near
pairs per recording; the twitch gate does not fire with per-volume flow fields; green == red in these single-channel
projects, so no ratio check). `flow_tests/placement_check.py`: model-free motion per volume (1 - NCC of the DoG MIPs
of consecutive raw volumes), StarDist (students_and_lukas_3d_zarr, default thresholds) on the 15 fastest volumes
(>= 5 apart) and 15 random below-median volumes of each of the 8 representative recordings; per variant the placed
masks (traces x / y / z) with a detection within 3 px and 1.5 planes, the median xy distance to the nearest detection,
and the detections (prob >= 0.6) covered by a placed mask (`placement/scores.csv`, `placement_score_all.sh`).

| | adaptive / cand1 | blend2 | tiles |
|---|---|---|---|
| placed on a detection, calm | 0.78 - 0.89 | 0.64 - 0.88 | 0.60 - 0.80 |
| placed on a detection, fastest | 0.79 - 0.88 | 0.51 - 0.88 | 0.60 - 0.80 |
| masks placed in the fastest volumes | 176 - 221 | 73 - 180 | 49 - 177 |
| detections covered, fastest | 0.92 - 0.94 | 0.39 - 0.96 | 0.33 - 0.75 |
| median distance to the detection (px) | 1.03 - 1.38 | 1.03 - 1.77 | 1.18 - 2.05 |

Adaptive places as accurately in the fastest volumes as in calm ones and keeps nearly all masks there (dual 4_9
worm5, fastest: 0.79 / 220 masks vs blend2 0.51 / 73, tiles 0.65 / 49); tiles are 0.3 - 0.7 px further off
throughout. This is the first check of the motion models against data they did not produce. Caveats: 15 + 15 volumes
per recording; StarDist on single volumes misses / merges (no variant above ~0.89); the "dips" of red traces in motion
volumes (previous section) are therefore not misplacement.

## Second review (2026-12-05): further issues

- Fixed: with adaptive, the z model ran on 1-volume windows (template = mean of 2 single volumes, jump penalty tuned
  for 5-volume windows): z steps > 0.5 plane between consecutive volumes 10 - 25x more frequent (L24 worm6 0 -> 0.21
  per tile per 100 volumes). The z model now always uses windows of `segment` window (5) volumes.
- Open for the paper (user's decision): the 488/505 projects use per-volume StarDist + tracking, two channels, dR/R;
  the 561 set reference propagation, one channel, dF/F; `rebuttal_trace_opt` interpolates NaNs (spectra depend on
  how much a method gates). Decided: the 488/505 recordings are rerun with the final pipeline.
- Neuron selection depends on activity (220 brightest objects per run's reference; episodic neurons fragment and fail
  the presence filter): consider a fixed neuron set from a pooled reference.
- Parameters are in volumes, not seconds (runs 144 s vs 72 s between 1.04 and 2.08 volumes/s recordings); the
  150-volume run period lies inside the paper's band (no segmentation-made peak found, to be checked properly).
- Planned: overlap consistency (two runs measure the same neuron in each 150-volume overlap; their per-volume
  difference cancels activity) vs model-free speed; crossfade toggling where one run is gated; a model-free smear gate.
- Smear gate, first look (superseded below: the 31-volume running median follows bout-long dimming, so it misses it): dips > 15% below the 31-volume running
  median are 66 of 162,786 neuron-volumes (0.04%). A tile-wide sharpness index (DoG std / mean, 128 px around the
  neuron) catches 0 of the 15 dips of neuron 082; model-free global speed > 0.03 catches 9 / 15 but flags 33% of the
  volumes; local mask speed > 2 px / volume catches 53% of all dips and flags 11% of the neuron-volumes. The red-trace
  crosstalk increase there came from a handful of shared events, not a systematic effect.

## Overlap consistency: two motion models on the same voxels (2026-12-05)

`flow_tests/overlap_consistency.py`: in every 150-volume overlap two independently anchored runs measure the same
neuron (shared mask shape, each run's own placement); d = log(red_A / red_B) per volume cancels activity; after the
per-neuron median the rest is motion / mask artifact. Median over neurons per volume, stratified by the model-free
speed (calm: below median; fast: top 5%); toggles = volumes where only one run has the neuron while both have it at
t - 1 and t + 1 (the crossfade flips between the average and one run). 8 recordings:

| | adaptive / cand1 | blend2 |
|---|---|---|
| median |d|, calm | 0.09 - 0.44% | 0.11 - 0.47% |
| median |d|, fastest 5% | 0.11 - 0.69% | 0.10 - 0.80% |
| correlation with speed | 0.10 - 0.26 | -0.05 - 0.14 |
| toggles per 1000 neuron-volumes | 0.01 - 0.75 | 0.02 - 2.85 |

Two independent placements agree to 0.1 - 0.7% per volume, far below activity events; adaptive's disagreement grows
slightly with speed (L21 worm10 0.22 -> 0.38%; blend2 drops many neurons in fast volumes, so it is scored on easier
ones), still < 1%. Crossfade toggling is rare. Errors common to both runs are invisible here (the placement check
covers them).

## Third review (2026-12-05): readiness for all recordings

- Dimming against a calm baseline (`flow_tests/dips_calm.py`: per neuron F / median over calm volumes within +-150;
  calm = model-free speed below median, fast = top 10%): neuron-volumes < 0.85 of baseline, calm -> fast: adaptive
  L21 worm10 0.19 -> 0.82%, L24 worm6 0.84 -> 2.63% (< 0.7: 1.30%), dual 4_9 worm5 0.27 -> 0.43%, others <= 0.6 ->
  <= 0.9%; blend2 (fewer neurons present in fast volumes: 0.35 - 0.93) similar, but L24 worm5 0.25 -> 9.22%. Motion
  volumes dim 1.5 - 4x more often; at most 2.6% of neuron-volumes with adaptive. A gate on the fastest volumes stays an
  option for the analyses, not the segmentation.
- Placement check v2 (`placement_check2.py`, `placement/scores2.csv`): 1:1 matching (Hungarian, <= 3 px, <= 1.5
  planes; detections prob >= 0.6), precision / recall, distances of matched pairs; a floor (StarDist on t vs t+1, calm
  volumes) and a null (the same variant's placements of volume t+20). 8 recordings:

  | | flow (adaptive / cand1) | blend2 | tiles | null (t+20) | floor |
  |---|---|---|---|---|---|
  | precision, fastest | 0.79 - 0.89 | 0.65 - 0.88 | 0.60 - 0.80 | 0.16 - 0.74 | - |
  | precision, calm | 0.78 - 0.89 | 0.67 - 0.88 | 0.60 - 0.80 | 0.26 - 0.86 | 0.95 - 0.97 |
  | recall, fastest | 0.92 - 0.96 | 0.38 - 0.96 | 0.34 - 0.75 | | |
  | matched pairs > 2 px | 4 - 14% | 4 - 17% | 11 - 26% | 17 - 49% | 1 - 4% |

  In fast volumes the flow is far above chance (dual 4_9 worm5 adaptive 0.79 vs null 0.16) and as precise as in calm
  volumes; in calm stretches the null is high (little motion in 20 volumes). No variant reaches the floor (~10% of
  placed masks have no detection 1:1, plausibly dim neurons a single-volume StarDist misses); matched masks are ~1 px
  from StarDist's (integer) centres, partly the centre definition. A uniform sub-pixel offset can not be excluded.
- Cached segment runs: now reused only with the same video, range and parameters (run_params.json, with the code
  version; segments.py check_cached_run); before, any existing tracks.h5 was reused silently.
- motion.npz saves z_window and z_window_starts (the z model's windows differ from the per-volume xy windows).
- Batch needs: fresh copies, retry on I/O errors (CIFS EIO seen in a worker before), a summary CSV and a contact sheet
  of the maxproj figures (worst run first). At risk: dual E20 L11 worm8 (twitches throughout; blend2 gated 41%; one of
  the three recordings flagged inactive), worm3 run 0 (48 px jump at 31 - 36), dual worm10 run 4 (brightness step at
  747), L24 worm5 (11 px move at 960 - 966), dual 4_9 worm5 / worm6 (tail).
- 488/505 rerun: config-only copies (projects in another user's folder), 240 objects, 2.08 volumes/s, two-channel
  blending untested end to end, start_volume != 0 disables blending (traces.py).

## Next, after the full results without extra preprocessing (user, 2026-12-05)

1. Seeded demixing: per volume in the reference frame, non-negative least squares of fixed footprints (the reference
   image inside each mask) + a local background; tests whether demixing removes near-pair crosstalk; cheap.
2. Seeded CNMF (CaImAn, 3D) on one or two registered runs, footprints initialised from our masks; compare with the
   summed traces (placement, overlap consistency, near / far crosstalk). Open: z is still coarse (residual z motion
   would read as activity in red-only 561 data), no global frame across runs (per run + our identities, or run
   references registered to one), interpolation correlates noise, ~15 - 30 GB float32 registered movie per recording.
3. Denoising of the volumes (user: "maybe a job for tomorrow"), evaluated the same way.

## One reference for the whole recording, with the current flow (2026-12-06)

Question (user): with tree + refine + adaptive flow, does one middle-anchored reference per recording work (one
neuron set, no linking or blending)? `flow_tests/single2_runs/` (cand2 flow settings, no segment_volumes), 8
recordings. Placement per detection volume by distance from the middle volume (`placement_by_anchor.py`, 1:1
matching as placement v2; 30 volumes per recording):

| zone | precision cand2 / single | recall cand2 / single | matched > 2 px cand2 / single |
|---|---|---|---|
| near (inner third) | 0.839 / 0.871 | 0.956 / 0.927 | 8.2% / 3.3% |
| mid | 0.836 / 0.840 | 0.944 / 0.876 | 6.9% / 5.3% |
| far (outer third) | 0.857 / 0.791 | 0.918 / 0.804 | 7.8% / 8.9% |

- The single reference is better near its anchor and degrades with distance (recall 0.80 at the ends, every
  recording); traces: big steps 2.8 - 8.9 vs 0.5 - 3.3 (cand2), near crosstalk 0.16 - 0.35. More neurons span the
  whole recording (n90 146 - 211 vs 119 - 187), but partly on the wrong place late. Runs stay.
- cand2's > 2 px fraction is 7 - 8% at any distance from its own run anchors (0 - 15 volumes: 8.4%), so it is not drift
  within a run but systematic, while the single reference has 3% near its anchor: suspect the shared mask shapes
  across runs (one shape per global neuron) or the linking. Lead for later.
- cand2 by eye (contact sheet, at-risk runs at full resolution): dual 4_9 worm5 run 4 (single p10 0.62 vs floor 0.90)
  is as crisp as its middle volumes in the head ganglion; worm3 run 0 (48 px jump) and dual worm10 run 4 (brightness
  step) too. The low single-volume scores in dense ganglia are the metric, not visible blur.
- cand2 is the batch candidate for all 25 recordings (`flow_tests/final1/`, `run_final_batch.sh`).

## Batch final1: cand2 on all 25 561 recordings (2026-12-06)

`flow_tests/final1/` (snapshot of 3c263da0, `run_final_batch.sh`, 6 at a time): 25 / 25 steps 1 and 4 exit 0 on the
first attempt, no I/O errors; 1 - 4 h per recording (dual E20 L11 worm8: 4.1 h, 40 of 60 windows split by the adaptive
flow). `summary.csv`, `compare.csv`, `contact_sheet.pdf` (worst run first).

- vs blend2 (medians over 25): n_ids 230 vs 231, n90 147 vs 145, big steps 1.51 vs 1.49; on matched neurons (median
  157) big steps 1.30 vs 1.36, near crosstalk 0.081 vs 0.093, far 0.048 vs 0.054. Mixed per recording: near crosstalk
  higher in worm3 (0.110 vs 0.055), dual 4_9 worm6 (0.135 vs 0.066), dual worm10 (0.346 vs 0.250); lower in dual E20
  worm9, L24 worm6, L27 worm2 / worm4. Recordings where blend2 lost neurons gain the most (n90: dual 4_9 worm5 55 ->
  165, dual worm9 79 -> 113, L24 worm6 94 -> 129). dual E20 L11 worm8 (twitches) stays poor: n90 40.
- Contact sheet worst runs: dual E40 L27 worm9 run 4 (single p10 0.61 vs floor 0.93): the uncorrected mean is
  smeared by a slide, the corrected mean as crisp as the middle volumes; again the metric in dense ganglia.

## Trace jumps: rounding of the mask shifts and per-volume voxel flicker; step 4 from the saved shifts (2026-12-06)

Diagnosis (`flow_tests/jumps/`, final1 red traces, where steps are artifacts): masks move by the ROUNDED per-mask
shift, so a mask whose shift hovers at x.5 jumps by a pixel back and forth; a 1-px move changes the sum by a median 2%
(p90 5 - 6%). Sub-pixel sums of the same masks (frac_test.py) halve the steps > 5% of 12 EMCCD runs (median -51%); a
blur control (+0.5 px, random or lagged fraction) does not. On CMOS (offset ~70% of the summed intensity in dual 4_9
worm5) voxels flickering in and out of a mask with its neighbours' rounding (per-volume overlap check) make about half
the steps. The rest: fast-motion misplacement and real brightness changes of a few neurons.

Step 4 (blend_segment_traces; traces config `reference_traces`, default now placement 'subpixel', voxels 'fixed'):
every volume a run covers is measured from its saved continuous shifts and propagated shapes (RunPlacement), the mask
voxels sampled at the continuous place (linear in y, x; z rounded), all of a mask's voxels in every volume; the gate
is the pipeline's. Validation (`jumps/step4_variants.py`, final1 traces as skeleton, read-only), big_steps (compare_variants):

| recording | old | sub-pixel, per-volume voxels | rounded, fixed voxels | sub-pixel, fixed | blur control (rounded, fixed, sigma 0.41) |
|---|---|---|---|---|---|
| L21 worm10 | 3.25 | 2.02 | 3.12 | 1.87 | 3.10 |
| L21 worm1 | 2.84 | 1.92 | 2.54 | 1.44 | 2.53 |
| L24 worm6 | 3.35 | 2.06 | 3.12 | 1.79 | 3.10 |
| L21 worm12 | 2.04 | 1.54 | 2.03 | 1.47 | 2.02 |
| dual 4_9 worm5 (CMOS) | 1.56 | 1.54 | 0.87 | 0.82 | 0.87 |

The rounded / per-volume mode recomputed from the shifts equals the step-4 traces in all 5 recordings, after one fix
(review, 2026-12-06): the 3-px distance gate of a boundary now takes its median over the crossfade (both weights > 0)
in both modes; measured from the shifts the runs also share volumes where one has weight 0, and worm10 neuron_192 sat
at 2.83 px over 750 - 899 but > 3 px over the crossfade 751 - 843 (worm10 recomputed: 164395 neuron-volumes, 0
differ; `jumps/step4_worm10_regate.log`; the variants in the table used the old gate, worm10 5 instead of 9 gated
neuron x boundaries: negligible). Presence is not exactly as before: the last volume (936 in final1), where the old
step 4 left every neuron absent, is now measured. n90 unchanged; voxel-count changes > 2% per
neuron-volume 0.1 - 2.3% -> 0.01 - 0.03%. Near-pair correlation rises with sub-pixel placement (e.g. worm12 xnear 0.078
-> 0.122) but the near-pair covariance in units of the old variances does not (0.079 -> 0.081; worm1 0.163 -> 0.089,
worm6 0.101 -> 0.074) while the variance drops 16 - 41%: less independent (rounding) noise, not more mixing; the blur
control does not raise it. Stricter check (review; `jumps/step4_xtalk_strict.py`, cnmf_pool style: no_common(hp(F)),
near 8 - 12 px minus far 15 - 30 px, <= 1 plane), the covariance excess in old residual-variance units, old ->
sub-pixel / fixed: worm6 0.032 -> 0.033, worm1 0.050 -> 0.032, worm12 0.025 -> 0.039, worm10 0.010 -> -0.004, dual
worm5 0.081 -> 0.012. So "less noise, not more mixing" holds in 4 of 5; worm12 has a real +0.014 (+0.006 from the
fixed voxels, +0.008 from the sub-pixel placement). Voxels sampled by two neighbouring fixed masks (their moved places
coincide): 0.06 - 0.42% of the voxels (`jumps/step4_double_sampling.py`), too few to explain it. Offset subtraction (option `offset: auto`) stays off: it is right for dF/F, but it removes
the offset that pads the denominator, so relative steps / noise grow (big_steps not comparable). With an offset all
volumes are measured from the shifts (else only the blended ones got it subtracted: steps at every overlap edge).
reference_traces options override the defaults key by key ({offset: auto} stays sub-pixel / fixed). Runs with
shared_overlap 'volume' (now saved in segments.npz; missing = 'reference') or carried masks raise NotImplementedError
when measured from the shifts (step 4 falls back to the label videos only when reference_traces is not set).
subpixel_z (off) clips a continuous z beyond the first / last plane to that plane instead of losing the mask's plane.

### All 25 final1 recordings with the new step-4 default (2026-12-06)
Sub-pixel placement + fixed voxels (`dfd6b5fc`), recomputed from the saved shifts into
flow_tests/jumps/step4_variants/<recording>/sub_fixed (final1 untouched; jumps/run_step4_all.sh), compared with
compare_variants.py (old = final1 step 4): table jumps/step4_all_summary.csv.

| camera | n | big_steps median old -> new | cut median (range) | worse | n90 changed | switch_p90 median | xnear median |
|---|---|---|---|---|---|---|---|
| EMCCD | 18 | 1.82 -> 0.70 | 43% (25 - 68%) | 0 | 0 | 0.022 -> 0.015 | 0.077 -> 0.090 |
| CMOS (dual) | 7 | 0.81 -> 0.43 | 55% (27 - 92%) | 0 | 0 | 0.011 -> 0.009 | 0.214 -> 0.179 |

Every recording improves; the same neurons are present (n90 identical in all 25). The plain near-pair correlation
rises slightly on EMCCD (less independent noise, see the covariance check above; worm12 is the one recording with a
real small rise) and falls on CMOS. Not yet done: the step-4 rerun inside the projects (these are recomputations next to
them), and the Leifer 488/505 recordings.

## CNMF on the motion-corrected movie (2026-12-06)
flow_tests/cnmf_run.py (per run: the registered movie on the dilated masks + neuropil rings, dark subtracted; three
trace sets: mask sums, 'demix' = HALS traces with fixed footprints, 'cnmf' = HALS with footprints refined within 2 px
rims and a fixed-shape neuropil background with its own time course) and flow_tests/cnmf_pool.py (pooled per
recording; neighbour excess = median correlation of near pairs 8 - 12 px minus far pairs 15 - 30 px, <= 1 plane, of
high-passed traces with the field-wide common signal removed; 90% intervals by a cluster bootstrap over global neuron
identities; method differences paired on the same draws). Both went through review rounds until one was clean (the
last real mistake: the pooled bootstrap treated runs as independent, though a neuron appears in ~5 runs). All runs of
four recordings (final1 step-4 traces, i.e. the old rounded placement):

| recording | runs / near pairs | sum excess | cnmf - sum | demix - sum |
|---|---|---|---|---|
| L24 worm6 | 8 / 321 | 0.108 [0.064, 0.153] | -0.010 [-0.035, 0.024] | -0.022 [-0.045, 0.007] |
| dual 4_9 worm5 | 6 / 141 | 0.102 [0.044, 0.184] | -0.019 [-0.067, 0.032] | -0.013 [-0.058, 0.037] |
| worm3 | 6 / 242 | 0.038 [0.010, 0.108] | +0.036 [-0.014, 0.069] | +0.007 [-0.030, 0.039] |
| worm12 | 6 / 249 | 0.038 [-0.002, 0.069] | +0.003 [-0.024, 0.037] | -0.011 [-0.033, 0.019] |

The sums carry neighbour crosstalk in the busy recordings, but neither demixing nor CNMF reduces it (all differences
within +-0.04, every interval includes 0): it is not optical spill-over between masks. Consistent with shared placement
error (neighbours moved by the same local flow and flipping their rounding together); the sub-pixel step 4 cuts the
CMOS covariance excess (dual worm5 0.081 -> 0.012). CNMF is not worth adding to the pipeline for these recordings.
dNMF (deformable NMF, Nejatbakhsh et al. 2020) was not tried: its code is not available.

## GPU (2026-12-06)
One TITAN V (12 GB). torch 2.1 (cu121) in the wbfm env sees it; TensorFlow does not without LD_LIBRARY_PATH, and
1-segment_video.py hides the GPU on purpose (CUDA_VISIBLE_DEVICES=-1); OpenCV has no CUDA.
- CNMF: HALS + the initial least squares in torch (cnmf_run.py hals_gpu / init_traces; CNMF_DEVICE=cpu forces numpy),
  ~30x faster, outputs equal to the CPU run to ~1e-6 (worm3 run 3). The real bottleneck was elsewhere: per-neuron
  full-volume dilations in the setup (> 10 min per run); now in bounding boxes, identical voxel sets, runs 18 -> ~2 min.
- Pipeline step 1: motion ~60% of a run, reference build ~20%, StarDist ~3%. Reading the volumes from the CIFS share
  dominates under parallel load (each volume read 6 - 8 times per recording). Cheaper than any GPU work, and without
  changing results: read each volume once per run (or stage the video in RAM), run the refine / slab Farneback calls
  in the workers, speed up expand_node_flows (52 s per run). A GPU warp (grid_sample) is ~10x per volume but saves
  < 30 s per run and changes results slightly (cv2.remap uses 1/32 px sample positions); Farneback on the GPU would
  need an OpenCV CUDA build and full revalidation. Not done yet.

## Leifer 488/505 recordings with the final pipeline (2026-12-06)
Batch leifer_final1 (cand2, snapshot snap_final1; config-only copies of ItamarLev's 15 agar-immobilized projects, his
data read only): all 15 exit 0, no I/O errors. Step 4 with the new default (sub-pixel + fixed voxels) recomputed next to
the copies (jumps/run_step4_leifer.sh); three-way comparison per recording with compare_variants.py (now accepts a
baseline without reference segments): orig = the original per-volume StarDist + tracking project, final1 = the batch's
step 4 (rounded), sub_fixed. Table: flow_tests/jumps/step4_leifer_summary.csv. Medians over the 15:

| | orig | final1 | sub_fixed |
|---|---|---|---|
| n90 | 129 | 142 | 142 |
| big_steps % | 6.94 | 1.32 | 0.27 |
| big_steps %, matched neurons (n 128) | 6.34 | | 0.21 |
| xnear / xfar, matched pairs | -0.076 / 0.019 | | 0.224 / 0.183 |

- 488 worm6 fails: the worm moves fast in runs 0, 2, 4 (even the middle volumes are smeared; the max-projection check
  cannot compute the single-volume comparison there), n90 44 vs 82 in the original, big_steps 23%. 505 worm3 keeps fewer
  neurons than the original (n90 96 vs 125). The other 13 keep as many or more.
- Correlations: in our traces near and far pairs correlate about equally (0.22 / 0.18): a shared signal across the
  field, not neighbour crosstalk; in the original traces it is buried under the per-volume noise, and near pairs there
  are anti-correlated (-0.08: neighbours competing for boundary pixels in per-volume segmentation). What the shared
  signal is (laser / bleaching dynamics, motion, or a response to the 488/505 light) matters for the 561 vs 488/505
  comparison and is not yet examined.

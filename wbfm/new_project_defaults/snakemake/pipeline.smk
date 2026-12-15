import logging
import os
import shutil

from ruamel.yaml import YAML
from wbfm.utils.segmentation.util.utils_paths import (
    owns_segmentation_outputs, owns_trace_outputs, segmentation_output_paths, trace_output_paths)
from wbfm.utils.external.custom_errors import NoBehaviorDataError, RawDataFormatError
from wbfm.utils.projects.finished_project_data import ProjectData
import snakemake

from wbfm.utils.tracklets.utils_identity_tracklets import reference_tracking_outputs

from wbfm.utils.general.utils_hardcoded import load_hardcoded_neural_network_paths


configfile: "snakemake_config.yaml"

# Determine the project folder (the parent of the folder containing the Snakefile)
# NOTE: this is an undocumented feature, and may not work for other versions (this is 7.32)
project_dir = os.path.dirname(snakemake.workflow.workflow.basedir)
logging.info("Detected project folder: %s", project_dir)
project_cfg_fname = os.path.join(project_dir,"project_config.yaml")

if not snakemake.__version__.startswith("7.32"):
    logging.warning(f"Note: this pipeline is only tested on snakemake version 7.32.X, but found {snakemake.__version__}")

# Load the folders needed for the behavioral part of the pipeline
project_data = ProjectData.load_final_project_data(project_cfg_fname, allow_hybrid_loading=True)
project_config = project_data.project_config
output_visualization_directory = project_config.get_visualization_config().absolute_subfolder

try:
    raw_data_dir, raw_data_subfolder, output_behavior_dir, background_img, background_video, behavior_btf = \
        project_config.get_folders_for_behavior_pipeline()
except (NoBehaviorDataError, RawDataFormatError, FileNotFoundError) as e:
    # Note: these strings can't be empty, otherwise snakemake can have weird issues
    logging.warning(f"Raw behavior data unavailable. Finished behavior outputs can still be used. {e}")
    raw_data_dir = "NOTFOUND_raw_data_dir"
    # The outputs are in the project, so they don't need the raw data: finished behavior outputs (e.g. after the raw
    # data was deleted) are kept, and a target that needs them doesn't fail just because the raw data is missing
    try:
        output_behavior_dir = project_config.get_behavior_config().absolute_subfolder or "NOTFOUND_output_behavior_dir"
    except FileNotFoundError:
        output_behavior_dir = "NOTFOUND_output_behavior_dir"
    # Its name comes from the raw background video. It is a temporary output, so it isn't needed once the behavior
    # outputs are finished
    background_img = "NOTFOUND_background_img"
    background_video = "NOTFOUND_background_video"
    behavior_btf = "NOTFOUND_behavior_btf"
    raw_data_subfolder = "NOTFOUND_raw_data_subfolder"
except ValueError as e:
    # Most likely a version mismatch: old installed wbfm returning fewer
    # values than this pipeline.smk expects, or vice versa
    raise ValueError(
        f"Version mismatch between pipeline.smk and installed wbfm when unpacking "
        f"get_folders_for_behavior_pipeline(): {e}. "
        f"If your project folder contains an old copy of pipeline.smk, refresh it from the "
        f"installed package, e.g.: "
        f"python -c \"from wbfm.utils.projects.utils_project import refresh_snakemake_folder; "
        f"refresh_snakemake_folder('{project_dir}')\" "
        f"or manually copy pipeline.smk/RUNME.sh from the new_project_defaults template. "
        f"If instead your installed wbfm is too old, update the package."
    ) from e

# Also get the raw data config file (if it exists)
try:
    raw_data_config_fname = project_config.get_raw_data_config().absolute_self_path
    if raw_data_config_fname is None:
        raise FileNotFoundError
    with open(raw_data_config_fname, 'r') as f:
        worm_config = YAML().load(f)
except FileNotFoundError:
    raw_data_config_fname = "NOTFOUND_raw_data_config_fname"
    worm_config = {}

# Only add a missing input for an invalid setting (including a blank "ventral:"). This keeps finished
# signed curvature without changing the recorded input set for projects with a valid setting.
ventral = (worm_config or {}).get('ventral')
if ventral not in ('left', 'right'):
    ventral = 'NOTFOUND'
missing_ventral = ["NOTFOUND_ventral_in_raw_data_config"] if ventral == 'NOTFOUND' else []

# A finished signed curvature that was made with the other ventral side must be re-made. If it can't be (no raw data,
# and nothing to re-make it from), its producer can't run and Snakemake would silently keep it: then the behavior
# targets fail instead, with this placeholder input (and a real run that uses it fails in onstart)
from wbfm.utils.projects.utils_project import check_signed_curvature_ventral
signed_curvature_fname = f"{output_behavior_dir}/skeleton_spline_K__equi_dist_segment_2D_smoothed_signed.csv"
signed_curvature_error = check_signed_curvature_ventral(
    project_dir, signed_curvature_fname, ventral,
    [[f"{output_behavior_dir}/skeleton_spline_K__equi_dist_segment_2D_smoothed.csv"],
     [f"{output_behavior_dir}/skeleton_spline_X_coords.csv", f"{output_behavior_dir}/skeleton_spline_Y_coords.csv"]],
    os.path.isdir(raw_data_dir))
if signed_curvature_error:
    logging.error(signed_curvature_error)
signed_curvature_check = (["NOTFOUND_raw_data_to_re_make_signed_curvature_with_current_ventral_side"]
                          if signed_curvature_error else [])

# Additionally update the paths used for the behavior pipeline (note that this needs to be loaded even if behavior is not run)
hardcoded_paths = load_hardcoded_neural_network_paths()
# Update the config with the hardcoded paths, but keep the original config if any matching keys are found
_config = hardcoded_paths["behavior_paths"]
_config.update(config)
config = _config
print(f"Loaded snakemake config file with parameters: {config}")


def _run_helper(script_name, project_path, **kwargs):
    """Runs a script with a given name that can't be imported directly (e.g. because it starts with a number)"""
    import importlib
    print("Running script: ", script_name)
    if script_name == "1-segment_video":
        # Note: done here instead of in the rule, so that the rule's code (which snakemake tracks) is unchanged
        _remove_raw_masks_folder()
        if write_reference_tracks:
            kwargs['reference_outputs'] = local_reference_outputs
    elif script_name == "4-make_final_traces":
        # Read the calling rule's allocated threads here so existing extraction code records stay valid.
        kwargs['cpu_limit'] = int(snakemake.utils.format("{threads}", stepout=2))
    _module = importlib.import_module(f"wbfm.scripts.{script_name}")
    config_updates = dict(project_path=project_path)
    config_updates.update(kwargs)
    _module.ex.run(config_updates=config_updates)


def _cleanup_helper(output_path):
    """Uses the snakemake defined temporary function to clean up intermediate files, based on a flag"""
    if config['delete_intermediate_files']:
        return temporary(output_path)
    else:
        return output_path


# Raw segmentation masks: written as a zarr folder during segmentation, which is zipped once segmentation finishes
# Older projects may only have the (finished) unzipped folder, which is also accepted as a finished segmentation
segmentation_cfg = project_config.get_segmentation_config()
segment_config = segmentation_cfg.config
raw_masks_folder, raw_masks_zip, metadata_output = segmentation_output_paths(segmentation_cfg)


def _raw_segmentation_masks():
    """Path to the finished raw segmentation masks: the zip, unless only a finished (old-style) folder exists"""
    if not os.path.exists(raw_masks_zip) and os.path.isdir(raw_masks_folder) and os.path.exists(metadata_output):
        return raw_masks_folder
    return raw_masks_zip


def _remove_raw_masks_folder():
    """Snakemake only removes the declared output (the zip) before rerunning, so also remove any leftovers"""
    if os.path.isdir(raw_masks_folder):
        logging.warning(f"Removing previous unzipped segmentation at {raw_masks_folder} before re-running segmentation. "
                        f"Note: if this was a finished segmentation from an older version of wbfm, the next snakemake "
                        f"run may re-run the steps after segmentation once more, because their input changes from "
                        f"masks.zarr to masks.zarr.zip; to avoid that, run snakemake with: "
                        f"--rerun-triggers mtime params software-env code")
        shutil.rmtree(raw_masks_folder)
    # Unfinished zip or unzip from a killed job
    if os.path.exists(raw_masks_zip + ".partial"):
        os.remove(raw_masks_zip + ".partial")
    if os.path.isdir(raw_masks_folder + ".partial"):
        shutil.rmtree(raw_masks_folder + ".partial")

# See this for branching function: https://snakemake.readthedocs.io/en/stable/snakefiles/rules.html#snakefiles-branch-function
# Note that branch was only added in version 8+ of snakemake, which requires python 3.9 for 8.0 and 3.11 for others :(

# Alternate: function to split the branches
# Note that this is needed instead of ruleorder because the output files are different
# https://stackoverflow.com/questions/40510347/can-snakemake-avoid-ambiguity-when-two-different-rule-paths-can-generate-a-given
reference_params = segment_config.get('reference_segmentation_params') or {}
reference_project = segment_config.get('segmentation_type') == 'reference_propagation'
write_reference_tracks = reference_project and reference_params.get('write_identity_tracks', True)


reference_manifest = []
if reference_project:
    from wbfm.utils.segmentation.util.utils_reference_segmentation import (
        has_reference_runs, reference_preprocessed_paths, reference_segmentation_dir)
    required_stores = reference_preprocessed_paths(project_config)
    preprocessing_ready = all(path and path.exists() for path in required_stores.values())
    refdir = reference_segmentation_dir(segmentation_cfg)
    if has_reference_runs(segment_config):
        reference_manifest = [str(refdir / 'segments.npz')]
else:
    preprocessing_ready = project_data.check_preprocessed_data()
owns_segmentation = owns_segmentation_outputs(project_dir, segmentation_cfg)

traces_cfg = project_config.get_traces_config()
owns_traces = owns_trace_outputs(project_dir, traces_cfg)
matches_path, red_path, green_path, reindexed_zip = trace_output_paths(traces_cfg)
trace_inputs = green_path
if not owns_traces:
    # The source project supplies its selected traces and segmentation; the clone has no extraction rule.
    from wbfm.utils.external.utils_zarr import resolve_zarr_path
    channels = traces_cfg.config['traces']
    trace_inputs = [matches_path, traces_cfg.resolve_relative_path(channels.get('red')) or red_path,
                    traces_cfg.resolve_relative_path(channels.get('green')) or green_path,
                    str(resolve_zarr_path(reindexed_zip))]

reference_outputs, local_reference_outputs = reference_tracking_outputs(project_config) if write_reference_tracks else ([], [])


onstart:
    # Snakemake 7.32 prepares jobs by deleting their declared outputs, before the run block.
    from wbfm.utils.projects.utils_project import check_behavior_raw_data
    check_behavior_raw_data(raw_data_dir, workflow.persistence.dag.needrun_jobs())
    forced_alt_rules = {job.rule.name for job in workflow.persistence.dag.needrun_jobs()}.intersection(
        kept_recorded_producers.values())
    if forced_alt_rules:
        preferred = {alt: kept for kept, alt in kept_recorded_producers.items()}
        raise ValueError(f"{sorted(forced_alt_rules)} would re-run, but this project keeps the rules recorded by "
                         f"Snakemake ({sorted(preferred[r] for r in forced_alt_rules)}), which the later steps use, so "
                         f"they would not be re-run. Restart from the recorded rule instead, e.g. RUNME.sh -R "
                         f"{preferred[sorted(forced_alt_rules)[0]]}. No jobs were started.")
    if signed_curvature_error and any(os.path.normpath(str(f)) == os.path.normpath(signed_curvature_fname)
                                      for job in workflow.persistence.dag.jobs for f in job.input):
        raise ValueError(signed_curvature_error + ". No jobs were started.")
    if reference_project:
        scheduled = {job.rule.name for job in workflow.persistence.dag.needrun_jobs()}
        if 'restore_reference_tracks' in scheduled:
            from wbfm.utils.segmentation.util.utils_reference_segmentation import check_reference_step1_marker
            check_reference_step1_marker(refdir)
        if scheduled.intersection({'segmentation', 'alt_segmentation'}):
            if not preprocessing_ready and scheduled.intersection({'preprocessing', 'alt_preprocessing'}):
                logging.warning("Skipping reference run cache check until preprocessing recreates the missing Zarr")
            elif not preprocessing_ready:
                missing = {color: str(path) for color, path in required_stores.items() if not path or not path.exists()}
                raise ValueError(f"Missing required preprocessed Zarr {missing}; no preprocessing job is scheduled. "
                                 "Restore the store or rerun preprocessing before segmentation.")
            elif os.path.exists(raw_masks_zip) or os.path.exists(metadata_output) or refdir.exists():
                from wbfm.utils.segmentation.util.utils_reference_segmentation import check_reference_run_cache
                check_reference_run_cache(segmentation_cfg, project_config)
        elif 'extract_full_traces' in scheduled:
            from wbfm.pipeline.traces import _check_reference_step1
            _check_reference_step1(project_data)


def _choose_tracker():
    if write_reference_tracks:
        return project_data.final_tracks_fname or reference_outputs[0]
    if config.get('use_barlow_tracker', False):
        return os.path.join(project_dir, "3-tracking/barlow_tracker/df_barlow_tracks.h5")
    else:
        return os.path.join(project_dir, "3-tracking/postprocessing/combined_3d_tracks.h5")

# Both segmentation rules can produce the automatic tracks in a reference project.
if owns_segmentation and write_reference_tracks:
    ruleorder: segmentation > combine_tracking_and_tracklets > postprocess_matches_to_tracklets
    ruleorder: alt_segmentation > combine_tracking_and_tracklets > postprocess_matches_to_tracklets
elif local_reference_outputs:
    ruleorder: restore_reference_tracks > combine_tracking_and_tracklets > postprocess_matches_to_tracklets

#
# Snakemake for overall targets (either with or without behavior)
#

# By default, wbfm projects will run only traces
# This is important for immobilized worms, which don't have behavior
rule traces:
    input:
        traces=trace_inputs

# Many projects will also want to run behavior
rule traces_and_behavior:
    input:
        traces=trace_inputs,
        #trace_summary=os.path.join(output_visualization_directory, "heatmap_with_behavior.mp4"),
        beh_figure=f"{output_behavior_dir}/behavioral_summary_figure.pdf",
        beh_hilbert=f"{output_behavior_dir}/hilbert_inst_amplitude.csv",
        signed_curvature_check=signed_curvature_check


rule behavior:
    input:
        beh_figure= f"{output_behavior_dir}/behavioral_summary_figure.pdf",
        beh_hilbert=f"{output_behavior_dir}/hilbert_inst_amplitude.csv",
        signed_curvature_check=signed_curvature_check

#
# Snakemake for traces
#

rule preprocessing:
    input:
        cfg=project_cfg_fname
    output:
        os.path.join(project_dir, "dat/bounding_boxes.pickle")
    run:
        try:
            shell("ml p7zip")  # Needed on the cluster as of May 2025
        except:
            # Then we are running locally, so ignore
            pass
        _run_helper("0b-preprocess_working_copy_of_data", str(input.cfg))

# Already have the preprocessed data, but need to make sure that the metadata files are present
rule alt_preprocessing:
    input:
        cfg=project_cfg_fname
    output:
        os.path.join(project_dir, "dat/bounding_boxes.pickle")
    run:
        _run_helper("pipeline_alternate.0+build_bounding_boxes", str(input.cfg))

#
# Segmentation
#
if owns_segmentation:
    rule segmentation:
        input:
            cfg=project_cfg_fname,
            files=os.path.join(project_dir, "dat/bounding_boxes.pickle")
        output:
            metadata=metadata_output,
            masks=raw_masks_zip,
            identity=local_reference_outputs,
            manifest=reference_manifest
        threads: 40
        run:
            _run_helper("1-segment_video", str(input.cfg), cpu_limit=threads)

    # No input version, i.e. remote preprocessing
    rule alt_segmentation:
        input: cfg=project_cfg_fname
        output:
            metadata=metadata_output,
            masks=raw_masks_zip,
            identity=local_reference_outputs,
            manifest=reference_manifest
        threads: 40
        run:
            _run_helper("1-segment_video", str(input.cfg), cpu_limit=threads)
elif local_reference_outputs:
    if reference_manifest:
        track_sources = [str(refdir / 'tracks_stitched.h5')]
    else:
        from wbfm.utils.segmentation.util.utils_reference_segmentation import reference_labels_path
        labels = reference_labels_path(refdir / 'masks_ref_propagated')
        if not labels.is_file():
            labels = reference_labels_path(refdir / 'masks_ref')
        track_sources = [str(labels), str(refdir / 'motion.npz'), str(refdir / 'mask_shifts.npz')]

    rule restore_reference_tracks:
        input:
            cfg=project_cfg_fname,
            masks=_raw_segmentation_masks(),
            metadata=metadata_output,
            manifest=reference_manifest,
            borrowed_identity=[path for path in reference_outputs if path not in local_reference_outputs],
            tracks=track_sources
        output:
            local_reference_outputs
        run:
            from wbfm.utils.segmentation.util.utils_reference_segmentation import restore_reference_tracks_using_config
            restore_reference_tracks_using_config(project_config, output)


#
# Tracklets
#
rule build_frame_objects:
    input:
        cfg=project_cfg_fname,
        masks=_raw_segmentation_masks(),
        metadata=metadata_output
    output:
        os.path.join(project_dir, "2-training_data/raw/frame_dat.pickle")
    threads: 56
    run:
        _run_helper("2a-build_frame_objects", str(input.cfg))


rule match_frame_pairs:
    input:
        cfg=project_cfg_fname,
        frames=os.path.join(project_dir, "2-training_data/raw/frame_dat.pickle")
    output:
        matches=os.path.join(project_dir, "2-training_data/raw/match_dat.pickle")
    threads: 56
    run:
        _run_helper("2b-match_adjacent_volumes", str(input.cfg))


rule postprocess_matches_to_tracklets:
    input:
        cfg=project_cfg_fname,
        frames=os.path.join(project_dir, "2-training_data/raw/frame_dat.pickle"),
        matches=os.path.join(project_dir, "2-training_data/raw/match_dat.pickle")
    output:
        tracklets=os.path.join(project_dir, "2-training_data/all_tracklets.pickle"),
        clust_df_dat=os.path.join(project_dir, "2-training_data/raw/clust_df_dat.pickle"),
    threads: 8
    run:
        _run_helper("2c-postprocess_matches_to_tracklets", str(input.cfg))


# No input version, e.g. from nwb or remote segmentation
rule alt_build_frame_objects:
    input:
        cfg=project_cfg_fname,
        segmentation=[] if owns_segmentation else [_raw_segmentation_masks(), metadata_output]
    output:
        os.path.join(project_dir, "2-training_data/raw/frame_dat.pickle")
    threads: 56
    run:
        _run_helper("2a-build_frame_objects", str(input.cfg))

#
# Tracking
#
rule tracking:
    input:
        cfg=project_cfg_fname,
        frames=os.path.join(project_dir, "2-training_data/raw/frame_dat.pickle"),
    output:
        tracks_global=os.path.join(project_dir, "3-tracking/postprocessing/df_tracks_postprocessed.h5"),
    threads: 48
    run:
        _run_helper("3a-track_time_independent", str(input.cfg))

rule combine_tracking_and_tracklets:
    input:
        cfg=project_cfg_fname,
        tracks_global=os.path.join(project_dir, "3-tracking/postprocessing/df_tracks_postprocessed.h5"),
        tracklets=os.path.join(project_dir, "2-training_data/all_tracklets.pickle"),
    output:
        tracks_combined=os.path.join(project_dir, "3-tracking/postprocessing/combined_3d_tracks.h5"),
        tracks_metadata=os.path.join(project_dir, "3-tracking/global2tracklet.pickle"),
    threads: 8
    run:
        _run_helper("3b-match_tracklets_and_tracks_using_neuron_initialization", str(input.cfg))

# Alternate tracker that doesn't need tracklets

rule barlow_embedding:
    input:
        cfg=project_cfg_fname,
        metadata=metadata_output,
    output:
        embedding=os.path.join(project_dir, "3-tracking/barlow_tracker/worm_tracker_barlow.pickle"),
    threads: 48
    run:
        _run_helper("pipeline_alternate.3-embed_using_barlow", str(input.cfg),
            model_fname=config["barlow_model_path"])

rule barlow_tracking:
    input:
        cfg=project_cfg_fname,
        embedding=os.path.join(project_dir, "3-tracking/barlow_tracker/worm_tracker_barlow.pickle"),
    output:
        tracks_global=os.path.join(project_dir, "3-tracking/barlow_tracker/df_barlow_tracks.h5"),
    threads: 48
    run:
        _run_helper("pipeline_alternate.3-track_using_barlow", str(input.cfg),
            model_fname=config["barlow_model_path"])

# No input version, e.g. from nwb or remote segmentation
rule alt_barlow_embedding:
    input:
        cfg=project_cfg_fname,
        metadata=[] if owns_segmentation else metadata_output
    output:
        embedding=os.path.join(project_dir, "3-tracking/barlow_tracker/worm_tracker_barlow.pickle"),
    threads: 48
    run:
        _run_helper("pipeline_alternate.3-embed_using_barlow", str(input.cfg),
            model_fname=config["barlow_model_path"])

#
# Which rules make the outputs of steps 0-3a (after the rules, because this needs their code)
#
# For skipping some steps, use ruleorder: the alt_ rules don't need the raw data or the segmentation rule
# But keep the rule that made a finished output: switching rules changes its recorded input set, and Snakemake would
# then rerun it and every later step. E.g. the first run of a new project makes the bounding boxes, masks and frames
# with preprocessing, segmentation and build_frame_objects (nothing exists yet), and the next run would otherwise redo
# steps 2-4 with the alt_ rules
# Keeping build_frame_objects or barlow_embedding also brings in the jobs that make their inputs (segmentation and
# preprocessing), so only keep them if Snakemake would re-run none of these: otherwise, e.g. a changed rule code (from
# an updated pipeline.smk) or an edited project config would re-run segmentation, which first deletes the finished masks
# (and needs the raw data). Then the alt_ rules are used, which re-run steps 2-4 but keep the segmentation
# Reference projects keep their own rules for this, below
from wbfm.utils.projects.utils_snakemake_records import is_recorded_job_unchanged


def _job_unchanged(rule_name):
    """True if Snakemake's records show that it would not re-run the (only) job of this rule, which has no params"""
    try:
        from base64 import b64encode
        from snakemake.persistence import pickle_code
        job_rule = getattr(rules, rule_name).rule
        # As snakemake.persistence.Persistence._code (7.32)
        code = b64encode(pickle_code(job_rule.run_func.__code__)).decode()
    except (AttributeError, ImportError) as e:
        logging.warning(f"Could not get the code of rule {rule_name} to compare with its record ({e}); "
                        f"assuming it changed")
        return False
    return is_recorded_job_unchanged(project_dir, rule_name, code, [str(f) for f in job_rule.input],
                                     [str(f) for f in job_rule.output])


segmentation_done = project_data.check_segmentation()
if segmentation_done:
    print("Detected completed segmentation; allowing rules that skip segmentation")

if reference_project:
    # Preserve the original reference workflow. Switching the masks' producer would also replace the
    # automatic tracks used for curation, even when only the bounding boxes lack a Snakemake record.
    from wbfm.utils.projects.utils_snakemake_records import get_recorded_rule
    bounding_boxes = os.path.join(project_dir, "dat/bounding_boxes.pickle")
    keep_preprocessing_rule = (preprocessing_ready and get_recorded_rule(project_dir, bounding_boxes) == 'preprocessing'
                               and os.path.exists(bounding_boxes)
                               and os.path.getmtime(bounding_boxes) >= os.path.getmtime(project_cfg_fname))
    keep_segmentation_rule = (owns_segmentation and get_recorded_rule(project_dir, raw_masks_zip) == 'segmentation'
                              and os.path.exists(bounding_boxes))
    can_keep_frame_rules = False
else:
    keep_preprocessing_rule = _job_unchanged('preprocessing')
    boxes_unchanged = keep_preprocessing_rule or (preprocessing_ready and _job_unchanged('alt_preprocessing'))
    keep_segmentation_rule = owns_segmentation and boxes_unchanged and _job_unchanged('segmentation')
    can_keep_frame_rules = keep_segmentation_rule or not owns_segmentation

# The rules that the records keep where dev's logic would use the alt_ rule (preferred: alt_). A restart that forces the
# alt_ rule (e.g. RUNME.sh -R alt_build_frame_objects) would not re-run the later steps, which use the preferred rule,
# so it is refused in onstart
kept_recorded_producers = {}
if not reference_project:
    if preprocessing_ready and keep_preprocessing_rule:
        kept_recorded_producers['preprocessing'] = 'alt_preprocessing'
    if keep_segmentation_rule:
        kept_recorded_producers['segmentation'] = 'alt_segmentation'

# After e.g. an edit of the project config, rebuild the bounding boxes without the raw data.
if preprocessing_ready and not keep_preprocessing_rule:
    print("Detected completed preprocessing; allowing rules that skip preprocessing")
    ruleorder: alt_preprocessing > preprocessing
else:
    ruleorder: preprocessing > alt_preprocessing

if owns_segmentation:
    if keep_segmentation_rule:
        ruleorder: segmentation > alt_segmentation
    elif preprocessing_ready and (reference_project or project_data.check_segmentation_metadata()):
        ruleorder: alt_segmentation > segmentation
    else:
        ruleorder: segmentation > alt_segmentation

if segmentation_done and not (can_keep_frame_rules and _job_unchanged('build_frame_objects')):
    ruleorder: alt_build_frame_objects > build_frame_objects
else:
    ruleorder: build_frame_objects > alt_build_frame_objects
    if segmentation_done:
        kept_recorded_producers['build_frame_objects'] = 'alt_build_frame_objects'
if segmentation_done and not (can_keep_frame_rules and _job_unchanged('barlow_embedding')):
    ruleorder: alt_barlow_embedding > barlow_embedding
else:
    ruleorder: barlow_embedding > alt_barlow_embedding
    if segmentation_done:
        kept_recorded_producers['barlow_embedding'] = 'alt_barlow_embedding'

#
# Traces
#
if owns_traces:
    rule extract_full_traces:
        input:
            cfg=project_cfg_fname,
            tracks_combined=_choose_tracker(),
            reference_segmentation=[_raw_segmentation_masks(), metadata_output] if write_reference_tracks or not owns_segmentation else [],
            manifest=reference_manifest,
        output:
            matches_path,
            red_path,
            green_path,
            masks=reindexed_zip
        threads: 56
        run:
            try:
                shell("ml p7zip")  # Needed on the cluster as of May 2025
            except:
                # Then we are running locally, so ignore
                pass
            _run_helper("4-make_final_traces", str(input.cfg))


# TODO: FINISH
# rule make_grid_plots_with_behavior:
#     input:
#         cfg=project_cfg_fname,
#         masks=os.path.join(project_dir, "4-traces/reindexed_masks.zarr.zip")
#     output:
#         os.path.join(project_dir, "4-traces/all_matches.pickle"),
#         os.path.join(project_dir, "4-traces/red_traces.h5"),
#         os.path.join(project_dir, "4-traces/green_traces.h5"),
#     threads: 56
#     run:
#         _run_helper("make_default_summary_plots_using_config", str(input.cfg))


#
# Behavioral analysis (kymographs)
#

rule z_project_background:
    input:
        background_video = background_video
    output:
        # New: put the background image in the output folder, and make it temporary
        background_img = _cleanup_helper(background_img)
    run:
        from imutils.src.imfunctions import stack_z_projection

        stack_z_projection(
            str(input.background_video),
            str(output.background_img),
            'mean',
            'uint8',
            0,
        )

rule subtract_background:
    input:
        ndtiff_subfolder = behavior_btf if os.path.exists(behavior_btf) else raw_data_subfolder,
        background_img = background_img
    params:
        do_inverse = config["do_inverse"]
    output:
        background_subtracted_img = _cleanup_helper(f"{output_behavior_dir}/raw_stack_AVG_background_subtracted.btf")
    run:
        from imutils.src import imutils_parser_main

        imutils_parser_main.main([
            "stack_subtract_background",
            '-i', str(input.ndtiff_subfolder),
            '-o', str(output.background_subtracted_img),
            '-bg', str(input.background_img),
            '-invert', str(params.do_inverse),
        ])

rule normalize_img:
    input:
        input_img = f"{output_behavior_dir}/raw_stack_AVG_background_subtracted.btf"
    params:
        alpha = config["alpha"],
        beta = config["beta"]
    output:
        normalised_img = _cleanup_helper(f"{output_behavior_dir}/raw_stack_AVG_background_subtracted_normalised.btf")
    run:
        from imutils.src import imutils_parser_main

        imutils_parser_main.main([
            "stack_normalise",
            '-i', str(input.input_img),
            '-o', str(output.normalised_img),
            '-a', str(params.alpha),
            '-b', str(params.beta),
        ])

rule worm_unet:
    input:
        input_img = f"{output_behavior_dir}/raw_stack_AVG_background_subtracted_normalised.btf"
    params:
        weights_path = config["main_unet_model"],
    output:
        worm_unet_prediction = _cleanup_helper(f"{output_behavior_dir}/raw_stack_AVG_background_subtracted_normalised_worm_segmented.btf")
    run:
        from imutils.src import imutils_parser_main

        imutils_parser_main.main([
            "unet_segmentation_stack",
            '-i', str(input.input_img),
            '-o', str(output.worm_unet_prediction),
            '-w', str(params.weights_path),
        ])

rule sam2_segment:
    input:
        ndtiff_subfolder = behavior_btf if os.path.exists(behavior_btf) else raw_data_subfolder,
        dlc_csv=f"{output_behavior_dir}/raw_stack_dlc.csv"
    output:
        output_file=_cleanup_helper(f"{output_behavior_dir}/raw_stack_mask.btf"),
    params:
        column_names=["pharynx"],
        model_path=config["sam2_model"],
        sam2_conda_env_name=config["sam2_conda_env_name"],
        batch_size=300
    shell:
        """
        # I started getting an error with the xml_catalog_files_libxml2 variable, so check if it is set
        if [ -z "${{xml_catalog_files_libxml2:-}}" ]; then
            export xml_catalog_files_libxml2=""
        fi

        # Enable CuDNN backend for faster attention
        export TORCH_CUDNN_SDPA_ENABLED=1

        module load CUDA/12.9.1

        # Activate the environment and the correct cuda
        source /lisc/opt/sw/software/Conda/Miniforge3/bin/activate {params.sam2_conda_env_name}

        # Run the script directly without temp directory overhead
        python -c "from SAM2_snakemake_scripts.sam2_video_processing_miscroscope_data_loader import main; main(['-tiff_path', '{input.ndtiff_subfolder}', '-output_file_path', '{output.output_file}', '-DLC_csv_file_path', '{input.dlc_csv}', '-column_names', '{params.column_names}', '-SAM2_path', '{params.model_path}', '--batch_size', '{params.batch_size}', '--device', '${{CUDA_VISIBLE_DEVICES:-0}}'])"
        """

rule binarize:
    input:
        input_img = f"{output_behavior_dir}/raw_stack_AVG_background_subtracted_normalised_worm_segmented.btf"
    params:
        threshold = config["threshold"],
        max_value = config["max_value"]
    output:
        binary_img = _cleanup_helper(f"{output_behavior_dir}/raw_stack_AVG_background_subtracted_normalised_worm_segmented_mask.btf")
    run:
        from imutils.src import imutils_parser_main

        imutils_parser_main.main([
            "stack_make_binary",
            '-i', str(input.input_img),
            '-o', str(output.binary_img),
            '-th', str(params.threshold),
            '-max_val', str(params.max_value),
        ])

rule coil_unet:
    input:
        binary_input_img = f"{output_behavior_dir}/raw_stack_mask.btf",  # From the SAM2 segmentation
        raw_input_img = f"{output_behavior_dir}/raw_stack_AVG_background_subtracted_normalised.btf"  # Does not need to match the other segmentation; needs to match the training of the coil unet
    params:
        weights_path= config["coiled_shape_unet_model"]
    output:
        coil_unet_prediction = _cleanup_helper(f"{output_behavior_dir}/raw_stack_AVG_background_subtracted_normalised_worm_segmented_mask_coil_segmented.btf")
    shell:
        """
        module load CUDA/11.7.0  # Note that this wants an older CUDA than the SAM or DLC environments, because wbfm has an older tensorflow
        module load cuDNN/8.4.1.50-CUDA-11.7.0

        python -c "from imutils.src import imutils_parser_main; imutils_parser_main.main(['unet_segmentation_contours_with_children', '-bi', '{input.binary_input_img}', '-ri', '{input.raw_input_img}', '-o', '{output.coil_unet_prediction}', '-w', '{params.weights_path}'])"
        """

rule binarize_coil:
    input:
        input_img = f"{output_behavior_dir}/raw_stack_AVG_background_subtracted_normalised_worm_segmented_mask_coil_segmented.btf"
    params:
        threshold = config["coil_threshold"], # 240
        max_value = config["coil_new_value"] # 255
    output:
        binary_img = _cleanup_helper(f"{output_behavior_dir}/raw_stack_AVG_background_subtracted_normalised_worm_segmented_mask_coil_segmented_mask.btf")
    run:
        from imutils.src import imutils_parser_main

        imutils_parser_main.main([
            "stack_make_binary",
            '-i', str(input.input_img),
            '-o', str(output.binary_img),
            '-th', str(params.threshold),
            '-max_val', str(params.max_value),
        ])

rule tiff2avi:
    input:
        input_img = behavior_btf if os.path.exists(behavior_btf) else raw_data_subfolder
    params:
        fourcc = config["fourcc"], #"0",
        fps = config["fps"] # "167"
    output:
        avi = _cleanup_helper(f"{output_behavior_dir}/raw_stack.avi")
    run:
        from imutils.src import imutils_parser_main

        imutils_parser_main.main([
            "tiff2avi",
            '-i', str(input.input_img),
            '-o',str(output.avi),
            '-fourcc', str(params.fourcc),
            '-fps', str(params.fps),
        ])

rule dlc_analyze_videos:
    input:
        # Will save the output in the same folder as the input by default
        input_avi = f"{output_behavior_dir}/raw_stack.avi"
    params:
        dlc_model_configfile_path = config["head_tail_dlc_project"],
        dlc_conda_env = config["dlc_conda_env_name_only_dlc"]
    output:
        hdf5_file = f"{output_behavior_dir}/raw_stack_dlc.h5",
        csv_file = f"{output_behavior_dir}/raw_stack_dlc.csv"
    shell:
        """
        # I started getting an error with the xml_catalog_files_libxml2 variable, so check if it is set
        if [ -z "${{xml_catalog_files_libxml2:-}}" ]; then
            #echo "Warning: xml_catalog_files_libxml2 is not set, setting it to /lisc/opt/app/conda/miniforge3/etc/xml/catalog"
            export xml_catalog_files_libxml2=""
        fi 
        
        source /lisc/opt/sw/software/Conda/Miniforge3/bin/activate {params.dlc_conda_env}
        module load CUDA/12.9.1

        # Also rename the output file to the expected name
        # We don't actually know the name without querying deeplabcut, so just rename it
        python -c "import deeplabcut, os; fname = deeplabcut.analyze_videos('{params.dlc_model_configfile_path}', '{input.input_avi}', videotype='avi', gputouse=${{CUDA_VISIBLE_DEVICES:-0}}, save_as_csv=True); print('Produced raw files with name: ' + fname); os.rename(f'{output_behavior_dir}/raw_stack'+fname+'.h5', '{output_behavior_dir}/raw_stack_dlc.h5'); os.rename(f'{output_behavior_dir}/raw_stack'+fname+'.csv', '{output_behavior_dir}/raw_stack_dlc.csv')"
        """

rule create_centerline:
    input:
        input_binary_img = f"{output_behavior_dir}/raw_stack_AVG_background_subtracted_normalised_worm_segmented_mask_coil_segmented_mask.btf",  # From the coil unet, not directly from the SAM2 segmentation
        hdf5_file = f"{output_behavior_dir}/raw_stack_dlc.h5"

    params:
        output_path = f"{output_behavior_dir}/", # Ulises' functions expect the final slash
        number_of_neighbours = "1",
        nose = config['nose'],  # Should actually be the nose
        tail = config['tail'],
        num_splines = config['num_splines'],
        fill_with_DLC = "1"
    output :
        output_skel_X = f"{output_behavior_dir}/skeleton_skeleton_X_coords.csv",
        output_skel_Y = f"{output_behavior_dir}/skeleton_skeleton_Y_coords.csv",
        output_spline_K = f"{output_behavior_dir}/skeleton_spline_K.csv",
        output_spline_X = f"{output_behavior_dir}/skeleton_spline_X_coords.csv",
        output_spline_Y = f"{output_behavior_dir}/skeleton_spline_Y_coords.csv",
        corrected_head = f"{output_behavior_dir}/skeleton_corrected_head_coords.csv",
        corrected_tail = f"{output_behavior_dir}/skeleton_corrected_tail_coords.csv"
    run:
        from centerline_behavior_annotation.centerline.dev import head_and_tail

        head_and_tail.main([
            '-i', str(input.input_binary_img),
            '-h5', str(input.hdf5_file),
            '-o', str(params.output_path),
            '-nose', str(params.nose),
            '-tail', str(params.tail),
            '-num_splines', str(params.num_splines),
            '-n', str(params.number_of_neighbours),
            '-dlc', str(params.fill_with_DLC),
        ])


# Benjamin-style rule that directly reads the config file
rule invert_curvature_sign:
    input:
        spline_K = f"{output_behavior_dir}/skeleton_spline_K__equi_dist_segment_2D_smoothed.csv",
        missing_ventral = missing_ventral
    params:
        ventral = ventral,
    output:
        spline_K_signed = f"{output_behavior_dir}/skeleton_spline_K__equi_dist_segment_2D_smoothed_signed.csv"
    run:
        from centerline_behavior_annotation.curvature.src import invert_curvature_sign

        # Call the invert_curvature_sign function with the correct parameters
        invert_curvature_sign.main_benjamin([
            '--spline_K_path', str(input.spline_K),
            '--ventral', str(params.ventral),
            '--output_file_path', str(output.spline_K_signed)
        ])

rule average_kymogram:
    input:
        spline_K = f"{output_behavior_dir}/skeleton_spline_K_signed.csv"
    params:
        #rolling_mean_type =,
        window = config['averaging_window']
    output:
        spline_K_avg = f"{output_behavior_dir}/skeleton_spline_K_signed_avg.csv"
    run:
        import pandas as pd
        df=pd.read_csv(input.spline_K, index_col=None, header=None)
        df=df.rolling(window=params.window, center=True, min_periods=1).mean()
        df.to_csv(output.spline_K_avg, header=None, index=None)
        print('end of python script')

rule average_xy_coords:
    input:
        spline_X= f"{output_behavior_dir}/skeleton_spline_X_coords.csv",
        spline_Y= f"{output_behavior_dir}/skeleton_spline_Y_coords.csv",
    params:
        #rolling_mean_type =,
        window = config['averaging_window']
    output:
        spline_X_avg= f"{output_behavior_dir}/skeleton_spline_X_coords_avg.csv",
        spline_Y_avg= f"{output_behavior_dir}/skeleton_spline_Y_coords_avg.csv",
    run:
        import pandas as pd

        df=pd.read_csv(input.spline_X, index_col=None, header=None)
        df=df.rolling(window=params.window, center=True, min_periods=1).mean()
        df.to_csv(output.spline_X_avg, header=None, index=None)

        df=pd.read_csv(input.spline_Y, index_col=None, header=None)
        df=df.rolling(window=params.window, center=True, min_periods=1).mean()
        df.to_csv(output.spline_Y_avg, header=None, index=None)

rule hilbert_transform_on_kymogram:
    input:
        spline_K = f"{output_behavior_dir}/skeleton_spline_K__equi_dist_segment_2D_smoothed_signed.csv",
        # ancient: the folder changes whenever any file is written to it, which would otherwise re-run this rule. Not
        # only a param, because that would change the recorded input set of finished projects, which also re-runs it
        output_path = ancient(f"{output_behavior_dir}/"), # Ulises' functions expect the final slash
    params:
        output_path = f"{output_behavior_dir}/", # Ulises' functions expect the final slash
        fs = config["sampling_frequency"],
        window = config["hilbert_averaging_window"]
    output:
        # wont be created because they the outputs do not have the {sample} root
        hilbert_regenerated_carrier = f"{output_behavior_dir}/hilbert_regenerated_carrier.csv",
        hilbert_inst_freq = f"{output_behavior_dir}/hilbert_inst_freq.csv",
        hilbert_inst_phase = f"{output_behavior_dir}/hilbert_inst_phase.csv",
        hilbert_inst_amplitude = f"{output_behavior_dir}/hilbert_inst_amplitude.csv"

    #This $DIR only goes one time up
    run:
        from centerline_behavior_annotation.behavior_analysis.src import hilbert_transform

        hilbert_transform.main([
            '-i', str(params.output_path),
            '-kp', str(input.spline_K),
            '-fs', str(params.fs),
            '-w', str(params.window),
        ])

rule fast_fourier_transform:
    input:
        spline_K = f"{output_behavior_dir}/skeleton_spline_K__equi_dist_segment_2D_smoothed_signed",
    params:
        # project_folder
        sampling_frequency=config["sampling_frequency"],
        window = config["fft_averaging_window"],
        output_path = f"{output_behavior_dir}/",  # Ulises' functions expect the final slash

    output:
        y_axis_file = f"{output_behavior_dir}/fft_y_axis.csv", #not correct ?
        xf_file = f"{output_behavior_dir}/fft_xf.csv"
    #This $DIR only goes one time up
    run:
        from centerline_behavior_annotation.centerline.dev import fourier_functions

        fourier_functions.main([
            '-i', str(params.output_path),
            '-kp', str(input.spline_K),
            '-fps', str(params.sampling_frequency),
            '-w', str(params.window),
        ])

rule reformat_skeleton_files:
    input:
        spline_K= f"{output_behavior_dir}/skeleton_spline_K__equi_dist_segment_2D_smoothed_signed", #should have signed spline_K
        spline_X= f"{output_behavior_dir}/skeleton_spline_X_coords_equi_dist_segment.csv",
        spline_Y= f"{output_behavior_dir}/skeleton_spline_Y_coords_equi_dist_segment.csv",
        #spline_list = ["{sample}_spline_K.csv", "{sample}_spline_X_coords.csv", "{sample}_spline_Y_coords.csv",]

    output:
        merged_spline_file = f"{output_behavior_dir}/skeleton_merged_spline_data_avg.csv",

    run:
        from centerline_behavior_annotation.centerline.dev import reformat_skeleton_files

        reformat_skeleton_files.main([
            '-i_K', str(input.spline_K),
            '-i_X', str(input.spline_X),
            '-i_Y', str(input.spline_Y),
            '-o', str(output.merged_spline_file),
        ])

rule annotate_behaviour:
    input:
        curvature_file = f"{output_behavior_dir}/skeleton_spline_K__equi_dist_segment_2D_smoothed_signed.csv"

    params:
        pca_model_path = config["pca_model"],
        initial_segment = config["initial_segment"],
        final_segment = config["final_segment"],
        window = config["window"]
    output:
        principal_components = f"{output_behavior_dir}/principal_components.csv",
        behaviour_annotation = f"{output_behavior_dir}/beh_annotation.csv"
    run:
        from centerline_behavior_annotation.curvature.src import annotate_reversals_snakemake

        annotate_reversals_snakemake.main([
            '-i', str(input.curvature_file),
            '-pca', str(params.pca_model_path),
            '-i_s', str(params.initial_segment),
            '-f_s', str(params.final_segment),
            '-win', str(params.window),
            '-o_pc', str(output.principal_components),
            '-o_bh', str(output.behaviour_annotation),
        ])

rule annotate_turns:
    input:
        #principal_components = f"{output_behavior_dir}/principal_components.csv"
        spline_K  = f"{output_behavior_dir}/skeleton_spline_K__equi_dist_segment_2D_smoothed_signed.csv"
    params:
        output_path = f"{output_behavior_dir}/",  # Ulises' functions expect the final slash
        threshold = config["turn_threshold"],
        initial_segment = config["turn_initial_segment"],
        final_segment = config["turn_final_segment"],
        avg_window = config["turn_avg_window"]
    output:
        turns_annotation = f"{output_behavior_dir}/turns_annotation.csv"

    run:
        from centerline_behavior_annotation.curvature.src import annotate_turns_snakemake

        annotate_turns_snakemake.main([
            '-input', str(input.spline_K),
            '-t', str(params.threshold),
            '-i_s', str(params.initial_segment),
            '-f_s', str(params.final_segment),
            '-avg_window', str(params.avg_window),
            '-bh', str(output.turns_annotation),
        ])

rule self_touch:
    input:
        binary_img = f"{output_behavior_dir}/raw_stack_AVG_background_subtracted_normalised_worm_segmented_mask.btf"
    params:
        external_area = [7000, 20000],
        internal_area = [100, 2000],
    output:
        self_touch = f"{output_behavior_dir}/self_touch.csv"
    run:
        from imutils.src.imfunctions import stack_self_touch
        df = stack_self_touch(input.binary_img, params.external_area, params.internal_area)
        df.to_csv(output.self_touch)


rule calculate_parameters:
    #So far it only calculates speed
    input:
        curvature_file = f"{output_behavior_dir}/skeleton_spline_K__equi_dist_segment_2D_smoothed_signed.csv" #This is used as a parameter because it is only used to find the main dir
    output:
        speed_file = f"{output_behavior_dir}/raw_worm_speed.csv" # This is never produced, so this will always run
    params:
        output_path = f"{output_behavior_dir}/", # Ulises' functions expect the final slash
    run:
        from centerline_behavior_annotation.behavior_analysis.src import calculate_parameters

        calculate_parameters.main([
            '-i', str(params.output_path),
            '-r', str(raw_data_dir),
        ])


rule save_signed_speed:
    input:
        raw_speed_file = f"{output_behavior_dir}/raw_worm_speed.csv",
        behaviour_annotation= f"{output_behavior_dir}/beh_annotation.csv"
    output:
        signed_speed_file = f"{output_behavior_dir}/signed_worm_speed.csv" # This is never produced, so this will always run
    run:
        import pandas as pd
        raw_speed_df=pd.read_csv(input.raw_speed_file)
        ethogram_df = pd.read_csv(input.behaviour_annotation)
        signed_speed_df = pd.DataFrame()
        signed_speed_df['Raw Speed Signed (mm/s)'] = raw_speed_df['Raw Speed (mm/s)'] * ethogram_df['0'] * -1 # to invert because fwd is -1 in the ethogram
        signed_speed_df.to_csv(output.signed_speed_file)
        print("If the ethogram had a running average and had less values at the start and end, so will the signed speed")


rule make_behaviour_figure:
    input:
        curvature_file = f"{output_behavior_dir}/skeleton_spline_K__equi_dist_segment_2D_smoothed_signed.csv",
        pc_file = f"{output_behavior_dir}/principal_components.csv",
        beh_annotation_file = f"{output_behavior_dir}/beh_annotation.csv",
        speed_file = f"{output_behavior_dir}/signed_worm_speed.csv",
        turns_annotation = f"{output_behavior_dir}/turns_annotation.csv"
    output:
        figure = f"{output_behavior_dir}/behavioral_summary_figure.pdf" #This is never produced, so it will always run
    params:
        output_path = f"{output_behavior_dir}/" # Ulises' functions expect the final slash
    run:
        from centerline_behavior_annotation.behavior_analysis.src import make_figure_2

        make_figure_2.main([
            '-i', str(params.output_path),
            '-r', str(raw_data_dir),
            '-k', str(input.curvature_file),
            '-pcs', str(input.pc_file),
            '-beh', str(input.beh_annotation_file),
            '-speed', str(input.speed_file),
            '-turns', str(input.turns_annotation)
        ])


rule process_skeleton_curvature:
    input:
        skeleton_x = f"{output_behavior_dir}/skeleton_spline_X_coords.csv",
        skeleton_y = f"{output_behavior_dir}/skeleton_spline_Y_coords.csv"
    output:
        output_x = f"{output_behavior_dir}/skeleton_spline_X_coords_equi_dist_segment.csv",
        output_y = f"{output_behavior_dir}/skeleton_spline_Y_coords_equi_dist_segment.csv",
        output_curvature = f"{output_behavior_dir}/skeleton_spline_K_equi_dist_segment.csv",
        output_smoothed_curvature = f"{output_behavior_dir}/skeleton_spline_K__equi_dist_segment_2D_smoothed.csv"
    params:
        spacing = config['relative_spacing'],
        num_sampled_points = config['num_sampled_points'],
        smoothing = config['smoothing'],
        time_sigma = config['time_sigma'],
        spatial_sigma = config['spatial_sigma'],
        max_columns = config['max_columns'],
    run:
        import sys
        from centerline_behavior_annotation.centerline.dev import centerline_equi_distance_2d_smoothing

        centerline_equi_distance_2d_smoothing.main([
            '--skeleton_x', str(input.skeleton_x),
            '--skeleton_y', str(input.skeleton_y),
            '--relative_spacing', str(params.spacing),
            '--num_sampled_points', str(params.num_sampled_points),
            '--smoothing', str(params.smoothing),
            '--time_sigma', str(params.time_sigma),
            '--spatial_sigma', str(params.spatial_sigma),
            '--max_columns', str(params.max_columns),
            '--output_x', str(output.output_x),
            '--output_y', str(output.output_y),
            '--output_curvature', str(output.output_curvature),
            '--output_smoothed_curvature', str(output.output_smoothed_curvature)
        ])



##
## Functions that use both traces and behavior (mostly summary videos/figures)
##

# Does not use behavior annotation, just the raw video
rule make_heatmap_with_behavior_video:
    input:
        cfg=project_cfg_fname,
        traces=trace_inputs,
        behavior_btf=behavior_btf if os.path.exists(behavior_btf) else raw_data_subfolder,
    output:
        figure=os.path.join(output_visualization_directory, "heatmap_with_behavior.mp4")
    run:
        try:
            _run_helper("visualization.4+make_heatmap_with_behavior_video", str(input.cfg))
        except FileNotFoundError:
            logging.warning("Could not find the behavior data, so an empty file will be created")
            open(output.figure, 'w').close()

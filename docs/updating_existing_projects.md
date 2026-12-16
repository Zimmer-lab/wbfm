# Updating and migrating existing projects

Every project has its own copies of the config files and of the snakemake pipeline, made when the project was created.
Updating wbfm does **not** change existing projects: their config files and their `snakemake/` folder stay as they were.
This page explains how to change these files, how to update an old project's snakemake folder, and how to migrate old
projects when the format of a step changes.

- [The snakemake folder of a project](#the-snakemake-folder-of-a-project)
- [Changing config values](#changing-config-values)
- [Refreshing the snakemake folder of an old project](#refreshing-the-snakemake-folder-of-an-old-project)
- [Migrating old projects](#migrating-old-projects)
  - [Raw segmentation as a zip file (masks.zarr.zip)](#raw-segmentation-as-a-zip-file-maskszarrzip)

Most scripts on this page have a dry run (`--dryrun`, `--dry_run` or `-n`; see each command); **always do a dry run
first**, especially on shared data.

## The snakemake folder of a project

| File or folder | What it is |
|---|---|
| `pipeline.smk` | The pipeline: the rules that say which script produces which files, and from which inputs. Copied from `wbfm/new_project_defaults/snakemake/` (or from `wbfm/alternative_project_defaults/<name>/` for alternative pipelines) |
| `RUNME.sh` | Helper script that runs snakemake, locally (`-c`) or on the cluster. See `bash RUNME.sh -h` and [Running the pipeline](running_the_pipeline.md#actually-running-the-pipeline) |
| `snakemake_config.yaml` | Settings of the pipeline, e.g. `use_barlow_tracker`, `barlow_model_path`, `delete_intermediate_files`, and `project_dir` (the absolute path of the project) |
| `cluster_config.yaml` | SLURM settings (time, memory, gpus) of each rule; e.g. longer time limits for long recordings |
| `log_snakemake_step-*.out` | Log file of each cluster job (snakemake's own logs are in `.snakemake/log/`) |
| `.snakemake/` | Snakemake's own state: `metadata/` has a record of each output file (with which inputs, parameters and code it was made), and `locks/` has lock files while snakemake runs. Don't edit, copy or delete these by hand |

### When does snakemake re-run a step?

Snakemake re-runs a step (and every step after it) if:
- one of its output files is missing, or
- one of its input files is newer than its outputs, or
- its input files, parameters or code changed compared to snakemake's record.

Note that `project_config.yaml` is an input of most steps, so **editing it can make snakemake re-run steps**. (If a
small input file such as a config is newer but its content is unchanged, snakemake usually does not re-run the step: it
keeps checksums of small files in its records.) Copying a project to another location or machine confuses snakemake,
because its records use absolute paths.

So: before every real run, do a dry run and check which steps it would run, and why:

```commandline
cd /PATH_TO_THE_PROJECT/snakemake
bash RUNME.sh -n
```

## Changing config values

The config files of a project are:

| Config name | File |
|---|---|
| `project` | `project_config.yaml` |
| `preprocessing` | `dat/preprocessing_config.yaml` |
| `segmentation` | `1-segmentation/segment_config.yaml` |
| `training` | `2-training_data/training_data_config.yaml` |
| `tracking` | `3-tracking/tracking_config.yaml` |
| `traces` | `4-traces/traces_config.yaml` |
| `behavior` | `behavior/behavior_config.yaml` |
| `nwb` | `nwb/nwb_config.yaml` |
| `visualization` | `visualization/visualization_config.yaml` |
| `snakemake` | `snakemake/snakemake_config.yaml` |
| (none) | `snakemake/cluster_config.yaml` |

`project_config.yaml` lists where the other files are (`subfolder_configs`); paths in the config files are relative to
the project folder, unless they are absolute.

### One project

Edit the yaml file directly, or use the script, which takes a config name from the table above:

```commandline
python wbfm/scripts/postprocessing/update_config_variable.py with project_path=/PATH_TO_THE_PROJECT/project_config.yaml which_config=snakemake field_name=use_barlow_tracker field_value=True
```

This only changes a top-level key that already exists (otherwise it prints a warning and skips it); it can't change
keys nested inside another key. Use python (below) for those.

Or within python:

```python
from wbfm.utils.projects.project_config_classes import ModularProjectConfig

cfg = ModularProjectConfig('/PATH_TO_THE_PROJECT/project_config.yaml')
tracking_cfg = cfg.get_tracking_config()  # Also: get_segmentation_config(), get_snakemake_config(), ...
tracking_cfg.config['final_3d_postprocessing']['only_use_previous_matches'] = True  # A nested key
tracking_cfg.update_self_on_disk()
```

To change a single file without loading the project, `wbfm.utils.external.utils_yaml.edit_config(fname, {key: value})`
changes only the given keys and keeps all others.

### Many projects

- **Copy a whole config file** into all projects below a folder (replaces every file with exactly the same name; `-n`
  for a dry run):
  ```commandline
  bash wbfm/scripts/folder_analysis/copy_config_file_to_multiple_projects.sh -t /PATH_TO_PARENT_FOLDER -c /PATH/TO/cluster_config.yaml -n
  ```
  `copy_missing_config_file_to_multiple_projects.sh` (same folder) copies the file into every `snakemake/` folder that
  contains the file given with `-s` (e.g. `-s snakemake_config.yaml`). Note that it also overwrites existing files (its
  `-o` option doesn't work). Ready-made files for common cases (e.g. `long_video/cluster_config.yaml` for longer time limits, or
  `immobilized/segment_config.yaml`) are in `wbfm/alternative_project_defaults`; see its
  [README](../wbfm/alternative_project_defaults/README.md).
  Don't use this to copy `pipeline.smk`; use [refresh_snakemake_folder](#refreshing-the-snakemake-folder-of-an-old-project)
  instead, which checks that the project is compatible with the new pipeline.
- **Raw data was moved** to a new location: replace the start of the raw data paths in all projects below a folder:
  ```commandline
  python wbfm/scripts/hardcoded_protocols/fix_old_projects/update_raw_data_folder_prefix.py --target /PATH_TO_PARENT_FOLDER --old-prefix /old/raw/data --new-prefix /new/raw/data --dryrun
  ```
- **behavior/raw_data_config.yaml is missing**: copy it from the raw data folder:
  ```commandline
  python wbfm/scripts/hardcoded_protocols/fix_old_projects/restore_raw_data_config_from_raw_folder.py /PATH_TO_PARENT_FOLDER --dry_run
  ```
- **Keep the excitation laser states before deleting the raw data**: which lasers were on is only saved in the raw
  NDTiff metadata. New projects store it in `behavior/raw_data_config.yaml` (key `excitation_lasers_metadata`) when
  they are created; for older projects, while the raw data still exists (run after the line above if that file is
  missing):
  ```commandline
  python wbfm/scripts/hardcoded_protocols/fix_old_projects/store_laser_states_from_raw_folder.py /PATH_TO_PARENT_FOLDER --dry_run
  ```
  The NWB export uses the stored states for the excitation wavelengths of the optical channels.

The python scripts find projects (folders with a `project_config.yaml`) in the given folder and its direct
subfolders; `copy_config_file_to_multiple_projects.sh` searches all subfolders. To change the defaults of **new** projects instead, see the
[FAQ](faq.md#changing-defaults-for-new-projects).

## Refreshing the snakemake folder of an old project

Old projects keep the `pipeline.smk` and `RUNME.sh` from when they were created, which may not work with the current
version of wbfm (for example, the error `OutdatedSnakefileError`, or `ValueError: too many values to unpack`).
To update them to the current version:

```python
from wbfm.utils.projects.utils_project import refresh_snakemake_folder

refresh_snakemake_folder('/PATH_TO_THE_PROJECT')
# For projects that use an alternative pipeline (a folder in wbfm/alternative_project_defaults with a pipeline.smk):
refresh_snakemake_folder('/PATH_TO_THE_PROJECT', alternative_pipeline='barlow_tracklets')  # or 'non_equidistant_kymograph'
```

This:
- replaces `pipeline.smk` and `RUNME.sh`, keeping the old ones as `.bak` (or `.bak1`, `.bak2`, ...) files;
- keeps your `snakemake_config.yaml` and `cluster_config.yaml` (e.g. longer time limits), but adds keys that are new in
  the current version (with their default values);
- updates `project_dir` in `snakemake_config.yaml`;
- refuses (and changes nothing) if the project must first be migrated, e.g. a
  [raw segmentation that is not zipped yet](#raw-segmentation-as-a-zip-file-maskszarrzip).

Check which pipeline a project uses before refreshing it: old barlow_tracklets pipelines are recognized (the error
message then suggests `alternative_pipeline='barlow_tracklets'`), but others are not. After refreshing, do a dry run
(`bash RUNME.sh -n`).

To refresh many projects:

```python
from wbfm.utils.projects.utils_project import iter_project_configs, refresh_snakemake_folder

for project_config in iter_project_configs('/PATH_TO_PARENT_FOLDER', max_depth=2):
    try:
        refresh_snakemake_folder(project_config.parent)
    except Exception as e:
        print(f"{project_config.parent}: {e}")
```

## Migrating old projects

### Raw segmentation as a zip file (masks.zarr.zip)

Segmentation now saves the raw masks as a single file, `1-segmentation/masks.zarr.zip`, instead of the folder
`1-segmentation/masks.zarr` with very many small files. Old projects still have the folder, and their `pipeline.smk`
expects it.

**Symptom:** snakemake crashes immediately with `OutdatedSnakefileError: The snakefile ... is outdated and cannot be run
with this version of wbfm`. This is on purpose: with the old pipeline, snakemake could re-run segmentation (e.g. after
`project_config.yaml` was changed), which would delete the existing segmentation. Nothing was changed in the project.

Projects that you don't run snakemake on again don't need to be migrated: the GUIs and the analysis code read both the
folder and the zip. Migrating them still saves very many files.

**How to migrate:**

1. Dry run, which prints what would be done for each project:
   ```commandline
   python -m wbfm.scripts.hardcoded_protocols.fix_old_projects.zip_raw_segmentation --target /PATH_TO_PARENT_FOLDER --dryrun
   ```
   `--target` can be a `project_config.yaml`, a project folder, or a folder with projects (searched up to
   `--max-depth` levels deep; default 2).
2. Convert the projects (same command, without `--dryrun`). Don't run snakemake on these projects at the same time;
   projects where snakemake is running are skipped.
3. Only for projects you want to run snakemake on again:
   [refresh the snakemake folder](#refreshing-the-snakemake-folder-of-an-old-project), and do a dry run
   (`bash RUNME.sh -n`). For a finished project it should say that there is nothing to be done.

For each project, the script:
1. zips the `masks.zarr` folder to `masks.zarr.zip`, and checks that the zip contains everything;
2. changes `output_masks` in `1-segmentation/segment_config.yaml` to the zip;
3. updates snakemake's records (`snakemake/.snakemake/metadata`), so that snakemake does not re-run segmentation or
   later steps because of the new file;
4. deletes the folder.

It is safe to run again: finished projects are skipped, and a conversion that was interrupted (e.g. by a cluster time
limit) is finished. Only a leftover `masks.zarr` folder (if it was interrupted while deleting it) is not deleted
automatically: it is reported as `skipped, PROBLEM: already zipped, but a leftover folder exists and can be deleted`,
and can then be deleted by hand.

At the end it prints a summary. The status of each project is one of:

| Status | Meaning |
|---|---|
| `zipped` | Converted |
| `finished conversion` | Already zipped, but snakemake's records were not updated yet; they now are |
| `updated config` | Already zipped, but the config still pointed to the folder |
| `skipped: already zipped` | Nothing to do |
| `skipped: no segmentation found` / `skipped: segmentation may be unfinished` | Segmentation did not run, or did not finish; nothing to convert |
| `skipped, PROBLEM: ...` | Not converted because something needs a look (e.g. snakemake may be running, the masks are a symlink or are in another project); the message says what |
| `FAILED: ...` | An error, e.g. no permission to write in the project. For projects of other users, ask them to run it (or get write permission) |

**Notes:**
- If a project uses the segmentation of another project (`segmentation` in `subfolder_configs` points to another
  project), converting it also converts the other project. The message then says to also run the script on that other
  project, which updates its snakemake records.
- `refresh_snakemake_folder` refuses projects whose conversion is not finished, and the `OutdatedSnakefileError` message
  says when the script must be run first.
- Projects with a `pipeline.smk` from before 2024-01-23 are not detected by this check. Refresh their snakemake folder
  before running snakemake on them again.
- Older versions of wbfm can't read the converted projects.

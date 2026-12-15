# Running the pipeline within the Zimmer lab

Most of this information is only relevant to the Zimmer lab, and uses internal formatting and paths.

For nearly immobilized recordings, follow the [reference segmentation guide](immobilized_reference_segmentation.md).

## Before creating a project

For NDTiff, use the [acquisition folder](data_folder_organization.md) with its `config.yaml` and fluorescence channel folders (`*_Ch0`, `*_Ch1` or both). Activate the wbfm environment on the machine that will run the workflow. Legacy BigTIFF recordings need a manual plane count.

For a **single recording**, run this from the repository root.

```bash
python wbfm/scripts/0a-create_new_project.py with project_dir=/path/to/projects \
  experimenter=worm13 parent_data_folder=/path/to/acquisition
```

### Creating multiple projects

On the cluster, put the recording folders under one parent. The batch script looks for names containing `worm` or `animal` and uses the cluster installation of wbfm. Use a fresh destination to keep earlier projects separate.

```bash
repo="$PWD"
bash wbfm/scripts/cluster/create_multiple_projects_from_data_parent_folder.sh \
  -t /path/to/parent/data/folder -p /path/to/projects/folder -b False
```

With `-b False`, the script waits for each project and stops on a creation error. A failed acquisition check leaves `project_config.incomplete.yaml` for diagnosis. Correct the input and recreate that recording in a fresh project.

### What needs attention

- **Automatic for NDTiff.** Project creation detects the fluorescence channels and saved planes for each recording. It checks camera timing against the acquisition config when timestamps are available. A different plane count needs no manual edits.
- **If a warning appears**, check the input paths in `project_config.yaml` and compare the reported counts with the acquisition. See [NDTiff planes and timing](immobilized_reference_segmentation.md#ndtiff-planes-and-timing) for missing metadata, intentional cropping and older projects.
- **For immobilized recordings**, [install the reference preset and enable seed traces](immobilized_reference_segmentation.md#quick-start) in each new project before launching the workflow.

## Run the workflow

For a single project, follow the [immobilized quick start](immobilized_reference_segmentation.md#quick-start) or the [freely moving workflow](running_the_pipeline.md#main-pipeline-workflow-via-snakemake).

### Running the rest of the workflow for multiple projects

After setting up each project, run this from the repository root on the cluster. Use `-s traces` for immobilized recordings. Use `-s traces_and_behavior` to include behavior for freely moving recordings.

```bash
bash wbfm/scripts/cluster/run_all_projects_in_parent_folder.sh -t /path/to/projects/folder -s traces
```

Add `-n` to list matching projects without submitting jobs. Each controller job writes logs in the project's `snakemake/` folder. See [detailed pipeline steps](detailed_pipeline_steps.md) for individual commands.

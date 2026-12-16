# Running the pipeline in the Zimmer lab

For one immobilized worm, follow the [immobilized quick start](immobilized_reference_segmentation.md#quick-start).

## Before creating a project

[Activate the wbfm environment](../README.md#running-the-full-pipeline-zimmer-lab) on the cluster. Start in the repository folder. For each NDTiff recording, keep `config.yaml` and the channel folders together in one [recording folder](data_folder_organization.md#ndtiff). The software counts the planes in each recording.

For one freely moving worm, replace the paths and `worm13` below. Then follow the [freely moving workflow](running_the_pipeline.md#main-pipeline-workflow-via-snakemake).

```bash
python wbfm/scripts/0a-create_new_project.py with project_dir=/path/to/projects experimenter=worm13 parent_data_folder=/path/to/recording
```

### Creating multiple projects

Put the recording folders directly under one parent folder. Their names must contain `worm` or `animal`. Use a new destination for each batch. Keep immobilized and freely moving recordings in separate batches.

```bash
bash wbfm/scripts/cluster/create_multiple_projects_from_data_parent_folder.sh -t /path/to/recordings -p /path/to/projects -b False
```

Wait for project creation to finish. The script stops at the first error.

**For an immobilized batch only**, apply the preset to the new projects. This replaces the segmentation settings in every project under the destination folder.

```bash
bash wbfm/scripts/folder_analysis/copy_config_file_to_multiple_projects.sh -t /path/to/projects -c wbfm/alternative_project_defaults/immobilized_reference/segment_config.yaml
```

## Run the workflow

### Running the rest of the workflow for multiple projects

Submit the batch from the repository folder.

```bash
bash wbfm/scripts/cluster/run_all_projects_in_parent_folder.sh -t /path/to/projects -s traces
```

For freely moving recordings with behavior video, use `-s traces_and_behavior` to analyze behavior too.

## Troubleshooting

- To check which projects will run, add `-n` to the submission command. Each project has job logs in `snakemake/`.
- If creation leaves `project_config.incomplete.yaml`, correct the input and recreate that recording in a fresh folder.
- For unexpected depth or a timing warning, see [NDTiff planes and timing](immobilized_reference_segmentation.md#ndtiff-planes-and-timing). For older BigTIFF data, [check the plane count manually](detailed_pipeline_steps.md#segmentation).
- For two channels with different labels, check [which channel locates the neurons](immobilized_reference_segmentation.md#which-channel-should-i-use) before submitting.

# Integration test

The integration test runs the full pipeline (through step 4, traces) on short test recordings, one project per pipeline
variant. Run it before merging dev into main, and after any change to the pipeline itself.

Script: [`wbfm/scripts/hardcoded_protocols/tests/integration_test.sh`](../wbfm/scripts/hardcoded_protocols/tests/integration_test.sh)

| Project (under `test_projects/`) | Test data (under `test_data/`) | What it covers |
|---|---|---|
| `freely_moving` | `freely_moving` | standard freely moving pipeline, plus behavior on the cluster |
| `immobilized` | `immobilized` | standard immobilized pipeline |
| `immobilized_reference` | `immobilized` | reference segmentation (`segmentation_type: reference_propagation`, see [immobilized reference segmentation](immobilized_reference_segmentation.md)) |
| `immobilized_reference_seed` | `immobilized` | the same, plus seed traces in step 4 |
| `immobilized_single_channel` | `immobilized_single_channel/worm3` | green only, 14 saved planes, production reference preset and seed traces ([#1211](https://github.com/Zimmer-lab/wbfm/issues/1211)) |
| `barlow` | `barlow` | Barlow tracking, plus behavior on the cluster |
| `nwb` | `nwb` | a project created from an NWB file |

The #1211 fixture is a copy of the green `*_worm3_g_Ch0` folder. Its original channel folder had no acquisition YAML.
The test copy includes a minimal `config.yaml` with the reported 20 ms exposure. The NDTiff index contains 20 complete
volumes of 14 planes and a final volume with four planes. A warning about the last volume is expected. Camera image
numbers advance by 15 per volume and timestamps by 300 ms, so one exposure per volume was discarded. Before submitting
jobs the script checks the channel mapping, plane counts, starting plane, exposure and volume interval.

## Before you start

- **The test runs the shared code checkout**, not your own clone. Project creation calls scripts in
  `/lisc/data/scratch/neurobiology/zimmer/wbfm/code/wbfm`, and the shared conda environment
  (`/lisc/data/scratch/neurobiology/zimmer/.conda/envs/wbfm`) imports `wbfm` from that checkout. To test a branch,
  check it out there. Everyone using the shared environment then runs that branch, so tell the lab and switch back
  to `dev` (or `main`) when you are done.
- **Only one test at a time.** The script deletes and recreates the projects in the shared
  `/lisc/data/scratch/neurobiology/zimmer/wbfm/test_projects/<project>/` folders. A second run started while the
  first is still going deletes the first run's projects.
- You need write access to `test_projects/` and read access to `test_data/` (both in
  `/lisc/data/scratch/neurobiology/zimmer/wbfm/`).

## Running it on the cluster

From a login node:

```bash
conda activate /lisc/data/scratch/neurobiology/zimmer/.conda/envs/wbfm/

cd /lisc/data/scratch/neurobiology/zimmer/wbfm/code/wbfm
git fetch
git checkout <branch-to-test>     # e.g. dev
git pull
git log --oneline -1              # note the commit you are testing

bash wbfm/scripts/hardcoded_protocols/tests/integration_test.sh
```

The script returns after a few minutes. It:

1. Deletes the previous test projects.
2. Creates new projects from the test data.
3. Copies the short-video SLURM profile (`alternative_project_defaults/short_video/cluster_config.yaml`, 1-hour jobs)
   and any test-specific configs into each project.
4. Submits one controller job per project (`sbatch`, named `<project>_traces` or `<project>_traces_and_behavior`).
   Each controller runs snakemake, which submits the pipeline steps as their own SLURM jobs.

SLURM emails you if a controller job fails and when it ends.

## Checking progress and results

```bash
squeue -u "$USER"
```

Each project's `snakemake/` folder holds the logs:

- `slurm-<jobid>.out`: the snakemake controller. It ends with `steps (100%) done` when the project finished.
- `log_snakemake_step-<jobid>.out`: one per pipeline step. Look here when a step failed.

The project's own `log/` folder has the detailed wbfm logs.

The test passed when every controller job finished without an error, i.e. each controller log ends with `100%`
done, and `sacct -u "$USER" -S today --format JobID,JobName,State` shows no `FAILED`, `TIMEOUT` or `OUT_OF_MEMORY`.

**Seed traces need a separate check.** Step 4 only logs a seed-trace failure (the other traces are still written), so
a finished job does not mean they ran. Check both projects after the jobs finish.

```bash
root=/lisc/data/scratch/neurobiology/zimmer/wbfm/test_projects
for P in "$root"/immobilized_reference_seed "$root"/immobilized_single_channel; do
    ls "$P"/*/4-traces/red_seed_traces.h5 "$P"/*/4-traces/green_seed_traces.h5
    ! grep -rl 'seed traces FAILED' "$P"/*/log
done
```

For the green-only fixture the two seed files should contain the same values. The last row comes from the
incomplete volume. Exclude it from quantitative analysis.

## Running it locally

`bash integration_test.sh -c` runs every step on the current machine, without SLURM, and skips behavior. The local
paths (`PARENT_PROJECT_DIR` and `CODE_DIR` at the top of the script) are set for one developer's machine: change them
to your own project folder and clone before using `-c`. The test data must be readable from your machine (e.g. the
cluster share mounted at `/lisc`).

Single-project local variants: `integration_test_immobilized_local.sh` and `integration_test_freely_moving_local.sh`
in the same folder.

## Adding a project

Add the folder name to `SUBFOLDERS` in the script. If the project uses existing test data under a different name,
map it to that data folder (as `immobilized_reference` does). Then add a section that copies the SLURM profile and
any test configs, and calls `run_all_projects_in_parent_folder.sh`. Test-specific configs live in
`wbfm/scripts/hardcoded_protocols/tests/<project>/`. Keep the test recordings short: the profile gives each step one
hour.

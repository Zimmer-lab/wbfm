import os

# The pipeline tests (wbfm/tests/pipeline_tests) run steps 1-4 in this project and write their outputs into it.
# Point WBFM_TEST_PROJECT at a fresh copy (e.g. unzipped from project_pytest.zip) to run them elsewhere.
project_path = os.environ.get(
    'WBFM_TEST_PROJECT', "/scratch/neurobiology/zimmer/fieseler/wbfm_projects/project_pytest/project_config.yaml")

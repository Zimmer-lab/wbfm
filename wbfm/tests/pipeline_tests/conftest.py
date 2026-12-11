import os

import pytest

from wbfm.tests.unit_tests.global_vars_for_tests import project_path


def pytest_collection_modifyitems(config, items):
    # Steps 1-4 run in order on a real project; skip them (not the installation check) where it is not available
    if os.path.exists(project_path):
        return
    skip = pytest.mark.skip(reason=f"Pipeline test project not found: {project_path} (set WBFM_TEST_PROJECT)")
    for item in items:
        if 'pipeline_tests' in str(item.fspath) and 'installation' not in item.fspath.basename:
            item.add_marker(skip)

"""
Site-specific template files (WBFM_NEW_PROJECT_DEFAULTS), e.g. the cluster_config.yaml and RUNME.sh of another cluster

The site folder holds only the files that differ; every other file must still come from the repo template.
"""
from pathlib import Path

import pytest

import wbfm
import wbfm.pipeline.project_initialization as project_initialization
import wbfm.utils.general.utils_filenames as utils_filenames
from wbfm.pipeline.project_initialization import build_project_structure
from wbfm.utils.projects.utils_project import refresh_snakemake_folder

WORKTREE_DEFAULTS = Path(wbfm.__file__).parent / 'new_project_defaults'
SITE_CLUSTER_CONFIG = "__default__:\n    partition: other_cluster\n"
SITE_RUNME = "#!/bin/bash\n# other cluster\n"


@pytest.fixture
def site_folder(tmp_path, monkeypatch):
    # By default the template is taken from the pip-installed package, which may be another checkout
    monkeypatch.setattr(project_initialization, 'get_location_of_new_project_defaults', lambda: str(WORKTREE_DEFAULTS))
    monkeypatch.setattr(utils_filenames, 'get_location_of_new_project_defaults', lambda: str(WORKTREE_DEFAULTS))
    folder = tmp_path / 'site_defaults'
    (folder / 'snakemake').mkdir(parents=True)
    (folder / 'snakemake' / 'cluster_config.yaml').write_text(SITE_CLUSTER_CONFIG)
    (folder / 'snakemake' / 'RUNME.sh').write_text(SITE_RUNME)
    monkeypatch.setenv('WBFM_NEW_PROJECT_DEFAULTS', str(folder))
    return folder


def _new_project(tmp_path):
    (tmp_path / 'projects').mkdir()
    _, project_dir = build_project_structure({'project_dir': str(tmp_path / 'projects')}, basename='worm1')
    return Path(project_dir)


def test_new_project_uses_site_files_over_repo_template(tmp_path, site_folder):
    project_dir = _new_project(tmp_path)
    assert (project_dir / 'snakemake' / 'cluster_config.yaml').read_text() == SITE_CLUSTER_CONFIG
    assert (project_dir / 'snakemake' / 'RUNME.sh').read_text() == SITE_RUNME
    # Files the site does not override come from the repo
    assert (project_dir / 'snakemake' / 'pipeline.smk').read_text() == \
        (WORKTREE_DEFAULTS / 'snakemake' / 'pipeline.smk').read_text()


def test_refresh_keeps_site_runme(tmp_path, site_folder):
    project_dir = _new_project(tmp_path)
    (project_dir / 'snakemake' / 'RUNME.sh').write_text('#!/bin/bash\n# outdated\n')
    refresh_snakemake_folder(project_dir, verbose=0)
    assert (project_dir / 'snakemake' / 'RUNME.sh').read_text() == SITE_RUNME


def test_missing_site_folder_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setenv('WBFM_NEW_PROJECT_DEFAULTS', str(tmp_path / 'does_not_exist'))
    with pytest.raises(FileNotFoundError, match='WBFM_NEW_PROJECT_DEFAULTS'):
        utils_filenames.get_project_template_file('snakemake/RUNME.sh')

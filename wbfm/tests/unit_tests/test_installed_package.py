"""Installed with pip (not "pip install -e"), the package must contain everything to create and run projects"""
import glob
import runpy
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]


def test_package_contains_all_files_for_projects(monkeypatch):
    if not (REPO / 'setup.py').exists():
        pytest.skip("This is already an installed package")
    # Reads the settings instead of building the package: the result of building depends on the installed plugins, e.g.
    # setuptools_scm adds all files in git
    settings = {}
    monkeypatch.setattr('setuptools.setup', lambda **kwargs: settings.update(kwargs))
    monkeypatch.chdir(REPO)
    runpy.run_path('setup.py')
    installed = {Path(f) for package, patterns in settings['package_data'].items() for pattern in patterns
                 for f in glob.glob(f"{package.replace('.', '/')}/{pattern}", recursive=True)}

    for folder in ('new_project_defaults', 'alternative_project_defaults', 'scripts/cluster', 'nn_checkpoints'):
        # Networks (.ckpt) and the state of snakemake are not part of the repository, but may be there
        files = {f for f in Path('wbfm', folder).rglob('*') if f.is_file() and f.suffix not in ('.py', '.pyc', '.ckpt')
                 and '.snakemake' not in f.parts}
        assert len(files) > 0
        assert files - installed == set()

import importlib

import pytest

# The packages the pipeline steps import; a broken or partial environment fails here first
CORE = ['wbfm', 'numpy', 'scipy', 'pandas', 'skimage', 'sacred', 'tifffile', 'zarr', 'h5py', 'cv2', 'snakemake']
GUI = ['napari']
NETWORKS = ['torch', 'tensorflow', 'stardist']


@pytest.mark.parametrize('module', CORE + GUI + NETWORKS)
def test_package_imports(module):
    importlib.import_module(module)

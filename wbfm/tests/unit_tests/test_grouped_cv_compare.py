"""
Grouped cross-validation comparison of the hierarchical behaviour models (quick DEBUG fit on one neuron).

Runs separately from the main suite: it needs pymc (a separate conda environment, not the wbfm one), the
hierarchical-modeling data on the lab's cluster storage, and several minutes. Opt in with
    WBFM_RUN_PYMC_TESTS=1 python -m pytest wbfm/tests/unit_tests/test_grouped_cv_compare.py
Note: utils_pymc_cv targets the pymc version of the original analysis; pymc >= 5.16 changed pm.Data (no `mutable`).
"""
import os

import pandas as pd
import pytest

if not os.environ.get('WBFM_RUN_PYMC_TESTS'):
    pytest.skip("pymc model comparison runs separately; set WBFM_RUN_PYMC_TESTS=1", allow_module_level=True)
pytest.importorskip('pymc')

MODELS = ['null', 'nonhierarchical', 'hierarchical_pca']


def test_grouped_cv_compare_ranks_the_models():
    from wbfm.utils.external.utils_pymc_cv import grouped_cv_compare
    from wbfm.utils.general.utils_hardcoded import get_hierarchical_modeling_dir

    data_dir = get_hierarchical_modeling_dir(gfp=False)
    fnames = [os.path.join(data_dir, name) for name in ('data.h5', 'data_backup.h5')]
    fname = next((f for f in fnames if os.path.exists(f)), None)
    if fname is None:
        pytest.skip(f"Hierarchical-modeling data not available: {data_dir}")
    Xy = pd.read_hdf(fname)

    df_cv_compare, cv_results = grouped_cv_compare(Xy, 'VB02', dataset_name='all', residual_mode='pca_global',
                                                   use_additional_eigenworms=True, models_to_compare=MODELS,
                                                   DEBUG=True)
    assert df_cv_compare is not None
    assert sorted(df_cv_compare.index) == sorted(MODELS)
    assert sorted(cv_results) == sorted(MODELS)
    # az.compare format: ranked by expected log predictive density
    assert {'rank', 'elpd_loo'} <= set(df_cv_compare.columns)
    assert df_cv_compare['elpd_loo'].is_monotonic_decreasing

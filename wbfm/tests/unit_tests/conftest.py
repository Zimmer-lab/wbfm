import pytest


@pytest.fixture(autouse=True)
def no_neuron_id_networks(monkeypatch):
    """
    The networks in the default config file only exist in the Zimmer lab: without this, step 4 would use them there, also
    for synthetic recordings. For the tests of this part see test_suggest_neuron_ids_pipeline.py
    """
    import importlib
    step_4 = importlib.import_module('wbfm.scripts.4-make_final_traces')
    monkeypatch.setattr(step_4, 'neuron_id_networks_path', lambda: None)

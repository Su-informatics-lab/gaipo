"""model_mogonet.seed: the seed of the model trained by graph_ai_model."""
import json

import numpy as np
import pytest

pytest.importorskip("torch")

from src import graph_ai  # noqa: E402
from src.graph_constructor import graph_construct  # noqa: E402
from src.processor import data_process  # noqa: E402
from tests.test_clinical_graph import study  # noqa: E402,F401  (fixture)

CKPT = "data/models/cbio/test_tumor/study1"


def _weights(root):
    model_dict, _ = graph_ai.load_model_bundle(root / CKPT)
    return model_dict["E1"].gc1.weight.detach().cpu().numpy().copy()


def test_seed_is_read_recorded_and_changes_the_model(study):
    root, write = study
    cfg = write(graph=False)
    data_process()
    graph_construct()

    graph_ai.graph_ai_model()                                  # no seed in the config: 1234, as before
    assert json.loads((root / CKPT / "metrics.json").read_text())["hyperparameters"]["seed"] == 1234
    default = _weights(root)

    cfg["model_mogonet"]["seed"] = 7
    write()
    graph_ai.graph_ai_model()
    assert json.loads((root / CKPT / "metrics.json").read_text())["hyperparameters"]["seed"] == 7
    seven = _weights(root)
    assert not np.allclose(default, seven)                     # another seed, another model

    graph_ai.graph_ai_model()                                  # same seed again: the same model
    assert np.allclose(seven, _weights(root))

    cfg["model_mogonet"]["seed"] = 1234
    write()
    graph_ai.graph_ai_model()
    assert np.allclose(default, _weights(root))                # an explicit 1234 reproduces the default


def test_device_names(capsys):
    """gpu is accepted as a name for cuda; a GPU this machine lacks falls back to cpu and says so."""
    dev = graph_ai._device_from_cfg
    assert dev({}) == "cpu" and dev({"device": "CPU"}) == "cpu"
    for name in ("gpu", "GPU", "cuda", "Cuda:0", "mps"):
        got = dev({"device": name})
        assert got in ("cpu", "cuda", "cuda:0", "mps")
        if got == "cpu":
            assert "using cpu" in capsys.readouterr().out
    if not graph_ai.torch.cuda.is_available():
        assert dev({"device": "GPU"}) == "cpu"
    with pytest.raises(ValueError, match="not a device"):
        dev({"device": "tpu"})


def test_gcn_hidden_needs_three_layer_sizes():
    assert graph_ai._gcn_hidden({}) == (400, 400, 200) and graph_ai._gcn_hidden({"gcn_hidden": [64, 32, 16]}) == (64, 32, 16)
    for bad in ([400, 200], [400, 400, 200, 100], 400, [400, 0, 200]):
        with pytest.raises(ValueError, match="three positive layer sizes"):
            graph_ai._gcn_hidden({"gcn_hidden": bad})

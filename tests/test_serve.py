"""Contract test for the inference service's preprocessing + prediction path.

No sockets: we drive ``serve.predict`` directly. The decisive guarantee is that
the server's pixel handling (raw [0,1] grayscale -> MNIST normalization ->
inference) reproduces exactly what the training-time dataset pipeline feeds the
model, so a browser upload is scored identically to a dataset sample.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from mapnet.targets import CNN2, param_spec
from mapnet.mapping import MappingNetwork
from mapnet.checkpoint import MappingInference
from mapnet.data import load_mnist, _MNIST_MEAN, _MNIST_STD

import serve  # noqa: E402  (needs sys.path tweak above)


def _install_model():
    net = CNN2(num_classes=10, in_channels=1).freeze()
    mn = MappingNetwork(param_spec(net), latent_dim=128, seed=0)
    infer = MappingInference(net, mn, device="cpu")
    infer.meta = {"target": "cnn2", "latent_dim": 128, "seed": 0,
                  "format": "compact", "test_acc": None}
    serve.INFER = infer
    return infer


def _real_test_image():
    root = os.path.join(os.path.dirname(__file__), "..", "data")
    _, test_ds = load_mnist(root=root)
    img = test_ds.images[0]              # uint8 (28,28)
    raw = (img.float() / 255.0)          # [0,1], white-on-black (MNIST orientation)
    return raw, int(test_ds.labels[0])


def test_predict_returns_wellformed_result():
    _install_model()
    raw, _ = _real_test_image()
    res = serve.predict(raw.flatten().tolist())

    assert set(res) == {"prediction", "confidence", "probabilities"}
    assert 0 <= res["prediction"] <= 9
    assert len(res["probabilities"]) == 10
    assert abs(sum(res["probabilities"]) - 1.0) < 1e-4
    # confidence is the probability of the argmax class
    assert res["confidence"] == max(res["probabilities"])
    assert res["prediction"] == max(range(10), key=lambda i: res["probabilities"][i])


def test_server_preprocessing_matches_dataset_pipeline():
    infer = _install_model()
    raw, _ = _real_test_image()

    # server path: raw pixels in, normalization done inside serve.predict
    server_probs = torch.tensor(serve.predict(raw.flatten().tolist())["probabilities"])

    # dataset path: normalize exactly as MNISTArrays.__getitem__ does
    x = ((raw - _MNIST_MEAN) / _MNIST_STD).reshape(1, 1, 28, 28)
    ref_probs = infer.predict_proba(x)[0]

    assert torch.allclose(server_probs, ref_probs, atol=1e-5)


def test_bad_pixel_length_is_rejected_by_predict_contract():
    _install_model()
    # the handler validates length == 784; predict assumes it. Confirm a wrong
    # length raises rather than silently mis-shaping.
    try:
        serve.predict([0.0] * 100)
    except RuntimeError:
        return
    raise AssertionError("predict should fail on non-784 input")

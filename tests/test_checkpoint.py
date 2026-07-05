"""Tests for checkpoint save/load and online inference.

The decisive guarantees:
  * a loaded checkpoint reproduces the in-memory model's generated weights,
  * the compact format (which regenerates the fixed W from ``seed``) is
    numerically identical to the full format,
  * MappingInference produces the same logits as the training-time path.
"""
import torch

from mapnet.targets import CNN2, param_spec
from mapnet.mapping import MappingNetwork
from mapnet.checkpoint import save_checkpoint, load_checkpoint, MappingInference


def _trained_like_mapping(seed=0, latent_dim=128):
    """A MappingNetwork with non-default learned params (as after training)."""
    net = CNN2(num_classes=10, in_channels=1).freeze()
    mn = MappingNetwork(param_spec(net), latent_dim=latent_dim, seed=seed)
    with torch.no_grad():  # perturb so latent/gain/bias differ from init
        mn.latent.add_(torch.randn_like(mn.latent) * 0.5)
        mn.gain.mul_(1.3)
        mn.bias.add_(0.02)
    return net, mn


def test_full_roundtrip_reproduces_weights(tmp_path):
    net, mn = _trained_like_mapping()
    theta0 = {k: v.clone() for k, v in mn.generate().items()}

    path = str(tmp_path / "full.pt")
    meta = save_checkpoint(path, net, mn, fmt="full", meta={"test_acc": 0.97})
    assert meta["format"] == "full"

    _, mn2, loaded_meta = load_checkpoint(path)
    theta1 = mn2.generate()
    assert loaded_meta["test_acc"] == 0.97
    for k in theta0:
        assert torch.allclose(theta0[k], theta1[k], atol=1e-6), k


def test_compact_roundtrip_reproduces_weights(tmp_path):
    net, mn = _trained_like_mapping(seed=7)
    theta0 = {k: v.clone() for k, v in mn.generate().items()}

    path = str(tmp_path / "compact.pt")
    save_checkpoint(path, net, mn, fmt="compact")
    _, mn2, meta = load_checkpoint(path)

    assert meta["format"] == "compact"
    theta1 = mn2.generate()
    for k in theta0:
        assert torch.allclose(theta0[k], theta1[k], atol=1e-6), k


def test_full_and_compact_are_identical(tmp_path):
    # Both formats must reconstruct the SAME model bit-for-bit (W from seed).
    net, mn = _trained_like_mapping(seed=3)
    full = str(tmp_path / "f.pt")
    compact = str(tmp_path / "c.pt")
    save_checkpoint(full, net, mn, fmt="full")
    save_checkpoint(compact, net, mn, fmt="compact")

    inf_full = MappingInference.from_checkpoint(full)
    inf_compact = MappingInference.from_checkpoint(compact)

    for k in inf_full.theta:
        assert torch.allclose(inf_full.theta[k], inf_compact.theta[k], atol=1e-6), k

    x = torch.randn(16, 1, 28, 28)
    assert torch.allclose(inf_full.logits(x), inf_compact.logits(x), atol=1e-5)


def test_compact_requires_seed(tmp_path):
    # Without a seed, W is unreproducible, so compact save must refuse.
    net = CNN2(num_classes=10, in_channels=1).freeze()
    mn = MappingNetwork(param_spec(net), latent_dim=64, seed=None)
    try:
        save_checkpoint(str(tmp_path / "x.pt"), net, mn, fmt="compact")
    except ValueError:
        return
    raise AssertionError("compact save should raise ValueError when seed is None")


def test_inference_matches_functional_forward(tmp_path):
    net, mn = _trained_like_mapping(seed=1)
    path = str(tmp_path / "full.pt")
    save_checkpoint(path, net, mn, fmt="full")

    infer = MappingInference.from_checkpoint(path)
    x = torch.randn(8, 1, 28, 28)
    # reference: generate weights then functional_call, as in training
    ref = net.functional_forward(mn.generate(), x)
    assert torch.allclose(infer.logits(x), ref, atol=1e-5)
    assert infer.predict(x).shape == (8,)
    assert torch.allclose(infer.predict_proba(x).sum(1), torch.ones(8), atol=1e-5)

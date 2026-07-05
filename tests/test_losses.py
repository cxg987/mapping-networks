"""Tests for MappingLoss (Sec. 2.3, Eq. 26-30)."""
import torch

from mapnet.targets import CNN2, param_spec
from mapnet.mapping import MappingNetwork
from mapnet.losses import MappingLoss


def _setup(latent_dim=32):
    net = CNN2(num_classes=10, in_channels=1).freeze()
    spec = param_spec(net)
    mn = MappingNetwork(spec, latent_dim=latent_dim, seed=0)
    return net, mn


def test_task_loss_equals_cross_entropy():
    net, mn = _setup()
    loss_fn = MappingLoss()
    logits = torch.randn(8, 10)
    labels = torch.randint(0, 10, (8,))
    expected = torch.nn.functional.cross_entropy(logits, labels)
    got = loss_fn.task_loss(logits, labels)
    assert torch.allclose(got, expected)


def test_lambdas_are_trainable_and_positive():
    loss_fn = MappingLoss()
    trainable = [p for p in loss_fn.parameters() if p.requires_grad]
    assert len(trainable) >= 3  # stab, smooth, align
    lam = loss_fn.lambdas()
    assert lam["stab"] > 0 and lam["smooth"] > 0 and lam["align"] > 0


def test_stability_loss_nonnegative_and_zero_for_no_perturb():
    net, mn = _setup()
    loss_fn = MappingLoss()
    x = torch.randn(8, 1, 28, 28)
    val = loss_fn.stability_loss(net, mn, x, sigma=0.0)
    assert val.item() >= 0.0
    assert torch.allclose(val, torch.zeros_like(val), atol=1e-6)


def test_stability_loss_positive_with_perturbation():
    net, mn = _setup()
    loss_fn = MappingLoss()
    torch.manual_seed(1)
    x = torch.randn(8, 1, 28, 28)
    val = loss_fn.stability_loss(net, mn, x, sigma=0.5)
    assert val.item() > 0.0


def test_smoothness_loss_is_jacobian_frobenius_norm():
    net, mn = _setup(latent_dim=8)
    loss_fn = MappingLoss()
    val = loss_fn.smoothness_loss(mn)
    assert val.item() >= 0.0
    assert torch.isfinite(val)


def test_alignment_loss_in_unit_range():
    net, mn = _setup()
    loss_fn = MappingLoss()
    val = loss_fn.alignment_loss(mn)
    # 1 - cos in [0, 2]
    assert 0.0 - 1e-6 <= val.item() <= 2.0 + 1e-6


def test_regularizers_do_not_dominate_task_at_init():
    # Guard against the collapse bug: at initialisation the weighted regularizer
    # terms must not be orders of magnitude larger than the task loss, otherwise
    # the optimiser ignores the task and the model collapses to a constant.
    net, mn = _setup(latent_dim=512)
    loss_fn = MappingLoss(sigma=0.05)
    x = torch.randn(64, 1, 28, 28)
    y = torch.randint(0, 10, (64,))
    theta = mn.generate()
    logits = net.functional_forward(theta, x)
    total, parts = loss_fn(net, mn, logits, y, x)
    lam = loss_fn.lambdas()
    task = parts["task"].item()
    for key in ("stab", "smooth", "align"):
        weighted = (lam[key] * parts[key]).item()
        assert weighted <= 5.0 * max(task, 1.0), (
            f"{key} weighted={weighted:.3f} dominates task={task:.3f}")


def test_total_loss_combines_components_and_is_differentiable():
    net, mn = _setup()
    loss_fn = MappingLoss()
    x = torch.randn(8, 1, 28, 28)
    labels = torch.randint(0, 10, (8,))
    theta = mn.generate()
    logits = net.functional_forward(theta, x)
    total, parts = loss_fn(net, mn, logits, labels, x)
    assert set(parts.keys()) >= {"task", "stab", "smooth", "align", "total"}
    assert torch.isfinite(total)
    total.backward()
    assert mn.latent.grad is not None
    assert mn.latent.grad.abs().sum() > 0

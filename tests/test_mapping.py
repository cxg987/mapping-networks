"""Tests for the MappingNetwork core.

The MappingNetwork:
  - holds a trainable latent vector z of dim d,
  - holds FIXED orthogonally-initialised mapping weights (buffers, not params),
  - modulates those fixed weights by z (Eq. 20/21) and projects to theta-hat,
  - slices+reshapes theta-hat into a param dict matching the target spec,
  - exposes ONLY the latent (and modulation scale, lambdas live in the loss) as
    trainable parameters, so trainable-param-count << target P.
"""
import torch

from mapnet.targets import CNN2, param_spec, num_params
from mapnet.mapping import MappingNetwork


def _net_and_spec():
    net = CNN2(num_classes=10, in_channels=1).freeze()
    return net, param_spec(net)


def test_generate_returns_dict_matching_spec():
    net, spec = _net_and_spec()
    mn = MappingNetwork(spec, latent_dim=64, seed=0)
    theta = mn.generate()
    assert set(theta.keys()) == {name for name, _ in spec}
    for name, shape in spec:
        assert theta[name].shape == shape


def test_mapping_weights_are_fixed_not_trainable():
    net, spec = _net_and_spec()
    mn = MappingNetwork(spec, latent_dim=64, seed=0)
    # the big projection matrix must be a buffer (no grad), not a Parameter
    trainable = {n for n, p in mn.named_parameters() if p.requires_grad}
    # latent must be trainable
    assert any("latent" in n or "z" in n for n in trainable)
    # total trainable count must be tiny relative to target P
    n_trainable = sum(p.numel() for p in mn.parameters() if p.requires_grad)
    assert n_trainable < num_params(net) // 10  # >10x fewer


def test_trainable_param_count_is_small():
    net, spec = _net_and_spec()
    d = 64
    mn = MappingNetwork(spec, latent_dim=d, seed=0)
    n_trainable = sum(p.numel() for p in mn.parameters() if p.requires_grad)
    # latent (d) + a small modulation scalar/vector; allow some overhead but
    # must be on the order of a few times d, never the target P.
    assert n_trainable <= 4 * d + 10


def test_changing_latent_changes_output():
    net, spec = _net_and_spec()
    mn = MappingNetwork(spec, latent_dim=64, seed=0)
    theta0 = {k: v.clone() for k, v in mn.generate().items()}
    with torch.no_grad():
        mn.latent.add_(1.0)
    theta1 = mn.generate()
    # at least one tensor must differ
    diffs = [not torch.allclose(theta0[k], theta1[k]) for k in theta0]
    assert any(diffs)


def test_gradient_flows_to_latent_only():
    net, spec = _net_and_spec()
    mn = MappingNetwork(spec, latent_dim=64, seed=0)
    x = torch.randn(8, 1, 28, 28)
    theta = mn.generate()
    y = net.functional_forward(theta, x)
    loss = y.pow(2).mean()
    loss.backward()
    # latent receives gradient
    assert mn.latent.grad is not None
    assert torch.isfinite(mn.latent.grad).all()
    assert mn.latent.grad.abs().sum() > 0
    # target network's own params received no gradient (they are frozen)
    for p in net.parameters():
        assert p.grad is None


def test_generate_is_differentiable_graph_node():
    # generated params must be non-leaf tensors carrying grad_fn
    net, spec = _net_and_spec()
    mn = MappingNetwork(spec, latent_dim=32, seed=0)
    theta = mn.generate()
    for name, t in theta.items():
        assert t.requires_grad
        assert t.grad_fn is not None  # produced by an op, not a leaf


def test_generated_weights_are_zero_mean_per_layer():
    # Root-cause guard: a degenerate DC-offset modulation produced all-positive
    # weights clustered far from zero. Generated weight tensors (not biases)
    # must be approximately zero-mean, like real trained weights.
    net, spec = _net_and_spec()
    mn = MappingNetwork(spec, latent_dim=128, seed=0)
    theta = mn.generate()
    for name, shape in spec:
        if "weight" in name and len(shape) >= 2:  # conv/linear weight tensors
            t = theta[name]
            # mean must be small relative to std (not a big positive DC blob)
            assert t.mean().abs() < 0.5 * t.std() + 1e-6, (
                f"{name}: mean={t.mean():.4f} std={t.std():.4f}")


def test_generated_weights_have_reasonable_scale_per_layer():
    # Each layer's generated weights should sit near a fan-in init scale, not a
    # tiny ~0.007 blob that cannot drive useful features.
    net, spec = _net_and_spec()
    mn = MappingNetwork(spec, latent_dim=128, seed=0)
    theta = mn.generate()
    for name, shape in spec:
        if "weight" in name and len(shape) >= 2:
            std = theta[name].std().item()
            assert 1e-2 < std < 2.0, f"{name}: std={std}"


def test_can_overfit_single_batch():
    # The decisive behavioural test: the mapping network must be expressive
    # enough to drive a frozen target to high train accuracy on one batch.
    import torch.nn.functional as F

    torch.manual_seed(0)
    net, spec = _net_and_spec()
    mn = MappingNetwork(spec, latent_dim=2048, seed=0)
    x = torch.randn(64, 1, 28, 28)
    y = torch.randint(0, 10, (64,))
    opt = torch.optim.Adam([p for p in mn.parameters() if p.requires_grad], lr=1e-2)
    acc = 0.0
    for _ in range(400):
        opt.zero_grad()
        logits = net.functional_forward(mn.generate(), x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        opt.step()
        acc = (logits.argmax(1) == y).float().mean().item()
    assert acc > 0.9, f"failed to overfit batch, acc={acc}"

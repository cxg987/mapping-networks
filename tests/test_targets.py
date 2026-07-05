"""Tests for stateless target networks.

The target network must:
  - be a normal nn.Module that defines an architecture,
  - expose an ordered spec of (name, shape) for every parameter,
  - run a forward pass when parameters are supplied externally (functional_call),
  - NOT be the thing we train (the mapping network supplies its weights).
"""
import torch

from mapnet.targets import CNN1, param_spec, num_params


def test_param_spec_is_ordered_list_of_name_shape():
    net = CNN1(num_classes=10, in_channels=1)
    spec = param_spec(net)
    # spec is a list of (name, torch.Size)
    assert isinstance(spec, list)
    assert len(spec) > 0
    for name, shape in spec:
        assert isinstance(name, str)
        assert isinstance(shape, torch.Size)
    # names must match the module's own named_parameters, in the same order
    expected = [(n, p.shape) for n, p in net.named_parameters()]
    assert spec == expected


def test_num_params_matches_sum_of_spec():
    net = CNN1(num_classes=10, in_channels=1)
    spec = param_spec(net)
    total = sum(int(torch.tensor(list(shape)).prod()) if len(shape) else 1
                for _, shape in spec)
    assert num_params(net) == total


def test_forward_with_injected_params_runs_and_shapes_match():
    net = CNN1(num_classes=10, in_channels=1)
    spec = param_spec(net)
    # build an external param dict of the right shapes (random)
    theta = {name: torch.randn(shape) for name, shape in spec}
    x = torch.randn(4, 1, 28, 28)
    y = net.functional_forward(theta, x)
    assert y.shape == (4, 10)


def test_injected_params_drive_output_not_internal_params():
    # Two different injected param sets must give different outputs,
    # proving the forward uses the injected params, not internal state.
    net = CNN1(num_classes=10, in_channels=1)
    spec = param_spec(net)
    x = torch.randn(2, 1, 28, 28)
    theta_a = {n: torch.randn(s) for n, s in spec}
    theta_b = {n: torch.randn(s) for n, s in spec}
    ya = net.functional_forward(theta_a, x)
    yb = net.functional_forward(theta_b, x)
    assert not torch.allclose(ya, yb)

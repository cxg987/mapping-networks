"""Tests for the SLVT training loop (Sec. 2.4.1)."""
import torch

from mapnet.targets import CNN2, param_spec, num_params
from mapnet.mapping import MappingNetwork
from mapnet.losses import MappingLoss
from mapnet.train import SLVTTrainer


def test_trainer_only_optimizes_mapping_params_not_target():
    net = CNN2(num_classes=10, in_channels=1).freeze()
    mn = MappingNetwork(param_spec(net), latent_dim=32, seed=0)
    loss_fn = MappingLoss()
    trainer = SLVTTrainer(net, mn, loss_fn, lr=1e-2)

    target_before = [p.clone() for p in net.parameters()]
    x = torch.randn(16, 1, 28, 28)
    y = torch.randint(0, 10, (16,))
    trainer.step(x, y)
    # target params unchanged (frozen)
    for a, b in zip(target_before, net.parameters()):
        assert torch.equal(a, b)


def test_training_reduces_task_loss_on_a_fixed_batch():
    # Overfit a single batch: the mapping network must be able to drive the
    # task loss down, proving the latent->params->forward->loss path trains.
    torch.manual_seed(0)
    net = CNN2(num_classes=10, in_channels=1).freeze()
    mn = MappingNetwork(param_spec(net), latent_dim=128, seed=0)
    loss_fn = MappingLoss()
    trainer = SLVTTrainer(net, mn, loss_fn, lr=5e-3)

    x = torch.randn(32, 1, 28, 28)
    y = torch.randint(0, 10, (32,))

    first = trainer.step(x, y)["task"].item()
    for _ in range(40):
        last = trainer.step(x, y)["task"].item()
    assert last < first  # task loss decreased


def test_trainer_reports_trainable_param_count_below_target():
    net = CNN2(num_classes=10, in_channels=1).freeze()
    mn = MappingNetwork(param_spec(net), latent_dim=64, seed=0)
    loss_fn = MappingLoss()
    trainer = SLVTTrainer(net, mn, loss_fn, lr=1e-2)
    assert trainer.trainable_params() < num_params(net)
    # the headline claim: orders of magnitude fewer
    assert trainer.trainable_params() * 10 < num_params(net)

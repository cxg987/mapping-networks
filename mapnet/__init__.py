"""Mapping Networks: meta-parametrization that generates a frozen target
network's weights from a small trainable latent vector.

Reference: Sen & Mukherjee, "Mapping Networks" (arXiv:2602.19134v1).
"""
from mapnet.targets import CNN1, CNN2, param_spec, num_params
from mapnet.mapping import MappingNetwork
from mapnet.losses import MappingLoss
from mapnet.train import SLVTTrainer
from mapnet.checkpoint import (
    save_checkpoint,
    load_checkpoint,
    MappingInference,
)

__all__ = [
    "CNN1", "CNN2", "param_spec", "num_params",
    "MappingNetwork", "MappingLoss", "SLVTTrainer",
    "save_checkpoint", "load_checkpoint", "MappingInference",
]

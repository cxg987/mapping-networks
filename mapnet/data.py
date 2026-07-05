"""Torchvision-free MNIST / Fashion-MNIST loading.

Parses the standard IDX (ubyte) files, optionally gzip-compressed, into tensors
and wraps them in a Dataset with the usual (mean=0.1307, std=0.3081)
normalisation used for MNIST.
"""
from __future__ import annotations

import gzip
import os
import struct
import urllib.request

import torch
from torch.utils.data import Dataset

_MNIST_MEAN, _MNIST_STD = 0.1307, 0.3081


def _maybe_gunzip(raw: bytes) -> bytes:
    if raw[:2] == b"\x1f\x8b":  # gzip magic
        return gzip.decompress(raw)
    return raw


def parse_idx_images(raw: bytes) -> torch.Tensor:
    raw = _maybe_gunzip(raw)
    magic, n, h, w = struct.unpack(">IIII", raw[:16])
    assert magic == 2051, f"bad image magic {magic}"
    data = torch.frombuffer(bytearray(raw[16:]), dtype=torch.uint8)
    return data.reshape(n, h, w).clone()


def parse_idx_labels(raw: bytes) -> torch.Tensor:
    raw = _maybe_gunzip(raw)
    magic, n = struct.unpack(">II", raw[:8])
    assert magic == 2049, f"bad label magic {magic}"
    data = torch.frombuffer(bytearray(raw[8:]), dtype=torch.uint8)
    return data.reshape(n).clone()


class MNISTArrays(Dataset):
    def __init__(self, images: torch.Tensor, labels: torch.Tensor,
                 mean: float = _MNIST_MEAN, std: float = _MNIST_STD):
        self.images = images
        self.labels = labels.long()
        self.mean, self.std = mean, std

    def __len__(self) -> int:
        return self.images.shape[0]

    def __getitem__(self, i):
        x = self.images[i].float().div_(255.0)
        x = (x - self.mean) / self.std
        return x.unsqueeze(0), self.labels[i]


_MIRRORS = {
    "mnist": "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "fmnist": "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
}
_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def _download(url: str, dest: str) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    with open(dest, "wb") as f:
        f.write(data)


def load_mnist(root: str = "./data", dataset: str = "mnist"):
    """Return (train_ds, test_ds), downloading the IDX files if absent."""
    base = _MIRRORS[dataset]
    d = os.path.join(root, dataset)
    os.makedirs(d, exist_ok=True)
    blobs = {}
    for key, fname in _FILES.items():
        path = os.path.join(d, fname)
        if not os.path.exists(path):
            _download(base + fname, path)
        with open(path, "rb") as f:
            blobs[key] = f.read()
    train = MNISTArrays(parse_idx_images(blobs["train_images"]),
                        parse_idx_labels(blobs["train_labels"]))
    test = MNISTArrays(parse_idx_images(blobs["test_images"]),
                       parse_idx_labels(blobs["test_labels"]))
    return train, test

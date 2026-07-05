"""Tests for the torchvision-free MNIST loader."""
import struct
import gzip
import io

import torch

from mapnet.data import parse_idx_images, parse_idx_labels, MNISTArrays


def _make_idx_images(arr):
    # arr: (N, H, W) uint8 numpy-like via torch
    n, h, w = arr.shape
    buf = struct.pack(">IIII", 2051, n, h, w) + bytes(arr.flatten().tolist())
    return buf


def _make_idx_labels(labels):
    buf = struct.pack(">II", 2049, len(labels)) + bytes(list(labels))
    return buf


def test_parse_idx_images_roundtrip():
    arr = torch.arange(2 * 3 * 4, dtype=torch.uint8).reshape(2, 3, 4)
    raw = _make_idx_images(arr)
    out = parse_idx_images(raw)
    assert out.shape == (2, 3, 4)
    assert torch.equal(out, arr)


def test_parse_idx_labels_roundtrip():
    labels = [0, 5, 9, 3]
    raw = _make_idx_labels(labels)
    out = parse_idx_labels(raw)
    assert out.tolist() == labels


def test_parse_handles_gzip():
    labels = [1, 2, 3]
    raw = gzip.compress(_make_idx_labels(labels))
    out = parse_idx_labels(raw)
    assert out.tolist() == labels


def test_mnistarrays_normalizes_and_shapes():
    imgs = torch.randint(0, 256, (10, 28, 28), dtype=torch.uint8)
    labels = torch.randint(0, 10, (10,), dtype=torch.uint8)
    ds = MNISTArrays(imgs, labels)
    x, y = ds[0]
    assert x.shape == (1, 28, 28)
    assert x.dtype == torch.float32
    # standardized with mean 0.1307, std 0.3081 -> pixels in [0,1] map to ~[-0.42, 2.82]
    assert -0.5 <= x.min() and x.max() <= 2.9
    assert isinstance(y.item(), int)
    assert len(ds) == 10

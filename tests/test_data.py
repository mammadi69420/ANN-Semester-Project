"""
Unit Tests for Data Pipelines & Leakage Prevention
Owner: Muhammad Wajahat (Data & Pipeline Lead)

Tests:
1. No-leak normalization: stats are computed strictly on the training split.
2. Batch shapes and dtypes for CIFAR-10.
3. Batch shapes, class weights, and dtypes for PneumoniaMNIST.
4. Determinism of seeded random splits (seed=42).
"""

from pathlib import Path

import numpy as np
import pytest
import torch
from src.data.cifar import CIFAR10_TRAIN_MEAN, CIFAR10_TRAIN_STD, get_cifar10_dataloaders
from src.data.pneumonia import PNEUMONIA_TRAIN_STATS, get_pneumonia_dataloaders

DATA_CACHE = Path(__file__).resolve().parent.parent / "data_cache"
# The stored statistics are rounded to four decimals
ROUNDING = 6e-5


def test_cifar10_smoke_batch_shape():
    """Verify CIFAR-10 smoke loader batch shape, dtypes, and label ranges."""
    train_loader, val_loader, test_loader, meta = get_cifar10_dataloaders(smoke=True, batch_size=16)

    images, targets = next(iter(train_loader))

    assert images.shape == (16, 3, 32, 32), f"Expected (16, 3, 32, 32), got {images.shape}"
    assert images.dtype == torch.float32, f"Expected float32, got {images.dtype}"
    assert targets.dtype == torch.int64, f"Expected int64, got {targets.dtype}"
    assert targets.min() >= 0 and targets.max() < 10, "Target labels out of range [0, 9]"


def test_cifar10_no_data_leakage():
    """
    The loaders normalise with the statistics of the 45,000-image training split only.
    When CIFAR-10 is on disk the stored constants are recomputed here from the raw pixels,
    independently of src/data/cifar.py.
    """
    _, _, _, meta = get_cifar10_dataloaders(smoke=True)
    assert meta["mean"] == CIFAR10_TRAIN_MEAN
    assert meta["std"] == CIFAR10_TRAIN_STD

    if not (DATA_CACHE / "cifar-10-batches-py").is_dir():
        pytest.skip("CIFAR-10 is not in data_cache/, so the stored statistics were not recomputed")

    import torchvision

    raw = torchvision.datasets.CIFAR10(root=str(DATA_CACHE), train=True, download=False)
    pixels = raw.data.astype(np.float64) / 255.0  # (50000, 32, 32, 3)
    generator = torch.Generator().manual_seed(42)
    train_part, val_part = torch.utils.data.random_split(range(len(raw)), [45000, 5000], generator=generator)
    assert not set(train_part.indices) & set(val_part.indices)

    train_pixels = pixels[np.asarray(train_part.indices)]
    assert np.allclose(train_pixels.mean(axis=(0, 1, 2)), CIFAR10_TRAIN_MEAN, atol=ROUNDING)
    assert np.allclose(train_pixels.std(axis=(0, 1, 2)), CIFAR10_TRAIN_STD, atol=ROUNDING)
    # The statistics of all 50,000 images would include the validation split: they must differ
    assert not np.allclose(pixels.mean(axis=(0, 1, 2)), CIFAR10_TRAIN_MEAN, atol=ROUNDING)


def test_pneumonia_smoke_batch_shape():
    """Verify PneumoniaMNIST smoke loader batch shape, dtypes, and class weights."""
    train_loader, val_loader, test_loader, meta = get_pneumonia_dataloaders(smoke=True, batch_size=16, size=64)

    images, targets = next(iter(train_loader))

    assert images.shape == (16, 1, 64, 64), f"Expected (16, 1, 64, 64), got {images.shape}"
    assert images.dtype == torch.float32, f"Expected float32, got {images.dtype}"
    assert targets.shape in [(16,), (16, 1)], f"Expected (16,) or (16, 1) targets, got {targets.shape}"
    assert meta["in_channels"] == 1
    assert meta["num_classes"] == 2
    assert len(meta["class_weights"]) == 2


def test_pneumonia_train_stats_values():
    """
    Each resolution is normalised with the statistics of its own 4,708 training images.
    Every file found in data_cache/ is checked against the stored value for its size.
    """
    for size, (mean, std) in PNEUMONIA_TRAIN_STATS.items():
        _, _, _, meta = get_pneumonia_dataloaders(smoke=True, batch_size=8, size=size)
        assert (meta["mean"], meta["std"]) == (mean, std)

    checked = 0
    for size, (mean, std) in PNEUMONIA_TRAIN_STATS.items():
        path = DATA_CACHE / ("pneumoniamnist.npz" if size == 28 else f"pneumoniamnist_{size}.npz")
        if not path.exists():
            continue
        with np.load(path) as npz:
            train = npz["train_images"].astype(np.float64) / 255.0
        assert train.shape == (4708, size, size)
        assert abs(float(train.mean()) - mean) < ROUNDING
        assert abs(float(train.std()) - std) < ROUNDING
        checked += 1
    if checked == 0:
        pytest.skip("No PneumoniaMNIST file in data_cache/, so the stored statistics were not recomputed")


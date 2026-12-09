"""
Unit Tests for DenseNet Models
Owner: Mohammad Abdul Rehman (Team & Paper Lead)

Tests:
1. DenseNet forward output shape on small_input (CIFAR-10) and ImageNet stem.
2. Channel growth formula: C_in(l) = k0 + (l - 1) * k.
3. Transition compression: out_channels = floor(theta * m).
4. Bottleneck layer output shape and channels.
5. SimpleCNN and ResNet-56 baselines output shapes.
"""

import math
import pytest
import torch
import torch.nn as nn

from src.models.dense_layer import _DenseLayer
from src.models.dense_block import _DenseBlock
from src.models.transition import _Transition
from src.models.densenet import (
    DenseNet,
    densenet40_cifar,
    densenet_bc_100_cifar,
    densenet121_custom,
)
from src.models.resnet_cifar import resnet56_cifar
from src.models.simple_cnn import SimpleCNN
from src.models.pretrained import get_pretrained_densenet121


def test_dense_layer_shapes_standard():
    """Verify standard _DenseLayer without bottleneck produces exactly growth_rate channels."""
    in_channels = 16
    growth_rate = 12
    layer = _DenseLayer(in_channels=in_channels, growth_rate=growth_rate, bottleneck=False)

    x = torch.randn(2, in_channels, 32, 32)
    out = layer(x)

    assert out.shape == (2, growth_rate, 32, 32), (
        f"Expected shape (2, {growth_rate}, 32, 32), got {out.shape}"
    )


def test_dense_layer_shapes_bottleneck():
    """Verify DenseNet-B bottleneck layer produces exactly growth_rate channels."""
    in_channels = 24
    growth_rate = 12
    layer = _DenseLayer(in_channels=in_channels, growth_rate=growth_rate, bottleneck=True)

    x = torch.randn(2, in_channels, 32, 32)
    out = layer(x)

    assert out.shape == (2, growth_rate, 32, 32), (
        f"Expected bottleneck shape (2, {growth_rate}, 32, 32), got {out.shape}"
    )


def test_dense_block_channel_growth():
    """Verify channel growth formula: C_out = k0 + L * k."""
    k0 = 16
    k = 12
    L = 6
    block = _DenseBlock(num_layers=L, in_channels=k0, growth_rate=k, bottleneck=False)

    assert block.out_channels == k0 + L * k, (
        f"Expected out_channels={k0 + L * k}, got {block.out_channels}"
    )

    x = torch.randn(2, k0, 32, 32)
    out = block(x)

    expected_shape = (2, k0 + L * k, 32, 32)
    assert out.shape == expected_shape, f"Expected {expected_shape}, got {out.shape}"


def test_transition_compression_theta():
    """Verify transition layer channel compression: floor(theta * m) and spatial downsampling."""
    in_channels = 100
    thetas = [0.5, 0.75, 1.0]

    for theta in thetas:
        expected_out = int(math.floor(in_channels * theta))
        trans = _Transition(in_channels=in_channels, theta=theta)

        assert trans.out_channels == expected_out, (
            f"For theta={theta}, expected {expected_out}, got {trans.out_channels}"
        )

        x = torch.randn(2, in_channels, 32, 32)
        out = trans(x)

        expected_shape = (2, expected_out, 16, 16)
        assert out.shape == expected_shape, (
            f"Expected transition output {expected_shape}, got {out.shape}"
        )


def test_densenet40_forward():
    """Verify end-to-end forward pass of DenseNet-40 on CIFAR-10 input."""
    model = densenet40_cifar(growth_rate=12, num_classes=10, in_channels=3)
    x = torch.randn(2, 3, 32, 32)
    logits = model(x)

    assert logits.shape == (2, 10), f"Expected logits shape (2, 10), got {logits.shape}"


def test_densenet_bc_100_forward():
    """Verify end-to-end forward pass of DenseNet-BC-100 on CIFAR-10 input."""
    model = densenet_bc_100_cifar(growth_rate=12, num_classes=10, in_channels=3)
    x = torch.randn(2, 3, 32, 32)
    logits = model(x)

    assert logits.shape == (2, 10), f"Expected logits shape (2, 10), got {logits.shape}"


def test_simple_cnn_resolutions():
    """Verify SimpleCNN functions on 64x64, 28x28, and 128x128 1-channel images."""
    model = SimpleCNN(in_channels=1, num_classes=2)

    for res in [28, 64, 128]:
        x = torch.randn(2, 1, res, res)
        out = model(x)
        assert out.shape == (2, 2), f"Failed for resolution {res}x{res}, got shape {out.shape}"


def test_resnet56_forward():
    """Verify ResNet-56 baseline forward pass on CIFAR-10."""
    model = resnet56_cifar(num_classes=10, in_channels=3)
    x = torch.randn(2, 3, 32, 32)
    out = model(x)

    assert out.shape == (2, 10), f"Expected (2, 10), got {out.shape}"


def test_densenet121_custom_imagenet_stem():
    """Verify DenseNet-121 custom implementation with ImageNet stem (small_input=False)."""
    model = densenet121_custom(num_classes=1000, in_channels=3, small_input=False)
    x = torch.randn(1, 3, 224, 224)
    out = model(x)
    assert out.shape == (1, 1000), f"Expected (1, 1000), got {out.shape}"


def test_densenet_dropout_and_memory_efficient():
    """Verify DenseNet supports dropout > 0 and memory_efficient gradient checkpointing."""
    model = DenseNet(
        growth_rate=12,
        block_config=(2, 2, 2),
        num_init_features=24,
        bottleneck=True,
        theta=0.5,
        drop_rate=0.2,
        in_channels=1,
        num_classes=2,
        small_input=True,
        memory_efficient=True,
    )
    model.train()
    x = torch.randn(2, 1, 64, 64, requires_grad=True)
    out = model(x)
    assert out.shape == (2, 2)
    out.sum().backward()


def test_pretrained_densenet121_shapes_and_freeze():
    """Verify PretrainedDenseNet121 (weights=None for offline test) 1-ch adaptation, freeze, and 28x28 guard."""
    model = get_pretrained_densenet121(
        num_classes=2, in_channels=1, pretrained=False, resize_to_224=False, freeze_features=True
    )
    assert all(not p.requires_grad for p in model.features.parameters())
    assert all(p.requires_grad for p in model.classifier.parameters())

    model.unfreeze_backbone()
    assert all(p.requires_grad for p in model.features.parameters())

    x64 = torch.randn(2, 1, 64, 64)
    assert model(x64).shape == (2, 2)

    with pytest.raises(ValueError, match=">= 32x32"):
        model(torch.randn(1, 1, 28, 28))

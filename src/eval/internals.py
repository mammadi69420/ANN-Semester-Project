"""
Owner: Aiman Aslam (Experiments Lead)
Module: internals
Reference: Huang et al. (CVPR 2017) Figure 5 & Grad-CAM Saliency Visualization

Shared visualization helpers for inspecting DenseNet internals:
1. Figure 5 Feature-Reuse Heatmap across layers within a dense block.
2. Grad-CAM spatial saliency overlay on the final dense block.
"""

import os
from typing import Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt


def _fig_to_pil(fig: plt.Figure) -> Image.Image:
    """Renders a Matplotlib figure cleanly to an RGB PIL Image."""
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    rgb = np.array(rgba[:, :, :3], copy=True)
    plt.close(fig)
    return Image.fromarray(rgb)


def _find_dense_block(model: nn.Module, block_idx: int) -> Optional[nn.Module]:
    """Returns the custom _DenseBlock named denseblock{block_idx}, or None if absent."""
    block_name = f"denseblock{block_idx}"
    features_mod = getattr(model, "features", model)
    for name, m in features_mod.named_children():
        if name == block_name and hasattr(m, "growth_rate"):
            return m
    return None


def compute_feature_reuse_matrix(model: nn.Module, block_idx: int = 1) -> Optional[np.ndarray]:
    """
    Numeric form of Figure 5 (Huang et al., CVPR 2017) for one dense block.

    Entry [l, s] is the mean absolute weight that target layer l+1 assigns to the feature
    maps supplied by source s (s = 0 is the block input, s = j is the output of layer j).
    Entries with s > l are NaN: a layer cannot read from layers that come after it.
    Returns None when the model has no custom dense block with that index.
    """
    block = _find_dense_block(model, block_idx)
    if block is None:
        return None

    num_layers = block.num_layers
    growth_rate = block.growth_rate
    in_channels = block.in_channels
    matrix = np.full((num_layers, num_layers), np.nan)

    with torch.no_grad():
        for l_idx, (_, layer) in enumerate(block.items()):
            # conv1 is the first convolution that reads the concatenated input
            # (the 1x1 bottleneck in DenseNet-B, the 3x3 conv otherwise).
            conv_weight = layer.conv1.weight.abs().cpu().numpy()  # (C_out, C_in, K, K)
            avg_per_channel = np.mean(conv_weight, axis=(0, 2, 3))

            matrix[l_idx, 0] = np.mean(avg_per_channel[:in_channels])
            for j in range(1, l_idx + 1):
                start_c = in_channels + (j - 1) * growth_rate
                end_c = in_channels + j * growth_rate
                matrix[l_idx, j] = np.mean(avg_per_channel[start_c:end_c])
    return matrix


def generate_feature_reuse_heatmap(
    model: nn.Module,
    block_idx: int = 1,
    save_path: Optional[str] = None,
) -> Image.Image:
    """
    Recreates Figure 5 of Huang et al. (CVPR 2017):
    Computes the average absolute convolution weights between each layer and all its
    preceding layers within denseblock{block_idx}.
    """
    block_name = f"denseblock{block_idx}"
    block = None
    features_mod = getattr(model, "features", model)
    for name, m in features_mod.named_children():
        if name == block_name:
            block = m
            break

    if block is None or not hasattr(block, "growth_rate"):
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.text(0.5, 0.5, f"{block_name} not found\n(custom DenseNet required)", ha="center", va="center")
        ax.axis("off")
        img = _fig_to_pil(fig)
        if save_path:
            save_dir = os.path.dirname(save_path)
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
            img.save(save_path)
        return img

    num_layers = block.num_layers
    growth_rate = block.growth_rate
    in_channels = block.in_channels

    matrix = np.zeros((num_layers, num_layers))

    with torch.no_grad():
        for l_idx, (_, layer) in enumerate(block.items()):
            conv_weight = layer.conv1.weight.abs().cpu().numpy()  # (C_out, C_in, K, K)
            avg_per_channel = np.mean(conv_weight, axis=(0, 2, 3))

            matrix[l_idx, 0] = np.mean(avg_per_channel[:in_channels])
            for j in range(1, l_idx + 1):
                start_c = in_channels + (j - 1) * growth_rate
                end_c = in_channels + j * growth_rate
                matrix[l_idx, j] = np.mean(avg_per_channel[start_c:end_c])

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix, cmap="plasma", origin="upper")
    plt.colorbar(im, ax=ax, label="Mean Absolute Weight")

    ax.set_xticks(range(num_layers))
    ax.set_xticklabels([f"L{i}" if i > 0 else "In" for i in range(num_layers)], fontsize=8)
    ax.set_yticks(range(num_layers))
    ax.set_yticklabels([f"Layer {i+1}" for i in range(num_layers)], fontsize=8)

    ax.set_xlabel("Source Layer (Feature Supplier)", fontsize=10)
    ax.set_ylabel("Target Layer (Feature Consumer)", fontsize=10)
    ax.set_title(
        f"DenseNet Feature-Reuse Heatmap ({block_name})\n(Huang et al., CVPR 2017 Fig. 5)",
        fontsize=11,
    )
    plt.tight_layout()

    if save_path:
        save_dir = os.path.dirname(save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=150)

    return _fig_to_pil(fig)


def find_gradcam_target(model: nn.Module) -> nn.Module:
    """Picks the last convolutional stage of a model: the final dense block or residual stage."""
    features_mod = getattr(model, "features", model)
    for name, module in reversed(list(features_mod.named_children())):
        if "denseblock" in name or isinstance(module, nn.Conv2d) or "layer" in name:
            return module
    children = list(features_mod.children())
    return children[-1] if children else model


def compute_gradcam_map(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class: int,
) -> np.ndarray:
    """
    Raw Grad-CAM map for one image, at the resolution of the last convolutional stage.

    Grad-CAM (Selvaraju et al., ICCV 2017): weight each feature map A_k of the target stage by
    the spatial mean of d(score_c)/d(A_k), sum over k, keep the positive part.
    Returns a 2D float array scaled to [0, 1] (all zeros if the class has no positive evidence).
    """
    was_training = model.training
    model.eval()
    target_module = find_gradcam_target(model)
    captured = {}

    def forward_hook(module, inp, out):
        captured["act"] = out

    handle = target_module.register_forward_hook(forward_hook)
    try:
        with torch.enable_grad():
            logits = model(input_tensor)
            score = logits[0, target_class]
            grads = torch.autograd.grad(score, captured["act"])[0]
        act = captured["act"].detach()
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * act).sum(dim=1))[0]
        cam = cam - cam.min()
        peak = cam.max()
        if peak > 0:
            cam = cam / peak
        return cam.cpu().numpy()
    finally:
        handle.remove()
        model.train(was_training)


def compute_gradcam(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class: int,
    save_path: Optional[str] = None,
) -> Image.Image:
    """Computes a Grad-CAM overlay image on the final convolutional block."""
    model.eval()
    features_mod = getattr(model, "features", model)

    target_module = None
    for name, module in reversed(list(features_mod.named_children())):
        if "denseblock" in name or isinstance(module, nn.Conv2d) or "layer" in name:
            target_module = module
            break

    if target_module is None:
        children = list(features_mod.children())
        target_module = children[-1] if children else model

    activations = []
    gradients = []

    def forward_hook(module, inp, out):
        activations.append(out)

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    h1 = target_module.register_forward_hook(forward_hook)
    h2 = target_module.register_full_backward_hook(backward_hook)

    try:
        model.zero_grad()
        logits = model(input_tensor)
        score = logits[0, target_class]
        score.backward()

        act = activations[0].detach()
        grad = gradients[0].detach()

        weights = torch.mean(grad, dim=[2, 3], keepdim=True)
        cam = torch.sum(weights * act, dim=1, keepdim=True)
        cam = F.relu(cam)

        cam = F.interpolate(
            cam,
            size=(input_tensor.shape[2], input_tensor.shape[3]),
            mode="bilinear",
            align_corners=False,
        )
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        heatmap = plt.cm.jet(cam)[:, :, :3]

        base_img = input_tensor.squeeze(0).detach().cpu().numpy()
        if base_img.shape[0] == 3:
            base_img = base_img.transpose(1, 2, 0)
        else:
            base_img = np.stack([base_img[0]] * 3, axis=-1)
        base_img = (base_img - base_img.min()) / (base_img.max() - base_img.min() + 1e-8)

        overlay = np.clip((0.5 * base_img + 0.5 * heatmap) * 255.0, 0, 255).astype(np.uint8)
        pil_img = Image.fromarray(overlay)
        if save_path:
            save_dir = os.path.dirname(save_path)
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
            pil_img.save(save_path)
        return pil_img
    finally:
        h1.remove()
        h2.remove()

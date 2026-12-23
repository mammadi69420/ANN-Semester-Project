"""
Inference helpers for the Streamlit demo: preprocessing, prediction, Grad-CAM overlays
and the feature-reuse (Figure 5) matrix. No Streamlit imports here, so everything in
this module can be unit-tested or reused from a notebook.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from app.core.registry import DATASETS, ModelSpec
from src.eval.internals import compute_feature_reuse_matrix, compute_gradcam_map


def model_input_image(image: Image.Image, spec: ModelSpec) -> Image.Image:
    """The exact pixels the network receives: channel-converted and resized to the model's input size."""
    channels = DATASETS[spec.dataset]["in_channels"]
    img = image.convert("RGB" if channels == 3 else "L")
    size = spec.input_size
    if img.size != (size, size):
        img = img.resize((size, size), Image.BILINEAR)
    return img


def to_tensor(image: Image.Image, spec: ModelSpec) -> torch.Tensor:
    """PIL image -> normalized (1, C, H, W) float tensor using the training-split statistics."""
    img = model_input_image(image, spec)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    if arr.ndim == 2:
        arr = arr[None, :, :]
    else:
        arr = arr.transpose(2, 0, 1)
    x = torch.from_numpy(arr.copy())
    mean = torch.tensor(spec.mean, dtype=torch.float32).view(-1, 1, 1)
    std = torch.tensor(spec.std, dtype=torch.float32).view(-1, 1, 1)
    return ((x - mean) / std).unsqueeze(0)


@torch.no_grad()
def predict_logits(model: nn.Module, x: torch.Tensor) -> np.ndarray:
    model.eval()
    return model(x)[0].cpu().numpy()


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Softmax of logits / T. T = 1 leaves the model's own probabilities untouched."""
    z = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def gradcam(model: nn.Module, x: torch.Tensor, target_class: int) -> np.ndarray:
    """Raw Grad-CAM map in [0, 1] at the resolution of the model's last convolutional stage."""
    return compute_gradcam_map(model, x, target_class)


def upscale(image: Image.Image, size: int = 288, smooth: bool = False) -> Image.Image:
    """Enlarges a tiny model input for display. Nearest-neighbour keeps the real pixels visible."""
    return image.resize((size, size), Image.BICUBIC if smooth else Image.NEAREST)


def gradcam_overlay(
    base: Image.Image,
    cam: np.ndarray,
    size: int = 288,
    strength: float = 0.7,
) -> Image.Image:
    """
    Blends a Grad-CAM map over the image. The map's own value drives the opacity, so
    regions with no evidence stay untouched instead of being tinted by a colormap.
    """
    cam_t = torch.from_numpy(np.asarray(cam, dtype=np.float32))[None, None]
    cam_up = F.interpolate(cam_t, size=(size, size), mode="bicubic", align_corners=False)
    cam_up = cam_up.clamp(0.0, 1.0)[0, 0].numpy()

    base_rgb = np.asarray(base.convert("RGB").resize((size, size), Image.BICUBIC), dtype=np.float32) / 255.0
    heat = matplotlib.colormaps["inferno"](cam_up)[:, :, :3].astype(np.float32)
    alpha = (cam_up ** 1.2 * strength)[:, :, None]
    blended = base_rgb * (1.0 - alpha) + heat * alpha
    return Image.fromarray(np.clip(blended * 255.0, 0, 255).astype(np.uint8))


def dense_block_names(model: nn.Module) -> List[str]:
    """Names of the custom dense blocks of a model (empty for non-DenseNet baselines)."""
    features = getattr(model, "features", None)
    if features is None:
        return []
    return [
        name for name, module in features.named_children()
        if name.startswith("denseblock") and hasattr(module, "growth_rate")
    ]


def feature_reuse_frame(model: nn.Module, block_idx: int) -> Optional[pd.DataFrame]:
    """
    Long-form Figure 5 data for one dense block: one row per (target layer, source) pair
    with the mean absolute weight the target assigns to that source's feature maps.
    """
    matrix = compute_feature_reuse_matrix(model, block_idx)
    if matrix is None:
        return None
    rows = []
    n_layers = matrix.shape[0]
    for target in range(n_layers):
        for source in range(target + 1):
            rows.append({
                "target": target + 1,
                "source": source,
                "source_label": "block input" if source == 0 else f"layer {source}",
                "weight": float(matrix[target, source]),
            })
    return pd.DataFrame(rows)


def stage_activations(model: nn.Module, x: torch.Tensor) -> List[Tuple[str, Tuple[int, ...]]]:
    """Runs one image through `model.features` and records the tensor shape after every stage."""
    features = getattr(model, "features", None)
    if features is None:
        return []
    shapes: List[Tuple[str, Tuple[int, ...]]] = [("input", tuple(x.shape))]
    out = x
    with torch.no_grad():
        for name, module in features.named_children():
            out = module(out)
            shapes.append((name, tuple(out.shape)))
    return shapes

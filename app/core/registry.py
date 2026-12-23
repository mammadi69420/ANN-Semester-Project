"""
Model registry for the Streamlit demo.

The demo never guesses checkpoint file names. `scripts/export_demo_assets.py` writes
`app/weights/manifest.json` after training: one entry per trained model holding the
architecture, the constructor arguments, the weights file, the preprocessing statistics
and the measured test metrics. This module turns a manifest entry into a ready model.

If the manifest is missing (fresh clone, nothing trained yet) the registry falls back to
the same architectures with random weights, clearly flagged as untrained.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from src.data.cifar import CIFAR10_TRAIN_MEAN, CIFAR10_TRAIN_STD
from src.data.pneumonia import PNEUMONIA_TRAIN_STATS
from src.models.densenet import DenseNet
from src.models.pretrained import get_pretrained_densenet121
from src.models.resnet_cifar import resnet56_cifar
from src.models.simple_cnn import SimpleCNN

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS_DIR = ROOT / "app" / "weights"
MANIFEST_PATH = WEIGHTS_DIR / "manifest.json"

# The demo must normalise exactly as the training pipeline did, so the constants are imported
# from the data modules instead of being typed again here.
CIFAR_MEAN = list(CIFAR10_TRAIN_MEAN)
CIFAR_STD = list(CIFAR10_TRAIN_STD)
PNEUMONIA_MEAN = [PNEUMONIA_TRAIN_STATS[64][0]]
PNEUMONIA_STD = [PNEUMONIA_TRAIN_STATS[64][1]]

DATASETS = {
    "cifar10": {
        "label": "CIFAR-10",
        "classes": ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"],
        "in_channels": 3,
        "input_size": 32,
    },
    "pneumonia": {
        "label": "PneumoniaMNIST",
        "classes": ["Normal", "Pneumonia"],
        "in_channels": 1,
        "input_size": 64,
    },
}

# Constructor arguments of every architecture used in the project, in one place.
ARCH_KWARGS: Dict[str, Dict[str, Any]] = {
    "cifar10_densenet40": dict(
        growth_rate=12, block_config=[12, 12, 12], num_init_features=16, bottleneck=False,
        theta=1.0, in_channels=3, num_classes=10, small_input=True,
    ),
    "cifar10_densenet_bc_100": dict(
        growth_rate=12, block_config=[16, 16, 16], num_init_features=24, bottleneck=True,
        theta=0.5, in_channels=3, num_classes=10, small_input=True,
    ),
    "cifar10_resnet56": dict(num_classes=10, in_channels=3),
    "pneumonia_custom_densenet": dict(
        growth_rate=12, block_config=[6, 6, 6], num_init_features=24, bottleneck=True,
        theta=0.5, in_channels=1, num_classes=2, small_input=True,
    ),
    "pneumonia_pretrained_densenet121": dict(num_classes=2, in_channels=1, resize_to_224=True),
    "pneumonia_simple_cnn": dict(in_channels=1, num_classes=2),
}

ARCH_OF: Dict[str, str] = {
    "cifar10_densenet40": "densenet",
    "cifar10_densenet_bc_100": "densenet",
    "cifar10_resnet56": "resnet56",
    "pneumonia_custom_densenet": "densenet",
    "pneumonia_pretrained_densenet121": "tv_densenet121",
    "pneumonia_simple_cnn": "simple_cnn",
}

LABELS: Dict[str, str] = {
    "cifar10_densenet40": "DenseNet-40 (k=12), ours",
    "cifar10_densenet_bc_100": "DenseNet-BC-100 (k=12), ours",
    "cifar10_resnet56": "ResNet-56 baseline",
    "pneumonia_custom_densenet": "DenseNet-BC (k=12), ours, from scratch",
    "pneumonia_pretrained_densenet121": "DenseNet-121, ImageNet fine-tuned",
    "pneumonia_simple_cnn": "Simple CNN baseline",
}


@dataclass
class ModelSpec:
    """Everything the demo needs to rebuild one model and interpret its outputs."""

    id: str
    dataset: str
    label: str
    arch: str
    kwargs: Dict[str, Any]
    weights: Optional[str] = None  # file name inside app/weights, None = untrained
    params: int = 0
    epochs: int = 0
    metrics: Dict[str, float] = field(default_factory=dict)
    mean: List[float] = field(default_factory=list)
    std: List[float] = field(default_factory=list)
    input_size: int = 32
    threshold: float = 0.5  # calibrated decision threshold (binary models)
    temperature: float = 1.0  # post-hoc temperature (binary models)
    source_checkpoint: str = ""

    @property
    def trained(self) -> bool:
        return bool(self.weights) and (WEIGHTS_DIR / self.weights).exists()

    @property
    def classes(self) -> List[str]:
        return DATASETS[self.dataset]["classes"]

    @property
    def weights_path(self) -> Optional[Path]:
        return (WEIGHTS_DIR / self.weights) if self.weights else None


def build_model(arch: str, kwargs: Dict[str, Any]) -> nn.Module:
    """Instantiates an architecture by name with random weights."""
    kw = dict(kwargs)
    if arch == "densenet":
        kw["block_config"] = tuple(kw["block_config"])
        return DenseNet(**kw)
    if arch == "resnet56":
        return resnet56_cifar(**kw)
    if arch == "simple_cnn":
        return SimpleCNN(**kw)
    if arch == "tv_densenet121":
        # pretrained=False: the fine-tuned weights come from our own file, no download needed
        return get_pretrained_densenet121(pretrained=False, **kw)
    raise ValueError(f"Unknown architecture '{arch}'")


def default_spec(model_id: str) -> ModelSpec:
    """An untrained placeholder spec for one of the project's architectures."""
    dataset = "cifar10" if model_id.startswith("cifar10") else "pneumonia"
    return ModelSpec(
        id=model_id,
        dataset=dataset,
        label=LABELS[model_id],
        arch=ARCH_OF[model_id],
        kwargs=dict(ARCH_KWARGS[model_id]),
        mean=list(CIFAR_MEAN if dataset == "cifar10" else PNEUMONIA_MEAN),
        std=list(CIFAR_STD if dataset == "cifar10" else PNEUMONIA_STD),
        input_size=DATASETS[dataset]["input_size"],
    )


def load_manifest() -> List[ModelSpec]:
    """
    Returns one spec per project model. Trained entries come from the manifest; any model
    the manifest does not cover is still listed, as an untrained placeholder.
    """
    specs: Dict[str, ModelSpec] = {mid: default_spec(mid) for mid in ARCH_KWARGS}
    if MANIFEST_PATH.exists():
        try:
            raw = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raw = {}
        for entry in raw.get("models", []):
            known = {k: v for k, v in entry.items() if k in ModelSpec.__dataclass_fields__}
            if "id" in known and "arch" in known:
                specs[known["id"]] = ModelSpec(**known)
    return list(specs.values())


def manifest_mtime() -> float:
    """Changes whenever the weights are re-exported; used as a cache key."""
    return MANIFEST_PATH.stat().st_mtime if MANIFEST_PATH.exists() else 0.0


def load_model(spec: ModelSpec, device: str = "cpu") -> nn.Module:
    """Builds the model for a spec and loads its trained weights when they exist."""
    model = build_model(spec.arch, spec.kwargs)
    if spec.trained:
        state = torch.load(spec.weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    return model.to(device).eval()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

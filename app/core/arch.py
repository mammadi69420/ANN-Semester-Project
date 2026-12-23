"""
Architecture introspection for the explorer page: trace a DenseNet layer by layer with a
real tensor, and count parameters two ways (closed-form hand formula vs PyTorch).
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.dense_block import _DenseBlock
from src.models.densenet import DenseNet
from src.models.transition import _Transition

PRESETS: Dict[str, Dict[str, Any]] = {
    "DenseNet-40 (k=12): paper, CIFAR": dict(
        growth_rate=12, layers=(12, 12, 12), bottleneck=False, theta=1.0, small_input=True,
        in_channels=3, num_classes=10, input_size=32,
    ),
    "DenseNet-BC-100 (k=12): paper, CIFAR": dict(
        growth_rate=12, layers=(16, 16, 16), bottleneck=True, theta=0.5, small_input=True,
        in_channels=3, num_classes=10, input_size=32,
    ),
    "DenseNet-BC-40 (k=12): our ablation baseline": dict(
        growth_rate=12, layers=(6, 6, 6), bottleneck=True, theta=0.5, small_input=True,
        in_channels=3, num_classes=10, input_size=32,
    ),
    "DenseNet-BC (k=12): our PneumoniaMNIST model": dict(
        growth_rate=12, layers=(6, 6, 6), bottleneck=True, theta=0.5, small_input=True,
        in_channels=1, num_classes=2, input_size=64,
    ),
    "DenseNet-121 (k=32): ImageNet layout": dict(
        growth_rate=32, layers=(6, 12, 24, 16), bottleneck=True, theta=0.5, small_input=False,
        in_channels=3, num_classes=1000, input_size=224,
    ),
}


def build(cfg: Dict[str, Any]) -> DenseNet:
    """Builds a DenseNet from explorer settings, using the paper's stem-width convention."""
    k = int(cfg["growth_rate"])
    if cfg["small_input"]:
        init = 2 * k if cfg["bottleneck"] else 16
    else:
        init = 2 * k
    return DenseNet(
        growth_rate=k,
        block_config=tuple(int(n) for n in cfg["layers"]),
        num_init_features=init,
        bottleneck=bool(cfg["bottleneck"]),
        theta=float(cfg["theta"]),
        in_channels=int(cfg["in_channels"]),
        num_classes=int(cfg["num_classes"]),
        small_input=bool(cfg["small_input"]),
    )


def depth(cfg: Dict[str, Any]) -> int:
    """
    The paper's depth L: every convolution plus the classifier.
    L = 1 (stem) + convs in dense blocks + 1 per transition + 1 (linear head).
    """
    convs_per_layer = 2 if cfg["bottleneck"] else 1
    n_blocks = len(cfg["layers"])
    return 1 + convs_per_layer * sum(int(n) for n in cfg["layers"]) + (n_blocks - 1) + 1


def _n_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def trace(model: DenseNet, input_size: int) -> pd.DataFrame:
    """
    Pushes one zero image through the network module by module and records, for every
    dense layer, transition and head stage: the input/output shape, the channel counts,
    and the parameter count from PyTorch next to the closed-form hand count.
    """
    model.eval()
    rows: List[Dict[str, Any]] = []
    x = torch.zeros(1, model.in_channels, input_size, input_size)
    layer_no = 0

    def add(stage: str, module: str, x_in: torch.Tensor, x_out: torch.Tensor, params: int, hand: int, note: str):
        rows.append({
            "stage": stage, "module": module,
            "input shape": "×".join(str(d) for d in x_in.shape[1:]),
            "output shape": "×".join(str(d) for d in x_out.shape[1:]),
            "channels in": int(x_in.shape[1]), "channels out": int(x_out.shape[1]),
            "spatial": int(x_out.shape[-1]) if x_out.dim() == 4 else 1,
            "params (PyTorch)": int(params), "params (hand)": int(hand), "hand formula": note,
        })

    with torch.no_grad():
        feats = model.features
        # --- stem -------------------------------------------------------------------------
        conv0 = feats.conv0
        out = conv0(x)
        ksz = conv0.kernel_size[0]
        hand = model.in_channels * model.num_init_features * ksz * ksz
        add("stem", f"conv0 {ksz}×{ksz}", x, out, _n_params(conv0), hand,
            f"{model.in_channels}·{model.num_init_features}·{ksz * ksz}")
        x = out
        if not model.small_input:
            out = feats.pool0(feats.relu0(feats.norm0(x)))
            add("stem", "norm0 + ReLU + 3×3 max-pool", x, out, _n_params(feats.norm0),
                2 * model.num_init_features, f"2·{model.num_init_features}")
            x = out

        # --- dense blocks and transitions ---------------------------------------------------
        for name, module in feats.named_children():
            if isinstance(module, _DenseBlock):
                collected = [x]
                for _, layer in module.items():
                    layer_no += 1
                    cat = torch.cat(collected, dim=1)
                    new = layer(collected)
                    c_in, k = cat.shape[1], model.growth_rate
                    if model.bottleneck:
                        note = f"2·{c_in} + {c_in}·{4 * k} + 2·{4 * k} + {4 * k}·{k}·9"
                        label = f"H{layer_no}: BN-ReLU-1×1 → BN-ReLU-3×3"
                    else:
                        note = f"2·{c_in} + 9·{c_in}·{k}"
                        label = f"H{layer_no}: BN-ReLU-3×3"
                    add(name, label, cat, new, _n_params(layer), layer.count_parameters_hand(), note)
                    collected.append(new)
                x = torch.cat(collected, dim=1)
            elif isinstance(module, _Transition):
                out = module(x)
                c_in, c_out = x.shape[1], out.shape[1]
                add(name, "BN-ReLU-1×1 conv → 2×2 avg-pool", x, out, _n_params(module),
                    module.count_parameters_hand(), f"2·{c_in} + {c_in}·{c_out}")
                x = out

        # --- head ---------------------------------------------------------------------------
        out = feats.relu_final(feats.norm_final(x))
        add("head", "final BN + ReLU", x, out, _n_params(feats.norm_final), 2 * x.shape[1], f"2·{x.shape[1]}")
        pooled = torch.flatten(F.adaptive_avg_pool2d(out, (1, 1)), 1)
        logits = model.classifier(pooled)
        c = pooled.shape[1]
        rows.append({
            "stage": "head", "module": "global avg-pool → linear",
            "input shape": "×".join(str(d) for d in out.shape[1:]), "output shape": str(logits.shape[1]),
            "channels in": int(c), "channels out": int(logits.shape[1]), "spatial": 1,
            "params (PyTorch)": _n_params(model.classifier), "params (hand)": c * model.num_classes + model.num_classes,
            "hand formula": f"{c}·{model.num_classes} + {model.num_classes}",
        })
    return pd.DataFrame(rows)


def stage_totals(table: pd.DataFrame) -> pd.DataFrame:
    """Parameters per stage, in network order."""
    order = list(dict.fromkeys(table["stage"].tolist()))
    totals = table.groupby("stage", sort=False)["params (PyTorch)"].sum().reindex(order).reset_index()
    return totals.rename(columns={"params (PyTorch)": "params"})


def channel_growth(table: pd.DataFrame) -> Tuple[pd.DataFrame, List[int]]:
    """Channels entering each successive module, plus the x positions where a transition sits."""
    df = table.reset_index(drop=True).copy()
    df["step"] = df.index + 1
    transitions = df.loc[df["stage"].str.startswith("transition"), "step"].tolist()
    return df[["step", "stage", "module", "channels in"]], transitions

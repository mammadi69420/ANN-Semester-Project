"""
Read-only access to the experiment outputs in `results/` and the demo sample gallery.

Every loader returns None (or an empty list) when its file does not exist yet, so each
page can say exactly which command produces the missing artefact instead of crashing.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
# DENSENET_RESULTS_DIR points the app at another run's output folder (used to test the pages
# against smoke-run output without touching results/).
RESULTS_DIR = Path(os.environ.get("DENSENET_RESULTS_DIR") or ROOT / "results")
SAMPLES_DIR = ROOT / "app" / "samples"
DOCS_DIR = ROOT / "docs"

# Reference numbers from Huang et al. (CVPR 2017), Table 2, CIFAR-10 with augmentation ("C10+")
PAPER_CIFAR = {
    "densenet40": {"name": "DenseNet-40 (k=12)", "paper_err": 5.24, "paper_params": "1.0M"},
    "densenet_bc_100": {"name": "DenseNet-BC-100 (k=12)", "paper_err": 4.51, "paper_params": "0.8M"},
    "resnet56": {"name": "ResNet-56", "paper_err": 6.97, "paper_params": "0.85M"},
}

PNEUMONIA_NAMES = {
    "simple_cnn": "Simple CNN (baseline)",
    "custom_densenet": "DenseNet-BC (ours, scratch)",
    "pretrained_densenet121": "DenseNet-121 (fine-tuned)",
}


def read_csv(name: str) -> Optional[pd.DataFrame]:
    path = RESULTS_DIR / name
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return None
    return df if len(df) else None


def is_smoke(df: Optional[pd.DataFrame]) -> bool:
    """True when a summary table only holds 2-epoch smoke-test rows, not real training."""
    if df is None or "epochs" not in df.columns:
        return False
    return bool((pd.to_numeric(df["epochs"], errors="coerce") <= 2).all())


def reproduction_summary() -> Optional[pd.DataFrame]:
    return read_csv("reproduction_summary.csv")


def pneumonia_summary() -> Optional[pd.DataFrame]:
    return read_csv("pneumonia_summary.csv")


def ablations() -> Optional[pd.DataFrame]:
    return read_csv("ablations.csv")


def history(experiment: str) -> Optional[pd.DataFrame]:
    """Per-epoch log of one run (written by src/train/engine.py)."""
    return read_csv(f"{experiment}_history.csv")


def experiments_with_history(prefix: str, include_smoke: bool = False) -> List[str]:
    if not RESULTS_DIR.exists():
        return []
    names = sorted(p.name[: -len("_history.csv")] for p in RESULTS_DIR.glob(f"{prefix}*_history.csv"))
    return [n for n in names if include_smoke or "smoke" not in n]


def figure(name: str) -> Optional[Path]:
    path = RESULTS_DIR / name
    return path if path.exists() else None


def predictions(experiment: str) -> Optional[Dict[str, np.ndarray]]:
    """Saved validation/test probabilities of a PneumoniaMNIST run (see experiments/run_pneumonia.py)."""
    path = RESULTS_DIR / f"{experiment}_preds.npz"
    if not path.exists():
        return None
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def sample_index(dataset: str) -> List[Dict]:
    """Bundled test-set images for the live demo: [{file, label, label_name, index}, ...]."""
    index_path = SAMPLES_DIR / dataset / "index.json"
    if not index_path.exists():
        return []
    try:
        entries = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return [e for e in entries if (SAMPLES_DIR / dataset / e["file"]).exists()]


def sample_path(dataset: str, file_name: str) -> Path:
    return SAMPLES_DIR / dataset / file_name


def binary_metrics(targets: np.ndarray, probs: np.ndarray, threshold: float) -> Dict[str, float]:
    """Confusion-matrix metrics of a binary classifier at one decision threshold."""
    targets = np.asarray(targets).astype(int).ravel()
    preds = (np.asarray(probs).ravel() >= threshold).astype(int)
    tp = int(((preds == 1) & (targets == 1)).sum())
    tn = int(((preds == 0) & (targets == 0)).sum())
    fp = int(((preds == 1) & (targets == 0)).sum())
    fn = int(((preds == 0) & (targets == 1)).sum())
    return {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "sensitivity": tp / (tp + fn) if (tp + fn) else 0.0,
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "accuracy": (tp + tn) / max(len(targets), 1),
    }


def threshold_sweep(targets: np.ndarray, probs: np.ndarray, steps: int = 99) -> pd.DataFrame:
    """Sensitivity and specificity at evenly spaced thresholds (long form, ready to plot)."""
    rows = []
    for t in np.linspace(0.01, 0.99, steps):
        m = binary_metrics(targets, probs, float(t))
        rows.append({"threshold": round(float(t), 2), "metric": "Sensitivity", "value": m["sensitivity"]})
        rows.append({"threshold": round(float(t), 2), "metric": "Specificity", "value": m["specificity"]})
    return pd.DataFrame(rows)


def reliability_frame(targets: np.ndarray, probs: np.ndarray, label: str, n_bins: int = 10):
    """
    Reliability-diagram points (mean confidence vs accuracy per non-empty bin) and the ECE,
    computed with the same `compute_ece` the experiment script uses.
    """
    from src.eval.calibration import compute_ece

    ece, accs, confs, counts = compute_ece(np.asarray(probs).ravel(), np.asarray(targets).ravel(), n_bins=n_bins)
    keep = counts > 0
    frame = pd.DataFrame({
        "confidence": confs[keep], "accuracy": accs[keep], "samples": counts[keep].astype(int), "calibration": label,
    })
    return frame, float(ece)

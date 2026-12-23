"""
Package the trained models and a small test-image gallery for the Streamlit demo.

Training checkpoints (checkpoints/*.pt) carry optimizer, scheduler and AMP state and are
git-ignored. The demo only needs the weights, so this script:

  1. picks the best-validation checkpoint of every model listed in the result tables
     (results/reproduction_summary.csv and results/pneumonia_summary.csv),
  2. writes a weights-only copy to app/weights/<model_id>.pt,
  3. records architecture, preprocessing statistics and measured test metrics in
     app/weights/manifest.json,
  4. copies a class-balanced handful of real TEST-split images to app/samples/.

Usage:
    python scripts/export_demo_assets.py                # after the experiments have run
    python scripts/export_demo_assets.py --allow-smoke  # also accept 2-epoch smoke checkpoints (UI testing only)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.registry import (  # noqa: E402
    ARCH_KWARGS, ARCH_OF, CIFAR_MEAN, CIFAR_STD, DATASETS, LABELS, MANIFEST_PATH,
    PNEUMONIA_MEAN, PNEUMONIA_STD, WEIGHTS_DIR, build_model, count_parameters,
)

RESULTS = ROOT / "results"
CHECKPOINTS = ROOT / "checkpoints"
SAMPLES = ROOT / "app" / "samples"
DATA = ROOT / "data_cache"


def _read(name: str) -> Optional[pd.DataFrame]:
    path = RESULTS / name
    return pd.read_csv(path) if path.exists() else None


def _export_weights(model_id: str, checkpoint: Path) -> int:
    """Validates the checkpoint against the architecture, then saves a weights-only file."""
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"]
    model = build_model(ARCH_OF[model_id], ARCH_KWARGS[model_id])
    model.load_state_dict(state)  # raises if the file does not match the architecture
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, WEIGHTS_DIR / f"{model_id}.pt")
    return count_parameters(model)


def export_models(allow_smoke: bool) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []

    repro = _read("reproduction_summary.csv")
    if repro is not None:
        for _, row in repro.iterrows():
            model_id = f"cifar10_{row['model']}"
            epochs = int(row["epochs"])
            if model_id not in ARCH_KWARGS or (epochs <= 2 and not allow_smoke):
                continue
            experiment = row.get("experiment")
            if not isinstance(experiment, str) or not experiment:
                experiment = f"cifar10_{row['model']}_{'smoke' if epochs <= 2 else f'{epochs}ep'}"
            ckpt = CHECKPOINTS / f"{experiment}_best_val.pt"
            if not ckpt.exists():
                print(f"[export] skip {model_id}: {ckpt.name} not found")
                continue
            params = _export_weights(model_id, ckpt)
            entries.append({
                "id": model_id, "dataset": "cifar10", "label": LABELS[model_id], "arch": ARCH_OF[model_id],
                "kwargs": ARCH_KWARGS[model_id], "weights": f"{model_id}.pt", "params": params,
                "epochs": epochs,
                "metrics": {
                    "test_acc": float(row["test_acc"]), "test_err": float(row["test_err"]),
                    "paper_err": float(row["paper_err"]),
                },
                "mean": CIFAR_MEAN, "std": CIFAR_STD, "input_size": DATASETS["cifar10"]["input_size"],
                "source_checkpoint": ckpt.name,
            })
            print(f"[export] {model_id}: {params:,} params, test acc {row['test_acc']:.2f}%")

    pneu = _read("pneumonia_summary.csv")
    if pneu is not None:
        for _, row in pneu.iterrows():
            model_id = f"pneumonia_{row['model']}"
            epochs = int(row["epochs"])
            if model_id not in ARCH_KWARGS or (epochs <= 2 and not allow_smoke):
                continue
            experiment = row.get("experiment")
            size = int(row["size"]) if "size" in row and not pd.isna(row["size"]) else 64
            if not isinstance(experiment, str) or not experiment:
                experiment = f"pneumonia_{row['model']}_{size}_{'smoke' if epochs <= 2 else f'{epochs}ep'}"
            ckpt = CHECKPOINTS / f"{experiment}_best_val.pt"
            if not ckpt.exists():
                print(f"[export] skip {model_id}: {ckpt.name} not found")
                continue
            params = _export_weights(model_id, ckpt)
            entries.append({
                "id": model_id, "dataset": "pneumonia", "label": LABELS[model_id], "arch": ARCH_OF[model_id],
                "kwargs": ARCH_KWARGS[model_id], "weights": f"{model_id}.pt", "params": params,
                "epochs": epochs,
                "metrics": {
                    "auc": float(row["auc"]), "sensitivity": float(row["sensitivity"]),
                    "specificity": float(row["specificity"]), "accuracy": float(row["accuracy"]),
                },
                "mean": PNEUMONIA_MEAN, "std": PNEUMONIA_STD, "input_size": size,
                "threshold": float(row["calibrated_threshold"]), "temperature": float(row["temperature"]),
                "source_checkpoint": ckpt.name,
            })
            print(f"[export] {model_id}: {params:,} params, test AUC {row['auc']:.4f}")

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps({"models": entries}, indent=2), encoding="utf-8")
    print(f"[export] manifest with {len(entries)} model(s) -> {MANIFEST_PATH.relative_to(ROOT)}")
    return entries


def _write_gallery(name: str, images: np.ndarray, labels: np.ndarray, per_class: int, seed: int) -> int:
    """Saves `per_class` randomly chosen test images of every class as PNG plus an index file."""
    out_dir = SAMPLES / name
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.png"):
        old.unlink()
    rng = np.random.default_rng(seed)
    class_names = DATASETS[name]["classes"]
    index = []
    for cls, cls_name in enumerate(class_names):
        pool = np.flatnonzero(labels == cls)
        for i in sorted(rng.choice(pool, size=min(per_class, len(pool)), replace=False).tolist()):
            file_name = f"{cls_name.lower()}_{i:05d}.png"
            Image.fromarray(images[i]).save(out_dir / file_name)
            index.append({"file": file_name, "label": cls, "label_name": cls_name, "index": int(i)})
    (out_dir / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    return len(index)


def export_samples(seed: int = 7) -> None:
    if (DATA / "cifar-10-batches-py").exists():
        import torchvision

        test = torchvision.datasets.CIFAR10(root=str(DATA), train=False, download=False)
        n = _write_gallery("cifar10", np.asarray(test.data), np.asarray(test.targets), per_class=4, seed=seed)
        print(f"[export] {n} CIFAR-10 test images -> app/samples/cifar10")
    else:
        print("[export] CIFAR-10 is not in data_cache/; gallery not written")

    if (DATA / "pneumoniamnist_64.npz").exists():
        with np.load(DATA / "pneumoniamnist_64.npz") as npz:
            images, labels = npz["test_images"], npz["test_labels"].reshape(-1)
        n = _write_gallery("pneumonia", images, labels, per_class=12, seed=seed)
        print(f"[export] {n} PneumoniaMNIST test images -> app/samples/pneumonia")
    else:
        print("[export] pneumoniamnist_64.npz is not in data_cache/; gallery not written")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export demo weights, manifest and sample gallery")
    parser.add_argument("--allow-smoke", action="store_true", help="Accept 2-epoch smoke checkpoints (UI testing only)")
    parser.add_argument("--skip-samples", action="store_true", help="Do not rewrite the sample gallery")
    parser.add_argument("--results-dir", default=None, help="Read the summary CSVs from here (default: results/)")
    parser.add_argument("--checkpoint-dir", default=None, help="Read checkpoints from here (default: checkpoints/)")
    args = parser.parse_args()

    global RESULTS, CHECKPOINTS
    if args.results_dir:
        RESULTS = Path(args.results_dir)
    if args.checkpoint_dir:
        CHECKPOINTS = Path(args.checkpoint_dir)

    export_models(allow_smoke=args.allow_smoke)
    if not args.skip_samples:
        export_samples()


if __name__ == "__main__":
    main()

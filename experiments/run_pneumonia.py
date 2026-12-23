"""
Owner: Aiman Aslam (Experiments Lead)
Module: run_pneumonia
Reference: MedMNIST v2/v3 Benchmarking & Clinical Transfer Evaluation

Compares three architectures on PneumoniaMNIST (size=64):
1. Simple CNN (5-layer baseline adapted from MedMNIST notebook).
2. Custom DenseNet (e.g. DenseNet-BC-40 adapted for 1-channel 64x64 input).
3. Fine-tuned DenseNet-121 (torchvision ImageNet pretrained).

Evaluation Protocol:
- Primary metric: ROC-AUC.
- Secondary metrics: Sensitivity (TPR), Specificity (TNR), Accuracy, F1.
- Class Imbalance: Handled via class-weighted CrossEntropyLoss.
- Calibration: Decision threshold chosen on the VALIDATION split to achieve >= 95% sensitivity,
  then evaluated on the unseen TEST split.
- Diagnostics: Reliability diagram, ECE, and confusion matrix generated.
"""

import os
import csv
import argparse
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from src.models.simple_cnn import SimpleCNN
from src.models.densenet import DenseNet
from src.models.pretrained import get_pretrained_densenet121
from src.data.pneumonia import get_pneumonia_dataloaders
from src.train.engine import train_model, set_seed, get_device, evaluate, load_checkpoint
from src.eval.metrics import compute_classification_metrics, plot_confusion_matrix
from src.eval.calibration import (
    calibrate_threshold_for_sensitivity,
    compute_ece,
    plot_reliability_diagram,
    plot_sensitivity_specificity_tradeoff,
    TemperatureScaler,
)
from src.eval.error_analysis import (
    analyze_misclassifications,
    plot_misclassified_grid,
)
from src.eval.internals import (
    generate_feature_reuse_heatmap,
    compute_gradcam,
)


def parse_args():
    parser = argparse.ArgumentParser(description="PneumoniaMNIST Medical Evaluation")
    parser.add_argument(
        "--model",
        type=str,
        default="custom_densenet",
        choices=["simple_cnn", "custom_densenet", "pretrained_densenet121", "all"],
        help="Model architecture to evaluate",
    )
    parser.add_argument("--size", type=int, default=64, choices=[28, 64, 128], help="Input resolution (default: 64)")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs (default: 50)")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size (default: 64)")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate (default: 0.001)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--smoke", action="store_true", help="Run in smoke mode (tiny subset, 2 epochs)")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint to resume from")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--results-dir", type=str, default="results", help="Directory to save results")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers for the train split (default 0)")
    parser.add_argument(
        "--no-upsample-pretrained",
        action="store_true",
        help="Feed the pretrained DenseNet-121 the raw input size instead of upsampling to 224x224",
    )
    return parser.parse_args()


def get_model(
    model_name: str,
    in_channels: int = 1,
    num_classes: int = 2,
    size: int = 64,
    upsample_pretrained: bool = True,
) -> nn.Module:
    if model_name == "simple_cnn":
        return SimpleCNN(in_channels=in_channels, num_classes=num_classes)
    elif model_name == "custom_densenet":
        # Compact DenseNet-BC for 64x64 medical imaging
        return DenseNet(
            growth_rate=12,
            block_config=(6, 6, 6),
            num_init_features=24,
            bottleneck=True,
            theta=0.5,
            in_channels=in_channels,
            num_classes=num_classes,
            small_input=True,
        )
    elif model_name == "pretrained_densenet121":
        # CheXNet-style transfer: the ImageNet stem downsamples 4x before the first dense block,
        # so a raw 64x64 X-ray would reach the last block as a 2x2 map. Bilinearly upsampling the
        # same 64x64 image to 224x224 inside the model keeps the input information identical
        # across the three benchmarked models while giving the pretrained filters the scale they
        # were trained at (and a usable 7x7 Grad-CAM map).
        return get_pretrained_densenet121(
            num_classes=num_classes,
            in_channels=in_channels,
            pretrained=True,
            resize_to_224=upsample_pretrained or (size < 32),
        )
    else:
        raise ValueError(f"Unknown model name: {model_name}")


def run_single_model(model_name: str, args, train_loader, val_loader, test_loader, metadata, device):
    print(f"\n{'='*70}")
    print(f"RUNNING PNEUMONIAMNIST EXPERIMENT: {model_name.upper()} (size={args.size})")
    print(f"{'='*70}")

    epochs = 2 if args.smoke else args.epochs

    model = get_model(
        model_name,
        in_channels=1,
        num_classes=2,
        size=args.size,
        upsample_pretrained=not args.no_upsample_pretrained,
    ).to(device)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{model_name}] Parameters: {params:,}")

    # Use class-weighted CrossEntropyLoss to address the ~1:2.88 imbalance
    class_weights = metadata["class_weights"].to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    exp_name = f"pneumonia_{model_name}_{args.size}_{'smoke' if args.smoke else f'{epochs}ep'}"

    trained_model, history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        epochs=epochs,
        device=device,
        experiment_name=exp_name,
        checkpoint_dir=args.checkpoint_dir,
        results_dir=args.results_dir,
        resume_path=args.resume,
        is_binary=True,
        primary_metric="auc",
    )

    best_ckpt = os.path.join(args.checkpoint_dir, f"{exp_name}_best_val.pt")
    if os.path.exists(best_ckpt):
        load_checkpoint(best_ckpt, trained_model, device=device)

    # -------------------------------------------------------------
    # Clinical Calibration: Temperature Scaling + Sensitivity Threshold
    # -------------------------------------------------------------
    print("\n--- Clinical Sensitivity & Probability Calibration ---")
    trained_model.eval()
    val_logits_list = []
    val_targets = []
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device)
            val_logits_list.append(trained_model(x).cpu())
            val_targets.extend(y.squeeze(-1).numpy().tolist() if y.dim() > 1 else y.numpy().tolist())

    val_logits = torch.cat(val_logits_list, dim=0)
    val_targets_t = torch.tensor(val_targets, dtype=torch.long)
    val_targets_np = np.array(val_targets)

    # Fit post-hoc temperature scaler on validation logits
    temp_scaler = TemperatureScaler()
    optimal_temp = temp_scaler.fit(val_logits, val_targets_t)

    val_probs = torch.softmax(val_logits, dim=1)[:, 1].numpy()
    with torch.no_grad():
        val_probs_cal = torch.softmax(temp_scaler(val_logits), dim=1)[:, 1].numpy()

    # Calibrate decision threshold for >= 95% sensitivity on validation set
    chosen_thresh, val_sens, val_spec = calibrate_threshold_for_sensitivity(
        val_targets=val_targets_np,
        val_probs=val_probs_cal,
        target_sensitivity=0.95,
    )

    # Evaluate on Unseen Test Split
    test_logits_list = []
    test_targets = []
    sample_x = None
    with torch.no_grad():
        for x, y in test_loader:
            if sample_x is None and len(x) > 0:
                # Prefer a positive pneumonia sample if available in first batch
                y_flat = y.squeeze(-1) if y.dim() > 1 else y
                pos_idx = (y_flat == 1).nonzero(as_tuple=True)[0]
                idx0 = int(pos_idx[0].item()) if len(pos_idx) > 0 else 0
                sample_x = x[idx0 : idx0 + 1].clone()
            x = x.to(device)
            test_logits_list.append(trained_model(x).cpu())
            test_targets.extend(y.squeeze(-1).numpy().tolist() if y.dim() > 1 else y.numpy().tolist())

    test_logits = torch.cat(test_logits_list, dim=0)
    test_targets_np = np.array(test_targets)
    test_probs = torch.softmax(test_logits, dim=1)[:, 1].numpy()
    with torch.no_grad():
        test_probs_cal = torch.softmax(temp_scaler(test_logits), dim=1)[:, 1].numpy()

    ece_uncal, _, _, _ = compute_ece(test_probs, test_targets_np)
    ece_cal, _, _, _ = compute_ece(test_probs_cal, test_targets_np)

    test_metrics_cal = compute_classification_metrics(
        y_true=test_targets_np,
        y_pred_probs=test_probs_cal,
        threshold=chosen_thresh,
        is_binary=True,
    )

    test_metrics_default = compute_classification_metrics(
        y_true=test_targets_np,
        y_pred_probs=test_probs,
        threshold=0.5,
        is_binary=True,
    )

    print(f"\n[{model_name}] Final Test Metrics:")
    print(f"  - Primary Metric (ROC-AUC): {test_metrics_cal['auc']:.4f}")
    print(f"  - Calibration ECE: {ece_uncal*100:.2f}% (uncal) -> {ece_cal*100:.2f}% (T={optimal_temp:.3f})")
    print(f"  - At Default Threshold (0.50): Sensitivity={test_metrics_default['sensitivity']*100:.1f}%, Specificity={test_metrics_default['specificity']*100:.1f}%")
    print(f"  - At Calibrated Threshold ({chosen_thresh:.2f}): Sensitivity={test_metrics_cal['sensitivity']*100:.1f}%, Specificity={test_metrics_cal['specificity']*100:.1f}%")

    # Persist raw validation/test probabilities so the threshold trade-off can be explored
    # interactively (Streamlit demo) without re-running inference.
    np.savez_compressed(
        os.path.join(args.results_dir, f"{exp_name}_preds.npz"),
        val_targets=val_targets_np,
        val_probs=val_probs,
        val_probs_cal=val_probs_cal,
        test_targets=test_targets_np,
        test_probs=test_probs,
        test_probs_cal=test_probs_cal,
        threshold=np.float64(chosen_thresh),
        temperature=np.float64(optimal_temp),
    )

    # Generate Calibration Figures
    cal_fig_path = os.path.join(args.results_dir, f"{exp_name}_reliability.png")
    plot_reliability_diagram(test_probs, test_probs_cal, test_targets_np, save_path=cal_fig_path)

    tradeoff_path = os.path.join(args.results_dir, f"{exp_name}_tradeoff.png")
    plot_sensitivity_specificity_tradeoff(test_targets_np, test_probs_cal, chosen_thresh, save_path=tradeoff_path)

    # Confusion matrix
    cm_path = os.path.join(args.results_dir, f"{exp_name}_cm.png")
    preds = (test_probs_cal >= chosen_thresh).astype(int)
    plot_confusion_matrix(test_targets_np, preds, class_names=["Normal", "Pneumonia"], save_path=cm_path)

    # Error analysis: misclassified grid + per-class breakdown
    misclass = analyze_misclassifications(
        trained_model,
        test_loader,
        device,
        class_names=["Normal", "Pneumonia"],
        max_samples=16,
        threshold=chosen_thresh,
    )
    print(f"  - Per-class accuracy: {misclass['per_class_acc']}")
    plot_misclassified_grid(
        misclass,
        class_names=["Normal", "Pneumonia"],
        mean=[metadata["mean"]],
        std=[metadata["std"]],
        save_path=os.path.join(args.results_dir, f"{exp_name}_misclassified.png"),
    )

    # Stage 5 Model Internals Screenshot (Grad-CAM + Feature-Reuse Heatmap)
    if sample_x is not None:
        try:
            compute_gradcam(
                trained_model,
                sample_x.to(device),
                target_class=1,
                save_path=os.path.join(args.results_dir, f"{exp_name}_gradcam.png"),
            )
        except Exception as e:
            print(f"[Grad-CAM] Warning: Could not generate Grad-CAM ({e})")
    if model_name == "custom_densenet":
        generate_feature_reuse_heatmap(
            trained_model,
            block_idx=1,
            save_path=os.path.join(args.results_dir, f"{exp_name}_feature_reuse.png"),
        )

    return {
        "model": model_name,
        "params": params,
        "epochs": epochs,
        "auc": round(test_metrics_cal["auc"], 4),
        "calibrated_threshold": round(chosen_thresh, 4),
        "sensitivity": round(test_metrics_cal["sensitivity"], 4),
        "specificity": round(test_metrics_cal["specificity"], 4),
        "accuracy": round(test_metrics_cal["accuracy"], 4),
        "f1": round(test_metrics_cal["f1"], 4),
        "sensitivity_at_0.5": round(test_metrics_default["sensitivity"], 4),
        "specificity_at_0.5": round(test_metrics_default["specificity"], 4),
        "accuracy_at_0.5": round(test_metrics_default["accuracy"], 4),
        "ece_uncal": round(ece_uncal, 4),
        "ece_cal": round(ece_cal, 4),
        "temperature": round(optimal_temp, 4),
        "size": args.size,
        "experiment": exp_name,
    }


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()

    train_loader, val_loader, test_loader, meta = get_pneumonia_dataloaders(
        batch_size=args.batch_size,
        size=args.size,
        smoke=args.smoke,
        num_workers=args.num_workers,
    )

    models_to_run = ["simple_cnn", "custom_densenet", "pretrained_densenet121"] if args.model == "all" else [args.model]

    results = []
    for m in models_to_run:
        res = run_single_model(m, args, train_loader, val_loader, test_loader, meta, device)
        results.append(res)

    print("\n" + "=" * 92)
    print("PNEUMONIAMNIST BENCHMARK SUMMARY TABLE")
    print("=" * 92)
    print(f"{'Model':<24} | {'Params':<10} | {'AUC':<8} | {'Sens (>=95%)':<14} | {'Spec':<8} | {'Thresh':<8} | {'ECE Cal':<8}")
    print("-" * 92)
    for r in results:
        print(
            f"{r['model']:<24} | {r['params']:<10,d} | {r['auc']:<8.4f} | "
            f"{r['sensitivity']*100:<13.1f}% | {r['specificity']*100:<7.1f}% | "
            f"{r['calibrated_threshold']:<8.3f} | {r['ece_cal']*100:<7.2f}%"
        )
    print("=" * 92)

    os.makedirs(args.results_dir, exist_ok=True)
    summary_csv = os.path.join(args.results_dir, "pneumonia_summary.csv")
    fieldnames = [
        "model", "params", "epochs", "auc", "calibrated_threshold",
        "sensitivity", "specificity", "accuracy", "f1",
        "sensitivity_at_0.5", "specificity_at_0.5", "accuracy_at_0.5",
        "ece_uncal", "ece_cal", "temperature", "size", "experiment",
    ]
    merged_results = results
    if args.model != "all" and os.path.exists(summary_csv):
        try:
            with open(summary_csv, "r", newline="") as f:
                existing = {row["model"]: row for row in csv.DictReader(f)}
            for row in results:
                existing[row["model"]] = row
            merged_results = list(existing.values())
        except Exception:
            merged_results = results

    with open(summary_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(merged_results)
    print(f"[Pneumonia] Summary table saved to {summary_csv}")

    if len(merged_results) > 1:
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        names = [r["model"] for r in merged_results]
        aucs = [float(r["auc"]) for r in merged_results]
        bars = ax.bar(names, aucs, color=["#718096", "#2b6cb0", "#2f855a"][: len(names)], edgecolor="black")
        ax.set_ylabel("Test ROC-AUC")
        ax.set_ylim(0.0, 1.05)
        ax.set_title(f"PneumoniaMNIST ({args.size}x{args.size}) Benchmark Comparison")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.4f}", ha="center", va="bottom", fontsize=9)
        fig.tight_layout()
        comp_path = os.path.join(args.results_dir, "pneumonia_comparison.png")
        fig.savefig(comp_path, dpi=150)
        plt.close(fig)
        print(f"[Pneumonia] Comparison plot saved to {comp_path}")


if __name__ == "__main__":
    main()

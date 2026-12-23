"""
Owner: Mohammad Abdul Rehman (Team & Paper Lead)
Module: reproduce_cifar
Reference: Huang et al. (CVPR 2017) Section 4: "Results on CIFAR"

Reproduces the core comparative benchmark of the DenseNet paper:
1. DenseNet-40 (k=12): ~1.0M parameters, paper error: 5.24% on CIFAR-10+
2. DenseNet-BC-100 (k=12): ~0.8M parameters, paper error: 4.51% on CIFAR-10+
3. ResNet-56: ~0.85M parameters, paper error: ~6.97% on CIFAR-10+

Training Hyperparameters:
- Optimizer: SGD with Nesterov momentum 0.9, weight decay 1e-4.
- Batch size: 64.
- Total epochs: 300 (standard full reproduction schedule; configurable via --epochs).
- Learning rate: Initial 0.1, divided by 10 at 50% (epoch 150) and 75% (epoch 225).
- Weight initialization: He normal.
- Checkpointing: Saves last and best-val models to checkpoints/ (Google Drive resumable).
- Logging: Per-epoch CSV log and loss/accuracy plots saved to results/.
"""

import os
import sys
import csv
import argparse
import time
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from src.models.densenet import densenet40_cifar, densenet_bc_100_cifar
from src.models.resnet_cifar import resnet56_cifar
from src.data.cifar import get_cifar10_dataloaders, CIFAR10_CLASSES
from src.train.engine import train_model, set_seed, get_device, evaluate, load_checkpoint
from src.eval.metrics import plot_confusion_matrix
from src.eval.error_analysis import analyze_misclassifications, plot_misclassified_grid
from src.eval.internals import generate_feature_reuse_heatmap

# Reference CIFAR-10+ test errors (%) reported in Huang et al. (CVPR 2017), Table 2
PAPER_REFERENCE = {
    "densenet40": {"paper_err": 5.24, "paper_params": "1.0M"},
    "densenet_bc_100": {"paper_err": 4.51, "paper_params": "0.8M"},
    "resnet56": {"paper_err": 6.97, "paper_params": "0.85M"},
}


def parse_args():
    parser = argparse.ArgumentParser(description="DenseNet CIFAR-10 Reproduction")
    parser.add_argument(
        "--model",
        type=str,
        default="densenet40",
        choices=["densenet40", "densenet_bc_100", "resnet56", "all"],
        help="Model architecture to train",
    )
    parser.add_argument("--epochs", type=int, default=300, help="Total training epochs (default 300)")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size (default 64)")
    parser.add_argument("--lr", type=float, default=0.1, help="Initial learning rate (default 0.1)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default 42)")
    parser.add_argument("--smoke", action="store_true", help="Run 1-2 epochs on tiny subset for smoke verification")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--results-dir", type=str, default="results", help="Directory to save logs and plots")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers for the train split (default 0)")
    return parser.parse_args()


def run_experiment(model_name: str, args, train_loader, val_loader, test_loader, meta, device):
    print(f"\n{'='*70}")
    print(f"STARTING CIFAR-10 REPRODUCTION: {model_name.upper()}")
    print(f"{'='*70}")

    epochs = 2 if args.smoke else args.epochs

    if model_name == "densenet40":
        model = densenet40_cifar(growth_rate=12, num_classes=10, in_channels=3)
    elif model_name == "densenet_bc_100":
        model = densenet_bc_100_cifar(growth_rate=12, num_classes=10, in_channels=3)
    elif model_name == "resnet56":
        model = resnet56_cifar(num_classes=10, in_channels=3)
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    model = model.to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{model_name}] Total Trainable Parameters: {param_count:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=0.9,
        weight_decay=1e-4,
        nesterov=True,
    )

    # MultiStepLR: divide lr by 10 at 50% and 75% of total epochs
    milestones = [int(0.50 * epochs), int(0.75 * epochs)]
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.1)

    exp_name = f"cifar10_{model_name}_{'smoke' if args.smoke else f'{epochs}ep'}"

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
        is_binary=False,
        primary_metric="accuracy",
    )

    best_ckpt = os.path.join(args.checkpoint_dir, f"{exp_name}_best_val.pt")
    if os.path.exists(best_ckpt):
        load_checkpoint(best_ckpt, trained_model, device=device)

    # Final Evaluation on the 10,000 Test Set
    test_metrics = evaluate(trained_model, test_loader, criterion, device, is_binary=False)
    test_acc = test_metrics["accuracy"] * 100.0
    test_err = 100.0 - test_acc

    print(f"\n[{model_name}] Final Test Evaluation:")
    print(f"  - Test Accuracy: {test_acc:.2f}%")
    print(f"  - Test Top-1 Error: {test_err:.2f}%\n")

    # Stage 5 Diagnostics: Error analysis, confusion matrix, and DenseNet internals
    misclass = analyze_misclassifications(
        trained_model, test_loader, device, CIFAR10_CLASSES, max_samples=16
    )
    plot_confusion_matrix(
        misclass["all_targets"],
        misclass["all_preds"],
        class_names=CIFAR10_CLASSES,
        title=f"CIFAR-10+ {model_name} Confusion Matrix",
        save_path=os.path.join(args.results_dir, f"{exp_name}_cm.png"),
    )
    plot_misclassified_grid(
        misclass,
        class_names=CIFAR10_CLASSES,
        mean=meta["mean"],
        std=meta["std"],
        save_path=os.path.join(args.results_dir, f"{exp_name}_misclassified.png"),
    )
    if "densenet" in model_name:
        generate_feature_reuse_heatmap(
            trained_model,
            block_idx=1,
            save_path=os.path.join(args.results_dir, f"{exp_name}_feature_reuse.png"),
        )

    # Per-class test accuracy table (error analysis: which categories the model confuses)
    per_class_path = os.path.join(args.results_dir, f"{exp_name}_per_class.csv")
    with open(per_class_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "test_acc"])
        for cname, acc in misclass["per_class_acc"].items():
            writer.writerow([cname, round(acc * 100.0, 2)])
    print(f"[{model_name}] Per-class accuracy saved to {per_class_path}")

    return {
        "model": model_name,
        "params": param_count,
        "test_acc": test_acc,
        "test_err": test_err,
        "history": history,
        "experiment": exp_name,
        "best_val_acc": float(history["val_acc"].max()) * 100.0,
        "train_minutes": float(history["time_sec"].sum()) / 60.0,
    }


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()

    train_loader, val_loader, test_loader, meta = get_cifar10_dataloaders(
        batch_size=args.batch_size,
        seed=args.seed,
        smoke=args.smoke,
        num_workers=args.num_workers,
    )

    models_to_run = ["densenet40", "densenet_bc_100", "resnet56"] if args.model == "all" else [args.model]

    results = []
    for m in models_to_run:
        res = run_experiment(m, args, train_loader, val_loader, test_loader, meta, device)
        results.append(res)

    epochs_ran = 2 if args.smoke else args.epochs
    os.makedirs(args.results_dir, exist_ok=True)

    print("\n" + "=" * 86)
    print(f"REPRODUCTION SUMMARY TABLE (CIFAR-10+, {epochs_ran} epochs)")
    print("=" * 86)
    print(
        f"{'Model':<18} | {'Params':<11} | {'Your Acc (%)':<12} | "
        f"{'Your Err (%)':<12} | {'Paper Err (%)':<13} | {'Gap (%)':<8}"
    )
    print("-" * 86)

    csv_rows = []
    for r in results:
        ref = PAPER_REFERENCE.get(r["model"], {"paper_err": float("nan"), "paper_params": "N/A"})
        paper_err = ref["paper_err"]
        gap = r["test_err"] - paper_err
        print(
            f"{r['model']:<18} | {r['params']:<11,d} | {r['test_acc']:<12.2f} | "
            f"{r['test_err']:<12.2f} | {paper_err:<13.2f} | {gap:+8.2f}"
        )
        csv_rows.append({
            "model": r["model"],
            "params": r["params"],
            "paper_params": ref["paper_params"],
            "epochs": epochs_ran,
            "test_acc": round(r["test_acc"], 4),
            "test_err": round(r["test_err"], 4),
            "paper_err": paper_err,
            "gap_err": round(gap, 4),
            "best_val_acc": round(r["best_val_acc"], 4),
            "train_minutes": round(r["train_minutes"], 1),
            "experiment": r["experiment"],
        })
    print("=" * 86)

    if epochs_ran < 300:
        print(
            f"[Note] Paper reference errors are from 300-epoch full training. "
            f"At {epochs_ran} epochs (Colab/smoke scale), a positive error gap is expected "
            f"due to shorter SGD MultiStepLR annealing."
        )

    csv_path = os.path.join(args.results_dir, "reproduction_summary.csv")
    fieldnames = [
        "model", "params", "paper_params", "epochs", "test_acc", "test_err", "paper_err", "gap_err",
        "best_val_acc", "train_minutes", "experiment",
    ]
    merged_rows = csv_rows
    if args.model != "all" and os.path.exists(csv_path):
        try:
            with open(csv_path, "r", newline="") as f:
                existing = {row["model"]: row for row in csv.DictReader(f)}
            for row in csv_rows:
                existing[row["model"]] = row
            merged_rows = list(existing.values())
        except Exception:
            merged_rows = csv_rows

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(merged_rows)
    print(f"[Reproduction] Saved summary CSV to {csv_path}")

    # Save side-by-side comparison bar chart (Your Test Error vs Paper Test Error)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    models = [row["model"] for row in merged_rows]
    yours = [float(row["test_err"]) for row in merged_rows]
    papers = [float(row["paper_err"]) for row in merged_rows]
    x = list(range(len(models)))
    width = 0.35

    bars1 = ax.bar([i - width / 2 for i in x], yours, width, label="Ours (reduced schedule)", color="#2b6cb0")
    bars2 = ax.bar([i + width / 2 for i in x], papers, width, label="Paper (300 ep, CVPR 2017)", color="#ed8936")

    ax.set_ylabel("Top-1 Test Error (%)")
    ax.set_title("CIFAR-10+ Reproduction: Ours vs. DenseNet Paper")
    ax.set_xticks(x)
    # Each model may have been trained with its own epoch budget, so show it per bar group
    ax.set_xticklabels([f"{row['model']}\n({row['epochs']} ep)" for row in merged_rows])
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.annotate(
            f"{h:.2f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    plot_path = os.path.join(args.results_dir, "reproduction_comparison.png")
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"[Reproduction] Saved comparison plot to {plot_path}")


if __name__ == "__main__":
    main()

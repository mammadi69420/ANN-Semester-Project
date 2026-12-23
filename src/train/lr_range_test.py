"""
Owner: Aiman Aslam (Experiments Lead)
Module: lr_range_test
Reference: Leslie N. Smith, "Cyclical Learning Rates for Training Neural Networks" (WACV 2017)

Purpose:
    Performs a short learning rate range test by exponentially increasing the learning rate
    from min_lr (1e-6) to max_lr (10.0) over a fixed number of iterations.
    Plots the loss vs learning rate curve to identify the steepest negative gradient,
    empirically validating the paper's initial learning rate choice (lr=0.1).
"""

import os
from typing import Tuple, List, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt


def run_lr_range_test(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    min_lr: float = 1e-6,
    max_lr: float = 2.0,
    num_iter: int = 100,
    smooth_f: float = 0.05,
    diverge_threshold: float = 5.0,
    save_path: str = "results/lr_range_test.png",
) -> Tuple[List[float], List[float], float]:
    """
    Executes LR range sweep and returns (lrs, smoothed_losses, suggested_lr).
    """
    model.train()
    # Save original model weights to restore after test
    original_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    optimizer = optim.SGD(model.parameters(), lr=min_lr, momentum=0.9, weight_decay=1e-4)

    # Multiplicative factor per step
    mult = (max_lr / min_lr) ** (1.0 / num_iter)

    lrs = []
    losses = []
    best_loss = float("inf")
    current_lr = min_lr
    avg_loss = 0.0
    batch_num = 0

    loader_iter = iter(dataloader)

    print(f"\n[LR Range Test] Sweeping LR from {min_lr:.1e} to {max_lr:.1e} over {num_iter} steps...")

    for i in range(num_iter):
        try:
            inputs, targets = next(loader_iter)
        except StopIteration:
            loader_iter = iter(dataloader)
            inputs, targets = next(loader_iter)

        inputs = inputs.to(device)
        targets = targets.to(device)
        if targets.dim() > 1:
            targets = targets.squeeze(-1).long()

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)

        # Check for divergence
        loss_val = loss.item()
        if torch.isnan(loss) or loss_val > diverge_threshold * (best_loss if best_loss != float("inf") else 10.0):
            print(f"[LR Range Test] Loss diverged at step {i} (LR = {current_lr:.4f}, Loss = {loss_val:.4f}). Stopping sweep.")
            break

        loss.backward()
        optimizer.step()

        # Exponential moving average smoothing
        if i == 0:
            avg_loss = loss_val
            best_loss = loss_val
        else:
            avg_loss = smooth_f * loss_val + (1 - smooth_f) * avg_loss
            if avg_loss < best_loss:
                best_loss = avg_loss

        lrs.append(current_lr)
        losses.append(avg_loss)

        # Update learning rate for next step
        current_lr *= mult
        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr

    # Restore original weights
    model.load_state_dict(original_state)
    model.to(device)

    if len(losses) < 2:
        suggested_lr = float(lrs[0]) if lrs else float(min_lr)
        print(f"[LR Range Test] Insufficient non-divergent steps ({len(losses)}); defaulting suggested LR to {suggested_lr:.4e}")
        return lrs, losses, suggested_lr

    # Suggest learning rate: point of steepest negative gradient
    # Exclude boundary regions (first 10% and last 10%) to prevent numerical boundary artifacts
    gradients = np.gradient(losses)
    start_cut = max(5, int(0.10 * len(gradients)))
    end_cut = max(start_cut + 1, int(0.90 * len(gradients)))
    
    if end_cut > start_cut:
        steepest_subidx = int(np.argmin(gradients[start_cut:end_cut]))
        steepest_idx = start_cut + steepest_subidx
    else:
        steepest_idx = int(np.argmin(gradients))

    suggested_lr = float(lrs[steepest_idx])

    print(f"[LR Range Test] Minimum Loss: {best_loss:.4f}")
    print(f"[LR Range Test] Suggested LR (steepest descent): {suggested_lr:.4e} ({suggested_lr:.5f})")

    # Plot results
    plt.figure(figsize=(8, 5))
    plt.plot(lrs, losses, label="Smoothed Loss", color="royalblue", linewidth=2)
    plt.xscale("log")
    plt.scatter([suggested_lr], [losses[steepest_idx]], color="crimson", zorder=5, label=f"Steepest Descent ({suggested_lr:.2e})")
    plt.xlabel("Learning Rate (log scale)", fontsize=11)
    plt.ylabel("Loss", fontsize=11)
    plt.title("Learning Rate Range Test", fontsize=13)
    plt.legend()
    plt.grid(True, which="both", linestyle="--", alpha=0.5)

    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"[LR Range Test] Plot saved to {save_path}")

    return lrs, losses, suggested_lr


def main() -> None:
    """
    Command-line entry point:
        python -m src.train.lr_range_test --dataset cifar10 --model densenet40
    Writes results/lr_range_test.png and results/lr_range_test.csv (lr, smoothed loss).
    """
    import argparse
    import csv

    parser = argparse.ArgumentParser(description="Learning-rate range test (Smith, 2017)")
    parser.add_argument("--dataset", choices=["cifar10"], default="cifar10")
    parser.add_argument("--model", choices=["densenet40", "densenet_bc_100", "resnet56"], default="densenet40")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-iter", type=int, default=100)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--max-lr", type=float, default=2.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true", help="Tiny subset, for a quick wiring check")
    parser.add_argument("--save-dir", default="results")
    args = parser.parse_args()

    from src.data.cifar import get_cifar10_dataloaders
    from src.models.densenet import densenet40_cifar, densenet_bc_100_cifar
    from src.models.resnet_cifar import resnet56_cifar
    from src.train.engine import set_seed

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    builders = {"densenet40": densenet40_cifar, "densenet_bc_100": densenet_bc_100_cifar, "resnet56": resnet56_cifar}
    model = builders[args.model]().to(device)
    train_loader, _, _, _ = get_cifar10_dataloaders(
        batch_size=args.batch_size, smoke=args.smoke, num_workers=args.num_workers, seed=args.seed
    )

    os.makedirs(args.save_dir, exist_ok=True)
    lrs, losses, suggested = run_lr_range_test(
        model, train_loader, nn.CrossEntropyLoss(), device,
        min_lr=args.min_lr, max_lr=args.max_lr, num_iter=args.num_iter,
        save_path=os.path.join(args.save_dir, "lr_range_test.png"),
    )
    csv_path = os.path.join(args.save_dir, "lr_range_test.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["lr", "smoothed_loss", "model", "suggested_lr"])
        for lr, loss in zip(lrs, losses):
            writer.writerow([f"{lr:.8g}", f"{loss:.6f}", args.model, f"{suggested:.8g}"])
    print(f"[LR Range Test] Curve saved to {csv_path}")


if __name__ == "__main__":
    main()

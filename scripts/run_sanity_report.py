"""
Runs the three pre-training sanity checks on real data and writes results/sanity_checks.csv.

    python scripts/run_sanity_report.py

For each model: the first loss against ln(C), the number of parameter tensors that receive
no gradient, and whether a single mini-batch of 32 images can be memorised. The report and
the Streamlit app read the CSV, so the numbers quoted there are the ones measured here.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.cifar import get_cifar10_dataloaders  # noqa: E402
from src.data.pneumonia import get_pneumonia_dataloaders  # noqa: E402
from src.models.densenet import DenseNet, densenet40_cifar, densenet_bc_100_cifar  # noqa: E402
from src.models.resnet_cifar import resnet56_cifar  # noqa: E402
from src.train.engine import set_seed  # noqa: E402
from src.train.sanity import check_gradient_flow, check_initial_loss, overfit_single_batch  # noqa: E402


def _first_batch(loader, n: int):
    x, y = next(iter(loader))
    y = y.squeeze(-1) if y.dim() > 1 else y
    return x[:n], y[:n].long()


def main() -> None:
    parser = argparse.ArgumentParser(description="Sanity checks on real data -> results/sanity_checks.csv")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true", help="Allow the tiny/synthetic smoke subsets")
    parser.add_argument("--results-dir", default=str(ROOT / "results"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    cifar_train, _, _, _ = get_cifar10_dataloaders(batch_size=64, seed=args.seed, smoke=args.smoke)
    pneu_train, _, _, _ = get_pneumonia_dataloaders(batch_size=64, size=64, smoke=args.smoke)
    batches = {"CIFAR-10": _first_batch(cifar_train, args.batch), "PneumoniaMNIST": _first_batch(pneu_train, args.batch)}

    builders = [
        ("densenet40", "CIFAR-10", 10, lambda: densenet40_cifar()),
        ("densenet_bc_100", "CIFAR-10", 10, lambda: densenet_bc_100_cifar()),
        ("resnet56", "CIFAR-10", 10, lambda: resnet56_cifar()),
        ("custom_densenet", "PneumoniaMNIST", 2, lambda: DenseNet(
            growth_rate=12, block_config=(6, 6, 6), num_init_features=24, bottleneck=True, theta=0.5,
            in_channels=1, num_classes=2, small_input=True)),
    ]

    rows = []
    for name, dataset, classes, build in builders:
        set_seed(args.seed)
        model = build().to(device)
        x, y = (t.to(device) for t in batches[dataset])
        loss0, expected, ok_loss = check_initial_loss(model, x, y, num_classes=classes)
        tensors, dead, ok_grad = check_gradient_flow(model, x, y)
        first, last, ok_fit = overfit_single_batch(model, x, y, num_steps=args.steps, lr=args.lr)
        rows.append({
            "model": name, "dataset": dataset, "classes": classes, "batch": len(y),
            "initial_loss": round(float(loss0), 4), "expected_loss": round(float(expected), 4),
            "initial_loss_passed": bool(ok_loss),
            "trainable_tensors": int(tensors), "zero_grad_tensors": int(dead), "gradient_flow_passed": bool(ok_grad),
            "overfit_steps": args.steps, "overfit_lr": args.lr,
            "overfit_first_loss": round(float(first), 4), "overfit_final_loss": round(float(last), 4),
            "overfit_passed": bool(ok_fit), "device": device.type,
        })

    out = Path(args.results_dir) / "sanity_checks.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(out, index=False)
    print(table.to_string(index=False))
    print(f"[sanity] written to {out}")


if __name__ == "__main__":
    main()

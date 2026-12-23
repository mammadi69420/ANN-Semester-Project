"""
Builds docs/final_report.md from docs/report_draft.md and the CSV tables in results/.

Usage:
    python scripts/populate_report.py

Every number in the generated report comes from a results file written by an experiment
script. The template holds the prose that does not depend on results; the placeholders
below are replaced by tables and by short analysis paragraphs computed from the CSVs:

    {{REPRODUCTION_TABLE}}  {{REPRODUCTION_ANALYSIS}}
    {{PNEUMONIA_TABLE}}     {{PNEUMONIA_ANALYSIS}}
    {{ABLATIONS_TABLE}}     {{ABLATIONS_ANALYSIS}}
    {{SANITY_ANALYSIS}}     {{CALIBRATION_ANALYSIS}}

A placeholder whose results are missing is replaced by a visible "not run yet" note, so
an unfinished report can never pass for a finished one.

The same tables are written into README.md between the RESULTS:START and RESULTS:END
markers, so the numbers in the README are generated too.
"""

from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

MODEL_NAMES = {
    "densenet40": "DenseNet-40 (k=12)",
    "densenet_bc_100": "DenseNet-BC-100 (k=12)",
    "resnet56": "ResNet-56",
    "simple_cnn": "Simple CNN (baseline)",
    "custom_densenet": "DenseNet-BC (k=12), ours, from scratch",
    "pretrained_densenet121": "DenseNet-121, ImageNet-pretrained, fine-tuned",
}
FACTOR_NAMES = {
    "growth_rate": "Growth rate k",
    "bottleneck": "Bottleneck",
    "compression": "Compression θ",
    "resolution": "Input resolution",
    "dropout": "Dropout p",
    "threshold": "Decision threshold",
}
FACTOR_BASELINE = {
    "growth_rate": "12", "bottleneck": "bottleneck_on", "compression": "0.5",
    "resolution": "64x64", "dropout": "0.0", "threshold": "default_0.50",
}
FACTOR_METRIC = {
    "growth_rate": "test accuracy (%)", "bottleneck": "test accuracy (%)", "compression": "test accuracy (%)",
    "dropout": "test accuracy (%)", "resolution": "test ROC-AUC", "threshold": "test sensitivity",
}


def _pending(what: str, command: str) -> str:
    return f"> **Not run yet:** {what}. Produce it with `{command}`."


def _read(name: str) -> Optional[pd.DataFrame]:
    path = RESULTS / name
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
    except Exception:
        return None
    return df if len(df) else None


def _is_smoke(df: pd.DataFrame) -> bool:
    return "epochs" in df.columns and bool((df["epochs"] <= 2).all())


def _smoke_note(df: pd.DataFrame) -> str:
    if _is_smoke(df):
        return ("\n\n> **Smoke-test numbers.** These rows come from 2-epoch pipeline checks on a tiny subset. "
                "They show that the code runs; they are not results.")
    return ""


def _table(rows: List[Dict[str, str]]) -> str:
    headers = list(rows[0].keys())
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    out += ["| " + " | ".join(str(r[h]) for h in headers) + " |" for r in rows]
    return "\n".join(out)


def _name(model: str) -> str:
    return MODEL_NAMES.get(model, model)


# ----------------------------------------------------------------------------------------
# CIFAR-10 reproduction
# ----------------------------------------------------------------------------------------
def reproduction_table(df: Optional[pd.DataFrame]) -> str:
    if df is None:
        return _pending("the CIFAR-10 reproduction", "python -m experiments.reproduce_cifar --model all --epochs 40")
    rows = []
    for _, r in df.iterrows():
        row = {
            "Model": _name(r["model"]),
            "Parameters (ours)": f"{int(r['params']):,}",
            "Parameters (paper)": r.get("paper_params", ""),
            "Epochs (ours / paper)": f"{int(r['epochs'])} / 300",
            "Test error, ours (%)": f"{r['test_err']:.2f}",
            "Test error, paper (%)": f"{r['paper_err']:.2f}",
            "Gap (pts)": f"{r['gap_err']:+.2f}",
        }
        if "best_val_acc" in df.columns and pd.notna(r.get("best_val_acc")):
            row["Best val. accuracy (%)"] = f"{r['best_val_acc']:.2f}"
        if "train_minutes" in df.columns and pd.notna(r.get("train_minutes")):
            row["Training time (min)"] = f"{r['train_minutes']:.0f}"
        rows.append(row)
    return _table(rows) + _smoke_note(df)


def reproduction_analysis(df: Optional[pd.DataFrame]) -> str:
    if df is None or _is_smoke(df):
        return ""
    parts = []
    by = {r["model"]: r for _, r in df.iterrows()}
    for key in ("densenet40", "densenet_bc_100", "resnet56"):
        if key in by:
            r = by[key]
            source = "He et al. (2016)" if key == "resnet56" else "Huang et al. (2017)"
            parts.append(
                f"{_name(key)} reaches **{r['test_err']:.2f}%** test error after {int(r['epochs'])} epochs, "
                f"{abs(r['gap_err']):.2f} points {'above' if r['gap_err'] > 0 else 'below'} the "
                f"{r['paper_err']:.2f}% that {source} report after a full schedule."
            )
    text = " ".join(parts)

    if len(by) >= 2:
        ours = sorted(by, key=lambda m: by[m]["test_err"])
        paper = sorted(by, key=lambda m: by[m]["paper_err"])
        ranking = " < ".join(f"{_name(m)} ({by[m]['test_err']:.2f}%)" for m in ours)
        if ours == paper:
            text += f"\n\n**Ranking.** Ordered by test error we get {ranking}, the same order as the published numbers."
        else:
            text += (
                f"\n\n**Ranking.** Ordered by test error we get {ranking}. The published numbers order the models as "
                + " < ".join(f"{_name(m)} ({by[m]['paper_err']:.2f}%)" for m in paper)
                + ", so our reduced schedule does not reproduce the paper's ranking."
            )

    for key in ("densenet40", "densenet_bc_100"):
        if key in by and "experiment" in df.columns:
            per_class = _read(f"{by[key]['experiment']}_per_class.csv")
            if per_class is not None:
                worst = per_class.sort_values("test_acc").iloc[0]
                best = per_class.sort_values("test_acc").iloc[-1]
                text += (
                    f"\n\n**Per-class errors ({_name(key)}).** The hardest class is *{worst['class']}* "
                    f"({100 - worst['test_acc']:.1f}% error) and the easiest is *{best['class']}* "
                    f"({100 - best['test_acc']:.1f}% error); the confusion matrix is in "
                    f"`results/{by[key]['experiment']}_cm.png`."
                )
                break
    return text


# ----------------------------------------------------------------------------------------
# PneumoniaMNIST
# ----------------------------------------------------------------------------------------
def pneumonia_table(df: Optional[pd.DataFrame]) -> str:
    if df is None:
        return _pending("the PneumoniaMNIST benchmark",
                        "python -m experiments.run_pneumonia --model all --size 64 --epochs 30")
    rows = []
    for _, r in df.iterrows():
        rows.append({
            "Model": _name(r["model"]),
            "Parameters": f"{int(r['params']):,}",
            "Epochs": int(r["epochs"]),
            "ROC-AUC": f"{r['auc']:.4f}",
            "Threshold τ": f"{r['calibrated_threshold']:.3f}",
            "Sens. at τ": f"{r['sensitivity']:.3f}",
            "Spec. at τ": f"{r['specificity']:.3f}",
            "Acc. at τ": f"{r['accuracy']:.3f}",
            "F1 at τ": f"{r['f1']:.3f}",
            "Sens. at 0.5": f"{r['sensitivity_at_0.5']:.3f}" if "sensitivity_at_0.5" in df.columns else "",
            "Spec. at 0.5": f"{r['specificity_at_0.5']:.3f}" if "specificity_at_0.5" in df.columns else "",
        })
    return _table(rows) + _smoke_note(df)


def pneumonia_analysis(df: Optional[pd.DataFrame]) -> str:
    if df is None or _is_smoke(df):
        return ""
    best = df.loc[df["auc"].idxmax()]
    worst = df.loc[df["auc"].idxmin()]
    text = (
        f"The best test ROC-AUC is **{best['auc']:.4f}** ({_name(best['model'])}); the lowest is "
        f"{worst['auc']:.4f} ({_name(worst['model'])})."
    )
    by = {r["model"]: r for _, r in df.iterrows()}
    if "custom_densenet" in by and "simple_cnn" in by:
        ours, base = by["custom_densenet"], by["simple_cnn"]
        diff = ours["auc"] - base["auc"]
        text += (
            f" Our from-scratch DenseNet-BC ({int(ours['params']):,} parameters) is "
            f"{abs(diff):.4f} AUC {'above' if diff > 0 else 'below'} the simple CNN baseline "
            f"({int(base['params']):,} parameters)."
        )
    if "sensitivity_at_0.5" in df.columns:
        lines = []
        for _, r in df.iterrows():
            lines.append(
                f"- {_name(r['model'])}: τ = {r['calibrated_threshold']:.3f} moves test sensitivity from "
                f"{r['sensitivity_at_0.5']:.3f} to {r['sensitivity']:.3f} and specificity from "
                f"{r['specificity_at_0.5']:.3f} to {r['specificity']:.3f}."
            )
        text += (
            "\n\n**Effect of the validation-chosen threshold** (τ is picked on the validation split for at least "
            "95% sensitivity, then applied unchanged to the test split):\n" + "\n".join(lines)
        )
        missed = df[df["sensitivity"] < 0.95]
        if len(missed):
            names = ", ".join(_name(m) for m in missed["model"])
            text += (
                f"\n\nThe 95% target is set on validation data. On the test split it is not met by: {names}. "
                "A threshold tuned on 524 validation images does not transfer exactly."
            )
    return text


def calibration_analysis(df: Optional[pd.DataFrame]) -> str:
    if df is None or _is_smoke(df) or "ece_uncal" not in df.columns:
        return ""
    lines = []
    for _, r in df.iterrows():
        change = "falls" if r["ece_cal"] < r["ece_uncal"] else "rises"
        lines.append(
            f"- {_name(r['model'])}: T = {r['temperature']:.3f}; test ECE {change} from "
            f"{r['ece_uncal']:.4f} to {r['ece_cal']:.4f}."
        )
    improved = int((df["ece_cal"] < df["ece_uncal"]).sum())
    return (
        "**Temperature scaling** (one scalar T fitted on validation logits, Guo et al., 2017), measured on the "
        "test split:\n" + "\n".join(lines)
        + f"\n\nCalibration improves for {improved} of {len(df)} models. Temperature scaling does not change "
          "the ranking of the predictions, so ROC-AUC is unaffected."
    )


# ----------------------------------------------------------------------------------------
# Ablations
# ----------------------------------------------------------------------------------------
def ablations_table(df: Optional[pd.DataFrame]) -> str:
    if df is None:
        return _pending("the ablation suite", "python -m experiments.run_ablations --factor all --epochs 20")
    rows = []
    for _, r in df.iterrows():
        factor = str(r["factor"])
        auc_like = factor in ("resolution", "threshold")
        row = {
            "Factor": FACTOR_NAMES.get(factor, factor),
            "Setting": str(r["value"]) + (" (baseline)" if str(r["value"]) == FACTOR_BASELINE.get(factor) else ""),
            "Dataset": r["dataset"],
            "Parameters": f"{int(r['params']):,}",
            "Metric": FACTOR_METRIC.get(factor, ""),
            "Validation": f"{r['val_metric']:.4f}" if auc_like else f"{r['val_metric']:.2f}",
            "Test": f"{r['test_metric']:.4f}" if auc_like else f"{r['test_metric']:.2f}",
            "Epochs": int(r["epochs"]),
        }
        if "note" in df.columns:
            row["Note"] = "" if pd.isna(r.get("note")) else str(r["note"])
        rows.append(row)
    return _table(rows) + _smoke_note(df)


def ablations_analysis(df: Optional[pd.DataFrame]) -> str:
    if df is None or _is_smoke(df):
        return ""
    df = df.copy()
    df["value"] = df["value"].astype(str)
    lines = []
    for factor in FACTOR_NAMES:
        rows = df[df["factor"] == factor]
        base = rows[rows["value"] == FACTOR_BASELINE[factor]]
        if rows.empty or base.empty or len(rows) < 2:
            continue
        b = base.iloc[0]
        auc_like = factor in ("resolution", "threshold")
        digits = 4 if auc_like else 2
        unit = "" if auc_like else " pts"
        bits = []
        for _, r in rows[rows["value"] != b["value"]].iterrows():
            delta = r["test_metric"] - b["test_metric"]
            ratio = r["params"] / b["params"]
            cost = "" if abs(ratio - 1) < 0.005 else f", {ratio:.2f}× the parameters"
            note = "" if "note" not in rows.columns or pd.isna(r.get("note")) else f" ({r['note']})"
            bits.append(f"{r['value']}: {delta:+.{digits}f}{unit}{cost}{note}")
        base_note = "" if "note" not in rows.columns or pd.isna(b.get("note")) else f" ({b['note']})"
        lines.append(
            f"- **{FACTOR_NAMES[factor]}** ({FACTOR_METRIC[factor]}; baseline {b['value']} = "
            f"{b['test_metric']:.{digits}f}{base_note}). " + "; ".join(bits) + "."
        )
    if not lines:
        return ""
    return (
        "Change in the test metric relative to the baseline arm of each factor:\n" + "\n".join(lines)
        + "\n\nEach arm was trained once (seed 42). Differences of a few tenths of a point are within what a "
          "different seed could produce, so we read only the larger gaps as effects."
    )


# ----------------------------------------------------------------------------------------
# Sanity checks
# ----------------------------------------------------------------------------------------
def sanity_analysis(df: Optional[pd.DataFrame], lr: Optional[pd.DataFrame]) -> str:
    if df is None:
        return _pending("the sanity-check table", "python scripts/run_sanity_report.py")
    rows = []
    for _, r in df.iterrows():
        rows.append({
            "Model": _name(r["model"]),
            "Data": r["dataset"],
            "First loss": f"{r['initial_loss']:.4f}",
            "ln(C)": f"{r['expected_loss']:.4f}",
            "Tensors with zero gradient": f"{int(r['zero_grad_tensors'])} of {int(r['trainable_tensors'])}",
            f"Loss on one batch after {int(r['overfit_steps'])} Adam steps":
                f"{r['overfit_first_loss']:.4f} → {r['overfit_final_loss']:.4f}",
            "All passed": "yes" if (r["initial_loss_passed"] and r["gradient_flow_passed"] and r["overfit_passed"]) else "**no**",
        })
    text = _table(rows)
    worst = float((df["initial_loss"] - df["expected_loss"]).abs().max())
    verdict = (f"The largest deviation we measured is {worst:.4f}." if bool(df["initial_loss_passed"].all())
               else f"At least one model misses the tolerance (largest deviation {worst:.4f}).")
    text += (
        "\n\n1. **Initial loss.** An untrained classifier should spread probability evenly, giving a "
        f"cross-entropy of ln(C). {verdict}\n"
        "2. **Gradient flow.** One backward pass; we count parameter tensors whose gradient is exactly zero.\n"
        "3. **Overfit one batch.** The same 32 real training images, Adam at a fixed learning rate; "
        "the weights are restored afterwards."
    )
    if lr is not None and "suggested_lr" in lr.columns and len(lr):
        low = lr.loc[lr["smoothed_loss"].idxmin()]
        text += (
            f"\n4. **Learning-rate range test** ({_name(str(lr['model'].iloc[0]))}, {len(lr)} mini-batches, "
            f"{lr['lr'].min():.0e} to {lr['lr'].max():.2g}). Steepest descent at lr = {lr['suggested_lr'].iloc[0]:.2e}; "
            f"the smoothed loss is lowest at lr = {low['lr']:.2e} (`results/lr_range_test.png`)."
        )
    return text


README_START = "<!-- RESULTS:START -->"
README_END = "<!-- RESULTS:END -->"


def readme_block(repro, pneumonia, ablations) -> str:
    """The three result tables, for the README section between the RESULTS markers."""
    return "\n".join([
        README_START,
        "_Generated from `results/*.csv` by `scripts/populate_report.py`. Do not edit this block by hand._",
        "",
        "### CIFAR-10+ reproduction (10,000 test images)",
        "",
        reproduction_table(repro),
        "",
        "### PneumoniaMNIST, 64×64 (624 test images)",
        "",
        "τ is the decision threshold chosen on the validation split for at least 95% sensitivity.",
        "",
        pneumonia_table(pneumonia),
        "",
        "### Ablations, one factor at a time",
        "",
        ablations_table(ablations),
        "",
        "Every row is one training run with seed 42. The analysis, the calibration results and the "
        "limitations are in [`docs/final_report.md`](docs/final_report.md).",
        README_END,
    ])


def update_readme(block: str) -> None:
    path = ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    start, end = text.find(README_START), text.find(README_END)
    if start < 0 or end < start:
        print("[Report] README.md has no RESULTS markers; left unchanged.")
        return
    path.write_text(text[:start] + block + text[end + len(README_END):], encoding="utf-8", newline="\n")
    print(f"[Report] Updated the results block in {path}")


def main() -> None:
    template_path = ROOT / "docs" / "report_draft.md"
    out_path = ROOT / "docs" / "final_report.md"

    repro = _read("reproduction_summary.csv")
    pneumonia = _read("pneumonia_summary.csv")
    ablations = _read("ablations.csv")
    sanity = _read("sanity_checks.csv")
    lr = _read("lr_range_test.csv")

    replacements = {
        "{{REPRODUCTION_TABLE}}": reproduction_table(repro),
        "{{REPRODUCTION_ANALYSIS}}": reproduction_analysis(repro),
        "{{PNEUMONIA_TABLE}}": pneumonia_table(pneumonia),
        "{{PNEUMONIA_ANALYSIS}}": pneumonia_analysis(pneumonia),
        "{{CALIBRATION_ANALYSIS}}": calibration_analysis(pneumonia),
        "{{ABLATIONS_TABLE}}": ablations_table(ablations),
        "{{ABLATIONS_ANALYSIS}}": ablations_analysis(ablations),
        "{{SANITY_ANALYSIS}}": sanity_analysis(sanity, lr),
    }
    text = template_path.read_text(encoding="utf-8")
    for key, value in replacements.items():
        text = text.replace(key, value)

    out_path.write_text(text, encoding="utf-8", newline="\n")
    print(f"[Report] Wrote {out_path}")
    update_readme(readme_block(repro, pneumonia, ablations))
    for key, value in replacements.items():
        state = "pending" if value.startswith("> **Not run yet") else ("empty" if not value else "filled")
        print(f"  {key:28s} {state}")


if __name__ == "__main__":
    main()

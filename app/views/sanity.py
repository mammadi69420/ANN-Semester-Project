"""Sanity checks, run live: initial loss near ln(C), gradients in every layer, overfit one batch."""

import math

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image

from app.core import charts, inference, results, ui
from app.core.registry import ARCH_KWARGS, build_model, default_spec
from src.train.sanity import check_gradient_flow, check_initial_loss, overfit_single_batch

ui.header(
    "Sanity checks",
    "Three checks we run before any long training job. They take seconds on a CPU and catch most "
    "wiring mistakes: a wrong loss, a layer cut off from the gradient, a model that cannot learn.",
)

MODELS = {
    "DenseNet-BC-40 (ablation baseline, fastest)": ("densenet", dict(
        growth_rate=12, block_config=[6, 6, 6], num_init_features=24, bottleneck=True, theta=0.5,
        in_channels=3, num_classes=10, small_input=True)),
    "DenseNet-40 (k=12, paper model)": ("densenet", ARCH_KWARGS["cifar10_densenet40"]),
    "ResNet-56 (baseline)": ("resnet56", ARCH_KWARGS["cifar10_resnet56"]),
}


def load_batch(n: int = 32):
    """A real CIFAR-10 mini-batch from the bundled gallery; random pixels if it is not exported yet."""
    entries = results.sample_index("cifar10")[:n]
    spec = default_spec("cifar10_densenet40")
    if len(entries) >= 8:
        xs = [inference.to_tensor(Image.open(results.sample_path("cifar10", e["file"])), spec) for e in entries]
        ys = [int(e["label"]) for e in entries]
        return torch.cat(xs), torch.tensor(ys), f"{len(entries)} real CIFAR-10 test images"
    g = torch.Generator().manual_seed(0)
    return torch.randn(n, 3, 32, 32, generator=g), torch.randint(0, 10, (n,), generator=g), f"{n} random-noise images"


c1, c2, c3 = st.columns([2.2, 1, 1], gap="medium")
with c1:
    choice = st.selectbox("Model (fresh random weights)", options=list(MODELS), key="sanity_model")
with c2:
    steps = st.slider("Overfit steps", min_value=20, max_value=120, value=60, step=10, key="sanity_steps")
with c3:
    lr = st.select_slider("Adam learning rate", options=[0.0005, 0.001, 0.005, 0.01, 0.05], value=0.005,
                          key="sanity_lr")

if st.button("Run the three checks", type="primary", icon=":material/play_arrow:"):
    arch_name, kwargs = MODELS[choice]
    torch.manual_seed(42)
    model = build_model(arch_name, kwargs)
    x, y, batch_note = load_batch()

    with st.spinner("Running checks on the CPU..."):
        loss0, expected, ok_loss = check_initial_loss(model, x, y, num_classes=10)
        n_tensors, n_dead, ok_grad = check_gradient_flow(model, x, y)

        # Per-tensor gradient size for the plot (one backward pass, train mode).
        model.train()
        model.zero_grad(set_to_none=True)
        nn.CrossEntropyLoss()(model(x), y).backward()
        grads = [
            {"position": i + 1, "parameter": name, "mean |gradient|": float(p.grad.abs().mean())}
            for i, (name, p) in enumerate(
                (n, p) for n, p in model.named_parameters() if p.ndim == 4  # convolution weights only
            )
        ]
        model.zero_grad(set_to_none=True)

        curve = []
        first, last, ok_fit = overfit_single_batch(model, x, y, num_steps=steps, lr=lr, loss_history=curve)

    st.session_state["sanity_result"] = {
        "model": choice, "batch": batch_note, "steps": steps, "lr": lr, "n_batch": min(len(x), 32),
        "loss0": loss0, "expected": expected, "ok_loss": ok_loss,
        "n_tensors": n_tensors, "n_dead": n_dead, "ok_grad": ok_grad, "grads": grads,
        "first": first, "last": last, "ok_fit": ok_fit, "curve": curve,
    }

res = st.session_state.get("sanity_result")
if res is None:
    st.info("Press the button to build a fresh network and run the checks.", icon=":material/info:")
else:
    def verdict(ok: bool) -> str:
        return ":green[:material/check_circle:] Passed" if ok else ":red[:material/cancel:] Needs attention"

    st.caption(f"{res['model']} · {res['batch']} · seed 42")

    st.subheader("1 · The first loss is close to ln(C)")
    a, b = st.columns([1, 2], gap="large")
    with a:
        st.metric("Loss before any training", f"{res['loss0']:.4f}",
                  delta=f"{res['loss0'] - res['expected']:+.4f} vs ln(10) = {res['expected']:.4f}", delta_color="off",
                  delta_arrow="off")
        st.markdown(verdict(res["ok_loss"]))
    with b:
        st.markdown(
            "An untrained classifier should have no opinion, so it spreads probability evenly over the "
            f"C = 10 classes and cross-entropy is −ln(1/10) = {math.log(10):.4f}. A first loss far from this "
            "points at a bug in the head, the labels or the loss itself. Our classifier weights are "
            "initialised with a small standard deviation (0.01) precisely so the first logits are near zero."
        )

    st.subheader("2 · Every layer receives a gradient")
    a, b = st.columns([1, 2], gap="large")
    with a:
        st.metric("Parameter tensors with zero gradient", f"{res['n_dead']} of {res['n_tensors']}")
        st.markdown(verdict(res["ok_grad"]))
        st.markdown(
            "Dense connections give every layer a short path to the loss, so the first layers are not "
            "starved of gradient the way they can be in a plain deep stack."
        )
    with b:
        grads = pd.DataFrame(res["grads"])
        charts.show(
            charts.line_chart(grads, x="position", y="mean |gradient|", x_title="Convolution, first to last",
                              y_title="Mean |gradient| (log scale)", y_format=".1e", log_y=True, height=260),
            key="sanity_grads",
        )
        charts.table_toggle(grads)

    st.subheader("3 · The model can memorise one small batch")
    a, b = st.columns([1, 2], gap="large")
    with a:
        st.metric("Loss on the batch", f"{res['last']:.4f}", delta=f"from {res['first']:.4f}", delta_color="off",
                  delta_arrow="off")
        st.markdown(verdict(res["ok_fit"]))
        st.markdown(
            f"{res['steps']} Adam steps at learning rate {res['lr']} on the same {res['n_batch']} images. "
            f"If a network cannot drive the loss of {res['n_batch']} images to near zero, it will not learn 45,000. "
            "The weights are restored afterwards."
        )
    with b:
        curve = pd.DataFrame({"step": np.arange(1, len(res["curve"]) + 1), "loss": res["curve"]})
        charts.show(
            charts.line_chart(curve, x="step", y="loss", x_title="Optimisation step",
                              y_title="Cross-entropy loss (log scale)", y_format=".3f", log_y=True, height=260),
            key="sanity_curve",
        )
        charts.table_toggle(curve.round(5))

# ----------------------------------------------------------------------------------------
# The same checks as recorded before the training runs (scripts/run_sanity_report.py)
# ----------------------------------------------------------------------------------------
recorded = results.read_csv("sanity_checks.csv")
if recorded is not None:
    st.subheader("Recorded before training, on real data")
    view = pd.DataFrame({
        "model": recorded["model"].map(
            lambda m: results.PAPER_CIFAR.get(m, {}).get("name") or results.PNEUMONIA_NAMES.get(m, m)
        ),
        "data": recorded["dataset"],
        "first loss": recorded["initial_loss"],
        "ln(C)": recorded["expected_loss"],
        "tensors with zero gradient": recorded["zero_grad_tensors"].astype(str) + " of "
                                      + recorded["trainable_tensors"].astype(str),
        "one-batch loss, start": recorded["overfit_first_loss"],
        "one-batch loss, end": recorded["overfit_final_loss"],
        "all passed": (recorded["initial_loss_passed"] & recorded["gradient_flow_passed"]
                       & recorded["overfit_passed"]).map({True: "yes", False: "no"}),
    })
    st.dataframe(view, hide_index=True, width="stretch")
    st.caption(
        f"One mini-batch of {int(recorded['batch'].iloc[0])} training images per model, "
        f"{int(recorded['overfit_steps'].iloc[0])} Adam steps for the overfit check. "
        "Written by `scripts/run_sanity_report.py`."
    )

# ----------------------------------------------------------------------------------------
# Learning-rate range test and bug diary (static evidence from the notebook / repo)
# ----------------------------------------------------------------------------------------
st.subheader("Learning-rate range test")
lr_plot = results.figure("lr_range_test.png")
if lr_plot:
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.image(str(lr_plot), width="stretch")
    with right:
        st.markdown(
            "Before the long runs we sweep the learning rate exponentially from 1e-6 to 2.0 over 100 "
            "mini-batches and record the smoothed loss (Smith, 2017). The usable range ends where the "
            "loss stops falling and starts to rise; the marked point is the steepest descent. We use it "
            "to check that the paper's starting rate of 0.1 is still inside the stable region for our "
            "implementation."
        )
else:
    ui.missing("The range-test plot is not in `results/` yet.",
               "python -m src.train.lr_range_test --dataset cifar10 --model densenet40")

diary = results.DOCS_DIR / "bug_diary.md"
if diary.exists():
    with st.expander("Bug diary: symptom, cause, fix"):
        st.markdown(diary.read_text(encoding="utf-8"))

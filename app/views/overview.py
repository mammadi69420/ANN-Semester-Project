"""Overview: the idea of the paper in one screen, and the headline numbers of our study."""

import pandas as pd
import streamlit as st

from app.core import charts, results, ui
from src.models.densenet import densenet40_cifar

ui.header(
    "Densely Connected Convolutional Networks",
    "CS-320 project P03. We rebuilt DenseNet (Huang, Liu, van der Maaten and Weinberger, CVPR 2017) "
    "from scratch in PyTorch, reproduced its CIFAR-10 result on a reduced schedule, moved it to chest "
    "X-rays, and took it apart one hyperparameter at a time.",
)

# ----------------------------------------------------------------------------------------
# The idea
# ----------------------------------------------------------------------------------------
idea, picture = st.columns([5, 6], gap="large")
with idea:
    st.subheader("The idea in one equation")
    st.markdown("A residual network **adds** the previous layer's output to the new one:")
    st.latex(r"\mathbf{x}_l = H_l(\mathbf{x}_{l-1}) + \mathbf{x}_{l-1}")
    st.markdown("A dense block **concatenates** the outputs of all earlier layers and feeds the stack to the next:")
    st.latex(r"\mathbf{x}_l = H_l\big([\mathbf{x}_0, \mathbf{x}_1, \dots, \mathbf{x}_{l-1}]\big)")
    st.markdown(
        "Each layer H is batch-norm, ReLU, 3×3 convolution, and adds only k new feature maps (the growth "
        "rate). Nothing is overwritten: early features stay available to every later layer, and the loss "
        "has a short path back to every layer. The paper credits this for DenseNet-40 (1.0M parameters) "
        "reaching 5.24% error on augmented CIFAR-10, where the 0.85M-parameter ResNet-56 of He et al. "
        "reports 6.97%."
    )

with picture:
    p = charts.palette()
    names = ["x0", "H1", "H2", "H3", "H4", "transition"]
    notes = ["block input", "+k maps", "+k maps", "+k maps", "+k maps", "1×1 conv, pool"]
    xs = [60 + 116 * i for i in range(len(names))]
    box_w, box_h, y_box = 92, 46, 196
    parts = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if j == i + 1:  # neighbours: a straight arrow between the boxes
                parts.append(
                    f'<line x1="{xs[i] + box_w / 2}" y1="{y_box + box_h / 2}" x2="{xs[j] - box_w / 2 - 3}" '
                    f'y2="{y_box + box_h / 2}" stroke="{p["series"][0]}" stroke-width="1.6" marker-end="url(#tip)"/>'
                )
            else:  # skip connections: arcs above the row, taller for longer skips
                lift = 34 * (j - i)
                parts.append(
                    f'<path d="M {xs[i]} {y_box} C {xs[i]} {y_box - lift}, {xs[j] - 10} {y_box - lift}, {xs[j] - 10} '
                    f'{y_box - 3}" fill="none" stroke="{p["series"][0]}" stroke-width="1.6" marker-end="url(#tip)"/>'
                )
    for x, name, note in zip(xs, names, notes):
        parts.append(
            f'<rect x="{x - box_w / 2}" y="{y_box}" width="{box_w}" height="{box_h}" rx="8" fill="{p["surface"]}" '
            f'stroke="{p["axis"]}" stroke-width="1.2"/>'
            f'<text x="{x}" y="{y_box + 20}" text-anchor="middle" font-size="13" font-weight="600" fill="{p["ink"]}">{name}</text>'
            f'<text x="{x}" y="{y_box + 36}" text-anchor="middle" font-size="10.5" fill="{p["ink2"]}">{note}</text>'
        )
    width = xs[-1] + 70
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} 262" width="{width}" height="262" '
        f'font-family="Segoe UI, Helvetica, Arial, sans-serif">'
        f'<defs><marker id="tip" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        f'orient="auto"><path d="M 0 1 L 10 5 L 0 9 z" fill="{p["series"][0]}"/></marker></defs>'
        + "".join(parts) + "</svg>"
    )
    st.image(svg, width="stretch")
    st.caption(
        "A dense block with four layers. Every arrow is a direct connection, so L layers have "
        "L(L+1)/2 of them instead of L."
    )

# ----------------------------------------------------------------------------------------
# Headline numbers (all read from results/, nothing typed in by hand)
# ----------------------------------------------------------------------------------------
st.subheader("What we measured")
repro, pneu, abl = results.reproduction_summary(), results.pneumonia_summary(), results.ablations()
real = lambda df: df is not None and not results.is_smoke(df)  # noqa: E731

model = densenet40_cifar()
t1, t2, t3, t4 = st.columns(4)
t1.metric(
    "DenseNet-40 parameters", f"{model.count_parameters():,}",
    help="Counted by PyTorch. Our layer-by-layer hand formula gives "
         f"{model.count_parameters_hand():,}; the paper reports 1.0M.",
)

row = None
if real(repro):
    match = repro[repro["model"] == "densenet40"]
    row = match.iloc[0] if len(match) else None
if row is not None:
    t2.metric("DenseNet-40 CIFAR-10 test error", f"{row['test_err']:.2f}%",
              delta=f"{row['gap_err']:+.2f} pts vs paper ({row['paper_err']:.2f}%)", delta_color="inverse",
              help=f"{int(row['epochs'])} epochs here, 300 in the paper")
else:
    t2.metric("DenseNet-40 CIFAR-10 test error", "not run yet", help="Paper: 5.24% after 300 epochs")

if real(pneu):
    best = pneu.loc[pneu["auc"].idxmax()]
    t3.metric("Best PneumoniaMNIST ROC-AUC", f"{best['auc']:.3f}",
              help=results.PNEUMONIA_NAMES.get(best["model"], best["model"]))
else:
    t3.metric("Best PneumoniaMNIST ROC-AUC", "not run yet")

if real(abl):
    t4.metric("Ablation arms compared", len(abl), help=f"{abl['factor'].nunique()} factors, one changed at a time")
else:
    t4.metric("Ablation arms compared", "not run yet")

# ----------------------------------------------------------------------------------------
# Where to go
# ----------------------------------------------------------------------------------------
st.subheader("In this app")
links = [
    ("views/live_demo.py", "Live prediction", ":material/center_focus_strong:",
     "Classify a test image, move the clinical threshold, see Grad-CAM and feature reuse."),
    ("views/architecture.py", "Architecture explorer", ":material/account_tree:",
     "Change k, depth, bottleneck or θ and watch every tensor shape and parameter count update."),
    ("views/reproduction.py", "CIFAR-10 reproduction", ":material/replay:",
     "Our error beside the paper's, training curves, per-class errors."),
    ("views/medical.py", "PneumoniaMNIST", ":material/radiology:",
     "Baseline, our DenseNet and a fine-tuned DenseNet-121; sensitivity threshold and calibration."),
    ("views/ablations.py", "Ablations", ":material/tune:",
     "Growth rate, bottleneck, compression, dropout, resolution and threshold, one at a time."),
    ("views/sanity.py", "Sanity checks", ":material/fact_check:",
     "ln(C) first loss, gradient flow and overfit-one-batch, run live."),
]
for start in range(0, len(links), 3):
    for col, (path, label, icon, blurb) in zip(st.columns(3, gap="medium"), links[start:start + 3]):
        with col.container(border=True, height="stretch"):
            st.page_link(path, label=f"**{label}**", icon=icon)
            st.caption(blurb)

# ----------------------------------------------------------------------------------------
# Team
# ----------------------------------------------------------------------------------------
st.subheader("Who built what")
team = pd.DataFrame([
    {"member": "Mohammad Abdul Rehman", "role": "Team and paper lead",
     "built": "Dense layer, dense block, DenseNet, hand parameter counts, CIFAR-10 reproduction",
     "ablations": "Growth rate k, bottleneck"},
    {"member": "Muhammad Wajahat", "role": "Data and pipeline lead",
     "built": "CIFAR-10 and PneumoniaMNIST pipelines, transition layer, metrics",
     "ablations": "Compression θ, input resolution"},
    {"member": "Aiman Aslam", "role": "Experiments lead",
     "built": "Training engine, sanity checks, baselines, calibration, error analysis, demo",
     "ablations": "Dropout, decision threshold"},
])
st.table(team.set_index("member"))

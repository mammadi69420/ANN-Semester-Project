"""CIFAR-10 reproduction: our numbers next to the paper's, training curves and error analysis."""

import pandas as pd
import streamlit as st

from app.core import charts, results, ui

ui.header(
    "CIFAR-10 reproduction",
    "The paper's key experiment, rebuilt from our own modules and trained on a reduced schedule: "
    "DenseNet-40 and DenseNet-BC-100 against a ResNet-56 of similar size.",
)

summary = results.reproduction_summary()
if summary is None:
    ui.missing(
        "No reproduction results yet.",
        "python -m experiments.reproduce_cifar --model all --epochs 40 --num-workers 4",
    )
    st.stop()
if results.is_smoke(summary):
    ui.smoke_notice()

summary = summary.copy()
summary["name"] = summary["model"].map(lambda m: results.PAPER_CIFAR.get(m, {}).get("name", m))

# ----------------------------------------------------------------------------------------
# Headline: our error beside the paper's
# ----------------------------------------------------------------------------------------
tiles = st.columns(len(summary))
for tile, (_, row) in zip(tiles, summary.iterrows()):
    tile.metric(
        f"{row['name']} · test error",
        f"{row['test_err']:.2f}%",
        delta=f"{row['gap_err']:+.2f} pts vs paper ({row['paper_err']:.2f}%)",
        delta_color="inverse",
        help=f"{int(row['params']):,} parameters, {int(row['epochs'])} epochs",
    )

long = pd.concat([
    summary.assign(source="Ours", error=summary["test_err"])[["name", "source", "error"]],
    summary.assign(source="Paper (300 epochs)", error=summary["paper_err"])[["name", "source", "error"]],
])
charts.show(
    charts.grouped_columns(
        long, category="name", series="source", value="error", y_title="Top-1 test error (%)",
        category_order=summary["name"].tolist(), series_order=["Ours", "Paper (300 epochs)"],
    ),
    key="repro_bars",
)

table = summary[["name", "params", "epochs", "test_acc", "test_err", "paper_err", "gap_err"]].rename(columns={
    "name": "model", "params": "parameters", "test_acc": "our test acc (%)", "test_err": "our test error (%)",
    "paper_err": "paper error (%)", "gap_err": "gap (pts)",
})
st.dataframe(
    table, hide_index=True, width="stretch",
    column_config={
        "parameters": st.column_config.NumberColumn(format="localized"),
        "our test acc (%)": st.column_config.NumberColumn(format="%.2f"),
        "our test error (%)": st.column_config.NumberColumn(format="%.2f"),
        "paper error (%)": st.column_config.NumberColumn(format="%.2f"),
        "gap (pts)": st.column_config.NumberColumn(format="%+.2f"),
    },
)

epochs_used = sorted(set(int(e) for e in summary["epochs"]))
st.markdown(
    f"""
**Why our error is higher than the paper's.** The paper trains every model for 300 epochs with the
learning rate divided by 10 at epochs 150 and 225. We keep the same optimizer (SGD, Nesterov momentum 0.9,
weight decay 1e-4, batch size 64, initial learning rate 0.1), the same augmentation (4-pixel pad and random
crop, horizontal flip) and the same 50% / 75% decay points, but run
{", ".join(str(e) for e in epochs_used)} epochs so that each run fits the course's compute budget.
Fewer epochs at each learning-rate level means the network has less time to settle before and after each
drop. We also hold out 5,000 training images for validation, so we train on 45,000 images where the paper's
final models use all 50,000.
"""
)

# ----------------------------------------------------------------------------------------
# Training curves
# ----------------------------------------------------------------------------------------
st.subheader("Training curves")
runs = {
    row["name"]: row["experiment"]
    for _, row in summary.iterrows()
    if isinstance(row.get("experiment"), str) and results.history(row["experiment"]) is not None
}
if not runs:
    st.info("Per-epoch logs for these runs are not in `results/`.", icon=":material/info:")
else:
    picked = st.segmented_control("Model", options=list(runs), default=list(runs)[0], key="repro_curve_model") \
        or list(runs)[0]
    hist = results.history(runs[picked])
    loss = hist.melt(id_vars="epoch", value_vars=["train_loss", "val_loss"], var_name="split", value_name="loss")
    loss["split"] = loss["split"].map({"train_loss": "Train", "val_loss": "Validation"})
    acc = hist.melt(id_vars="epoch", value_vars=["train_acc", "val_acc"], var_name="split", value_name="accuracy")
    acc["split"] = acc["split"].map({"train_acc": "Train", "val_acc": "Validation"})

    left, right = st.columns(2, gap="large")
    with left:
        charts.show(
            charts.line_chart(loss, x="epoch", y="loss", series="split", x_title="Epoch",
                              y_title="Cross-entropy loss", y_format=".2f", series_order=["Train", "Validation"]),
            key="repro_loss",
        )
    with right:
        charts.show(
            charts.line_chart(acc, x="epoch", y="accuracy", series="split", x_title="Epoch",
                              y_title="Accuracy", y_format=".1%", series_order=["Train", "Validation"]),
            key="repro_acc",
        )
    drops = hist.loc[hist["lr"].diff() < 0, "epoch"].tolist()
    if drops:
        st.caption(
            "The learning rate is divided by 10 after epoch "
            + " and ".join(str(int(e)) for e in drops)
            + ". Each drop shows up as a step down in loss and a step up in accuracy."
        )
    charts.table_toggle(hist.round(4), "View the per-epoch log")

# ----------------------------------------------------------------------------------------
# Error analysis
# ----------------------------------------------------------------------------------------
st.subheader("Error analysis")
with_analysis = {name: exp for name, exp in runs.items() if results.read_csv(f"{exp}_per_class.csv") is not None}
if not with_analysis:
    st.info("Per-class results appear here once a full run has finished.", icon=":material/info:")
else:
    picked = st.segmented_control("Model", options=list(with_analysis), default=list(with_analysis)[0],
                                  key="repro_err_model") or list(with_analysis)[0]
    exp = with_analysis[picked]
    per_class = results.read_csv(f"{exp}_per_class.csv")
    per_class["test_err"] = (100.0 - per_class["test_acc"]).round(2)
    per_class = per_class.sort_values("test_err", ascending=False)
    weakest, strongest = per_class.iloc[0], per_class.iloc[-1]

    left, right = st.columns([1, 1], gap="large")
    with left:
        charts.show(
            charts.ranked_bars(
                per_class, category="class", value="test_err", x_title="Test error (%)",
                value_format=".1f", highlight=str(weakest["class"]),
            ),
            key="repro_per_class",
        )
        st.caption(
            f"Hardest class: **{weakest['class']}** with {weakest['test_err']:.1f}% of its test images wrong. "
            f"Easiest: **{strongest['class']}** at {strongest['test_err']:.1f}%."
        )
        charts.table_toggle(per_class.rename(columns={"test_acc": "test accuracy (%)", "test_err": "test error (%)"}))
    with right:
        cm = results.figure(f"{exp}_cm.png")
        if cm:
            st.image(str(cm), width="stretch")
            st.caption("Row-normalised confusion matrix on the 10,000 test images (counts in brackets).")

    wrong = results.figure(f"{exp}_misclassified.png")
    reuse = results.figure(f"{exp}_feature_reuse.png")
    if wrong or reuse:
        a, b = st.columns(2, gap="large")
        if wrong:
            with a:
                st.image(str(wrong), width="stretch")
                st.caption("The first test images this model got wrong, with its confidence in the wrong class.")
        if reuse:
            with b:
                st.image(str(reuse), width="stretch")
                st.caption("Feature reuse in dense block 1 of the trained network (paper Fig. 5).")

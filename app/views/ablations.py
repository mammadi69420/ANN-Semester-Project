"""Ablations: one factor changed at a time from a single fixed baseline."""

import pandas as pd
import streamlit as st

from app.core import charts, results, ui

FACTORS = {
    "growth_rate": {
        "title": "Growth rate k", "owner": "Mohammad Abdul Rehman", "baseline": "12",
        "metric": "Test accuracy (%)", "fmt": ".2f", "unit": "pts", "scale": 1.0,
        "what": "How many feature maps each layer adds. Larger k widens every layer's input and the whole network.",
    },
    "bottleneck": {
        "title": "Bottleneck", "owner": "Mohammad Abdul Rehman", "baseline": "bottleneck_on",
        "metric": "Test accuracy (%)", "fmt": ".2f", "unit": "pts", "scale": 1.0,
        "what": "With the bottleneck, a 1×1 convolution squeezes the concatenated input to 4k channels before "
                "the 3×3 convolution. Both arms have depth 40: 6 bottleneck layers per block, or 12 plain layers.",
    },
    "compression": {
        "title": "Compression θ", "owner": "Muhammad Wajahat", "baseline": "0.5",
        "metric": "Test accuracy (%)", "fmt": ".2f", "unit": "pts", "scale": 1.0,
        "what": "The share of channels a transition layer keeps. θ = 1.0 passes every feature map to the next block.",
    },
    "resolution": {
        "title": "Input resolution", "owner": "Muhammad Wajahat", "baseline": "64x64",
        "metric": "Test ROC-AUC", "fmt": ".4f", "unit": "AUC", "scale": 1.0,
        "what": "The same DenseNet-BC on PneumoniaMNIST at three image sizes. More pixels carry finer lung "
                "texture and cost more compute per image.",
    },
    "dropout": {
        "title": "Dropout p", "owner": "Aiman Aslam", "baseline": "0.0",
        "metric": "Test accuracy (%)", "fmt": ".2f", "unit": "pts", "scale": 1.0,
        "what": "Dropout after every convolution. The paper uses p = 0.2 only when training without data "
                "augmentation; our runs use augmentation.",
    },
    "threshold": {
        "title": "Decision threshold", "owner": "Aiman Aslam", "baseline": "default_0.50",
        "metric": "Test sensitivity", "fmt": ".1%", "unit": "pts", "scale": 100.0,
        "what": "One trained PneumoniaMNIST model, two decision rules: the default 0.50 cut-off, and the "
                "threshold the validation split picks for at least 95% sensitivity.",
    },
}

ui.header(
    "Ablations",
    "Six factors, each changed alone from one fixed baseline with the same seed and the same data split, "
    "so any difference in the result belongs to that factor.",
)

table = results.ablations()
if table is None:
    ui.missing("No ablation results yet.", "python -m experiments.run_ablations --factor all --epochs 20 --num-workers 4")
    st.stop()
if results.is_smoke(table):
    ui.smoke_notice()

table = table.copy()
table["value"] = table["value"].astype(str)

st.markdown(
    "**Fixed baseline** (`configs/baseline.yaml`): DenseNet-BC, depth 40, growth rate k = 12, bottleneck on, "
    "compression θ = 0.5, no dropout, seed 42. CIFAR-10 factors use the 45,000 / 5,000 / 10,000 split of the "
    "reproduction; the two clinical factors use PneumoniaMNIST."
)

present = [f for f in FACTORS if f in set(table["factor"])]
labels = {f: FACTORS[f]["title"] for f in present}
factor = st.segmented_control("Factor", options=present, format_func=lambda f: labels[f], default=present[0],
                              key="abl_factor") or present[0]
meta = FACTORS[factor]
rows = table[table["factor"] == factor].reset_index(drop=True)
baseline_value = next((v for v in rows["value"] if v == meta["baseline"] or v.startswith(meta["baseline"])), None)

st.subheader(meta["title"])
st.markdown(f"{meta['what']}  \n*Run by {meta['owner']} · {rows['dataset'].iloc[0]} · {int(rows['epochs'].iloc[0])} epochs per arm*")

digits = 4 if meta["unit"] == "AUC" else 2
base_row = rows[rows["value"] == baseline_value].iloc[0] if baseline_value is not None else None

left, right = st.columns([3, 2], gap="large")
with left:
    charts.show(
        charts.dot_chart(
            rows, category="value", value="test_metric", x_title=meta["title"], y_title=meta["metric"],
            value_format=meta["fmt"], highlight=baseline_value, height=300,
        ),
        key="abl_dots",
    )
with right:
    st.markdown(
        "The blue dot is the fixed baseline; grey dots change only this factor. The value axis is zoomed "
        "to the range of the arms, so read the printed numbers for the absolute level."
    )
    if base_row is not None and len(rows) > 1:
        others = rows[rows["value"] != baseline_value]
        best = others.loc[others["test_metric"].idxmax()]
        delta = (best["test_metric"] - base_row["test_metric"]) * meta["scale"]
        ratio = best["params"] / base_row["params"]
        direction = "above" if delta > 0 else "below"
        cost = "" if abs(ratio - 1.0) < 0.005 else f" with {ratio:.2f}× the parameters"
        st.markdown(
            f"Strongest alternative: **{best['value']}**, {abs(delta):.{digits}f} {meta['unit']} {direction} the "
            f"baseline on the test split{cost}."
        )
    st.caption(
        "One seed per arm. Differences of a few tenths of a point are within run-to-run noise and "
        "should not be read as effects."
    )

view = rows[["value", "params", "val_metric", "test_metric", "train_time"]].copy()
if base_row is not None:
    view["Δ test vs baseline"] = ((rows["test_metric"] - base_row["test_metric"]) * meta["scale"]).round(digits)
    view["params vs baseline"] = (rows["params"] / base_row["params"]).round(2).astype(str) + "×"
if "note" in rows.columns and rows["note"].notna().any():
    # e.g. the specificity paid for a lower threshold, which the sensitivity column alone hides
    view["note"] = rows["note"].fillna("")
view = view.rename(columns={
    "value": meta["title"], "params": "parameters", "val_metric": "validation",
    "test_metric": "test", "train_time": "train time (s)",
})
st.dataframe(view, hide_index=True, width="stretch",
             column_config={"parameters": st.column_config.NumberColumn(format="localized")})

# ----------------------------------------------------------------------------------------
# Validation curves of the arms
# ----------------------------------------------------------------------------------------
curves = []
for value in rows["value"]:
    hist = results.history(f"ablation_{factor}_{value}")
    if hist is None and value == baseline_value and rows["dataset"].iloc[0] == "CIFAR-10":
        # The shared baseline is trained once, under the growth-rate factor, and reused.
        hist = results.history("ablation_growth_rate_12")
    if hist is not None:
        metric_col = "val_auc" if "val_auc" in hist.columns else "val_acc"
        curves.append(hist[["epoch", metric_col]].rename(columns={metric_col: "score"}).assign(arm=value))
if len(curves) >= 2:
    data = pd.concat(curves)
    is_auc = rows["dataset"].iloc[0] != "CIFAR-10"
    charts.show(
        charts.line_chart(
            data, x="epoch", y="score", series="arm", x_title="Epoch",
            y_title="Validation ROC-AUC" if is_auc else "Validation accuracy",
            y_format=".3f" if is_auc else ".1%", series_order=rows["value"].tolist(), height=300,
        ),
        key="abl_curves",
    )
    st.caption("Validation score per epoch for each arm. Same seed, same split, same schedule.")
    charts.table_toggle(data.pivot(index="epoch", columns="arm", values="score").reset_index().round(4))

# ----------------------------------------------------------------------------------------
# Everything in one table + accuracy against size
# ----------------------------------------------------------------------------------------
st.subheader("All runs in one table")
full = table.copy()
full["factor"] = full["factor"].map(lambda f: FACTORS.get(f, {}).get("title", f))
if "note" in full.columns:
    full["note"] = full["note"].fillna("")
st.dataframe(
    full.rename(columns={
        "value": "setting", "params": "parameters", "val_metric": "validation", "test_metric": "test",
        "train_time": "train time (s)",
    }),
    hide_index=True, width="stretch",
    column_config={
        "parameters": st.column_config.NumberColumn(format="localized"),
        "note": st.column_config.TextColumn(width="large"),
    },
)
st.caption(
    "CIFAR-10 rows report accuracy in percent, resolution rows report ROC-AUC, threshold rows report "
    "sensitivity. The baseline arm appears once per factor and is the same trained network each time."
)

cifar = table[table["dataset"] == "CIFAR-10"].drop_duplicates(subset=["params", "test_metric"]).copy()
if len(cifar) >= 3:
    st.subheader("Accuracy against model size")
    cifar["run"] = cifar.apply(
        lambda r: f"{FACTORS.get(r['factor'], {}).get('title', r['factor'])} = {r['value']}", axis=1
    )
    charts.show(
        charts.scatter(
            cifar, x="params", y="test_metric", label="run", x_title="Parameters (log scale)",
            y_title="CIFAR-10 test accuracy (%)", x_format="~s", y_format=".2f", log_x=True, height=340,
        ),
        key="abl_scatter",
    )
    st.caption("Every distinct CIFAR-10 arm. Points up and to the left buy more accuracy per parameter.")
    charts.table_toggle(cifar[["run", "params", "test_metric"]].rename(
        columns={"params": "parameters", "test_metric": "test accuracy (%)"}))

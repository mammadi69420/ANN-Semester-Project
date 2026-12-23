"""PneumoniaMNIST: baseline vs our DenseNet vs fine-tuned DenseNet-121, thresholds and calibration."""

import pandas as pd
import streamlit as st

from app.core import charts, results, ui

ui.header(
    "PneumoniaMNIST",
    "The same architecture on data the paper never used: 5,856 paediatric chest X-rays at 64×64, "
    "normal versus pneumonia. A missed pneumonia costs more than a false alarm, so the decision "
    "threshold matters as much as the model.",
)

summary = results.pneumonia_summary()
if summary is None:
    ui.missing(
        "No PneumoniaMNIST results yet.",
        "python -m experiments.run_pneumonia --model all --size 64 --epochs 30 --num-workers 4",
    )
    st.stop()
if results.is_smoke(summary):
    ui.smoke_notice()

summary = summary.copy()
summary["name"] = summary["model"].map(lambda m: results.PNEUMONIA_NAMES.get(m, m))
has_default = "sensitivity_at_0.5" in summary.columns and summary["sensitivity_at_0.5"].notna().all()

# ----------------------------------------------------------------------------------------
# Benchmark
# ----------------------------------------------------------------------------------------
tiles = st.columns(len(summary))
for tile, (_, row) in zip(tiles, summary.iterrows()):
    tile.metric(f"{row['name']} · test ROC-AUC", f"{row['auc']:.3f}", help=f"{int(row['params']):,} parameters")

long = pd.concat([
    summary.assign(metric="Sensitivity", value=summary["sensitivity"])[["name", "metric", "value"]],
    summary.assign(metric="Specificity", value=summary["specificity"])[["name", "metric", "value"]],
])
st.subheader("At the calibrated operating point")
charts.show(
    charts.grouped_columns(
        long, category="name", series="metric", value="value", y_title="Share of test cases",
        value_format=".1%", category_order=summary["name"].tolist(), series_order=["Sensitivity", "Specificity"],
        height=300,
    ),
    key="med_operating_point",
)
st.caption(
    "Each model's threshold is chosen on the validation split as the highest one that still catches at "
    "least 95% of pneumonia cases, then applied unchanged to the test split. Sensitivity is the share of "
    "pneumonia cases caught; specificity is the share of normal X-rays correctly cleared."
)

columns = {
    "name": "model", "params": "parameters", "auc": "ROC-AUC", "calibrated_threshold": "threshold",
    "sensitivity": "sensitivity", "specificity": "specificity", "accuracy": "accuracy",
}
if has_default:
    columns.update({"sensitivity_at_0.5": "sens. at 0.50", "specificity_at_0.5": "spec. at 0.50"})
columns.update({"ece_uncal": "ECE before", "ece_cal": "ECE after", "temperature": "T"})
column_config = {label: st.column_config.NumberColumn(format="%.3f")
                 for key, label in columns.items() if key not in ("name", "params")}
column_config["parameters"] = st.column_config.NumberColumn(format="localized")
st.dataframe(
    summary[list(columns)].rename(columns=columns), hide_index=True, width="stretch",
    column_config=column_config,
)

# ----------------------------------------------------------------------------------------
# Threshold explorer
# ----------------------------------------------------------------------------------------
st.subheader("Move the threshold")
available = {
    row["name"]: row
    for _, row in summary.iterrows()
    if isinstance(row.get("experiment"), str) and results.predictions(row["experiment"]) is not None
}
if not available:
    st.info("Saved test probabilities appear here once a full run has finished.", icon=":material/info:")
    st.stop()

picked = st.segmented_control("Model", options=list(available), default=list(available)[-1], key="med_model") \
    or list(available)[-1]
row = available[picked]
preds = results.predictions(row["experiment"])
targets, probs = preds["test_targets"], preds["test_probs_cal"]
calibrated = float(row["calibrated_threshold"])

threshold = st.slider(
    "Flag as pneumonia when the calibrated probability is at least",
    min_value=0.01, max_value=0.99, value=float(min(max(round(calibrated, 2), 0.01), 0.99)), step=0.01,
    key=f"med_threshold_{row['model']}",
)
n_pos, n_neg = int((targets == 1).sum()), int((targets == 0).sum())
at = results.binary_metrics(targets, probs, threshold)
ref = results.binary_metrics(targets, probs, 0.5)

t1, t2, t3, t4 = st.columns(4)
t1.metric("Sensitivity", f"{at['sensitivity']:.1%}", delta=f"{(at['sensitivity'] - ref['sensitivity']) * 100:+.1f} pts vs 0.50")
t2.metric("Specificity", f"{at['specificity']:.1%}", delta=f"{(at['specificity'] - ref['specificity']) * 100:+.1f} pts vs 0.50")
t3.metric("Missed pneumonia", at["fn"], delta=f"{at['fn'] - ref['fn']:+d} vs 0.50", delta_color="inverse",
          help=f"False negatives among the {n_pos} pneumonia test cases")
t4.metric("False alarms", at["fp"], delta=f"{at['fp'] - ref['fp']:+d} vs 0.50", delta_color="inverse",
          help=f"False positives among the {n_neg} normal test cases")

left, right = st.columns([3, 2], gap="large")
with left:
    sweep = results.threshold_sweep(targets, probs)
    charts.show(
        charts.line_chart(
            sweep, x="threshold", y="value", series="metric", x_title="Decision threshold",
            y_title="Share of test cases", y_format=".0%", y_domain=[0, 1], x_domain=[0, 1],
            series_order=["Sensitivity", "Specificity"], rule_x=threshold, rule_label=f"threshold {threshold:.2f}",
            height=320,
        ),
        key="med_sweep",
    )
    st.caption(
        f"Lowering the threshold catches more pneumonia and raises more false alarms. The validation split "
        f"chose {calibrated:.2f} for this model."
    )
    charts.table_toggle(sweep.pivot(index="threshold", columns="metric", values="value").reset_index().round(4))
with right:
    cells = pd.DataFrame([
        {"actual": "Pneumonia", "predicted": "Pneumonia", "count": at["tp"]},
        {"actual": "Pneumonia", "predicted": "Normal", "count": at["fn"]},
        {"actual": "Normal", "predicted": "Pneumonia", "count": at["fp"]},
        {"actual": "Normal", "predicted": "Normal", "count": at["tn"]},
    ])
    charts.show(
        charts.heatmap(
            cells, x="predicted", y="actual", value="count", x_title="Model says", y_title="Test label",
            value_title="Cases", value_format="d", x_order=["Normal", "Pneumonia"],
            y_order=["Normal", "Pneumonia"], height=320, annotate=True,
        ),
        key="med_confusion",
    )
    st.caption(f"Confusion matrix on the {n_pos + n_neg} test X-rays at threshold {threshold:.2f}.")

# ----------------------------------------------------------------------------------------
# Calibration
# ----------------------------------------------------------------------------------------
st.subheader("Can the probabilities be trusted?")
before, ece_before = results.reliability_frame(targets, preds["test_probs"], "Before")
after_label = f"After scaling (T = {float(row['temperature']):.2f})"
after, ece_after = results.reliability_frame(targets, probs, after_label)

c1, c2 = st.columns([2, 3], gap="large")
with c1:
    st.metric("Expected calibration error", f"{ece_after:.2%}",
              delta=f"{(ece_after - ece_before) * 100:+.2f} pts after scaling", delta_color="inverse")
    st.markdown(
        "A calibrated model that says 90% is right nine times out of ten. Temperature scaling divides the "
        "logits by one scalar T fitted on the validation split. It cannot change which class wins, so "
        "ROC-AUC stays the same; it only moves the confidence."
    )
with c2:
    points = pd.concat([before, after])
    charts.show(
        charts.line_chart(
            points, x="confidence", y="accuracy", series="calibration", x_title="Mean confidence in bin",
            y_title="Accuracy in bin", y_format=".0%", y_domain=[0.4, 1.0], x_domain=[0.5, 1.0],
            series_order=["Before", after_label], markers=True, diagonal=[0.5, 1.0], height=300,
        ),
        key="med_reliability",
    )
    st.caption("Points on the grey diagonal are perfectly calibrated; below it the model is overconfident.")
    charts.table_toggle(points.round(4))

# ----------------------------------------------------------------------------------------
# Error analysis figures written by the experiment script
# ----------------------------------------------------------------------------------------
exp = row["experiment"]
wrong, cam, reuse = (results.figure(f"{exp}_misclassified.png"), results.figure(f"{exp}_gradcam.png"),
                     results.figure(f"{exp}_feature_reuse.png"))
if wrong or cam or reuse:
    st.subheader("Where it goes wrong, and where it looks")
    a, b = st.columns([3, 2], gap="large")
    if wrong:
        with a:
            st.image(str(wrong), width="stretch")
            st.caption("Test X-rays this model misclassifies at its calibrated threshold.")
    with b:
        if cam:
            st.image(str(cam), width=280)
            st.caption("Grad-CAM for the pneumonia class on one pneumonia test case.")
        if reuse:
            st.image(str(reuse), width="stretch")
            st.caption("Feature reuse in dense block 1 (paper Fig. 5).")

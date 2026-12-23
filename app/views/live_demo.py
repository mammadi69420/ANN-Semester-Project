"""Live prediction: classify one image, move the clinical threshold, and look inside the network."""

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image

from app.core import charts, inference, results, ui
from app.core.registry import DATASETS

ui.header(
    "Live prediction",
    "Pick an image from the held-out test split or upload your own. The model classifies it on "
    "the spot and shows where it looked.",
)

specs = ui.get_specs()
controls, output = st.columns([5, 7], gap="large")

# ----------------------------------------------------------------------------------------
# Left column: what to run on what
# ----------------------------------------------------------------------------------------
with controls:
    dataset = st.segmented_control(
        "Dataset",
        options=["pneumonia", "cifar10"],
        format_func=lambda d: DATASETS[d]["label"],
        default="pneumonia",
        key="demo_dataset",
    ) or "pneumonia"

    candidates = sorted((s for s in specs if s.dataset == dataset), key=lambda s: not s.trained)
    spec = st.selectbox(
        "Model",
        options=candidates,
        format_func=lambda s: s.label if s.trained else f"{s.label} (untrained)",
        key=f"demo_model_{dataset}",
    )
    ui.model_status(spec)

    source = st.segmented_control(
        "Image", options=["Test-set gallery", "Upload"], default="Test-set gallery", key="demo_source"
    ) or "Test-set gallery"

    image = None
    truth = None  # ground-truth class index, known only for gallery images

    if source == "Test-set gallery":
        entries = results.sample_index(dataset)
        if not entries:
            ui.missing(
                "The sample gallery has not been exported yet.",
                "python scripts/export_demo_assets.py",
            )
        else:
            classes = DATASETS[dataset]["classes"]
            wanted = st.pills("Show class", options=classes, default=None, key=f"demo_class_{dataset}")
            shown = [e for e in entries if wanted is None or e["label_name"] == wanted]
            if wanted is None and len(shown) > 12:
                step = len(shown) / 12
                shown = [shown[int(i * step)] for i in range(12)]

            pick_key = f"demo_pick_{dataset}"
            if st.session_state.get(pick_key) not in {e["file"] for e in entries}:
                st.session_state[pick_key] = shown[0]["file"]

            columns = st.columns(4)
            for i, entry in enumerate(shown):
                with columns[i % 4]:
                    st.image(str(results.sample_path(dataset, entry["file"])), width="stretch")
                    chosen = st.session_state[pick_key] == entry["file"]
                    if st.button(
                        entry["label_name"],
                        key=f"pick_{dataset}_{entry['file']}",
                        type="primary" if chosen else "secondary",
                        width="stretch",
                    ):
                        st.session_state[pick_key] = entry["file"]
                        st.rerun()

            current = next(e for e in entries if e["file"] == st.session_state[pick_key])
            image = Image.open(results.sample_path(dataset, current["file"]))
            truth = int(current["label"])
            st.caption("Images come from the official test split, which no model saw during training or tuning.")
    else:
        hint = "a chest X-ray (any size, converted to 64×64 grayscale)" if dataset == "pneumonia" \
            else "a photo of one object (any size, converted to 32×32 RGB)"
        upload = st.file_uploader(f"Upload {hint}", type=["png", "jpg", "jpeg", "bmp", "webp"], key=f"up_{dataset}")
        if upload is not None:
            image = Image.open(upload)
            image.load()

# ----------------------------------------------------------------------------------------
# Right column: prediction and internals
# ----------------------------------------------------------------------------------------
with output:
    if image is None:
        st.info("Choose an image on the left to run the model.", icon=":material/image:")
        st.stop()

    model = ui.get_model(spec)
    classes = spec.classes
    x = inference.to_tensor(image, spec)
    logits = inference.predict_logits(model, x)
    raw_probs = inference.softmax(logits)

    if dataset == "pneumonia":
        # Same pipeline as the test evaluation: temperature-scale, then apply the threshold
        # that was chosen on the validation split for >= 95% sensitivity.
        probs = inference.softmax(logits, spec.temperature)
        threshold = st.slider(
            "Decision threshold on P(pneumonia)",
            min_value=0.01, max_value=0.99, value=float(np.clip(round(spec.threshold, 2), 0.01, 0.99)), step=0.01,
            help="Flag the X-ray as pneumonia when the calibrated probability reaches this value. "
                 "The default is the threshold our validation split picked for at least 95% sensitivity.",
            key=f"demo_threshold_{spec.id}",
        )
        decided = 1 if probs[1] >= threshold else 0
    else:
        probs = raw_probs
        threshold = None
        decided = int(np.argmax(probs))

    explain = st.selectbox(
        "Grad-CAM: show the evidence for",
        options=list(range(len(classes))),
        index=decided,
        format_func=lambda i: classes[i],
        key=f"demo_explain_{spec.id}_{decided}",
    )
    cam = inference.gradcam(model, x, explain)
    seen = inference.model_input_image(image, spec)

    pic_a, pic_b, verdict = st.columns([1, 1, 1.15], gap="medium")
    with pic_a:
        st.image(inference.upscale(seen), width="stretch")
        st.caption(f"Model input · {spec.input_size}×{spec.input_size}")
    with pic_b:
        st.image(inference.gradcam_overlay(seen, cam), width="stretch")
        st.caption(f"Grad-CAM for “{classes[explain]}” · {cam.shape[0]}×{cam.shape[1]} map")
    with verdict:
        st.caption("Prediction")
        st.markdown(f"### {classes[decided]}")
        if dataset == "pneumonia":
            st.markdown(
                f"P(pneumonia) = **{probs[1]:.1%}**, which is "
                f"{'at or above' if decided == 1 else 'below'} the threshold of **{threshold:.2f}**."
            )
        else:
            st.markdown(f"Confidence **{probs[decided]:.1%}**")
        if truth is not None:
            if truth == decided:
                st.markdown(f":green[:material/check_circle:] Correct. Test label: **{classes[truth]}**")
            else:
                st.markdown(f":red[:material/cancel:] Wrong. Test label: **{classes[truth]}**")

    frame = pd.DataFrame({"class": classes, "probability": probs})
    charts.show(charts.probability_bars(frame, "class", "probability", highlight=classes[decided]), key="demo_probs")

    if dataset == "pneumonia":
        if spec.trained and abs(spec.temperature - 1.0) > 1e-3:
            st.caption(
                f"Probabilities are temperature-scaled (T = {spec.temperature:.2f}), exactly as in our test "
                f"evaluation. Raw softmax for pneumonia: {raw_probs[1]:.1%}."
            )
        st.caption("Coursework demo on a public benchmark. Not a diagnostic tool.")

    # ------------------------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------------------------
    blocks = inference.dense_block_names(model)
    tab_reuse, tab_shapes = st.tabs(["Feature reuse (paper Fig. 5)", "Tensor shapes for this image"])

    with tab_reuse:
        if not blocks:
            st.info(
                "The feature-reuse map reads the weights of our own dense blocks. Select one of our "
                "DenseNet models to see it.",
                icon=":material/info:",
            )
        else:
            block_idx = st.segmented_control(
                "Dense block", options=list(range(1, len(blocks) + 1)), default=1, key=f"reuse_block_{spec.id}"
            ) or 1
            reuse = inference.feature_reuse_frame(model, block_idx)
            n_layers = int(reuse["target"].max())
            reuse["source_axis"] = reuse["source"].map(lambda s: "in" if s == 0 else str(s))
            charts.show(
                charts.heatmap(
                    reuse, x="source_axis", y="target", value="weight",
                    x_title="Source: block input, then layer number", y_title="Target layer",
                    value_title="Mean |weight|", value_format=".4f",
                    x_order=["in"] + [str(i) for i in range(1, n_layers)],
                    y_order=list(range(1, n_layers + 1)),
                    height=max(240, 26 * n_layers + 70),
                ),
                key="demo_reuse",
            )
            st.caption(
                "Each row is one layer of the block; each cell is the average absolute weight that layer puts "
                "on the feature maps supplied by an earlier source. A filled lower triangle means late layers "
                "still read early features directly, which is the paper's feature-reuse argument."
            )
            charts.table_toggle(
                reuse[["target", "source_label", "weight"]].rename(
                    columns={"target": "target layer", "source_label": "source", "weight": "mean |weight|"}
                )
            )

    with tab_shapes:
        features = getattr(model, "features", None)
        if features is None:
            st.info("This baseline is not built from a single `features` stack, so there is no stage-by-stage trace.",
                    icon=":material/info:")
        else:
            x_in = x
            if getattr(model, "resize_to_224", False):
                x_in = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            rows = [{"stage": "input", "channels": x_in.shape[1], "height × width": f"{x_in.shape[2]} × {x_in.shape[3]}"}]
            out = x_in
            with torch.no_grad():
                for name, module in features.named_children():
                    out = module(out)
                    rows.append({
                        "stage": name, "channels": out.shape[1],
                        "height × width": f"{out.shape[2]} × {out.shape[3]}",
                    })
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption(
                "Channels climb by the growth rate k inside every dense block and are cut by θ at each "
                "transition, while the transition's average pool halves the height and width."
            )

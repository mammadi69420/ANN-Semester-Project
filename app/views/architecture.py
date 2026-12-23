"""Architecture explorer: change one DenseNet hyperparameter and watch shapes and parameters move."""

import pandas as pd
import streamlit as st

from app.core import arch, charts, ui

ui.header(
    "Architecture explorer",
    "Build any DenseNet variant from our own modules. Every shape below comes from a real tensor "
    "pushed through the network, and every parameter count is checked against a hand formula.",
)

# ----------------------------------------------------------------------------------------
# Controls
# ----------------------------------------------------------------------------------------
preset_name = st.selectbox("Start from", options=list(arch.PRESETS), key="arch_preset")
preset = arch.PRESETS[preset_name]

# Re-seed the widgets whenever a different preset is chosen.
if st.session_state.get("arch_loaded_preset") != preset_name:
    st.session_state["arch_loaded_preset"] = preset_name
    st.session_state["arch_k"] = preset["growth_rate"]
    st.session_state["arch_layers"] = ", ".join(str(n) for n in preset["layers"])
    st.session_state["arch_bottleneck"] = preset["bottleneck"]
    st.session_state["arch_theta"] = preset["theta"]

c1, c2, c3, c4 = st.columns([1.2, 1.4, 1, 1.2], gap="medium")
with c1:
    k = st.slider("Growth rate k", min_value=4, max_value=48, step=2, key="arch_k",
                  help="Feature maps each layer adds to the block's shared state.")
with c2:
    layers_text = st.text_input("Layers per dense block", key="arch_layers",
                                help="Comma-separated, one number per block, e.g. 12, 12, 12")
with c3:
    bottleneck = st.toggle("Bottleneck (B)", key="arch_bottleneck",
                           help="Adds a 1×1 convolution to 4k channels before each 3×3 convolution.")
with c4:
    theta = st.slider("Compression θ", min_value=0.1, max_value=1.0, step=0.1, key="arch_theta",
                      help="Fraction of channels a transition layer keeps. θ = 1 means no compression.")

try:
    layers = tuple(int(part) for part in layers_text.replace(";", ",").split(",") if part.strip())
except ValueError:
    layers = ()
if not layers or any(n < 1 for n in layers) or len(layers) > 5 or sum(layers) > 120:
    st.error("Enter one to five positive layer counts separated by commas, at most 120 layers in total.",
             icon=":material/error:")
    st.stop()

if preset["input_size"] // (2 ** (len(layers) - 1)) // (1 if preset["small_input"] else 4) < 1:
    st.error("That many blocks would shrink the feature map below 1×1 for this input size.", icon=":material/error:")
    st.stop()

cfg = dict(preset, growth_rate=k, layers=layers, bottleneck=bottleneck, theta=theta)
model = arch.build(cfg)
table = arch.trace(model, cfg["input_size"])

pytorch_total = model.count_parameters()
hand_total = model.count_parameters_hand()
depth = arch.depth(cfg)

# ----------------------------------------------------------------------------------------
# Headline numbers
# ----------------------------------------------------------------------------------------
m1, m2, m3, m4 = st.columns(4)
m1.metric("Depth L", depth, help="1 stem conv + convs in dense blocks + 1 per transition + 1 linear layer")
m2.metric("Parameters (PyTorch)", f"{pytorch_total:,}")
m3.metric("Parameters (hand formula)", f"{hand_total:,}")
m4.metric("Channels into classifier", int(model.num_final_features))

if pytorch_total == hand_total:
    st.markdown(":green[:material/check_circle:] The hand count and `sum(p.numel())` agree exactly.")
else:
    st.markdown(f":red[:material/cancel:] Mismatch of {abs(pytorch_total - hand_total):,} parameters.")

variant = "DenseNet" + ("-B" if bottleneck else "") + ("C" if theta < 1.0 and bottleneck else ("-C" if theta < 1.0 else ""))
st.caption(
    f"{variant}-{depth}, k = {k}. Input {cfg['in_channels']}×{cfg['input_size']}×{cfg['input_size']}, "
    f"{cfg['num_classes']} classes, {'CIFAR-style 3×3 stem' if cfg['small_input'] else 'ImageNet-style 7×7 stem with max-pool'}."
)

# ----------------------------------------------------------------------------------------
# Charts
# ----------------------------------------------------------------------------------------
left, right = st.columns(2, gap="large")

with left:
    st.subheader("Channels entering each layer")
    growth, transitions = arch.channel_growth(table)
    charts.show(
        charts.line_chart(
            growth, x="step", y="channels in", x_title="Module, in network order", y_title="Input channels",
            y_format=",d", height=300,
        ),
        key="arch_growth",
    )
    st.caption(
        "Inside a block every layer receives all earlier feature maps, so its input grows by k per layer: "
        "C_in(l) = k0 + (l − 1)·k. Each transition multiplies the channel count by θ, which is where the line drops."
    )
    charts.table_toggle(growth.rename(columns={"step": "#"}))

with right:
    st.subheader("Where the parameters are")
    totals = arch.stage_totals(table)
    short = (totals["stage"].str.replace("denseblock", "Block ", regex=False)
             .str.replace("transition", "Trans. ", regex=False).str.replace("stem", "Stem", regex=False)
             .str.replace("head", "Head", regex=False))
    charts.show(
        charts.column_chart(
            totals.assign(stage=short), category="stage", value="params", y_title="Parameters",
            value_format=",d", height=300,
        ),
        key="arch_stage_params",
    )
    st.caption(
        "Later blocks cost more because their layers read a wider concatenated input. Bottlenecks cap that "
        "cost: the 3×3 convolution always sees 4k channels instead of the full concatenation."
    )
    charts.table_toggle(totals)

# ----------------------------------------------------------------------------------------
# One layer by hand
# ----------------------------------------------------------------------------------------
st.subheader("Count one layer by hand")
dense_rows = table[table["stage"].str.startswith("denseblock")].reset_index(drop=True)
choice = st.selectbox(
    "Dense layer",
    options=list(range(len(dense_rows))),
    format_func=lambda i: f"{dense_rows.loc[i, 'stage']} · {dense_rows.loc[i, 'module'].split(':')[0]} "
                          f"(input {dense_rows.loc[i, 'channels in']} channels)",
    key="arch_layer_pick",
)
row = dense_rows.loc[choice]
c_in = int(row["channels in"])
if bottleneck:
    st.latex(
        rf"\underbrace{{2\cdot{c_in}}}_{{\text{{BN}}_1}} + \underbrace{{{c_in}\cdot{4 * k}}}_{{1\times1\ \text{{conv}}}} + "
        rf"\underbrace{{2\cdot{4 * k}}}_{{\text{{BN}}_2}} + \underbrace{{{4 * k}\cdot{k}\cdot 9}}_{{3\times3\ \text{{conv}}}}"
        rf" = {int(row['params (hand)']):,}"
    )
else:
    st.latex(
        rf"\underbrace{{2\cdot{c_in}}}_{{\text{{BN}}\ (\gamma,\beta)}} + "
        rf"\underbrace{{9\cdot{c_in}\cdot{k}}}_{{3\times3\ \text{{conv, no bias}}}} = {int(row['params (hand)']):,}"
    )
st.markdown(
    f"PyTorch reports **{int(row['params (PyTorch)']):,}** parameters for this layer"
    f"{' :green[:material/check_circle:]' if row['params (PyTorch)'] == row['params (hand)'] else ' :red[:material/cancel:]'}. "
    "Convolutions carry no bias because the batch-norm shift β that follows already provides one."
)

# ----------------------------------------------------------------------------------------
# Full trace
# ----------------------------------------------------------------------------------------
st.subheader("Shape of every tensor")
st.dataframe(
    table.drop(columns=["spatial"]),
    hide_index=True,
    width="stretch",
    height=420,
    column_config={
        "params (PyTorch)": st.column_config.NumberColumn(format="localized"),
        "params (hand)": st.column_config.NumberColumn(format="localized"),
    },
)
st.caption("Shapes are channels × height × width for a single image; the batch dimension is left out.")

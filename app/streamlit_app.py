"""
CS-320 Project P03: DenseNet Explorer (Streamlit).

Run from the repository root:

    streamlit run app/streamlit_app.py

Pages
    Overview              the idea of the paper and our headline numbers
    Live prediction       classify a test image, move the clinical threshold, see Grad-CAM
    Architecture explorer change k / depth / bottleneck / theta and watch shapes and parameters
    CIFAR-10 reproduction our numbers next to the paper's, curves, error analysis
    PneumoniaMNIST        baseline vs DenseNet vs fine-tuned DenseNet-121, calibration
    Ablations             one-factor-at-a-time table and plots
    Sanity checks         ln(C) initial loss, gradient flow, overfit-one-batch, run live
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(
    page_title="DenseNet Explorer · CS-320 P03",
    page_icon=":material/hub:",
    layout="wide",
)

pages = {
    "Project": [
        st.Page("views/overview.py", title="Overview", icon=":material/home:", default=True),
    ],
    "Demo": [
        st.Page("views/live_demo.py", title="Live prediction", icon=":material/center_focus_strong:"),
        st.Page("views/architecture.py", title="Architecture explorer", icon=":material/account_tree:"),
    ],
    "Results": [
        st.Page("views/reproduction.py", title="CIFAR-10 reproduction", icon=":material/replay:"),
        st.Page("views/medical.py", title="PneumoniaMNIST", icon=":material/radiology:"),
        st.Page("views/ablations.py", title="Ablations", icon=":material/tune:"),
    ],
    "Engineering": [
        st.Page("views/sanity.py", title="Sanity checks", icon=":material/fact_check:"),
    ],
}

navigation = st.navigation(pages)

with st.sidebar:
    st.caption(
        "CS-320 Artificial Neural Networks & Deep Learning · Fall 2026  \n"
        "P03 · Densely Connected Convolutional Networks  \n"
        "Mohammad Abdul Rehman · Muhammad Wajahat · Aiman Aslam"
    )

navigation.run()

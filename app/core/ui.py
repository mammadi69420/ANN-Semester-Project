"""Small Streamlit building blocks shared by every page (cached model access, headers, notices)."""

from __future__ import annotations

from typing import Dict, List, Optional

import streamlit as st
import torch.nn as nn

from app.core import registry
from app.core.registry import ModelSpec


@st.cache_data(show_spinner=False)
def _specs(version: float) -> List[ModelSpec]:
    return registry.load_manifest()


def get_specs() -> List[ModelSpec]:
    """All project models; re-read automatically when the weights are re-exported."""
    return _specs(registry.manifest_mtime())


def spec_by_id(model_id: str) -> Optional[ModelSpec]:
    return next((s for s in get_specs() if s.id == model_id), None)


@st.cache_resource(show_spinner="Loading model weights...")
def _model(model_id: str, version: float) -> nn.Module:
    spec = next(s for s in registry.load_manifest() if s.id == model_id)
    return registry.load_model(spec)


def get_model(spec: ModelSpec) -> nn.Module:
    """One shared, eval-mode CPU copy of a model per weights version."""
    return _model(spec.id, registry.manifest_mtime())


def header(title: str, lead: str) -> None:
    st.title(title)
    st.markdown(f"<p style='font-size:1.05rem; opacity:0.8; margin-top:-0.6rem'>{lead}</p>", unsafe_allow_html=True)


def missing(what: str, command: str) -> None:
    """A page section whose data has not been produced yet: say what is missing and how to make it."""
    st.info(f"{what} Produce it with:", icon=":material/terminal:")
    st.code(command, language="bash")


def smoke_notice() -> None:
    st.warning(
        "These numbers come from a 2-epoch smoke test on a tiny subset. They check that the pipeline "
        "runs; they are not results.",
        icon=":material/science:",
    )


def model_status(spec: ModelSpec) -> None:
    """One line telling the viewer whether the selected model carries trained weights."""
    if not spec.trained:
        st.warning(
            "No trained weights found for this model, so it is running with random initial weights. "
            "Predictions are meaningless until `scripts/export_demo_assets.py` has been run.",
            icon=":material/warning:",
        )
        return
    m: Dict[str, float] = spec.metrics
    if spec.dataset == "cifar10" and "test_acc" in m:
        detail = f"{m['test_acc']:.2f}% test accuracy"
    elif "auc" in m:
        detail = f"test ROC-AUC {m['auc']:.3f}"
    else:
        detail = "trained"
    note = " (smoke-test checkpoint, not a real result)" if spec.epochs <= 2 else ""
    st.caption(f"Trained weights · {spec.epochs} epochs · {spec.params:,} parameters · {detail}{note}")


def fmt_params(n: float) -> str:
    n = float(n)
    if n >= 1e6:
        return f"{n / 1e6:.2f}M"
    if n >= 1e3:
        return f"{n / 1e3:.1f}K"
    return f"{n:.0f}"

"""
Tests for the Streamlit app's core modules (no browser, no trained weights needed).

They pin down the claims the app makes on screen: the shape/parameter trace adds up to the
real parameter count, every registered model builds and predicts, Grad-CAM has the size of
the last convolutional stage, and the threshold metrics agree with scikit-learn.
"""

import numpy as np
import pytest
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix

from app.core import arch, inference, registry, results


@pytest.mark.parametrize("preset", list(arch.PRESETS))
def test_trace_matches_parameter_count(preset):
    cfg = arch.PRESETS[preset]
    model = arch.build(cfg)
    table = arch.trace(model, cfg["input_size"])
    # every row's hand formula equals PyTorch's count, and the rows cover the whole model
    assert (table["params (PyTorch)"] == table["params (hand)"]).all()
    assert int(table["params (PyTorch)"].sum()) == model.count_parameters() == model.count_parameters_hand()


def test_depth_of_paper_models():
    by_name = {name: cfg for name, cfg in arch.PRESETS.items()}
    assert arch.depth(next(c for n, c in by_name.items() if n.startswith("DenseNet-40"))) == 40
    assert arch.depth(next(c for n, c in by_name.items() if n.startswith("DenseNet-BC-100"))) == 100
    assert arch.depth(next(c for n, c in by_name.items() if n.startswith("DenseNet-121"))) == 121


@pytest.mark.parametrize("model_id", list(registry.ARCH_OF))
def test_every_registered_model_predicts(model_id):
    spec = registry.default_spec(model_id)
    model = registry.build_model(spec.arch, spec.kwargs).eval()
    image = Image.fromarray((np.random.RandomState(0).rand(50, 70, 3) * 255).astype("uint8"))
    x = inference.to_tensor(image, spec)
    assert x.shape == (1, registry.DATASETS[spec.dataset]["in_channels"], spec.input_size, spec.input_size)

    logits = inference.predict_logits(model, x)
    assert logits.shape == (len(spec.classes),)
    probs = inference.softmax(logits, temperature=1.7)
    assert probs.min() >= 0 and abs(float(probs.sum()) - 1.0) < 1e-5

    cam = inference.gradcam(model, x, target_class=0)
    assert cam.ndim == 2 and 0.0 <= float(cam.min()) and float(cam.max()) <= 1.0
    overlay = inference.gradcam_overlay(inference.model_input_image(image, spec), cam, size=96)
    assert overlay.size == (96, 96)


def test_pretrained_wrapper_gets_7x7_gradcam():
    # 64x64 X-rays are upsampled to 224x224 inside the model, so the last stage is 7x7, not 2x2
    spec = registry.default_spec("pneumonia_pretrained_densenet121")
    model = registry.build_model(spec.arch, spec.kwargs).eval()
    cam = inference.gradcam(model, torch.zeros(1, 1, 64, 64), target_class=1)
    assert cam.shape == (7, 7)


def test_feature_reuse_frame_is_lower_triangular():
    spec = registry.default_spec("cifar10_densenet40")
    model = registry.build_model(spec.arch, spec.kwargs)
    assert len(inference.dense_block_names(model)) == 3
    frame = inference.feature_reuse_frame(model, 1)
    # layer l of a 12-layer block reads the block input plus l-1 earlier layers: 1 + 2 + ... + 12 cells
    assert len(frame) == 12 * 13 // 2
    assert (frame["weight"] >= 0).all()


def test_binary_metrics_agree_with_sklearn():
    rng = np.random.RandomState(1)
    targets = rng.randint(0, 2, size=300)
    probs = np.clip(targets * 0.35 + rng.rand(300) * 0.65, 0, 1)
    for threshold in (0.2, 0.5, 0.8):
        got = results.binary_metrics(targets, probs, threshold)
        tn, fp, fn, tp = confusion_matrix(targets, (probs >= threshold).astype(int)).ravel()
        assert got["sensitivity"] == pytest.approx(tp / (tp + fn))
        assert got["specificity"] == pytest.approx(tn / (tn + fp))
        assert got["accuracy"] == pytest.approx((tp + tn) / 300)


def test_threshold_sweep_is_monotonic():
    rng = np.random.RandomState(2)
    targets = rng.randint(0, 2, size=200)
    probs = rng.rand(200)
    sweep = results.threshold_sweep(targets, probs)
    sens = sweep[sweep["metric"] == "Sensitivity"].sort_values("threshold")["value"].to_numpy()
    spec = sweep[sweep["metric"] == "Specificity"].sort_values("threshold")["value"].to_numpy()
    # raising the threshold can only lose positives and gain negatives
    assert (np.diff(sens) <= 1e-12).all() and (np.diff(spec) >= -1e-12).all()

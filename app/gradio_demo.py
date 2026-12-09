"""
Owner: Aiman Aslam (Experiments Lead)
Module: gradio_demo
Reference: Huang et al. (CVPR 2017) Figure 5 & Medical Diagnosis Demonstration

Gradio Interactive Demonstration:
1. Dataset Selector: CIFAR-10 (10 classes) or PneumoniaMNIST (Normal vs Pneumonia).
2. Input Interface: Upload an image or select from a pre-loaded gallery.
3. Real-Time Prediction: Class probability breakdown and top-1 predicted label.
4. Clinical Decision Threshold Slider (PneumoniaMNIST):
   - Interactive slider [0.01 - 0.99] allowing clinicians to adjust sensitivity.
   - Displays real-time triage outcome at the chosen clinical operating point.
5. Architectural Internals Visualization:
   - Fig. 5 Feature-Reuse Heatmap: Average absolute convolution weights from each layer
     to all its preceding layers in a dense block, demonstrating how deeper layers
     directly reuse earlier feature maps.
   - Grad-CAM Saliency Map: Spatial heatmap overlaid on the input image.
6. Colab & Local Compatibility:
   - Supports share=True for public links on Google Colab.
   - Degrades gracefully with a clear banner if trained weights are not yet present.
"""

import os
import argparse
from typing import Tuple, Dict, Any, Optional, List
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import gradio as gr

from src.models.densenet import densenet40_cifar, DenseNet
from src.models.pretrained import get_pretrained_densenet121
from src.data.cifar import CIFAR10_CLASSES
from src.eval.internals import generate_feature_reuse_heatmap, compute_gradcam

# Global cached models
_MODELS: Dict[str, Any] = {}
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _find_first_existing(candidates: List[str]) -> Optional[str]:
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return None


def load_demo_models(
    cifar_checkpoint: Optional[str] = None,
    pneumonia_checkpoint: Optional[str] = None,
) -> Dict[str, Tuple[nn.Module, bool, str]]:
    """Loads best available CIFAR and Pneumonia models, falling back cleanly if untrained."""
    models = {}

    if cifar_checkpoint is None:
        cifar_checkpoint = _find_first_existing([
            "checkpoints/cifar10_densenet40_300ep_best_val.pt",
            "checkpoints/cifar10_densenet40_100ep_best_val.pt",
            "checkpoints/cifar10_densenet40_smoke_best_val.pt",
        ])

    # 1. CIFAR-10 Model (DenseNet-40)
    cifar_model = densenet40_cifar(growth_rate=12, num_classes=10, in_channels=3).to(_DEVICE)
    cifar_trained = False
    cifar_ckpt_label = "untrained (random init)"
    if cifar_checkpoint and os.path.exists(cifar_checkpoint):
        try:
            try:
                ckpt = torch.load(cifar_checkpoint, map_location=_DEVICE, weights_only=False)
            except TypeError:
                ckpt = torch.load(cifar_checkpoint, map_location=_DEVICE)
            cifar_model.load_state_dict(ckpt["model_state_dict"])
            cifar_trained = True
            cifar_ckpt_label = os.path.basename(cifar_checkpoint)
            print(f"[Demo] Loaded trained CIFAR model from {cifar_checkpoint}")
        except Exception as e:
            print(f"[Demo] Could not load CIFAR checkpoint ({e}). Using initialized weights.")
    cifar_model.eval()
    models["CIFAR-10"] = (cifar_model, cifar_trained, cifar_ckpt_label)

    # 2. Pneumonia Model (prefer pretrained DenseNet-121 if trained, else custom DenseNet-BC-64)
    if pneumonia_checkpoint is None:
        pneumonia_checkpoint = _find_first_existing([
            "checkpoints/pneumonia_pretrained_densenet121_64_50ep_best_val.pt",
            "checkpoints/pneumonia_pretrained_densenet121_64_30ep_best_val.pt",
            "checkpoints/pneumonia_pretrained_densenet121_64_25ep_best_val.pt",
            "checkpoints/pneumonia_custom_densenet_64_50ep_best_val.pt",
            "checkpoints/pneumonia_custom_densenet_64_30ep_best_val.pt",
            "checkpoints/pneumonia_custom_densenet_64_25ep_best_val.pt",
            "checkpoints/pneumonia_custom_densenet_64_smoke_best_val.pt",
        ])

    use_densenet121 = bool(pneumonia_checkpoint and "pretrained_densenet121" in pneumonia_checkpoint)
    if use_densenet121:
        pneumonia_model = get_pretrained_densenet121(
            num_classes=2, in_channels=1, pretrained=False, resize_to_224=False
        ).to(_DEVICE)
    else:
        pneumonia_model = DenseNet(
            growth_rate=12,
            block_config=(6, 6, 6),
            num_init_features=24,
            bottleneck=True,
            theta=0.5,
            in_channels=1,
            num_classes=2,
            small_input=True,
        ).to(_DEVICE)

    pneumonia_trained = False
    pneumonia_ckpt_label = "untrained (random init)"
    if pneumonia_checkpoint and os.path.exists(pneumonia_checkpoint):
        try:
            try:
                ckpt = torch.load(pneumonia_checkpoint, map_location=_DEVICE, weights_only=False)
            except TypeError:
                ckpt = torch.load(pneumonia_checkpoint, map_location=_DEVICE)
            pneumonia_model.load_state_dict(ckpt["model_state_dict"])
            pneumonia_trained = True
            pneumonia_ckpt_label = os.path.basename(pneumonia_checkpoint)
            print(f"[Demo] Loaded trained Pneumonia model from {pneumonia_checkpoint}")
        except Exception as e:
            print(f"[Demo] Could not load Pneumonia checkpoint ({e}). Using initialized weights.")
    pneumonia_model.eval()
    models["PneumoniaMNIST"] = (pneumonia_model, pneumonia_trained, pneumonia_ckpt_label)

    return models


def predict(
    image: Optional[Image.Image],
    dataset_choice: str,
    threshold: float,
    internals_choice: str,
) -> Tuple[str, Dict[str, float], Optional[Image.Image], str]:
    """Main Gradio prediction callback."""
    if image is None:
        return "Please upload an image.", {}, None, ""

    global _MODELS
    if not _MODELS:
        _MODELS = load_demo_models()

    model, is_trained, ckpt_label = _MODELS[dataset_choice]

    if not is_trained:
        status_note = "⚠️ Running in DEMO MODE (Model has untrained weights). Train via Colab/scripts to save checkpoints."
    elif "smoke" in ckpt_label:
        status_note = f"⚠️ Loaded smoke-test checkpoint: `{ckpt_label}` (run full Colab training for production accuracy)."
    else:
        status_note = f"✅ Loaded trained checkpoint: `{ckpt_label}`"

    if dataset_choice == "CIFAR-10":
        # Preprocess 32x32 RGB
        preprocess = transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2470, 0.2435, 0.2616]),
        ])
        input_tensor = preprocess(image.convert("RGB")).unsqueeze(0).to(_DEVICE)

        with torch.no_grad():
            logits = model(input_tensor)
            probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

        class_names = CIFAR10_CLASSES
        prob_dict = {class_names[i]: float(probs[i]) for i in range(10)}
        top_idx = int(np.argmax(probs))
        summary_text = f"**Predicted Class:** `{class_names[top_idx]}` ({probs[top_idx] * 100:.2f}%)"

    else:
        # PneumoniaMNIST: 64x64 Grayscale
        preprocess = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5719], std=[0.1684]),
        ])
        input_tensor = preprocess(image).unsqueeze(0).to(_DEVICE)

        with torch.no_grad():
            logits = model(input_tensor)
            probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

        p_pneumonia = float(probs[1])
        prob_dict = {"Normal": float(probs[0]), "Pneumonia": p_pneumonia}

        diagnosed = "Pneumonia" if p_pneumonia >= threshold else "Normal"
        summary_text = (
            f"**Triage Diagnosis (Threshold = {threshold:.2f}):** `{diagnosed}`\n\n"
            f"- Normal Probability: {probs[0] * 100:.1f}%\n"
            f"- Pneumonia Probability: {probs[1] * 100:.1f}%\n"
            f"- Operating Point: High-Sensitivity Calibrated Rule"
        )

    # Internals visualization
    internals_img = None
    if internals_choice == "Feature-Reuse Heatmap (Fig. 5)":
        internals_img = generate_feature_reuse_heatmap(model, block_idx=1)
    elif internals_choice == "Grad-CAM Saliency Map":
        target_c = 1 if dataset_choice == "PneumoniaMNIST" else int(np.argmax(probs))
        try:
            internals_img = compute_gradcam(model, input_tensor, target_class=target_c)
        except Exception as e:
            print(f"[Grad-CAM Error] {e}")

    return summary_text, prob_dict, internals_img, status_note


def build_app() -> gr.Blocks:
    """Builds the Gradio user interface."""
    with gr.Blocks(title="CS-320 DenseNet Diagnostic Explorer") as demo:
        gr.Markdown(
            """
            # CS-320 Project P03: DenseNet Diagnostic Explorer
            ### *Densely Connected Convolutional Networks (Huang et al., CVPR 2017)*
            **Team:** Mohammad Abdul Rehman (Lead) | Muhammad Wajahat | Aiman Aslam
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                input_image = gr.Image(type="pil", label="Input Image")
                dataset_choice = gr.Radio(
                    choices=["CIFAR-10", "PneumoniaMNIST"],
                    value="PneumoniaMNIST",
                    label="Select Target Dataset",
                )
                threshold_slider = gr.Slider(
                    minimum=0.01,
                    maximum=0.99,
                    value=0.50,
                    step=0.01,
                    label="Clinical Sensitivity Threshold (PneumoniaMNIST)",
                    info="Adjust operating threshold for >=95% sensitivity in clinical triage",
                )
                internals_choice = gr.Radio(
                    choices=["Feature-Reuse Heatmap (Fig. 5)", "Grad-CAM Saliency Map", "None"],
                    value="Feature-Reuse Heatmap (Fig. 5)",
                    label="Internal Network Visualization",
                )
                submit_btn = gr.Button("Run Inference & Diagnostic View", variant="primary")

            with gr.Column(scale=1):
                status_banner = gr.Markdown("")
                summary_output = gr.Markdown("### Prediction Results will appear here.")
                prob_output = gr.Label(num_top_classes=5, label="Predicted Probabilities")
                internals_output = gr.Image(type="pil", label="Internals: Feature-Reuse / Saliency Map")

        submit_btn.click(
            fn=predict,
            inputs=[input_image, dataset_choice, threshold_slider, internals_choice],
            outputs=[summary_output, prob_output, internals_output, status_banner],
        )

    return demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true", help="Create public Colab Gradio share link")
    parser.add_argument("--port", type=int, default=7860, help="Port to listen on")
    args = parser.parse_args()

    app = build_app()
    app.launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()

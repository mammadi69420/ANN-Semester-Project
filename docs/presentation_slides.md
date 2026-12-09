# CS-320 Project P03 Presentation Deck (10 Min Talk + 5 Min Live Demo)
**Paper:** *Densely Connected Convolutional Networks* (Huang et al., CVPR 2017)  
**Team:** Mohammad Abdul Rehman (Paper Lead) · Muhammad Wajahat (Data Lead) · Aiman Aslam (Experiments Lead)

---

## Slide 1: Title & Team Roles (0:30) — *Mohammad*
- **Project P03:** Reproducing & Extending DenseNet in PyTorch
- **Goals:** (1) From-scratch DenseNet + `torchvision` equivalence, (2) CIFAR-10+ reproduction vs. ResNet-56, (3) PneumoniaMNIST medical transfer + clinical calibration, (4) 6 OFAT ablations & live Gradio demo.

## Slide 2: Motivation & Core Idea (1:00) — *Mohammad*
- **Problem:** Vanishing gradients & redundant features in very deep CNNs.
- **ResNet vs. DenseNet:** Addition ($\mathbf{x}_l = H_l(\mathbf{x}_{l-1}) + \mathbf{x}_{l-1}$) vs. Concatenation ($\mathbf{x}_l = H_l([\mathbf{x}_0, \dots, \mathbf{x}_{l-1}])$).
- **Growth Rate $k$:** Narrow layers ($k=12$) add $k$ fresh channels per layer; $C_{\text{in}}(l) = k_0 + (l-1)k$.

## Slide 3: Architecture, Tensor Shapes & Hand Count (1:30) — *Mohammad*
- Show 1-page diagram: Stem `(B,16,32,32)` $\to$ Block 1 `(B,160,32,32)` $\to$ Transition 1 `(B,160,16,16)` $\to$ Block 2 `(B,304,16,16)` $\to$ Transition 2 `(B,304,8,8)` $\to$ Block 3 `(B,448,8,8)` $\to$ Head `(B,10)`.
- **Hand Parameter Proof:** Block 1 Layer 1 = $2(16) + 9(16)(12) = 1,760$ params; DenseNet-40 = `1,019,722`; DenseNet-BC-100 = `769,162`.
- **Beyond-the-Lecture Proof:** Custom `densenet121_custom` matches `torchvision.models.densenet121` (`7,978,856` params, logit diff $<10^{-5}$).

## Slide 4: Datasets & PyTorch Debugging Checklist (1:30) — *Wajahat*
- **CIFAR-10+:** 45k / 5k / 10k split (`seed=42`), train-only normalization stats, crop+flip augmentation.
- **PneumoniaMNIST:** 4,708 / 524 / 624 ($64\times 64$ grayscale), `1:2.88` class imbalance $\to$ inverse-frequency class-weighted `CrossEntropyLoss`.
- **Sanity & LR Checks:** Initial loss `2.3040` $\approx \ln(10)$, `119/119` non-zero gradients, 1-batch overfit `0.0001`, LR range test (`1e-6` to `2.0`).

## Slide 5: CIFAR-10+ Reproduction Results (1:30) — *Mohammad*
- Show `results/reproduction_summary.csv` & `results/reproduction_comparison.png`: DenseNet-40 vs. DenseNet-BC-100 vs. ResNet-56 alongside paper numbers (`5.24%`, `4.51%`, `6.97%`).
- Discuss parameter efficiency (0.77M BC-100 vs. 0.85M ResNet-56) and epoch-budget gap analysis.

## Slide 6: PneumoniaMNIST Transfer & Clinical Calibration (1:30) — *Aiman*
- Show `results/pneumonia_summary.csv` & `results/pneumonia_comparison.png`: `SimpleCNN` vs. `Custom DenseNet-BC` vs. `Pretrained DenseNet-121`.
- **Clinical Expert Module:** Validation-selected threshold for $\ge 95\%$ sensitivity (`*_tradeoff.png`) + post-hoc Temperature Scaling reducing ECE (`*_reliability.png`).

## Slide 7: Systematic OFAT Ablations (1:30) — *Wajahat & Aiman*
- Fixed baseline (`configs/baseline.yaml`, `seed=42`): Growth rate $k \in \{8,12,24\}$, Bottleneck on/off, Compression $\theta \in \{0.5,1.0\}$, Pneumonia resolution $\{28,64,128\}$, Dropout $\{0.0,0.2\}$, Clinical threshold.
- Show `results/ablations.csv` and `results/ablation_*.png` key takeaways.

## Slide 8: Error Analysis, Model Internals & Bug Diary (1:00) — *Aiman*
- Show confusion matrices, misclassified sample grids, Figure 5 feature-reuse heatmap, and Grad-CAM overlay on chest X-rays.
- Highlight 3 real bugs solved (`Subset` import, single-batch Adam overfit, train-only normalization).

---

## Live Demo Script (5 Minutes) — *All Members*
1. Launch `python -m app.gradio_demo --share` (or Colab Section 10).
2. **CIFAR-10 Tab:** Upload/select a test image, show top-5 probabilities and **Feature-Reuse Heatmap (Fig. 5)**.
3. **PneumoniaMNIST Tab:** Upload chest X-ray, toggle **Clinical Sensitivity Threshold** slider from `0.50` to calibrated threshold, and switch internals view to **Grad-CAM Saliency Map** to highlight lung opacity focus.
4. **Q&A Readiness:** See `docs/viva_prep.md` for live hyperparameter-change walkthroughs.

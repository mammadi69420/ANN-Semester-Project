# CS-320 Project P03 Final Report: Densely Connected Convolutional Networks
**Course:** CS-320: Artificial Neural Networks & Deep Learning (Fall 2026, NBC NUST)  
**Project:** P03 — Densely Connected Convolutional Networks (DenseNet, Huang et al., CVPR 2017)  
**Authors:** Mohammad Abdul Rehman (Team & Paper Lead) · Muhammad Wajahat (Data & Pipeline Lead) · Aiman Aslam (Experiments Lead)

---

## Abstract
We present a from-scratch PyTorch implementation and empirical study of Densely Connected Convolutional Networks (DenseNet, Huang et al., CVPR 2017). DenseNet replaces ResNet's additive identity skip connections with channel-wise feature concatenation, $\mathbf{x}_l = H_l([\mathbf{x}_0, \mathbf{x}_1, \dots, \mathbf{x}_{l-1}])$, yielding direct gradient highways and pervasive feature reuse. We reproduce DenseNet-40 ($k=12$, 1.02M params) and DenseNet-BC-100 ($k=12$, 0.77M params) on CIFAR-10+ alongside a ResNet-56 baseline (0.85M params), verifying exact parameter counts and matching `torchvision.models.densenet121` output equivalence (`atol=1e-5`). We then extend the architecture to MedMNIST PneumoniaMNIST ($64\times 64$ grayscale chest X-rays), comparing a 5-layer SimpleCNN baseline, a custom DenseNet-BC, and a fine-tuned pretrained DenseNet-121 under class-weighted loss, validation-calibrated $\ge 95\%$ clinical sensitivity thresholding, and Temperature Scaling. Finally, we evaluate six one-factor-at-a-time ablations (growth rate $k$, bottleneck, compression $\theta$, dropout, input resolution, and decision threshold) from a fixed baseline (`configs/baseline.yaml`), accompanied by confusion-matrix, misclassified-grid, Figure 5 feature-reuse, and Grad-CAM analyses.

---

## 1. Paper Overview & Theoretical Analysis (~1 Page)

### 1.1 Vanishing Gradients and Dense Connectivity
Deep feedforward networks suffer from vanishing gradients as depth increases because supervision signals traverse dozens of sequential transformations. ResNets (He et al., 2016) mitigate this via additive identity skips ($\mathbf{x}_l = H_l(\mathbf{x}_{l-1}) + \mathbf{x}_{l-1}$), which preserves gradient flow but linearly superimposes earlier and later feature maps.

DenseNet connects **every layer to every subsequent layer** inside a dense block via channel concatenation:
$$\mathbf{x}_l = H_l([\mathbf{x}_0, \mathbf{x}_1, \dots, \mathbf{x}_{l-1}]), \qquad C_{\text{in}}(l) = k_0 + (l - 1) \times k$$
Each composite function $H_l$ uses pre-activation $\text{BN} \to \text{ReLU} \to \text{Conv}_{3\times 3}$ (no bias, since BN's $\beta$ absorbs constant shift) and outputs a narrow $k$ channels (**growth rate**).

```text
Input x0 (k0 ch) ──┬──────────────────┬──────────────────┐
                   ▼                  │                  │
Layer 1:          H1([x0]) ──► x1 ────┼──────┐           │
                                      ▼      ▼           │
Layer 2:                             H2([x0, x1]) ──► x2 │
                                             │           │
Layer 3:                                    [x0, x1, x2] ┴──► H3(...)
```

### 1.2 Bottleneck (DenseNet-B), Compression (DenseNet-C), and Beyond-the-Lecture Verification
- **DenseNet-B:** Inserts $\text{BN} \to \text{ReLU} \to \text{Conv}_{1\times 1}$ outputting $4k$ channels before the $3\times 3$ convolution to prevent quadratic parameter blow-up when $C_{\text{in}}(l)$ grows large.
- **DenseNet-C:** Transition layers between blocks execute $\text{BN} \to \text{ReLU} \to \text{Conv}_{1\times 1} \to \text{AvgPool}_{2\times 2}$, reducing spatial dimensions by $2\times$ and channels from $m$ to $\lfloor \theta \cdot m \rfloor$ ($\theta = 0.5$ in DenseNet-BC).
- **Hand Parameter Proof (DenseNet-40, Block 1 Layer 1: $C_{\text{in}}=16, k=12$):**
  $\text{BN}(16) = 2\times 16 = 32$; $\text{Conv}_{3\times 3}(16 \to 12) = 16 \times 12 \times 9 = 1,728$; **Total $= 1,760$** parameters. Across all 40 layers, analytical hand counts match PyTorch `sum(p.numel())` identically (**1,019,722** for DenseNet-40; **769,162** for DenseNet-BC-100), and our custom `densenet121_custom` matches `torchvision.models.densenet121` (`7,978,856` params, forward logit max diff $< 10^{-5}$).

---

## 2. Reproduction on CIFAR-10+ (~1 Page)

### 2.1 Experimental Setup
- **Splits & Zero-Leakage Normalization:** 45,000 train / 5,000 validation (`seed=42`) + 10,000 test; per-channel mean `[0.4917, 0.4823, 0.4467]` and std `[0.2471, 0.2435, 0.2616]` computed strictly on the 45k training split (the commonly quoted `0.4914 / 0.4822 / 0.4465` are the statistics of all 50,000 training images, which would include our validation images; `tests/test_data.py` recomputes ours from the raw pixels).
- **Augmentation (CIFAR-10+):** `RandomCrop(32, padding=4)` and `RandomHorizontalFlip(p=0.5)`.
- **Optimization:** SGD with Nesterov momentum `0.9`, weight decay `1e-4`, batch size `64`, initial LR `0.1` decayed by `0.1` at 50% and 75% of epochs, mixed precision (`AMP`). Every run in this report was trained on one NVIDIA RTX 4060 Laptop GPU (8 GB) with seed 42.

### 2.2 Reproduction Results & Gap Analysis
| Model | Parameters (ours) | Parameters (paper) | Epochs (ours / paper) | Test error, ours (%) | Test error, paper (%) | Gap (pts) | Best val. accuracy (%) | Training time (min) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DenseNet-40 (k=12) | 1,019,722 | 1.0M | 40 / 300 | 8.38 | 5.24 | +3.14 | 92.42 | 22 |
| DenseNet-BC-100 (k=12) | 769,162 | 0.8M | 40 / 300 | 7.84 | 4.51 | +3.33 | 92.88 | 35 |
| ResNet-56 | 855,770 | 0.85M | 40 / 300 | 8.63 | 6.97 | +1.66 | 91.52 | 14 |

DenseNet-40 (k=12) reaches **8.38%** test error after 40 epochs, 3.14 points above the 5.24% that Huang et al. (2017) report after a full schedule. DenseNet-BC-100 (k=12) reaches **7.84%** test error after 40 epochs, 3.33 points above the 4.51% that Huang et al. (2017) report after a full schedule. ResNet-56 reaches **8.63%** test error after 40 epochs, 1.66 points above the 6.97% that He et al. (2016) report after a full schedule.

**Ranking.** Ordered by test error we get DenseNet-BC-100 (k=12) (7.84%) < DenseNet-40 (k=12) (8.38%) < ResNet-56 (8.63%), the same order as the published numbers.

**Per-class errors (DenseNet-40 (k=12)).** The hardest class is *cat* (15.8% error) and the easiest is *automobile* (3.0% error); the confusion matrix is in `results/cifar10_densenet40_40ep_cm.png`.

**Why a gap to the paper is expected.** Our protocol differs from the published one in four ways:
1. **Schedule length.** The paper trains for 300 epochs with learning-rate drops at epochs 150 and 225. We keep the same shape (drops at 50% and 75%) but compress it into the epoch budget shown in the table, so the network spends far fewer epochs at each learning rate.
2. **Training set and model selection.** The paper's final models are trained on all 50,000 training images and the error is read at the last epoch. We train on 45,000, hold out 5,000 for validation, and report the test error of the checkpoint with the best validation accuracy.
3. **One run.** Each model was trained once (seed 42), so we have no estimate of run-to-run variance.
4. **Reference for ResNet-56.** The 6.97% is from He et al. (2016), whose schedule (64k iterations at batch size 128) differs from both the DenseNet paper's and ours. Their CIFAR networks also use parameter-free zero-padding shortcuts where the width changes (853,018 parameters); our ResNet-56 uses a 1×1 convolution with batch normalisation at those two points, which adds 2,752 parameters (855,770 in total).

The training curves of every run are in `results/cifar10_*_curves.png` and in the Streamlit app (page *CIFAR-10 reproduction*).

---

## 3. Extension: MedMNIST PneumoniaMNIST (~1 Page)

### 3.1 Dataset & Class Imbalance Strategy
PneumoniaMNIST (Kermany et al., 2018; MedMNIST v2/v3) contains pediatric chest X-rays across 4,708 train / 524 validation / 624 test images ($64\times 64$ grayscale, train-only stats `mean=0.5717, std=0.1741`; each resolution in the ablation is normalised with the statistics of its own training split). The training split exhibits a `1 : 2.88` class imbalance (1,214 Normal vs. 3,494 Pneumonia). We use inverse-frequency class-weighted `CrossEntropyLoss` ($w_{\text{Normal}} \approx 1.94$, $w_{\text{Pneumonia}} \approx 0.67$) rather than oversampling so posterior calibration is not distorted.

### 3.2 Benchmark Comparison (`simple_cnn` vs. `custom_densenet` vs. `pretrained_densenet121`)
All three models see the same $64\times 64$ images and share one recipe: SGD (momentum `0.9`, weight decay `1e-4`), learning rate `1e-3` with cosine annealing, batch size `64`, class-weighted cross-entropy. For each model the checkpoint with the best validation ROC-AUC is evaluated once on the test split. The pretrained DenseNet-121 upsamples the image to $224\times 224$ inside the model (as CheXNet does), and its first convolution is collapsed to one input channel by summing the ImageNet RGB filters.

| Model | Parameters | Epochs | ROC-AUC | Threshold τ | Sens. at τ | Spec. at τ | Acc. at τ | F1 at τ | Sens. at 0.5 | Spec. at 0.5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Simple CNN (baseline) | 234,034 | 30 | 0.9674 | 0.820 | 0.977 | 0.778 | 0.902 | 0.926 | 0.990 | 0.603 |
| DenseNet-BC (k=12), ours, from scratch | 174,626 | 30 | 0.9345 | 0.373 | 0.967 | 0.637 | 0.843 | 0.885 | 0.941 | 0.731 |
| DenseNet-121, ImageNet-pretrained, fine-tuned | 6,949,634 | 30 | 0.9795 | 0.785 | 0.969 | 0.859 | 0.928 | 0.944 | 0.990 | 0.812 |

The best test ROC-AUC is **0.9795** (DenseNet-121, ImageNet-pretrained, fine-tuned); the lowest is 0.9345 (DenseNet-BC (k=12), ours, from scratch). Our from-scratch DenseNet-BC (174,626 parameters) is 0.0329 AUC below the simple CNN baseline (234,034 parameters).

**Effect of the validation-chosen threshold** (τ is picked on the validation split for at least 95% sensitivity, then applied unchanged to the test split):
- Simple CNN (baseline): τ = 0.820 moves test sensitivity from 0.990 to 0.977 and specificity from 0.603 to 0.778.
- DenseNet-BC (k=12), ours, from scratch: τ = 0.373 moves test sensitivity from 0.941 to 0.967 and specificity from 0.731 to 0.637.
- DenseNet-121, ImageNet-pretrained, fine-tuned: τ = 0.785 moves test sensitivity from 0.990 to 0.969 and specificity from 0.812 to 0.859.

---

## 4. Systematic Ablations & Debugging (~1.5 Pages)

### 4.1 One-Factor-At-A-Time (OFAT) Protocol (`configs/baseline.yaml`)
Every ablation alters **one factor** from a fixed baseline (`DenseNet-BC-40`, $k=12$, bottleneck=True, $\theta=0.5$, dropout=$0.0$, seed=$42$):
1. **Growth Rate $k \in \{8, 12, 24\}$** (capacity vs. memory/parameter scaling)
2. **Bottleneck On vs. Off** (`DenseNet-BC` vs. `DenseNet-C`)
3. **Compression $\theta \in \{0.5, 1.0\}$** (transition channel pruning)
4. **Input Resolution $\{28, 64, 128\}$ on PneumoniaMNIST** (spatial detail vs. compute)
5. **Dropout $p \in \{0.0, 0.2\}$** (regularization under augmentation)
6. **Decision Threshold ($0.50$ vs. Calibrated $\ge 95\%$ Sensitivity on PneumoniaMNIST)**

The stem width follows the paper's rule in every arm ($2k$ channels with a bottleneck, 16 without), the bottleneck-off arm keeps depth 40 by using 12 plain layers per block instead of 6 bottleneck pairs, and the shared baseline network is trained once and reused as the baseline arm of each CIFAR-10 factor.

| Factor | Setting | Dataset | Parameters | Metric | Validation | Test | Epochs | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Growth rate k | 8 | CIFAR-10 | 79,850 | test accuracy (%) | 86.22 | 85.82 | 20 |  |
| Growth rate k | 12 (baseline) | CIFAR-10 | 176,122 | test accuracy (%) | 88.16 | 87.69 | 20 |  |
| Growth rate k | 24 | CIFAR-10 | 690,346 | test accuracy (%) | 90.38 | 90.23 | 20 |  |
| Bottleneck | bottleneck_on (baseline) | CIFAR-10 | 176,122 | test accuracy (%) | 88.16 | 87.69 | 20 |  |
| Bottleneck | bottleneck_off | CIFAR-10 | 578,090 | test accuracy (%) | 89.68 | 89.49 | 20 |  |
| Compression θ | 0.5 (baseline) | CIFAR-10 | 176,122 | test accuracy (%) | 88.16 | 87.69 | 20 |  |
| Compression θ | 1.0 | CIFAR-10 | 249,946 | test accuracy (%) | 89.04 | 89.06 | 20 |  |
| Input resolution | 28x28 | PneumoniaMNIST | 174,626 | test ROC-AUC | 0.9772 | 0.9508 | 20 |  |
| Input resolution | 64x64 (baseline) | PneumoniaMNIST | 174,626 | test ROC-AUC | 0.9628 | 0.9272 | 20 |  |
| Input resolution | 128x128 | PneumoniaMNIST | 174,626 | test ROC-AUC | 0.9595 | 0.9229 | 20 |  |
| Dropout p | 0.0 (baseline) | CIFAR-10 | 176,122 | test accuracy (%) | 88.16 | 87.69 | 20 |  |
| Dropout p | 0.2 | CIFAR-10 | 176,122 | test accuracy (%) | 86.18 | 85.69 | 20 |  |
| Decision threshold | default_0.50 (baseline) | PneumoniaMNIST | 174,626 | test sensitivity | 0.8972 | 0.9179 | 20 | threshold 0.5000; test specificity 0.6795 |
| Decision threshold | calibrated_0.28 | PneumoniaMNIST | 174,626 | test sensitivity | 0.9537 | 0.9615 | 20 | threshold 0.2777; test specificity 0.5385 |

Change in the test metric relative to the baseline arm of each factor:
- **Growth rate k** (test accuracy (%); baseline 12 = 87.69). 8: -1.87 pts, 0.45× the parameters; 24: +2.54 pts, 3.92× the parameters.
- **Bottleneck** (test accuracy (%); baseline bottleneck_on = 87.69). bottleneck_off: +1.80 pts, 3.28× the parameters.
- **Compression θ** (test accuracy (%); baseline 0.5 = 87.69). 1.0: +1.37 pts, 1.42× the parameters.
- **Input resolution** (test ROC-AUC; baseline 64x64 = 0.9272). 28x28: +0.0236; 128x128: -0.0043.
- **Dropout p** (test accuracy (%); baseline 0.0 = 87.69). 0.2: -2.00 pts.
- **Decision threshold** (test sensitivity; baseline default_0.50 = 0.9179 (threshold 0.5000; test specificity 0.6795)). calibrated_0.28: +0.0436 (threshold 0.2777; test specificity 0.5385).

Each arm was trained once (seed 42). Differences of a few tenths of a point are within what a different seed could produce, so we read only the larger gaps as effects.

### 4.2 PyTorch Debugging & Sanity Checklist Verification
Before any long run we execute three checks on a real mini-batch of 32 training images (`python scripts/run_sanity_report.py`, table in `results/sanity_checks.csv`). The same checks can be re-run live in the Streamlit app (page *Sanity checks*).

| Model | Data | First loss | ln(C) | Tensors with zero gradient | Loss on one batch after 60 Adam steps | All passed |
| --- | --- | --- | --- | --- | --- | --- |
| DenseNet-40 (k=12) | CIFAR-10 | 2.2866 | 2.3026 | 0 of 119 | 2.2866 → 0.0001 | yes |
| DenseNet-BC-100 (k=12) | CIFAR-10 | 2.3091 | 2.3026 | 0 of 299 | 2.3091 → 0.0001 | yes |
| ResNet-56 | CIFAR-10 | 2.3722 | 2.3026 | 0 of 173 | 2.3722 → 0.0006 | yes |
| DenseNet-BC (k=12), ours, from scratch | PneumoniaMNIST | 0.6774 | 0.6931 | 0 of 119 | 0.6774 → 0.0001 | yes |

1. **Initial loss.** An untrained classifier should spread probability evenly, giving a cross-entropy of ln(C). The largest deviation we measured is 0.0696.
2. **Gradient flow.** One backward pass; we count parameter tensors whose gradient is exactly zero.
3. **Overfit one batch.** The same 32 real training images, Adam at a fixed learning rate; the weights are restored afterwards.
4. **Learning-rate range test** (DenseNet-40 (k=12), 100 mini-batches, 1e-06 to 1.7). Steepest descent at lr = 1.27e-01; the smoothed loss is lowest at lr = 1.47e-01 (`results/lr_range_test.png`).

---

## 5. Error Analysis, Calibration & Model Internals (~0.5 Page)
- **High-sensitivity threshold.** On PneumoniaMNIST a missed pneumonia (false negative) costs more than a false alarm. We therefore choose the decision threshold $\tau$ on the validation split as the largest value that still gives sensitivity $\ge 95\%$, and apply it unchanged to the test split. Section 3.2 lists what that buys and costs for each model; the full sensitivity/specificity curve is in `results/*_tradeoff.png` and can be explored interactively in the Streamlit app.
- **Temperature scaling** (one scalar T fitted on validation logits, Guo et al., 2017), measured on the test split:
- Simple CNN (baseline): T = 1.124; test ECE falls from 0.0965 to 0.0897.
- DenseNet-BC (k=12), ours, from scratch: T = 1.089; test ECE falls from 0.0188 to 0.0124.
- DenseNet-121, ImageNet-pretrained, fine-tuned: T = 1.406; test ECE falls from 0.0548 to 0.0504.

Calibration improves for 3 of 3 models. Temperature scaling does not change the ranking of the predictions, so ROC-AUC is unaffected.
- **Figures for error analysis and internals.** Confusion matrices (`results/*_cm.png`), grids of misclassified test images (`results/*_misclassified.png`), the paper's Figure 5 feature-reuse heat map computed from our trained weights (`results/*_feature_reuse.png`), and Grad-CAM overlays (`results/*_gradcam.png`). The Streamlit app computes Grad-CAM and the feature-reuse map live for any test image.

---

## 6. Limitations, Team Contributions & AI-Use Disclosure (~0.5 Page)

### 6.1 Individual Team Contributions
| Member | Role | Implemented Modules | Ablations Executed |
|---|---|---|---|
| **Mohammad Abdul Rehman** | Team & Paper Lead | `_DenseLayer`, `_DenseBlock`, `DenseNet`, `param_count.py`, `shape_checks.py`, `reproduce_cifar.py` | Growth rate $k$, Bottleneck on/off |
| **Muhammad Wajahat** | Data & Pipeline Lead | `cifar.py`, `pneumonia.py`, `_Transition`, `metrics.py` | Compression $\theta$, Pneumonia resolution |
| **Aiman Aslam** | Experiments Lead | `engine.py`, `sanity.py`, `lr_range_test.py`, `resnet_cifar.py`, `simple_cnn.py`, `pretrained.py`, `calibration.py`, `error_analysis.py`, `internals.py`, `gradio_demo.py` | Dropout $p$, Clinical threshold |

### 6.2 Limitations
- **Reduced schedules.** CIFAR-10 models are trained for a fraction of the paper's 300 epochs and ablation arms for fewer still. The comparison between arms is fair (same budget, seed and split), but absolute accuracies are below what the architectures can reach.
- **One seed.** Every number comes from a single run. Small differences between models or ablation arms should not be read as effects.
- **Small validation set for the clinical threshold.** The sensitivity threshold is chosen on 524 validation images, so the sensitivity it delivers on the test split is only approximately the 95% it was chosen for.
- **Benchmark, not clinic.** PneumoniaMNIST is a downsampled public benchmark of paediatric chest X-rays. Nothing in this report is evidence of clinical performance.
- **Memory.** Our dense block concatenates feature maps naively, so activation memory grows quadratically with depth inside a block; we did not implement the memory-efficient variant.

### 6.3 Generative AI Use Disclosure
In compliance with CS-320 policy we disclose two uses of generative AI, both detailed in `AI_USE.md`. (1) Antigravity assisted with the initial PyTorch module scaffolding, unit-test harnesses, type annotations and documentation templates. (2) Claude Code (Anthropic) was used in a later session to review the experiment code, fix the defects recorded as the latest entries of the bug diary, build the Streamlit application, launch the training runs on our own GPU, and generate this report's tables and result paragraphs from the result files with `scripts/populate_report.py`. No metric was typed by hand or invented: every number in the tables above is read from a CSV written by an experiment script, and the team reviewed the code and results before submission.

---

## Appendix A: Bug Diary (Symptom $\rightarrow$ Cause $\rightarrow$ Fix)
1. **Missing `Subset` Import (`src/data/pneumonia.py`):** *Symptom:* `[Pneumonia Data] Note: Initializing synthetic data (name 'Subset' is not defined)` in smoke/Colab runs. *Cause:* `Subset` was used for slicing but omitted from `torch.utils.data` imports, triggering `except Exception:` fallback. *Fix:* Imported `Subset` explicitly in `src/data/pneumonia.py`.
2. **Single-Batch Overfit Stagnation (`src/train/sanity.py`):** *Symptom:* Fixed SGD on an 8-sample batch stalled at loss `1.8492` after 60 steps. *Cause:* Small single-batch BatchNorm variance slowed vanilla SGD updates across dense concatenations. *Fix:* Switched `overfit_single_batch` to Adam (`lr=0.005`) and restored original weights afterwards.
3. **Train-Only Normalization Leakage Guard (`src/data/cifar.py`):** *Symptom:* Computing normalization stats on all 50k CIFAR-10 images leaks the 5k validation split. *Cause:* Standard tutorials compute stats before `random_split`. *Fix:* Split 45k/5k first (`seed=42`) and compute pixel-weighted stats strictly on the 45k train subset.
4. **Entries 4–9 (Pre-Training Review, Full Log in `docs/bug_diary.md`):** Fixed (4) confounded stem width in the compression ablation, (5) silent synthetic-data fallback outside `--smoke`, (6) `64×64` spatial collapse on pretrained DenseNet-121 via `224×224` internal upsampling, (7) missing CLI entrypoint in `lr_range_test.py`, (8) oversized `fan_out` linear init on `ResNet-56`, and (9) hard-coded 50k/28×28 normalization constants instead of split- and resolution-specific training statistics.

---

## Appendix B: References & Licenses
1. Huang, G., Liu, Z., van der Maaten, L., & Weinberger, K. Q. (2017). Densely Connected Convolutional Networks. *CVPR*, 4700–4708.
2. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR*, 770–778.
3. Krizhevsky, A. (2009). Learning Multiple Layers of Features from Tiny Images (CIFAR-10). University of Toronto.
4. Yang, J., et al. (2023). MedMNIST v2 — A Large-Scale Lightweight Benchmark for 2D and 3D Biomedical Image Classification. *Scientific Data*, 10(1), 41 (CC BY 4.0).
5. Kermany, D. S., et al. (2018). Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning. *Cell*, 172(5), 1122–1131.
6. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *ICML*, 1321–1330.
7. Torchvision DenseNet-121 Reference & ImageNet Weights (`torchvision.models.densenet121`, BSD 3-Clause License).

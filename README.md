# CS-320 Project P03: Densely Connected Convolutional Networks (DenseNet)
**Course:** CS-320: Artificial Neural Networks & Deep Learning (Fall 2026)  
**Paper Reference:** Gao Huang, Zhuang Liu, Laurens van der Maaten, Kilian Q. Weinberger. *"Densely Connected Convolutional Networks"*, CVPR 2017 (Best Paper Award).  
**Target Environments:** a local CUDA GPU or Google Colab (T4) with AMP for training; CPU for `--smoke` runs, the tests and the Streamlit app.

---

## 1. Project Overview & Architecture

DenseNet fundamentally rethinks representation propagation in deep neural networks. Unlike ResNet which adds feature maps ($\mathbf{x}_l = H_l(\mathbf{x}_{l-1}) + \mathbf{x}_{l-1}$), DenseNet connects **every layer to every subsequent layer** within a dense block via **channel-wise concatenation**:
$$\mathbf{x}_l = H_l([\mathbf{x}_0, \mathbf{x}_1, \dots, \mathbf{x}_{l-1}])$$

### Key Architectural Pillars:
1. **Feature Reuse:** Early low-level filters remain directly accessible to deeper layers without linear superimposition.
2. **Growth Rate ($k$):** Each composite function $H_l = \text{BN} \rightarrow \text{ReLU} \rightarrow 3\times 3\text{ Conv}$ outputs $k$ channels (typically $k=12$ or $k=32$), keeping layers narrow.
3. **Bottleneck Layers (DenseNet-B):** Injects a $\text{BN} \rightarrow \text{ReLU} \rightarrow 1\times 1\text{ Conv}$ compressing incoming wide features to $4k$ before the expensive $3\times 3$ convolution.
4. **Transition Compression (DenseNet-C):** Between dense blocks, transition layers apply $\text{BN} \rightarrow 1\times 1\text{ Conv} \rightarrow 2\times 2\text{ AvgPool}$, reducing channels from $m$ to $\lfloor \theta \cdot m \rfloor$ (typically $\theta=0.5$).
5. **DenseNet-BC:** Combines both bottleneck ($4k$) and transition compression ($\theta=0.5$).

---

## 2. Team Division of Ownership

| Member | Role | Core Components Owned | Ablations Assigned |
|---|---|---|---|
| **Mohammad Abdul Rehman** | Team & Paper Lead | `src/models/dense_layer.py`<br/>`src/models/dense_block.py`<br/>`src/models/densenet.py`<br/>`src/utils/param_count.py`<br/>`src/utils/shape_checks.py`<br/>`experiments/reproduce_cifar.py` | 1. Growth rate $k \in \{8, 12, 24\}$<br/>2. Bottleneck on/off (DenseNet vs DenseNet-B) |
| **Muhammad Wajahat** | Data & Pipeline Lead | `src/data/cifar.py`<br/>`src/data/pneumonia.py`<br/>`src/models/transition.py`<br/>`src/eval/metrics.py` | 1. Compression $\theta \in \{0.5, 1.0\}$<br/>2. Input resolution ($28 \times 28, 64 \times 64, 128 \times 128$) |
| **Aiman Aslam** | Experiments Lead | `src/train/engine.py`<br/>`src/train/sanity.py`<br/>`src/train/lr_range_test.py`<br/>`src/models/resnet_cifar.py`<br/>`src/models/simple_cnn.py`<br/>`src/models/pretrained.py`<br/>`src/eval/calibration.py`<br/>`src/eval/error_analysis.py`<br/>`src/eval/internals.py`<br/>`app/gradio_demo.py` | 1. Dropout $p \in \{0.0, 0.2\}$<br/>2. High-sensitivity clinical threshold calibration |

---

## 3. Analytical Parameter Verification

All parameter counts are calculated from theoretical first principles and rigorously verified against PyTorch's `sum(p.numel())`:
- **Formula for Conv3x3 Layer:** $\text{Params} = 2 \cdot C_{\text{in}} + 9 \cdot C_{\text{in}} \cdot k$ (BN affine parameters + Conv weights).
- **Block 1, Layer 1 ($C_{\text{in}}=16, k=12$):**  
  $\text{BN}(16) = 32$; $\text{Conv}_{3\times 3}(16 \rightarrow 12) = 16 \times 12 \times 9 = 1,728$. Total = **1,760 parameters (Exact Match)**.
- **DenseNet-40 ($k=12$):** Hand = **1,019,722**; PyTorch = **1,019,722** (~1.02M).
- **DenseNet-BC-100 ($k=12$):** Hand = **769,162**; PyTorch = **769,162** (~0.77M).
- **Custom DenseNet-121 vs Torchvision:** **7,978,856** vs **7,978,856** (**0 difference, Exact Match**).

---

## 4. Repository Structure

```text
ANN-SEM-Project/
├── README.md                      # Comprehensive project documentation
├── requirements.txt               # Locked production dependencies
├── AI_USE.md                      # Academic disclosure of AI scaffolding
├── COMMIT_PLAN.md                 # Per-member git commit commands & ownership
├── LICENSE_AND_DATA.md            # MIT License and CIFAR-10 / MedMNIST attribution
├── configs/
│   └── baseline.yaml              # Single fixed baseline configuration for all ablations
├── src/
│   ├── models/
│   │   ├── dense_layer.py         # _DenseLayer with pre-activation, bottleneck, and dropout
│   │   ├── dense_block.py         # _DenseBlock iterative channel concatenation
│   │   ├── transition.py          # _Transition downsampling and theta compression
│   │   ├── densenet.py            # DenseNet full model (CIFAR and ImageNet stems)
│   │   ├── resnet_cifar.py        # ResNet-56 baseline for CIFAR-10+
│   │   ├── simple_cnn.py          # 5-layer baseline CNN for PneumoniaMNIST
│   │   └── pretrained.py          # Torchvision DenseNet-121 fine-tune wrapper
│   ├── data/
│   │   ├── cifar.py               # CIFAR-10 45k/5k/10k splits & train-only normalization
│   │   └── pneumonia.py           # MedMNIST PneumoniaMNIST loader & class imbalance weights
│   ├── train/
│   │   ├── engine.py              # AMP training engine, Drive checkpointing, CSV logging
│   │   ├── sanity.py              # Theoretical ln(C) loss check, gradient flow, 1-batch overfit
│   │   └── lr_range_test.py       # Exponential LR finder (1e-6 to 2.0)
│   ├── eval/
│   │   ├── metrics.py             # Accuracy, ROC-AUC, Sensitivity, Specificity, F1, Confusion Matrix
│   │   ├── calibration.py         # Threshold calibration (>=95% sens), ECE, Temperature Scaling
│   │   ├── error_analysis.py      # Diagnostic misclassification grids & per-class error
│   │   └── internals.py           # Shared Figure 5 feature-reuse heatmap & Grad-CAM helpers
│   └── utils/
│       ├── param_count.py         # Analytical hand proofs vs sum(p.numel())
│       ├── shape_checks.py        # Tensor shape assertion engine
│       └── log_bug.py             # Automated bug diary appender helper
├── experiments/
│   ├── reproduce_cifar.py         # Reproduction runner for DenseNet-40, BC-100, ResNet-56
│   ├── run_pneumonia.py           # Medical benchmark (Simple CNN, Custom DenseNet, DenseNet-121)
│   └── run_ablations.py           # OFAT ablation suite writing to results/ablations.csv
├── app/
│   ├── streamlit_app.py           # Streamlit entry point (7 pages, see Section 8)
│   ├── core/                      # Model registry, inference, Grad-CAM, charts, results readers
│   ├── views/                     # One file per page of the Streamlit app
│   ├── weights/                   # Slim weights + manifest.json written by scripts/export_demo_assets.py
│   ├── samples/                   # Small gallery of held-out test images for the live demo
│   └── gradio_demo.py             # Gradio UI with Figure 5 feature reuse heatmap & Grad-CAM
├── scripts/
│   ├── export_demo_assets.py      # Checkpoints -> app/weights, test images -> app/samples
│   ├── run_sanity_report.py       # Sanity checks on real data -> results/sanity_checks.csv
│   └── populate_report.py         # results/*.csv -> docs/final_report.md (tables and analysis)
├── notebooks/
│   └── CS320_P03_DenseNet.ipynb   # Top-to-bottom Colab notebook (Sections 0-10)
├── docs/
│   ├── architecture_onepager.md       # Detailed reference diagram, formulas, 3 self-check questions
│   ├── architecture_onepager_1page.md # Strict 1-page printable architecture summary + PDF
│   ├── report_draft.md                # Report template with {{PLACEHOLDERS}} for everything that depends on results
│   ├── final_report.md                # Generated from the template and results/ by scripts/populate_report.py
│   ├── presentation_slides.md         # 10-min talk + 5-min live demo script
│   ├── bug_diary.md                   # Real debugging log (academic integrity compliant)
│   └── viva_prep.md                   # Viva preparation walkthrough & 15 examination questions
├── tests/
│   ├── test_models.py             # Unit tests for all model forward passes and shapes
│   ├── test_param_count.py        # Parameter count verification tests
│   ├── test_data.py               # Data split isolation and normalization leak tests
│   ├── test_sanity.py             # Sanity engine verification tests
│   ├── test_eval_and_engine.py    # Metrics, calibration and training-engine tests
│   └── test_app_core.py           # Streamlit app core: shape trace, inference, Grad-CAM, threshold metrics
└── results/                       # CSV tables, training histories and figures written by the experiments
    └── shape_table.md             # Complete 47-layer tensor shape trace
```

---

## 5. Quickstart & Installation

### Option A: Local Setup (CPU Smoke Testing)
```bash
# Clone the repository
git clone https://github.com/wajahat2005/ANN-SEM-Project.git
cd ANN-SEM-Project

# Create virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Run the complete test suite
pytest tests/ -v
```

### Option B: Local GPU (how the committed results were produced)
```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
# Install the CUDA build of PyTorch first (pick the index that matches your driver)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```
The experiment scripts take `--num-workers N` for the training DataLoader and write everything to `results/` and `checkpoints/`.

### Option C: Google Colab Setup (GPU Full Runs)
Open [notebooks/CS320_P03_DenseNet.ipynb](notebooks/CS320_P03_DenseNet.ipynb) directly in Google Colab:
1. Navigate to **Runtime > Change runtime type** and select **T4 GPU**.
2. Run Section 0 to mount Google Drive and install requirements.
3. Checkpoints are automatically saved to `/content/drive/MyDrive/cs320_checkpoints/`.

---

## 6. How to Run Experiments

### 1. CIFAR-10+ Reproduction
```bash
# Smoke test (local CPU, 2 epochs, 128 samples)
python -m experiments.reproduce_cifar --model densenet40 --smoke

# Full reproduction on Google Colab (100 or 300 epochs, AMP enabled)
python -m experiments.reproduce_cifar --model all --epochs 100
python -m experiments.reproduce_cifar --model densenet40 --epochs 300
```

### 2. MedMNIST PneumoniaMNIST Medical Transfer
```bash
# Smoke test (local CPU)
python -m experiments.run_pneumonia --model custom_densenet --smoke

# Full benchmark on Colab (30 epochs)
python -m experiments.run_pneumonia --model all --size 64 --epochs 30
```

### 3. Systematic Ablation Suite (OFAT)
```bash
# Smoke test a single ablation factor
python -m experiments.run_ablations --factor growth_rate --smoke

# Run full ablation suite on Colab (writes results/ablations.csv & factor plots)
python -m experiments.run_ablations --factor all --epochs 20
```

A real (non `--smoke`) run stops with an error if a dataset cannot be loaded; it never falls back to synthetic data.

### 4. Final Report
```bash
python scripts/run_sanity_report.py     # sanity checks on real data -> results/sanity_checks.csv
python scripts/populate_report.py       # results/*.csv -> docs/final_report.md
```

### 5. Interactive Gradio Demo
```bash
# Launch interactive web interface locally or in Colab
python -m app.gradio_demo --share
```

---

## 7. Results

<!-- RESULTS:START -->
_Generated from `results/*.csv` by `scripts/populate_report.py`. Do not edit this block by hand._

### CIFAR-10+ reproduction (10,000 test images)

| Model | Parameters (ours) | Parameters (paper) | Epochs (ours / paper) | Test error, ours (%) | Test error, paper (%) | Gap (pts) | Best val. accuracy (%) | Training time (min) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DenseNet-40 (k=12) | 1,019,722 | 1.0M | 40 / 300 | 8.38 | 5.24 | +3.14 | 92.42 | 22 |
| DenseNet-BC-100 (k=12) | 769,162 | 0.8M | 40 / 300 | 7.84 | 4.51 | +3.33 | 92.88 | 35 |
| ResNet-56 | 855,770 | 0.85M | 40 / 300 | 8.63 | 6.97 | +1.66 | 91.52 | 14 |

### PneumoniaMNIST, 64×64 (624 test images)

τ is the decision threshold chosen on the validation split for at least 95% sensitivity.

| Model | Parameters | Epochs | ROC-AUC | Threshold τ | Sens. at τ | Spec. at τ | Acc. at τ | F1 at τ | Sens. at 0.5 | Spec. at 0.5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Simple CNN (baseline) | 234,034 | 30 | 0.9674 | 0.820 | 0.977 | 0.778 | 0.902 | 0.926 | 0.990 | 0.603 |
| DenseNet-BC (k=12), ours, from scratch | 174,626 | 30 | 0.9345 | 0.373 | 0.967 | 0.637 | 0.843 | 0.885 | 0.941 | 0.731 |
| DenseNet-121, ImageNet-pretrained, fine-tuned | 6,949,634 | 30 | 0.9795 | 0.785 | 0.969 | 0.859 | 0.928 | 0.944 | 0.990 | 0.812 |

### Ablations, one factor at a time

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

Every row is one training run with seed 42. The analysis, the calibration results and the limitations are in [`docs/final_report.md`](docs/final_report.md).
<!-- RESULTS:END -->

---

## 8. Streamlit App: DenseNet Explorer

```bash
streamlit run app/streamlit_app.py
```
The app runs on a CPU. It reads the trained weights from `app/weights/`, a small gallery of held-out test images from `app/samples/`, and every table and curve from `results/`, so it works from a fresh clone without retraining. After new training runs, refresh those assets with:
```bash
python scripts/export_demo_assets.py
```

| Page | What it shows |
|---|---|
| **Overview** | The idea of the paper in one screen and the headline numbers of this study |
| **Live prediction** | Classify a test image or an upload; for chest X-rays, move the decision threshold; Grad-CAM, the Figure 5 feature-reuse map and the tensor shapes for that image |
| **Architecture explorer** | Change k, depth, bottleneck and θ; every tensor shape and parameter count is recomputed and checked against the hand formula |
| **CIFAR-10 reproduction** | Our test error beside the paper's, training curves, per-class errors, confusion matrix |
| **PneumoniaMNIST** | The three-model benchmark, an interactive sensitivity/specificity threshold explorer, calibration before and after temperature scaling |
| **Ablations** | Six one-factor-at-a-time studies against the fixed baseline |
| **Sanity checks** | ln(C) first loss, gradient flow and overfit-one-batch, run live on a fresh network |

The app is a coursework demo on public benchmarks. It is not a diagnostic tool.

---

## 9. Diagnostic Sanity Suite

Run Karpathy-style pre-flight sanity checks before training:
```bash
# 1. Analytical Parameter Count Check
python -m src.utils.param_count

# 2. Layer Shape Verification
python -m src.utils.shape_checks

# 3. Learning Rate Range Finder (writes results/lr_range_test.png and .csv)
python -m src.train.lr_range_test --dataset cifar10 --model densenet40

# 4. ln(C) loss, gradient flow and overfit-one-batch on real data, for every model
python scripts/run_sanity_report.py
```

---

## 10. Academic Integrity & Transparency

- **AI Usage:** Both uses of AI assistance (initial scaffolding; a later review, Streamlit app and training session with Claude Code) are disclosed in [AI_USE.md](AI_USE.md).
- **Commit History:** Per-member authorship mapping is defined in [COMMIT_PLAN.md](COMMIT_PLAN.md).
- **Data Attribution:** CIFAR-10 and MedMNIST PneumoniaMNIST licensing and citations are in [LICENSE_AND_DATA.md](LICENSE_AND_DATA.md).
- **Bug Diary:** Real errors and resolutions encountered during runs are documented in [docs/bug_diary.md](docs/bug_diary.md).

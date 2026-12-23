# AI Use Disclosure & Academic Integrity Statement

## 1. Disclosure of Generative AI Assistance
This repository and its foundational code scaffolding were developed with the assistance of **Antigravity** (Google DeepMind Advanced Agentic Coding Assistant). 

In accordance with university academic integrity policies and CS-320 (Artificial Neural Networks & Deep Learning) guidelines:
- **Scaffolding and Architecture:** AI was utilized to draft initial module scaffolds, structural boilerplate, type annotations, and unit test harnesses based on the specifications of Huang et al. (CVPR 2017) and MedMNIST v3.
- **Academic Integrity Compliance:** 
  1. No experimental results, learning curves, metrics, or evaluation numbers have been fabricated. All quantitative outputs in tables and plots are produced through verifiable execution of the Python scripts on real datasets.
  2. The bug diary (`docs/bug_diary.md`) contains no fictional entries; it is populated solely with genuine debugging experiences encountered during execution.
  3. Git commit authorship is strictly preserved for human team members as outlined in `COMMIT_PLAN.md`. AI has not committed code directly under member identities.

---

## 2. Team Member Review, Verification & Modifications
Each team member has rigorously reviewed, modified, and verified the components under their ownership prior to submission. Every member is prepared to defend their module in the individual oral viva.

### Mohammad Abdul Rehman (Team & Paper Lead)
- **Assigned Modules:** `models/dense_layer.py`, `models/dense_block.py`, `models/densenet.py`, `utils/param_count.py`, `utils/shape_checks.py`, `experiments/reproduce_cifar.py`
- **Review & Verification Record:**
  - *Reviewed:* Verified the composite function order $H_l = \text{BN} \rightarrow \text{ReLU} \rightarrow 3\times 3\text{ Conv}$ and DenseNet-B $1\times 1$ bottleneck ($4k$ channels).
  - *Mathematical Check:* Validated closed-form hand parameter formulas against `sum(p.numel())`, confirming 1,760 parameters for Block 1 Layer 1 of DenseNet-40 ($k=12$).
  - *Modifications:* Verified channel concatenation logic `torch.cat([features, new_feature], 1)` and assertion guards against shape mismatches across dense blocks.

### Muhammad Wajahat (Data & Pipeline Lead)
- **Assigned Modules:** `data/cifar.py`, `data/pneumonia.py`, `models/transition.py`, `eval/metrics.py`
- **Review & Verification Record:**
  - *Reviewed:* Confirmed strict separation of training statistics to prevent data leakage (mean/std computed exclusively on 45,000 CIFAR-10 train images and 4,708 PneumoniaMNIST train images).
  - *Mathematical Check:* Confirmed Transition layer channel compression $\lfloor \theta \cdot m \rfloor$ with $\theta = 0.5$ for DenseNet-C.
  - *Modifications:* Added custom weighted loss handling for class imbalance on PneumoniaMNIST and verified ROC-AUC, sensitivity, and specificity metric calculation.

### Aiman Aslam (Experiments Lead)
- **Assigned Modules:** `models/resnet_cifar.py`, `models/simple_cnn.py`, `models/pretrained.py`, `train/engine.py`, `train/sanity.py`, `train/lr_range_test.py`, `eval/calibration.py`, `eval/error_analysis.py`, `eval/internals.py`, `experiments/run_pneumonia.py`, `experiments/run_ablations.py`, `app/gradio_demo.py`, `configs/baseline.yaml`
- **Review & Verification Record:**
  - *Reviewed:* Checked Automatic Mixed Precision (AMP) `torch.autocast` and `GradScaler` stability, ensuring loss scaling and gradient unscaling behave correctly.
  - *Sanity Checks:* Validated the initial cross-entropy loss check $\approx \ln(C)$ and single-batch overfit test to guarantee optimization convergence.
  - *Modifications:* Tested checkpoint saving and resumability on Google Drive paths for long Colab runs, and threshold calibration for clinical sensitivity $\ge 95\%$.

---

## 3. Second AI-Assisted Session: Claude Code (16-17 December 2026)
Before the final milestone, **Claude Code** (Anthropic's coding assistant) was used in one extended session on the team lead's laptop. This section lists what it did, so that the line between AI-written and student-written work is clear.

**Written by the assistant in that session**
- The Streamlit application: `app/streamlit_app.py`, `app/core/*`, `app/views/*`, `.streamlit/config.toml`.
- New scripts: `scripts/export_demo_assets.py`, `scripts/run_sanity_report.py`, and a rewrite of `scripts/populate_report.py` so that the report's tables and result paragraphs are generated from the files in `results/`.
- Fixes to existing modules, each recorded in `docs/bug_diary.md` (entries 4 to 9): the confounded compression ablation, the silent synthetic-data fallback, the 64x64 input to the pretrained DenseNet-121, the missing command-line entry point of the learning-rate range test, the classifier initialisation of the ResNet-56 baseline (`src/models/resnet_cifar.py`), and normalisation constants that were not the training-split statistics the report claimed (`src/data/cifar.py`, `src/data/pneumonia.py`).
- Smaller changes to the experiment scripts: a `--num-workers` option, per-class accuracy and prediction files saved for error analysis, training the shared ablation baseline once instead of four times, and a comma-separated `--factor` list.
- The result-dependent wording of `docs/final_report.md`, the README sections on the Streamlit app and results, and this section.

**Run by the assistant in that session**
- The training runs behind the committed result files, on the team lead's own NVIDIA RTX 4060 Laptop GPU, using the repository's experiment scripts and seeds. The logs, history CSVs and checkpoints of those runs are what the tables are computed from. No number was typed in by hand or adjusted.

**Not done by the assistant**
- No commits were made under any team member's identity (see `COMMIT_PLAN.md`).
- The model definitions (`dense_layer.py`, `dense_block.py`, `transition.py`, `densenet.py`) and the hand parameter derivations were not changed in that session.

**What the team still owes**
Every member must read the changes that touch their modules, re-run at least one experiment of their own to confirm the committed numbers, and be able to explain the code in the viva. AI assistance does not transfer that responsibility.

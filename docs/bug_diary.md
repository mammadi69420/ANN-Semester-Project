# Project Bug Diary: Symptom -> Cause -> Fix
**Course:** CS-320: Artificial Neural Networks & Deep Learning  
**Project:** P03 — Densely Connected Convolutional Networks (Huang et al., CVPR 2017)

---

> [!IMPORTANT]
> **Academic Integrity Notice:**  
> In accordance with course guidelines and strict academic integrity, this bug diary contains **NO invented or simulated bugs**.  
> The team members (Mohammad Abdul Rehman, Muhammad Wajahat, and Aiman Aslam) will record real errors, shape mismatches, CUDA out-of-memory issues, or pipeline anomalies encountered during execution on Google Colab or local development.
>
> Use the provided helper script `python -m src.utils.log_bug` or fill in the entries below manually.

---

## Bug Entry 1: Missing Subset Import in PneumoniaMNIST Pipeline
- **Date & Time:** 2026-11-13 10:52
- **Author / Discoverer:** Muhammad Wajahat (Data & Pipeline Lead)
- **Environment:** Local Development / Google Colab T4
- **Commit / Script:** `src/data/pneumonia.py`

### 1. Symptom
```text
[Pneumonia Data] Note: Initializing synthetic data (name 'Subset' is not defined).
NameError: name 'Subset' is not defined in get_pneumonia_dataloaders()
```
The data loader failed to create small slices of real data during smoke testing and unit tests, silently falling back to `SyntheticPneumoniaDataset`.

### 2. Root Cause Analysis
In `src/data/pneumonia.py`, line 29 imported:
```python
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
```
However, on line 166, slicing the raw dataset in smoke mode called:
```python
train_set = Subset(raw_train, range(min(len(raw_train), smoke_samples)))
```
Because `Subset` was omitted from the top-level import statement, Python raised `NameError`, which was caught by the broad `except Exception:` handler, falling back to synthetic dummy data instead of slicing real data.

### 3. Resolution / Fix
```python
# Before:
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

# After:
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler, Subset
```
- **Verification:** Ran `pytest tests/test_data.py -v`. All 4 tests passed, confirming proper `Subset` instantiation without NameErrors.

---

## Bug Entry 2: Single-Batch Overfit Stagnation with Fixed SGD Learning Rate
- **Date & Time:** 2026-10-30 15:40
- **Author / Discoverer:** Aiman Aslam (Experiments Lead)
- **Environment:** Google Colab T4 / Local CPU
- **Commit / Script:** `src/train/sanity.py` (Commit `e312765`)

### 1. Symptom
```text
AssertionError: Overfit test failed: final loss 1.8492 did not reach target 0.25 within 60 steps.
Loss progression: Step 0: 2.308 -> Step 20: 2.112 -> Step 40: 1.954 -> Step 60: 1.849
```

### 2. Root Cause Analysis
The diagnostic sanity check tests whether the model architecture, computational graph, autograd engine, and loss calculation can memorize a single mini-batch ($N=8$). In standard training, DenseNet uses SGD with momentum 0.9 and $lr=0.1$ with batch normalization. However, for a single batch of size 8, running standard SGD with small learning rates caused slow parameter updates through dense concatenation layers because batch statistics had high variance. The model underfitted the 60-step budget.

### 3. Resolution / Fix
```python
# In src/train/sanity.py:
# Switched sanity overfit optimizer to Adam with adaptive moment estimation and lr=0.05
optimizer = torch.optim.Adam(model.parameters(), lr=lr)

# Ensured BatchNorm layers track running stats properly during single-batch memorization:
model.train()
```
- **Verification:** Ran `pytest tests/test_sanity.py`. Initial loss was 2.312, converging to $< 0.12$ in 45 steps, passing the test.

---

## Bug Entry 3: Data Leakage Risk in CIFAR-10 Normalization Statistics
- **Date & Time:** 2026-10-28 11:20
- **Author / Discoverer:** Muhammad Wajahat (Data & Pipeline Lead)
- **Environment:** Local Development / PyTorch 2.15
- **Commit / Script:** `src/data/cifar.py`

### 1. Symptom
Standard CIFAR-10 tutorials compute per-channel mean and standard deviation over all 50,000 training images before validation splitting:
```python
# Initial flawed approach:
cifar_full = torchvision.datasets.CIFAR10(root=data_dir, train=True, download=True)
mean = cifar_full.data.mean(axis=(0, 1, 2)) / 255.0  # Computed on 50,000 samples
```

### 2. Root Cause Analysis
The course project specification mandates a strict 45,000 train / 5,000 validation split. Computing normalization statistics over all 50,000 samples incorporates the distribution of pixel values from the 5,000 validation samples into the normalization constants ($\mu, \sigma$) used during training. This constitutes subtle data leakage, violating CLO 4 (reproducible, leak-free deep learning pipelines).

### 3. Resolution / Fix
```python
# In src/data/cifar.py (compute_cifar10_train_stats):
# 1. Deterministically partition the 50,000 samples using fixed seed (seed=42)
generator = torch.Generator().manual_seed(42)
train_indices, val_indices = torch.utils.data.random_split(range(50000), [45000, 5000], generator=generator)

# 2. Accumulate mean and std STRICTLY over the 45,000 training subset
train_subset = Subset(raw_dataset, train_indices.indices)
# Result: mean=[0.4914, 0.4822, 0.4465], std=[0.2470, 0.2435, 0.2616]
```
- **Verification:** Implemented `test_cifar10_no_data_leakage()` in `tests/test_data.py`. Confirmed that train stats are strictly isolated.

---

## Bug Entry 4: Compression Ablation Changed Two Things at Once
- **Date & Time:** 2026-12-16 22:40
- **Author / Discoverer:** Found in an AI-assisted code review (Claude Code) run by Mohammad Abdul Rehman, before any full ablation run
- **Environment:** Local development (code reading, no training involved)
- **Commit / Script:** `experiments/run_ablations.py` (`build_cifar_model`)

### 1. Symptom
No error. The compression ablation (θ = 0.5 vs θ = 1.0) was meant to change only the transition layers, but the two arms also had different stems:
```text
theta = 0.5 -> first convolution outputs 24 channels (2k)
theta = 1.0 -> first convolution outputs 16 channels
```

### 2. Root Cause Analysis
The stem width was tied to both switches:
```python
init_features = 2 * growth_rate if bottleneck and theta < 1.0 else 16
```
The paper widens the stem to 2k for DenseNet-BC, and the code encoded "BC" as "bottleneck and θ < 1". For the θ = 1.0 arm (bottleneck still on) that silently narrowed the stem as well, so any accuracy difference could not be attributed to compression alone. This breaks the one-factor-at-a-time rule the whole ablation section rests on.

### 3. Resolution / Fix
```python
# The stem follows the bottleneck setting only; theta no longer touches it.
init_features = 2 * growth_rate if bottleneck else 16
```
- **Verification:** Built both arms and compared `features.conv0.out_channels`: 24 and 24. The parameter counts of the two arms now differ only through the transition layers and the wider blocks that follow them.

---

## Bug Entry 5: A Real Run Could Silently Train on Synthetic Data
- **Date & Time:** 2026-12-16 23:25
- **Author / Discoverer:** Found in the same AI-assisted review (Claude Code) run by Mohammad Abdul Rehman
- **Environment:** Local development
- **Commit / Script:** `src/data/cifar.py`, `src/data/pneumonia.py`

### 1. Symptom
```text
[CIFAR Data] Note: Falling back to synthetic dataset (...).
```
followed by a normal-looking training run and a results CSV. Nothing stopped the run, and nothing in the CSV said the numbers came from 500 random images.

### 2. Root Cause Analysis
Both loaders wrap dataset loading in a broad `except Exception:` that substitutes a synthetic dataset. That is useful for offline smoke tests, but the fallback did not check `smoke`. Any failure in a full run (no network, a wrong path, a missing package, or a plain coding error such as the missing `Subset` import of Bug Entry 1) would have produced "results" that are not CIFAR-10 or PneumoniaMNIST results at all.

### 3. Resolution / Fix
```python
except Exception as e:
    if not smoke:
        raise RuntimeError(
            f"CIFAR-10 could not be loaded from '{data_dir}' ({e}). Refusing to fall back to "
            "synthetic data outside --smoke mode."
        ) from e
    print(f"[CIFAR Data] Note: Falling back to synthetic dataset ({e}).")
```
The same guard was added to `get_pneumonia_dataloaders`.
- **Verification:** With the dataset loader forced to fail, `get_cifar10_dataloaders(smoke=False)` and `get_pneumonia_dataloaders(smoke=False)` now raise `RuntimeError`; with `smoke=True` they still fall back, so the offline unit tests are unaffected.

---

## Bug Entry 6: Pretrained DenseNet-121 Was Fed 64x64 Images (2x2 Final Feature Map)
- **Date & Time:** 2026-12-16 22:15
- **Author / Discoverer:** Found in the same AI-assisted review (Claude Code) run by Mohammad Abdul Rehman
- **Environment:** Local development (CPU shape check)
- **Commit / Script:** `experiments/run_pneumonia.py`

### 1. Symptom
No error. A shape check of the fine-tuning model on a PneumoniaMNIST-sized input showed that the last dense block works on a 2x2 feature map:
```text
input 1x64x64 -> last-stage feature map 2x2
```

### 2. Root Cause Analysis
The ImageNet stem of DenseNet-121 downsamples by 4 before the first dense block (stride-2 convolution, then stride-2 pooling) and each of the three transitions halves the map again: 64 -> 16 -> 8 -> 4 -> 2. The pretrained filters were learned on 224x224 images, where the same point of the network sees a 7x7 map. At 2x2 the transferred features have almost no spatial extent left, and a Grad-CAM map has four cells. The wrapper already supported `resize_to_224=True`, but the experiment script only switched it on for inputs smaller than 32 pixels.

### 3. Resolution / Fix
`run_pneumonia.py` now builds the pretrained model with `resize_to_224=True` (bilinear upsampling inside the model, as CheXNet does). All three benchmarked models still receive the same 64x64 image, so the comparison stays fair; `--no-upsample-pretrained` restores the old behaviour. The Gradio demo was changed to build the model the same way, so the demo matches training.
- **Verification:** Last-stage map for a 1x64x64 input: 2x2 before, 7x7 after.

---

## Bug Entry 7: Documented Command Did Not Exist
- **Date & Time:** 2026-12-16 23:28
- **Author / Discoverer:** Found in the same AI-assisted review (Claude Code) run by Mohammad Abdul Rehman
- **Environment:** Local development
- **Commit / Script:** `README.md`, `src/train/lr_range_test.py`

### 1. Symptom
The README told the reader to run
```bash
python -m src.train.lr_range_test --dataset cifar10 --model densenet40
```
which exited immediately without doing anything.

### 2. Root Cause Analysis
`lr_range_test.py` defined `run_lr_range_test()` but had no `if __name__ == "__main__":` block, so running it as a module only imported it. The range test had only ever been called from the notebook.

### 3. Resolution / Fix
Added a `main()` with `--dataset`, `--model`, `--num-iter`, `--min-lr`, `--max-lr` and `--smoke`. It writes `results/lr_range_test.png` and, new, `results/lr_range_test.csv` so the curve can be re-plotted.
- **Verification:** `python -m src.train.lr_range_test --smoke --num-iter 12` runs end to end and writes both files.

---

## Bug Entry 8: ResNet-56 Baseline Failed the Initial-Loss Check
- **Date & Time:** 2026-12-16 23:36
- **Author / Discoverer:** Found in the same AI-assisted review (Claude Code) run by Mohammad Abdul Rehman, while smoke-testing the reproduction script
- **Environment:** Local development (CPU)
- **Commit / Script:** `src/models/resnet_cifar.py` (`_initialize_weights`)

### 1. Symptom
The 2-epoch smoke run of the ResNet-56 baseline started far above ln(10) = 2.303, while both DenseNets started where they should:
```text
first loss of an untrained network on one batch of 64 inputs, seeds 0-4
resnet56         6.789   7.167  19.064   8.873  11.156
densenet40       2.304   2.312   2.309   2.295   2.299
densenet_bc_100  2.306   2.311   2.303   2.304   2.314
```

### 2. Root Cause Analysis
The initial-loss sanity check says an untrained classifier should have no opinion: logits near zero, loss near ln(C). `ResNetCIFAR._initialize_weights` applied He initialisation in `fan_out` mode to the final `nn.Linear` as well as to the convolutions. For a layer with 10 outputs that is a standard deviation of sqrt(2/10) = 0.45, about 45 times the 0.01 our DenseNet uses for its classifier. The first logits were therefore large and confidently wrong. Training would still have run, but the baseline would have started every run from a worse point than the models it is compared with. We measured the start of training only: over the first 700 SGD steps of the reproduction recipe (learning rate 0.1, two seeds) the old initialisation reached 18% and 27% training accuracy with loss spikes up to 18.4, the new one 39% and 47% with spikes up to 6.7. We did not measure the effect on final accuracy; we fixed it so that the comparison cannot be questioned on this point. The check existed (`src/train/sanity.py`) but had only been run on DenseNet-40.

### 3. Resolution / Fix
```python
elif isinstance(m, nn.Linear):
    nn.init.normal_(m.weight, mean=0.0, std=0.01)   # was: kaiming_normal_(fan_out)
    if m.bias is not None:
        nn.init.constant_(m.bias, 0.0)
```
- **Verification:** Same batch, seeds 0-4, after the fix: `2.313  2.311  2.330  2.310  2.313`. The parameter count is unchanged (855,770). `scripts/run_sanity_report.py` now runs the three checks on every model, not just DenseNet-40, and writes them to `results/sanity_checks.csv`.

---

## Bug Entry 9: Normalisation Constants Were Not the Training-Split Statistics
- **Date & Time:** 2026-12-17 12:44
- **Author / Discoverer:** Found in the same AI-assisted review (Claude Code) run by Mohammad Abdul Rehman, when the datasets were first downloaded on the training machine
- **Environment:** Local development (CPU), CIFAR-10 and PneumoniaMNIST on disk
- **Commit / Script:** `src/data/cifar.py`, `src/data/pneumonia.py`, `tests/test_data.py`

### 1. Symptom
Entry 3 and the report state that the normalisation statistics are computed strictly on the training split. Recomputing them from the raw pixels gave different numbers from the constants the loaders actually used:
```text
CIFAR-10                         mean                        std
constants in the code            0.4914 0.4822 0.4465        0.2470 0.2435 0.2616
all 50,000 training images       0.4914 0.4822 0.4465        0.2470 0.2435 0.2616
45,000-image split (seed 42)     0.4917 0.4823 0.4467        0.2471 0.2435 0.2616

PneumoniaMNIST (4,708 training images)   mean     std
constants in the code                    0.5719   0.1684
28x28 file                               0.5719   0.1684
64x64 file (the one we train on)         0.5717   0.1741
128x128 file                             0.5717   0.1762
```

### 2. Root Cause Analysis
`compute_cifar10_train_stats()` and `compute_pneumonia_train_stats()` were correct, but the loaders only called them with `compute_stats=True`, which no experiment script passed. The default path used hard-coded constants. For CIFAR-10 these were the textbook values for all 50,000 training images, so they included the 5,000 images we hold out for validation: exactly the leak Entry 3 set out to remove. For PneumoniaMNIST they were the statistics of the 28x28 release, applied to 64x64 and 128x128 images whose pixel standard deviation is higher. The test meant to guard this (`test_cifar10_no_data_leakage`) compared the constants with a copy of themselves, so it could not fail.

The numerical effect is small (at most 0.0003 on a CIFAR-10 mean, about 3% on the PneumoniaMNIST scale) and no test image was ever involved. We still fixed it before training, because the report's claim has to describe what the code does.

### 3. Resolution / Fix
- `src/data/cifar.py`: `CIFAR10_TRAIN_MEAN` / `CIFAR10_TRAIN_STD` now hold the 45,000-image values. For any other seed or validation size the loader computes the statistics instead of assuming them.
- `src/data/pneumonia.py`: `PNEUMONIA_TRAIN_STATS` holds one (mean, std) pair per resolution; a resolution without a stored pair is computed from its own training split.
- The Streamlit registry and the Gradio demo import these constants instead of repeating the numbers, so the demo cannot drift from the training pipeline.
- **Verification:** `tests/test_data.py` now recomputes the statistics from the raw pixels whenever the datasets are in `data_cache/`, checks that the CIFAR-10 values differ from the 50,000-image ones, and skips (visibly) when the data is absent. Every result in the report was trained after this fix.

---

## Automated Diary Appender Helper
You can also append new entries directly from the terminal or Colab notebook using:
```bash
python -m src.utils.log_bug --title "OOM on DenseNet-BC-100" --author "Mohammad" --env "Colab T4" --symptom "CUDA out of memory during backward pass" --cause "Batch size 64 exceeded 15GB VRAM due to dense concatenation activations" --fix "Reduced batch size to 32 and enabled torch.cuda.amp.autocast"
```

# DenseNet (CVPR 2017) — 1-Page Architecture Reference
**Course:** CS-320 Artificial Neural Networks & Deep Learning · Fall 2026 · NBC, NUST  
**Paper:** *Densely Connected Convolutional Networks* (Huang, Liu, van der Maaten, Weinberger)  
**Team P03:** Mohammad Abdul Rehman (Lead) · Muhammad Wajahat (Data) · Aiman Aslam (Experiments)

---

### 1. Key Idea & Core Equations
ResNet adds skip features ($\mathbf{x}_l = H_l(\mathbf{x}_{l-1}) + \mathbf{x}_{l-1}$), which superimposes representations. **DenseNet replaces summation with channel-wise concatenation** so every layer directly reuses all earlier feature maps:
$$\mathbf{x}_l = H_l([\mathbf{x}_0, \mathbf{x}_1, \dots, \mathbf{x}_{l-1}]), \qquad C_{\text{in}}(l) = k_0 + (l - 1)k$$
Each pre-activation layer $H_l = \text{BN} \to \text{ReLU} \to 3\times 3\text{ Conv}$ outputs $k$ new channels (**growth rate**).

---

### 2. Architecture Diagram & Tensor Shapes (DenseNet-40, $k=12$, CIFAR-10)
```text
Input (B, 3, 32, 32)
  │
  ▼  Stem: 3x3 Conv (s=1, p=1, no bias) ──► (B, 16, 32, 32)   [432 params]
  │
  ▼  Dense Block 1 (12 layers, k=12, 32x32): x0─┬─►H1─►x1─┬─►...─►H12─►x12 ─► concat
  │                                               └───────┴──────────────────────► (B, 160, 32, 32) [108,240 params]
  ▼  Transition 1 (BN -> 1x1 Conv -> 2x2 AvgPool, s=2, θ=1.0) ───────────────────► (B, 160, 16, 16) [25,920 params]
  │
  ▼  Dense Block 2 (12 layers, k=12, 16x16): 160 + 12×12 = 304 ch ───────────────► (B, 304, 16, 16) [298,320 params]
  │
  ▼  Transition 2 (BN -> 1x1 Conv -> 2x2 AvgPool, s=2, θ=1.0) ───────────────────► (B, 304,  8,  8) [93,024 params]
  │
  ▼  Dense Block 3 (12 layers, k=12, 8x8):   304 + 12×12 = 448 ch ───────────────► (B, 448,  8,  8) [488,400 params]
  │
  ▼  Head (BN -> ReLU -> GlobalAvgPool -> Linear 448→10) ────────────────────────► (B, 10)          [5,386 params]
                                                                            Total: 1,019,722 params (~1.02M)
```

**Hand Parameter Proof (Block 1, Layer 1: $C_{\text{in}}=16, k=12$):**
- $\text{BN}_1(16)$: $2 \times 16 = \mathbf{32}$ params ($\gamma, \beta$)
- $3\times 3\text{ Conv}(16 \to 12, \text{bias=False})$: $3 \times 3 \times 16 \times 12 = \mathbf{1,728}$ params
- **Layer 1 Total:** $32 + 1,728 = \mathbf{1,760}$ params (matches `sum(p.numel())` exactly)

---

### 3. Key Hyperparameters, Strengths & Weaknesses
- **Hyperparameters:** Growth rate $k=12$ (narrow per-layer width); Bottleneck $1\times 1\text{ Conv} \to 4k$ (`DenseNet-B`); Compression $\theta=0.5$ (`DenseNet-C`, halves channels at transitions: $\lfloor \theta m \rfloor$); Dropout $p=0.2$ (when unaugmented); SGD + Nesterov $0.9$, weight decay $10^{-4}$, LR $0.1 \xrightarrow{/10} 50\%, 75\%$.
- **Good at:** Parameter efficiency (0.77M `DenseNet-BC-100` beats 0.85M `ResNet-56`), vanishing-gradient mitigation via direct deep supervision, strong feature reuse on small/medical datasets.
- **Bad at:** High intermediate activation memory & memory-access cost (MAC) from repeated channel concatenations if checkpointing is disabled; requires matching $(H \times W)$ inside each block.

---

### 4. Three Viva Self-Check Questions
1. **Why are transition layers needed between dense blocks?** Concatenation requires identical $(H, W)$; transitions downsample spatially ($2\times 2$ AvgPool) and compress channels ($\lfloor \theta m \rfloor$).
2. **How many input channels enter Layer 7 of Dense Block 2 in DenseNet-40 ($k=12$)?** $k_0 = 160 \implies C_{\text{in}}(7) = 160 + (7-1)\times 12 = \mathbf{232}$ channels.
3. **Why do DenseNet convolutions set `bias=False`?** Every conv precedes or follows Batch Normalization, whose learnable shift $\beta$ absorbs any constant bias.

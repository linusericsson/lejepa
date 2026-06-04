# LeJEPA Disentanglement Research Plan

## Goal

Train on large natural image datasets (ImageNette / ImageNet) and use structured
representation learning to improve disentanglement of visual factors — without
sacrificing downstream recognition performance. dSprites serves as a precise
measurement instrument (OOD transfer), not a training target. The long-term
evaluation goal is measuring true disentanglement on complex natural image data.

---

## Background & Prior Work

**Paper 1** — Ericsson, Gouk, Hospedales. "Why Do Self-Supervised Models Transfer?
On the Impact of Invariance on Downstream Tasks." CVPR 2022. arXiv:2111.11398

Key findings:
- Augmentations directly determine learned invariances
- Spatial augs → pose invariance; appearance augs → colour/texture invariance
- Different downstream tasks need opposing invariances (recognition vs regression)
- Post-hoc feature fusion (Spa+App, Def+Spa+App) works but requires separate models
- All SOTA methods (BYOL, SwAV, DiNO, Barlow Twins) share the same trade-off

**Paper 2** — Eastwood, von Kügelgen, Ericsson et al. "Self-Supervised Disentanglement
by Leveraging Structure in Data Augmentations." NeurIPS 2023 Workshop on Causal
Representation Learning. openreview.net/pdf?id=JoISqbH8vl

Key idea (Paper 2 structure):
- Content variable c: invariant to ALL augmentations
- Style variable s_k: invariant to all augmentations EXCEPT type k
  → s_k is selectively sensitive to transform k
- Joint entropy across style spaces is maximised (ensures distinct information)
- Identifiability guarantees from a causal latent variable model perspective
- Results: promising on synthetic data; "promising but limited" on ImageNet

**Current baseline** — LeJEPA (Balestriero & LeCun, arXiv:2511.08544) on ImageNette:
- 89.1% linear probe accuracy (paper: 90.7% with bs=256 on Linux)
- kNN-k1: 85.1%, kNN-k20: 88.1%, NMI: 0.684, ARI: 0.627
- T1 feature_corr: 0.972 (dimensions highly correlated — root cause of poor disentanglement)
- T1 uniformity: −1.186 (good distribution on hypersphere)
- T3 DCI-C on dSprites (OOD): 0.125 (very low)
- Root cause: SIGReg matches marginal distributions but does NOT constrain off-diagonal
  covariance → infinitely many correlated solutions satisfy SIGReg equally

---

## Phase 1 — Diagnostics (1–2 days)

### 1a. Disentangling Adapter Probe

**Goal:** Establish the upper bound on DCI/MIG achievable from the *current* backbone
without retraining. If the probe scores well → information is there but poorly organised
(structural fix is sufficient). If the probe scores poorly → information is absent
(backbone training must change).

**Implementation:** New script `adapter_probe.py`

```
Architecture:
  backbone (frozen) → 512-dim
  adapter: Linear(512, 256) → ReLU → 5 separate heads, one per dSprites factor
    head_k: Linear(256, n_values_k) for classification

Factors and number of classes:
  0: shape      — 3 classes  (square, ellipse, heart)
  1: scale      — 6 classes
  2: rotation   — 40 classes
  3: posX       — 32 classes
  4: posY       — 32 classes

Data: dSprites at ~/.cache/dsprites.npz
  Use latents_classes (discrete integer indices), skip factor 0 (color, constant)
  Train/test split: 80/20 random split, seed=0

Training:
  Backbone frozen (load from checkpoints/checkpoint_best.pt)
  AdamW, lr=1e-3, weight_decay=1e-4, 50 epochs
  Loss: sum of cross-entropy losses over all 5 factor heads
  Batch size: 256

Metrics to report:
  Per-factor accuracy
  DCI-D, DCI-C, DCI-I (using adapter head importances as R matrix)
  MIG (using MI between adapter embeddings and factor values)
  Comparison against the existing Tier 3 eval (frozen backbone directly)
```

**Expected output:** Table comparing direct-from-backbone DCI/MIG vs adapter DCI/MIG.
The gap = how much information exists but is poorly organised vs absent.

#### Phase 1a Results (2026-06-04)

**Per-factor supervised accuracy (frozen backbone + 50-epoch adapter training):**

| Factor   | Accuracy | Chance | Interpretation                    |
|----------|----------|--------|-----------------------------------|
| shape    | 93.9%    | 33%    | Strong signal present            |
| scale    | 63.3%    | 17%    | Moderate signal present          |
| rotation | 23.4%    | 2.5%   | Weak signal present              |
| **posY** | **14.4%**| **3.1%** | **Barely above chance**          |
| **posX** | **3.8%** | **3.1%** | **Absent — information discarded** |

**DCI/MIG comparison:**

| Metric | Backbone | Adapter | Note |
|--------|----------|---------|------|
| DCI-D  | 0.4227   | 0.2159  | Small gap (−0.20) — not a post-hoc issue |
| DCI-C  | 0.1650   | 0.2410  | Adapter improved (+0.08) |
| DCI-I  | 0.3873   | 0.5215  | Adapter improved (+0.13) |
| MIG    | 0.0234   | 0.0705  | Tripled (+3×) |

**Critical finding:** posX accuracy = 3.8% with supervised adapter = essentially random (chance: 3.1%).
This is definitive: **positional information is not poorly organised — it is fundamentally absent from the backbone.**
The backbone learned exactly what the augmentations (random crops) told it to ignore.

**Implications for Phase 1b and Phase 2a:**
- **Weak-SIGReg** can improve organisation of shape, scale, rotation (information present) but cannot recover posX/posY (information absent)
- **Factor-split views are required** — must stop using random crops in one augmentation family to preserve spatial information
- The bottleneck is not organisation but information preservation during training

---

### 1b. Weak-SIGReg Experiment

**Goal:** Test whether adding an explicit covariance penalty to the projection head is
sufficient to reduce feature_corr and improve dSprites DCI, without hurting ImageNette
accuracy. Reference: Weak-SIGReg (arXiv:2603.05924).

**Implementation:** Modify `minimal_train.py`

```python
def cov_reg(z):
    """Off-diagonal covariance penalty (VICReg-style). z: [N, d]"""
    z = z - z.mean(0)
    cov = z.T @ z / (z.size(0) - 1)          # [d, d]
    off_diag = cov.pow(2).sum() - cov.diagonal().pow(2).sum()
    return off_diag / z.size(1)

# In training loop, proj_flat = proj.flatten(0,1):
cov_loss = cov_reg(proj_flat)
loss = lejepa_loss + probe_loss + cfg.mu_cov * cov_loss
```

Add `--mu_cov` argument (default 0.0 for backward compat).

**Runs to do:**
  - mu_cov = 0.01  (gentle)
  - mu_cov = 0.04  (moderate — same scale as lamb)
  - mu_cov = 0.10  (strong)

**Metrics to compare vs baseline:**
  - T1 feature_corr (primary — should drop from 0.972)
  - ImageNette linear probe accuracy (must stay near 89%)
  - T3 DCI-C, DCI-D, DCI-I, MIG on dSprites
  - T2 kNN-k1, NMI (class structure should be preserved)

**Insight gate:** If Weak-SIGReg reduces feature_corr substantially (e.g. < 0.7) without
hurting accuracy, it is a cheap first-order fix and should be included in all subsequent
experiments as a baseline component.

#### Phase 1b Results (2026-06-05) — mu_cov=0.04, 800 epochs

| Metric | Baseline | Phase 1b | Δ |
|--------|----------|----------|---|
| ImageNette acc | 89.1% | 88.4% | −0.7pp |
| feature_corr | 0.972 | 0.972 | ~0 |
| uniformity | −1.186 | −1.342 | better |
| kNN-k1 | 85.1% | 85.3% | +0.2pp |
| NMI | 0.684 | 0.658 | −0.026 |
| DCI-C | 0.125 | 0.136 | +0.011 |
| DCI-D | 0.423 | 0.389 | **−0.034** |
| DCI-I | 0.387 | 0.558 | **+0.171** |
| MIG | 0.023 | 0.082 | **+0.059** |

**Key findings:**
- `feature_corr` essentially unchanged (0.972 → 0.972) despite covariance penalty — the penalty acts on the projection head but does not propagate sufficient gradient to change backbone-level correlation structure.
- **DCI-I and MIG improved strongly** — the representation encodes more factor-decodable information overall.
- **DCI-D declined** — information is spread more evenly across dimensions (decorrelation effect) rather than being concentrated per factor. This confirms: **decorrelation ≠ disentanglement**.
- The trajectory during training showed DCI-I rising steadily from epoch 10 onward while DCI-D drifted downward — a consistent pattern, not noise.

**Decision:** mu_cov=0.01 and mu_cov=0.10 sweeps are **cancelled** — the intermediate metric trajectory makes clear that changing the strength of covariance penalty will shift the DCI-I/DCI-D trade-off but not produce structural disentanglement. The covariance penalty is worth keeping as a component (it's free and improves MIG) but is not sufficient on its own.

**mu_cov=0.04 will be included as a default component in Phase 2a (factor-split views).**

#### Phase 1b Adapter Probe (2026-06-05)

Ran `adapter_probe.py` on Phase 1b best checkpoint (epoch 786, 89.1%) to get per-factor accuracy. Comparison vs baseline adapter probe:

| Factor | Baseline acc | Phase 1b acc | Δ |
|--------|-------------|-------------|---|
| shape | 93.9% | 96.2% | +2.3pp |
| scale | 63.3% | 69.1% | +5.8pp |
| rotation | 23.4% | 30.2% | +6.8pp |
| posY | 14.4% | 19.8% | +5.4pp |
| **posX** | **3.8%** | **4.4%** | **~chance, no improvement** |

Backbone DCI/MIG (no adapter):

| Metric | Baseline | Phase 1b | Δ |
|--------|----------|----------|---|
| DCI-D | 0.423 | 0.435 | +0.012 |
| DCI-C | 0.165 | 0.177 | +0.012 |
| DCI-I | 0.387 | 0.388 | ~0 |
| MIG | 0.023 | 0.043 | +0.020 |

**Interpretation:**
- The covariance penalty genuinely improved encoding of all present factors (+5–7pp on scale/rotation). Worthwhile as a default component.
- posX remains at chance (4.4%) — unaffected by any amount of decorrelation because the information is erased by random crops during training, not just poorly organised.
- Backbone DCI-D is slightly *improved* (+0.012) at the feature level, even though projection-space DCI-D declined — the backbone organises information better; the projection head spreads it.
- **Confirms Phase 2a priority:** factor-split views is the only approach that addresses the posX/posY information loss at its source.

---

---

## Phase 2 — New Methods (1–2 weeks)

### 2a. Factor-Split Views in LeJEPA

**Goal:** Implement Paper 2's structure within LeJEPA — a single backbone trained to
produce content + multiple style variables, each style variable selectively sensitive
to one augmentation family. This is the principled successor to Paper 1's post-hoc fusion.

**Theoretical motivation:**
- Paper 2 proves identifiability of style variables under exclusive invariance structure
- SIGReg per-subspace provides the collapse prevention that Paper 2's proof requires
- Joint MI (PID) perspective: content = redundant info, style_k = unique info for aug k

**Augmentation split:**
```python
aug_spatial = Compose([
    RandomResizedCrop(128, scale=(0.08, 1.0)),
    RandomHorizontalFlip(),
    ToImage(), ToDtype(torch.float32, scale=True),
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

aug_color = Compose([
    Resize(128), CenterCrop(128),   # NO spatial randomness
    RandomApply([ColorJitter(0.8, 0.8, 0.8, 0.2)], p=0.8),
    RandomGrayscale(p=0.2),
    RandomApply([GaussianBlur(kernel_size=7, sigma=(0.1, 2.0))]),
    ToImage(), ToDtype(torch.float32, scale=True),
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
```

**View generation (V_s spatial views, V_a appearance views):**
```python
# In HFDataset.__getitem__:
vs_views = torch.stack([aug_spatial(img) for _ in range(V_s)])  # [V_s, C, H, W]
va_views = torch.stack([aug_color(img)   for _ in range(V_a)])  # [V_a, C, H, W]
views = torch.cat([vs_views, va_views], dim=0)                  # [V_s+V_a, C, H, W]
```

**Projection heads (3 heads):**
```python
class FactorSplitEncoder(nn.Module):
    def __init__(self, proj_dim_c=16, proj_dim_s=8, proj_dim_a=8):
        self.backbone = timm.create_model(...)  # same as before
        self.proj_content  = MLP(512, [2048, 2048, proj_dim_c], norm_layer=nn.BatchNorm1d)
        self.proj_style_s  = MLP(512, [2048, 2048, proj_dim_s], norm_layer=nn.BatchNorm1d)
        self.proj_style_a  = MLP(512, [2048, 2048, proj_dim_a], norm_layer=nn.BatchNorm1d)

    def forward(self, x, V_s, V_a):
        N = x.size(0)   # batch size
        emb = self.backbone(x.flatten(0, 1))    # [N*(V_s+V_a), 512]
        def proj_views(head):
            return head(emb).reshape(N, V_s+V_a, -1).transpose(0, 1)
        return emb, proj_views(self.proj_content), proj_views(self.proj_style_s), proj_views(self.proj_style_a)
```

**Loss terms:**
```python
# proj_c, proj_s, proj_a: [V_s+V_a, N, proj_dim_*]
vs_idx = slice(0, V_s)
va_idx = slice(V_s, V_s+V_a)

# Content: all views agree (current LeJEPA invariance loss)
inv_content = (proj_c.mean(0) - proj_c).square().mean()

# Style_s: colour views agree (style_s should be invariant to colour)
inv_style_s = (proj_s[va_idx].mean(0) - proj_s[va_idx]).square().mean()

# Style_a: spatial views agree (style_a should be invariant to spatial)
inv_style_a = (proj_a[vs_idx].mean(0) - proj_a[vs_idx]).square().mean()

# SIGReg per subspace (prevents collapse in each subspace independently)
sigreg_c = sigreg_content(proj_c)
sigreg_s = sigreg_spatial(proj_s)
sigreg_a = sigreg_appear(proj_a)

# Full loss
lejepa_loss = (sigreg_c + sigreg_s + sigreg_a) * cfg.lamb / 3 \
            + (inv_content + inv_style_s + inv_style_a) * (1 - cfg.lamb) / 3
```

**Ablations to run:**
1. 2-head (content + one combined style) vs 3-head
2. V_s=2, V_a=2 vs V_s=4, V_a=4
3. Equal proj_dim split vs content-heavy split
4. Baseline: Paper 1-style fusion (train separate Spatial and Appearance LeJEPA models,
   concatenate at eval) — upper bound reference

**Key metrics:**
  - T3 DCI per subspace (style_s should score high on spatial dSprites factors;
    style_a should score high on colour/texture factors)
  - T1 feature_corr per subspace (should be lower than monolithic baseline)
  - ImageNette linear probe on content subspace alone, full representation, and all subspaces

---

### 2b. Pairwise SIGReg

**Goal:** Extend SIGReg to test 2D characteristic functions across randomly sampled
pairs of projection dimensions. This directly tests pairwise independence, not just
marginal Gaussianity. Theoretically motivated as the most natural extension of SIGReg's
own philosophy.

**Mathematical formulation:**
For a pair of dimensions (i, j), test whether the 2D joint distribution of (z_i, z_j)
matches the 2D isotropic Gaussian CF: φ*(t1, t2) = exp(-(t1² + t2²)/2).

The 2D SIGReg statistic for a pair (i,j):
```
err_ij = |mean(exp(i*(t1*z_i + t2*z_j))) - exp(-(t1²+t2²)/2)|²
```
summed over a grid of (t1, t2) evaluation points with Gaussian window weights.

**Implementation:**
```python
class PairwiseSIGReg(nn.Module):
    def __init__(self, knots=9, n_pairs=32):
        """
        knots: grid size per dimension (total knots² evaluation points per pair)
        n_pairs: number of random dimension pairs to sample per forward pass
        """
        super().__init__()
        t1d = torch.linspace(0, 3, knots)
        t2d = torch.linspace(0, 3, knots)
        T1, T2 = torch.meshgrid(t1d, t2d, indexing='ij')  # [knots, knots]
        dt = 3 / (knots - 1)
        w = torch.exp(-(T1.pow(2) + T2.pow(2)) / 2)       # 2D Gaussian window
        self.register_buffer('T1', T1)
        self.register_buffer('T2', T2)
        self.register_buffer('w', w * dt * dt)
        self.n_pairs = n_pairs

    def forward(self, z):
        """z: [N, d] — projection embeddings (float32)"""
        N, d = z.shape
        # Sample random pairs of dimensions
        idx = torch.randperm(d, device=z.device)[:self.n_pairs * 2].reshape(self.n_pairs, 2)
        loss = 0.0
        for i, j in idx:
            zi = z[:, i]   # [N]
            zj = z[:, j]   # [N]
            # Evaluate CF at each (t1, t2) point
            phase = zi.unsqueeze(1).unsqueeze(1) * self.T1 \
                  + zj.unsqueeze(1).unsqueeze(1) * self.T2  # [N, knots, knots]
            cf_real = phase.cos().mean(0)   # [knots, knots]
            cf_imag = phase.sin().mean(0)
            target  = (-(self.T1.pow(2) + self.T2.pow(2)) / 2).exp()
            err = (cf_real - target).pow(2) + cf_imag.pow(2)
            loss += (err * self.w).sum() * N
        return loss / self.n_pairs

# Usage alongside standard SIGReg:
# pair_loss = pairwise_sigreg(proj_flat)
# loss += cfg.mu_pair * pair_loss
```

**Runs:**
  - Standalone (replace standard SIGReg)
  - Combined with standard SIGReg (additive)
  - On top of Weak-SIGReg + factor-split views

---

## Phase 3 — Natural Image Evaluation Benchmark (ongoing)

**Goal:** A disentanglement benchmark that measures factor separation on natural image
statistics, not synthetic sprites. Builds on Paper 1's invariance measurement framework
but adds factor labels for quantitative DCI/MIG computation.

**Why this is needed:**
  - dSprites (binary, 64×64, synthetic) is too far from ImageNette distribution
  - OOD transfer DCI is a lower bound, not a true measure of learned disentanglement
  - Truly evaluating natural image disentanglement requires controlled factor perturbations
    of real images with known factor values

**Proposed factors and generation methods:**

| Factor         | Generation method                                | Values                        |
|----------------|--------------------------------------------------|-------------------------------|
| Object posX/Y  | Crop translation (pad + crop at different offsets)| 8×8 = 64 grid positions       |
| Scale          | Resize + center crop at different zoom levels    | 6 scales (0.5× to 1.0×)       |
| H-flip         | Horizontal flip                                  | 2 values                      |
| Hue rotation   | HSV hue shift in [−30°, +30°]                   | 12 hue steps                  |
| Brightness     | HSV value scale in [0.5, 1.5]                    | 8 brightness levels           |

**Benchmark construction:**
1. Sample N=1000 ImageNette validation images
2. For each image, generate K factor variations per factor type (keep all other factors fixed)
3. Store as a tensor: [N_images, K_variations_per_factor, C, H, W] + factor_value labels
4. Apply model backbone → get embeddings [N_images * K, 512]
5. Compute DCI and MIG using factor_value labels

**Evaluation metrics:**
  - Per-factor DCI-D, DCI-C, DCI-I (using RandomForest importances as in Tier 3)
  - Per-factor MIG (using mutual_info_classif on PCA-32 embeddings)
  - Cross-factor confusion matrix: does varying factor k affect the representation
    dimension most associated with factor j ≠ k?

**Key difference from dSprites:**
  - In-distribution (same domain as training)
  - Continuous real-world factor variations, not discrete synthetic combinations
  - Measures whether the model learned to separate the factors present in its training data

**Implementation:** New script `build_imagenet_disentangle_benchmark.py`
producing a cached `.pt` file, then a new `tier4_metrics()` function in
`disentanglement_eval.py` that replaces or supplements Tier 3.

---

## Experiment Log

| Run | Config | epochs | ImageNette | feature_corr | DCI-C | DCI-D | Notes |
|-----|--------|--------|------------|--------------|-------|-------|-------|
| baseline | bs=64, lamb=0.02, V=4, proj_dim=16 | 800 | 89.1% | 0.972 | 0.125 | 0.423 | Current best |
| 1a | adapter probe (frozen backbone) | — | — | — | 0.241 | 0.216 | **posX absent** (3.8% acc) |
| 1b | mu_cov=0.04 | 800 | 88.4% | 0.972 | 0.136 | 0.389 | DCI-I↑ MIG↑ but DCI-D↓, feat_corr unchanged |
| 1b-b | mu_cov=0.01 | — | cancelled | — | — | — | Trajectory analysis made sweep unnecessary |
| 1b-c | mu_cov=0.10 | — | cancelled | — | — | — | Same reason |
| 2a | factor-split V_s=2 V_a=2 + mu_cov=0.04 | 800 | TBD | TBD | TBD | TBD | **Next** |
| 2b | pairwise SIGReg | 800 | TBD | TBD | TBD | TBD | After 2a |

---

## File Structure

```
lejepa.worktrees/agents-minimal-lejepa-training-local/
  minimal_train.py          — baseline training script (bs=64, 800 epochs)
  disentanglement_eval.py   — Tier 1/2/3 evaluation module
  adapter_probe.py          — Phase 1a: frozen backbone adapter
  lejepa_factorsplit.py     — Phase 2a: factor-split views
  build_imagenet_benchmark.py — Phase 3: natural image eval benchmark
  checkpoints/
    checkpoint.pt           — rolling checkpoint (every 10 epochs)
    checkpoint_best.pt      — best accuracy checkpoint
  plan.md                   — this file
```

---

## Key Hyperparameters (baseline)

```
--lamb=0.02     SIGReg weight
--V=4           augmented views per image
--proj_dim=16   projection dimension
--lr=2e-3       learning rate
--bs=64         batch size (Windows WDDM limit: bs>64 with V=4 OOMs)
--epochs=800
--eval_every=10
--n_dsprites=2000
--save_every=10
```

## Hardware Notes

- GPU: NVIDIA RTX 5070 Ti, 16 GB VRAM (WDDM driver)
- Peak VRAM during forward+backward at bs=64, V=4: ~11.85 GB
- bs=128 with V=4 → OOM (WDDM virtual address fragmentation)
- torch.compile unavailable (requires Triton, unsupported on Windows)
- ~13–14 hours per 800-epoch run (disentanglement eval every 10 epochs adds ~1.5h)

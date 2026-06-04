"""
Disentanglement evaluation for LeJEPA — called every eval_every epochs.

Tier 1 – structure (no labels):    uniformity, alignment, feature correlation
Tier 2 – class-based (ImageNette): k-NN accuracy, NMI, ARI, silhouette
Tier 3 – factor-based (dSprites):  MIG, DCI-D, DCI-C, DCI-I

Tier 3 note: the model is evaluated OOD on dSprites (binary 64×64 → RGB 128×128).
Scores measure whether ImageNette-learned features align with low-level visual factors.
"""

import os
import urllib.request
import numpy as np
import torch
import torch.nn.functional as F


# ─── Utilities ────────────────────────────────────────────────────────────────

def _get_backbone(model):
    """Unwrap torch.compile's OptimizedModule if present."""
    return model._orig_mod.backbone if hasattr(model, "_orig_mod") else model.backbone


@torch.inference_mode()
def _collect_embeddings(backbone, loader, device):
    """Extract backbone embeddings (first view only) from a DataLoader."""
    backbone.eval()
    embs, labels = [], []
    for imgs, ys in loader:
        if imgs.dim() == 5:          # [B, V, C, H, W] → take view 0
            imgs = imgs[:, 0]
        imgs = imgs.to(device, non_blocking=True)
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            e = backbone(imgs).float()
        embs.append(e.cpu())
        labels.append(ys)
    return torch.cat(embs), torch.cat(labels)


# ─── Tier 1: structure metrics ────────────────────────────────────────────────

def _uniformity(z, t=2):
    """
    Wang & Isola (2020) uniformity loss.
    Lower (more negative) = embeddings more uniformly spread on hypersphere.
    """
    z = F.normalize(z.float(), dim=-1)
    return torch.pdist(z).pow(2).mul(-t).exp().mean().log().item()


def _alignment(z1, z2, alpha=2):
    """
    Wang & Isola (2020) alignment loss on a batch of positive pairs.
    Lower = better invariance to augmentation.
    """
    z1 = F.normalize(z1.float(), dim=-1)
    z2 = F.normalize(z2.float(), dim=-1)
    return (z1 - z2).norm(dim=-1).pow(alpha).mean().item()


def _feature_correlation(z):
    """
    Off-diagonal covariance ratio.
    0 = fully independent dimensions, 1 = fully correlated.
    """
    z = z.float() - z.float().mean(0)
    cov = z.T @ z / (z.size(0) - 1)
    off_diag = cov - torch.diag(cov.diag())
    return (off_diag.norm() / (cov.norm() + 1e-8)).item()


def tier1(val_embs, train_loader, backbone, device):
    """Tier 1: structure metrics. Alignment uses one training batch for augmented pairs."""
    backbone.eval()
    imgs, _ = next(iter(train_loader))      # [B, V, C, H, W]
    with torch.inference_mode(), torch.autocast(device_type=device, dtype=torch.bfloat16):
        z1 = backbone(imgs[:, 0].to(device)).float().cpu()
        z2 = backbone(imgs[:, 1].to(device)).float().cpu()
    return {
        "disentangle/t1_uniformity":   _uniformity(val_embs),
        "disentangle/t1_alignment":    _alignment(z1, z2),
        "disentangle/t1_feature_corr": _feature_correlation(val_embs),
    }


# ─── Tier 2: class-based metrics ─────────────────────────────────────────────

def tier2(train_embs, train_labels, val_embs, val_labels):
    """Tier 2: k-NN accuracy, NMI, ARI, silhouette on ImageNette val set."""
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.metrics import (
        normalized_mutual_info_score, adjusted_rand_score, silhouette_score,
    )

    tr   = F.normalize(train_embs.float(), dim=-1).numpy()
    vl   = F.normalize(val_embs.float(),   dim=-1).numpy()
    tr_y = train_labels.numpy()
    vl_y = val_labels.numpy()

    results = {}
    for k in (1, 5, 20):
        knn = KNeighborsClassifier(n_neighbors=k, metric="cosine", n_jobs=-1)
        knn.fit(tr, tr_y)
        results[f"disentangle/t2_knn_k{k}"] = knn.score(vl, vl_y)

    km    = MiniBatchKMeans(n_clusters=10, random_state=0, n_init=5)
    preds = km.fit_predict(vl)
    results["disentangle/t2_nmi"]        = normalized_mutual_info_score(vl_y, preds)
    results["disentangle/t2_ari"]        = adjusted_rand_score(vl_y, preds)
    results["disentangle/t2_silhouette"] = silhouette_score(
        vl, vl_y, sample_size=min(3000, len(vl_y)), random_state=0
    )
    return results


# ─── Tier 3: dSprites factor metrics ─────────────────────────────────────────

_DSPRITES_URL  = (
    "https://github.com/deepmind/dsprites-dataset/raw/master/"
    "dsprites_ndarray_co1sh3sc6or40x32y32_64x64.npz"
)
_DSPRITES_PATH = os.path.join(os.path.expanduser("~"), ".cache", "dsprites.npz")

# Factor names at indices 1–5 (index 0 = color = constant, always excluded)
_FACTOR_NAMES = ["shape", "scale", "rotation", "posX", "posY"]


def _ensure_dsprites():
    if os.path.exists(_DSPRITES_PATH):
        return
    os.makedirs(os.path.dirname(_DSPRITES_PATH), exist_ok=True)
    print("Downloading dSprites (~74 MB) …")
    urllib.request.urlretrieve(_DSPRITES_URL, _DSPRITES_PATH)
    print("dSprites ready.")


@torch.inference_mode()
def _dsprites_embeddings(backbone, n_samples, device, batch_size=256, seed=0):
    """
    Sample n_samples dSprites images, preprocess to RGB 128×128 with ImageNet
    normalisation, and embed with backbone.

    Returns:
        z:       (n_samples, emb_dim) float32 numpy
        factors: (n_samples, 5)       int numpy  (shape/scale/rotation/posX/posY)
    """
    _ensure_dsprites()
    rng  = np.random.default_rng(seed)
    data = np.load(_DSPRITES_PATH, allow_pickle=True, encoding="latin1")

    idx     = rng.choice(data["imgs"].shape[0], n_samples, replace=False)
    imgs    = data["imgs"][idx].astype(np.float32)            # (n, 64, 64) binary 0/1
    factors = data["latents_classes"][idx, 1:].astype(int)    # (n, 5) skip color

    # Preprocess: grayscale 64² → RGB 128², ImageNet-normalized
    mean   = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std    = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    imgs_t = torch.from_numpy(imgs).unsqueeze(1).expand(-1, 3, -1, -1).clone()
    imgs_t = F.interpolate(imgs_t, size=128, mode="bilinear", align_corners=False)
    imgs_t = (imgs_t - mean) / std

    backbone.eval()
    embs = []
    for i in range(0, n_samples, batch_size):
        batch = imgs_t[i : i + batch_size].to(device)
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            embs.append(backbone(batch).float().cpu())
    return torch.cat(embs).numpy(), factors


def _mig(z_np, factors):
    """
    Mutual Information Gap (Chen et al. 2018).

    PCA(32) compression applied first to make MI estimation tractable.
    Uses mutual_info_classif since dSprites factors are discrete classes.
    Score ∈ [0, 1]; higher = each factor captured by fewer, more exclusive dims.
    """
    from sklearn.decomposition import PCA
    from sklearn.feature_selection import mutual_info_classif
    from scipy.stats import entropy

    n_comp = min(32, z_np.shape[1], z_np.shape[0] - 1)
    z      = PCA(n_components=n_comp, random_state=0).fit_transform(z_np)
    K      = factors.shape[1]
    mi     = np.zeros((n_comp, K))
    for k in range(K):
        mi[:, k] = mutual_info_classif(z, factors[:, k], random_state=0)

    mig_per_factor = []
    for k in range(K):
        col  = mi[:, k]
        top2 = np.sort(col)[::-1][:2]
        _, cnts = np.unique(factors[:, k], return_counts=True)
        h    = entropy(cnts.astype(float) + 1e-10)
        if h > 0 and len(top2) >= 2:
            mig_per_factor.append((top2[0] - top2[1]) / h)
    return float(np.mean(mig_per_factor)) if mig_per_factor else 0.0


def _dci(z_np, factors):
    """
    DCI Disentanglement / Completeness / Informativeness (Eastwood & Williams 2018).

    Builds importance matrix R[d, K] via RandomForestClassifier per factor.
      D: each factor captured by few dimensions  (low per-factor column entropy)
      C: each dimension captures few factors     (low per-dim row entropy)
      I: factors are linearly predictable        (mean classification accuracy)

    All three ∈ [0, 1]; higher is better.
    """
    from sklearn.ensemble import RandomForestClassifier
    from scipy.stats import entropy

    d, K = z_np.shape[1], factors.shape[1]
    R    = np.zeros((d, K))
    inf_scores = []

    for k in range(K):
        clf = RandomForestClassifier(
            n_estimators=20, max_depth=6, random_state=0, n_jobs=-1
        )
        clf.fit(z_np, factors[:, k])
        R[:, k] = clf.feature_importances_
        inf_scores.append(clf.score(z_np, factors[:, k]))

    def _axis_score(mat, axis):
        """1 – mean normalised entropy along axis (higher = more concentrated)."""
        n_other = mat.shape[1 - axis]
        scores  = []
        for i in range(mat.shape[axis]):
            vec = np.take(mat, i, axis=axis)
            if vec.sum() > 1e-10:
                p     = vec / vec.sum()
                h_norm = entropy(p + 1e-11) / np.log(n_other + 1e-10)
                scores.append(1.0 - h_norm)
        return float(np.mean(scores)) if scores else 0.0

    return {
        "disentangle/t3_dci_d": _axis_score(R, axis=0),   # per-factor columns
        "disentangle/t3_dci_c": _axis_score(R, axis=1),   # per-dimension rows
        "disentangle/t3_dci_i": float(np.mean(inf_scores)),
    }


def tier3(backbone, n_samples, device):
    """Tier 3: MIG and DCI on dSprites (OOD transfer evaluation)."""
    z_np, factors = _dsprites_embeddings(backbone, n_samples, device)
    return {
        "disentangle/t3_mig": _mig(z_np, factors),
        **_dci(z_np, factors),
    }


# ─── Main entry point ─────────────────────────────────────────────────────────

def run_eval(model, train_loader, val_loader, device="cuda", n_dsprites=2000):
    """
    Run all three tiers and return a flat dict ready for wandb.log().
    val_loader must use V=1 (already the case in minimal_train.py).
    """
    backbone = _get_backbone(model)

    print("  [disentangle] collecting embeddings …", end=" ", flush=True)
    val_embs,   val_labels   = _collect_embeddings(backbone, val_loader,   device)
    train_embs, train_labels = _collect_embeddings(backbone, train_loader, device)
    print("done")

    results = {}

    print("  [disentangle] tier 1 (structure) …",   end=" ", flush=True)
    results.update(tier1(val_embs, train_loader, backbone, device))
    print("done")

    print("  [disentangle] tier 2 (class-based) …", end=" ", flush=True)
    results.update(tier2(train_embs, train_labels, val_embs, val_labels))
    print("done")

    print("  [disentangle] tier 3 (dSprites) …",    end=" ", flush=True)
    results.update(tier3(backbone, n_dsprites, device))
    print("done")

    return results

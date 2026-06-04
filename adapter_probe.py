"""
Phase 1a: Disentangling Adapter Probe

Trains a lightweight MLP adapter on top of the frozen LeJEPA backbone against
dSprites factor labels. Compares DCI/MIG directly from backbone embeddings vs
the adapter's learned subspace — establishing the upper bound on disentanglement
achievable by post-hoc reorganisation.

Usage:
    python adapter_probe.py
    python adapter_probe.py --checkpoint checkpoints/checkpoint_best.pt --n_samples 20000
"""

import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split
import timm
from torchvision.ops import MLP
import wandb

from disentanglement_eval import _dci, _mig, _ensure_dsprites, _DSPRITES_PATH

FACTOR_NAMES  = ["shape", "scale", "rotation", "posX", "posY"]
FACTOR_NCLASS = [3, 6, 40, 32, 32]


# ── Models ────────────────────────────────────────────────────────────────────

class ViTEncoder(nn.Module):
    def __init__(self, proj_dim=16):
        super().__init__()
        self.backbone = timm.create_model(
            "vit_small_patch8_224", pretrained=False, num_classes=512,
            drop_path_rate=0.1, img_size=128,
        )
        self.proj = MLP(512, [2048, 2048, proj_dim], norm_layer=nn.BatchNorm1d)

    def forward(self, x):
        N, V = x.shape[:2]
        emb = self.backbone(x.flatten(0, 1))
        return emb, self.proj(emb).reshape(N, V, -1).transpose(0, 1)


class DisentanglingAdapter(nn.Module):
    """
    Small supervised adapter trained on top of frozen backbone embeddings.
    Shared trunk feeds into one classification head per dSprites factor.
    """
    def __init__(self, in_dim=512, hidden_dim=256):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.ReLU())
        self.heads  = nn.ModuleList([
            nn.Linear(hidden_dim, n) for n in FACTOR_NCLASS
        ])

    def forward(self, z):
        h = self.shared(z)
        return [head(h) for head in self.heads]

    def embedding(self, z):
        return self.shared(z)


# ── Data ──────────────────────────────────────────────────────────────────────

def extract_backbone_embeddings(backbone, n_samples, device, batch_size=256, seed=0):
    """
    Sample n_samples dSprites images, preprocess to model input format,
    and extract frozen backbone embeddings. Returns (embs, factors).
    """
    _ensure_dsprites()
    rng  = np.random.default_rng(seed)
    data = np.load(_DSPRITES_PATH, allow_pickle=True, encoding="latin1")

    idx     = rng.choice(data["imgs"].shape[0], n_samples, replace=False)
    imgs    = data["imgs"][idx].astype(np.float32)          # (n, 64, 64) binary
    factors = data["latents_classes"][idx, 1:].astype(int)  # (n, 5)  skip color

    mean   = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std    = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    imgs_t = torch.from_numpy(imgs).unsqueeze(1).expand(-1, 3, -1, -1).clone()
    imgs_t = F.interpolate(imgs_t, size=128, mode="bilinear", align_corners=False)
    imgs_t = (imgs_t - mean) / std

    backbone.eval()
    embs = []
    with torch.inference_mode():
        for i in range(0, n_samples, batch_size):
            batch = imgs_t[i:i+batch_size].to(device)
            with torch.autocast(device_type=device, dtype=torch.bfloat16):
                embs.append(backbone(batch).float().cpu())
    return torch.cat(embs), torch.from_numpy(factors)


# ── Training ──────────────────────────────────────────────────────────────────

def train_one_epoch(adapter, loader, opt, device):
    adapter.train()
    total = 0.0
    for z, y in loader:
        z, y = z.to(device), y.to(device)
        logits = adapter(z)
        loss = sum(F.cross_entropy(logits[k], y[:, k]) for k in range(len(FACTOR_NAMES)))
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item()
    return total / len(loader)


@torch.inference_mode()
def evaluate(adapter, loader, device):
    adapter.eval()
    correct = [0] * len(FACTOR_NAMES)
    total   = 0
    for z, y in loader:
        z, y = z.to(device), y.to(device)
        for k, logits_k in enumerate(adapter(z)):
            correct[k] += (logits_k.argmax(1) == y[:, k]).sum().item()
        total += y.size(0)
    return [c / total for c in correct]


@torch.inference_mode()
def collect_adapter_embeddings(adapter, loader, device):
    adapter.eval()
    out = []
    for z, _ in loader:
        out.append(adapter.embedding(z.to(device)).cpu())
    return torch.cat(out).numpy()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/checkpoint_best.pt")
    parser.add_argument("--n_samples",  type=int, default=20000)
    parser.add_argument("--epochs",     type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--seed",       type=int, default=0)
    cfg = parser.parse_args()

    device = "cuda"
    wandb.init(project="LeJEPA", config=vars(cfg), name="adapter-probe",
               tags=["diagnostic", "phase-1a"])
    torch.manual_seed(cfg.seed)

    # ── Load frozen backbone ──────────────────────────────────────────────────
    print(f"Loading checkpoint: {cfg.checkpoint}")
    ckpt     = torch.load(cfg.checkpoint, map_location="cpu", weights_only=False)
    proj_dim = ckpt["cfg"].get("proj_dim", 16)
    net      = ViTEncoder(proj_dim=proj_dim).to(device)
    net.load_state_dict(ckpt["net"])
    backbone = net.backbone
    for p in backbone.parameters():
        p.requires_grad_(False)
    print(f"Backbone loaded (epoch {ckpt['epoch']}, best_acc {ckpt['best_acc']:.4f})")

    # ── Extract backbone embeddings (cached — no recomputation per epoch) ─────
    print(f"Extracting embeddings for {cfg.n_samples} dSprites samples...")
    embs, factors = extract_backbone_embeddings(
        backbone, cfg.n_samples, device, cfg.batch_size, cfg.seed
    )
    print(f"Embeddings: {embs.shape}  Factors: {factors.shape}")

    # ── Baseline: DCI/MIG directly on backbone embeddings (no adapter) ────────
    print("\nBaseline DCI/MIG on raw backbone embeddings...")
    z_np  = embs.numpy()
    f_np  = factors.numpy()
    b_dci = _dci(z_np, f_np)
    b_mig = _mig(z_np, f_np)
    print(f"  DCI-D: {b_dci['disentangle/t3_dci_d']:.4f}  "
          f"DCI-C: {b_dci['disentangle/t3_dci_c']:.4f}  "
          f"DCI-I: {b_dci['disentangle/t3_dci_i']:.4f}  "
          f"MIG: {b_mig:.4f}")
    wandb.log({
        "baseline/dci_d": b_dci["disentangle/t3_dci_d"],
        "baseline/dci_c": b_dci["disentangle/t3_dci_c"],
        "baseline/dci_i": b_dci["disentangle/t3_dci_i"],
        "baseline/mig":   b_mig,
    })

    # ── Build dataloaders ─────────────────────────────────────────────────────
    dataset = TensorDataset(embs, factors)
    n_train = int(0.8 * len(dataset))
    n_test  = len(dataset) - n_train
    gen     = torch.Generator().manual_seed(cfg.seed)
    train_ds, test_ds = random_split(dataset, [n_train, n_test], generator=gen)
    train_dl = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    test_dl  = DataLoader(test_ds,  batch_size=cfg.batch_size)

    # ── Train adapter ─────────────────────────────────────────────────────────
    adapter = DisentanglingAdapter(in_dim=512, hidden_dim=cfg.hidden_dim).to(device)
    n_params = sum(p.numel() for p in adapter.parameters())
    print(f"\nTraining adapter ({n_params:,} params) for {cfg.epochs} epochs...")
    opt = torch.optim.AdamW(adapter.parameters(), lr=1e-3, weight_decay=1e-4)

    for epoch in range(cfg.epochs):
        loss = train_one_epoch(adapter, train_dl, opt, device)
        if (epoch + 1) % 10 == 0:
            accs = evaluate(adapter, test_dl, device)
            acc_str = "  ".join(f"{n}:{a:.3f}" for n, a in zip(FACTOR_NAMES, accs))
            print(f"  Epoch {epoch+1}/{cfg.epochs}  loss:{loss:.4f}  {acc_str}")
            log = {"train/loss": loss}
            for name, acc in zip(FACTOR_NAMES, accs):
                log[f"adapter/acc_{name}"] = acc
            wandb.log(log, step=epoch)

    # ── Final accuracy ────────────────────────────────────────────────────────
    final_accs = evaluate(adapter, test_dl, device)

    # ── DCI/MIG on adapter embeddings (256-dim shared trunk) ──────────────────
    print("\nComputing DCI/MIG on adapter embeddings...")
    adapter_embs  = collect_adapter_embeddings(adapter, test_dl, device)
    test_factors  = factors[test_ds.indices].numpy()
    a_dci = _dci(adapter_embs, test_factors)
    a_mig = _mig(adapter_embs, test_factors)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    header = f"{'Metric':<12} {'Backbone (direct)':>20} {'Adapter':>12}"
    print(header)
    print("-"*60)
    rows = [
        ("DCI-D", b_dci["disentangle/t3_dci_d"], a_dci["disentangle/t3_dci_d"]),
        ("DCI-C", b_dci["disentangle/t3_dci_c"], a_dci["disentangle/t3_dci_c"]),
        ("DCI-I", b_dci["disentangle/t3_dci_i"], a_dci["disentangle/t3_dci_i"]),
        ("MIG",   b_mig,                           a_mig),
    ]
    for name, base, adap in rows:
        print(f"{name:<12} {base:>20.4f} {adap:>12.4f}")
    print()
    print("Adapter per-factor test accuracy:")
    for name, acc in zip(FACTOR_NAMES, final_accs):
        print(f"  {name:<12} {acc:.4f}")
    print()
    print("Interpretation:")
    gap_dci_d = a_dci["disentangle/t3_dci_d"] - b_dci["disentangle/t3_dci_d"]
    if gap_dci_d > 0.1:
        print("  Large DCI-D gap: information IS in the backbone but poorly organised.")
        print("  -> Structural fixes (Weak-SIGReg, factor-split views) should help.")
    else:
        print("  Small DCI-D gap: the backbone is already close to its disentanglement ceiling.")
        print("  -> Backbone training changes are needed to improve further.")

    wandb.log({
        "adapter/dci_d": a_dci["disentangle/t3_dci_d"],
        "adapter/dci_c": a_dci["disentangle/t3_dci_c"],
        "adapter/dci_i": a_dci["disentangle/t3_dci_i"],
        "adapter/mig":   a_mig,
        **{f"adapter/acc_{n}": a for n, a in zip(FACTOR_NAMES, final_accs)},
    })
    wandb.finish()


if __name__ == "__main__":
    main()

import argparse, os, tarfile, time, urllib.request
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.transforms import v2
from torchvision.datasets import ImageFolder
import timm, wandb, tqdm
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from torchvision.ops import MLP


class SIGReg(torch.nn.Module):
    def __init__(self, knots=17):
        super().__init__()
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj):
        A = torch.randn(proj.size(-1), 256, device="cuda")
        A = A.div_(A.norm(p=2, dim=0))
        x_t = (proj @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * proj.size(-2)
        return statistic.mean()


def cov_reg(z):
    """Off-diagonal covariance penalty (VICReg-style). z: [N, d]"""
    z = z - z.mean(0)
    cov = z.T @ z / (z.size(0) - 1)
    off_diag = cov.pow(2).sum() - cov.diagonal().pow(2).sum()
    return off_diag / z.size(1)


class ViTEncoder(nn.Module):
    def __init__(self, proj_dim=128):
        super().__init__()
        self.backbone = timm.create_model(
            "vit_small_patch8_224",
            pretrained=False,
            num_classes=512,
            drop_path_rate=0.1,
            img_size=128,
        )
        self.proj = MLP(512, [2048, 2048, proj_dim], norm_layer=nn.BatchNorm1d)

    def forward(self, x):
        N, V = x.shape[:2]
        emb = self.backbone(x.flatten(0, 1))
        return emb, self.proj(emb).reshape(N, V, -1).transpose(0, 1)


IMAGENETTE_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"
IMAGENETTE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "imagenette2-160")

def _ensure_imagenette():
    if os.path.isdir(IMAGENETTE_DIR):
        return
    tgz = IMAGENETTE_DIR + ".tgz"
    parent = os.path.dirname(IMAGENETTE_DIR)
    os.makedirs(parent, exist_ok=True)
    print("Downloading ImageNette (~95 MB)...")
    urllib.request.urlretrieve(IMAGENETTE_URL, tgz)
    print("Extracting...")
    with tarfile.open(tgz) as t:
        t.extractall(parent)
    os.rename(os.path.join(parent, "imagenette2-160"), IMAGENETTE_DIR)
    os.remove(tgz)



class HFDataset(torch.utils.data.Dataset):
    def __init__(self, split, V=1):
        _ensure_imagenette()
        self.V = V
        folder = "train" if split == "train" else "val"
        root = os.path.join(IMAGENETTE_DIR, folder)
        # ImageFolder assigns 0-9 labels sorted alphabetically — consistent across splits
        self.ds = ImageFolder(root)
        self.aug = v2.Compose(
            [
                v2.RandomResizedCrop(128, scale=(0.08, 1.0)),
                v2.RandomApply([v2.ColorJitter(0.8, 0.8, 0.8, 0.2)], p=0.8),
                v2.RandomGrayscale(p=0.2),
                v2.RandomApply([v2.GaussianBlur(kernel_size=7, sigma=(0.1, 2.0))]),
                v2.RandomApply([v2.RandomSolarize(threshold=128)], p=0.2),
                v2.RandomHorizontalFlip(),
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self.test = v2.Compose(
            [
                v2.Resize(128),
                v2.CenterCrop(128),
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def __getitem__(self, i):
        img, label = self.ds[i]
        transform = self.aug if self.V > 1 else self.test
        return torch.stack([transform(img) for _ in range(self.V)]), label

    def __len__(self):
        return len(self.ds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lamb", type=float, default=0.02)
    parser.add_argument("--V", type=int, default=4)
    parser.add_argument("--proj_dim", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--bs", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--compile", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval_every", type=int, default=10)
    parser.add_argument("--n_dsprites", type=int, default=2000)
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--no_resume", action="store_true", default=False)
    parser.add_argument("--mu_cov", type=float, default=0.0,
                        help="Off-diagonal covariance penalty weight (Weak-SIGReg)")
    cfg = parser.parse_args()
    import disentanglement_eval as de

    # ── Checkpoint discovery (must happen before wandb.init) ─────────────────
    ckpt_dir  = os.path.join(os.path.dirname(os.path.abspath(__file__)), cfg.checkpoint_dir)
    ckpt_path = os.path.join(ckpt_dir, "checkpoint.pt")
    best_path = os.path.join(ckpt_dir, "checkpoint_best.pt")
    os.makedirs(ckpt_dir, exist_ok=True)

    resuming      = not cfg.no_resume and os.path.exists(ckpt_path)
    wandb_run_id  = None
    start_epoch   = 0
    best_acc      = 0.0
    if resuming:
        probe_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        start_epoch  = probe_ckpt["epoch"] + 1
        best_acc     = probe_ckpt.get("best_acc", 0.0)
        wandb_run_id = probe_ckpt.get("wandb_run_id")
        print(f"Checkpoint found — resuming from epoch {start_epoch}, best acc {best_acc:.4f}")

    # ── W&B init (resume same run if we have a run ID) ────────────────────────
    wandb.init(
        project  = "LeJEPA",
        config   = vars(cfg),
        mode     = "online",
        id       = wandb_run_id,
        resume   = "must" if wandb_run_id else "allow",
    )

    torch.manual_seed(cfg.seed)
    torch.backends.cudnn.benchmark = True  # free perf gain for fixed input sizes
    torch.cuda.empty_cache()              # clear any stale allocations from previous runs

    train_ds = HFDataset("train", V=cfg.V)
    test_ds = HFDataset("validation", V=1)
    # prefetch_factor=2 (down from 4): avoids pinned-memory overcommit on Windows WDDM
    # which maps pinned CPU buffers into GPU virtual address space
    pf = 2 if cfg.num_workers > 0 else None
    train = DataLoader(
        train_ds, batch_size=cfg.bs, shuffle=True, drop_last=True,
        num_workers=cfg.num_workers, pin_memory=True,
        persistent_workers=cfg.num_workers > 0, prefetch_factor=pf,
    )
    test = DataLoader(
        test_ds, batch_size=256, num_workers=cfg.num_workers,
        pin_memory=True, persistent_workers=cfg.num_workers > 0,
        prefetch_factor=pf,
    )

    # modules and loss
    net = ViTEncoder(proj_dim=cfg.proj_dim).to("cuda")
    # keep param refs before compile so grad norms work on the original tensors
    backbone_params = list(net.backbone.parameters())
    proj_params = list(net.proj.parameters())
    if cfg.compile:
        print("Compiling model (takes ~1 min on first run, amortised over training)...")
        net = torch.compile(net)
    probe = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 10)).to("cuda")
    sigreg = SIGReg().to("cuda")
    # Optimizer and scheduler
    g1 = {"params": net.parameters(), "lr": cfg.lr, "weight_decay": 5e-2}
    g2 = {"params": probe.parameters(), "lr": 1e-3, "weight_decay": 1e-7}
    opt = torch.optim.AdamW([g1, g2])
    warmup_steps = len(train)
    total_steps = len(train) * cfg.epochs
    s1 = LinearLR(opt, start_factor=0.01, total_iters=warmup_steps)
    # guard against T_max=0 when epochs=1 (warmup fills entire budget)
    s2 = CosineAnnealingLR(opt, T_max=max(total_steps - warmup_steps, 1), eta_min=1e-3)
    scheduler = SequentialLR(opt, schedulers=[s1, s2], milestones=[warmup_steps])

    scaler = GradScaler(enabled="cuda" == "cuda")

    # ── Restore checkpoint state dicts ───────────────────────────────────────
    if resuming:
        net.load_state_dict(probe_ckpt["net"])
        probe.load_state_dict(probe_ckpt["probe"])
        opt.load_state_dict(probe_ckpt["opt"])
        scheduler.load_state_dict(probe_ckpt["scheduler"])
        scaler.load_state_dict(probe_ckpt["scaler"])
        del probe_ckpt  # free CPU memory
        print(f"State restored — continuing from epoch {start_epoch}")

    print(f"VRAM allocated: {torch.cuda.memory_allocated()/1e9:.2f} GB  "
          f"reserved: {torch.cuda.memory_reserved()/1e9:.2f} GB")

    # Training
    for epoch in range(start_epoch, cfg.epochs):
        torch.cuda.reset_peak_memory_stats()
        net.train(), probe.train()
        t0 = time.perf_counter()
        samples_seen = 0
        for vs, y in tqdm.tqdm(train, total=len(train), desc=f"Epoch {epoch+1}/{cfg.epochs}"):
            with autocast("cuda", dtype=torch.bfloat16):
                vs = vs.to("cuda", non_blocking=True)
                y = y.to("cuda", non_blocking=True)
                emb, proj = net(vs)
                inv_loss = (proj.mean(0) - proj).square().mean()
                sigreg_loss = sigreg(proj)
                lejepa_loss = sigreg_loss * cfg.lamb + inv_loss * (1 - cfg.lamb)
                y_rep, yhat = y.repeat_interleave(cfg.V), probe(emb.detach())
                probe_loss = F.cross_entropy(yhat, y_rep)
                loss = lejepa_loss + probe_loss
                cov_loss_val = 0.0
                if cfg.mu_cov > 0:
                    cov_loss_val = cov_reg(proj.flatten(0, 1))
                    loss = loss + cfg.mu_cov * cov_loss_val

            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)  # unscale before reading grad norms
            grad_norm_backbone = nn.utils.clip_grad_norm_(backbone_params, float("inf")).item()
            grad_norm_proj = nn.utils.clip_grad_norm_(proj_params, float("inf")).item()
            scaler.step(opt)
            scaler.update()
            scheduler.step()
            samples_seen += vs.size(0) * cfg.V

            # collapse diagnostics — computed in fp32 on detached projections
            with torch.no_grad():
                proj_f = proj.detach().float().flatten(0, 1)  # [V*N, proj_dim]
                proj_std = proj_f.std(dim=0)                  # std per projection dim
                emb_norm = emb.detach().float().norm(dim=-1).mean().item()
                # RankMe: effective rank of projection batch (collapse → rank drops)
                z = proj_f - proj_f.mean(0)
                _, S, _ = torch.linalg.svd(z, full_matrices=False)
                p = S / (S.sum() + 1e-8)
                rankme = torch.exp(-(p * torch.log(p + 1e-8)).sum()).item()

            log_dict = {
                "train/probe": probe_loss.item(),
                "train/lejepa": lejepa_loss.item(),
                "train/sigreg": sigreg_loss.item(),
                "train/inv": inv_loss.item(),
                "train/lr": scheduler.get_last_lr()[0],
                "grad/backbone": grad_norm_backbone,
                "grad/proj": grad_norm_proj,
                "embed/proj_std_min": proj_std.min().item(),
                "embed/proj_std_mean": proj_std.mean().item(),
                "embed/emb_norm": emb_norm,
                "embed/rankme": rankme,
            }
            if cfg.mu_cov > 0:
                log_dict["train/cov_reg"] = cov_loss_val.item() if isinstance(cov_loss_val, torch.Tensor) else cov_loss_val
            wandb.log(log_dict)
        epoch_time = time.perf_counter() - t0
        throughput = samples_seen / epoch_time

        # Evaluation
        net.eval(), probe.eval()
        correct = 0
        with torch.inference_mode():
            for vs, y in test:
                vs = vs.to("cuda", non_blocking=True)
                y = y.to("cuda", non_blocking=True)
                with autocast("cuda", dtype=torch.bfloat16):
                    correct += (probe(net(vs)[0]).argmax(1) == y).sum().item()
        acc = correct / len(test_ds)
        vram_peak = torch.cuda.max_memory_allocated() / 1e9
        log_dict = {
            "test/acc": acc,
            "test/epoch": epoch,
            "perf/throughput_samples_per_sec": throughput,
            "perf/vram_allocated_gb": torch.cuda.memory_allocated() / 1e9,
            "perf/vram_reserved_gb": torch.cuda.memory_reserved() / 1e9,
            "perf/vram_peak_gb": vram_peak,
        }

        if (epoch + 1) % cfg.eval_every == 0:
            print(f"Running disentanglement eval (epoch {epoch+1}) …")
            dis_metrics = de.run_eval(
                net, train, test,
                device="cuda", n_dsprites=cfg.n_dsprites,
            )
            log_dict.update(dis_metrics)

        wandb.log(log_dict)
        print(f"Epoch {epoch+1}/{cfg.epochs} - Test Accuracy: {acc:.4f}  "
              f"Throughput: {throughput:.0f} samples/s  "
              f"VRAM peak: {vram_peak:.2f} GB  reserved: {torch.cuda.memory_reserved()/1e9:.2f} GB")

        # ── Checkpoint saving ─────────────────────────────────────────────────
        # Track best every epoch; save rolling checkpoint every save_every epochs
        is_best = acc > best_acc
        if is_best:
            best_acc = acc

        if (epoch + 1) % cfg.save_every == 0 or (epoch + 1) == cfg.epochs:
            ckpt = {
                "epoch":        epoch,
                "net":          net.state_dict(),
                "probe":        probe.state_dict(),
                "opt":          opt.state_dict(),
                "scheduler":    scheduler.state_dict(),
                "scaler":       scaler.state_dict(),
                "best_acc":     best_acc,
                "wandb_run_id": wandb.run.id,
                "cfg":          vars(cfg),
            }
            tmp = ckpt_path + ".tmp"
            torch.save(ckpt, tmp)
            os.replace(tmp, ckpt_path)
            print(f"  Checkpoint saved (epoch {epoch+1})")

        if is_best:
            ckpt = {
                "epoch":        epoch,
                "net":          net.state_dict(),
                "probe":        probe.state_dict(),
                "opt":          opt.state_dict(),
                "scheduler":    scheduler.state_dict(),
                "scaler":       scaler.state_dict(),
                "best_acc":     best_acc,
                "wandb_run_id": wandb.run.id,
                "cfg":          vars(cfg),
            }
            tmp = best_path + ".tmp"
            torch.save(ckpt, tmp)
            os.replace(tmp, best_path)
            print(f"  Best checkpoint updated: {best_acc:.4f}")

    wandb.finish()


if __name__ == "__main__":
    main()

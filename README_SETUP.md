# LeJEPA Minimal Training - Complete Setup Summary

## ✅ What's Been Created

I've created a complete LeJEPA minimal training setup in your repository with the following:

### 1. **Training Scripts**
   - **minimal_train.py** - Full training implementation (extracted from MINIMAL.md)
   - Clean, minimal ~130 lines of code
   - Includes SIGReg loss, ViT encoder, Imagenette dataset
   - Weights & Biases (wandb) logging enabled

### 2. **Batch Scripts (Run from Command Prompt)**
   - **install_only.bat** - Just install dependencies
   - **install_and_run.bat** - Install + run 10-epoch quick test
   - **full_training.bat** - Run full 800-epoch training (~2 hours)

### 3. **Documentation**
   - **SETUP_GUIDE.md** - Complete setup and configuration reference
   - **This file** - Quick overview

## 🚀 How to Get Started

### Option 1: Quick Start (Recommended First Step)
```cmd
cd C:\Users\leric\Downloads\lejepa.worktrees\agents-minimal-lejepa-training-local
install_and_run.bat
```

**What happens:**
1. Installs all dependencies (torch, timm, wandb, hydra, datasets, etc.)
2. Verifies CUDA is available
3. Runs 10 epochs with batch_size=64 (quick validation)
4. Expected time: ~10 minutes

### Option 2: Manual Full Training
```cmd
cd C:\Users\leric\Downloads\lejepa.worktrees\agents-minimal-lejepa-training-local
pip install torch torchvision timm wandb hydra-core datasets huggingface-hub
python minimal_train.py +lamb=0.02 +V=4 +proj_dim=16 +lr=2e-3 +bs=256 +epochs=800
```

**What happens:**
1. Installs dependencies
2. Runs full 800-epoch training
3. Expected time: ~2 hours
4. Expected final accuracy: ~90%+

### Option 3: Install First, Then Run Later
```cmd
install_only.bat
```

Then later:
```cmd
python minimal_train.py +lamb=0.02 +V=4 +proj_dim=16 +lr=2e-3 +bs=256 +epochs=800
```

## 📊 What Gets Trained

**Model:** Vision Transformer Small (ViT-S/8)
- 22.1M parameters
- 128x128 image resolution
- 4 views per sample

**Dataset:** Imagenette (10-class subset of ImageNet)
- 9,469 training images
- 3,925 validation images
- Automatically downloaded from HuggingFace

**Loss:** LeJEPA with SIGReg
- Single hyperparameter (λ=0.02)
- No teacher-student networks
- No stop-gradients
- Theory-backed objective

**Monitoring:** Weights & Biases (wandb)
- Real-time loss curves
- Test accuracy tracking
- View at: https://wandb.ai/your-username/LeJEPA

## 📋 Training Configurations

### Quick Test
```
Batch Size: 64
Epochs: 10
Time: ~5-10 min
Purpose: Validate setup
```

### Full Training (Recommended)
```
Batch Size: 256
Epochs: 800
Time: ~2 hours (single GPU)
Purpose: SOTA performance (~90% accuracy)
```

### Custom Configuration
```cmd
python minimal_train.py +lamb=0.01 +V=8 +proj_dim=32 +lr=1e-3 +bs=128 +epochs=400
```

## 🔧 Key Files Created

```
lejepa.worktrees/agents-minimal-lejepa-training-local/
├── minimal_train.py              [NEW] Main training script
├── install_only.bat              [NEW] Install dependencies
├── install_and_run.bat           [NEW] Install + quick test
├── full_training.bat             [NEW] Full 800-epoch training
├── SETUP_GUIDE.md                [NEW] Detailed setup guide
├── README_SETUP.md               [NEW] This file
├── MINIMAL.md                    [existing] Original minimal example
└── README.md                     [existing] Main project documentation
```

## ⚙️ Requirements Checklist

- [ ] Python 3.8+ (`python --version`)
- [ ] NVIDIA GPU with CUDA support (`nvidia-smi`)
- [ ] ~6GB VRAM for batch_size=256
- [ ] ~5GB disk space for dataset
- [ ] ~2 hours for full training (or 10 min for quick test)
- [ ] Weights & Biases account (free tier available at https://wandb.ai)

## 🎯 Next Steps

1. **Run quick test first:**
   ```cmd
   install_and_run.bat
   ```
   This validates your setup works in ~10 minutes.

2. **Monitor training:**
   - Open https://wandb.ai/your-username/LeJEPA
   - Watch loss curves and accuracy in real-time

3. **Run full training when ready:**
   ```cmd
   full_training.bat
   ```
   Or manually:
   ```cmd
   python minimal_train.py +lamb=0.02 +V=4 +proj_dim=16 +lr=2e-3 +bs=256 +epochs=800
   ```

4. **Experiment:**
   - Modify hyperparameters (see SETUP_GUIDE.md)
   - Try different architectures
   - Integrate into your research

## 📚 Additional Resources

- **Original Paper:** https://arxiv.org/abs/2511.08544
- **Full Documentation:** See MINIMAL.md and README.md in this directory
- **Dataset Source:** ImageNette from fastai/HuggingFace
- **Model Zoo:** Models from timm (pytorch-image-models)

## 🆘 Troubleshooting

**CUDA not available?**
- Verify GPU driver: `nvidia-smi`
- Check PyTorch CUDA support: `python -c "import torch; print(torch.cuda.is_available())"`

**Memory errors?**
- Reduce batch size: `+bs=128`
- Reduce views: `+V=2`

**Dataset download fails?**
- Check internet connection
- Clear cache: `rmdir /s %userprofile%\.cache\huggingface\datasets`

**Wandb login issues?**
- Run: `wandb login`
- Get API key: https://wandb.ai/authorize

## 📝 Notes

- First dataset download (~5GB) will take time on first run
- Subsequent runs use cached dataset (~2GB in memory)
- Training uses bfloat16 mixed precision for efficiency
- Random seed is fixed for reproducibility

---

**You're all set!** Start with `install_and_run.bat` and follow the prompts. Let me know if you hit any issues!

# LeJEPA Minimal Training Setup

This directory contains everything needed to run minimal LeJEPA training locally.

## Quick Start

### Option 1: Automated Setup & Quick Test (Recommended for first-time)
```cmd
install_and_run.bat
```
This will:
- Install all dependencies
- Verify CUDA availability
- Run 10 epochs with minimal batch size for validation

**Expected time:** 10-15 minutes

### Option 2: Manual Steps

1. **Install dependencies:**
```cmd
pip install torch torchvision timm wandb hydra-core datasets huggingface-hub
```

2. **Verify installation:**
```cmd
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"
```

3. **Run quick test (10 epochs):**
```cmd
python minimal_train.py +lamb=0.02 +V=4 +proj_dim=16 +lr=2e-3 +bs=64 +epochs=10
```

4. **Run full training (800 epochs, ~2 hours):**
```cmd
python minimal_train.py +lamb=0.02 +V=4 +proj_dim=16 +lr=2e-3 +bs=256 +epochs=800
```

### Option 3: Full Training via Batch Script
```cmd
full_training.bat
```

## Configuration Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `lamb` | 0.02 | Trade-off between SIGReg loss and invariance loss |
| `V` | 4 | Number of views per image |
| `proj_dim` | 16 | Projection dimension |
| `lr` | 2e-3 | Learning rate |
| `bs` | 256 | Batch size (64 for quick test) |
| `epochs` | 800 | Number of epochs (10 for quick test) |

## Files

- **minimal_train.py** - Main training script (extracted from MINIMAL.md)
- **install_and_run.bat** - Auto setup + quick 10-epoch test
- **full_training.bat** - Full 800-epoch training
- **MINIMAL.md** - Original minimal example documentation

## Monitoring Training

With `wandb` enabled, view your training progress at:
- **Project URL:** https://wandb.ai/your-username/LeJEPA

You'll see:
- Real-time loss curves (SIGReg, invariance, probe loss)
- Test accuracy per epoch
- Training stability metrics

## Requirements

- **Python:** ≥ 3.8
- **GPU:** NVIDIA CUDA-capable GPU (recommended for speed)
- **VRAM:** ≥ 6GB for batch_size=256
- **Disk:** ~5GB for dataset downloads
- **Time:** 10-15 min (quick test) or ~2 hours (full training)

## Troubleshooting

### CUDA not available
```cmd
python -c "import torch; print(torch.cuda.is_available())"
```
If this returns `False`, ensure:
- NVIDIA GPU driver is installed
- CUDA toolkit is installed
- PyTorch was installed for your CUDA version

### Memory errors during training
Reduce batch size:
```cmd
python minimal_train.py +bs=128 +epochs=800
```

### Dataset download fails
The HuggingFace dataset is cached. If download fails:
1. Check internet connection
2. Delete cache: `~/.cache/huggingface/datasets/`
3. Retry

### Wandb login issues
First time using wandb:
```cmd
wandb login
```
Then paste your API key when prompted (get from https://wandb.ai/authorize)

## Expected Performance

**Quick Test (10 epochs, bs=64):**
- Time: ~5-10 minutes
- Final test accuracy: ~30-40% (not converged)
- Purpose: Verify setup works

**Full Training (800 epochs, bs=256):**
- Time: ~2 hours on single GPU
- Final test accuracy: ~90%+ (SOTA performance)
- Purpose: Production-ready model

## Next Steps

After verifying the setup works:
1. Experiment with hyperparameters
2. Try different architectures (modify `vit_small_patch8_224` in ViTEncoder)
3. Use on your own datasets
4. Integrate into your research

For more details, see MINIMAL.md and README.md

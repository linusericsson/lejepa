@echo off
setlocal enabledelayedexpansion

cd /d "C:\Users\leric\Downloads\lejepa.worktrees\agents-minimal-lejepa-training-local"

echo ========================================
echo Starting FULL LeJEPA training run...
echo ========================================
echo Configuration:
echo   - Epochs: 800 (expect ~2 hours on single GPU)
echo   - Batch Size: 256
echo   - Views: 4
echo   - Lambda: 0.02
echo   - Learning Rate: 2e-3
echo.
echo Monitoring available at: https://wandb.ai
echo.

python minimal_train.py --lamb=0.02 --V=4 --proj_dim=16 --lr=2e-3 --bs=64 --epochs=800

echo.
echo ========================================
echo Training complete!
echo ========================================
pause

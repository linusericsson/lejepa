@echo off
setlocal enabledelayedexpansion

cd /d "C:\Users\leric\Downloads\lejepa.worktrees\agents-minimal-lejepa-training-local"

echo ========================================
echo Installing LeJEPA dependencies...
echo ========================================
python -m pip install --upgrade torch torchvision timm wandb hydra-core datasets huggingface-hub

if errorlevel 1 (
    echo Failed to install dependencies
    pause
    exit /b 1
)

echo.
echo ========================================
echo Verifying installation...
echo ========================================
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"

if errorlevel 1 (
    echo Failed to verify installation
    pause
    exit /b 1
)

echo.
echo ========================================
echo Starting minimal LeJEPA training run...
echo ========================================
echo This will run for 10 epochs with minimal settings for quick validation
echo.
python minimal_train.py --lamb=0.02 --V=4 --proj_dim=16 --lr=2e-3 --bs=64 --epochs=10

echo.
echo ========================================
echo Training complete!
echo ========================================
pause

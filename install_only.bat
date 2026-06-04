@echo off
setlocal enabledelayedexpansion

cd /d "C:\Users\leric\Downloads\lejepa.worktrees\agents-minimal-lejepa-training-local"

echo ========================================
echo Installing LeJEPA dependencies...
echo ========================================
echo.

python -m pip install --upgrade torch torchvision timm wandb hydra-core datasets huggingface-hub

if errorlevel 1 (
    echo.
    echo [ERROR] Failed to install dependencies
    echo Please check your Python and pip installation
    pause
    exit /b 1
)

echo.
echo ========================================
echo Installation successful!
echo ========================================
echo.
echo Verifying installation...
python -c "import torch; import timm; import wandb; import hydra; import datasets; print('[OK] All packages imported successfully'); print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"

if errorlevel 1 (
    echo.
    echo [WARNING] Some packages may not have imported correctly
    pause
    exit /b 1
)

echo.
echo ========================================
echo Ready to run training!
echo ========================================
echo.
echo Quick test (10 epochs):
echo   python minimal_train.py +lamb=0.02 +V=4 +proj_dim=16 +lr=2e-3 +bs=64 +epochs=10
echo.
echo Full training (800 epochs):
echo   python minimal_train.py +lamb=0.02 +V=4 +proj_dim=16 +lr=2e-3 +bs=256 +epochs=800
echo.
echo Or use batch scripts:
echo   install_and_run.bat       (installs + runs quick test)
echo   full_training.bat          (runs full 800 epoch training)
echo.
pause

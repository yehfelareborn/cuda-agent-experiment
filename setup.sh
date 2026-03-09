#!/bin/bash
# 環境安裝腳本
set -e

echo "=== 安裝 PyTorch (CUDA 12.4 compatible) ==="
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu124

echo "=== 安裝其他依賴 ==="
pip3 install anthropic ninja packaging

echo "=== 驗證安裝 ==="
python3 -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
"

echo "=== 安裝完成 ==="

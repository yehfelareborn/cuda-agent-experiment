"""
KernelBench 風格的基準測試目標
依照論文的 Level 1/2/3 分類，定義本地實驗的測試目標
"""

import torch

# ============================================================
# Level 1：元素級運算（Element-wise ops）
# ============================================================

def target_relu(x: torch.Tensor) -> torch.Tensor:
    """ReLU 激活函數"""
    return torch.relu(x)

def target_sigmoid(x: torch.Tensor) -> torch.Tensor:
    """Sigmoid 激活函數"""
    return torch.sigmoid(x)

def target_gelu(x: torch.Tensor) -> torch.Tensor:
    """GELU 激活函數"""
    return torch.nn.functional.gelu(x)

def target_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """元素級加法"""
    return x + y

# ============================================================
# Level 2：歸約運算（Reduction ops）
# ============================================================

def target_layer_norm(x: torch.Tensor) -> torch.Tensor:
    """LayerNorm（最後一維）"""
    normalized_shape = (x.shape[-1],)
    return torch.nn.functional.layer_norm(x, normalized_shape)

def target_softmax(x: torch.Tensor) -> torch.Tensor:
    """Softmax（最後一維）"""
    return torch.softmax(x, dim=-1)

def target_mean_reduction(x: torch.Tensor) -> torch.Tensor:
    """沿最後一維求均值"""
    return x.mean(dim=-1)

# ============================================================
# Level 3：矩陣運算（Matrix ops）
# ============================================================

def target_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """矩陣乘法"""
    return torch.matmul(a, b)

def target_fused_linear_relu(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Linear + ReLU 融合（模擬 fused kernel）"""
    return torch.relu(torch.nn.functional.linear(x, w, b))

# ============================================================
# 測試配置
# ============================================================

BENCHMARK_CONFIGS = {
    "level1": [
        {
            "name": "relu",
            "fn": target_relu,
            "inputs": lambda: [torch.randn(4096, 4096, device="cuda")],
            "description": "ReLU on 4096x4096 float32 tensor",
        },
        {
            "name": "gelu",
            "fn": target_gelu,
            "inputs": lambda: [torch.randn(4096, 4096, device="cuda")],
            "description": "GELU on 4096x4096 float32 tensor",
        },
        {
            "name": "add",
            "fn": target_add,
            "inputs": lambda: [
                torch.randn(4096, 4096, device="cuda"),
                torch.randn(4096, 4096, device="cuda"),
            ],
            "description": "Element-wise add on 4096x4096 tensors",
        },
    ],
    "level2": [
        {
            "name": "layer_norm",
            "fn": target_layer_norm,
            "inputs": lambda: [torch.randn(512, 512, 512, device="cuda")],
            "description": "LayerNorm on 512x512x512 tensor",
        },
        {
            "name": "softmax",
            "fn": target_softmax,
            "inputs": lambda: [torch.randn(1024, 1024, device="cuda")],
            "description": "Softmax on 1024x1024 tensor",
        },
    ],
    "level3": [
        {
            "name": "matmul_4096",
            "fn": target_matmul,
            "inputs": lambda: [
                torch.randn(4096, 4096, device="cuda"),
                torch.randn(4096, 4096, device="cuda"),
            ],
            "description": "MatMul 4096x4096",
        },
        {
            "name": "matmul",
            "fn": target_matmul,
            "inputs": lambda: [
                torch.randn(4096, 4096, device="cuda"),
                torch.randn(4096, 4096, device="cuda"),
            ],
            "description": "MatMul 4096x4096 (Level 3)",
        },
        {
            "name": "fused_linear_relu",
            "fn": target_fused_linear_relu,
            "inputs": lambda: [
                torch.randn(256, 1024, device="cuda"),
                torch.randn(1024, 1024, device="cuda"),
                torch.randn(1024, device="cuda"),
            ],
            "description": "Fused Linear+ReLU: [256,1024] x [1024,1024]",
        },
    ],
}

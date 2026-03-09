# CUDA Agent 本地實驗

> 複現論文《CUDA Agent: Large-Scale Agentic RL for High-Performance CUDA Kernel Generation》核心思路

## 環境需求

- NVIDIA GPU（RTX 3070 Laptop 已確認）
- CUDA 12.x
- Python 3.10+
- Anthropic API Key

## 安裝

```bash
bash setup.sh
```

## 使用流程

### Step 1：環境測試（不需要 API Key）

```bash
python3 quick_test.py
```

確認：PyTorch + CUDA 正常、基線效能測量、inline extension 編譯測試

### Step 2：執行 CUDA Agent 實驗

```bash
export ANTHROPIC_API_KEY="your-key-here"

# ReLU kernel（Level 1，最容易）
python3 cuda_agent.py --task relu --max-iter 3

# GELU kernel（Level 1）
python3 cuda_agent.py --task gelu --max-iter 3

# LayerNorm kernel（Level 2，有 reduction）
python3 cuda_agent.py --task layer_norm --max-iter 5
```

## 實驗結果

結果儲存在：
- `logs/`：每次迭代的程式碼與評估結果（.jsonl）
- `results/`：完整實驗摘要（.json）
- `kernels/`：最佳 CUDA Kernel 程式碼（.cu）

## 架構說明

```
benchmark_targets.py   # 測試目標（Level 1/2/3 運算）
kernel_evaluator.py    # 編譯、驗證、效能測量
cuda_agent.py          # 主程式（LLM 生成 + 迭代迴圈）
quick_test.py          # 環境驗證腳本
```

## 論文 vs 本地實驗對比

| 項目 | 論文 | 本地實驗 |
|------|------|----------|
| 訓練方式 | 大規模 RL（PPO） | 推理時迭代（inference-time refinement） |
| 模型 | 訓練後的專用模型 | Claude Sonnet（商業 API） |
| 硬體 | H100 | RTX 3070 Laptop |
| 規模 | 全 KernelBench 測試集 | 精選 6 個代表性任務 |
| 目標 | 訓練出專家模型 | 驗證迭代反饋機制的效果 |

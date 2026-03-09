"""
CUDA Agent 主程式（本地精簡版）
複現論文核心思路：LLM 生成 CUDA Kernel → 編譯執行 → 反饋迭代
"""

import os
import json
import time
import argparse
from pathlib import Path
from datetime import datetime
import anthropic

# ============================================================
# System Prompt（論文技巧：技能增強的開發環境描述）
# ============================================================

SYSTEM_PROMPT = """你是一個專業的 CUDA Kernel 工程師，精通 GPU 平行計算和效能最佳化。

你的任務是：為給定的 PyTorch 運算，撰寫一個高效的 CUDA Kernel，使其執行速度超越 PyTorch 原生實作。

## 輸出格式規範

輸出一個單一 .cu 檔案，包含：
1. CUDA kernel 實作
2. 一個名為 `forward` 的 C++ wrapper 函數

**不要加** `PYBIND11_MODULE`（由系統自動處理）。

```cuda
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

// === CUDA Kernel ===
__global__ void my_kernel(...) { ... }

// === C++ Wrapper（必須命名為 forward）===
torch::Tensor forward(torch::Tensor x) {
    // launch my_kernel<<<grid, block>>>(...);
    return output;
}
// 結束，不要加 PYBIND11_MODULE
```

## 最佳化技巧

1. **記憶體存取**：使用 shared memory 減少全域記憶體存取，確保合併存取（coalesced access）
2. **執行緒配置**：根據問題大小選擇合適的 block/grid 大小（通常 block size 為 256 或 512）
3. **向量化載入**：使用 float4 等向量型別提升記憶體頻寬利用率
4. **數學最佳化**：使用 __expf, __logf 等快速數學函數（--use_fast_math）
5. **迴圈展開**：使用 #pragma unroll 展開內層迴圈

## 重要注意事項

- 輸出必須只包含程式碼，不要有多餘的解釋（解釋放在程式碼注釋中）
- pybind11 導出的函數名必須是 "forward"
- 所有 tensor 必須在 CUDA 裝置上
- 確保正確處理邊界條件
"""

# ============================================================
# 各任務的提示模板
# ============================================================

TASK_PROMPTS = {
    "relu": """
## 任務：實作高效的 ReLU CUDA Kernel

PyTorch 參考實作：
```python
def relu(x: torch.Tensor) -> torch.Tensor:
    return torch.relu(x)
```

輸入規格：
- x：形狀 [4096, 4096]，float32，CUDA tensor

要求：
- 導出函數名：`forward(x: torch.Tensor) -> torch.Tensor`
- 輸出形狀與輸入相同
- 最佳化目標：最大化記憶體頻寬利用率（使用 float4 向量化）
""",

    "gelu": """
## 任務：實作高效的 GELU CUDA Kernel

GELU(x) = x * 0.5 * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))

PyTorch 參考實作：
```python
def gelu(x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.gelu(x)
```

輸入規格：
- x：形狀 [4096, 4096]，float32，CUDA tensor

要求：
- 導出函數名：`forward(x: torch.Tensor) -> torch.Tensor`
- 使用快速數學函數（__tanhf, __expf 等）
""",

    "layer_norm": """
## 任務：實作高效的 LayerNorm CUDA Kernel

PyTorch 參考實作：
```python
def layer_norm(x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.layer_norm(x, (x.shape[-1],))
```

輸入規格：
- x：形狀 [512, 512, 512]，float32，CUDA tensor
- 對最後一維做 normalize，eps=1e-5，無 weight/bias

要求：
- 導出函數名：`forward(x: torch.Tensor) -> torch.Tensor`
- 使用 shared memory 做 reduction
- 每個 block 處理一行（last dim）
""",

    "matmul": """
## 任務：實作高效的矩陣乘法 CUDA Kernel（Level 3）

PyTorch 參考實作：
```python
def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.matmul(a, b)
```

輸入規格：
- a：形狀 [4096, 4096]，float32，CUDA tensor
- b：形狀 [4096, 4096]，float32，CUDA tensor
- 輸出：[4096, 4096]

要求：
- 導出函數名：`forward(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor`
- 使用 shared memory tiling（tile size 建議 32×32 或 16×16）
- 盡量使用 Tensor Core（WMMA API，需要 half precision 中間計算）
- 使用 float4 向量化載入提升記憶體頻寬
- 考慮 double buffering（async copy + prefetch）隱藏記憶體延遲

關鍵最佳化技術（從簡單到複雜）：
1. Shared memory tiling：每個 block 載入 tile_A 和 tile_B 到 shared memory
2. Register blocking：每個 thread 累積多個輸出元素，增加 arithmetic intensity
3. Vectorized load：使用 float4 讀取，減少記憶體事務數
4. Tensor Core WMMA：以 16×16×16 為單位做 half-precision 矩陣乘法
5. Double buffering：overlap 計算與記憶體存取

注意：競爭對手是 PyTorch 底層的 cuBLAS，非常強。目標是在 RTX 3070 (sm_86) 上盡量接近。
""",
}


class CudaAgent:
    def __init__(self, api_key: str, max_iterations: int = 5, log_dir: str = "logs"):
        self.client = anthropic.Anthropic(api_key=api_key)
        self.max_iterations = max_iterations
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)

    def generate_kernel(
        self,
        task_name: str,
        task_prompt: str,
        conversation_history: list,
        feedback: str = "",
    ) -> str:
        """呼叫 Claude API 生成或改進 CUDA Kernel"""

        if not conversation_history:
            # 第一次生成
            conversation_history.append({
                "role": "user",
                "content": task_prompt,
            })
        else:
            # 後續迭代：加入反饋
            conversation_history.append({
                "role": "user",
                "content": f"## 上一版本的評估結果\n\n{feedback}\n\n請根據反饋改進你的 CUDA Kernel：",
            })

        response = self.client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=4096,
            system=SYSTEM_PROMPT,
            messages=conversation_history,
        )

        assistant_msg = response.content[0].text
        conversation_history.append({
            "role": "assistant",
            "content": assistant_msg,
        })

        return assistant_msg

    def extract_cuda_code(self, llm_response: str) -> str:
        """從 LLM 回應中提取 CUDA 程式碼"""
        # 嘗試從 markdown code block 提取
        import re
        patterns = [
            r"```cuda\n(.*?)```",
            r"```cpp\n(.*?)```",
            r"```c\+\+\n(.*?)```",
            r"```\n(.*?)```",
        ]
        for pattern in patterns:
            match = re.search(pattern, llm_response, re.DOTALL)
            if match:
                return match.group(1).strip()
        # 如果沒有 code block，直接回傳整個回應
        return llm_response.strip()

    def run_experiment(self, task_name: str) -> dict:
        """
        執行單一任務的完整實驗迴圈
        返回：實驗結果摘要
        """
        import torch
        from kernel_evaluator import (
            compile_cuda_kernel,
            time_pytorch_baseline,
            verify_correctness,
            benchmark_kernel,
            EvaluationResult,
        )
        from benchmark_targets import BENCHMARK_CONFIGS

        print(f"\n{'='*60}")
        print(f"任務：{task_name}")
        print(f"{'='*60}")

        # 找到對應的 benchmark config
        task_config = None
        for level_configs in BENCHMARK_CONFIGS.values():
            for cfg in level_configs:
                if cfg["name"] == task_name:
                    task_config = cfg
                    break

        if task_config is None:
            raise ValueError(f"找不到任務：{task_name}")

        task_prompt = TASK_PROMPTS.get(task_name, "")
        if not task_prompt:
            raise ValueError(f"找不到任務提示：{task_name}")

        # matmul 需要雙輸入的 forward declaration
        is_matmul = (task_name == "matmul")
        cpp_decl = ""
        if is_matmul:
            cpp_decl = """
#include <torch/extension.h>
torch::Tensor forward(torch::Tensor a, torch::Tensor b);
"""

        conversation_history = []
        results = []
        best_speedup = 0.0
        best_code = ""

        # 測量 PyTorch 基線
        print("測量 PyTorch 基線...")
        inputs = task_config["inputs"]()
        baseline_ms = time_pytorch_baseline(task_config["fn"], inputs)
        print(f"基線執行時間：{baseline_ms:.3f} ms")

        # 迭代迴圈
        for iteration in range(1, self.max_iterations + 1):
            print(f"\n--- 迭代 {iteration}/{self.max_iterations} ---")

            feedback = results[-1].to_feedback() if results else ""

            # 生成 kernel
            print("呼叫 Claude 生成 CUDA Kernel...")
            llm_response = self.generate_kernel(
                task_name, task_prompt, conversation_history, feedback
            )

            cuda_code = self.extract_cuda_code(llm_response)

            # 儲存生成的程式碼
            code_path = self.log_dir / f"{task_name}_iter{iteration}.cu"
            code_path.write_text(cuda_code)
            print(f"程式碼已儲存：{code_path}")

            # 編譯
            print("編譯中...")
            compiled, msg, module = compile_cuda_kernel(cuda_code, "forward", cpp_decl)

            if not compiled:
                print(f"編譯失敗：{msg[:200]}...")
                result = EvaluationResult(
                    kernel_name=task_name,
                    iteration=iteration,
                    compiled=False,
                    compile_error=msg,
                )
            else:
                print("編譯成功，驗證正確性...")
                inputs = task_config["inputs"]()
                correct, correctness_msg = verify_correctness(
                    module.forward,
                    task_config["fn"],
                    inputs,
                )

                if not correct:
                    print(f"正確性失敗：{correctness_msg}")
                    result = EvaluationResult(
                        kernel_name=task_name,
                        iteration=iteration,
                        compiled=True,
                        correct=False,
                        correctness_msg=correctness_msg,
                        baseline_ms=baseline_ms,
                    )
                else:
                    print("正確性通過，測量效能...")
                    custom_ms = benchmark_kernel(module.forward, inputs)
                    speedup = baseline_ms / custom_ms

                    result = EvaluationResult(
                        kernel_name=task_name,
                        iteration=iteration,
                        compiled=True,
                        correct=True,
                        correctness_msg=correctness_msg,
                        baseline_ms=baseline_ms,
                        custom_ms=custom_ms,
                    )

                    print(f"自定義 Kernel：{custom_ms:.3f} ms（加速比：{speedup:.2f}x）")

                    if speedup > best_speedup:
                        best_speedup = speedup
                        best_code = cuda_code

            results.append(result)

            # 儲存當前迭代結果
            result_path = self.log_dir / f"{task_name}_results.jsonl"
            with open(result_path, "a") as f:
                f.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")

            # 如果已經很快了，可以早停
            if result.speedup > 3.0:
                print(f"達到 {result.speedup:.2f}x 加速，提前結束！")
                break

        # 儲存最佳程式碼
        if best_code:
            best_path = Path("kernels") / f"{task_name}_best.cu"
            best_path.write_text(best_code)
            print(f"\n最佳 Kernel 儲存至：{best_path}")

        # 輸出摘要
        summary = {
            "task": task_name,
            "baseline_ms": baseline_ms,
            "iterations": len(results),
            "best_speedup": best_speedup,
            "results": [r.to_dict() for r in results],
        }

        print(f"\n{'='*60}")
        print(f"實驗完成：{task_name}")
        print(f"基線：{baseline_ms:.3f} ms")
        print(f"最佳加速比：{best_speedup:.2f}x")
        print(f"{'='*60}")

        return summary


def main():
    parser = argparse.ArgumentParser(description="CUDA Agent 本地實驗")
    parser.add_argument("--task", default="relu", choices=list(TASK_PROMPTS.keys()),
                        help="要測試的 CUDA 任務")
    parser.add_argument("--max-iter", type=int, default=3,
                        help="最大迭代次數（預設 3）")
    parser.add_argument("--api-key", default=os.environ.get("ANTHROPIC_API_KEY", ""),
                        help="Anthropic API Key（或設定環境變數 ANTHROPIC_API_KEY）")
    args = parser.parse_args()

    if not args.api_key:
        print("錯誤：請提供 API Key（--api-key 或設定 ANTHROPIC_API_KEY 環境變數）")
        return

    agent = CudaAgent(
        api_key=args.api_key,
        max_iterations=args.max_iter,
    )

    summary = agent.run_experiment(args.task)

    # 儲存完整摘要
    summary_path = Path("results") / f"{args.task}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n完整結果已儲存：{summary_path}")


if __name__ == "__main__":
    main()

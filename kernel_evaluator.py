"""
Kernel 評估器
負責：編譯 CUDA Kernel、驗證正確性、測量執行時間
"""

import os
import time
import tempfile
import subprocess
import json
from pathlib import Path
from typing import Optional
import torch

WARMUP_RUNS = 10
BENCHMARK_RUNS = 100


def time_pytorch_baseline(fn, inputs: list, warmup=WARMUP_RUNS, runs=BENCHMARK_RUNS) -> float:
    """測量 PyTorch 原生實作的執行時間（毫秒）"""
    # Warmup
    for _ in range(warmup):
        _ = fn(*inputs)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(runs):
        _ = fn(*inputs)
    end.record()
    torch.cuda.synchronize()

    return start.elapsed_time(end) / runs


def compile_cuda_kernel(
    cuda_code: str,
    kernel_name: str,
    cpp_decl: str = "",
) -> tuple[bool, str, Optional[object]]:
    """
    編譯 CUDA Kernel（使用 torch.utils.cpp_extension）
    返回：(成功與否, 錯誤訊息或成功訊息, 已編譯的模組)
    cpp_decl：自訂 forward declaration（不提供則用單輸入預設值）
    """
    try:
        from torch.utils.cpp_extension import load_inline

        import hashlib
        code_hash = hashlib.md5(cuda_code.encode()).hexdigest()[:8]
        module_name = f"cuda_kernel_{kernel_name}_{code_hash}"

        if not cpp_decl:
            cpp_decl = f"""
#include <torch/extension.h>
torch::Tensor {kernel_name}(torch::Tensor x);
"""
        build_dir = Path("/home/yehfela/Cuda_paper/kernels") / module_name
        build_dir.mkdir(parents=True, exist_ok=True)

        module = load_inline(
            name=module_name,
            cpp_sources=[cpp_decl],
            cuda_sources=[cuda_code],
            functions=[kernel_name],
            verbose=False,
            extra_cflags=["-O2"],
            extra_cuda_cflags=["-O2", "--use_fast_math"],
            build_directory=str(build_dir),
        )
        return True, "編譯成功", module

    except Exception as e:
        return False, str(e), None


def extract_cpp_wrapper(cuda_code: str) -> str:
    """
    從 CUDA 程式碼中提取或生成 C++ pybind11 wrapper
    約定：CUDA 程式碼中的 // PYBIND_WRAPPER: 標記後面跟著 C++ wrapper
    """
    marker = "// PYBIND_WRAPPER:"
    if marker in cuda_code:
        idx = cuda_code.index(marker) + len(marker)
        return cuda_code[idx:].strip()
    return ""


def verify_correctness(
    custom_fn,
    reference_fn,
    inputs: list,
    rtol: float = 1e-3,
    atol: float = 1e-3,
) -> tuple[bool, str]:
    """驗證自定義 kernel 的輸出是否與參考實作一致"""
    with torch.no_grad():
        ref_out = reference_fn(*inputs)
        try:
            custom_out = custom_fn(*inputs)
        except Exception as e:
            return False, f"執行錯誤：{e}"

        try:
            torch.testing.assert_close(custom_out, ref_out, rtol=rtol, atol=atol)
            return True, "正確性驗證通過"
        except AssertionError as e:
            return False, f"數值誤差：{e}"


def benchmark_kernel(
    custom_fn,
    inputs: list,
    warmup=WARMUP_RUNS,
    runs=BENCHMARK_RUNS,
) -> float:
    """測量自定義 kernel 的執行時間（毫秒）"""
    for _ in range(warmup):
        _ = custom_fn(*inputs)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(runs):
        _ = custom_fn(*inputs)
    end.record()
    torch.cuda.synchronize()

    return start.elapsed_time(end) / runs


class EvaluationResult:
    def __init__(
        self,
        kernel_name: str,
        iteration: int,
        compiled: bool,
        compile_error: str = "",
        correct: bool = False,
        correctness_msg: str = "",
        baseline_ms: float = 0.0,
        custom_ms: float = 0.0,
    ):
        self.kernel_name = kernel_name
        self.iteration = iteration
        self.compiled = compiled
        self.compile_error = compile_error
        self.correct = correct
        self.correctness_msg = correctness_msg
        self.baseline_ms = baseline_ms
        self.custom_ms = custom_ms
        self.speedup = baseline_ms / custom_ms if custom_ms > 0 else 0.0

    def to_feedback(self) -> str:
        """生成給 LLM 的反饋字串"""
        if not self.compiled:
            return f"[編譯失敗]\n錯誤訊息：\n{self.compile_error}"
        if not self.correct:
            return f"[正確性失敗]\n{self.correctness_msg}"
        return (
            f"[成功]\n"
            f"正確性：通過\n"
            f"PyTorch 基線：{self.baseline_ms:.3f} ms\n"
            f"自定義 Kernel：{self.custom_ms:.3f} ms\n"
            f"加速比：{self.speedup:.2f}x\n"
            f"{'優於基線！繼續嘗試進一步最佳化。' if self.speedup > 1.0 else '慢於基線，需要改進。'}"
        )

    def to_dict(self) -> dict:
        return {
            "kernel_name": self.kernel_name,
            "iteration": self.iteration,
            "compiled": self.compiled,
            "compile_error": self.compile_error,
            "correct": self.correct,
            "correctness_msg": self.correctness_msg,
            "baseline_ms": self.baseline_ms,
            "custom_ms": self.custom_ms,
            "speedup": self.speedup,
        }

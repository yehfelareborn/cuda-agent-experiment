"""
快速測試腳本（不需要 API Key）
測試 CUDA 環境是否正常、基線效能測量
"""

import torch
import time

def check_environment():
    print("=" * 50)
    print("環境檢查")
    print("=" * 50)
    print(f"PyTorch 版本：{torch.__version__}")
    print(f"CUDA 可用：{torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU：{torch.cuda.get_device_name(0)}")
        total_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"顯示記憶體：{total_mem:.1f} GB")
        print(f"CUDA 版本：{torch.version.cuda}")
    print()


def run_baseline_benchmarks():
    """執行基線效能測試（無需 API Key）"""
    if not torch.cuda.is_available():
        print("錯誤：CUDA 不可用")
        return

    WARMUP = 10
    RUNS = 100

    def measure(fn, *args):
        for _ in range(WARMUP):
            fn(*args)
        torch.cuda.synchronize()

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(RUNS):
            fn(*args)
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / RUNS

    print("=" * 50)
    print("基線效能測量（PyTorch 原生）")
    print("=" * 50)

    benchmarks = [
        ("ReLU [4096,4096]",
         lambda: torch.relu(torch.randn(4096, 4096, device="cuda"))),
        ("GELU [4096,4096]",
         lambda: torch.nn.functional.gelu(torch.randn(4096, 4096, device="cuda"))),
        ("Add [4096,4096]",
         lambda: torch.randn(4096, 4096, device="cuda") + torch.randn(4096, 4096, device="cuda")),
        ("LayerNorm [512,512,512]",
         lambda: torch.nn.functional.layer_norm(
             torch.randn(512, 512, 512, device="cuda"), (512,))),
        ("Softmax [1024,1024]",
         lambda: torch.softmax(torch.randn(1024, 1024, device="cuda"), dim=-1)),
        ("MatMul [4096,4096]x[4096,4096]",
         lambda: torch.matmul(torch.randn(4096, 4096, device="cuda"),
                              torch.randn(4096, 4096, device="cuda"))),
    ]

    results = {}
    for name, fn in benchmarks:
        ms = measure(fn)
        print(f"  {name:<40} {ms:8.3f} ms")
        results[name] = ms

    print()
    print("基線測試完成！環境正常。")
    print("下一步：執行 cuda_agent.py 開始 LLM 生成迭代實驗")
    return results


def test_inline_extension():
    """測試 torch inline extension 能否正常編譯"""
    print("=" * 50)
    print("測試 torch.utils.cpp_extension.load_inline")
    print("=" * 50)

    try:
        from torch.utils.cpp_extension import load_inline

        # 正確做法：
        # - cpp_sources：只放 forward declaration（讓 load_inline 自動生成的 pybind 能找到函數）
        # - cuda_sources：kernel 實作 + C++ wrapper（不含 PYBIND11_MODULE，由 load_inline 處理）
        cuda_source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void double_kernel(const float* __restrict__ input,
                               float* __restrict__ output,
                               int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = input[idx] * 2.0f;
    }
}

torch::Tensor forward(torch::Tensor x) {
    auto output = torch::empty_like(x);
    int n = x.numel();
    int block = 256;
    int grid = (n + block - 1) / block;
    double_kernel<<<grid, block>>>(
        x.data_ptr<float>(), output.data_ptr<float>(), n);
    return output;
}
"""
        # forward declaration 供 main.cpp 使用
        cpp_decl = """
#include <torch/extension.h>
torch::Tensor forward(torch::Tensor x);
"""
        import shutil, os
        build_dir = "/home/yehfela/Cuda_paper/kernels/test_double"
        shutil.rmtree(build_dir, ignore_errors=True)
        os.makedirs(build_dir, exist_ok=True)

        module = load_inline(
            name="test_double_kernel",
            cpp_sources=[cpp_decl],
            cuda_sources=[cuda_source],
            functions=["forward"],
            verbose=True,
            build_directory=build_dir,
        )

        # 測試
        x = torch.tensor([1.0, 2.0, 3.0], device="cuda")
        out = module.forward(x)
        expected = x * 2.0
        assert torch.allclose(out, expected), f"結果不正確：{out}"
        print(f"測試通過！輸入：{x.tolist()} → 輸出：{out.tolist()}")

    except Exception as e:
        print(f"測試失敗：{e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    check_environment()
    run_baseline_benchmarks()
    test_inline_extension()

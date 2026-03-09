# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Purpose

Local implementation of the paper "CUDA Agent: Large-Scale Agentic RL for High-Performance CUDA Kernel Generation". Uses Claude API to iteratively generate, compile, test, and refine CUDA kernels via inference-time feedback loops rather than full RL training.

**Hardware:** NVIDIA RTX 3070 Laptop (8GB VRAM), CUDA 12.4, PyTorch 2.6.0+cu124, Python 3.10.12

## Commands

### Setup
```bash
bash setup.sh              # Install PyTorch (CUDA 12.4), anthropic, ninja, packaging
python3 quick_test.py      # Verify environment + baseline benchmarks (no API key needed)
```

### Run Experiments
```bash
export ANTHROPIC_API_KEY="sk-..."

python3 cuda_agent.py --task relu --max-iter 3
python3 cuda_agent.py --task gelu --max-iter 3
python3 cuda_agent.py --task layer_norm --max-iter 5
python3 cuda_agent.py --task matmul --max-iter 5
```

`--task` options: `relu`, `gelu`, `layer_norm`, `matmul`
`--api-key` can be passed directly instead of using the env var.

## Architecture

### Agent Loop (`cuda_agent.py`)
Orchestrates multi-turn conversations with Claude:
1. Send task prompt → Claude generates CUDA kernel
2. Compile with `kernel_evaluator.compile_cuda_kernel`
3. Verify correctness against PyTorch reference
4. Benchmark and generate feedback via `EvaluationResult.to_feedback()`
5. Feed results back to Claude → repeat until `max-iter` or speedup > 3.0x
6. Save best kernel to `kernels/<task>_best.cu`

Uses `claude-sonnet-4-6` with `max_tokens=4096`. Maintains full conversation history across iterations.

### Kernel Evaluator (`kernel_evaluator.py`)
- **Compilation:** `torch.utils.cpp_extension.load_inline` with `-O2 --use_fast_math`; builds into `kernels/cuda_kernel_<name>_<hash>/`
- **Correctness:** `torch.testing.assert_close` with `rtol=1e-3, atol=1e-3`
- **Timing:** CUDA Events, 10 warmup + 100 benchmark runs
- **Feedback:** `EvaluationResult.to_feedback()` generates text describing compile errors, correctness failures, or performance stats for the next LLM turn

### Benchmark Targets (`benchmark_targets.py`)
Defines test tasks by KernelBench difficulty level:
- **Level 1** (element-wise, memory-bound): `relu`, `gelu`, `add`
- **Level 2** (reduction): `layer_norm`, `softmax`
- **Level 3** (compute-bound): `matmul`, `fused_linear_relu`

Each config has `name`, `fn` (PyTorch reference), `inputs` (lambda → CUDA tensors), `description`.

### Output Structure
```
logs/           # <task>_iter<N>.cu and <task>_results.jsonl per run
kernels/        # <task>_best.cu + build directories (cuda_kernel_forward_<hash>/)
results/        # <task>_<timestamp>.json summary files
```

## Key Findings (from report.md)
- Level 1 kernels (ReLU, GELU): ~1.0x — already memory-bandwidth saturated by PyTorch
- Level 2 kernels (LayerNorm): ~1.66x speedup via warp shuffle reductions
- Level 3 kernels (MatMul): <1.0x — inference-time iteration insufficient to beat cuBLAS; requires RL-scale training

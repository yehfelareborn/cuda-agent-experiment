#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

// ReLU kernel using float4 vectorized loads/stores with increased work per thread
__global__ void relu_kernel_float4(const float4* __restrict__ input,
                                    float4* __restrict__ output,
                                    int n4) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Each thread processes multiple float4 elements
    const int ITEMS_PER_THREAD = 4;
    int start = idx * ITEMS_PER_THREAD;
    
    #pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; i++) {
        int pos = start + i;
        if (pos < n4) {
            float4 val = input[pos];
            val.x = val.x > 0.0f ? val.x : 0.0f;
            val.y = val.y > 0.0f ? val.y : 0.0f;
            val.z = val.z > 0.0f ? val.z : 0.0f;
            val.w = val.w > 0.0f ? val.w : 0.0f;
            output[pos] = val;
        }
    }
}

// Tail kernel for leftover elements
__global__ void relu_kernel_tail(const float* __restrict__ input,
                                  float* __restrict__ output,
                                  int start,
                                  int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x + start;
    if (idx < n) {
        float val = input[idx];
        output[idx] = val > 0.0f ? val : 0.0f;
    }
}

torch::Tensor forward(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(x.is_contiguous(), "Input must be contiguous");
    
    auto output = torch::empty_like(x);
    
    int n = x.numel();
    int n4 = n / 4;  // Number of float4 elements
    int tail = n % 4; // Remaining elements
    
    const int ITEMS_PER_THREAD = 4;
    const int THREADS = 512;
    int blocks = (n4 + THREADS * ITEMS_PER_THREAD - 1) / (THREADS * ITEMS_PER_THREAD);
    
    if (n4 > 0) {
        relu_kernel_float4<<<blocks, THREADS>>>(
            reinterpret_cast<const float4*>(x.data_ptr<float>()),
            reinterpret_cast<float4*>(output.data_ptr<float>()),
            n4
        );
    }
    
    // Handle tail elements
    if (tail > 0) {
        int tail_start = n4 * 4;
        relu_kernel_tail<<<1, tail>>>(
            x.data_ptr<float>(),
            output.data_ptr<float>(),
            tail_start,
            n
        );
    }
    
    return output;
}
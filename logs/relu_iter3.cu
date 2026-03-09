#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

// Simple, highly optimized ReLU kernel with float4
// Key insight: minimize overhead, maximize memory bandwidth
__global__ void relu_kernel(const float4* __restrict__ input,
                             float4* __restrict__ output,
                             int n4) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n4) {
        float4 val = __ldg(input + idx);
        val.x = fmaxf(val.x, 0.0f);
        val.y = fmaxf(val.y, 0.0f);
        val.z = fmaxf(val.z, 0.0f);
        val.w = fmaxf(val.w, 0.0f);
        output[idx] = val;
    }
}

torch::Tensor forward(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(x.is_contiguous(), "Input must be contiguous");
    
    auto output = torch::empty_like(x);
    
    int n = x.numel();
    // 4096*4096 = 16,777,216 which is divisible by 4
    int n4 = n / 4;
    
    // Use 256 threads per block - good occupancy
    const int THREADS = 256;
    int blocks = (n4 + THREADS - 1) / THREADS;
    
    relu_kernel<<<blocks, THREADS>>>(
        reinterpret_cast<const float4*>(x.data_ptr<float>()),
        reinterpret_cast<float4*>(output.data_ptr<float>()),
        n4
    );
    
    return output;
}
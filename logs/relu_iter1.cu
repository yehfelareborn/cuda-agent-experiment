#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

// ReLU kernel using float4 vectorized loads/stores
__global__ void relu_kernel_float4(const float* __restrict__ input,
                                    float* __restrict__ output,
                                    int n) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    
    if (idx + 3 < n) {
        // Vectorized load
        float4 val = *reinterpret_cast<const float4*>(input + idx);
        
        // Apply ReLU
        val.x = val.x > 0.0f ? val.x : 0.0f;
        val.y = val.y > 0.0f ? val.y : 0.0f;
        val.z = val.z > 0.0f ? val.z : 0.0f;
        val.w = val.w > 0.0f ? val.w : 0.0f;
        
        // Vectorized store
        *reinterpret_cast<float4*>(output + idx) = val;
    } else {
        // Handle remaining elements
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            if (idx + i < n) {
                output[idx + i] = input[idx + i] > 0.0f ? input[idx + i] : 0.0f;
            }
        }
    }
}

torch::Tensor forward(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(x.is_contiguous(), "Input must be contiguous");
    
    auto output = torch::empty_like(x);
    
    int n = x.numel();
    
    // Each thread handles 4 elements (float4)
    int threads = 256;
    int blocks = (n / 4 + threads - 1) / threads;
    
    relu_kernel_float4<<<blocks, threads>>>(
        x.data_ptr<float>(),
        output.data_ptr<float>(),
        n
    );
    
    return output;
}
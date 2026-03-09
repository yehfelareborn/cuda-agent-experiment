#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

// GELU constants
// sqrt(2/pi) ≈ 0.7978845608028654
#define GELU_COEFF 0.7978845608028654f
#define GELU_POLY  0.044715f

// Vectorized GELU kernel using float4
__global__ void gelu_kernel_float4(const float* __restrict__ input,
                                    float* __restrict__ output,
                                    int n) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    
    if (idx + 3 < n) {
        // Load 4 floats at once
        float4 in = reinterpret_cast<const float4*>(input)[blockIdx.x * blockDim.x + threadIdx.x];
        float4 out;
        
        // Process x0
        {
            float x = in.x;
            float x3 = x * x * x;
            float inner = GELU_COEFF * (x + GELU_POLY * x3);
            out.x = 0.5f * x * (1.0f + tanhf(inner));
        }
        // Process x1
        {
            float x = in.y;
            float x3 = x * x * x;
            float inner = GELU_COEFF * (x + GELU_POLY * x3);
            out.y = 0.5f * x * (1.0f + tanhf(inner));
        }
        // Process x2
        {
            float x = in.z;
            float x3 = x * x * x;
            float inner = GELU_COEFF * (x + GELU_POLY * x3);
            out.z = 0.5f * x * (1.0f + tanhf(inner));
        }
        // Process x3
        {
            float x = in.w;
            float x3 = x * x * x;
            float inner = GELU_COEFF * (x + GELU_POLY * x3);
            out.w = 0.5f * x * (1.0f + tanhf(inner));
        }
        
        reinterpret_cast<float4*>(output)[blockIdx.x * blockDim.x + threadIdx.x] = out;
    } else {
        // Handle remaining elements
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            if (idx + i < n) {
                float x = input[idx + i];
                float x3 = x * x * x;
                float inner = GELU_COEFF * (x + GELU_POLY * x3);
                output[idx + i] = 0.5f * x * (1.0f + tanhf(inner));
            }
        }
    }
}

// Fallback scalar kernel for remainder
__global__ void gelu_kernel_scalar(const float* __restrict__ input,
                                    float* __restrict__ output,
                                    int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float x = input[idx];
        float x3 = x * x * x;
        float inner = GELU_COEFF * (x + GELU_POLY * x3);
        output[idx] = 0.5f * x * (1.0f + tanhf(inner));
    }
}

torch::Tensor forward(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(x.is_contiguous(), "Input must be contiguous");
    
    auto output = torch::empty_like(x);
    
    int n = x.numel();
    
    const float* input_ptr = x.data_ptr<float>();
    float* output_ptr = output.data_ptr<float>();
    
    // Use float4 vectorized kernel
    int n_vec = n / 4;
    int n_rem = n % 4;
    
    if (n_vec > 0) {
        // Block size of 256 threads, each processing 4 floats
        const int block_size = 256;
        int grid_size = (n_vec + block_size - 1) / block_size;
        
        gelu_kernel_float4<<<grid_size, block_size>>>(input_ptr, output_ptr, n);
    }
    
    // Handle remaining elements
    if (n_rem > 0) {
        int rem_start = n_vec * 4;
        const int block_size = 32;
        int grid_size = (n_rem + block_size - 1) / block_size;
        
        gelu_kernel_scalar<<<grid_size, block_size>>>(input_ptr + rem_start,
                                                       output_ptr + rem_start,
                                                       n_rem);
    }
    
    return output;
}
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

// GELU constants: sqrt(2/pi) and polynomial coefficient
#define GELU_COEFF 0.7978845608028654f
#define GELU_POLY  0.044715f

// Inline device GELU using tanhf (device intrinsic available with --use_fast_math)
__device__ __forceinline__ float gelu_scalar(float x) {
    float inner = GELU_COEFF * (x + GELU_POLY * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

// Each thread processes 8 floats (2 x float4) for high memory throughput
__global__ void gelu_kernel_vec8(const float4* __restrict__ input,
                                  float4* __restrict__ output,
                                  int n4) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int base = tid * 2;

    if (base + 1 < n4) {
        float4 a = input[base];
        float4 b = input[base + 1];

        a.x = gelu_scalar(a.x);
        a.y = gelu_scalar(a.y);
        a.z = gelu_scalar(a.z);
        a.w = gelu_scalar(a.w);

        b.x = gelu_scalar(b.x);
        b.y = gelu_scalar(b.y);
        b.z = gelu_scalar(b.z);
        b.w = gelu_scalar(b.w);

        output[base]     = a;
        output[base + 1] = b;

    } else if (base < n4) {
        float4 a = input[base];

        a.x = gelu_scalar(a.x);
        a.y = gelu_scalar(a.y);
        a.z = gelu_scalar(a.z);
        a.w = gelu_scalar(a.w);

        output[base] = a;
    }
}

// Tail kernel for remainder elements (< 4)
__global__ void gelu_kernel_tail(const float* __restrict__ input,
                                  float* __restrict__ output,
                                  int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = gelu_scalar(input[idx]);
    }
}

torch::Tensor forward(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(x.is_contiguous(), "Input must be contiguous");

    auto output = torch::empty_like(x);

    const int n     = x.numel();
    const int n4    = n / 4;
    const int n_rem = n % 4;

    const float* in_ptr  = x.data_ptr<float>();
    float*       out_ptr = output.data_ptr<float>();

    if (n4 > 0) {
        // Each thread handles 2 float4 chunks = 8 floats
        const int threads_needed = (n4 + 1) / 2;
        const int block_size = 256;
        const int grid_size  = (threads_needed + block_size - 1) / block_size;

        gelu_kernel_vec8<<<grid_size, block_size>>>(
            reinterpret_cast<const float4*>(in_ptr),
            reinterpret_cast<float4*>(out_ptr),
            n4
        );
    }

    // Handle tail elements (0-3 remaining)
    if (n_rem > 0) {
        const int tail_start = n4 * 4;
        gelu_kernel_tail<<<1, 32>>>(
            in_ptr  + tail_start,
            out_ptr + tail_start,
            n_rem
        );
    }

    return output;
}
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

// GELU constants
#define GELU_COEFF 0.7978845608028654f
#define GELU_POLY  0.044715f

// Each thread processes 8 floats (2x float4) with __tanhf fast math
__global__ void gelu_kernel_vec8(const float* __restrict__ input,
                                  float* __restrict__ output,
                                  int n4) {
    // Each thread processes 2 float4 = 8 floats
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int base = tid * 2;

    if (base + 1 < n4) {
        float4 a = reinterpret_cast<const float4*>(input)[base];
        float4 b = reinterpret_cast<const float4*>(input)[base + 1];

        #pragma unroll
        #define GELU_ELEM(val) \
        { \
            float _x = (val); \
            float _inner = GELU_COEFF * (_x + GELU_POLY * _x * _x * _x); \
            (val) = 0.5f * _x * (1.0f + __tanhf(_inner)); \
        }

        GELU_ELEM(a.x)
        GELU_ELEM(a.y)
        GELU_ELEM(a.z)
        GELU_ELEM(a.w)
        GELU_ELEM(b.x)
        GELU_ELEM(b.y)
        GELU_ELEM(b.z)
        GELU_ELEM(b.w)

        #undef GELU_ELEM

        reinterpret_cast<float4*>(output)[base]     = a;
        reinterpret_cast<float4*>(output)[base + 1] = b;

    } else if (base < n4) {
        float4 a = reinterpret_cast<const float4*>(input)[base];

        #define GELU_ELEM(val) \
        { \
            float _x = (val); \
            float _inner = GELU_COEFF * (_x + GELU_POLY * _x * _x * _x); \
            (val) = 0.5f * _x * (1.0f + __tanhf(_inner)); \
        }

        GELU_ELEM(a.x)
        GELU_ELEM(a.y)
        GELU_ELEM(a.z)
        GELU_ELEM(a.w)

        #undef GELU_ELEM

        reinterpret_cast<float4*>(output)[base] = a;
    }
}

// Tail kernel for remainder elements
__global__ void gelu_kernel_tail(const float* __restrict__ input,
                                  float* __restrict__ output,
                                  int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float x = input[idx];
        float inner = GELU_COEFF * (x + GELU_POLY * x * x * x);
        output[idx] = 0.5f * x * (1.0f + __tanhf(inner));
    }
}

torch::Tensor forward(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(x.is_contiguous(), "Input must be contiguous");

    auto output = torch::empty_like(x);

    const int n = x.numel();
    const float* in_ptr  = x.data_ptr<float>();
    float*       out_ptr = output.data_ptr<float>();

    // Main vectorised pass: each thread handles 8 floats (2 × float4)
    const int n4   = n / 4;       // number of float4 chunks
    const int n_rem = n % 4;      // leftover scalars

    if (n4 > 0) {
        // Number of threads needed: ceil(n4 / 2)
        const int threads_needed = (n4 + 1) / 2;
        const int block_size = 256;
        const int grid_size  = (threads_needed + block_size - 1) / block_size;

        gelu_kernel_vec8<<<grid_size, block_size>>>(in_ptr, out_ptr, n4);
    }

    // Tail elements
    if (n_rem > 0) {
        const int tail_start = n4 * 4;
        gelu_kernel_tail<<<1, 32>>>(in_ptr + tail_start, out_ptr + tail_start, n_rem);
    }

    return output;
}
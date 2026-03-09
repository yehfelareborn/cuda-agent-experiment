#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

// LayerNorm kernel: each block handles one row (last dimension)
// Uses shared memory for parallel reduction of sum and sum of squares
__global__ void layer_norm_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int row_size,
    float eps
) {
    // Each block processes one row
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int block_size = blockDim.x;

    const float* row_input = input + row * row_size;
    float* row_output = output + row * row_size;

    // Shared memory for reduction
    extern __shared__ float shared[];
    float* s_sum = shared;           // block_size floats
    float* s_sum_sq = shared + block_size; // block_size floats

    // Step 1: Compute partial sums using float4 for vectorized loads
    float local_sum = 0.0f;
    float local_sum_sq = 0.0f;

    // Vectorized load with float4
    int vec_size = row_size / 4;
    const float4* row_input4 = reinterpret_cast<const float4*>(row_input);

    for (int i = tid; i < vec_size; i += block_size) {
        float4 v = row_input4[i];
        local_sum += v.x + v.y + v.z + v.w;
        local_sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }

    // Handle remaining elements
    int remainder_start = vec_size * 4;
    for (int i = remainder_start + tid; i < row_size; i += block_size) {
        float val = row_input[i];
        local_sum += val;
        local_sum_sq += val * val;
    }

    s_sum[tid] = local_sum;
    s_sum_sq[tid] = local_sum_sq;
    __syncthreads();

    // Parallel reduction in shared memory
    #pragma unroll
    for (int stride = block_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
            s_sum_sq[tid] += s_sum_sq[tid + stride];
        }
        __syncthreads();
    }

    // Compute mean and variance
    float mean = s_sum[0] / row_size;
    float variance = s_sum_sq[0] / row_size - mean * mean;
    float inv_std = rsqrtf(variance + eps);

    // Broadcast mean and inv_std via shared memory
    if (tid == 0) {
        s_sum[0] = mean;
        s_sum_sq[0] = inv_std;
    }
    __syncthreads();

    mean = s_sum[0];
    inv_std = s_sum_sq[0];

    // Step 2: Normalize using vectorized store
    float4* row_output4 = reinterpret_cast<float4*>(row_output);

    for (int i = tid; i < vec_size; i += block_size) {
        float4 v = row_input4[i];
        float4 out;
        out.x = (v.x - mean) * inv_std;
        out.y = (v.y - mean) * inv_std;
        out.z = (v.z - mean) * inv_std;
        out.w = (v.w - mean) * inv_std;
        row_output4[i] = out;
    }

    // Handle remaining elements
    for (int i = remainder_start + tid; i < row_size; i += block_size) {
        row_output[i] = (row_input[i] - mean) * inv_std;
    }
}

torch::Tensor forward(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "Input must be float32");

    auto output = torch::empty_like(x);

    int row_size = x.size(-1);  // 512
    int num_rows = x.numel() / row_size;  // 512 * 512 = 262144

    // Choose block size: must be power of 2
    // For row_size=512, use 256 threads (2 elements per thread initially)
    int block_size = 256;
    if (row_size <= 64) block_size = 32;
    else if (row_size <= 128) block_size = 64;
    else if (row_size <= 256) block_size = 128;
    else if (row_size <= 512) block_size = 256;
    else block_size = 512;

    // Shared memory: 2 * block_size floats
    int shared_mem_size = 2 * block_size * sizeof(float);

    float eps = 1e-5f;

    layer_norm_kernel<<<num_rows, block_size, shared_mem_size>>>(
        x.data_ptr<float>(),
        output.data_ptr<float>(),
        row_size,
        eps
    );

    return output;
}
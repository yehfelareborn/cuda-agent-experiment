#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

// Warp-level reduction using shuffle instructions (no shared memory needed for warp)
__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

// LayerNorm kernel v2: optimized with warp shuffle + vectorized loads
// Each block handles one row, uses warp-level reductions first then block-level
__global__ void layer_norm_kernel_v2(
    const float* __restrict__ input,
    float* __restrict__ output,
    int row_size,
    float eps
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int block_size = blockDim.x;
    int warp_id = tid >> 5;       // tid / 32
    int lane_id = tid & 31;       // tid % 32
    int num_warps = block_size >> 5;

    const float* row_in = input + (long)row * row_size;
    float* row_out = output + (long)row * row_size;

    // Shared memory: only need space for warp-level partial results
    extern __shared__ float shared[];
    float* s_sum    = shared;            // num_warps floats
    float* s_sum_sq = shared + num_warps; // num_warps floats

    float local_sum = 0.0f;
    float local_sum_sq = 0.0f;

    // Vectorized load with float4
    int vec_count = row_size >> 2;  // row_size / 4
    const float4* row_in4 = reinterpret_cast<const float4*>(row_in);

    #pragma unroll 4
    for (int i = tid; i < vec_count; i += block_size) {
        float4 v = __ldg(row_in4 + i);
        local_sum    += v.x + v.y + v.z + v.w;
        local_sum_sq += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }

    // Scalar tail
    int tail_start = vec_count << 2;
    for (int i = tail_start + tid; i < row_size; i += block_size) {
        float val = __ldg(row_in + i);
        local_sum    += val;
        local_sum_sq += val * val;
    }

    // Warp-level reduction
    local_sum    = warp_reduce_sum(local_sum);
    local_sum_sq = warp_reduce_sum(local_sum_sq);

    // Store warp results to shared memory
    if (lane_id == 0) {
        s_sum[warp_id]    = local_sum;
        s_sum_sq[warp_id] = local_sum_sq;
    }
    __syncthreads();

    // Final reduction across warps (done by first warp)
    if (warp_id == 0) {
        float val_sum    = (lane_id < num_warps) ? s_sum[lane_id]    : 0.0f;
        float val_sum_sq = (lane_id < num_warps) ? s_sum_sq[lane_id] : 0.0f;
        val_sum    = warp_reduce_sum(val_sum);
        val_sum_sq = warp_reduce_sum(val_sum_sq);
        if (lane_id == 0) {
            s_sum[0]    = val_sum;
            s_sum_sq[0] = val_sum_sq;
        }
    }
    __syncthreads();

    float mean    = s_sum[0] / row_size;
    float inv_std = rsqrtf(s_sum_sq[0] / row_size - mean * mean + eps);

    // Normalize with vectorized store
    float4* row_out4 = reinterpret_cast<float4*>(row_out);

    #pragma unroll 4
    for (int i = tid; i < vec_count; i += block_size) {
        float4 v = __ldg(row_in4 + i);
        float4 o;
        o.x = (v.x - mean) * inv_std;
        o.y = (v.y - mean) * inv_std;
        o.z = (v.z - mean) * inv_std;
        o.w = (v.w - mean) * inv_std;
        row_out4[i] = o;
    }

    for (int i = tail_start + tid; i < row_size; i += block_size) {
        row_out[i] = (__ldg(row_in + i) - mean) * inv_std;
    }
}

// Two-pass kernel for very large row sizes (not used for 512 but kept for generality)
// For row_size=512 with 256 threads, each thread handles 2 float4 = 8 floats

// Kernel with persistent thread approach: process multiple rows per block
// to improve occupancy for small row sizes
__global__ void layer_norm_kernel_multirow(
    const float* __restrict__ input,
    float* __restrict__ output,
    int row_size,
    int num_rows,
    float eps
) {
    // Each warp handles one row (32 threads per row)
    int warp_id_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane_id = threadIdx.x & 31;

    if (warp_id_global >= num_rows) return;

    int row = warp_id_global;
    const float* row_in = input + (long)row * row_size;
    float* row_out = output + (long)row * row_size;

    float local_sum = 0.0f;
    float local_sum_sq = 0.0f;

    int vec_count = row_size >> 2;
    const float4* row_in4 = reinterpret_cast<const float4*>(row_in);

    #pragma unroll 4
    for (int i = lane_id; i < vec_count; i += 32) {
        float4 v = __ldg(row_in4 + i);
        local_sum    += v.x + v.y + v.z + v.w;
        local_sum_sq += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }

    // Scalar tail
    int tail_start = vec_count << 2;
    for (int i = tail_start + lane_id; i < row_size; i += 32) {
        float val = __ldg(row_in + i);
        local_sum    += val;
        local_sum_sq += val * val;
    }

    // Warp reduction
    local_sum    = warp_reduce_sum(local_sum);
    local_sum_sq = warp_reduce_sum(local_sum_sq);

    float mean    = local_sum / row_size;
    float inv_std = rsqrtf(local_sum_sq / row_size - mean * mean + eps);

    // Broadcast mean/inv_std to all lanes (already available since warp_reduce used lane 0 result)
    mean    = __shfl_sync(0xffffffff, mean, 0);
    inv_std = __shfl_sync(0xffffffff, inv_std, 0);

    // Normalize
    float4* row_out4 = reinterpret_cast<float4*>(row_out);
    #pragma unroll 4
    for (int i = lane_id; i < vec_count; i += 32) {
        float4 v = __ldg(row_in4 + i);
        float4 o;
        o.x = (v.x - mean) * inv_std;
        o.y = (v.y - mean) * inv_std;
        o.z = (v.z - mean) * inv_std;
        o.w = (v.w - mean) * inv_std;
        row_out4[i] = o;
    }
    for (int i = tail_start + lane_id; i < row_size; i += 32) {
        row_out[i] = (__ldg(row_in + i) - mean) * inv_std;
    }
}

torch::Tensor forward(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "Input must be float32");

    auto output = torch::empty_like(x);

    int row_size = x.size(-1);
    int num_rows = x.numel() / row_size;
    float eps = 1e-5f;

    // Decision: use warp-per-row for small rows, block-per-row for larger
    // For row_size=512: 512/4=128 float4 loads per row
    // One warp (32 threads) → 4 float4 loads each = 16 elements each → fine
    // Block-per-row with 128 threads might be better for cache
    
    // Threshold: if row_size <= 512, warp-per-row is efficient
    // For row_size=512 with 32 threads: each thread reads 4 float4 = 16 floats → 512 total ✓
    
    if (row_size <= 1024) {
        // Warp-per-row: pack multiple warps per block
        int warps_per_block = 8;  // 256 threads per block, 8 warps, 8 rows per block
        int block_size = warps_per_block * 32;
        int grid_size = (num_rows + warps_per_block - 1) / warps_per_block;

        layer_norm_kernel_multirow<<<grid_size, block_size>>>(
            x.data_ptr<float>(),
            output.data_ptr<float>(),
            row_size,
            num_rows,
            eps
        );
    } else {
        // Block-per-row for large rows
        int block_size = 256;
        if (row_size > 2048) block_size = 512;
        int num_warps = block_size / 32;
        int shared_mem = 2 * num_warps * sizeof(float);

        layer_norm_kernel_v2<<<num_rows, block_size, shared_mem>>>(
            x.data_ptr<float>(),
            output.data_ptr<float>(),
            row_size,
            eps
        );
    }

    return output;
}
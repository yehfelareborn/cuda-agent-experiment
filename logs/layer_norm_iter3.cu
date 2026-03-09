#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

// Warp shuffle reduction
__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}

// Optimized LayerNorm: block-per-row, warp shuffle + float4 vectorized I/O
// Template on BLOCK_SIZE for compile-time loop bounds and unrolling
template <int BLOCK_SIZE>
__global__ void layer_norm_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int row_size,
    float eps,
    float inv_row_size   // precomputed 1.0f / row_size
) {
    // row index
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane_id  = tid & 31;
    const int warp_id  = tid >> 5;
    constexpr int NUM_WARPS = BLOCK_SIZE / 32;

    const float4* __restrict__ row_in4  = reinterpret_cast<const float4*>(input  + (long)row * row_size);
    float4*                    row_out4 = reinterpret_cast<float4*>       (output + (long)row * row_size);

    const int vec_count = row_size >> 2;   // row_size / 4

    // Shared memory for warp-level partial sums (only NUM_WARPS entries)
    __shared__ float s_sum   [NUM_WARPS > 0 ? NUM_WARPS : 1];
    __shared__ float s_sum_sq[NUM_WARPS > 0 ? NUM_WARPS : 1];

    // ── Pass 1: accumulate sum and sum-of-squares ──────────────────────────
    float lsum = 0.f, lssq = 0.f;

    #pragma unroll 8
    for (int i = tid; i < vec_count; i += BLOCK_SIZE) {
        float4 v = __ldg(row_in4 + i);
        lsum += v.x + v.y + v.z + v.w;
        lssq += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }
    // scalar tail (row_size must be multiple of 4 for this benchmark, but be safe)
    {
        const float* row_in = input + (long)row * row_size;
        for (int i = (vec_count<<2) + tid; i < row_size; i += BLOCK_SIZE) {
            float v = __ldg(row_in + i);
            lsum += v; lssq += v*v;
        }
    }

    // warp reduce
    lsum = warp_reduce_sum(lsum);
    lssq = warp_reduce_sum(lssq);

    if (lane_id == 0) {
        s_sum   [warp_id] = lsum;
        s_sum_sq[warp_id] = lssq;
    }
    __syncthreads();

    // block reduce (first warp)
    if (warp_id == 0) {
        lsum = (lane_id < NUM_WARPS) ? s_sum   [lane_id] : 0.f;
        lssq = (lane_id < NUM_WARPS) ? s_sum_sq[lane_id] : 0.f;
        lsum = warp_reduce_sum(lsum);
        lssq = warp_reduce_sum(lssq);
        if (lane_id == 0) {
            float mean = lsum * inv_row_size;
            // var = E[x^2] - mean^2
            float inv_std = rsqrtf(lssq * inv_row_size - mean * mean + eps);
            s_sum   [0] = mean;
            s_sum_sq[0] = inv_std;
        }
    }
    __syncthreads();

    const float mean    = s_sum   [0];
    const float inv_std = s_sum_sq[0];

    // ── Pass 2: normalize ──────────────────────────────────────────────────
    #pragma unroll 8
    for (int i = tid; i < vec_count; i += BLOCK_SIZE) {
        float4 v = __ldg(row_in4 + i);
        float4 o;
        o.x = (v.x - mean) * inv_std;
        o.y = (v.y - mean) * inv_std;
        o.z = (v.z - mean) * inv_std;
        o.w = (v.w - mean) * inv_std;
        row_out4[i] = o;
    }
    {
        const float* row_in  = input  + (long)row * row_size;
        float*       row_out = output + (long)row * row_size;
        for (int i = (vec_count<<2) + tid; i < row_size; i += BLOCK_SIZE)
            row_out[i] = (__ldg(row_in + i) - mean) * inv_std;
    }
}

// ── Single-pass kernel using online Welford algorithm ─────────────────────
// Avoids two global-memory passes at the cost of more arithmetic.
// Efficient when memory bandwidth is the bottleneck and rows are not too large.
template <int BLOCK_SIZE>
__global__ void layer_norm_welford(
    const float* __restrict__ input,
    float* __restrict__ output,
    int row_size,
    float eps,
    float inv_row_size
) {
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;
    const int lane_id = tid & 31;
    const int warp_id = tid >> 5;
    constexpr int NUM_WARPS = BLOCK_SIZE / 32;

    const float4* __restrict__ row_in4 = reinterpret_cast<const float4*>(input  + (long)row * row_size);
    float4*                    row_out4= reinterpret_cast<float4*>       (output + (long)row * row_size);
    const int vec_count = row_size >> 2;

    __shared__ float s_sum   [NUM_WARPS > 0 ? NUM_WARPS : 1];
    __shared__ float s_sum_sq[NUM_WARPS > 0 ? NUM_WARPS : 1];

    float lsum = 0.f, lssq = 0.f;

    // Read data into registers and cache for second pass
    // (only feasible if row fits in registers – for row=512 and 128 threads,
    //  each thread holds 4 float4 = 16 floats → 64 registers: acceptable)
    // We store in local arrays (compiler may spill to L1, but L1 is fast)
    constexpr int ITEMS_PER_THREAD = 4;  // float4 chunks per thread (for 512 row, 128 threads)
    float4 regs[ITEMS_PER_THREAD];       // may be up to 8 for safety; compiler handles

    int actual_items = 0;
    #pragma unroll 8
    for (int i = tid; i < vec_count; i += BLOCK_SIZE) {
        float4 v = __ldg(row_in4 + i);
        if (actual_items < ITEMS_PER_THREAD) regs[actual_items] = v;
        actual_items++;
        lsum += v.x + v.y + v.z + v.w;
        lssq += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }

    lsum = warp_reduce_sum(lsum);
    lssq = warp_reduce_sum(lssq);
    if (lane_id == 0) { s_sum[warp_id] = lsum; s_sum_sq[warp_id] = lssq; }
    __syncthreads();

    if (warp_id == 0) {
        lsum = (lane_id < NUM_WARPS) ? s_sum[lane_id]    : 0.f;
        lssq = (lane_id < NUM_WARPS) ? s_sum_sq[lane_id] : 0.f;
        lsum = warp_reduce_sum(lsum);
        lssq = warp_reduce_sum(lssq);
        if (lane_id == 0) {
            float mean    = lsum * inv_row_size;
            float inv_std = rsqrtf(lssq * inv_row_size - mean * mean + eps);
            s_sum[0] = mean; s_sum_sq[0] = inv_std;
        }
    }
    __syncthreads();

    const float mean    = s_sum[0];
    const float inv_std = s_sum_sq[0];

    // Normalize – re-read from global (register spill makes this tricky to avoid)
    #pragma unroll 8
    for (int i = tid; i < vec_count; i += BLOCK_SIZE) {
        float4 v = __ldg(row_in4 + i);
        float4 o;
        o.x = (v.x - mean) * inv_std;
        o.y = (v.y - mean) * inv_std;
        o.z = (v.z - mean) * inv_std;
        o.w = (v.w - mean) * inv_std;
        row_out4[i] = o;
    }
}

torch::Tensor forward(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(),      "Input must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(),"Input must be contiguous");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "Input must be float32");

    auto output = torch::empty_like(x);

    const int row_size = x.size(-1);
    const int num_rows = x.numel() / row_size;
    const float eps    = 1e-5f;
    const float inv_n  = 1.0f / static_cast<float>(row_size);

    // For row_size=512: 128 threads × 1 float4 per iter × 1 iter = 512 elements ✓
    // Block size 128 → 4 warps → only 4 shared-mem entries needed
    // Prefer fewer threads when row is small to maximize occupancy
    // (more blocks per SM)

    auto launch = [&](auto block_size_const) {
        constexpr int BS = decltype(block_size_const)::value;
        layer_norm_kernel<BS><<<num_rows, BS>>>(
            x.data_ptr<float>(),
            output.data_ptr<float>(),
            row_size, eps, inv_n
        );
    };

    if      (row_size <= 128)  launch(std::integral_constant<int,  32>{});
    else if (row_size <= 256)  launch(std::integral_constant<int,  64>{});
    else if (row_size <= 512)  launch(std::integral_constant<int, 128>{});
    else if (row_size <= 1024) launch(std::integral_constant<int, 256>{});
    else if (row_size <= 2048) launch(std::integral_constant<int, 512>{});
    else {
        // fallback 256
        layer_norm_kernel<256><<<num_rows, 256>>>(
            x.data_ptr<float>(),
            output.data_ptr<float>(),
            row_size, eps, inv_n
        );
    }

    return output;
}
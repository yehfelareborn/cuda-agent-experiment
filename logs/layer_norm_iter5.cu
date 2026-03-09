1.66x！繼續優化。主要方向：
1. 64-thread 專用 kernel 表現最好，嘗試更小的 block（32 threads）讓更多 block 並發
2. 減少 `__syncthreads()` 次數
3. 對 2-warp 情況用更快的 reduction
4. 嘗試 persistent kernel / grid-stride 讓 L2 cache 更熱

```cuda
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}

// ── Single-warp kernel: 32 threads handle one row ─────────────────────────
// row_size=512 → 128 float4 → each thread reads 4 float4 = 16 floats
// Zero shared memory needed (single warp = no cross-warp sync)
// Maximum occupancy: up to 32 blocks per SM on Ampere
__global__ __launch_bounds__(32, 32)
void layer_norm_warp32(
    const float* __restrict__ input,
    float* __restrict__ output,
    int row_size,
    float eps,
    float inv_row_size
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;  // 0..31

    const long row_offset = (long)row * row_size;
    const float4* __restrict__ row_in4  = reinterpret_cast<const float4*>(input  + row_offset);
    float4*       __restrict__ row_out4 = reinterpret_cast<float4*>      (output + row_offset);
    const int vec_count = row_size >> 2;  // 128 for row_size=512

    float lsum = 0.f, lssq = 0.f;

    // Each thread reads vec_count/32 float4s = 4 chunks
    // Fully unrolled for row_size=512 (4 iters × 32 threads = 128 float4)
    #pragma unroll 8
    for (int i = tid; i < vec_count; i += 32) {
        float4 v = __ldg(row_in4 + i);
        lsum += v.x + v.y + v.z + v.w;
        lssq += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }

    // Single warp reduction – no __syncthreads needed!
    lsum = warp_reduce_sum(lsum);
    lssq = warp_reduce_sum(lssq);

    // Broadcast from lane 0
    float mean    = __shfl_sync(0xffffffff, lsum * inv_row_size, 0);
    float inv_std = __shfl_sync(0xffffffff,
                        rsqrtf(lssq * inv_row_size - mean * mean + eps), 0);

    // Normalize pass
    #pragma unroll 8
    for (int i = tid; i < vec_count; i += 32) {
        float4 v = __ldg(row_in4 + i);
        row_out4[i] = make_float4((v.x-mean)*inv_std, (v.y-mean)*inv_std,
                                  (v.z-mean)*inv_std, (v.w-mean)*inv_std);
    }
}

// ── 32-thread kernel with register-cached values (avoid re-reading memory) ──
// For row_size=512: each thread caches 4 float4 in registers
// No global memory re-read in pass 2 → saves bandwidth
__global__ __launch_bounds__(32, 32)
void layer_norm_warp32_cached(
    const float* __restrict__ input,
    float* __restrict__ output,
    int row_size,
    float eps,
    float inv_row_size
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    const long row_offset = (long)row * row_size;
    const float4* __restrict__ row_in4  = reinterpret_cast<const float4*>(input  + row_offset);
    float4*       __restrict__ row_out4 = reinterpret_cast<float4*>      (output + row_offset);

    // row_size=512, vec_count=128, 32 threads → 4 float4 per thread
    // Cache in registers: 4 × float4 = 16 floats = 16 registers
    constexpr int ITEMS = 4;
    float4 cache[ITEMS];

    float lsum = 0.f, lssq = 0.f;

    #pragma unroll
    for (int k = 0; k < ITEMS; k++) {
        int idx = tid + k * 32;
        float4 v = __ldg(row_in4 + idx);
        cache[k] = v;
        lsum += v.x + v.y + v.z + v.w;
        lssq += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }

    lsum = warp_reduce_sum(lsum);
    lssq = warp_reduce_sum(lssq);

    float mean    = __shfl_sync(0xffffffff, lsum * inv_row_size, 0);
    float inv_std = __shfl_sync(0xffffffff,
                        rsqrtf(lssq * inv_row_size - mean * mean + eps), 0);

    #pragma unroll
    for (int k = 0; k < ITEMS; k++) {
        int idx = tid + k * 32;
        float4 v = cache[k];
        row_out4[idx] = make_float4((v.x-mean)*inv_std, (v.y-mean)*inv_std,
                                    (v.z-mean)*inv_std, (v.w-mean)*inv_std);
    }
}

// ── 64-thread kernel with register cache: each thread holds 2 float4 ────────
__global__ __launch_bounds__(64, 16)
void layer_norm_64_cached(
    const float* __restrict__ input,
    float* __restrict__ output,
    int row_size,
    float eps,
    float inv_row_size
) {
    constexpr int BLOCK = 64;
    constexpr int NUM_WARPS = BLOCK / 32;  // 2

    const int row     = blockIdx.x;
    const int tid     = threadIdx.x;
    const int lane_id = tid & 31;
    const int warp_id = tid >> 5;

    const long row_offset = (long)row * row_size;
    const float4* __restrict__ row_in4  = reinterpret_cast<const float4*>(input  + row_offset);
    float4*       __restrict__ row_out4 = reinterpret_cast<float4*>      (output + row_offset);

    const int vec_count = row_size >> 2;  // 128

    // 2 items per thread (128 / 64 = 2)
    constexpr int ITEMS = 2;
    float4 cache[ITEMS];

    float lsum = 0.f, lssq = 0.f;

    #pragma unroll
    for (int k = 0; k < ITEMS; k++) {
        int idx = tid + k * BLOCK;
        float4 v = __ldg(row_in4 + idx);
        cache[k] = v;
        lsum += v.x + v.y + v.z + v.w;
        lssq += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }

    lsum = warp_reduce_sum(lsum);
    lssq = warp_reduce_sum(lssq);

    // Only 2 warps: use single shared float2
    __shared__ float2 s[NUM_WARPS];
    if (lane_id == 0) s[warp_id] = make_float2(lsum, lssq);
    __syncthreads();

    // Final reduction in first warp (only 2 values)
    float mean, inv_std;
    if (warp_id == 0 && lane_id < NUM_WARPS) {
        float2 ws = s[lane_id];
        // 2-element reduction via shuffle
        float total_sum = ws.x + __shfl_down_sync(0x3, ws.x, 1);
        float total_ssq = ws.y + __shfl_down_sync(0x3, ws.y, 1);
        if (lane_id == 0) {
            float m    = total_sum * inv_row_size;
            float istd = rsqrtf(total_ssq * inv_row_size - m * m + eps);
            s[0] = make_float2(m, istd);
        }
    }
    __syncthreads();

    mean    = s[0].x;
    inv_std = s[0].y;

    #pragma unroll
    for (int k = 0; k < ITEMS; k++) {
        int idx = tid + k * BLOCK;
        float4 v = cache[k];
        row_out4[idx] = make_float4((v.x-mean)*inv_std, (v.y-mean)*inv_std,
                                    (v.z-mean)*inv_std, (v.w-mean)*inv_std);
    }
}

// ── Generic fallback for other row sizes ─────────────────────────────────
template <int BLOCK_SIZE>
__global__ __launch_bounds__(BLOCK_SIZE, 2)
void layer_norm_generic(
    const float* __restrict__ input,
    float* __restrict__ output,
    int row_size,
    float eps,
    float inv_row_size
) {
    constexpr int NUM_WARPS = BLOCK_SIZE / 32;
    const int row     = blockIdx.x;
    const int tid     = threadIdx.x;
    const int lane_id = tid & 31;
    const int warp_id = tid >> 5;

    const long row_offset = (long)row * row_size;
    const float4* __restrict__ row_in4  = reinterpret_cast<const float4*>(input  + row_offset);
    float4*       __restrict__ row_out4 = reinterpret_cast<float4*>      (output + row_offset);
    const int vec_count = row_size >> 2;

    __shared__ float2 s[NUM_WARPS > 0 ? NUM_WARPS : 1];

    float lsum = 0.f, lssq = 0.f;
    #pragma unroll 8
    for (int i = tid; i < vec_count; i += BLOCK_SIZE) {
        float4 v = __ldg(row_in4 + i);
        lsum += v.x + v.y + v.z + v.w;
        lssq += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }
    // Scalar tail
    {
        const float* row_in = input + row_offset;
        for (int i = (vec_count<<2)+tid; i < row_size; i += BLOCK_SIZE) {
            float v = __ldg(row_in+i); lsum += v; lssq += v*v;
        }
    }

    lsum = warp_reduce_sum(lsum);
    lssq = warp_reduce_sum(lssq);
    if (lane_id == 0) s[warp_id] = make_float2(lsum, lssq);
    __syncthreads();

    if (warp_id == 0) {
        float2 ws   = (lane_id < NUM_WARPS) ? s[lane_id] : make_float2(0.f,0.f);
        float ws_sum = warp_reduce_sum(ws.x);
        float ws_ssq = warp_reduce_sum(ws.y);
        if (lane_id == 0) {
            float m = ws_sum * inv_row_size;
            s[0] = make_float2(m, rsqrtf(ws_ssq * inv_row_size - m*m + eps));
        }
    }
    __syncthreads();

    float mean    = s[0].x;
    float inv_std = s[0].y;

    #pragma unroll 8
    for (int i = tid; i < vec_count; i += BLOCK_SIZE) {
        float4 v = __ldg(row_in4 + i);
        row_out4[i] = make_float4((v.x-mean)*inv_std, (v.y-mean)*inv_std,
                                  (v.z-mean)*inv_std, (v.w-mean)*inv_std);
    }
    {
        const float* row_in  = input  + row_offset;
        float*       row_out = output + row_offset;
        for (int i = (vec_count<<2)+tid; i < row_size; i += BLOCK_SIZE)
            row_out[i] = (__ldg(row_in+i) - mean) * inv_std;
    }
}

torch::Tensor forward(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(),       "Input must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "Input must be float32");

    auto output = torch::empty_like(x);

    const int row_size = x.size(-1);
    const int num_rows = x.numel() / row_size;
    const float eps   = 1e-5f;
    const float inv_n = 1.0f / static_cast<float>(row_size);

    const float* in_ptr  = x.data_ptr<float>();
    float*       out_ptr = output.data_ptr<float>();

    // For row_size=512:
    // - warp32_cached: 32 threads, 4 float4 cached → no extra memory reads
    //   262144 blocks × 32 threads = 8M threads, very high occupancy
    // - 64_cached:  64 threads, 2 float4 cached
    // - 64 (prev best): ~1.66x
    // Try warp32_cached first (most blocks = best latency hiding)
    if (row_size == 512) {
        // row_size=512, vec_count=128, 32 threads → exactly 4 iters (ITEMS=4)
        layer_norm_warp32_cached<<<num_rows, 32>>>(in_ptr, out_ptr, row_size, eps, inv_n);
    } else if (row_size % 4 == 0 && row_size <= 128) {
        // Single warp handles up to 128/4=32 float4 → ≤32 iters
        layer_norm_warp32<<<num_rows, 32>>>(in_ptr, out_ptr, row_size, eps, inv_n);
    } else if (row_size % 4 == 0 && row_size <= 256) {
        layer_norm_64_cached<<<num_rows, 64>>>(in_ptr, out_ptr
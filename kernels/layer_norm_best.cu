#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}

// Optimized LayerNorm kernel
// Template on BLOCK_SIZE for compile-time optimizations
// Key optimizations:
// 1. Minimized shared memory (only 2*NUM_WARPS floats, fits in L1)
// 2. Precomputed inv_row_size on CPU
// 3. float4 vectorized I/O with aggressive unrolling
// 4. Single __syncthreads() after warp results written
// 5. Shared memory as float2 array to reduce bank conflicts on broadcast
template <int BLOCK_SIZE>
__global__ __launch_bounds__(BLOCK_SIZE, 2)
void layer_norm_kernel(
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
    float4* __restrict__       row_out4 = reinterpret_cast<float4*>      (output + row_offset);
    const int vec_count = row_size >> 2;

    // Use float2 shared memory: x=sum, y=sum_sq per warp slot
    // Then reuse s[0] for mean/inv_std broadcast
    __shared__ float2 s[NUM_WARPS > 0 ? NUM_WARPS : 1];

    // ── Pass 1: compute sum and sum-of-squares ─────────────────────────────
    float lsum = 0.f, lssq = 0.f;

    // Each thread strides through its portion of the row
    // For row=512, BLOCK_SIZE=128: each thread processes 1 float4 → 4 elements
    // For row=512, BLOCK_SIZE=64:  each thread processes 2 float4 → 8 elements
    #pragma unroll 8
    for (int i = tid; i < vec_count; i += BLOCK_SIZE) {
        float4 v = __ldg(row_in4 + i);
        lsum += v.x + v.y + v.z + v.w;
        lssq += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }

    // Warp-level reduction
    lsum = warp_reduce_sum(lsum);
    lssq = warp_reduce_sum(lssq);

    if (lane_id == 0) {
        s[warp_id] = make_float2(lsum, lssq);
    }
    __syncthreads();

    // Block-level reduction by first warp, compute mean/inv_std, broadcast
    if (warp_id == 0) {
        float2 ws = (lane_id < NUM_WARPS) ? s[lane_id] : make_float2(0.f, 0.f);
        // Reduce sum component
        float ws_sum = warp_reduce_sum(ws.x);
        float ws_ssq = warp_reduce_sum(ws.y);

        if (lane_id == 0) {
            float mean    = ws_sum * inv_row_size;
            float var     = ws_ssq * inv_row_size - mean * mean;
            float inv_std = rsqrtf(var + eps);
            // Pack mean and inv_std into s[0] for broadcast
            s[0] = make_float2(mean, inv_std);
        }
    }
    __syncthreads();

    const float mean    = s[0].x;
    const float inv_std = s[0].y;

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

    // Scalar tail (row_size=512 is divisible by 4, this branch is dead)
    // Keep for correctness with arbitrary row sizes
    if (row_size & 3) {
        const float* row_in  = input  + row_offset;
        float*       row_out = output + row_offset;
        for (int i = (vec_count<<2) + tid; i < row_size; i += BLOCK_SIZE)
            row_out[i] = (__ldg(row_in + i) - mean) * inv_std;
    }
}

// Specialized kernel for row_size=512 with BLOCK_SIZE=64
// Each thread handles exactly 2 float4 = 8 floats → fully unrolled
__global__ __launch_bounds__(64, 4)
void layer_norm_kernel_512_64(
    const float* __restrict__ input,
    float* __restrict__ output,
    float eps,
    float inv_row_size
) {
    constexpr int ROW_SIZE   = 512;
    constexpr int VEC_COUNT  = ROW_SIZE / 4;   // 128
    constexpr int BLOCK_SIZE = 64;
    constexpr int NUM_WARPS  = BLOCK_SIZE / 32; // 2

    const int row     = blockIdx.x;
    const int tid     = threadIdx.x;
    const int lane_id = tid & 31;
    const int warp_id = tid >> 5;

    const long row_offset = (long)row * ROW_SIZE;
    const float4* __restrict__ row_in4  = reinterpret_cast<const float4*>(input  + row_offset);
    float4* __restrict__       row_out4 = reinterpret_cast<float4*>      (output + row_offset);

    __shared__ float2 s[NUM_WARPS];

    // Each thread: reads indices tid, tid+64, stride=64, VEC_COUNT=128 → 2 iters
    float4 v0 = __ldg(row_in4 + tid);
    float4 v1 = __ldg(row_in4 + tid + BLOCK_SIZE);

    float lsum = v0.x + v0.y + v0.z + v0.w
               + v1.x + v1.y + v1.z + v1.w;
    float lssq = v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w
               + v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w;

    lsum = warp_reduce_sum(lsum);
    lssq = warp_reduce_sum(lssq);

    if (lane_id == 0) s[warp_id] = make_float2(lsum, lssq);
    __syncthreads();

    if (warp_id == 0) {
        float2 ws = s[lane_id < NUM_WARPS ? lane_id : 0];
        // Only 2 warps: manual reduction
        float ws_sum = ws.x + __shfl_down_sync(0xffffffff, ws.x, 1);
        float ws_ssq = ws.y + __shfl_down_sync(0xffffffff, ws.y, 1);
        if (lane_id == 0) {
            float mean    = ws_sum * inv_row_size;
            float inv_std = rsqrtf(ws_ssq * inv_row_size - mean * mean + eps);
            s[0] = make_float2(mean, inv_std);
        }
    }
    __syncthreads();

    const float mean    = s[0].x;
    const float inv_std = s[0].y;

    // Write normalized values - fully unrolled 2 iterations
    auto norm4 = [&](float4 v) -> float4 {
        return make_float4((v.x-mean)*inv_std, (v.y-mean)*inv_std,
                           (v.z-mean)*inv_std, (v.w-mean)*inv_std);
    };
    row_out4[tid]            = norm4(v0);
    row_out4[tid + BLOCK_SIZE] = norm4(v1);
}

// Specialized kernel for row_size=512 with BLOCK_SIZE=128
__global__ __launch_bounds__(128, 4)
void layer_norm_kernel_512_128(
    const float* __restrict__ input,
    float* __restrict__ output,
    float eps,
    float inv_row_size
) {
    constexpr int ROW_SIZE   = 512;
    constexpr int VEC_COUNT  = ROW_SIZE / 4;   // 128
    constexpr int BLOCK_SIZE = 128;
    constexpr int NUM_WARPS  = BLOCK_SIZE / 32; // 4

    const int row     = blockIdx.x;
    const int tid     = threadIdx.x;
    const int lane_id = tid & 31;
    const int warp_id = tid >> 5;

    const long row_offset = (long)row * ROW_SIZE;
    const float4* __restrict__ row_in4  = reinterpret_cast<const float4*>(input  + row_offset);
    float4* __restrict__       row_out4 = reinterpret_cast<float4*>      (output + row_offset);

    __shared__ float2 s[NUM_WARPS];

    // Each thread reads exactly 1 float4 (128 threads × 1 = 128 = VEC_COUNT)
    float4 v = __ldg(row_in4 + tid);

    float lsum = v.x + v.y + v.z + v.w;
    float lssq = v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;

    lsum = warp_reduce_sum(lsum);
    lssq = warp_reduce_sum(lssq);

    if (lane_id == 0) s[warp_id] = make_float2(lsum, lssq);
    __syncthreads();

    if (warp_id == 0) {
        float2 ws   = (lane_id < NUM_WARPS) ? s[lane_id] : make_float2(0.f, 0.f);
        float ws_sum = warp_reduce_sum(ws.x);
        float ws_ssq = warp_reduce_sum(ws.y);
        if (lane_id == 0) {
            float mean    = ws_sum * inv_row_size;
            float inv_std = rsqrtf(ws_ssq * inv_row_size - mean * mean + eps);
            s[0] = make_float2(mean, inv_std);
        }
    }
    __syncthreads();

    const float mean    = s[0].x;
    const float inv_std = s[0].y;

    row_out4[tid] = make_float4((v.x-mean)*inv_std, (v.y-mean)*inv_std,
                                (v.z-mean)*inv_std, (v.w-mean)*inv_std);
}

torch::Tensor forward(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(),       "Input must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "Input must be float32");

    auto output = torch::empty_like(x);

    const int row_size = x.size(-1);
    const int num_rows = x.numel() / row_size;
    const float eps    = 1e-5f;
    const float inv_n  = 1.0f / static_cast<float>(row_size);

    const float* in_ptr  = x.data_ptr<float>();
    float*       out_ptr = output.data_ptr<float>();

    if (row_size == 512) {
        // Test both 64 and 128 block sizes; 64 gives more blocks per SM
        // 64 threads: 4 blocks per SM (assuming 16 regs/thread, 64KB smem)
        // 128 threads: 2 blocks per SM
        // For 262144 rows: more parallelism with smaller blocks
        layer_norm_kernel_512_64<<<num_rows, 64>>>(in_ptr, out_ptr, eps, inv_n);
    } else {
        // Generic path
        auto launch = [&](auto block_size_const) {
            constexpr int BS = decltype(block_size_const)::value;
            layer_norm_kernel<BS><<<num_rows, BS>>>(
                in_ptr, out_ptr, row_size, eps, inv_n);
        };
        if      (row_size <= 128)  launch(std::integral_constant<int, 32>{});
        else if (row_size <= 256)  launch(std::integral_constant<int, 64>{});
        else if (row_size <= 1024) launch(std::integral_constant<int,128>{});
        else if (row_size <= 2048) launch(std::integral_constant<int,256>{});
        else                       launch(std::integral_constant<int,512>{});
    }

    return output;
}
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cuda_fp16.h>

using namespace nvcuda;

// ============================================================
// Strategy: Use WMMA (Tensor Core) with 16x16x16 tiles
// Block: 128x128 output tile, each warp handles 16x16 output
// Warps per block: (128/16) * (128/16) = 64 -> too many
// Use 4x4 warp tiles = 64x64 per block, each warp = 16x16
// Actually: use 128x128 block output, 4x4 warps each doing 32x32
// 
// Practical approach:
// - Block output tile: 128x128
// - Warp count: 4x4 = 16 warps per block (256 threads)
// - Each warp handles: 32x32 output using 2x2 WMMA fragments
// - K tile: 32 (2 WMMA k-tiles of 16)
// - Double buffering in shared memory
// ============================================================

#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16

// Block tile dimensions
#define BM 128
#define BN 128
#define BK 32

// Warp tile dimensions
#define WM 32
#define WN 32

// Warps per block dimension
#define WARPS_M (BM / WM)  // 4
#define WARPS_N (BN / WN)  // 4
#define NUM_WARPS (WARPS_M * WARPS_N)  // 16
#define NUM_THREADS (NUM_WARPS * 32)   // 512

__global__ void wmma_matmul_kernel(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K)
{
    // Block indices
    int bx = blockIdx.x;  // tile column
    int by = blockIdx.y;  // tile row

    // Warp indices within block
    int warp_id = threadIdx.x / 32;
    int warp_row = warp_id / WARPS_N;
    int warp_col = warp_id % WARPS_N;

    // Global warp output position
    int warp_out_row = by * BM + warp_row * WM;
    int warp_out_col = bx * BN + warp_col * WN;

    // Shared memory with double buffering
    // Layout: [2][BK][BM+8] for A (transposed for better access)
    // Actually store A as [BM][BK+8], B as [BK][BN+8]
    __shared__ __half smem_A[2][BM][BK + 8];
    __shared__ __half smem_B[2][BK][BN + 8];

    // WMMA fragments: each warp computes WM x WN = 32x32 = 2x2 WMMA tiles
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc[2][2];
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, __half, wmma::row_major> frag_A[2];
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, __half, wmma::row_major> frag_B[2];

    // Initialize accumulators
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 2; j++)
            wmma::fill_fragment(acc[i][j], 0.0f);

    // Thread index within block
    int tid = threadIdx.x;
    int num_threads = NUM_THREADS;

    // Number of K tiles
    int num_k_tiles = K / BK;

    // ---- Load first tile into buffer 0 ----
    {
        int k = 0;
        // Load A tile: [by*BM .. by*BM+BM-1][k*BK .. k*BK+BK-1]
        // Using all threads to load
        int a_row_start = by * BM;
        int a_col_start = k * BK;
        // Each thread loads elements: BM*BK / num_threads elements
        int total_a = BM * BK;
        for (int idx = tid; idx < total_a; idx += num_threads) {
            int r = idx / BK;
            int c = idx % BK;
            int global_r = a_row_start + r;
            int global_c = a_col_start + c;
            smem_A[0][r][c] = (global_r < M && global_c < K) ? A[global_r * K + global_c] : __float2half(0.0f);
        }

        // Load B tile: [k*BK .. k*BK+BK-1][bx*BN .. bx*BN+BN-1]
        int b_row_start = k * BK;
        int b_col_start = bx * BN;
        int total_b = BK * BN;
        for (int idx = tid; idx < total_b; idx += num_threads) {
            int r = idx / BN;
            int c = idx % BN;
            int global_r = b_row_start + r;
            int global_c = b_col_start + c;
            smem_B[0][r][c] = (global_r < K && global_c < N) ? B[global_r * N + global_c] : __float2half(0.0f);
        }
    }
    __syncthreads();

    // Main loop over K tiles with double buffering
    for (int k = 0; k < num_k_tiles; k++) {
        int cur_buf = k & 1;
        int nxt_buf = 1 - cur_buf;

        // Prefetch next tile (if exists)
        if (k + 1 < num_k_tiles) {
            int nk = k + 1;
            int a_row_start = by * BM;
            int a_col_start = nk * BK;
            int total_a = BM * BK;
            for (int idx = tid; idx < total_a; idx += num_threads) {
                int r = idx / BK;
                int c = idx % BK;
                int global_r = a_row_start + r;
                int global_c = a_col_start + c;
                smem_A[nxt_buf][r][c] = (global_r < M && global_c < K) ? A[global_r * K + global_c] : __float2half(0.0f);
            }

            int b_row_start = nk * BK;
            int b_col_start = bx * BN;
            int total_b = BK * BN;
            for (int idx = tid; idx < total_b; idx += num_threads) {
                int r = idx / BN;
                int c = idx % BN;
                int global_r = b_row_start + r;
                int global_c = b_col_start + c;
                smem_B[nxt_buf][r][c] = (global_r < K && global_c < N) ? B[global_r * N + global_c] : __float2half(0.0f);
            }
        }

        // Compute: iterate over BK/WMMA_K = 2 sub-tiles in K
        #pragma unroll
        for (int kk = 0; kk < BK / WMMA_K; kk++) {
            // Load A fragments: 2 row tiles
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                // smem_A[cur_buf][warp_row*WM + i*16][kk*16]
                wmma::load_matrix_sync(frag_A[i],
                    &smem_A[cur_buf][warp_row * WM + i * WMMA_M][kk * WMMA_K],
                    BK + 8);
            }
            // Load B fragments: 2 col tiles
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                wmma::load_matrix_sync(frag_B[j],
                    &smem_B[cur_buf][kk * WMMA_K][warp_col * WN + j * WMMA_N],
                    BN + 8);
            }
            // MMA
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int j = 0; j < 2; j++)
                    wmma::mma_sync(acc[i][j], frag_A[i], frag_B[j], acc[i][j]);
        }

        __syncthreads();
    }

    // Store results
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            int out_row = warp_out_row + i * WMMA_M;
            int out_col = warp_out_col + j * WMMA_N;
            if (out_row < M && out_col < N) {
                wmma::store_matrix_sync(
                    &C[out_row * N + out_col],
                    acc[i][j],
                    N,
                    wmma::mem_row_major);
            }
        }
    }
}

// ============================================================
// Fallback: simple tiled SGEMM for correctness
// ============================================================
#define TILE 32

__global__ void sgemm_tiled_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ float smA[TILE][TILE + 1];
    __shared__ float smB[TILE][TILE + 1];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;

    float sum = 0.0f;
    for (int t = 0; t < (K + TILE - 1) / TILE; t++) {
        int a_col = t * TILE + threadIdx.x;
        int b_row = t * TILE + threadIdx.y;
        smA[threadIdx.y][threadIdx.x] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        smB[threadIdx.y][threadIdx.x] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TILE; k++)
            sum += smA[threadIdx.y][k] * smB[k][threadIdx.x];
        __syncthreads();
    }
    if (row < M && col < N)
        C[row * N + col] = sum;
}

// ============================================================
// Forward function
// ============================================================
torch::Tensor forward(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(a.dtype() == torch::kFloat32 && b.dtype() == torch::kFloat32, "Inputs must be float32");

    int M = a.size(0);
    int K = a.size(1);
    int N = b.size(1);

    auto c = torch::empty({M, N}, a.options());

    // Convert to half for WMMA kernel
    auto a_half = a.to(torch::kFloat16);
    auto b_half = b.to(torch::kFloat16);

    // Grid dimensions for WMMA kernel
    dim3 block(NUM_THREADS);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);

    wmma_matmul_kernel<<<grid, block>>>(
        reinterpret_cast<const __half*>(a_half.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(b_half.data_ptr<at::Half>()),
        c.data_ptr<float>(),
        M, N, K
    );

    return c;
}
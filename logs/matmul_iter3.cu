需要更激進的優化。使用更大的 register blocking、向量化 float4 載入、以及優化 shared memory 佈局來提升計算密度。

```cuda
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

// ============================================================
// High-performance float32 GEMM
// Key optimizations:
// - BM=128, BN=128, BK=16 block tile
// - TM=8, TN=8 register tile per thread (256 threads, each 8x8 outputs)
// - float4 vectorized loads from global memory
// - Transposed smA layout to avoid bank conflicts on read
// - Double buffering to hide memory latency
// - __ldg() for read-only cache
// ============================================================

// Block tile
#define BM 128
#define BN 128
#define BK 16

// Thread tile
#define TM 8
#define TN 8

#define THREADS_M (BM / TM)   // 16
#define THREADS_N (BN / TN)   // 16
#define NUM_THREADS (THREADS_M * THREADS_N)  // 256

// smA stored as [BK][BM] => when reading smA[k][tr*TM+i], stride=1 in BM dim
// smB stored as [BK][BN] => when reading smB[k][tc*TN+j], stride=1 in BN dim
// Pad to avoid bank conflicts (32 banks, float = 4 bytes, 32 floats per bank row)
// BM=128 floats -> 128/32=4 way conflict free but add padding anyway
// BN=128 same
// Use +4 padding

__global__ __launch_bounds__(256, 3)
void sgemm_128x128x16(
    const float* __restrict__ A,  // [M, K]
    const float* __restrict__ B,  // [K, N]
    float* __restrict__ C,        // [M, N]
    int M, int N, int K)
{
    // Block origin
    int bm = blockIdx.y * BM;
    int bn = blockIdx.x * BN;

    // Thread position within block
    int tid = threadIdx.x;
    int tr  = tid / THREADS_N;   // row thread index [0,16)
    int tc  = tid % THREADS_N;   // col thread index [0,16)

    // -------------------------------------------------------------------
    // Shared memory layout:
    //   smA[2][BK][BM] : A tile, stored col-of-A as rows for coalesced write
    //   smB[2][BK][BN] : B tile
    // Padding +8 avoids bank conflicts during compute phase
    // -------------------------------------------------------------------
    __shared__ float smA[2][BK][BM + 8];
    __shared__ float smB[2][BK][BN + 8];

    // Accumulators in registers
    float rc[TM][TN] = {};
    float ra[TM], rb[TN];

    // -------------------------------------------------------------------
    // Loading pattern:
    // A tile: BM*BK = 128*16 = 2048 floats, 256 threads => 8 floats each
    //   Use float4: 2 float4 loads per thread
    //   Thread tid loads rows: A[(bm + load_row)][k_start + load_col]
    //   We want smA[k][m] = A[bm+m][k_start+k]
    //   Strategy: each thread loads 4 consecutive M values, 2 K values
    //   tid -> (m_group, k_group):
    //     float4 load: 4 floats along M, so 128/4=32 groups in M
    //     we have 256 threads covering 32 M-groups * 8 K-rows = 256 ✓
    //
    // For A (row-major [M,K]):
    //   Load 128 rows x 16 cols = 2048 floats
    //   Each thread: 2 float4 (= 8 floats), loading along M with stride
    //   a_tid_row = tid / 4  [0,64)  -> maps to m offset (groups of 2)
    //   a_tid_col = tid % 4  [0,4)   -> float4 lane (4 floats along M? no)
    //
    // Simpler: treat as 2048/4=512 float4 transactions / 256 threads = 2 per thread
    // Each float4 loads 4 consecutive floats.
    // For A stored [M,K], 4 consecutive floats = 4 consecutive K values (same row)
    // But BK=16, so a row of the A-tile has 16 K values = 4 float4s
    // 128 rows * 4 float4s/row = 512 float4s / 256 threads = 2 float4s per thread
    // Thread tid:
    //   float4 index 0: tile_linear = 2*tid+0 -> row_in_tile = (2*tid)/4, col4 = (2*tid)%4
    //   float4 index 1: tile_linear = 2*tid+1 -> ...
    // -------------------------------------------------------------------

    // Precompute load indices for A (stays constant, only K changes)
    // a_load: each thread loads 2 float4s from A tile
    // linear float4 index in [BM x BK/4] = [128 x 4]
    int a_f4_0 = 2 * tid + 0;
    int a_f4_1 = 2 * tid + 1;
    int a_row0 = a_f4_0 / (BK / 4);  // row in A tile [0,128)
    int a_col0 = (a_f4_0 % (BK / 4)) * 4;  // col in A tile (multiple of 4)
    int a_row1 = a_f4_1 / (BK / 4);
    int a_col1 = (a_f4_1 % (BK / 4)) * 4;

    // For B (row-major [K,N]):
    // BK x BN = 16*128 = 2048 floats, 256 threads => 2 float4 each
    // [BK x BN/4] = [16 x 32]
    int b_f4_0 = 2 * tid + 0;
    int b_f4_1 = 2 * tid + 1;
    int b_row0 = b_f4_0 / (BN / 4);
    int b_col0 = (b_f4_0 % (BN / 4)) * 4;
    int b_row1 = b_f4_1 / (BN / 4);
    int b_col1 = (b_f4_1 % (BN / 4)) * 4;

    // ---- Load first tile (kt=0) ----
    auto load_tile = [&](int buf, int k_start) {
        // Load A
        {
            int gm0 = bm + a_row0, gk0 = k_start + a_col0;
            float4 v0 = (gm0 < M && gk0 + 3 < K) ?
                *reinterpret_cast<const float4*>(&A[gm0 * K + gk0]) :
                make_float4(
                    (gm0<M && gk0<K)   ? __ldg(&A[gm0*K+gk0])   : 0.f,
                    (gm0<M && gk0+1<K) ? __ldg(&A[gm0*K+gk0+1]) : 0.f,
                    (gm0<M && gk0+2<K) ? __ldg(&A[gm0*K+gk0+2]) : 0.f,
                    (gm0<M && gk0+3<K) ? __ldg(&A[gm0*K+gk0+3]) : 0.f);
            // Store transposed: smA[k][m]
            smA[buf][a_col0 + 0][a_row0] = v0.x;
            smA[buf][a_col0 + 1][a_row0] = v0.y;
            smA[buf][a_col0 + 2][a_row0] = v0.z;
            smA[buf][a_col0 + 3][a_row0] = v0.w;

            int gm1 = bm + a_row1, gk1 = k_start + a_col1;
            float4 v1 = (gm1 < M && gk1 + 3 < K) ?
                *reinterpret_cast<const float4*>(&A[gm1 * K + gk1]) :
                make_float4(
                    (gm1<M && gk1<K)   ? __ldg(&A[gm1*K+gk1])   : 0.f,
                    (gm1<M && gk1+1<K) ? __ldg(&A[gm1*K+gk1+1]) : 0.f,
                    (gm1<M && gk1+2<K) ? __ldg(&A[gm1*K+gk1+2]) : 0.f,
                    (gm1<M && gk1+3<K) ? __ldg(&A[gm1*K+gk1+3]) : 0.f);
            smA[buf][a_col1 + 0][a_row1] = v1.x;
            smA[buf][a_col1 + 1][a_row1] = v1.y;
            smA[buf][a_col1 + 2][a_row1] = v1.z;
            smA[buf][a_col1 + 3][a_row1] = v1.w;
        }
        // Load B
        {
            int gk0 = k_start + b_row0, gn0 = bn + b_col0;
            float4 v0 = (gk0 < K && gn0 + 3 < N) ?
                *reinterpret_cast<const float4*>(&B[gk0 * N + gn0]) :
                make_float4(
                    (gk0<K && gn0<N)   ? __ldg(&B[gk0*N+gn0])   : 0.f,
                    (gk0<K && gn0+1<N) ? __ldg(&B[gk0*N+gn0+1]) : 0.f,
                    (gk0<K && gn0+2<N) ? __ldg(&B[gk0*N+gn0+2]) : 0.f,
                    (gk0<K && gn0+3<N) ? __ldg(&B[gk0*N+gn0+3]) : 0.f);
            smB[buf][b_row0][b_col0 + 0] = v0.x;
            smB[buf][b_row0][b_col0 + 1] = v0.y;
            smB[buf][b_row0][b_col0 + 2] = v0.z;
            smB[buf][b_row0][b_col0 + 3] = v0.w;

            int gk1 = k_start + b_row1, gn1 = bn + b_col1;
            float4 v1 = (gk1 < K && gn1 + 3 < N) ?
                *reinterpret_cast<const float4*>(&B[gk1 * N + gn1]) :
                make_float4(
                    (gk1<K && gn1<N)   ? __ldg(&B[gk1*N+gn1])   : 0.f,
                    (gk1<K && gn1+1<N) ? __ldg(&B[gk1*N+gn1+1]) : 0.f,
                    (gk1<K && gn1+2<N) ? __ldg(&B[gk1*N+gn1+2]) : 0.f,
                    (gk1<K && gn1+3<N) ? __ldg(&B[gk1*N+gn1+3]) : 0.f);
            smB[buf][b_row1][b_col1 + 0] = v1.x;
            smB[buf][b_row1][b_col1 + 1] = v1.y;
            smB[buf][b_row1][b_col1 + 2] = v1.z;
            smB[buf][b_row1][b_col1 + 3] = v1.w;
        }
    };

    load_tile(0, 0);
    __syncthreads();

    int num_k_tiles = (K + BK - 1) / BK;

    for (int kt = 0; kt < num_k_tiles; kt++) {
        int cur = kt & 1;
        int nxt = cur ^ 1;

        // Prefetch next tile asynchronously (before compute)
        if (kt + 1 < num_k_tiles) {
            load_tile(nxt, (kt + 1) * BK);
        }

        // Compute on current buffer
        #pragma unroll
        for (int k = 0; k < BK; k++) {
            // Load register A: smA[cur][k][tr*TM .. tr*TM+TM-1]
            #pragma unroll
            for (int i = 0; i < TM; i += 4) {
                float4 v = *reinterpret_cast<float4*>(&smA[cur][k][tr * TM + i]);
                ra[i]   = v.x; ra[i+1] = v.y; ra[i+2] = v.z; ra[i+3] = v.w;
            }
            // Load register B: smB[cur][k][tc*TN .. tc*TN+TN-1]
            #pragma unroll
            for (int j = 0; j < TN; j += 4) {
                float4 v = *reinterpret_cast<float4*>(&smB[cur][k][tc * TN + j]);
                rb[j]   = v.x; rb[j+1] = v.y; rb[j+2] = v.z; rb[j+3] = v.w;
            }
            // Outer product
            #pragma unroll
            for (int i = 0; i < TM; i++)
                #pragma unroll
                for (int j = 0; j < TN; j++)
                    rc[i][j] += ra[i] * rb[j];
        }

        __syncthreads();
    }

    // Write output using float4
    int out_row_base = bm + tr * TM;
    int out_col_base = bn + tc * TN;
    #pragma unroll
    for (int i = 0; i < TM; i++) {
        int row = out_row_base + i;
        if (row < M) {
            // TN=8, write as 2 float4s
            int col = out_col_base;
            if (col + 7 < N) {
                *reinterpret_cast<float4*>(&C[row * N + col])     = make_float4(rc[i][0], rc[i][1], rc[i][2], rc[i][3]);
                *reinterpret_cast
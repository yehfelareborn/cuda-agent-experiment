```cuda
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

// ============================================================
// High-performance float32 GEMM
// - BM=128, BN=128, BK=16 block tile
// - TM=8, TN=8 register tile per thread
// - 256 threads per block (16x16 thread grid)
// - float4 vectorized loads
// - Transposed smA to avoid bank conflicts on read
// - Double buffering
// ============================================================

#define BM 128
#define BN 128
#define BK 16
#define TM 8
#define TN 8
#define THREADS_M (BM / TM)   // 16
#define THREADS_N (BN / TN)   // 16
#define NUM_THREADS (THREADS_M * THREADS_N)  // 256

__global__ __launch_bounds__(256, 3)
void sgemm_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K)
{
    int bm = blockIdx.y * BM;
    int bn = blockIdx.x * BN;

    int tid = threadIdx.x;
    int tr  = tid / THREADS_N;
    int tc  = tid % THREADS_N;

    // smA[buf][k][m]: transposed A tile, access smA[buf][k][tr*TM+i] is sequential
    // smB[buf][k][n]: B tile, access smB[buf][k][tc*TN+j] is sequential
    // Padding +8 to avoid 32-bank conflicts
    __shared__ float smA[2][BK][BM + 8];
    __shared__ float smB[2][BK][BN + 8];

    float rc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; i++)
        #pragma unroll
        for (int j = 0; j < TN; j++)
            rc[i][j] = 0.f;

    float ra[TM];
    float rb[TN];

    // ---- Loading indices ----
    // A tile: BM x BK = 128 x 16 = 2048 floats
    // 256 threads, each loads 8 floats = 2 float4
    // Treat as 512 float4 in [BM][BK/4] = [128][4]
    // float4 i: row = i / 4, col4 = i % 4  => col_start = col4*4
    int a_f4_0 = 2 * tid;
    int a_f4_1 = 2 * tid + 1;
    int a_row0 = a_f4_0 / (BK / 4);
    int a_kcol0 = (a_f4_0 % (BK / 4)) * 4;
    int a_row1 = a_f4_1 / (BK / 4);
    int a_kcol1 = (a_f4_1 % (BK / 4)) * 4;

    // B tile: BK x BN = 16 x 128 = 2048 floats
    // Each thread loads 2 float4, treat as [BK][BN/4] = [16][32]
    int b_f4_0 = 2 * tid;
    int b_f4_1 = 2 * tid + 1;
    int b_row0 = b_f4_0 / (BN / 4);
    int b_ncol0 = (b_f4_0 % (BN / 4)) * 4;
    int b_row1 = b_f4_1 / (BN / 4);
    int b_ncol1 = (b_f4_1 % (BN / 4)) * 4;

    // ---- Helper: load one tile into shared memory ----
    // Inlined as lambda-like macro to avoid function call overhead
    // We'll just duplicate the code for buf selection

    // Load tile 0
    {
        int k_start = 0;
        // A
        {
            int gm = bm + a_row0;
            int gk = k_start + a_kcol0;
            float4 v;
            if (gm < M && gk + 3 < K) {
                v = *reinterpret_cast<const float4*>(&A[gm * K + gk]);
            } else {
                v.x = (gm < M && gk     < K) ? __ldg(&A[gm*K + gk    ]) : 0.f;
                v.y = (gm < M && gk + 1 < K) ? __ldg(&A[gm*K + gk + 1]) : 0.f;
                v.z = (gm < M && gk + 2 < K) ? __ldg(&A[gm*K + gk + 2]) : 0.f;
                v.w = (gm < M && gk + 3 < K) ? __ldg(&A[gm*K + gk + 3]) : 0.f;
            }
            smA[0][a_kcol0    ][a_row0] = v.x;
            smA[0][a_kcol0 + 1][a_row0] = v.y;
            smA[0][a_kcol0 + 2][a_row0] = v.z;
            smA[0][a_kcol0 + 3][a_row0] = v.w;
        }
        {
            int gm = bm + a_row1;
            int gk = k_start + a_kcol1;
            float4 v;
            if (gm < M && gk + 3 < K) {
                v = *reinterpret_cast<const float4*>(&A[gm * K + gk]);
            } else {
                v.x = (gm < M && gk     < K) ? __ldg(&A[gm*K + gk    ]) : 0.f;
                v.y = (gm < M && gk + 1 < K) ? __ldg(&A[gm*K + gk + 1]) : 0.f;
                v.z = (gm < M && gk + 2 < K) ? __ldg(&A[gm*K + gk + 2]) : 0.f;
                v.w = (gm < M && gk + 3 < K) ? __ldg(&A[gm*K + gk + 3]) : 0.f;
            }
            smA[0][a_kcol1    ][a_row1] = v.x;
            smA[0][a_kcol1 + 1][a_row1] = v.y;
            smA[0][a_kcol1 + 2][a_row1] = v.z;
            smA[0][a_kcol1 + 3][a_row1] = v.w;
        }
        // B
        {
            int gk = k_start + b_row0;
            int gn = bn + b_ncol0;
            float4 v;
            if (gk < K && gn + 3 < N) {
                v = *reinterpret_cast<const float4*>(&B[gk * N + gn]);
            } else {
                v.x = (gk < K && gn     < N) ? __ldg(&B[gk*N + gn    ]) : 0.f;
                v.y = (gk < K && gn + 1 < N) ? __ldg(&B[gk*N + gn + 1]) : 0.f;
                v.z = (gk < K && gn + 2 < N) ? __ldg(&B[gk*N + gn + 2]) : 0.f;
                v.w = (gk < K && gn + 3 < N) ? __ldg(&B[gk*N + gn + 3]) : 0.f;
            }
            smB[0][b_row0][b_ncol0    ] = v.x;
            smB[0][b_row0][b_ncol0 + 1] = v.y;
            smB[0][b_row0][b_ncol0 + 2] = v.z;
            smB[0][b_row0][b_ncol0 + 3] = v.w;
        }
        {
            int gk = k_start + b_row1;
            int gn = bn + b_ncol1;
            float4 v;
            if (gk < K && gn + 3 < N) {
                v = *reinterpret_cast<const float4*>(&B[gk * N + gn]);
            } else {
                v.x = (gk < K && gn     < N) ? __ldg(&B[gk*N + gn    ]) : 0.f;
                v.y = (gk < K && gn + 1 < N) ? __ldg(&B[gk*N + gn + 1]) : 0.f;
                v.z = (gk < K && gn + 2 < N) ? __ldg(&B[gk*N + gn + 2]) : 0.f;
                v.w = (gk < K && gn + 3 < N) ? __ldg(&B[gk*N + gn + 3]) : 0.f;
            }
            smB[0][b_row1][b_ncol1    ] = v.x;
            smB[0][b_row1][b_ncol1 + 1] = v.y;
            smB[0][b_row1][b_ncol1 + 2] = v.z;
            smB[0][b_row1][b_ncol1 + 3] = v.w;
        }
    }
    __syncthreads();

    int num_k_tiles = (K + BK - 1) / BK;

    for (int kt = 0; kt < num_k_tiles; kt++) {
        int cur = kt & 1;
        int nxt = cur ^ 1;

        // Prefetch next tile
        if (kt + 1 < num_k_tiles) {
            int k_start = (kt + 1) * BK;
            // A
            {
                int gm = bm + a_row0;
                int gk = k_start + a_kcol0;
                float4 v;
                if (gm < M && gk + 3 < K) {
                    v = *reinterpret_cast<const float4*>(&A[gm * K + gk]);
                } else {
                    v.x = (gm < M && gk     < K) ? __ldg(&A[gm*K + gk    ]) : 0.f;
                    v.y = (gm < M && gk + 1 < K) ? __ldg(&A[gm*K + gk + 1]) : 0.f;
                    v.z = (gm < M && gk + 2 < K) ? __ldg(&A[gm*K + gk + 2]) : 0.f;
                    v.w = (gm < M && gk + 3 < K) ? __ldg(&A[gm*K + gk + 3]) : 0.f;
                }
                smA[nxt][a_kcol0    ][a_row0] = v.x;
                smA[nxt][a_kcol0 + 1][a_row0] = v.y;
                smA[nxt][a_kcol0 + 2][a_row0] = v.z;
                smA[nxt][a_kcol0 + 3][a_row0] = v.w;
            }
            {
                int gm = bm + a_row1;
                int gk = k_start + a_kcol1;
                float4 v;
                if (gm < M && gk + 3 < K) {
                    v = *reinterpret_cast<const float4*>(&A[gm * K + gk]);
                } else {
                    v.x = (gm < M && gk     < K) ? __ldg(&A[gm*K + gk    ]) : 0.f;
                    v.y = (gm < M && gk + 1 < K) ? __ldg(&A[gm*K + gk + 1]) : 0.f;
                    v.z = (gm < M && gk + 2 < K) ? __ldg(&A[gm*K + gk + 2]) : 0.f;
                    v.w = (gm < M && gk + 3 < K) ? __ldg(&A[gm*K + gk + 3]) : 0.f;
                }
                smA[nxt][a_kcol1    ][a_row1] = v.x;
                smA[nxt][a_kcol1 + 1][a_row1] = v.y;
                smA[nxt][a_kcol1 + 2][a_row1] = v.z;
                smA[nxt][a_kcol1 + 3][a_row1] = v.w;
            }
            // B
            {
                int gk = k_start + b_row0;
                int gn = bn + b_ncol0;
                float4 v;
                if (gk < K && gn + 3 < N) {
                    v = *reinterpret_cast<const float4*>(&B[gk * N + gn]);
                } else {
                    v.x = (gk < K && gn     < N) ? __ldg(&B[gk*N + gn    ]) : 0.f;
                    v.y = (gk < K && gn + 1 < N) ? __ldg(&B[gk*N + gn + 1]) : 0.f;
                    v.z = (gk < K && gn + 2 < N) ? __ldg(&B[gk*N + gn + 2]) : 0.f;
                    v.w = (gk < K && gn + 3 < N) ? __ldg(&B[gk*N + gn + 3]) : 0.f;
                }
                smB[nxt][b_row0][b_ncol0    ] = v.x;
                smB[nxt][b_row0][b_ncol0 + 1] = v.y;
                smB[nxt][b_row0][b_ncol0 + 2] = v.z;
                smB[nxt][b_row0][b_ncol0 + 3] = v.w;
            }
            {
                int gk = k_start + b_row1;
                int gn = bn + b_ncol1;
                float4 v;
                if (gk < K && gn + 3 < N) {
                    v = *reinterpret_cast<const float4*>(&B[gk * N + gn]);
                } else {
                    v.x = (gk < K && gn     < N) ? __ldg(&B[gk*N + gn    ]) : 0.f;
                    v.y = (gk < K && gn + 1 < N) ? __ldg(&B[gk*N + gn + 1
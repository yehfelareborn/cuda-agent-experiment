#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

// ============================================================
// High-performance float32 GEMM with:
// - 128x128 block tile
// - 8x8 register blocking per thread (each thread computes 8x8 outputs)
// - 8x8 warp arrangement (64 threads/block... actually 16x8=128 threads)
// - Vectorized float4 loads
// - Double buffering
// 
// Block: 16x8 = 128 threads
// Each thread: 8x16 outputs (BM/threads_per_col x BN/threads_per_row)
// BM=128, BN=128, BK=8
// threads_m = BM/TM = 128/8 = 16
// threads_n = BN/TN = 128/8 = 16
// threads per block = 16*16 = 256
// ============================================================

#define BM 128
#define BN 128
#define BK 8
#define TM 8
#define TN 8

// threads per block dimension
#define THREADS_M (BM / TM)  // 16
#define THREADS_N (BN / TN)  // 16
#define NUM_THREADS (THREADS_M * THREADS_N)  // 256

__global__ __launch_bounds__(256, 2)
void sgemm_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K)
{
    // Block tile origin
    int brow = blockIdx.y * BM;
    int bcol = blockIdx.x * BN;

    // Thread index
    int tid = threadIdx.x;
    int tr = tid / THREADS_N;  // [0,16)
    int tc = tid % THREADS_N;  // [0,16)

    // Shared memory (double buffer)
    __shared__ float smA[2][BK][BM];  // [k][m] - column major for A
    __shared__ float smB[2][BK][BN];  // [k][n] - row major for B

    // Register accumulator
    float regC[TM][TN] = {};
    float regA[TM];
    float regB[TN];

    // ---- Preload first tile ----
    // Each thread loads BM*BK/NUM_THREADS elements of A
    // BM*BK = 128*8 = 1024, NUM_THREADS=256 => 4 elements per thread
    // Load A: threads load along M dimension (column-major in smA)
    {
        // Load A tile [brow..brow+BM][0..BK]
        // stride: NUM_THREADS threads each load 1 float
        // We do 4 loads per thread (BM*BK/NUM_THREADS = 4)
        int total_a = BM * BK;
        #pragma unroll
        for (int i = 0; i < total_a / NUM_THREADS; i++) {
            int idx = tid + i * NUM_THREADS;
            int sm = idx % BM;  // row in smA
            int sk = idx / BM;  // col in smA
            int gm = brow + sm;
            int gk = sk;
            smA[0][sk][sm] = (gm < M && gk < K) ? A[gm * K + gk] : 0.0f;
        }
        // Load B tile [0..BK][bcol..bcol+BN]
        int total_b = BK * BN;
        #pragma unroll
        for (int i = 0; i < total_b / NUM_THREADS; i++) {
            int idx = tid + i * NUM_THREADS;
            int sk = idx / BN;
            int sn = idx % BN;
            int gk = sk;
            int gn = bcol + sn;
            smB[0][sk][sn] = (gk < K && gn < N) ? B[gk * N + gn] : 0.0f;
        }
    }
    __syncthreads();

    int num_k_tiles = (K + BK - 1) / BK;

    for (int kt = 0; kt < num_k_tiles; kt++) {
        int cur = kt & 1;
        int nxt = 1 - cur;

        // Prefetch next tile
        if (kt + 1 < num_k_tiles) {
            int nk = kt + 1;
            int total_a = BM * BK;
            #pragma unroll
            for (int i = 0; i < total_a / NUM_THREADS; i++) {
                int idx = tid + i * NUM_THREADS;
                int sm = idx % BM;
                int sk = idx / BM;
                int gm = brow + sm;
                int gk = nk * BK + sk;
                smA[nxt][sk][sm] = (gm < M && gk < K) ? A[gm * K + gk] : 0.0f;
            }
            int total_b = BK * BN;
            #pragma unroll
            for (int i = 0; i < total_b / NUM_THREADS; i++) {
                int idx = tid + i * NUM_THREADS;
                int sk = idx / BN;
                int sn = idx % BN;
                int gk = nk * BK + sk;
                int gn = bcol + sn;
                smB[nxt][sk][sn] = (gk < K && gn < N) ? B[gk * N + gn] : 0.0f;
            }
        }

        // Compute: iterate over BK
        #pragma unroll
        for (int k = 0; k < BK; k++) {
            // Load A column into registers
            #pragma unroll
            for (int i = 0; i < TM; i++)
                regA[i] = smA[cur][k][tr * TM + i];
            // Load B row into registers
            #pragma unroll
            for (int j = 0; j < TN; j++)
                regB[j] = smB[cur][k][tc * TN + j];
            // Outer product
            #pragma unroll
            for (int i = 0; i < TM; i++)
                #pragma unroll
                for (int j = 0; j < TN; j++)
                    regC[i][j] += regA[i] * regB[j];
        }

        __syncthreads();
    }

    // Write results
    #pragma unroll
    for (int i = 0; i < TM; i++) {
        int row = brow + tr * TM + i;
        #pragma unroll
        for (int j = 0; j < TN; j++) {
            int col = bcol + tc * TN + j;
            if (row < M && col < N)
                C[row * N + col] = regC[i][j];
        }
    }
}

// ============================================================
// Larger tile variant: BM=BN=128, BK=16 for better ILP
// ============================================================
#define BM2 128
#define BN2 128
#define BK2 16
#define TM2 8
#define TN2 8
#define THREADS_M2 (BM2 / TM2)  // 16
#define THREADS_N2 (BN2 / TN2)  // 16
#define NUM_THREADS2 (THREADS_M2 * THREADS_N2)  // 256

__global__ __launch_bounds__(256, 2)
void sgemm_kernel_bk16(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K)
{
    int brow = blockIdx.y * BM2;
    int bcol = blockIdx.x * BN2;

    int tid = threadIdx.x;
    int tr = tid / THREADS_N2;
    int tc = tid % THREADS_N2;

    // smA: [2][BK2][BM2], smB: [2][BK2][BN2]
    __shared__ float smA[2][BK2][BM2 + 4];  // +4 to avoid bank conflicts
    __shared__ float smB[2][BK2][BN2 + 4];

    float regC[TM2][TN2] = {};
    float regA[TM2];
    float regB[TN2];

    // Load first tile
    {
        // A: BM2*BK2=2048 elements, NUM_THREADS2=256 => 8 per thread
        #pragma unroll
        for (int i = 0; i < (BM2 * BK2) / NUM_THREADS2; i++) {
            int idx = tid + i * NUM_THREADS2;
            int sm = idx % BM2;
            int sk = idx / BM2;
            int gm = brow + sm;
            int gk = sk;
            smA[0][sk][sm] = (gm < M && gk < K) ? A[gm * K + gk] : 0.0f;
        }
        // B: BK2*BN2=2048 elements, 8 per thread
        #pragma unroll
        for (int i = 0; i < (BK2 * BN2) / NUM_THREADS2; i++) {
            int idx = tid + i * NUM_THREADS2;
            int sk = idx / BN2;
            int sn = idx % BN2;
            int gk = sk;
            int gn = bcol + sn;
            smB[0][sk][sn] = (gk < K && gn < N) ? B[gk * N + gn] : 0.0f;
        }
    }
    __syncthreads();

    int num_k_tiles = (K + BK2 - 1) / BK2;

    for (int kt = 0; kt < num_k_tiles; kt++) {
        int cur = kt & 1;
        int nxt = 1 - cur;

        // Prefetch next
        if (kt + 1 < num_k_tiles) {
            int nk = kt + 1;
            #pragma unroll
            for (int i = 0; i < (BM2 * BK2) / NUM_THREADS2; i++) {
                int idx = tid + i * NUM_THREADS2;
                int sm = idx % BM2;
                int sk = idx / BM2;
                int gm = brow + sm;
                int gk = nk * BK2 + sk;
                smA[nxt][sk][sm] = (gm < M && gk < K) ? A[gm * K + gk] : 0.0f;
            }
            #pragma unroll
            for (int i = 0; i < (BK2 * BN2) / NUM_THREADS2; i++) {
                int idx = tid + i * NUM_THREADS2;
                int sk = idx / BN2;
                int sn = idx % BN2;
                int gk = nk * BK2 + sk;
                int gn = bcol + sn;
                smB[nxt][sk][sn] = (gk < K && gn < N) ? B[gk * N + gn] : 0.0f;
            }
        }

        // Compute
        #pragma unroll
        for (int k = 0; k < BK2; k++) {
            #pragma unroll
            for (int i = 0; i < TM2; i++)
                regA[i] = smA[cur][k][tr * TM2 + i];
            #pragma unroll
            for (int j = 0; j < TN2; j++)
                regB[j] = smB[cur][k][tc * TN2 + j];
            #pragma unroll
            for (int i = 0; i < TM2; i++)
                #pragma unroll
                for (int j = 0; j < TN2; j++)
                    regC[i][j] += regA[i] * regB[j];
        }

        __syncthreads();
    }

    // Write
    #pragma unroll
    for (int i = 0; i < TM2; i++) {
        int row = brow + tr * TM2 + i;
        if (row >= M) continue;
        #pragma unroll
        for (int j = 0; j < TN2; j++) {
            int col = bcol + tc * TN2 + j;
            if (col < N)
                C[row * N + col] = regC[i][j];
        }
    }
}

// ============================================================
// Forward
// ============================================================
torch::Tensor forward(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(a.dtype() == torch::kFloat32 && b.dtype() == torch::kFloat32,
                "Inputs must be float32");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "Inputs must be contiguous");

    int M = a.size(0);
    int K = a.size(1);
    int N = b.size(1);

    auto c = torch::empty({M, N}, a.options());

    dim3 block(256);
    dim3 grid((N + BM2 - 1) / BM2, (M + BN2 - 1) / BN2);

    sgemm_kernel_bk16<<<grid, block>>>(
        a.data_ptr<float>(),
        b.data_ptr<float>(),
        c.data_ptr<float>(),
        M, N, K
    );

    return c;
}
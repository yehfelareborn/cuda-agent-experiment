#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

// ============================================================
// Float32 GEMM with:
//   BM=128, BN=128, BK=16 block tile
//   TM=8, TN=8 register tile per thread
//   256 threads per block (16x16)
//   float4 vectorized loads from global memory
//   Transposed smA layout to avoid bank conflicts
//   Double buffering to overlap load and compute
// ============================================================

#define BM 128
#define BN 128
#define BK 16
#define TM 8
#define TN 8
#define THREADS_M (BM / TM)
#define THREADS_N (BN / TN)
#define NTHREADS  (THREADS_M * THREADS_N)

// smA[buf][k][m]: store A transposed so reads are sequential
// smB[buf][k][n]: normal layout
// Pad inner dim by 4 to avoid 32-bank conflicts
__global__ __launch_bounds__(256, 3)
void sgemm_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float*       __restrict__ C,
    int M, int N, int K)
{
    // Block tile origin
    int bm = blockIdx.y * BM;
    int bn = blockIdx.x * BN;

    int tid = threadIdx.x;
    int tr  = tid / THREADS_N;  // [0,16)
    int tc  = tid % THREADS_N;  // [0,16)

    __shared__ float smA[2][BK][BM + 4];
    __shared__ float smB[2][BK][BN + 4];

    // Accumulators
    float rc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; i++)
        #pragma unroll
        for (int j = 0; j < TN; j++)
            rc[i][j] = 0.f;

    float ra[TM], rb[TN];

    // ----------------------------------------------------------------
    // Load indices for A tile: BM x BK = 128x16 = 2048 floats
    // 256 threads x 2 float4 each = 2048 floats
    // Map: treat tile as [BM][BK/4] = [128][4] grid of float4
    // float4 id: a_f4_0 = 2*tid, a_f4_1 = 2*tid+1
    // row in tile = id / 4, col4 = (id % 4)*4
    // ----------------------------------------------------------------
    int a_f4_0  = 2 * tid;
    int a_f4_1  = 2 * tid + 1;
    int a_row0  = a_f4_0 / (BK / 4);
    int a_koff0 = (a_f4_0 % (BK / 4)) * 4;
    int a_row1  = a_f4_1 / (BK / 4);
    int a_koff1 = (a_f4_1 % (BK / 4)) * 4;

    // Load indices for B tile: BK x BN = 16x128 = 2048 floats
    // Treat tile as [BK][BN/4] = [16][32] grid of float4
    int b_f4_0  = 2 * tid;
    int b_f4_1  = 2 * tid + 1;
    int b_row0  = b_f4_0 / (BN / 4);
    int b_noff0 = (b_f4_0 % (BN / 4)) * 4;
    int b_row1  = b_f4_1 / (BN / 4);
    int b_noff1 = (b_f4_1 % (BN / 4)) * 4;

    // ----------------------------------------------------------------
    // Helper: load one A float4 into smA (transposed)
    // ----------------------------------------------------------------
#define LOAD_A(buf, kbase, f4id, arow, akoff)                              \
    {                                                                       \
        int _gm = bm + (arow);                                             \
        int _gk = (kbase) + (akoff);                                       \
        float4 _v;                                                          \
        if (_gm < M && _gk + 3 < K) {                                      \
            _v = *reinterpret_cast<const float4*>(&A[_gm * K + _gk]);      \
        } else {                                                            \
            _v.x = (_gm < M && _gk     < K) ? A[_gm*K + _gk    ] : 0.f;  \
            _v.y = (_gm < M && _gk + 1 < K) ? A[_gm*K + _gk + 1] : 0.f;  \
            _v.z = (_gm < M && _gk + 2 < K) ? A[_gm*K + _gk + 2] : 0.f;  \
            _v.w = (_gm < M && _gk + 3 < K) ? A[_gm*K + _gk + 3] : 0.f;  \
        }                                                                   \
        smA[(buf)][(akoff)    ][(arow)] = _v.x;                            \
        smA[(buf)][(akoff) + 1][(arow)] = _v.y;                            \
        smA[(buf)][(akoff) + 2][(arow)] = _v.z;                            \
        smA[(buf)][(akoff) + 3][(arow)] = _v.w;                            \
    }

#define LOAD_B(buf, kbase, brow, bnoff)                                    \
    {                                                                       \
        int _gk = (kbase) + (brow);                                        \
        int _gn = bn + (bnoff);                                            \
        float4 _v;                                                          \
        if (_gk < K && _gn + 3 < N) {                                      \
            _v = *reinterpret_cast<const float4*>(&B[_gk * N + _gn]);      \
        } else {                                                            \
            _v.x = (_gk < K && _gn     < N) ? B[_gk*N + _gn    ] : 0.f;  \
            _v.y = (_gk < K && _gn + 1 < N) ? B[_gk*N + _gn + 1] : 0.f;  \
            _v.z = (_gk < K && _gn + 2 < N) ? B[_gk*N + _gn + 2] : 0.f;  \
            _v.w = (_gk < K && _gn + 3 < N) ? B[_gk*N + _gn + 3] : 0.f;  \
        }                                                                   \
        smB[(buf)][(brow)][(bnoff)    ] = _v.x;                            \
        smB[(buf)][(brow)][(bnoff) + 1] = _v.y;                            \
        smB[(buf)][(brow)][(bnoff) + 2] = _v.z;                            \
        smB[(buf)][(brow)][(bnoff) + 3] = _v.w;                            \
    }

    // Load first tile into buffer 0
    LOAD_A(0, 0, a_f4_0, a_row0, a_koff0)
    LOAD_A(0, 0, a_f4_1, a_row1, a_koff1)
    LOAD_B(0, 0, b_row0, b_noff0)
    LOAD_B(0, 0, b_row1, b_noff1)
    __syncthreads();

    int num_k_tiles = (K + BK - 1) / BK;

    for (int kt = 0; kt < num_k_tiles; kt++) {
        int cur = kt & 1;
        int nxt = cur ^ 1;

        // Prefetch next tile while computing current
        if (kt + 1 < num_k_tiles) {
            int kbase = (kt + 1) * BK;
            LOAD_A(nxt, kbase, a_f4_0, a_row0, a_koff0)
            LOAD_A(nxt, kbase, a_f4_1, a_row1, a_koff1)
            LOAD_B(nxt, kbase, b_row0, b_noff0)
            LOAD_B(nxt, kbase, b_row1, b_noff1)
        }

        // Compute tile: each thread accumulates TM x TN outputs
        #pragma unroll
        for (int k = 0; k < BK; k++) {
            // Load TM elements of A from smA[cur][k][tr*TM..tr*TM+TM-1]
            // TM=8, load as 2 float4
            float4 va0 = *reinterpret_cast<float4*>(&smA[cur][k][tr * TM    ]);
            float4 va1 = *reinterpret_cast<float4*>(&smA[cur][k][tr * TM + 4]);
            ra[0] = va0.x; ra[1] = va0.y; ra[2] = va0.z; ra[3] = va0.w;
            ra[4] = va1.x; ra[5] = va1.y; ra[6] = va1.z; ra[7] = va1.w;

            // Load TN elements of B from smB[cur][k][tc*TN..tc*TN+TN-1]
            float4 vb0 = *reinterpret_cast<float4*>(&smB[cur][k][tc * TN    ]);
            float4 vb1 = *reinterpret_cast<float4*>(&smB[cur][k][tc * TN + 4]);
            rb[0] = vb0.x; rb[1] = vb0.y; rb[2] = vb0.z; rb[3] = vb0.w;
            rb[4] = vb1.x; rb[5] = vb1.y; rb[6] = vb1.z; rb[7] = vb1.w;

            // Outer product
            #pragma unroll
            for (int i = 0; i < TM; i++)
                #pragma unroll
                for (int j = 0; j < TN; j++)
                    rc[i][j] += ra[i] * rb[j];
        }

        __syncthreads();
    }

#undef LOAD_A
#undef LOAD_B

    // Write output: each thread writes TM x TN elements
    int row_base = bm + tr * TM;
    int col_base = bn + tc * TN;

    #pragma unroll
    for (int i = 0; i < TM; i++) {
        int row = row_base + i;
        if (row >= M) continue;
        int col = col_base;
        // Write 8 floats as 2 x float4
        if (col + 7 < N) {
            *reinterpret_cast<float4*>(&C[row * N + col    ]) =
                make_float4(rc[i][0], rc[i][1], rc[i][2], rc[i][3]);
            *reinterpret_cast<float4*>(&C[row * N + col + 4]) =
                make_float4(rc[i][4], rc[i][5], rc[i][6], rc[i][7]);
        } else {
            #pragma unroll
            for (int j = 0; j < TN; j++)
                if (col + j < N)
                    C[row * N + col + j] = rc[i][j];
        }
    }
}

// ============================================================
torch::Tensor forward(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(a.dtype() == torch::kFloat32 && b.dtype() == torch::kFloat32,
                "Inputs must be float32");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(),
                "Inputs must be contiguous");

    int M = a.size(0);
    int K = a.size(1);
    int N = b.size(1);

    auto c = torch::empty({M, N}, a.options());

    dim3 block(NTHREADS);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);

    sgemm_kernel<<<grid, block>>>(
        a.data_ptr<float>(),
        b.data_ptr<float>(),
        c.data_ptr<float>(),
        M, N, K
    );

    return c;
}
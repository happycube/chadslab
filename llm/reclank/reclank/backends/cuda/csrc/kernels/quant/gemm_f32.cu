#include "rc_all.cuh"
/* The tile of rows r0 .. r0 + KF_BM - 1 and tokens j0 .. j0 + BN - 1: W rows of rb bytes (rows x cols), X t x
 * cols, O t x rows (k_kq_gemm_f, k_kq_gemm_f_n) */
template <class DQ, int BN, bool IQG>
__device__ __forceinline__ void kf_tile(const uint8_t *W, size_t rb, int rows, int cols, const float *X, int t, float *O,
                                        int r0, int j0)
{
    constexpr int KTN = BN / 16, KXL = BN * KF_BK / 256;      /* a thread's tokens; its x of a step */
    __shared__ __align__(16) float Ws[2][KF_BK][KF_LD];
    __shared__ __align__(16) float Xs[2][KF_BK][BN + 4];
    __shared__ uint64_t kf_grid[IQG ? 256 : 1];
    const int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
    if (IQG) {
        kf_grid[tid] = nm_iq2_grid[tid];
    }
    /* the loads: thread tid takes row tid % 128 (columns 8 (tid / 128) .. + 7 of each step) and token
     * tid % BN (columns KXL (tid / BN) .. + KXL - 1) */
    const int lr = tid % 128, lk = 8 * (tid / 128), xr = tid % BN, xk = KXL * (tid / BN);
    const uint8_t *wrow = r0 + lr < rows ? W + (size_t)(r0 + lr) * rb : NULL;
    const float *xrow = j0 + xr < t ? X + (size_t)(j0 + xr) * cols : NULL;
    DQ dq;
    if (wrow != NULL) {
        dq.row(wrow, cols);
    }
    typename DQ::raw wq;
    float4 xv[KXL / 4];
    auto load = [&](int k0) {
        if (wrow != NULL) {
            wq = dq.load(wrow, cols, k0 + lk);
        }
#pragma unroll
        for (int u = 0; u < KXL / 4; ++u) {
            xv[u] = xrow != NULL ? *(const float4 *)(xrow + k0 + xk + 4 * u) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    auto store = [&](int buf, int k0) {
        float wv[8];
        if (wrow != NULL) {
            dq.decode(wq, k0 + lk, kf_grid, wv);
        } else {
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                wv[u] = 0.f;
            }
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            Ws[buf][lk + u][lr] = wv[u];
        }
#pragma unroll
        for (int u = 0; u < KXL / 4; ++u) {
            Xs[buf][xk + 4 * u][xr] = xv[u].x;
            Xs[buf][xk + 4 * u + 1][xr] = xv[u].y;
            Xs[buf][xk + 4 * u + 2][xr] = xv[u].z;
            Xs[buf][xk + 4 * u + 3][xr] = xv[u].w;
        }
    };
    float acc[8][KTN];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int j = 0; j < KTN; ++j) {
            acc[i][j] = 0.f;
        }
    }
    if (IQG) {
        __syncthreads();
    }
    load(0);
    store(0, 0);
    __syncthreads();
    int buf = 0;
    for (int k0 = 0; k0 < cols; k0 += KF_BK) {
        const bool more = k0 + KF_BK < cols;
        if (more) {
            load(k0 + KF_BK);
        }
#pragma unroll
        for (int kk = 0; kk < KF_BK; ++kk) {
            const float4 a0 = *(const float4 *)&Ws[buf][kk][4 * ty], a1 = *(const float4 *)&Ws[buf][kk][64 + 4 * ty];
            const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            float b[KTN];
            const float4 b0 = *(const float4 *)&Xs[buf][kk][4 * tx];
            b[0] = b0.x; b[1] = b0.y; b[2] = b0.z; b[3] = b0.w;
            if (KTN == 8) {
                const float4 b1 = *(const float4 *)&Xs[buf][kk][64 + 4 * tx];
                b[KTN - 4] = b1.x; b[KTN - 3] = b1.y; b[KTN - 2] = b1.z; b[KTN - 1] = b1.w;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#pragma unroll
                for (int j = 0; j < KTN; ++j) {
                    acc[i][j] += a[i] * b[j];
                }
            }
        }
        if (more) {
            store(buf ^ 1, k0 + KF_BK);
            __syncthreads();
            buf ^= 1;
        }
    }
    /* O[token][row]: a thread's 4 rows a float4 */
#pragma unroll
    for (int j = 0; j < KTN; ++j) {
        const int tok = j0 + (j < 4 ? 4 * tx + j : 64 + 4 * tx + j - 4);
        if (tok >= t) {
            continue;
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = r0 + 64 * h + 4 * ty;
            float *o = O + (size_t)tok * rows + row;
            if (row + 3 < rows) {
                *(float4 *)o = make_float4(acc[4 * h][j], acc[4 * h + 1][j], acc[4 * h + 2][j], acc[4 * h + 3][j]);
            } else {
                for (int i = 0; i < 4 && row + i < rows; ++i) {
                    o[i] = acc[4 * h + i][j];
                }
            }
        }
    }
}

template <class DQ, int BN, bool IQG>
__global__ void __launch_bounds__(256, 2) k_kq_gemm_f(const uint8_t *W, size_t rb, int rows, int cols, const float *X,
                                                    int t, float *O)
{
    kf_tile<DQ, BN, IQG>(W, rb, rows, cols, X, t, O, blockIdx.x * KF_BM, blockIdx.y * BN);
}

/* k_kq_gemm_f of bt.n independent products of t tokens in one launch: block x is row block x - b0[k] of product k
 * (each tile k_kq_gemm_f's: the same bits) */
template <class DQ, int BN, bool IQG>
__global__ void __launch_bounds__(256, 2) k_kq_gemm_f_n(const kf_batch bt, int t)
{
    int k = 0;
    while (k + 1 < bt.n && (int)blockIdx.x >= bt.b0[k + 1]) {
        ++k;
    }
    kf_tile<DQ, BN, IQG>(bt.w[k], (size_t)bt.rb[k], bt.rows[k], bt.cols[k], bt.x[k], t, bt.o[k],
                         ((int)blockIdx.x - bt.b0[k]) * KF_BM, blockIdx.y * BN);
}

int kq_gemm_f_batch(int type, const kf_batch &bt, int t, cudaStream_t s)
{
    if (type != KQ_BF12 || bt.n < 1 || bt.n > KF_NB) {
        return 1;
    }
    for (int k = 0; k < bt.n; ++k) {
        if (bt.cols[k] % 32 != 0) {
            return 1;
        }
    }
    const unsigned nb = (unsigned)bt.b0[bt.n];
    if (kf_bn64((int)nb, t)) {
        k_kq_gemm_f_n<kf_bf12, 64, false><<<dim3(nb, (unsigned)((t + 63) / 64)), 256, 0, s>>>(bt, t);
    } else {
        k_kq_gemm_f_n<kf_bf12, 128, false><<<dim3(nb, (unsigned)((t + 127) / 128)), 256, 0, s>>>(bt, t);
    }
    return 0;
}

int kq_gemm_f_launch(int type, const float *x, const uint8_t *w, size_t rb, int rows, int cols, int t,
                            float *out, cudaStream_t s)
{
    if (cols % KF_BK != 0) {
        return 1;
    }
    if (type == KQ_NV4) {
        kq_gemm_f_go<kf_nv4, false>(x, w, rb, rows, cols, t, out, s);
    } else if (type == KQ_IQ2R && cols % 256 == 0) {
        kq_gemm_f_go<kf_iq2r, true>(x, w, rb, rows, cols, t, out, s);
    } else if (type == KQ_Q8_R) {
        kq_gemm_f_go<kf_q8r, false>(x, w, rb, rows, cols, t, out, s);
    } else if (type == KQ_BF12 && cols % 32 == 0) {
        kq_gemm_f_go<kf_bf12, false>(x, w, rb, rows, cols, t, out, s);
    } else {
        return 1;
    }
    return 0;
}

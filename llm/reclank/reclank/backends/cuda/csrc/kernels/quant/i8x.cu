#include "rc_all.cuh"
/* GP_KQ_LINEAR (t <= MT_MAX) with the int8 x of the scratch. FT >= 0 fixes
 * the type when the kernel compiles (KQ_Q4_0): the compiler then drops the
 * code of the other types, and the kernel takes fewer registers (the
 * general form took 92 to 110). The values are the same. */
template <int NT, int FT>
__global__ void k_kq_linear_i8(const gp_rec *r, const int64_t *e, const int8_t *xq, const float *xs)
{
    PDL_START();
    int row = blockIdx.x * KQ_RPB + threadIdx.x / 32;
    int rows = DI(6), cols = DI(7), type = FT >= 0 ? FT : DI(5), t = DI(8);
    if (row >= rows) {
        return;
    }
    const uint8_t *w = DP(const uint8_t, 4) + (size_t)row * kq_row_bytes(type, cols);
    if (NT == KQ_G8) {
        kq_row_i8_g8(type, w, DP(const float, 3), xq, xs, cols, t, DP(float, 9) + row,
                     (size_t)rows);
    } else if (NT == 0) {
        kq_row_i8_g(type, w, DP(const float, 3), xq, xs, cols, t, DP(float, 9) + row,
                    (size_t)rows);
    } else {
        kq_row_i8_t<NT == 0 ? 1 : NT>(type, w, DP(const float, 3), xq, xs, cols, t,
                                       DP(float, 9) + row, (size_t)rows);
    }
}

/* GP_KQ_MULTI of the gate and the up matrix (the same rows), and the
 * GP_GELU_MUL_ROWS after it, in one kernel: out[j][r] = gelu(g) u, as
 * k_gelu_mul_rows. The lanes 0 to 15 of warp r take row r of the gate, the
 * lanes 16 to 31 row r of the up matrix (kq_rows_i8 HALF); the two halves
 * read the same x. NT 0: a group (the counts 1 to KQ_NT, as kq_row_i8_g);
 * KQ_G8: a group of 5 to 8 in one part. */
template <int NT, int FT>
__global__ void k_kq_glu_i8(const gp_rec *r, const int64_t *e, const int8_t *xq, const float *xs,
                            float *out)
{
    PDL_START();
    int row = blockIdx.x * KQ_RPB + threadIdx.x / 32, hs = (threadIdx.x / 16) % 2;
    int cols = DI(1), t = DI(2), rows = DI(6);
    if (row >= rows) {
        return;
    }
    int type = FT >= 0 ? FT : DI(5 + 4 * hs);
    const uint8_t *w = DP(const uint8_t, 4 + 4 * hs) + (size_t)row * kq_row_bytes(type, cols);
    const float *x = DP(const float, 0);
    for (int j0 = 0; j0 < t; j0 += (NT == 0 ? KQ_NT : NT)) {
        float res[KQ_G8];
        int n = t - j0 < (NT == 0 ? KQ_NT : NT) ? t - j0 : (NT == 0 ? KQ_NT : NT);
        const float *xj = x + (size_t)j0 * cols;
        const int8_t *qj = xq + (size_t)j0 * cols;
        const float *sj = xs + (size_t)j0 * (cols / 32);
        if (NT == KQ_G8) {
            kq_rows_i8_n<5, KQ_G8, true>(n, type, w, xj, qj, sj, cols, res);
        } else if (NT == 1 || n == 1) {
            kq_rows_i8<1, true>(type, w, xj, qj, sj, cols, 1, res);
        } else if (n == 2) {
            kq_rows_i8<2, true>(type, w, xj, qj, sj, cols, 2, res);
        } else if (n == 3) {
            kq_rows_i8<3, true>(type, w, xj, qj, sj, cols, 3, res);
        } else {
            kq_rows_i8<KQ_NT, true>(type, w, xj, qj, sj, cols, KQ_NT, res);
        }
        for (int j = 0; j < n; ++j) {
            float gv = __shfl_sync(RC_FULL_MASK, res[j], 0), uv = __shfl_sync(RC_FULL_MASK, res[j], 16);
            if (threadIdx.x % 32 == 0) {
                out[(size_t)(j0 + j) * rows + row] =
                    0.5f * gv * (1.0f + tanhf(0.7978845608028654f * (gv + 0.044715f * gv * gv * gv)))
                    * uv;
            }
        }
    }
}

/* GP_KQ_MULTI with the int8 x of the scratch (FT as k_kq_linear_i8). */
template <int NT, int FT>
__global__ void k_kq_multi_i8(const gp_rec *r, const int64_t *e, const int8_t *xq, const float *xs)
{
    PDL_START();
    int row = blockIdx.x * KQ_RPB + threadIdx.x / 32;
    int n = DI(3), cols = DI(1), t = DI(2), m = 0;
    while (m < n && row >= DI(6 + 4 * m)) {
        row -= DI(6 + 4 * m);
        ++m;
    }
    if (m >= n) {
        return;
    }
    int type = FT >= 0 ? FT : DI(5 + 4 * m), rows = DI(6 + 4 * m);
    const uint8_t *w = DP(const uint8_t, 4 + 4 * m) + (size_t)row * kq_row_bytes(type, cols);
    if (NT == KQ_G8) {
        kq_row_i8_g8(type, w, DP(const float, 0), xq, xs, cols, t, DP(float, 7 + 4 * m) + row,
                     (size_t)rows);
    } else if (NT == 0) {
        kq_row_i8_g(type, w, DP(const float, 0), xq, xs, cols, t, DP(float, 7 + 4 * m) + row,
                    (size_t)rows);
    } else {
        kq_row_i8_t<NT == 0 ? 1 : NT>(type, w, DP(const float, 0), xq, xs, cols, t,
                                       DP(float, 7 + 4 * m) + row, (size_t)rows);
    }
}

/* ---------- the products of a step and a small group of one type ----------
 * GP_KQ_LINEAR (m < 0), or matrix m of a GP_KQ_MULTI (one launch for each matrix: the matrices of a UD file
 * have types of their own), of the type FT fixed when the kernel compiles: the K formats Q4_K, Q5_K, Q6_K
 * (kq_rows_i8) and those of kernels/quant/iq.cuh (kq_rows_iq_t inline). The generic k_kq_linear_i8 holds
 * the code of all the types in 144 registers: 23% of the warps of an SM, which then wait on the loads of
 * the weights (a matrix of 17408 x 5120 took 90-100 us in any format, IQ1_S to Q6_K). NT: the tokens (1, 2,
 * 3, 4; KQ_G8 for 5 to 8). Each token adds its terms in the order of kq_rows_i8: the bits of the generic
 * kernels, and of a step for a token of a group. RECLANK_GPU_KQ_FT=0: the generic kernels. */
/* Fast Q8_R dot product without the float32 xq==NULL fallback: compiles to ~32 regs (100% SM occupancy)
 * and produces the exact same sums as kq_rows_i8(KQ_Q8_R, ...). */
template <int NT>
static __device__ __forceinline__ void kq_rows_q8r_fast(const uint8_t *w, const int8_t *xq,
                                                        const float *xs, int cols, int t, float *res)
{
    const int lane = threadIdx.x & 31, np = cols >> 5;
    const __half *d = (const __half *)(w + cols);
    float sum[NT];
    #pragma unroll
    for (int j = 0; j < NT; ++j) {
        sum[j] = 0.f;
    }
    for (int c = 16 * lane; c < cols; c += 512) {
        const uint4 q = kq_ldcg((const uint4 *)(w + c));
        const float dc = __half2float(kq_ldca(d + (c >> 5)));
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            if (j < t) {
                const uint4 xv = kq_ldca((const uint4 *)(xq + (size_t)j * cols + c));
                int si = rc_dp4a((int)q.x, (int)xv.x, 0);
                si = rc_dp4a((int)q.y, (int)xv.y, si);
                si = rc_dp4a((int)q.z, (int)xv.z, si);
                si = rc_dp4a((int)q.w, (int)xv.w, si);
                sum[j] += (float)si * (dc * kq_ldca(xs + (size_t)j * np + (c >> 5)));
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < NT; ++j) {
        float v = sum[j];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            v += __shfl_xor_sync(RC_FULL_MASK, v, o);
        }
        res[j] = v;
    }
}

template <int FT, int NT>
__global__ void __launch_bounds__(32 * KQ_RPB) k_kq_ft(const gp_rec *r, const int64_t *e, const int8_t *xq,
                                                      const float *xs, int m)
{
    PDL_START();
    int cols = m < 0 ? DI(7) : DI(1), t = m < 0 ? DI(8) : DI(2), rows = m < 0 ? DI(6) : DI(6 + 4 * m);
    /* (a grid smaller than the rows (kq_ft_grid_cap: a product beside a branch) takes them in turn) */
    for (int row = blockIdx.x * KQ_RPB + threadIdx.x / 32; row < rows; row += gridDim.x * KQ_RPB) {
    const uint8_t *w = DP(const uint8_t, m < 0 ? 4 : 4 + 4 * m) + (size_t)row * kq_row_bytes(FT, cols);
    float *out = DP(float, m < 0 ? 9 : 7 + 4 * m) + row;
    float res[NT];
    if constexpr (FT == KQ_Q8_R) {
        kq_rows_q8r_fast<NT>(w, xq, xs, cols, t, res);
    } else if constexpr (kq_iq_c(FT)) {
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            res[j] = 0.f;
        }
        kq_rows_iq_t<FT, NT, false>(w, xq, xs, cols, t, res);
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            for (int o = 16; o > 0; o >>= 1) {
                res[j] += __shfl_xor_sync(RC_FULL_MASK, res[j], o);
            }
        }
    } else {
        kq_rows_i8<NT>(FT, w, DP(const float, m < 0 ? 3 : 0), xq, xs, cols, t, res);
    }
    if (threadIdx.x % 32 == 0) {
        for (int j = 0; j < t && j < NT; ++j) {
            out[(size_t)j * rows] = res[j];
        }
    }
    }
}

/* Single-launch homogeneous KQ_Q8_R GP_KQ_MULTI (RECLANK_GPU_KQ_MULTI_Q8R=0 to disable).
 * Fuses all matrices of a Q8_R multi-projection (e.g. DeltaNet qkv+gate+beta+alpha, QSA q+k+v)
 * into one kernel launch, eliminating tiny tail launches like 32-row beta/alpha. */
int kq_multi_q8r_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RECLANK_GPU_KQ_MULTI_Q8R");
        on = !(v && v[0] == '0');
    }
    return on;
}

template <int NT>
__global__ void __launch_bounds__(32 * KQ_RPB, 8)
k_kq_multi_q8r(const gp_rec *r, const int64_t *e, const int8_t *xq, const float *xs, int64_t total_rows)
{
    PDL_START();
    const int n = DI(3), cols = DI(1), t = DI(2);
    const size_t rb = kq_row_bytes(KQ_Q8_R, cols);
    for (int64_t g_row = (int64_t)blockIdx.x * KQ_RPB + (threadIdx.x >> 5);
         g_row < total_rows; g_row += (int64_t)gridDim.x * KQ_RPB) {
        int row = (int)g_row, m = 0;
        while (m < n && row >= DI(6 + 4 * m)) {
            row -= DI(6 + 4 * m);
            ++m;
        }
        if (m >= n) {
            continue;
        }
        const int rows = DI(6 + 4 * m);
        const uint8_t *w = DP(const uint8_t, 4 + 4 * m) + (size_t)row * rb;
        float *out = DP(float, 7 + 4 * m) + row;
        float res[NT];
        kq_rows_q8r_fast<NT>(w, xq, xs, cols, t, res);
        if ((threadIdx.x & 31) == 0) {
            for (int j = 0; j < t && j < NT; ++j) {
                out[(size_t)j * rows] = res[j];
            }
        }
    }
}

void kq_multi_q8r_launch(int64_t t, int64_t total_rows, cudaStream_t s, const gp_rec *dr, const int64_t *denv,
                         const int8_t *xq, const float *xs)
{
    unsigned grid = (unsigned)((total_rows + KQ_RPB - 1) / KQ_RPB);
    if (kq_ft_grid_cap > 0 && grid > kq_ft_grid_cap) {
        grid = kq_ft_grid_cap;
    }
    if (t <= 1) {
        k_kq_multi_q8r<1><<<grid, 32 * KQ_RPB, 0, s>>>(dr, denv, xq, xs, total_rows);
    } else if (t == 2) {
        k_kq_multi_q8r<2><<<grid, 32 * KQ_RPB, 0, s>>>(dr, denv, xq, xs, total_rows);
    } else if (t == 3) {
        k_kq_multi_q8r<3><<<grid, 32 * KQ_RPB, 0, s>>>(dr, denv, xq, xs, total_rows);
    } else if (t == 4) {
        k_kq_multi_q8r<4><<<grid, 32 * KQ_RPB, 0, s>>>(dr, denv, xq, xs, total_rows);
    } else {
        k_kq_multi_q8r<KQ_G8><<<grid, 32 * KQ_RPB, 0, s>>>(dr, denv, xq, xs, total_rows);
    }
}

/* The types of k_kq_ft (Q4_0 keeps its kernels: k_kq_linear_i8 FT, the two rows a warp). Q8_0 and Q8_R too:
 * the small rows of a DeltaNet layer's KQ_MULTI (in_proj_a, in_proj_b) beside its K or IQ matrices, which
 * otherwise took the generic kernel for all four (8.9 of the 38 ms of a step of Qwen3.8-27B UD-IQ3_XXS). */
int kq_ft_type(int type)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RECLANK_GPU_KQ_FT");
        on = !(v && v[0] == '0');
    }
    return on && (type == KQ_Q4_K || type == KQ_Q5_K || type == KQ_Q6_K || type == KQ_Q8_0 || type == KQ_Q8_R ||
                  kq_iq_type(type));
}

/* k_kq_ft of a type of kq_ft_type for t <= KQ_G8 tokens; rows: the rows of the matrix. */
/* The most blocks of a launch of k_kq_ft, or 0: the runner's while a product runs beside a branch of the
 * graph (runner.cu gg_launch), so the branch's small kernels find room on the SMs. */
__thread unsigned kq_ft_grid_cap;

void kq_ft_launch(int type, int64_t t, int64_t rows, cudaStream_t s, const gp_rec *dr, const int64_t *denv,
                         const int8_t *xq, const float *xs, int m)
{
    unsigned grid = (unsigned)((rows + KQ_RPB - 1) / KQ_RPB);
    if (kq_ft_grid_cap > 0 && grid > kq_ft_grid_cap) {
        grid = kq_ft_grid_cap;
    }
    switch (type) {
    case KQ_Q4_K: kq_ft_launch_t<KQ_Q4_K>(t, grid, s, dr, denv, xq, xs, m); break;
    case KQ_Q5_K: kq_ft_launch_t<KQ_Q5_K>(t, grid, s, dr, denv, xq, xs, m); break;
    case KQ_Q6_K: kq_ft_launch_t<KQ_Q6_K>(t, grid, s, dr, denv, xq, xs, m); break;
    case KQ_Q8_0: kq_ft_launch_t<KQ_Q8_0>(t, grid, s, dr, denv, xq, xs, m); break;
    case KQ_Q8_R: kq_ft_launch_t<KQ_Q8_R>(t, grid, s, dr, denv, xq, xs, m); break;
    case KQ_Q2_K: kq_ft_launch_t<KQ_Q2_K>(t, grid, s, dr, denv, xq, xs, m); break;
    case KQ_Q3_K: kq_ft_launch_t<KQ_Q3_K>(t, grid, s, dr, denv, xq, xs, m); break;
    case KQ_IQ1_S: kq_ft_launch_t<KQ_IQ1_S>(t, grid, s, dr, denv, xq, xs, m); break;
    case KQ_IQ1_M: kq_ft_launch_t<KQ_IQ1_M>(t, grid, s, dr, denv, xq, xs, m); break;
    case KQ_IQ2_XXS: kq_ft_launch_t<KQ_IQ2_XXS>(t, grid, s, dr, denv, xq, xs, m); break;
    case KQ_IQ2_XS: kq_ft_launch_t<KQ_IQ2_XS>(t, grid, s, dr, denv, xq, xs, m); break;
    case KQ_IQ2_S: kq_ft_launch_t<KQ_IQ2_S>(t, grid, s, dr, denv, xq, xs, m); break;
    case KQ_IQ3_XXS: kq_ft_launch_t<KQ_IQ3_XXS>(t, grid, s, dr, denv, xq, xs, m); break;
    case KQ_IQ3_S: kq_ft_launch_t<KQ_IQ3_S>(t, grid, s, dr, denv, xq, xs, m); break;
    case KQ_IQ4_NL: kq_ft_launch_t<KQ_IQ4_NL>(t, grid, s, dr, denv, xq, xs, m); break;
    default: kq_ft_launch_t<KQ_IQ4_XS>(t, grid, s, dr, denv, xq, xs, m); break;
    }
}

/* k_kq_linear_i8 of a Q4_0 matrix on a group (NT 0: 2 or 3 tokens, or
 * more than 8 in parts; KQ_G8: 4 to 8), two rows a warp (kq_rows2_q40). */
template <int NT>
__global__ void k_kq_linear_i8x2(const gp_rec *r, const int64_t *e, const int8_t *xq, const float *xs)
{
    PDL_START();
    int row = (blockIdx.x * KQ_RPB + threadIdx.x / 32) * 2;
    int rows = DI(6), cols = DI(7), t = DI(8);
    if (row >= rows) {
        return;
    }
    size_t rb = kq_row_bytes(KQ_Q4_0, cols);
    const uint8_t *w0 = DP(const uint8_t, 4) + (size_t)row * rb;
    float *o = DP(float, 9) + row;
    bool two = row + 1 < rows;
    kq_row2_q40_g<NT == KQ_G8>(w0, two ? w0 + rb : w0, xq, xs, cols, t, o, (size_t)rows,
                               two ? o + 1 : NULL, (size_t)rows);
}

/* k_kq_multi_i8 of Q4_0 matrices on a group, two rows a warp: the rows 2 w
 * and 2 w + 1 of the matrices one after the other (the second may be row 0
 * of the next matrix). */
template <int NT>
__global__ void k_kq_multi_i8x2(const gp_rec *r, const int64_t *e, const int8_t *xq, const float *xs)
{
    PDL_START();
    int row = (blockIdx.x * KQ_RPB + threadIdx.x / 32) * 2;
    int n = DI(3), cols = DI(1), t = DI(2), m = 0;
    while (m < n && row >= DI(6 + 4 * m)) {
        row -= DI(6 + 4 * m);
        ++m;
    }
    if (m >= n) {
        return;
    }
    size_t rb = kq_row_bytes(KQ_Q4_0, cols);
    int rows = DI(6 + 4 * m);
    const uint8_t *w0 = DP(const uint8_t, 4 + 4 * m) + (size_t)row * rb, *w1 = w0;
    float *o0 = DP(float, 7 + 4 * m) + row, *o1 = NULL;
    size_t s1 = (size_t)rows;
    if (row + 1 < rows) {
        w1 = w0 + rb;
        o1 = o0 + 1;
    } else if (m + 1 < n) {
        w1 = DP(const uint8_t, 4 + 4 * (m + 1));
        o1 = DP(float, 7 + 4 * (m + 1));
        s1 = (size_t)DI(6 + 4 * (m + 1));
    }
    kq_row2_q40_g<NT == KQ_G8>(w0, w1, xq, xs, cols, t, o0, (size_t)rows, o1, s1);
}

/* k_kq_glu_i8 of Q4_0 gate and up matrices on a group, two rows a warp: the
 * lanes 0 to 15 the rows of the gate, 16 to 31 those of the up matrix. */
template <int NT>
__global__ void k_kq_glu_i8x2(const gp_rec *r, const int64_t *e, const int8_t *xq, const float *xs,
                              float *out)
{
    PDL_START();
    int row = (blockIdx.x * KQ_RPB + threadIdx.x / 32) * 2, hs = (threadIdx.x / 16) % 2;
    int cols = DI(1), t = DI(2), rows = DI(6);
    if (row >= rows) {
        return;
    }
    size_t rb = kq_row_bytes(KQ_Q4_0, cols);
    const uint8_t *w0 = DP(const uint8_t, 4 + 4 * hs) + (size_t)row * rb;
    bool two = row + 1 < rows;
    const uint8_t *w1 = two ? w0 + rb : w0;
    for (int j0 = 0; j0 < t; j0 += (NT == KQ_G8 ? KQ_G8 : KQ_NT)) {
        float a[KQ_G8], c[KQ_G8];
        int n = NT == KQ_G8 ? t : (t - j0 < KQ_NT ? t - j0 : KQ_NT);
        const int8_t *qj = xq + (size_t)j0 * cols;
        const float *sj = xs + (size_t)j0 * (cols / 32);
        if (NT == KQ_G8) {
            kq_rows2_q40_n<KQ_NT, KQ_G8, true>(n, w0, w1, qj, sj, cols, a, c);
        } else {
            kq_rows2_q40_n<1, KQ_NT, true>(n, w0, w1, qj, sj, cols, a, c);
        }
        for (int j = 0; j < n; ++j) {
            float gv = __shfl_sync(RC_FULL_MASK, a[j], 0), uv = __shfl_sync(RC_FULL_MASK, a[j], 16);
            float gw = __shfl_sync(RC_FULL_MASK, c[j], 0), uw = __shfl_sync(RC_FULL_MASK, c[j], 16);
            if (threadIdx.x % 32 == 0) {
                out[(size_t)(j0 + j) * rows + row] =
                    0.5f * gv * (1.0f + tanhf(0.7978845608028654f * (gv + 0.044715f * gv * gv * gv)))
                    * uv;
                if (two) {
                    out[(size_t)(j0 + j) * rows + row + 1] =
                        0.5f * gw * (1.0f + tanhf(0.7978845608028654f * (gw + 0.044715f * gw * gw * gw)))
                        * uw;
                }
            }
        }
    }
}

/* The two rows a warp of a Q4_0 group of t tokens on rows rows
 * (RECLANK_GPU_KQ_R2=0: never): a group (t 2 or more) on a matrix of 2048
 * rows or more, as k_mt_int4_rows (mt_rows_r). */
int kq_r2(int64_t t, int64_t rows)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RECLANK_GPU_KQ_R2");
        on = !(v && v[0] == '0');
    }
    return on && t >= 2 && rows >= 2048;
}

/* GP_KQ_HOT_MOE with int8 x (the types of kq_i8_type: the RQ6_K / RQ8_0
 * experts of Qwen3.8 are Q6_K and Q8_0 rows): x of the t tokens and then the
 * act of the pairs quantized once (kt_quant, a scale for each 32), a warp
 * for each row of an expert (kq_rows_i8, as the products of a step), in
 * place of kq_row on float32 x (10 KB of x read for each row of 2 KB):
 * Qwen3.8 126 -> see README us a layer. The pairs and the slots as k_kqh_gu
 * and k_kqh_dn. */
/* The x of the hot experts (RECLANK_GPU_KQH_X): "x2" (the default) int16 x
 * as two int8 planes (k_quant_x2: q = 128 hi + lo, a scale for each 32;
 * kq_row_x2), "i8" int8 x (kq_rows_i8), "f32" float32 x (k_kqh_gu,
 * k_kqh_dn). 0 for f32, 1 for i8, 2 for x2. */
int kqh_x_mode(void)
{
    static int mode = -1;
    if (mode < 0) {
        const char *v = getenv("RECLANK_GPU_KQH_X");
        mode = v == NULL ? 2 : !strcmp(v, "f32") ? 0 : !strcmp(v, "i8") ? 1 : 2;
    }
    return mode;
}

/* GP_KQ_HOT_MOE with int8 x (mode 1: kq_rows_i8) or int16 x (mode 2: two
 * planes, kq_row_x2; xl the lo plane): x of the t tokens and then the act
 * of the pairs quantized once (a scale for each 32), a warp for each row of
 * an expert, in place of kq_row on float32 x (10 KB of x read for each row
 * of 2 KB). The pairs and the slots as k_kqh_gu and k_kqh_dn. */
__global__ void k_kqh_gu_i8(const gp_rec *r, const int64_t *e, const int8_t *xq, const int8_t *xl,
                            const float *xs, int jofs)
{
    PDL_START();
    int j = blockIdx.y + jofs, slot = kqh_slot(r, e, j), up = blockIdx.z;
    int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / 32;
    int inner = DI(12), hidden = DI(13), k = DI(11), tk = DI(16) * k;
    if (slot < 0 || row >= inner) {
        return;
    }
    int shared = j >= tk;
    int type = shared ? DI(20) : DI(14);
    size_t rb = kq_row_bytes(type, hidden);
    const uint8_t *w = shared ? DP(const uint8_t, up ? 18 : 17)
                              : kqh_wslot(r, e, slot, up, (size_t)inner * rb);
    int tok = shared ? j - tk : j / k;
    const float *x = DP(const float, 0) + (size_t)tok * hidden;
    float v;
    if (xl != NULL) {
        v = kq_row_x2(type, w + (size_t)row * rb, x, xq + (size_t)tok * hidden, xl + (size_t)tok * hidden,
                      xs + (size_t)tok * (hidden / 32), hidden);
    } else {
        kq_rows_i8<1>(type, w + (size_t)row * rb, x, xq + (size_t)tok * hidden,
                      xs + (size_t)tok * (hidden / 32), hidden, 1, &v);
    }
    if (threadIdx.x % 32 == 0) {
        DP(float, 7)[(size_t)j * 2 * inner + up * inner + row] = v;
    }
}

__global__ void k_kqh_dn_i8(const gp_rec *r, const int64_t *e, const int8_t *aq, const int8_t *al,
                            const float *as, int jofs)
{
    PDL_START();
    int j = blockIdx.y + jofs, slot = kqh_slot(r, e, j);
    int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / 32;
    int inner = DI(12), hidden = DI(13), tk = DI(16) * DI(11);
    if (slot < 0 || row >= hidden) {
        return;
    }
    int shared = j >= tk;
    int type = shared ? DI(20) : DI(15);
    size_t rb = kq_row_bytes(type, inner);
    const uint8_t *w = shared ? DP(const uint8_t, 19) : kqh_wslot(r, e, slot, 2, (size_t)hidden * rb);
    const float *x = DP(const float, 8) + (size_t)j * inner;
    float v;
    if (al != NULL) {
        v = kq_row_x2(type, w + (size_t)row * rb, x, aq + (size_t)j * inner, al + (size_t)j * inner,
                      as + (size_t)j * (inner / 32), inner);
    } else {
        kq_rows_i8<1>(type, w + (size_t)row * rb, x, aq + (size_t)j * inner, as + (size_t)j * (inner / 32),
                      inner, 1, &v);
    }
    if (threadIdx.x % 32 == 0) {
        DP(float, 9)[(size_t)j * hidden + row] = v;
    }
}

/* The routed pairs (j < t top_k) of GP_KQ_HOT_MOE with kq_row_x2c: two rows a
 * warp (a half warp each); the gate and up (dn 0, blockIdx.z) or the down
 * rows (dn 1). The shared expert takes k_kqh_gu_i8 and k_kqh_dn_i8. */
template <int DN>
__global__ void k_kqh_x2c(const gp_rec *r, const int64_t *e, const int8_t *xq, const int8_t *xl,
                          const float *xs)
{
    PDL_START();
    int j = blockIdx.y, slot = kqh_slot(r, e, j), up = DN ? 2 : blockIdx.z;
    int row = blockIdx.x * 2 * ROWS_PER_BLOCK + 2 * (threadIdx.x / 32) + (threadIdx.x % 32) / 16;
    int inner = DI(12), hidden = DI(13), k = DI(11);
    int rows = DN ? hidden : inner, cols = DN ? inner : hidden;
    if (slot < 0 || row >= rows) {
        return;
    }
    int type = DN ? DI(15) : DI(14);
    size_t rb = kq_row_bytes(type, cols);
    const uint8_t *w = kqh_wslot(r, e, slot, up, (size_t)rows * rb);
    size_t x0 = DN ? (size_t)j * inner : (size_t)(j / k) * hidden;
    float v = kq_row_x2c(type, w + (size_t)row * rb, xq + x0, xl + x0, xs + x0 / 32, cols);
    if (threadIdx.x % 16 == 0) {
        if (DN) {
            DP(float, 9)[(size_t)j * hidden + row] = v;
        } else {
            DP(float, 7)[(size_t)j * 2 * inner + up * inner + row] = v;
        }
    }
}

/* The forms of this unit's template kernels that other units launch (build.py --instances). */
template __global__ void k_kq_glu_i8<0, -1>(gp_rec const*, long const*, signed char const*, float const*, float*);
template __global__ void k_kq_glu_i8<0, 2>(gp_rec const*, long const*, signed char const*, float const*, float*);
template __global__ void k_kq_glu_i8<1, -1>(gp_rec const*, long const*, signed char const*, float const*, float*);
template __global__ void k_kq_glu_i8<1, 2>(gp_rec const*, long const*, signed char const*, float const*, float*);
template __global__ void k_kq_glu_i8<8, -1>(gp_rec const*, long const*, signed char const*, float const*, float*);
template __global__ void k_kq_glu_i8<8, 2>(gp_rec const*, long const*, signed char const*, float const*, float*);
template __global__ void k_kq_glu_i8x2<0>(gp_rec const*, long const*, signed char const*, float const*, float*);
template __global__ void k_kq_glu_i8x2<8>(gp_rec const*, long const*, signed char const*, float const*, float*);
template __global__ void k_kq_linear_i8<0, -1>(gp_rec const*, long const*, signed char const*, float const*);
template __global__ void k_kq_linear_i8<0, 2>(gp_rec const*, long const*, signed char const*, float const*);
template __global__ void k_kq_linear_i8<1, -1>(gp_rec const*, long const*, signed char const*, float const*);
template __global__ void k_kq_linear_i8<1, 2>(gp_rec const*, long const*, signed char const*, float const*);
template __global__ void k_kq_linear_i8<1, 8>(gp_rec const*, long const*, signed char const*, float const*);
template __global__ void k_kq_linear_i8<8, -1>(gp_rec const*, long const*, signed char const*, float const*);
template __global__ void k_kq_linear_i8<8, 2>(gp_rec const*, long const*, signed char const*, float const*);
template __global__ void k_kq_linear_i8x2<0>(gp_rec const*, long const*, signed char const*, float const*);
template __global__ void k_kq_linear_i8x2<8>(gp_rec const*, long const*, signed char const*, float const*);
template __global__ void k_kq_multi_i8<0, -1>(gp_rec const*, long const*, signed char const*, float const*);
template __global__ void k_kq_multi_i8<0, 2>(gp_rec const*, long const*, signed char const*, float const*);
template __global__ void k_kq_multi_i8<1, -1>(gp_rec const*, long const*, signed char const*, float const*);
template __global__ void k_kq_multi_i8<1, 2>(gp_rec const*, long const*, signed char const*, float const*);
template __global__ void k_kq_multi_i8<8, -1>(gp_rec const*, long const*, signed char const*, float const*);
template __global__ void k_kq_multi_i8<8, 2>(gp_rec const*, long const*, signed char const*, float const*);
template __global__ void k_kq_multi_i8x2<0>(gp_rec const*, long const*, signed char const*, float const*);
template __global__ void k_kq_multi_i8x2<8>(gp_rec const*, long const*, signed char const*, float const*);
template __global__ void k_kqh_x2c<0>(gp_rec const*, long const*, signed char const*, signed char const*, float const*);
template __global__ void k_kqh_x2c<1>(gp_rec const*, long const*, signed char const*, signed char const*, float const*);

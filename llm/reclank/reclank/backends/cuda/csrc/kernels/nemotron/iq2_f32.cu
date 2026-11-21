#include "rc_all.cuh"
template <int T>
__global__ void __launch_bounds__(256) k_nm_q2_lin_f(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    NMF_GRID();
    const int rows = DI(6), cols = DI(7), t = DI(8), lane = threadIdx.x % 32;
    const int row = 2 * (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32);
    if (row >= rows) {
        return;
    }
    const size_t rb = nm_q2_rb(cols);
    const uint8_t *w0 = DP(const uint8_t, 4) + (size_t)row * rb, *w1 = row + 1 < rows ? w0 + rb : w0;
    const float *X = DP(const float, 3);
    float *out = DP(float, 9);
    if (T == 1 && t == 1) {
        float va, vb;
        nmf_rows2<4>(w0, w1, cols, X, nmf_grid, lane, &va, &vb);
        if (lane == 0) {
            out[row] = va;
            if (row + 1 < rows) {
                out[row + 1] = vb;
            }
        }
        return;
    }
    const int j = lane >> 2, l = lane & 3;
    for (int t0 = 0; t0 < t; t0 += T) {
        const int n = min(T, t - t0);
        float a[T], b[T];
        #pragma unroll
        for (int tt = 0; tt < T; ++tt) {
            a[tt] = b[tt] = 0.f;
        }
        for (int bk = 0; bk < cols / 256; ++bk) {
            const uint2 pa = nm_q2_part(w0, bk, j), pb = nm_q2_part(w1, bk, j);
            float wa[8], wb[8];
            nmf_w8(pa, l, nmf_grid, wa);
            nmf_w8(pb, l, nmf_grid, wb);
            const float da = nm_q2_db(nm_q2_dh(w0, cols, bk), pa.y), db = nm_q2_db(nm_q2_dh(w1, cols, bk), pb.y);
            const float *xp = X + (size_t)t0 * cols + 256 * bk + 32 * j + 8 * l;
            #pragma unroll
            for (int tt = 0; tt < T; ++tt) {
                if (tt < n) {
                    a[tt] += da * nmf_dot8(wa, xp + (size_t)tt * cols);
                    b[tt] += db * nmf_dot8(wb, xp + (size_t)tt * cols);
                }
            }
        }
        #pragma unroll
        for (int tt = 0; tt < T; ++tt) {
            if (tt < n) {
                const float va = nmf_wsum(a[tt]), vb = nmf_wsum(b[tt]);
                if (lane == 0) {
                    out[(size_t)(t0 + tt) * rows + row] = va;
                    if (row + 1 < rows) {
                        out[(size_t)(t0 + tt) * rows + row + 1] = vb;
                    }
                }
            }
        }
    }
}

/* GP_NM_HOT_MOE (float): up, 2 rows of the up matrix a warp at a time, NMF_HR times (grid: inner / (16
 * NMF_HR), pairs), NMF_HU blocks a pass (nmf_rows2), at most 64 registers (NMF_HB blocks an SM). The M4000,
 * 9 pairs in GPU memory: a block for 16 rows, a block a pass 538 us; 4 passes, 2 blocks 452 (1 pass 508;
 * 4 blocks a pass 81 registers, 3 blocks an SM: 624; 6 blocks an SM, spilled: 912). */
#ifndef NMF_HR
#endif
#ifndef NMF_HB
#endif
#ifndef NMF_HU
#endif
__global__ void __launch_bounds__(256, NMF_HB) k_nm_hot_up_f(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    NMF_GRID();
    const int k = DI(9), L = DI(10), inner = DI(11), pr = blockIdx.y, lane = threadIdx.x % 32;
    const int key = nm_hot_key(r, e, pr);
    if (key < 0) {
        return;
    }
    const size_t rb = nm_q2_rb(L);
    const float *x = DP(const float, 0) + (size_t)(pr / k) * L;
    for (int row = 2 * (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32); row < inner;
         row += 2 * gridDim.x * (blockDim.x / 32)) {
        float s0, s1;
        nmf_rows2<NMF_HU>(nm_hot_w(r, e, 4, pr, key, inner, row, rb), nm_hot_w(r, e, 4, pr, key, inner, row + 1, rb), L, x,
                  nmf_grid, lane, &s0, &s1);
        if (lane == 0) {
            s0 = fmaxf(s0, 0.f);
            s1 = fmaxf(s1, 0.f);
            DP(float, 6)[(size_t)pr * inner + row] = s0 * s0;
            DP(float, 6)[(size_t)pr * inner + row + 1] = s1 * s1;
        }
    }
}

/* down, 2 rows of the down matrix a warp at a time (as up), times the pair's weight (zeros for a pair
 * not run here; k_nm_hot_sum then) */
__global__ void __launch_bounds__(256, NMF_HB) k_nm_hot_down_f(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    const int L = DI(10), inner = DI(11), pr = blockIdx.y, lane = threadIdx.x % 32;
    const int key = nm_hot_key(r, e, pr);
    if (key < 0) {
        for (int row = 2 * (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32); row < L;
             row += 2 * gridDim.x * (blockDim.x / 32)) {
            if (lane == 0) {
                DP(float, 7)[(size_t)pr * L + row] = 0.f;
                DP(float, 7)[(size_t)pr * L + row + 1] = 0.f;
            }
        }
        return;
    }
    NMF_GRID();
    const size_t rb = nm_q2_rb(inner);
    const float *x = DP(const float, 6) + (size_t)pr * inner, w = DP(const float, 2)[pr];
    for (int row = 2 * (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32); row < L;
         row += 2 * gridDim.x * (blockDim.x / 32)) {
        float s0, s1;
        nmf_rows2<NMF_HU>(nm_hot_w(r, e, 5, pr, key, L, row, rb), nm_hot_w(r, e, 5, pr, key, L, row + 1, rb), inner, x,
                  nmf_grid, lane, &s0, &s1);
        if (lane == 0) {
            DP(float, 7)[(size_t)pr * L + row] = s0 * w;
            DP(float, 7)[(size_t)pr * L + row + 1] = s1 * w;
        }
    }
}

template <bool DOWN>
__global__ void __launch_bounds__(256) k_nm_gtile_f(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    extern __shared__ __align__(16) uint8_t nmf_sm[];
    const int k = DI(13), L = DI(14), inner = DI(15), E = DI(17), tid = threadIdx.x;
    const int x = blockIdx.x, r0 = blockIdx.y * NMF_BM;
    const int rows = DOWN ? L : inner, cols = DOWN ? inner : L;
    const int *start = DP(const int, 12), *order = start + 2 * E + 1;
    const int n0 = start[x], n1 = start[x + 1];
    if (n0 == n1 || r0 >= rows) {
        return;
    }
    const size_t rb = nm_q2_rb(cols);
    uint64_t *grid = (uint64_t *)nmf_sm;                                        /* 256 */
    float (*wt)[NMF_BM + 2] = (float (*)[NMF_BM + 2])(grid + 256);              /* column, row */
    float (*xt)[NMF_BN + 2] = (float (*)[NMF_BN + 2])(&wt[32][0]);              /* column, pair */
    uint8_t *raw = (uint8_t *)&xt[32][0];                                       /* NMF_BM x rb */
    const int nrow = min(NMF_BM, rows - r0);
    nmf_grid_fill(grid);
    {
        /* (the rows: 8-byte loads, rb a multiple of 8) */
        const uint2 *s = (const uint2 *)((const uint8_t *)(intptr_t)DP(const int64_t, DOWN ? 4 : 3)[x] + (size_t)r0 * rb);
        for (size_t i = tid; i < nrow * rb / 8; i += blockDim.x) {
            ((uint2 *)raw)[i] = s[i];
        }
    }
    const float *X = DOWN ? DP(const float, 7) : DP(const float, 0);
    const int ty = tid / 16, tx = tid % 16;                     /* rows 2 ty, 2 ty + 1; pairs 2 tx, + 1 */
    /* (the x threads: 8 values of a pair from column k0 + 8 l, loaded a chunk ahead) */
    const int xq = tid - NMF_BM * 4, xpp = xq / 4, xl = xq % 4;
    for (int a0 = n0; a0 < n1; a0 += NMF_BN) {
        const int np = min(NMF_BN, n1 - a0);
        float c00 = 0.f, c01 = 0.f, c10 = 0.f, c11 = 0.f;
        const float *xr = NULL;
        float4 xa = make_float4(0.f, 0.f, 0.f, 0.f), xc = xa;
        if (tid >= NMF_BM * 4 && xpp < np) {
            const int pr = order[a0 + xpp];
            xr = X + (DOWN ? (size_t)pr * inner : (size_t)(pr / k) * L) + 8 * xl;
            xa = *(const float4 *)xr;
            xc = *(const float4 *)(xr + 4);
        }
        for (int k0 = 0; k0 < cols; k0 += 32) {
            __syncthreads();
            if (tid < NMF_BM * 4) {
                /* row rr's 8 values of grid index l of the part, times its scale */
                const int rr = tid / 4, l = tid % 4;
                float w[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                if (rr < nrow) {
                    const uint8_t *q2r = raw + rr * rb;
                    const uint2 pt = nm_q2_part(q2r, k0 / 256, (k0 % 256) / 32);
                    nmf_w8(pt, l, grid, w);
                    const float db = nm_q2_db(nm_q2_dh(q2r, cols, k0 / 256), pt.y);
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        w[u] *= db;
                    }
                }
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    wt[8 * l + u][rr] = w[u];
                }
            } else {
                const float v[8] = {xa.x, xa.y, xa.z, xa.w, xc.x, xc.y, xc.z, xc.w};
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    xt[8 * xl + u][xpp] = v[u];
                }
                if (xr != NULL && k0 + 32 < cols) {
                    xa = *(const float4 *)(xr + k0 + 32);
                    xc = *(const float4 *)(xr + k0 + 36);
                }
            }
            __syncthreads();
            #pragma unroll 8
            for (int c = 0; c < 32; ++c) {
                const float2 w = *(const float2 *)&wt[c][2 * ty], v = *(const float2 *)&xt[c][2 * tx];
                c00 += w.x * v.x;
                c01 += w.x * v.y;
                c10 += w.y * v.x;
                c11 += w.y * v.y;
            }
        }
        const float acc[2][2] = {{c00, c01}, {c10, c11}};
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int rr = 2 * ty + i;
            #pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int pp = 2 * tx + jj;
                if (rr < nrow && pp < np) {
                    const int pr = order[a0 + pp];
                    if (DOWN) {
                        DP(float, 10)[(size_t)pr * L + r0 + rr] = acc[i][jj] * DP(const float, 2)[pr];
                    } else {
                        const float v = fmaxf(acc[i][jj], 0.f);
                        DP(float, 7)[(size_t)pr * inner + r0 + rr] = v * v;
                    }
                }
            }
        }
    }
}

/* The forms of this unit's template kernels that other units launch (build.py --instances). */
template __global__ void k_nm_gtile_f<false>(gp_rec const*, long const*);
template __global__ void k_nm_gtile_f<true>(gp_rec const*, long const*);
template __global__ void k_nm_q2_lin_f<1>(gp_rec const*, long const*);
template __global__ void k_nm_q2_lin_f<2>(gp_rec const*, long const*);
template __global__ void k_nm_q2_lin_f<4>(gp_rec const*, long const*);
template __global__ void k_nm_q2_lin_f<8>(gp_rec const*, long const*);

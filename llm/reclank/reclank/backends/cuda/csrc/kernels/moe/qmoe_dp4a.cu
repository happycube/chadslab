#include "rc_all.cuh"
/* Fast Q8_R tile for k_kq_dp4a<KT_Q8R, 0>: reads raw int8 weights directly into shared memory
 * (K_STEP=64, 16.9 KB smem -> 2 blocks/SM on Pascal, zero bs->dw unpack, 2 syncs per 64 cols).
 * Bit-identical integer sums and fmaf order to kt_tile_dp4a<KT_Q8R, 0>. */
template <int NU>
static __device__ void kt_tile_dp4a_q8r_nu(const uint8_t *w, size_t rb, int rows, int n0, int cols,
                                           const int8_t *xq, const float *xs, int mcount,
                                           float *out, size_t ostride, uint8_t *sm)
{
    int8_t (*as_)[KD_Q8R_STRIDE] = (int8_t (*)[KD_Q8R_STRIDE])sm;
    int8_t (*bs)[KD_Q8R_STRIDE] = (int8_t (*)[KD_Q8R_STRIDE])(sm + KD_BM * KD_Q8R_STRIDE);
    float (*ds)[2] = (float (*)[2])(sm + (KD_BM + KT_BN) * KD_Q8R_STRIDE);
    float (*ss)[2] = (float (*)[2])(&ds[KT_BN][0]);
    const int tid = threadIdx.x, rg = tid & 15, tg = tid >> 4;
    const int nb = cols >> 5;
    float acc[NU][8];
    #pragma unroll
    for (int u = 0; u < NU; ++u) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[u][i] = 0.f;
        }
    }
    for (int k0 = 0; k0 < cols; k0 += KD_Q8R_K) {
        for (int e = tid; e < 16 * NU * 4; e += 256) {
            int m = e >> 2, kk = (e & 3) << 4;
            int mm = m < mcount ? m : mcount - 1;
            *(uint4 *)&as_[m][kk] = kq_ldca((const uint4 *)(xq + (size_t)mm * cols + k0 + kk));
        }
        if (tid < 32 * NU) {
            int m = tid >> 1, bk = tid & 1;
            int mm = m < mcount ? m : mcount - 1;
            ss[m][bk] = kq_ldca(xs + (size_t)mm * nb + (k0 >> 5) + bk);
        }
        #pragma unroll
        for (int e = tid; e < KT_BN * 4; e += 256) {
            int n = e >> 2, kk = (e & 3) << 4;
            int row = min(n0 + n, rows - 1);
            *(uint4 *)&bs[n][kk] = kq_ldcg((const uint4 *)(w + (size_t)row * rb + k0 + kk));
        }
        if (tid < KT_BN) {
            int row = min(n0 + tid, rows - 1);
            uint32_t h2 = kq_ldca((const uint32_t *)(w + (size_t)row * rb + cols + ((k0 >> 5) << 1)));
            float2 d2 = __half22float2(*(const __half2 *)&h2);
            ds[tid][0] = d2.x;
            ds[tid][1] = d2.y;
        }
        __syncthreads();
        #pragma unroll
        for (int bk = 0; bk < 2; ++bk) {
            int4 a0[NU], a1[NU];
            float s[NU];
            #pragma unroll
            for (int u = 0; u < NU; ++u) {
                const int m = tg + 16 * u;
                s[u] = ss[m][bk];
                a0[u] = *(const int4 *)&as_[m][32 * bk];
                a1[u] = *(const int4 *)&as_[m][32 * bk + 16];
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int n = rg + 16 * i;
                const int4 b0 = *(const int4 *)&bs[n][32 * bk];
                const int4 b1 = *(const int4 *)&bs[n][32 * bk + 16];
                const float d = ds[n][bk];
                #pragma unroll
                for (int u = 0; u < NU; ++u) {
                    int isum = rc_dp4a(b0.x, a0[u].x, 0);
                    isum = rc_dp4a(b0.y, a0[u].y, isum);
                    isum = rc_dp4a(b0.z, a0[u].z, isum);
                    isum = rc_dp4a(b0.w, a0[u].w, isum);
                    isum = rc_dp4a(b1.x, a1[u].x, isum);
                    isum = rc_dp4a(b1.y, a1[u].y, isum);
                    isum = rc_dp4a(b1.z, a1[u].z, isum);
                    isum = rc_dp4a(b1.w, a1[u].w, isum);
                    acc[u][i] = fmaf(i2f_exact(isum), s[u] * d, acc[u][i]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int u = 0; u < NU; ++u) {
        int m = tg + 16 * u;
        if (m >= mcount) {
            continue;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int n = n0 + rg + 16 * i;
            if (n < rows) {
                out[(size_t)m * ostride + n] = acc[u][i];
            }
        }
    }
}

/* GP_KQ_LINEAR of a large group on dp4a: blockIdx.x the tile of 64 tokens,
 * blockIdx.y the tile of 128 rows (k_kq_tc). X2: x in the int16 form (xl, the
 * lo plane; RECLANK_GPU_KQ_X2). */
template <int F, int X2>
__global__ void __launch_bounds__(256, 2) k_kq_dp4a(const gp_rec *r, const int64_t *e,
                                                    const int8_t *xq, const float *xs,
                                                    const float *xsum, int unused,
                                                    const int8_t *xl)
{
    PDL_START();
    constexpr size_t SM = (F == KT_Q8R && X2 == 0) ? KD_Q8R_SMEM : KD_SMEM(X2);
    __shared__ __align__(16) uint8_t kdsm[SM];
    int rows = DI(6), cols = DI(7), t = DI(8), type = DI(5);
    int m0 = blockIdx.x * KD_BM;
    int mcount = min(KD_BM, t - m0);
    if constexpr (F == KT_Q8R && X2 == 0) {
        const size_t rb = kq_row_bytes(type, cols);
        const uint8_t *w = DP(const uint8_t, 4);
        const int8_t *xqm = xq + (size_t)m0 * cols;
        const float *xsm = xs + (size_t)m0 * (cols / 32);
        float *out = DP(float, 9) + (size_t)m0 * rows;
        const int n0 = blockIdx.y * KT_BN;
        const int nu = (mcount + 15) >> 4;
        if (nu >= 4) {
            kt_tile_dp4a_q8r_nu<4>(w, rb, rows, n0, cols, xqm, xsm, mcount, out, (size_t)rows, kdsm);
        } else if (nu == 3) {
            kt_tile_dp4a_q8r_nu<3>(w, rb, rows, n0, cols, xqm, xsm, mcount, out, (size_t)rows, kdsm);
        } else if (nu == 2) {
            kt_tile_dp4a_q8r_nu<2>(w, rb, rows, n0, cols, xqm, xsm, mcount, out, (size_t)rows, kdsm);
        } else {
            kt_tile_dp4a_q8r_nu<1>(w, rb, rows, n0, cols, xqm, xsm, mcount, out, (size_t)rows, kdsm);
        }
        return;
    }
    kt_tile_dp4a<F, X2>(DP(const uint8_t, 4), kq_row_bytes(type, cols), rows, blockIdx.y * KT_BN, cols,
                        xq + (size_t)m0 * cols, xs + (size_t)m0 * (cols / 32),
                        xsum + (size_t)m0 * (cols / 32), NULL, mcount,
                        DP(float, 9) + (size_t)m0 * rows, (size_t)rows, kdsm,
                        X2 ? xl + (size_t)m0 * cols : NULL);
}

/* GP_KQ_GROUP_MOE on dp4a (k_qmoe_gu_tc, k_qmoe_dn_tc). shared 0: the tiles
 * of the routed experts, of format KFG; 1: the tiles of the shared expert
 * (x == E), of format KFG (its own launch, so it can have any format). X2:
 * the int16 form of x (k_quant_x2; the lo plane at xl), for the precision of
 * RECLANK_MOE_X16 (the float32 x of k_qmoe_gu there). */
template <int KFG, int X2, int A4>
__global__ void __launch_bounds__(256, 2) k_qmoe_gu_dp4a(const gp_rec *r, const int64_t *e,
                                                         const int8_t *xq, const float *xs,
                                                         const float *xsum, int shared,
                                                         const int8_t *xl)
{
    PDL_START();
    __shared__ __align__(16) uint8_t kdsm[KD_SMEM(X2)];
    qmoe_w w = qmoe_work(r, e);
    int tile = blockIdx.y;
    if (tile >= DP(const int, 18)[0]) {
        return;
    }
    int x = w.tiles[3 * tile], p0 = w.tiles[3 * tile + 1], n = w.tiles[3 * tile + 2];
    int E = DI(5), hidden = DI(6), inner = DI(7);
    if ((x == E) != (shared != 0)) {
        return;
    }
    int row0 = blockIdx.x * KT_BN, up = row0 >= inner;
    float *out = DP(float, 19) + (size_t)p0 * 2 * inner + (up ? inner : 0);
    const uint8_t *W = x < E ? (const uint8_t *)(intptr_t)DP(const int64_t, up ? 9 : 8)[x]
                             : DP(const uint8_t, up ? 14 : 13);
    kt_tile_dp4a<KFG, X2, A4>(W, kq_row_bytes(x < E ? DI(11) : DI(16), hidden), inner,
                              row0 - (up ? inner : 0), hidden, xq, xs, xsum, w.ptok + p0, n, out,
                              (size_t)2 * inner, kdsm, xl);
}

template <int KFD, int X2, int A4>
__global__ void __launch_bounds__(256, 2) k_qmoe_dn_dp4a(const gp_rec *r, const int64_t *e,
                                                         const int8_t *xq, const float *xs,
                                                         const float *xsum, int shared,
                                                         const int8_t *xl)
{
    PDL_START();
    __shared__ __align__(16) uint8_t kdsm[KD_SMEM(X2)];
    qmoe_w w = qmoe_work(r, e);
    int tile = blockIdx.y;
    if (tile >= DP(const int, 18)[0]) {
        return;
    }
    int x = w.tiles[3 * tile], p0 = w.tiles[3 * tile + 1], n = w.tiles[3 * tile + 2];
    int E = DI(5), hidden = DI(6), inner = DI(7);
    if ((x == E) != (shared != 0)) {
        return;
    }
    float *out = DP(float, 21) + (size_t)p0 * hidden;
    const int8_t *xr = xq + (size_t)p0 * inner;
    const float *sr = xs + (size_t)p0 * (inner / 32), *ur = xsum + (size_t)p0 * (inner / 32);
    const uint8_t *W = x < E ? (const uint8_t *)(intptr_t)DP(const int64_t, 10)[x]
                             : DP(const uint8_t, 15);
    kt_tile_dp4a<KFD, X2, A4>(W, kq_row_bytes(x < E ? DI(12) : DI(16), inner), hidden,
                              blockIdx.x * KT_BN, inner, xr, sr, ur, NULL, n, out, (size_t)hidden, kdsm,
                              X2 ? xl + (size_t)p0 * inner : NULL);
}

/* GP_MOE_GPU with int4 (Q4_0) experts on dp4a: the experts of the 26B where the
 * CPU keeps no KQ_Q4X copies (an AVX-512 CPU without VNNI), in place of the
 * float32 tiles of k_moe_gemm. X2: x in the int16 form (two int8 planes). */
template <int X2>
__global__ void __launch_bounds__(256, 2) k_moe_gemm_q40_dp4a(const gp_rec *r, const int64_t *e,
                                                              const int8_t *xq, const float *xs,
                                                              const float *xsum, int gather,
                                                              const int64_t *wtab, int rows,
                                                              int cols, float *out,
                                                              const int8_t *xl)
{
    PDL_START();
    __shared__ __align__(16) uint8_t kdsm[KD_SMEM(X2)];
    const int *tiles = DP(const int, 16);
    const int *off = DP(const int, 12);
    int tile = blockIdx.y;
    if (tile >= tiles[0]) {
        return;
    }
    int ex = tiles[1 + 2 * tile], q0 = tiles[2 + 2 * tile];
    int q1 = min(off[ex + 1], q0 + GM);
    size_t rb = (size_t)(cols / 32) * 18, nbx = (size_t)(cols / 32);
    const uint8_t *W = (const uint8_t *)(intptr_t)wtab[ex];
    if (gather) {
        kt_tile_dp4a<KT_Q40, X2>(W, rb, rows, blockIdx.x * KT_BN, cols, xq, xs, xsum,
                                 DP(const int, 14) + q0, q1 - q0, out + (size_t)q0 * rows,
                                 (size_t)rows, kdsm, xl);
    } else {
        kt_tile_dp4a<KT_Q40, X2>(W, rb, rows, blockIdx.x * KT_BN, cols, xq + (size_t)q0 * cols,
                                 xs + (size_t)q0 * nbx, xsum + (size_t)q0 * nbx, NULL, q1 - q0,
                                 out + (size_t)q0 * rows, (size_t)rows, kdsm,
                                 X2 ? xl + (size_t)q0 * cols : NULL);
    }
}

/* Pascal Q4_0 int16 two-plane DP4A tile for NU slices of 16 pairs (1..4): outer u loop keeps only
 * one pair's xh[8]+xw[8] (16 regs vs 64 regs -> 0 stack spill vs 168B spill) while tail tiles
 * (mcount <= 16/32/48) skip unused slices. Bit-identical integer sums to before. */
template <int NU>
__device__ __forceinline__ void moe_q40_x2_nu(const int8_t *xq, const int8_t *xl, const float *xs,
                                              const uint8_t *W, size_t rb, int rows, int cols, int n0,
                                              int q0, int mcount, const int *ptok, float *out,
                                              int8_t (*xh_s)[Q40T_XS], int8_t (*xl_s)[Q40T_XS],
                                              float (*xs_s)[4], uint8_t (*wq_s)[Q40T_WS], float (*wd_s)[4])
{
    const int nb = cols / 32, steps = (cols + KT_K - 1) / KT_K;
    const int tid = threadIdx.x, rg = tid % 16, tg = tid / 16;
    constexpr int BM_U = NU * 16;
    auto xrow = [&](int m) {
        int mm = m < mcount ? m : mcount - 1;
        return ptok ? ptok[mm] : q0 + mm;
    };
    float acc[NU][8];
    #pragma unroll
    for (int u = 0; u < NU; ++u) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[u][i] = 0.f;
        }
    }
    for (int st = 0; st < steps; ++st) {
        const int k0 = st * KT_K, nbk = min(4, nb - k0 / 32);
        /* x: BM_U rows by 4 blocks of 32 bytes, both planes (16-byte loads) */
        for (int x = tid; x < 2 * BM_U * 8; x += 256) {
            int pl = x / (BM_U * 8), m = (x / 8) % BM_U, ch = x % 8;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (ch / 2 < nbk) {
                const int8_t *src = (pl ? xl : xq) + (size_t)xrow(m) * cols + k0 + 16 * ch;
                v = kq_ldca((const uint4 *)src);
            }
            *(uint4 *)&(pl ? xl_s : xh_s)[m][16 * ch] = v;
        }
        if (tid < BM_U * 4) {
            int m = tid / 4, b = tid % 4;
            xs_s[m][b] = b < nbk ? kq_ldca(xs + (size_t)xrow(m) * nb + k0 / 32 + b) : 0.f;
        }
        /* w: 128 rows by 4 blocks: the scale as a float, the 16 bytes of codes (L1-cached 2B loads) */
        for (int x = tid; x < KT_BN * 4; x += 256) {
            int nn = x / 4, b = x % 4;
            uint4 c = make_uint4(0u, 0u, 0u, 0u);
            float d = 0.f;
            if (b < nbk) {
                const uint16_t *blk = (const uint16_t *)(W + (size_t)min(n0 + nn, rows - 1) * rb +
                                                         (size_t)(k0 / 32 + b) * 18);
                d = __half2float(__ushort_as_half(kq_ldca(blk)));
                c.x = (uint32_t)kq_ldca(blk + 1) | ((uint32_t)kq_ldca(blk + 2) << 16);
                c.y = (uint32_t)kq_ldca(blk + 3) | ((uint32_t)kq_ldca(blk + 4) << 16);
                c.z = (uint32_t)kq_ldca(blk + 5) | ((uint32_t)kq_ldca(blk + 6) << 16);
                c.w = (uint32_t)kq_ldca(blk + 7) | ((uint32_t)kq_ldca(blk + 8) << 16);
            }
            *(uint4 *)&wq_s[nn][16 * b] = c;
            wd_s[nn][b] = d;
        }
        __syncthreads();
        #pragma unroll 1
        for (int b = 0; b < nbk; ++b) {
            #pragma unroll
            for (int u = 0; u < NU; ++u) {
                const int m = tg + 16 * u;
                int4 a0 = *(const int4 *)&xh_s[m][32 * b], a1 = *(const int4 *)&xh_s[m][32 * b + 16];
                int4 c0 = *(const int4 *)&xl_s[m][32 * b], c1 = *(const int4 *)&xl_s[m][32 * b + 16];
                const int xh[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                const int xw[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
                int th = 0, tl = 0;
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    th = rc_dp4a(0x01010101, xh[c], th);
                    tl = rc_dp4a(0x01010101, xw[c], tl);
                }
                const int off_u = -8 * (128 * th + tl);
                const float s = xs_s[m][b];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int nn = rg + 16 * i;
                    uint4 cw = *(const uint4 *)&wq_s[nn][16 * b];
                    const float d = wd_s[nn][b];
                    int lo[4] = {(int)(cw.x & 0x0f0f0f0fu), (int)(cw.y & 0x0f0f0f0fu),
                                 (int)(cw.z & 0x0f0f0f0fu), (int)(cw.w & 0x0f0f0f0fu)};
                    int hi[4] = {(int)((cw.x >> 4) & 0x0f0f0f0fu), (int)((cw.y >> 4) & 0x0f0f0f0fu),
                                 (int)((cw.z >> 4) & 0x0f0f0f0fu), (int)((cw.w >> 4) & 0x0f0f0f0fu)};
                    int ih = 0, il = 0;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        ih = rc_dp4a(lo[c], xh[c], ih);
                        ih = rc_dp4a(hi[c], xh[4 + c], ih);
                        il = rc_dp4a(lo[c], xw[c], il);
                        il = rc_dp4a(hi[c], xw[4 + c], il);
                    }
                    int isum = 128 * ih + il + off_u;
                    acc[u][i] = fmaf((float)isum, s * d, acc[u][i]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int u = 0; u < NU; ++u) {
        int m = tg + 16 * u;
        if (m >= mcount) {
            continue;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int n = n0 + rg + 16 * i;
            if (n < rows) {
                out[(size_t)(q0 + m) * rows + n] = acc[u][i];
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_moe_q40_x2(const gp_rec *r, const int64_t *e, const int8_t *xq,
                                                       const float *xs, int gather, const int64_t *wtab,
                                                       int rows, int cols, float *out, const int8_t *xl)
{
    PDL_START();
    __shared__ __align__(16) int8_t xh_s[KD_BM][Q40T_XS];
    __shared__ __align__(16) int8_t xl_s[KD_BM][Q40T_XS];
    __shared__ float xs_s[KD_BM][4];
    __shared__ __align__(16) uint8_t wq_s[KT_BN][Q40T_WS];
    __shared__ float wd_s[KT_BN][4];
    const int *tiles = DP(const int, 16);
    const int *off = DP(const int, 12);
    int tile = blockIdx.y;
    if (tile >= tiles[0]) {
        return;
    }
    const int ex = tiles[1 + 2 * tile], q0 = tiles[2 + 2 * tile];
    const int mcount = min(off[ex + 1], q0 + GM) - q0;
    const int n0 = blockIdx.x * KT_BN;
    const uint8_t *W = (const uint8_t *)(intptr_t)wtab[ex];
    const size_t rb = (size_t)(cols / 32) * 18;
    const int *ptok = gather ? DP(const int, 14) + q0 : NULL;
    if (mcount <= 16) {
        moe_q40_x2_nu<1>(xq, xl, xs, W, rb, rows, cols, n0, q0, mcount, ptok, out, xh_s, xl_s, xs_s, wq_s, wd_s);
    } else if (mcount <= 32) {
        moe_q40_x2_nu<2>(xq, xl, xs, W, rb, rows, cols, n0, q0, mcount, ptok, out, xh_s, xl_s, xs_s, wq_s, wd_s);
    } else if (mcount <= 48) {
        moe_q40_x2_nu<3>(xq, xl, xs, W, rb, rows, cols, n0, q0, mcount, ptok, out, xh_s, xl_s, xs_s, wq_s, wd_s);
    } else {
        moe_q40_x2_nu<4>(xq, xl, xs, W, rb, rows, cols, n0, q0, mcount, ptok, out, xh_s, xl_s, xs_s, wq_s, wd_s);
    }
}

/* RECLANK_GPU_Q40_TILE=0 keeps kt_tile_dp4a for the x2 form (a test). */
int q40_tile_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RECLANK_GPU_Q40_TILE");
        on = !(v && v[0] == '0');
    }
    return on;
}

/* RECLANK_GPU_MOE_Q40: the int4 experts of a large group on dp4a (Pascal): "x2"
 * x in the int16 form (the default), "i8" int8 x, "0" the float32 tiles (the
 * bits of before). */
int moe_q40_mode(void)
{
    static int mode = -1;
    if (mode < 0) {
        const char *v = getenv("RECLANK_GPU_MOE_Q40");
        mode = v == NULL || !strcmp(v, "x2") ? 2 : !strcmp(v, "i8") ? 1 : 0;
    }
    return mode;
}

/* RECLANK_GPU_Q4X_X2=0: the KQ_Q4X experts of GP_MOE_GPU (the tensor cores or dp4a) of a program of float32
 * products (i8 0, the 26B) on int8 x, not on the int16 form (runner.cu), as before it was their default */
int q4x_x2_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RECLANK_GPU_Q4X_X2");
        on = v == NULL || atoi(v) != 0;
    }
    return on;
}

/* GP_MOE_GPU with KQ_Q4X experts on dp4a (k_moe_gemm_q4x). */
template <int X2>
__global__ void __launch_bounds__(256, 2) k_moe_gemm_q4x_dp4a(const gp_rec *r, const int64_t *e,
                                                              const int8_t *xq, const float *xs,
                                                              const float *xsum, int gather,
                                                              const int64_t *wtab, int rows,
                                                              int cols, float *out,
                                                              const int8_t *xl)
{
    PDL_START();
    __shared__ __align__(16) uint8_t kdsm[KD_SMEM(X2)];
    const int *tiles = DP(const int, 16);
    const int *off = DP(const int, 12);
    int tile = blockIdx.y;
    if (tile >= tiles[0]) {
        return;
    }
    int ex = tiles[1 + 2 * tile], q0 = tiles[2 + 2 * tile];
    int q1 = min(off[ex + 1], q0 + GM);
    size_t rb = (size_t)(cols / 32) * 18, nbx = (size_t)(cols / 32);
    const uint8_t *W = (const uint8_t *)(intptr_t)wtab[ex];
    if (gather) {
        kt_tile_dp4a<KT_Q4X, X2>(W, rb, rows, blockIdx.x * KT_BN, cols, xq, xs, xsum,
                                 DP(const int, 14) + q0, q1 - q0, out + (size_t)q0 * rows,
                                 (size_t)rows, kdsm, xl);
    } else {
        kt_tile_dp4a<KT_Q4X, X2>(W, rb, rows, blockIdx.x * KT_BN, cols, xq + (size_t)q0 * cols,
                                 xs + (size_t)q0 * nbx, xsum + (size_t)q0 * nbx, NULL, q1 - q0,
                                 out + (size_t)q0 * rows, (size_t)rows, kdsm,
                                 X2 ? xl + (size_t)q0 * cols : NULL);
    }
}

/* The products of large groups on dp4a: a GPU without the tensor cores and
 * with dp4a (sm_61); RECLANK_GPU_DP4A=0 keeps the float32 tiles (a test). */
int kt_dp4a_on(void)
{
    return !gg_caps.tc && dp4a_on();
}

/* RECLANK_GPU_KQ_X2=1: GP_KQ_LINEAR on dp4a with x in the int16 form (more
 * precision, twice the dp4a; scripts/check_dp4a.py tests the int16 form of
 * every format with it). Read at each launch. */
int kq_x2_on(void)
{
    const char *v = getenv("RECLANK_GPU_KQ_X2");
    return v != NULL && v[0] == '1';
}

/* The forms of this unit's template kernels that other units launch (build.py --instances). */
template __global__ void k_kq_dp4a<0, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<0, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<1, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<1, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<10, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<10, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<11, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<11, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<12, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<12, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<13, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<13, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<14, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<14, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<15, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<15, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<16, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<16, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<17, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<17, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<18, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<18, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<19, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<19, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<2, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<2, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<3, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<3, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<4, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<4, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<5, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<5, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<7, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<7, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<8, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<8, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<9, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_kq_dp4a<9, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_moe_gemm_q40_dp4a<0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, long const*, int, int, float*, signed char const*);
template __global__ void k_moe_gemm_q40_dp4a<1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, long const*, int, int, float*, signed char const*);
template __global__ void k_moe_gemm_q4x_dp4a<0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, long const*, int, int, float*, signed char const*);
template __global__ void k_moe_gemm_q4x_dp4a<1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, long const*, int, int, float*, signed char const*);
template __global__ void k_qmoe_dn_dp4a<0, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_dn_dp4a<0, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_dn_dp4a<1, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_dn_dp4a<1, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_dn_dp4a<2, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_dn_dp4a<2, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_dn_dp4a<3, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_dn_dp4a<3, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_dn_dp4a<4, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_dn_dp4a<4, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_dn_dp4a<5, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_dn_dp4a<5, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_dn_dp4a<7, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_dn_dp4a<7, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_dn_dp4a<8, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_dn_dp4a<8, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_dn_dp4a<9, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_dn_dp4a<9, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_gu_dp4a<0, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_gu_dp4a<0, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_gu_dp4a<1, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_gu_dp4a<1, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_gu_dp4a<2, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_gu_dp4a<2, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_gu_dp4a<3, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_gu_dp4a<3, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_gu_dp4a<4, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_gu_dp4a<4, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_gu_dp4a<5, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_gu_dp4a<5, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_gu_dp4a<7, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_gu_dp4a<7, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_gu_dp4a<8, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_gu_dp4a<8, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_gu_dp4a<9, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_gu_dp4a<9, 1, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_gu_dp4a<KT_NVX, 0, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);
template __global__ void k_qmoe_dn_dp4a<KT_NVX, 0, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, signed char const*);

/* The interface of qmoe_dp4a.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once
/* ---------- the products of large groups on dp4a (Pascal) ----------
 * kt_tile_dp4a: kt_tile (qmoe_tc.cu) for a GPU without the tensor cores. The
 * same inputs (x as int8 with xs and xsum for each block of 32, or the int16
 * form of KT_Q4X), the same loads of a step of 128 columns, and the same
 * values of each format: w = d q + mn for each block of 32 (two scales, of
 * the two halves of 16, for NV4, NVX, and Q6_K).
 *
 * The tile is 64 rows of x by 128 rows of w, 256 threads; a thread takes 4
 * rows of x (tg + 16 u) and 8 rows of w (rg + 16 i), as k_gemm_dp4a. For each
 * block of the step, the threads first decode the 128 rows of w once, to 8
 * words of 4 int8 values and their scales in shared memory (the fragments of
 * kt_tile, for all 4 places c of a row); then the inner loop is dp4a alone.
 * The int32 sum of a block (or of a half) is exact; the float32 sums go as
 * those of kt_tile, in another order. Its float: i2f_exact (|sum| < 2^22),
 * or with the int16 form of x a conversion (the sums of the unsigned codes
 * of Q4_K, Q5_K, Q5_1 and of the Q8 formats reach 2^23 to 2^26 there).
 *
 * One buffer: 48 KB of shared memory at most on Pascal (37 KB here, 45 KB
 * with the int16 form), given by the kernel (sm, KD_SMEM). */
#define KD_BM 64
#define KD_WS 12                   /* the words of a decoded row (8 and 4 of pad) */
#define KD_AW(X2) (KT_K * (1 + (X2)) + 16)
#define KD_SMEM(X2) (KD_BM * KD_AW(X2) + KT_BN * KT_RB + KD_BM * 8 * 4 + KT_BN * KD_WS * 4 + \
                     3 * KT_BN * 4)
/* Fast Q8_R tile (k_kq_dp4a<KT_Q8R, 0>): K_STEP=64 (2 blocks of 32), no bs->dw decode buffer,
 * 16.9 KB shared memory so 2 blocks fit per SM on Pascal (48 KB/SM). */
#define KD_Q8R_K 64
#define KD_Q8R_STRIDE 80
#define KD_Q8R_SMEM (KD_BM * KD_Q8R_STRIDE + KT_BN * KD_Q8R_STRIDE + KT_BN * 2 * 4 + KD_BM * 2 * 4)

/* The format of the tiles of dp4a for a type: kt_format, and Q5_K. */
__host__ __device__ __forceinline__ int kd_format(int type)
{
    return type == KQ_Q5_K ? KD_Q5K : kt_format(type);
}

/* kd_format, and the formats of the dense rows only (kt_iq_format): GP_KQ_LINEAR of a large group */
__host__ __device__ __forceinline__ int kd_dense_format(int type)
{
    return kd_format(type) >= 0 ? kd_format(type) : kt_iq_format(type);
}

/* kt_load_w (KD_Q5K there too) */
template <int F>
__device__ __forceinline__ void kd_load_w(uint8_t *dst, const uint8_t *wrow, int cols, int k0)
{
    if (F == KT_Q40) {
        /* the blocks of the step (4, or fewer at the end of the row: 704 columns
         * of the 26B's down rows): 18 bytes each, 4-byte copies (a row of 22
         * blocks, 396 bytes, keeps 4-byte alignment only) */
        int lane = threadIdx.x % 32, nbk = min(4, cols / 32 - k0 / 32);
        for (int i = lane; i < 18 * nbk / 4; i += 32) {
            cp_async4(dst + 4 * i, wrow + (size_t)(k0 / 32) * 18 + 4 * i);
        }
    } else {
        kt_load_w<F>(dst, wrow, cols, k0);
    }
}

/* The words c and 4 + c (values 4c..4c+3 and 16+4c..16+4c+3) of block bk of
 * row n of the step at k0 in bsb (the shared memory of the raw step). */
template <int F>
__device__ __forceinline__ void kd_frag(const uint8_t *bsb, int n, int bk, int k0, int c, uint32_t *b)
{
    if (F == KT_Q4X || F == KT_NVX) {
        /* the groups of 16 rows: row r of a group is byte lane r % 8 of a
         * word, its low (r < 8) or high 4 bits */
        int r = n % 16, rr = r % 8, sh = 4 * (r / 8);
        const uint8_t *blk = F == KT_Q4X ? bsb + (n / 16) * KT_GB4 + 288 * bk
                                         : bsb + (n / 16) * KT_GB + 16 + KQ_NVX_BB * bk;
        uint32_t qa = *(const uint32_t *)(blk + 32 * c + 4 * rr) >> sh;
        uint32_t qb = *(const uint32_t *)(blk + 32 * (4 + c) + 4 * rr) >> sh;
        if (F == KT_Q4X) {
            b[0] = __vsub4(qa & 0x0f0f0f0fu, 0x08080808u);
            b[1] = __vsub4(qb & 0x0f0f0f0fu, 0x08080808u);
        } else {
            b[0] = kt_e2m1x4(qa);
            b[1] = kt_e2m1x4(qb);
        }
    } else if (F == KT_NV4) {
        uint32_t q = *(const uint32_t *)(bsb + n * KT_RB + 16 * bk + 4 * c);
        b[0] = kt_e2m1x4(q);
        b[1] = kt_e2m1x4(q >> 4);
    } else if (F == KT_Q6K) {
        const uint8_t *rp = bsb + n * KT_RB;
        const uint8_t *ql = rp + 32 * (bk & 1);
        int sh = 4 * (bk >> 1);
        uint32_t l0 = (*(const uint32_t *)(ql + 4 * c) >> sh) & 0x0f0f0f0fu;
        uint32_t l1 = (*(const uint32_t *)(ql + 16 + 4 * c) >> sh) & 0x0f0f0f0fu;
        uint32_t h0 = (*(const uint32_t *)(rp + 64 + 4 * c) >> (2 * bk)) & 0x03030303u;
        uint32_t h1 = (*(const uint32_t *)(rp + 80 + 4 * c) >> (2 * bk)) & 0x03030303u;
        b[0] = __vsub4(l0 | (h0 << 4), 0x20202020u);
        b[1] = __vsub4(l1 | (h1 << 4), 0x20202020u);
    } else {
        kt_frag_k<F>(bsb + n * KT_RB, bk, k0, c, b);
    }
}

/* The scales of the two halves (dl, dh) and the term mn of block bk of row n. */
template <int F>
__device__ __forceinline__ void kd_scale(const uint8_t *bsb, int n, int bk, int k0, float *dl,
                                         float *dh, float *mn)
{
    *mn = 0.f;
    if (F == KT_Q4X) {
        const uint8_t *blk = bsb + (n / 16) * KT_GB4 + 288 * bk;
        *dl = *dh = __half2float(*(const __half *)(blk + 256 + 2 * (n % 16)));
    } else if (F == KT_NVX) {
        const uint8_t *gb = bsb + (n / 16) * KT_GB;
        const uint8_t *blk = gb + 16 + KQ_NVX_BB * bk;
        float gg = 128.f * *(const float *)gb;
        *dl = gg * kq_e4m3s(blk[256 + n % 16]);
        *dh = gg * kq_e4m3s(blk[272 + n % 16]);
    } else if (F == KT_NV4) {
        const uint8_t *rs = bsb + n * KT_RB;
        float gg = 0.5f * *(const float *)(rs + 72);
        *dl = gg * kq_e4m3(rs[64 + 2 * bk]);
        *dh = gg * kq_e4m3(rs[64 + 2 * bk + 1]);
    } else if (F == KD_Q5K) {
        kt_scale<KT_Q4K>(bsb + n * KT_RB, bk, k0, dl, mn);     /* the head of Q4_K */
        *dh = *dl;
    } else if (kt_iq(F) >= 0) {
        iq_scales<kt_iq(F) >= 0 ? kt_iq(F) : 0>(bsb + n * KT_RB, kt_iq_part<F>(bk, k0), dl, dh);
    } else if (F == KT_Q6K) {
        const uint8_t *rs = bsb + n * KT_RB;
        float d = kq_half(rs + 104);
        *dl = d * (float)(int8_t)rs[96 + 2 * bk];
        *dh = d * (float)(int8_t)rs[96 + 2 * bk + 1];
    } else {
        kt_scale<F>(bsb + n * KT_RB, bk, k0, dl, mn);
        *dh = *dl;
    }
}

/* kt_tile_dp4a's work for the rows of x of NU slices of 16 (thread rows tg + 16 u, u < NU): a tile of
 * mcount <= 16 NU rows (the experts' last tiles: Inkling's prompt groups' tiles were ~60% full, their rows past
 * mcount computed and not written). With the int16 form of x and two scales a block (X2, SPLIT: NVX, NV4, Q6K)
 * each row's words of w are read once for both planes, lo's dp4a chained onto 128 times hi's (the same exact isum),
 * and each sum's float step taken at once (the same fmaf of each acc in the same order): the bits of the 64-row
 * tile. The P6000, Inkling's gate and up on synthetic experts (~/scratch/pascal/ink/kd/bench.cu): 1.37x at 64% of
 * the rows, 1.15x full. */
template <int F, int X2, int NU, int A4 = 0>
__device__ void kt_tile_dp4a_nu(const uint8_t *w, size_t rb, int rows, int n0, int cols,
                             const int8_t *xq, const float *xs, const float *xsum, const int *xmap,
                             int mcount, float *out, size_t ostride, uint8_t *sm,
                             const int8_t *xl)
{
    constexpr bool SPLIT = kt_split(F);
    constexpr bool MN = F == KT_Q51 || F == KT_Q4K || F == KD_Q5K;
    constexpr int AW = KD_AW(X2);
    int8_t (*as_)[AW] = (int8_t (*)[AW])sm;
    uint8_t *bs = sm + KD_BM * AW;
    float (*ss)[8] = (float (*)[8])(bs + KT_BN * KT_RB);
    int (*dw)[KD_WS] = (int (*)[KD_WS])(&ss[KD_BM][0]);
    float *sdl = (float *)&dw[KT_BN][0], *sdh = sdl + KT_BN, *smn = sdh + KT_BN;
    const int tid = threadIdx.x, warp = tid / 32, rg = tid % 16, tg = tid / 16;
    /* KT_Q4X, KT_Q40: a last step of fewer than 4 blocks (cols a multiple of 32) */
    constexpr bool PART = F == KT_Q4X || F == KT_Q40;
    const int nb = cols / 32, steps = PART ? (cols + KT_K - 1) / KT_K : cols / KT_K;
    float acc[NU][8];
    #pragma unroll
    for (int u = 0; u < NU; ++u) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[u][i] = 0.f;
        }
    }
    auto xrow = [&](int m) {
        int mm = m < mcount ? m : mcount - 1;
        return xmap ? xmap[mm] : mm;
    };
    for (int st = 0; st < steps; ++st) {
        const int k0 = st * KT_K;
        const int nbk = PART ? min(4, nb - k0 / 32) : 4;
        /* the step: x, its scales, the raw rows of w (as kt_tile) */
        for (int e = tid; e < 16 * NU * KT_K / 16; e += blockDim.x) {
            int m = e / (KT_K / 16), kk = (e % (KT_K / 16)) * 16;
            if (!PART || kk < 32 * nbk) {
                cp_async16(&as_[m][kk], xq + (size_t)xrow(m) * cols + k0 + kk);
                if (X2) {
                    cp_async16(&as_[m][KT_K + kk], xl + (size_t)xrow(m) * cols + k0 + kk);
                }
            }
        }
        for (int e = tid; e < 16 * NU * 4; e += blockDim.x) {
            int m = e / 4, bk = e % 4;
            if (bk >= nbk) {
                continue;
            }
            size_t o = (size_t)xrow(m) * nb + k0 / 32 + bk;
            ss[m][bk] = xs[o];
            ss[m][4 + bk] = xsum[o];
        }
        if (F == KT_Q4X) {
            int nch = 18 * nbk;
            for (int e = tid; e < 8 * nch; e += blockDim.x) {
                int gi = e / nch, ch = e % nch;
                int grp = min(n0 / 16 + gi, rows / 16 - 1);
                cp_async16(bs + gi * KT_GB4 + 16 * ch,
                           w + (size_t)grp * 16 * rb + (size_t)(k0 / 32) * 288 + 16 * ch);
            }
        } else if (F == KT_NVX) {
            for (int e = tid; e < 8 * (KT_GB / 16); e += blockDim.x) {
                int gi = e / (KT_GB / 16), ch = e % (KT_GB / 16);
                int grp = min(n0 / 16 + gi, rows / 16 - 1);
                const uint8_t *src = w + (size_t)grp * 16 * rb +
                                     (ch == 0 ? 0 : 16 + (size_t)(k0 / 32) * KQ_NVX_BB + 16 * (ch - 1));
                cp_async16(bs + gi * KT_GB + 16 * ch, src);
            }
        } else {
            for (int n = warp; n < KT_BN; n += 8) {
                int row = min(n0 + n, rows - 1);
                kd_load_w<F>(bs + n * KT_RB, w + (size_t)row * rb, cols, k0);
            }
        }
        cp_async_commit();
        cp_async_wait0();
        __syncthreads();
        #pragma unroll 1
        for (int bk = 0; bk < nbk; ++bk) {
            /* decode: 2 threads a row, the places c = 2h, 2h + 1 */
            {
                int n = tid % KT_BN, h = tid / KT_BN;
                #pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    uint32_t b[2];
                    kd_frag<F>(bs, n, bk, k0, 2 * h + cc, b);
                    dw[n][2 * h + cc] = (int)b[0];
                    dw[n][4 + 2 * h + cc] = (int)b[1];
                }
                if (h == 0) {
                    kd_scale<F>(bs, n, bk, k0, &sdl[n], &sdh[n], &smn[n]);
                }
            }
            __syncthreads();
            const int kk = bk * 32;
            /* the parts with a scale of their own: the block, or its two
             * halves (SPLIT); for each, the sums of the planes of x (the int16
             * form: 128 times those of hi, then lo); with A4 each half has its
             * own activation scale in ss[m][bk] (hp 0) and ss[m][4 + bk] (hp 1) */
            constexpr int NH = SPLIT ? 2 : 1;
            #pragma unroll
            for (int hp = 0; hp < NH; ++hp) {
                float s[NU];
                #pragma unroll
                for (int u = 0; u < NU; ++u) {
                    s[u] = ss[tg + 16 * u][(A4 && hp) ? (4 + bk) : bk];
                }
                int isum[NU][8];
                if (X2 && SPLIT) {
                    /* both planes from one load of each row's words: 128 (sum of hi) + (sum of lo), lo's dp4a
                     * chained onto hi << 7 (exact: kt_tile_dp4a's isum) */
                    int4 ah[NU], al[NU];
                    #pragma unroll
                    for (int u = 0; u < NU; ++u) {
                        ah[u] = *(const int4 *)&as_[tg + 16 * u][kk + 16 * hp];
                        al[u] = *(const int4 *)&as_[tg + 16 * u][KT_K + kk + 16 * hp];
                    }
                    const float *dd = hp ? sdh : sdl;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int4 b = *(const int4 *)&dw[rg + 16 * i][4 * hp];
                        const float d = dd[rg + 16 * i];
                        #pragma unroll
                        for (int u = 0; u < NU; ++u) {
                            int th = rc_dp4a(b.x, ah[u].x, 0);
                            th = rc_dp4a(b.y, ah[u].y, th);
                            th = rc_dp4a(b.z, ah[u].z, th);
                            th = rc_dp4a(b.w, ah[u].w, th);
                            int tl = rc_dp4a(b.x, al[u].x, th * 128);
                            tl = rc_dp4a(b.y, al[u].y, tl);
                            tl = rc_dp4a(b.z, al[u].z, tl);
                            tl = rc_dp4a(b.w, al[u].w, tl);
                            /* (the float step of the epilogue below, at once: the same fmaf of each acc) */
                            acc[u][i] = fmaf((float)tl, s[u] * d, acc[u][i]);
                        }
                    }
                    continue;
                } else {
                #pragma unroll
                for (int u = 0; u < NU; ++u) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        isum[u][i] = 0;
                    }
                }
                #pragma unroll 1
                for (int p = 0; p <= X2; ++p) {
                    if (X2 && p == 1) {
                        #pragma unroll
                        for (int u = 0; u < NU; ++u) {
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                isum[u][i] *= 128;
                            }
                        }
                    }
                    #pragma unroll
                    for (int hw = SPLIT ? hp : 0; hw < (SPLIT ? hp + 1 : 2); ++hw) {
                        int4 a[NU];
                        #pragma unroll
                        for (int u = 0; u < NU; ++u) {
                            a[u] = *(const int4 *)&as_[tg + 16 * u][p * KT_K + kk + 16 * hw];
                        }
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            int4 b = *(const int4 *)&dw[rg + 16 * i][4 * hw];
                            #pragma unroll
                            for (int u = 0; u < NU; ++u) {
                                isum[u][i] = rc_dp4a(b.x, a[u].x, isum[u][i]);
                                isum[u][i] = rc_dp4a(b.y, a[u].y, isum[u][i]);
                                isum[u][i] = rc_dp4a(b.z, a[u].z, isum[u][i]);
                                isum[u][i] = rc_dp4a(b.w, a[u].w, isum[u][i]);
                            }
                        }
                    }
                }
                }
                const float *dd = hp ? sdh : sdl;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float d = dd[rg + 16 * i];
                    #pragma unroll
                    for (int u = 0; u < NU; ++u) {
                        float f = X2 ? (float)isum[u][i] : i2f_exact(isum[u][i]);
                        acc[u][i] = fmaf(f, s[u] * d, acc[u][i]);
                    }
                }
            }
            if (MN) {
                #pragma unroll
                for (int u = 0; u < NU; ++u) {
                    float su = ss[tg + 16 * u][4 + bk];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[u][i] = fmaf(su, smn[rg + 16 * i], acc[u][i]);
                    }
                }
            }
            __syncthreads();
        }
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

/* A tile: out[m * ostride + n] for m < mcount (rows of x: xmap[m], or m)
 * and n0 <= n < n0 + 128 (n < rows) of w (rb bytes each), as kt_tile; by the slices of 16 rows the tile has
 * (kt_tile_dp4a_nu). */
template <int F, int X2 = 0, int A4 = 0>
__device__ void kt_tile_dp4a(const uint8_t *w, size_t rb, int rows, int n0, int cols,
                             const int8_t *xq, const float *xs, const float *xsum, const int *xmap,
                             int mcount, float *out, size_t ostride, uint8_t *sm,
                             const int8_t *xl = NULL)
{
    const int nu = (mcount + 15) / 16;
    if (nu >= 4) {
        kt_tile_dp4a_nu<F, X2, 4, A4>(w, rb, rows, n0, cols, xq, xs, xsum, xmap, mcount, out, ostride, sm, xl);
    } else if (nu == 3) {
        kt_tile_dp4a_nu<F, X2, 3, A4>(w, rb, rows, n0, cols, xq, xs, xsum, xmap, mcount, out, ostride, sm, xl);
    } else if (nu == 2) {
        kt_tile_dp4a_nu<F, X2, 2, A4>(w, rb, rows, n0, cols, xq, xs, xsum, xmap, mcount, out, ostride, sm, xl);
    } else {
        kt_tile_dp4a_nu<F, X2, 1, A4>(w, rb, rows, n0, cols, xq, xs, xsum, xmap, mcount, out, ostride, sm, xl);
    }
}
template <int F, int X2>
__global__ void __launch_bounds__(256, 2) k_kq_dp4a(const gp_rec *r, const int64_t *e,
                                                    const int8_t *xq, const float *xs,
                                                    const float *xsum, int unused,
                                                    const int8_t *xl);
template <int KFG, int X2, int A4 = 0>
__global__ void __launch_bounds__(256, 2) k_qmoe_gu_dp4a(const gp_rec *r, const int64_t *e,
                                                         const int8_t *xq, const float *xs,
                                                         const float *xsum, int shared,
                                                         const int8_t *xl);
template <int KFD, int X2, int A4 = 0>
__global__ void __launch_bounds__(256, 2) k_qmoe_dn_dp4a(const gp_rec *r, const int64_t *e,
                                                         const int8_t *xq, const float *xs,
                                                         const float *xsum, int shared,
                                                         const int8_t *xl);
template <int X2>
__global__ void __launch_bounds__(256, 2) k_moe_gemm_q40_dp4a(const gp_rec *r, const int64_t *e,
                                                              const int8_t *xq, const float *xs,
                                                              const float *xsum, int gather,
                                                              const int64_t *wtab, int rows,
                                                              int cols, float *out,
                                                              const int8_t *xl);

/* k_moe_q40_x2: k_moe_gemm_q40_dp4a<1> (Q4_0 experts, x in the int16 form) in
 * a tile of its own. kt_tile_dp4a decodes the 128 rows of w of each block of
 * 32 columns to int8 words in shared memory (two barriers a block), and its
 * inner loop loads the words of w for each plane of x. Here a step of 128
 * columns loads x (both planes), its scales, and the raw codes of w (16 bytes
 * a block and row, and the scale as a float), with two barriers; a thread
 * keeps the words of x of its 4 pairs in registers and reads the 16 bytes of
 * a row of w once for both planes. The codes stay 0..15 in dp4a, and the 8
 * comes off with the sums of x: sum (c - 8) q = sum c q - 8 sum q, all exact
 * in int32, so isum = 128 (sum of hi) + (sum of lo) is that of kt_tile_dp4a,
 * and the float steps (fmaf((float) isum, s d, acc) block by block) are its own:
 * the same bits. Thread (tg, rg) = (tid / 16, tid % 16): pairs tg + 16 u, rows
 * rg + 16 i of the tile (64 pairs by 128 rows), as kt_tile_dp4a. */
#define Q40T_XS 144                 /* the bytes of a row of x of a step (128 and 16 of pad) */
#define Q40T_WS 80                  /* the bytes of the codes of a row of w of a step (64 and 16) */
__global__ void __launch_bounds__(256, 2) k_moe_q40_x2(const gp_rec *r, const int64_t *e, const int8_t *xq,
                                                       const float *xs, int gather, const int64_t *wtab,
                                                       int rows, int cols, float *out, const int8_t *xl);
int q40_tile_on(void);
int moe_q40_mode(void);
int q4x_x2_on(void);
template <int X2>
__global__ void __launch_bounds__(256, 2) k_moe_gemm_q4x_dp4a(const gp_rec *r, const int64_t *e,
                                                              const int8_t *xq, const float *xs,
                                                              const float *xsum, int gather,
                                                              const int64_t *wtab, int rows,
                                                              int cols, float *out,
                                                              const int8_t *xl);
int kt_dp4a_on(void);
int kq_x2_on(void);

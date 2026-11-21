/* The interface of qmoe_tc.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once
/* ---------- the products of large groups on the tensor cores (Qwen3.8) ----------
 * QWEN38_PLAN.md, phase 5. As k_gemm_q8: x as int8 with a scale for each 32
 * values (kq_quant_x: xs, and xsum = xs * the sum of the 32 int8 values),
 * and mma.sync m16n8k32 on the int8 values of 32 columns. Each format of w
 * gives, for each block of 32 values of a row, int8 values q, a scale d and
 * a term mn with w = d q + (the same mn for all 32 values). So
 *
 *     sum over the block of w x = xs d (the int32 sum of q x) + mn xsum.
 *
 *     Q8_R   the rows of the GPU (int8 values, then float16 scales): mn = 0
 *     Q8_0   blocks of 34 bytes: mn = 0
 *     Q5_1   w = d q + m (q of 5 bits): mn = m
 *     Q4_0   blocks of 18 bytes, w = d (q - 8): the int8 values q - 8, mn = 0 (one convention for
 *            the tensor cores, the dp4a tiles and k_moe_gemm_q40_dp4a)
 *     Q4_K   w = d sc q - dmin mb (sub-blocks of 32 of a block of 256)
 *
 * A tile is BM rows of x (tokens or pairs) by 128 rows of w, with 8 warps;
 * the steps of 128 columns come to shared memory by cp.async in NS
 * buffers. A step of a row of w holds its bytes for the 128 columns (the
 * head of the block of 256 and 64 bytes of values for Q4_K). */
#define KT_BN 128
#define KT_K 128
#define KT_RB 144                           /* the bytes of a row of w in a step (136 used) */
enum { KT_Q8R = 0, KT_Q80 = 1, KT_Q51 = 2, KT_Q4K = 3, KT_NV4 = 4, KT_NVX = 5, KT_Q4X = 6, KT_Q6K = 7,
       KT_Q40 = 9, KT_IQ4NL = 10, KT_IQ4XS = 11, KT_Q3K = 12, KT_IQ3S = 13, KT_IQ3XXS = 14, KT_IQ2XXS = 15,
       KT_IQ2XS = 16, KT_IQ2S = 17, KT_IQ1S = 18, KT_IQ1M = 19 };
/* KD_Q5K: Q5_K (the dense rows of the tensor cores and the dp4a tiles; not an expert format). A step of
 * 128 columns is half a block of 176 bytes; a row of a step holds the head (d, dmin, the 12 bytes of
 * scales), the 32 bytes of high bits (all; bit j is sub-block j), and the 64 bytes of low 4 bits of the
 * half (112 bytes). */
#define KD_Q5K 8
/* KT_IQ4NL .. KT_IQ1M (kernels/quant/iq.cuh; dense rows only): a row of a step holds the whole block
 * of 256 values of the step (IQ4_NL: its 4 blocks of 32), as it is; part j of it is 4 h + bk for the
 * half h of the block (IQ4_NL: bk). Q3_K, IQ2_XS, IQ2_S and IQ1_M have a scale for each 16 (iq_split:
 * the sums of the two halves, as Q6_K). Q2_K (a min for each 16) has no tiles: the float ones. */
__host__ __device__ constexpr int kt_iq(int f)
{
    return f == KT_IQ4NL ? KQ_IQ4_NL : f == KT_IQ4XS ? KQ_IQ4_XS : f == KT_Q3K ? KQ_Q3_K :
           f == KT_IQ3S ? KQ_IQ3_S : f == KT_IQ3XXS ? KQ_IQ3_XXS : f == KT_IQ2XXS ? KQ_IQ2_XXS :
           f == KT_IQ2XS ? KQ_IQ2_XS : f == KT_IQ2S ? KQ_IQ2_S : f == KT_IQ1S ? KQ_IQ1_S : f == KT_IQ1M ? KQ_IQ1_M : -1;
}

/* the tile format of the dense rows of these types, or -1 */
__host__ __device__ __forceinline__ int kt_iq_format(int type)
{
    return type == KQ_IQ4_NL ? KT_IQ4NL : type == KQ_IQ4_XS ? KT_IQ4XS : type == KQ_Q3_K ? KT_Q3K :
           type == KQ_IQ3_S ? KT_IQ3S : type == KQ_IQ3_XXS ? KT_IQ3XXS : type == KQ_IQ2_XXS ? KT_IQ2XXS :
           type == KQ_IQ2_XS ? KT_IQ2XS : type == KQ_IQ2_S ? KT_IQ2S : type == KQ_IQ1_S ? KT_IQ1S :
           type == KQ_IQ1_M ? KT_IQ1M : -1;
}

/* a tile format with a scale for each 16 (the sums of the two halves) */
__host__ __device__ constexpr bool kt_split(int f)
{
    return f == KT_NV4 || f == KT_NVX || f == KT_Q6K || (kt_iq(f) >= 0 && iq_split(kt_iq(f)));
}

/* the part of the block in a row of the step at k0 (kt_iq) */
template <int F>
__device__ __forceinline__ int kt_iq_part(int bk, int k0)
{
    return F == KT_IQ4NL ? bk : 4 * ((k0 / 128) % 2) + bk;
}
/* KT_Q6K (the RQ6_K experts, RQ6_MIX_PLAN.md): a step of 128 columns is half
 * a Q6_K block; a row of a step holds its 64 bytes of low 4 bits, 32 of high
 * 2 bits, 8 int8 scales, and d (106 bytes). Block bk of the step: the
 * values - 32 as int8, a scale d sc for each 16 (the sums of the two halves,
 * as NVFP4). The blocks of 210 bytes are only 2-aligned: plain loads. */
/* KT_Q4X (the KQ_Q4X experts of the 26B): 8 groups of the 4 blocks of the
 * step, no head. cols can end in a part of a step (704: 22 blocks). */
#define KT_GB4 (4 * 288)
/* KT_NVX: a step of a tile holds the 8 groups of its 128 rows, each the 16
 * bytes of its head and the 4 blocks of the step (KT_GB bytes). */
#define KT_GB (16 + 4 * KQ_NVX_BB)

/* mma.sync m16n8k16 on int8 values: the two halves of a block of 32 of NVFP4
 * (a scale for each 16 values) have sums of their own. */
__device__ __forceinline__ void mma16816s8(int *c, uint32_t a0, uint32_t a1, uint32_t b0)
{
#if RC_SM80
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(b0));
#else
    __trap();
#endif
}

__host__ __device__ __forceinline__ int kt_format(int type)
{
    return type == KQ_Q8_R ? KT_Q8R : type == KQ_Q8_0 ? KT_Q80 : type == KQ_Q5_1 ? KT_Q51 : type == KQ_Q4_0 ? KT_Q40 :
           type == KQ_Q4_K ? KT_Q4K : type == KQ_NV4 ? KT_NV4 : type == KQ_NVX ? KT_NVX :
           type == KQ_Q6_K ? KT_Q6K : -1;
}

/* x (n rows of cols values) to int8, with xs and xsum for each block of 32. */
__device__ __forceinline__ void kq_quant_x_dev(const float *x, int8_t *q, float *xs, float *xsum, size_t blocks)
{
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t bi = tid / 8;
    bool live = bi < blocks;
    float4 v = live ? *(const float4 *)(x + tid * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
    quant8_block(v, live, bi, threadIdx.x % 8, q, xs, xsum);
}
__global__ void k_kq_quant_x(const float *x, int8_t *q, float *xs, float *xsum, size_t blocks);
__global__ void k_kq_quant_x_rec(const gp_rec *rp, const int64_t *re, int k, int8_t *q, float *xs, float *xsum,
                                 size_t blocks);

/* Copy the bytes of row `row` of w for the step at column k0 to dst. */
template <int F>
__device__ __forceinline__ void kt_load_w(uint8_t *dst, const uint8_t *wrow, int cols, int k0)
{
    int lane = threadIdx.x % 32;       /* called by one warp for each row, lanes split the copies */
    if (F == KT_Q8R) {
        if (lane < 8) {
            cp_async16(dst + 16 * lane, wrow + k0 + 16 * lane);
        } else if (lane == 8) {
            cp_async8(dst + 128, wrow + cols + k0 / 16);
        }
    } else if (F == KT_Q80) {
        if (lane < 17) {
            cp_async8(dst + 8 * lane, wrow + (size_t)(k0 / 32) * 34 + 8 * lane);
        }
    } else if (F == KT_Q51) {
        if (lane < 6) {
            cp_async16(dst + 16 * lane, wrow + (size_t)(k0 / 32) * 24 + 16 * lane);
        }
    } else if (F == KT_Q40) {
        /* 4 blocks of 18 bytes (8-aligned: the rows are 72 bytes a step) */
        if (lane < 9) {
            cp_async8(dst + 8 * lane, wrow + (size_t)(k0 / 32) * 18 + 8 * lane);
        }
    } else if (F == KT_Q6K) {
        /* 53 halfwords: ql (32), qh (16), the 8 scales (4), d (1) */
        const uint8_t *blk = wrow + (size_t)(k0 / 256) * 210;
        int h = (k0 / 128) % 2;
        for (int i = lane; i < 53; i += 32) {
            int o = i < 32 ? 64 * h + 2 * i : i < 48 ? 128 + 32 * h + 2 * (i - 32)
                  : i < 52 ? 192 + 8 * h + 2 * (i - 48) : 208;
            *(uint16_t *)(dst + 2 * i) = *(const uint16_t *)(blk + o);
        }
    } else if (F == KD_Q5K) {
        const uint8_t *blk = wrow + (size_t)(k0 / 256) * 176;
        if (lane < 3) {
            cp_async16(dst + 16 * lane, blk + 16 * lane);
        } else if (lane < 7) {
            cp_async16(dst + 16 * lane, blk + 48 + 64 * ((k0 / 128) % 2) + 16 * (lane - 3));
        }
    } else if (kt_iq(F) >= 0) {
        /* the block of the step (2-aligned: halfword copies, as KT_Q6K) */
        constexpr int T = kt_iq(F), NB = T == KQ_IQ4_NL ? 72 : iq_bb(T);
        const uint8_t *src = T == KQ_IQ4_NL ? wrow + (size_t)(k0 / 32) * 18 : wrow + (size_t)(k0 / 256) * NB;
        for (int i = lane; i < NB / 2; i += 32) {
            ((uint16_t *)dst)[i] = ((const uint16_t *)src)[i];
        }
    } else if (F == KT_NV4) {
        /* the codes of the 4 blocks (64 bytes, 16-aligned), their 8 scales, the
         * scale of the matrix: 64 + 8 + 4 bytes of shared memory */
        if (lane < 4) {
            cp_async16(dst + 16 * lane, wrow + k0 / 2 + 16 * lane);
        } else if (lane == 4) {
            cp_async8(dst + 64, wrow + cols / 2 + k0 / 16);
        } else if (lane == 5) {
            cp_async4(dst + 72, wrow + cols / 2 + cols / 16);
        }
    } else {
        const uint8_t *blk = wrow + (size_t)(k0 / 256) * 144;
        if (lane == 0) {
            cp_async16(dst, blk);
        } else if (lane < 5) {
            cp_async16(dst + 16 * lane, blk + 16 + 64 * ((k0 / 128) % 2) + 16 * (lane - 1));
        }
    }
}

__device__ __forceinline__ uint32_t kt_hi4(uint32_t h)
{
    return ((h & 1) << 4) | ((h & 2) << 11) | ((h & 4) << 18) | ((h & 8) << 25);
}

/* The two registers of the fragment of B (values 4c..4c+3 and 16+4c.. of
 * block bk of the step) of a row in shared memory. */
template <int F>
__device__ __forceinline__ void kt_frag(const uint8_t *rp, int bk, int c, uint32_t *b)
{
    if (F == KT_Q8R) {
        b[0] = *(const uint32_t *)(rp + bk * 32 + 4 * c);
        b[1] = *(const uint32_t *)(rp + bk * 32 + 16 + 4 * c);
    } else if (F == KT_Q40) {
        /* Q4_0: 18 bytes a block (the scale, 16 bytes: value i the low 4 bits of
         * byte i, value i + 16 the high), each nibble minus 8 */
        const uint8_t *q = rp + bk * 18 + 2;
        uint32_t u = (uint32_t)*(const uint16_t *)(q + 4 * c) | ((uint32_t)*(const uint16_t *)(q + 4 * c + 2) << 16);
        b[0] = __vsub4(u & 0x0f0f0f0fu, 0x08080808u);
        b[1] = __vsub4((u >> 4) & 0x0f0f0f0fu, 0x08080808u);
    } else if (F == KT_Q80) {
        const uint8_t *q = rp + bk * 34 + 2;
        b[0] = (uint32_t)*(const uint16_t *)(q + 4 * c) | ((uint32_t)*(const uint16_t *)(q + 4 * c + 2) << 16);
        b[1] = (uint32_t)*(const uint16_t *)(q + 16 + 4 * c) |
               ((uint32_t)*(const uint16_t *)(q + 16 + 4 * c + 2) << 16);
    } else if (F == KT_Q51) {
        const uint8_t *blk = rp + bk * 24;
        uint32_t qh = *(const uint32_t *)(blk + 4);
        uint32_t u = *(const uint32_t *)(blk + 8 + 4 * c);
        b[0] = (u & 0x0f0f0f0fu) | kt_hi4(qh >> (4 * c));
        b[1] = ((u >> 4) & 0x0f0f0f0fu) | kt_hi4(qh >> (16 + 4 * c));
    } else {
        const uint8_t *qs = rp + 16 + 32 * (bk / 2);
        int sh = 4 * (bk % 2);
        b[0] = (*(const uint32_t *)(qs + 4 * c) >> sh) & 0x0f0f0f0fu;
        b[1] = (*(const uint32_t *)(qs + 16 + 4 * c) >> sh) & 0x0f0f0f0fu;
    }
}

/* kt_frag for the formats whose words depend on the step (k0): Q5_K's high bits, the parts of kt_iq. */
template <int F>
__device__ __forceinline__ void kt_frag_k(const uint8_t *rp, int bk, int k0, int c, uint32_t *b)
{
    if constexpr (kt_iq(F) >= 0) {
        iq_words<kt_iq(F)>(rp, kt_iq_part<F>(bk, k0), c, b);
    } else if constexpr (F == KD_Q5K) {
        const uint8_t *qs = rp + 48 + 32 * (bk / 2);
        int sh = 4 * (bk % 2), sb = 4 * ((k0 / 128) % 2) + bk;
        uint32_t l0 = (*(const uint32_t *)(qs + 4 * c) >> sh) & 0x0f0f0f0fu;
        uint32_t l1 = (*(const uint32_t *)(qs + 16 + 4 * c) >> sh) & 0x0f0f0f0fu;
        uint32_t h0 = (*(const uint32_t *)(rp + 16 + 4 * c) >> sb) & 0x01010101u;
        uint32_t h1 = (*(const uint32_t *)(rp + 32 + 4 * c) >> sb) & 0x01010101u;
        b[0] = l0 | (h0 << 4);
        b[1] = l1 | (h1 << 4);
    } else {
        kt_frag<F>(rp, bk, c, b);
    }
}

/* The scale d and the term mn of block bk of the step at k0 of a row (KD_Q5K: the head of Q4_K). */
template <int F>
__device__ __forceinline__ void kt_scale(const uint8_t *rp, int bk, int k0, float *d, float *mn)
{
    if constexpr (kt_iq(F) >= 0) {
        float d1;
        iq_scales<kt_iq(F)>(rp, kt_iq_part<F>(bk, k0), d, &d1);
        *mn = 0.f;
        return;
    }
    if (F == KT_Q8R) {
        *d = __half2float(*(const __half *)(rp + 128 + 2 * bk));
        *mn = 0.f;
    } else if (F == KT_Q80) {
        *d = kq_half(rp + bk * 34);
        *mn = 0.f;
    } else if (F == KT_Q40) {
        *d = kq_half(rp + bk * 18);
        *mn = 0.f;
    } else if (F == KT_Q51) {
        *d = kq_half(rp + bk * 24);
        *mn = kq_half(rp + bk * 24 + 2);
    } else {
        int sc, m;
        kq_scale_min(rp + 4, 4 * ((k0 / 128) % 2) + bk, &sc, &m);
        *d = kq_half(rp) * (float)sc;
        *mn = -kq_half(rp + 2) * (float)m;
    }
}

/* A tile: out[m * ostride + n] for m < mcount (rows of x: xmap[m], or m)
 * and n0 <= n < n0 + 128 (n < rows) of w (rb bytes each). */
/* X2 (KT_Q4X, and the split formats: Inkling's KT_NVX prompt rows): the int16 form of x (k_quant_x2), xl its
 * lo plane with the rows of xq; a row of a step holds the hi values, then the lo values. */
/* A4 (FP4-Local's prompt rows, kernels/moe/b12x.cu; KT_NVX only): x the codes of NVFP4 (twice the E2M1
 * values), xs the scale of the first 16 of each block of 32 and xsum that of the second: each half's
 * sum times its own scale. */
template <int F, int BM, int NS, int X2 = 0, int A4 = 0>
__device__ void kt_tile(const uint8_t *w, size_t rb, int rows, int n0, int cols,
                        const int8_t *xq, const float *xs, const float *xsum, const int *xmap,
                        int mcount, float *out, size_t ostride, uint8_t *sm,
                        const int8_t *xl = NULL)
{
    const int MI = BM / 32;             /* the 16-row parts of a warp */
    constexpr int AW = KT_K * (1 + X2) + 16;
    int8_t (*as_)[BM][AW] = (int8_t (*)[BM][AW])sm;
    uint8_t (*bs)[KT_BN][KT_RB] = (uint8_t (*)[KT_BN][KT_RB])(sm + NS * BM * AW);
    float (*ss)[BM][8] = (float (*)[BM][8])(sm + NS * (BM * AW + KT_BN * KT_RB));
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int wm = (warp / 4) * (BM / 2), wn = (warp % 4) * 32;
    int g = lane / 4, c = lane % 4;
    int nb = cols / 32, steps = F == KT_Q4X ? (cols + KT_K - 1) / KT_K : cols / KT_K;
    float acc[MI][4][4];
    #pragma unroll
    for (int i = 0; i < MI; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
        }
    }
    auto xrow = [&](int m) {
        int mm = m < mcount ? m : mcount - 1;
        return xmap ? xmap[mm] : mm;
    };
    auto load = [&](int st, int b) {
        int k0 = st * KT_K;
        /* the blocks of the step (4, or fewer at the end of a KT_Q4X row) */
        int nbk = F == KT_Q4X ? min(4, nb - k0 / 32) : 4;
        for (int e = threadIdx.x; e < BM * KT_K / 16; e += blockDim.x) {
            int m = e / (KT_K / 16), kk = (e % (KT_K / 16)) * 16;
            if (F != KT_Q4X || kk < 32 * nbk) {
                cp_async16(&as_[b][m][kk], xq + (size_t)xrow(m) * cols + k0 + kk);
                if (X2) {
                    cp_async16(&as_[b][m][KT_K + kk], xl + (size_t)xrow(m) * cols + k0 + kk);
                }
            }
        }
        for (int e = threadIdx.x; e < BM * 4; e += blockDim.x) {
            int m = e / 4, bk = e % 4;
            if (F == KT_Q4X && bk >= nbk) {
                continue;
            }
            size_t o = (size_t)xrow(m) * nb + k0 / 32 + bk;
            cp_async4(&ss[b][m][bk], xs + o);
            cp_async4(&ss[b][m][4 + bk], xsum + o);
        }
        if (F == KT_Q4X) {
            uint8_t *gs = &bs[b][0][0];
            int nch = 18 * nbk;         /* 288 bytes a block */
            for (int e = threadIdx.x; e < 8 * nch; e += blockDim.x) {
                int gi = e / nch, ch = e % nch;
                int grp = min(n0 / 16 + gi, rows / 16 - 1);
                cp_async16(gs + gi * KT_GB4 + 16 * ch,
                           w + (size_t)grp * 16 * rb + (size_t)(k0 / 32) * 288 + 16 * ch);
            }
        } else if (F == KT_NVX) {
            /* 8 groups: the head, then the 4 blocks of the step */
            uint8_t *gs = &bs[b][0][0];
            for (int e = threadIdx.x; e < 8 * (KT_GB / 16); e += blockDim.x) {
                int gi = e / (KT_GB / 16), ch = e % (KT_GB / 16);
                int grp = min(n0 / 16 + gi, rows / 16 - 1);
                const uint8_t *src = w + (size_t)grp * 16 * rb +
                                     (ch == 0 ? 0 : 16 + (size_t)(k0 / 32) * KQ_NVX_BB + 16 * (ch - 1));
                cp_async16(gs + gi * KT_GB + 16 * ch, src);
            }
        } else {
            for (int n = warp; n < KT_BN; n += 8) {
                int row = min(n0 + n, rows - 1);
                kt_load_w<F>(bs[b][n], w + (size_t)row * rb, cols, k0);
            }
        }
        cp_async_commit();
    };
    for (int st = 0; st < NS - 1; ++st) {
        if (st < steps) {
            load(st, st);
        } else {
            cp_async_commit();
        }
    }
    for (int st = 0; st < steps; ++st) {
        int b = st % NS;
#if RC_SM80
        if (NS == 2) {
            asm volatile("cp.async.wait_group 0;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 1;\n" ::);
        }
#endif
        __syncthreads();
        if (st + NS - 1 < steps) {
            load(st + NS - 1, (st + NS - 1) % NS);
        } else {
            cp_async_commit();
        }
        int k0 = st * KT_K;
        if (F == KT_Q4X) {
            int nbk = min(4, nb - k0 / 32);
            #pragma unroll
            for (int bk = 0; bk < 4; ++bk) {
                if (bk >= nbk) {
                    break;
                }
                uint32_t bf[4][2];
                float dw[4][2];
                #pragma unroll
                for (int jg = 0; jg < 2; ++jg) {
                    const uint8_t *blk = &bs[b][0][0] + (wn / 16 + jg) * KT_GB4 + 288 * bk;
                    uint32_t qa = *(const uint32_t *)(blk + 32 * c + 4 * g);
                    uint32_t qb = *(const uint32_t *)(blk + 32 * (4 + c) + 4 * g);
                    bf[2 * jg][0] = __vsub4(qa & 0x0f0f0f0fu, 0x08080808u);
                    bf[2 * jg][1] = __vsub4(qb & 0x0f0f0f0fu, 0x08080808u);
                    bf[2 * jg + 1][0] = __vsub4((qa >> 4) & 0x0f0f0f0fu, 0x08080808u);
                    bf[2 * jg + 1][1] = __vsub4((qb >> 4) & 0x0f0f0f0fu, 0x08080808u);
                    const __half *d = (const __half *)(blk + 256);
                    #pragma unroll
                    for (int sb = 0; sb < 2; ++sb) {
                        dw[2 * jg + sb][0] = __half2float(d[8 * sb + 2 * c]);
                        dw[2 * jg + sb][1] = __half2float(d[8 * sb + 2 * c + 1]);
                    }
                }
                #pragma unroll
                for (int i = 0; i < MI; ++i) {
                    int r0 = wm + i * 16, kk = bk * 32;
                    uint32_t a[4], al[4];
                    a[0] = *(const uint32_t *)&as_[b][r0 + g][kk + 4 * c];
                    a[1] = *(const uint32_t *)&as_[b][r0 + g + 8][kk + 4 * c];
                    a[2] = *(const uint32_t *)&as_[b][r0 + g][kk + 4 * c + 16];
                    a[3] = *(const uint32_t *)&as_[b][r0 + g + 8][kk + 4 * c + 16];
                    if (X2) {
                        al[0] = *(const uint32_t *)&as_[b][r0 + g][KT_K + kk + 4 * c];
                        al[1] = *(const uint32_t *)&as_[b][r0 + g + 8][KT_K + kk + 4 * c];
                        al[2] = *(const uint32_t *)&as_[b][r0 + g][KT_K + kk + 4 * c + 16];
                        al[3] = *(const uint32_t *)&as_[b][r0 + g + 8][KT_K + kk + 4 * c + 16];
                    }
                    float s0 = ss[b][r0 + g][bk], s1 = ss[b][r0 + g + 8][bk];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int ci[4] = {0, 0, 0, 0};
                        if (X2) {
                            mma16832_x2(ci, a, al, bf[j]);
                        } else {
                            mma16832(ci, a, bf[j]);
                        }
                        acc[i][j][0] += i2f_exact(ci[0]) * s0 * dw[j][0];
                        acc[i][j][1] += i2f_exact(ci[1]) * s0 * dw[j][1];
                        acc[i][j][2] += i2f_exact(ci[2]) * s1 * dw[j][0];
                        acc[i][j][3] += i2f_exact(ci[3]) * s1 * dw[j][1];
                    }
                }
            }
            continue;
        }
        if (kt_split(F)) {
            #pragma unroll
            for (int bk = 0; bk < 4; ++bk) {
                uint32_t bf[4][2];
                float dl[4][2], dh[4][2];
                if constexpr (kt_iq(F) >= 0) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        kt_frag_k<F>(bs[b][wn + j * 8 + g], bk, k0, c, bf[j]);
                        #pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            iq_scales<kt_iq(F)>(bs[b][wn + j * 8 + 2 * c + h], kt_iq_part<F>(bk, k0), &dl[j][h],
                                                &dh[j][h]);
                        }
                    }
                } else if (F == KT_Q6K) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint8_t *rp = bs[b][wn + j * 8 + g];
                        const uint8_t *ql = rp + 32 * (bk & 1);
                        int sh = 4 * (bk >> 1);
                        uint32_t l0 = (*(const uint32_t *)(ql + 4 * c) >> sh) & 0x0f0f0f0fu;
                        uint32_t l1 = (*(const uint32_t *)(ql + 16 + 4 * c) >> sh) & 0x0f0f0f0fu;
                        uint32_t h0 = (*(const uint32_t *)(rp + 64 + 4 * c) >> (2 * bk)) & 0x03030303u;
                        uint32_t h1 = (*(const uint32_t *)(rp + 80 + 4 * c) >> (2 * bk)) & 0x03030303u;
                        bf[j][0] = __vsub4(l0 | (h0 << 4), 0x20202020u);
                        bf[j][1] = __vsub4(l1 | (h1 << 4), 0x20202020u);
                        #pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const uint8_t *rs = bs[b][wn + j * 8 + 2 * c + h];
                            float d = kq_half(rs + 104);
                            dl[j][h] = d * (float)(int8_t)rs[96 + 2 * bk];
                            dh[j][h] = d * (float)(int8_t)rs[96 + 2 * bk + 1];
                        }
                    }
                } else if (F == KT_NVX) {
                    /* rows wn .. wn + 31: 2 groups; a group gives the
                     * fragments of rows g and g + 8 from 2 loads */
                    #pragma unroll
                    for (int jg = 0; jg < 2; ++jg) {
                        const uint8_t *gb = &bs[b][0][0] + (wn / 16 + jg) * KT_GB;
                        const uint8_t *blk = gb + 16 + KQ_NVX_BB * bk;
                        float gg = 128.f * *(const float *)gb;
                        uint32_t qa = *(const uint32_t *)(blk + 32 * c + 4 * g);
                        uint32_t qb = *(const uint32_t *)(blk + 32 * (4 + c) + 4 * g);
                        bf[2 * jg][0] = kt_e2m1x4(qa);
                        bf[2 * jg][1] = kt_e2m1x4(qb);
                        bf[2 * jg + 1][0] = kt_e2m1x4(qa >> 4);
                        bf[2 * jg + 1][1] = kt_e2m1x4(qb >> 4);
                        #pragma unroll
                        for (int sb = 0; sb < 2; ++sb) {
                            #pragma unroll
                            for (int h = 0; h < 2; ++h) {
                                int rr = 8 * sb + 2 * c + h;
                                dl[2 * jg + sb][h] = gg * kq_e4m3s(blk[256 + rr]);
                                dh[2 * jg + sb][h] = gg * kq_e4m3s(blk[272 + rr]);
                            }
                        }
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint32_t q = *(const uint32_t *)(bs[b][wn + j * 8 + g] + 16 * bk + 4 * c);
                        bf[j][0] = kt_e2m1x4(q);
                        bf[j][1] = kt_e2m1x4(q >> 4);
                        #pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const uint8_t *rs = bs[b][wn + j * 8 + 2 * c + h];
                            float gg = 0.5f * *(const float *)(rs + 72);
                            dl[j][h] = gg * kq_e4m3(rs[64 + 2 * bk]);
                            dh[j][h] = gg * kq_e4m3(rs[64 + 2 * bk + 1]);
                        }
                    }
                }
                #pragma unroll
                for (int i = 0; i < MI; ++i) {
                    int r0 = wm + i * 16, kk = bk * 32;
                    uint32_t a[4];
                    a[0] = *(const uint32_t *)&as_[b][r0 + g][kk + 4 * c];
                    a[1] = *(const uint32_t *)&as_[b][r0 + g + 8][kk + 4 * c];
                    a[2] = *(const uint32_t *)&as_[b][r0 + g][kk + 4 * c + 16];
                    a[3] = *(const uint32_t *)&as_[b][r0 + g + 8][kk + 4 * c + 16];
                    float s0 = ss[b][r0 + g][bk], s1 = ss[b][r0 + g + 8][bk];
                    if (X2) {
                        /* (the int16 form of x: 128 times the hi plane's sums plus the lo plane's, exact in int32) */
                        uint32_t al[4];
                        al[0] = *(const uint32_t *)&as_[b][r0 + g][KT_K + kk + 4 * c];
                        al[1] = *(const uint32_t *)&as_[b][r0 + g + 8][KT_K + kk + 4 * c];
                        al[2] = *(const uint32_t *)&as_[b][r0 + g][KT_K + kk + 4 * c + 16];
                        al[3] = *(const uint32_t *)&as_[b][r0 + g + 8][KT_K + kk + 4 * c + 16];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            int cl[4] = {0, 0, 0, 0}, ch[4] = {0, 0, 0, 0};
                            mma16816s8(cl, a[0], a[1], bf[j][0]);
                            mma16816s8(ch, a[2], a[3], bf[j][1]);
                            #pragma unroll
                            for (int u = 0; u < 4; ++u) {
                                cl[u] *= 128;
                                ch[u] *= 128;
                            }
                            mma16816s8(cl, al[0], al[1], bf[j][0]);
                            mma16816s8(ch, al[2], al[3], bf[j][1]);
                            acc[i][j][0] += s0 * (i2f_exact(cl[0]) * dl[j][0] + i2f_exact(ch[0]) * dh[j][0]);
                            acc[i][j][1] += s0 * (i2f_exact(cl[1]) * dl[j][1] + i2f_exact(ch[1]) * dh[j][1]);
                            acc[i][j][2] += s1 * (i2f_exact(cl[2]) * dl[j][0] + i2f_exact(ch[2]) * dh[j][0]);
                            acc[i][j][3] += s1 * (i2f_exact(cl[3]) * dl[j][1] + i2f_exact(ch[3]) * dh[j][1]);
                        }
                        continue;
                    }
                    if (A4) {
                        float s0h = ss[b][r0 + g][4 + bk], s1h = ss[b][r0 + g + 8][4 + bk];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            int cl[4] = {0, 0, 0, 0}, ch[4] = {0, 0, 0, 0};
                            mma16816s8(cl, a[0], a[1], bf[j][0]);
                            mma16816s8(ch, a[2], a[3], bf[j][1]);
                            acc[i][j][0] += s0 * i2f_exact(cl[0]) * dl[j][0] + s0h * i2f_exact(ch[0]) * dh[j][0];
                            acc[i][j][1] += s0 * i2f_exact(cl[1]) * dl[j][1] + s0h * i2f_exact(ch[1]) * dh[j][1];
                            acc[i][j][2] += s1 * i2f_exact(cl[2]) * dl[j][0] + s1h * i2f_exact(ch[2]) * dh[j][0];
                            acc[i][j][3] += s1 * i2f_exact(cl[3]) * dl[j][1] + s1h * i2f_exact(ch[3]) * dh[j][1];
                        }
                        continue;
                    }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int cl[4] = {0, 0, 0, 0}, ch[4] = {0, 0, 0, 0};
                        mma16816s8(cl, a[0], a[1], bf[j][0]);
                        mma16816s8(ch, a[2], a[3], bf[j][1]);
                        acc[i][j][0] += s0 * (i2f_exact(cl[0]) * dl[j][0] + i2f_exact(ch[0]) * dh[j][0]);
                        acc[i][j][1] += s0 * (i2f_exact(cl[1]) * dl[j][1] + i2f_exact(ch[1]) * dh[j][1]);
                        acc[i][j][2] += s1 * (i2f_exact(cl[2]) * dl[j][0] + i2f_exact(ch[2]) * dh[j][0]);
                        acc[i][j][3] += s1 * (i2f_exact(cl[3]) * dl[j][1] + i2f_exact(ch[3]) * dh[j][1]);
                    }
                }
            }
            continue;
        }
        #pragma unroll
        for (int bk = 0; bk < 4; ++bk) {
            uint32_t bf[4][2];
            float dw[4][2], mw[4][2];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                kt_frag_k<F>(bs[b][wn + j * 8 + g], bk, k0, c, bf[j]);
                kt_scale<F>(bs[b][wn + j * 8 + 2 * c], bk, k0, &dw[j][0], &mw[j][0]);
                kt_scale<F>(bs[b][wn + j * 8 + 2 * c + 1], bk, k0, &dw[j][1], &mw[j][1]);
            }
            #pragma unroll
            for (int i = 0; i < MI; ++i) {
                int r0 = wm + i * 16, kk = bk * 32;
                uint32_t a[4];
                a[0] = *(const uint32_t *)&as_[b][r0 + g][kk + 4 * c];
                a[1] = *(const uint32_t *)&as_[b][r0 + g + 8][kk + 4 * c];
                a[2] = *(const uint32_t *)&as_[b][r0 + g][kk + 4 * c + 16];
                a[3] = *(const uint32_t *)&as_[b][r0 + g + 8][kk + 4 * c + 16];
                float s0 = ss[b][r0 + g][bk], s1 = ss[b][r0 + g + 8][bk];
                float u0 = ss[b][r0 + g][4 + bk], u1 = ss[b][r0 + g + 8][4 + bk];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int ci[4] = {0, 0, 0, 0};
                    mma16832(ci, a, bf[j]);
                    acc[i][j][0] += i2f_exact(ci[0]) * s0 * dw[j][0] + u0 * mw[j][0];
                    acc[i][j][1] += i2f_exact(ci[1]) * s0 * dw[j][1] + u0 * mw[j][1];
                    acc[i][j][2] += i2f_exact(ci[2]) * s1 * dw[j][0] + u1 * mw[j][0];
                    acc[i][j][3] += i2f_exact(ci[3]) * s1 * dw[j][1] + u1 * mw[j][1];
                }
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < MI; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int n = n0 + wn + j * 8 + 2 * c;
            int m = wm + i * 16 + g;
            if (m < mcount) {
                if (n < rows) out[(size_t)m * ostride + n] = acc[i][j][0];
                if (n + 1 < rows) out[(size_t)m * ostride + n + 1] = acc[i][j][1];
            }
            if (m + 8 < mcount) {
                if (n < rows) out[(size_t)(m + 8) * ostride + n] = acc[i][j][2];
                if (n + 1 < rows) out[(size_t)(m + 8) * ostride + n + 1] = acc[i][j][3];
            }
        }
    }
}

#define KT_SMEM(BM, NS) ((size_t)(NS) * ((BM) * (KT_K + 16) + KT_BN * KT_RB + (BM) * 8 * 4))
#define KT_SMEM_X2(BM, NS) ((size_t)(NS) * ((BM) * (2 * KT_K + 16) + KT_BN * KT_RB + (BM) * 8 * 4))
template <int F>
__global__ void __launch_bounds__(256) k_kq_tc(const gp_rec *r, const int64_t *e, const int8_t *xq,
                                               const float *xs, const float *xsum);
__global__ void __launch_bounds__(256) k_kq_gemm(const gp_rec *r, const int64_t *e);

/* GP_KQ_GROUP_MOE: the experts of a large group on the GPU.
 *
 *     h, val, idx, t, k, E, hidden, inner, tgate, tup, tdown, gtype, dtype,
 *     sgate, sup, sdown, stype, slog, work, act, act2, de, out, nreal
 *
 * tgate, tup, tdown give the device address of each expert (a hot slot, or
 * the buffer of the copies of GP_FETCH). The shared expert is expert E.
 * k_qmoe_sort sorts the pairs (token, expert) of the first nreal tokens by
 * expert, and makes the tiles of at most 64 pairs of one expert. Then the
 * gate and up rows, silu(gate) up, the down rows, and the sum. */
struct qmoe_w {
    int *cnt, *start, *ptok, *pof, *tiles;
};

__device__ __forceinline__ qmoe_w qmoe_work(const gp_rec *r, const int64_t *e)
{
    int E = DI(5), P = DI(3) * DI(4) + DI(3);
    qmoe_w w;
    w.cnt = DP(int, 18) + 8;
    w.start = w.cnt + E + 2;
    w.ptok = w.start + E + 2;
    w.pof = w.ptok + P;
    w.tiles = w.pof + P;
    return w;
}
__global__ void __launch_bounds__(1024) k_qmoe_sort_par(const gp_rec *r, const int64_t *e);
int qmoe_sort_par_on(void);
__global__ void k_qmoe_sort(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(256) k_qmoe_gu(const gp_rec *r, const int64_t *e, int w0 = 0, int wn = 0);
__global__ void k_qmoe_act(const gp_rec *r, const int64_t *e, int rot, int w0 = 0, int wn = 0);
__global__ void __launch_bounds__(256) k_qmoe_dn(const gp_rec *r, const int64_t *e, int w0 = 0, int wn = 0);
__global__ void k_qmoe_sum(const gp_rec *r, const int64_t *e, int w0 = 0, int wn = 0);
__global__ void __launch_bounds__(1024) k_qmoe_place(const gp_rec *r, const int64_t *e);
template <int KFG, int A4 = 0>
__global__ void __launch_bounds__(256) k_qmoe_gu_tc(const gp_rec *r, const int64_t *e,
                                                    const int8_t *xq, const float *xs,
                                                    const float *xsum, int skip_shared = 0,
                                                    int w0 = 0, int wn = 0);
template <int KFD, int A4 = 0>
__global__ void __launch_bounds__(256) k_qmoe_dn_tc(const gp_rec *r, const int64_t *e,
                                                    const int8_t *xq, const float *xs,
                                                    const float *xsum, int skip_shared = 0,
                                                    int w0 = 0, int wn = 0);
template <int X2>
__global__ void __launch_bounds__(256) k_moe_gemm_q4x(const gp_rec *r, const int64_t *e,
                                                      const int8_t *xq, const float *xs,
                                                      const float *xsum, int gather,
                                                      const int64_t *wtab, int rows, int cols,
                                                      float *out, const int8_t *xl);

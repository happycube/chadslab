/* The interface of step.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once
/* DeepSeek V4.1 Flash on the GPU (DEEPSEEK_V41_PLAN.md 3, Phase 3): the records
 * of a decode step other than the products (types.cu). The forms are those of
 * the CPU model in near mode (reclank/models/deepseek41/model.py): float32
 * activations, and the roundings that are part of the model as the reference
 * does them (the window rows to E4M3 with power-of-two scales for each 32,
 * the compressed rows to FP4 with E4M3 scales for each 16, the index keys and
 * queries to FP4 with E8M0 scales for each 32).
 *
 * The quantizers ported from DeepSeek V4.1 Flash's reference code
 * (deepseek-ai/DeepSeek-V4.1-Flash-1017, inference/kernel.py; MIT License;
 * Copyright (c) 2023 DeepSeek). See THIRD_PARTY_NOTICES.md.
 *
 * The records read the position from the environment at run time (a slot),
 * so one graph serves every step; the records of the compressor do nothing
 * on a step that does not end a group of ratio tokens. The grids of the
 * indexer and the top-k are those of the longest cache (maxn) and stop at
 * the entries of the step.
 *
 * The hyper-connections have 4 streams (hc): the 24 mixes of a sublayer are
 * kept raw ([t, 24], k_ds_hc_mix), and each record that uses them makes the
 * coefficients it needs (ds_hc_coef: the sigmoids and the Sinkhorn of 4 x 4).
 */
#include "common.cuh"

#define DS_HC 4
#define DS_NMIX ((2 + DS_HC) * DS_HC)
#define DS_NCOEF (DS_HC + DS_HC * DS_HC)      /* the post q and comb of a token (GP_DS_HC_PRE's coef) */

/* The E4M3 code of x, a value E4M3 holds exactly (the sign of a zero kept). */
__device__ __forceinline__ uint32_t ds_e4m3_code(float x)
{
    uint32_t sg = signbit(x) ? 0x80u : 0u;
    float a = fabsf(x);
    if (a == 0.f) {
        return sg;
    }
    int ex;
    frexpf(a, &ex);
    int e = ex - 1;
    if (e < -6) {
        return sg | (uint32_t)(int)(a * 512.f);            /* a subnormal: m 2^-9 */
    }
    return sg | (uint32_t)((e + 7) << 3) | (uint32_t)(int)((a / ldexpf(1.f, e) - 1.f) * 8.f);
}

/* The E2M1 code of y, an E2M1 value (the sign of a zero kept). */
__device__ __forceinline__ uint32_t ds_e2m1_code(float y)
{
    float a = fabsf(y);
    uint32_t c = a < 2.f ? (uint32_t)(a * 2.f) : a < 4.f ? (uint32_t)a + 2u : a == 4.f ? 6u : 7u;
    return c | (signbit(y) ? 8u : 0u);
}

/* Value col of row (all the lanes of a warp call it, a block of the FP8 and
 * FP4 forms in adjacent lanes): v the value, q the value over the block's
 * scale (its code), scale_byte the scale's byte (E8M0 or E4M3). */
__device__ __forceinline__ void ds_rst(void *base, size_t row, int col, int hd, int form, float v, float q,
                                       uint32_t scale_byte)
{
    if (form == 0) {
        ((float *)base)[row * hd + col] = v;
        return;
    }
    if (form == 1) {
        ((uint16_t *)base)[row * hd + col] = (uint16_t)(__float_as_uint(v) >> 16);
        return;
    }
    uint8_t *rw = (uint8_t *)base + row * ds_rb(hd, form);
    int bs = form == 4 ? 16 : 32;
    if (form == 2) {
        rw[col] = (uint8_t)ds_e4m3_code(q);
        if (col % 32 == 0) {
            rw[hd + col / 32] = (uint8_t)scale_byte;
        }
        return;
    }
    uint32_t c = ds_e2m1_code(q);
    uint32_t hi = __shfl_down_sync(RC_FULL_MASK, c, 1);
    if ((col & 1) == 0) {
        rw[col / 2] = (uint8_t)(c | (hi << 4));
    }
    if (col % bs == 0) {
        rw[hd / 2 + col / bs] = (uint8_t)scale_byte;
    }
}

/* the bytes of value col of row (and of its block's scale): a copy between
 * rows of the same form (the window rows: forms 1 and 2) */
__device__ __forceinline__ void ds_rcopy(void *dst, size_t drow, const void *src, size_t srow, int col, int hd,
                                         int form)
{
    size_t rb = ds_rb(hd, form);
    uint8_t *d = (uint8_t *)dst + drow * rb;
    const uint8_t *sp = (const uint8_t *)src + srow * rb;
    if (form <= 1) {
        int w = form == 0 ? 4 : 2;
        for (int k = 0; k < w; ++k) {
            d[col * w + k] = sp[col * w + k];
        }
        return;
    }
    d[col] = sp[col];
    if (col % 32 == 0) {
        d[hd + col / 32] = sp[hd + col / 32];
    }
}

/* kq_round_e4m3 of the CPU (mxx.c): nearest, ties to even, saturated at 448. */
__device__ __forceinline__ float ds_round_e4m3(float v)
{
    float a = fabsf(v);
    if (a == 0.f) {
        return v;
    }
    int ex;
    frexpf(a, &ex);
    ex -= 1;
    if (ex < -6) {
        ex = -6;
    }
    float step = ldexpf(1.f, ex - 3);
    float q = rintf(a / step) * step;
    q = fminf(q, 448.f);
    return v < 0.f ? -q : q;
}

/* fast_round_scale of the reference: 2^ceil(log2 v) from the bits (kq_pow2_ceil). */
__device__ __forceinline__ float ds_pow2_ceil(float v)
{
    uint32_t u = __float_as_uint(v);
    int ex = (int)((u >> 23) & 0xff) - 127 + ((u & 0x7fffff) != 0);
    return __uint_as_float((uint32_t)(ex + 127) << 23);
}

/* E2M1 of |v| <= 6: nearest of 0, 0.5, 1, 1.5, 2, 3, 4, 6, ties to the even
 * code (model.py _e2m1_round). */
__device__ __forceinline__ float ds_round_e2m1(float v)
{
    float a = fabsf(v), q;
    if (a < 2.f) {
        q = rintf(a * 2.f) * 0.5f;
    } else if (a < 4.f) {
        q = rintf(a);
    } else {
        q = rintf(a * 0.5f) * 2.f;
    }
    return copysignf(q, v);
}

/* fp4_act_quant of the reference on blocks of bs (16 or 32) adjacent lanes:
 * the value of this lane after the rounding. All lanes of the warp call it. */
__device__ __forceinline__ void ds_fp4_parts(float v, int bs, bool e4m3_scale, float *yq, float *sc)
{
    float amax = fabsf(v);
    for (int o = bs / 2; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(RC_FULL_MASK, amax, o));
    }
    float s;
    if (e4m3_scale) {
        s = ds_round_e4m3(fmaxf(amax, 6.f * 0.001953125f) / 6.f);
    } else {
        s = ds_pow2_ceil(__fmul_rn(fmaxf(amax, 6.f * __uint_as_float(0x00800000u)), 0.16666667f));
    }
    *yq = ds_round_e2m1(fminf(fmaxf(v / s, -6.f), 6.f));
    *sc = s;
}

/* the value after the rounding (the E2M1 value times the scale) */
__device__ __forceinline__ float ds_fp4(float v, int bs, bool e4m3_scale)
{
    float y, s;
    ds_fp4_parts(v, bs, e4m3_scale, &y, &s);
    return __fmul_rn(y, s);
}

/* act_quant of the reference (E4M3, a power-of-two scale for each 32) on the
 * 32 lanes of a warp: the value of this lane after the rounding. */
__device__ __forceinline__ float ds_act_e4m3(float v)
{
    float amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(RC_FULL_MASK, amax, o));
    }
    float sc = ds_pow2_ceil(__fmul_rn(fmaxf(amax, 1e-4f), 1.f / 448.f));
    float y = fminf(fmaxf(v / sc, -448.f), 448.f);
    return __fmul_rn(ds_round_e4m3(y), sc);
}

/* The rotation of the pair (a, b) by (c, s), without contractions (the
 * float32 operations of model.py rope). Lane parity odd gives the second. */
__device__ __forceinline__ float ds_rot(float a, float b, float c, float s, int odd)
{
    return odd ? __fadd_rn(__fmul_rn(a, s), __fmul_rn(b, c)) : __fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s));
}

__device__ __forceinline__ float ds_sigmoid(float v)
{
    return 1.f / (1.f + expf(-v));
}

/* The coefficients of a sublayer from its raw mixes (model.py hc_mixes): pre
 * p, post q, and comb [j][k] after the Sinkhorn. */
__device__ void ds_hc_coef(const float *raw, const float *sc, const float *base, float eps, int iters,
                           float *p, float *q, float *comb)
#if defined(__CUDA_ARCH__)
{
    for (int k = 0; k < DS_HC; ++k) {
        if (p) {
            p[k] = ds_sigmoid(raw[k] * sc[0] + base[k]) + eps;
        }
        if (q) {
            q[k] = 2.f * ds_sigmoid(raw[DS_HC + k] * sc[1] + base[DS_HC + k]);
        }
    }
    if (!comb) {
        return;
    }
    float c[DS_HC][DS_HC];
    for (int j = 0; j < DS_HC; ++j) {
        float m = -INFINITY;
        for (int k = 0; k < DS_HC; ++k) {
            c[j][k] = raw[2 * DS_HC + DS_HC * j + k] * sc[2] + base[2 * DS_HC + DS_HC * j + k];
            m = fmaxf(m, c[j][k]);
        }
        float s = 0.f;
        for (int k = 0; k < DS_HC; ++k) {
            c[j][k] = expf(c[j][k] - m);
            s += c[j][k];
        }
        for (int k = 0; k < DS_HC; ++k) {
            c[j][k] = c[j][k] / s + eps;
        }
    }
    for (int it = 0; it < iters; ++it) {
        if (it > 0) {
            for (int j = 0; j < DS_HC; ++j) {
                float s = 0.f;
                for (int k = 0; k < DS_HC; ++k) {
                    s += c[j][k];
                }
                for (int k = 0; k < DS_HC; ++k) {
                    c[j][k] /= s + eps;
                }
            }
        }
        for (int k = 0; k < DS_HC; ++k) {
            float s = 0.f;
            for (int j = 0; j < DS_HC; ++j) {
                s += c[j][k];
            }
            for (int j = 0; j < DS_HC; ++j) {
                c[j][k] /= s + eps;
            }
        }
    }
    for (int j = 0; j < DS_HC; ++j) {
        for (int k = 0; k < DS_HC; ++k) {
            comb[DS_HC * j + k] = c[j][k];
        }
    }
}
#else
;
#endif

/* ds_hc_coef's post q and comb by a warp (all 32 lanes call it): lane 4 j + k (and its copy in
 * lanes 16-31) the entry [j][k]; each sum of a row or a column gathered by shuffles and added in
 * ds_hc_coef's order, so the same floats. One thread took 20 iterations of 32 divisions: 25 us a
 * k_ds_hc_post, 80 of them a step. */
__device__ void ds_hc_coef_warp(const float *raw, const float *sc, const float *base, float eps, int iters,
                                float *q, float *comb)
#if defined(__CUDA_ARCH__)
{
    const int lane = threadIdx.x % 32, l = lane & 15, j = l >> 2, k = l & 3, half = lane & 16;
    if (lane < DS_HC) {
        q[lane] = 2.f * ds_sigmoid(raw[DS_HC + lane] * sc[1] + base[DS_HC + lane]);
    }
    float c = raw[2 * DS_HC + DS_HC * j + k] * sc[2] + base[2 * DS_HC + DS_HC * j + k];
    float v[DS_HC];
#pragma unroll
    for (int i = 0; i < DS_HC; ++i) {
        v[i] = __shfl_sync(RC_FULL_MASK, c, half + DS_HC * j + i);
    }
    float m = -INFINITY;
#pragma unroll
    for (int i = 0; i < DS_HC; ++i) {
        m = fmaxf(m, v[i]);
    }
    c = expf(c - m);
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < DS_HC; ++i) {
        s += __shfl_sync(RC_FULL_MASK, c, half + DS_HC * j + i);
    }
    c = c / s + eps;
    for (int it = 0; it < iters; ++it) {
        if (it > 0) {
            s = 0.f;
#pragma unroll
            for (int i = 0; i < DS_HC; ++i) {
                s += __shfl_sync(RC_FULL_MASK, c, half + DS_HC * j + i);
            }
            c /= s + eps;
        }
        s = 0.f;
#pragma unroll
        for (int i = 0; i < DS_HC; ++i) {
            s += __shfl_sync(RC_FULL_MASK, c, half + DS_HC * i + k);
        }
        c /= s + eps;
    }
    if (lane < DS_HC * DS_HC) {
        comb[lane] = c;
    }
}
#else
;
#endif
__global__ void __launch_bounds__(256) k_ds_hc_mix(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(1024) k_ds_hc_pre(const gp_rec *r, const int64_t *e);

/* The y of a post at (j, c): operand ky0 float [t, dim], or with operand k64 set the float64 sum of the
 * GPU's pairs (GP_DS_COMBINE's operand 9) plus row j of the CPU's float64 sums (operand kcpu: pinned,
 * read past the caches; not when the count of operand kcnt, the cold experts of a step, is 0: the GPU
 * did not wait for the CPU then), as a float; then plus y2 (operand ky2) when given. */
__device__ __forceinline__ float ds_post_y(const gp_rec *r, const int64_t *e, int ky0, int ky2, int kcpu, int kcnt,
                                           int k64, int j, int dim, int c)
{
    float y;
    if (r->tag[k64] != GP_T_NONE && DI(k64)) {
        double v = DP(const double, ky0)[(size_t)j * dim + c];
        if (r->tag[kcpu] != GP_T_NONE && DP(const double, kcpu) != NULL &&
            (r->tag[kcnt] == GP_T_NONE || DP(const int, kcnt) == NULL || *DP(const int, kcnt) > 0)) {
            v += __ldcv(DP(const double, kcpu) + (size_t)j * dim + c);
        }
        y = (float)v;
    } else {
        y = DP(const float, ky0)[(size_t)j * dim + c];
    }
    const float *y2 = DP(const float, ky2);
    if (y2) {
        y += y2[(size_t)j * dim + c];
    }
    return y;
}
__global__ void __launch_bounds__(256) k_ds_hc_post(const gp_rec *r, const int64_t *e);

/* GP_DS_HC_STEP: the GP_DS_HC_POST of a sublayer, then the GP_DS_HC_MIX and the GP_DS_HC_PRE of the
 * next, in one kernel. Operands: y [t, dim] (or float64 with y64), y2 or null, cpu (pinned float64) or
 * null, its count or null (ds_post_y), h [t, 4, dim] (in place), coef [t, 20] (the post's q, comb), fn
 * [24, 4 dim], raw [t, 24] (out: the next sublayer's mixes), praw [t, 24] or null, psc, pbase (the
 * pre's p: ds_hc_coef; null: stream 0), w [dim], x [t, dim] (out: the pre), nsc, nbase, ncoef [t, 20]
 * (out: the next post's q and comb from raw), part [t, DS_HCS_NB, 26] (scratch), cnt [t] (int, 0
 * between runs), t, dim, eps, hc_eps, iters, y64. A block of DS_HCS_C columns for each (block,
 * token): warp w the post of stream w % 4 on half w / 4 of the columns, warps 0, 1 x = sum_k p_k h_k,
 * each warp 3 of the 24 mixes; the block's sums of the mixes, of h^2 and of x^2 to part; the last
 * block of a token (a counter) puts all the blocks' sums in shared memory, adds them (a warp for each,
 * in a fixed order), writes raw, scales x by its norm and w (warps 1-7) and makes ncoef (warp 0). The
 * sums in another order than the three kernels': other bits (the same for a token alone and in a
 * group). 14.7 us a record against 18.6 for the three (and the 15.4 of k_ds_combine at the FFN's).
 * Tried: 128 columns a block, a column a thread (2 warps an SM read fn: 28 us); 32 columns and 4
 * warps (17 us: the last block's sums one L2 load after another, then its 96 threads' scaling). */
#define DS_HCS_C 64             /* the columns of a block */
#define DS_HCS_T 256            /* its threads: 8 warps */
#define DS_HCS_W (DS_HCS_T / 32)
#define DS_HCS_NB 128           /* the most blocks of a token (dim <= 8192) */
#define DS_HCS_S (DS_NMIX + 2)
__global__ void __launch_bounds__(DS_HCS_T) k_ds_hc_step(const gp_rec *r, const int64_t *e);
__global__ void k_ds_rope(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(256) k_ds_fp4(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(512) k_ds_win_write(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(512) k_ds_ring_put(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(512) k_ds_ring_restore(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(256) k_ds_stream_mean(const gp_rec *r, const int64_t *e);

/* The first position at or after pos that ends a group of ratio tokens. */
__device__ __forceinline__ int64_t ds_first_end(int64_t pos, int ratio)
{
    return pos + (ratio - 1 - pos % ratio);
}
__global__ void __launch_bounds__(512) k_ds_compress(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(512) k_ds_compress_state(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(512) k_ds_compress_fix(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(512) k_ds_cmp_write(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(256) k_ds_idx_score(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(256) k_ds_cand(const gp_rec *r, const int64_t *e);

__device__ __forceinline__ uint32_t ds_key(float v)
{
    uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

/* The exclusive prefix sum of v over a block of 1024 threads; *total gets the
 * sum. All threads call it. */
__device__ int ds_scan1024(int v, int *total)
#if defined(__CUDA_ARCH__)
{
    __shared__ int ws[32];
    int lane = threadIdx.x % 32, w = threadIdx.x / 32;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) {
        int y = __shfl_up_sync(RC_FULL_MASK, x, o);
        if (lane >= o) {
            x += y;
        }
    }
    __syncthreads();
    if (lane == 31) {
        ws[w] = x;
    }
    __syncthreads();
    if (w == 0) {
        int s = ws[lane];
        for (int o = 1; o < 32; o <<= 1) {
            int y = __shfl_up_sync(RC_FULL_MASK, s, o);
            if (lane >= o) {
                s += y;
            }
        }
        ws[lane] = s;
    }
    __syncthreads();
    int before = (w > 0 ? ws[w - 1] : 0) + x - v;
    *total = ws[31];
    return before;
}
#else
;
#endif
__global__ void __launch_bounds__(1024) k_ds_topk(const gp_rec *r, const int64_t *e);

/* GP_DS_TOPK_MERGE: chunk [t, cs] (the scores of the units c0 .. c0 + cs),
 * pos, ratio, bs, k, sel [t, k] (int32), cnt [t] (int32), vals [t, k], cs, t,
 * c0, first, mask [t, mstride] (bytes, or null), mstride, last. The top k of
 * DS_TOPK over a row in chunks (DS_TOPK needs all the scores of the row at
 * once: [t, n]): for query j (n = ceil(((pos + j + 1) / ratio) / bs) units,
 * as DS_TOPK), the k best of its k best so far (sel, vals, cnt; none when
 * first) and the units of the chunk below n, ties to the lower index. The
 * ones so far are all below the chunk, so the choice is DS_TOPK's over the
 * units up to the end of the chunk; in ascending order of index. last: the
 * mask of DS_TOPK (1 for a chosen score above -inf, else 0). The radix
 * select of k_ds_topk over the row (the ones so far, then the chunk). */
#define DS_TOPK_MAXK 2048
__global__ void __launch_bounds__(1024) k_ds_topk_merge(const gp_rec *r, const int64_t *e);

/* GP_DS_ATTN: q [t, H, hd], ring [win, hd], pos, win, ckv [*, hd] (or null),
 * sel [t, maxk] (int32), cnt [t] (int32), sink [H], out [t, H, hd], H, hd,
 * scale, maxk, kvq [t, hd], t, partials (or null), mode (1: DSpark; 2: the
 * window from operand 18 on, bounded replay), the form
 * of the caches (1 bfloat16, 2 the smallest: ds_cf). Query j (position p = pos + j) over its window
 * (the positions p - win + 1 .. p: before pos from the ring, from pos on the
 * rows of the group in kvq) and its selected compressed entries: softmax
 * with a sink for each head (model.py sparse_attn); the keys are the values.
 * A block for each DS_AHB heads of a query. */
#define DS_AHB 4
#define DS_AMAX (128 + 2048)
/* Operand 15 (or null): the partials of a split over the keys (a step:
 * blockIdx.z of DS_ASPLIT ranges of the keys), [t, H, DS_ASPLIT, hd + 2]
 * (the max, the sum of the exps, the output not yet divided); then
 * k_ds_attn_join adds them with the sink. */
#define DS_ASPLIT 8
__global__ void __launch_bounds__(256) k_ds_attn(const gp_rec *r, const int64_t *e);

/* The keys of query j of GP_DS_ATTN (the window, the group's rows, the
 * selected compressed entries): lo, the rows from the ring (nr), the first
 * row of the group (g0) and its rows (ng); the count of the selected
 * entries (nsel). */
struct ds_aspan {
    int64_t lo;
    int nr, g0, ng, nsel;
};

__device__ __forceinline__ ds_aspan ds_attn_span(const gp_rec *r, const int64_t *e, int j)
{
    int win = DI(3);
    int64_t pos = di(r, e, 2), p = pos + j;
    ds_aspan sp;
    sp.lo = p - win + 1 > 0 ? p - win + 1 : 0;
    sp.nr = sp.lo < pos ? (int)(pos - sp.lo) : 0;
    sp.g0 = sp.lo > pos ? (int)(sp.lo - pos) : 0;
    sp.ng = j - sp.g0 + 1;
    int mode = r->tag[16] != GP_T_NONE ? DI(16) : 0;
    if (mode & 2) {
        int64_t w0 = di(r, e, 18);
        sp.lo = sp.lo > w0 ? sp.lo : w0;
        sp.nr = sp.lo < pos ? (int)(pos - sp.lo) : 0;
        sp.g0 = sp.lo > pos ? (int)(sp.lo - pos) : 0;
        sp.ng = j - sp.g0 + 1;
    }
    if (mode & 1) {
        sp.nr = (int)(pos < win ? pos : win);
        sp.lo = pos - sp.nr;
        sp.g0 = 0;
        sp.ng = DI(14);
    }
    sp.nsel = DP(const void, 4) ? DP(const int, 6)[j] : 0;
    return sp;
}
__global__ void __launch_bounds__(256) k_ds_attn_keys(const gp_rec *r, const int64_t *e);

/* Then k_ds_attn_s: the work and the arithmetic of k_ds_attn (with the keys
 * split) for DS_SHB heads a block, the keys float32 from operand 19 (L2):
 * the scores of key m by warp (m - m0) % 8 over the same columns of each
 * lane, the outputs of a column over m in order (the same values as the
 * decode of k_ds_attn: the same bits). */
#define DS_SHB 4
__global__ void __launch_bounds__(256) k_ds_attn_s(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(512) k_ds_attn_join(const gp_rec *r, const int64_t *e);

/* GP_DS_ROUTER: logits [t, E], bias [E], ids [t, k] (int32), val [t, k], t,
 * E, k, scale, bias_vl [E] or NULL, vis [t] (int32) or NULL. s =
 * sqrt(softplus(logit)); the k best of s + bias (bias_vl for a token of an
 * image span: vis[j] != 0; ties to the lower expert); the weights s / sum s
 * times scale (model.py Gate). A block of 256 threads for each token. */
__device__ void ds_router_body(const gp_rec *r, const int64_t *e, int j)
#if defined(__CUDA_ARCH__)
{
    int E = DI(5), k = DI(6);
    __shared__ float s[512], b[512];
    __shared__ float bv[8];
    __shared__ int bi[8], pick[16];
    const float *lg = DP(const float, 0) + (size_t)j * E, *bias = DP(const float, 1);
    if (DP(const void, 9) && DP(const int, 9)[j]) {
        bias = DP(const float, 8);
    }
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        float l = lg[i];
        s[i] = sqrtf(fmaxf(l, 0.f) + log1pf(expf(-fabsf(l))));
        b[i] = s[i] + bias[i];
    }
    __syncthreads();
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int c = 0; c < k; ++c) {
        float v = -INFINITY;
        int vi = E;
        for (int i = threadIdx.x; i < E; i += blockDim.x) {
            if (b[i] > v) {
                v = b[i];
                vi = i;
            }
        }
        for (int o = 16; o > 0; o >>= 1) {
            float v2 = __shfl_xor_sync(RC_FULL_MASK, v, o);
            int i2 = __shfl_xor_sync(RC_FULL_MASK, vi, o);
            if (v2 > v || (v2 == v && i2 < vi)) {
                v = v2;
                vi = i2;
            }
        }
        if (lane == 0) {
            bv[warp] = v;
            bi[warp] = vi;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int w = 1; w < (int)(blockDim.x / 32); ++w) {
                if (bv[w] > bv[0] || (bv[w] == bv[0] && bi[w] < bi[0])) {
                    bv[0] = bv[w];
                    bi[0] = bi[w];
                }
            }
            pick[c] = bi[0];
            b[bi[0]] = -INFINITY;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float sum = 0.f;
        for (int c = 0; c < k; ++c) {
            sum += s[pick[c]];
        }
        sum += 1e-20f;
        for (int c = 0; c < k; ++c) {
            DP(int, 2)[(size_t)j * k + c] = pick[c];
            DP(float, 3)[(size_t)j * k + c] = s[pick[c]] / sum * df(r, e, 7);
        }
    }
}
#else
;
#endif
__global__ void __launch_bounds__(256) k_ds_router(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(256) k_ds_swiglu(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(1024) k_ds_engram(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(256) k_ds_hot_act(const gp_rec *r, const int64_t *e);

/* GP_DS_STAGE_PICK (a group of a prompt; docs/DS_PREFILL_PLAN.md Phase 1): idx [np], map [E] (the slot
 * of each expert, or -1), smap (out [E]), list (out [N]), np, E, N, minp, s0, omap (out [E]). The pairs
 * of each expert that map does not hold counted; the N with the most (at least minp each; ties: the
 * lower id) take the stage slots DS_STAGE_SLOT0 + s0 + s in smap (the others as in map), list[s] their
 * ids (or -1); omap the stage slots of smap alone (those of map too: half B runs A's; the others -1).
 * The GPU copies them in (GP_DS_STAGE_PULL) and takes their pairs; GP_HOT_SPLIT_MT on smap leaves the
 * CPU the rest. One block. */
#define DS_STAGE_E 1024
#define DS_STAGE_N 256
__global__ void __launch_bounds__(1024) k_ds_stage_pick(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(256) k_ds_stage_pull(const gp_rec *r, const int64_t *e);

/* GP_DS_COMBINE: idx [t, k], map [E], de [t k, H], rows (pinned: the de rows
 * of the CPU: a step, those of its cold pairs in their order (GP_HOT_SPLIT);
 * a group, row p for each cold pair p (GP_HOT_SPLIT_MT)), out [t, H], k, H, t, mt
 * (1: the rows of GP_HOT_SPLIT_MT also when t is 1). */
#define DS_COMBINE_K 8
__global__ void __launch_bounds__(256) k_ds_combine(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(256) k_ds_gather(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(1024) k_ds_markov(const gp_rec *r, const int64_t *e);
/* GP_DS_MARKOV with its operand 5 (part) given: DS_MK_NB blocks of 256 (step.cu) */
#define DS_MK_NB 128
__global__ void __launch_bounds__(256) k_ds_markov_mb(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(256) k_ds_conf(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(256) k_ds_embed(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(256) k_ds_embed_rows(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(256) k_ds_engram_rows(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(256) k_ds_rows_at(const gp_rec *r, const int64_t *e);

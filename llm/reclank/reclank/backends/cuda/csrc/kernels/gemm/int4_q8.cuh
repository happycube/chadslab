/* The interface of int4_q8.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once

__global__ void k_quant_q8(const float *x, int8_t *q, float *sc, size_t blocks);

/* x to the two int8 planes of the int16 form (RECLANK_INT4_Q8=16 on the
 * GPU), as kq_quant_part16 of the CPU, bit for bit: m = max |x| of each
 * block of 32, q = rint(x (16192 / m)) (at most 16192), hi = (q + 64) >> 7
 * (-126 to 127), lo = q - 128 hi (-64 to 63), s = m / 16192. A product takes
 * the int8 sums of hi and of lo and 128 sum(hi w) + sum(lo w) = sum(q w),
 * exact in int32 (|q w| summed over a block of 32 is at most 16192 * 8 * 32
 * < 2^22, so i2f_exact holds). So the hot experts of the GPU and the cold
 * ones of the CPU read the same int16 x (scripts/check_nvx_hot.py). xsum (or
 * NULL): s times the sum of the 32 values of q. (Before: s = m / 16256,
 * q = rint(x / s), hi = rint(q / 128); the same precision, not the bits of
 * the CPU.) */
#define X2_QMAX 16192
__global__ void k_quant_x2r(const float *x, int8_t *qh, int8_t *ql, float *xs, size_t blocks);

__device__ __forceinline__ void quant_x2_dev(const float *x, int8_t *qh, int8_t *ql, float *xs, float *xsum,
                                             size_t blocks);
__global__ void k_quant_x2(const float *x, int8_t *qh, int8_t *ql, float *xs, float *xsum,
                           size_t blocks);
__global__ void k_quant_x2_rec(const gp_rec *rp, const int64_t *re, int k, int8_t *qh, int8_t *ql, float *xs,
                               float *xsum, size_t blocks);

__device__ __forceinline__ void quant_x2_dev(const float *x, int8_t *qh, int8_t *ql, float *xs, float *xsum,
                                             size_t blocks)
{
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t bi = tid / 8;
    int sub = threadIdx.x % 8;
    bool live = bi < blocks;
    float4 v = live ? *(const float4 *)(x + bi * 32 + sub * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
    float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    for (int o = 4; o > 0; o >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(RC_FULL_MASK, m, o));
    }
    float s2 = __fdiv_rn(m, (float)X2_QMAX);
    float iv = m > 0.f ? __fdiv_rn((float)X2_QMAX, m) : 0.f;
    float vv[4] = {v.x, v.y, v.z, v.w};
    int q[4], h[4], sum = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        q[k] = min(X2_QMAX, max(-X2_QMAX, __float2int_rn(__fmul_rn(vv[k], iv))));
        h[k] = (q[k] + 64) >> 7;
        sum += q[k];
    }
    for (int o = 4; o > 0; o >>= 1) {
        sum += __shfl_xor_sync(RC_FULL_MASK, sum, o);
    }
    if (!live) {
        return;
    }
    *(char4 *)(qh + bi * 32 + sub * 4) = make_char4((signed char)h[0], (signed char)h[1],
                                                    (signed char)h[2], (signed char)h[3]);
    *(char4 *)(ql + bi * 32 + sub * 4) = make_char4(
        (signed char)(q[0] - 128 * h[0]), (signed char)(q[1] - 128 * h[1]),
        (signed char)(q[2] - 128 * h[2]), (signed char)(q[3] - 128 * h[3]));
    if (sub == 0) {
        xs[bi] = s2;
        if (xsum != NULL) {
            xsum[bi] = s2 * (float)sum;
        }
    }
}

/* The int32 sum of the int16 form (k_quant_x2): mma of hi, times 128, then
 * mma of lo into the same sums. */
__device__ __forceinline__ void mma16832_x2(int *ci, const uint32_t *ah, const uint32_t *al,
                                            const uint32_t *b);

/* The float32 value of an int32 i with |i| < 2^22, with no I2F instruction
 * (it has a low rate): the bits 0x4B400000 + i are the float 12582912 + i.
 * The subtraction is exact. */
__device__ __forceinline__ float i2f_exact(int i)
{
    return __int_as_float(0x4B400000 + i) - 12582912.0f;
}

__device__ __forceinline__ void cp_async16_z(void *smem, const void *gmem, int bytes);

#define Q8K 128      /* the columns of a step of k_gemm_q8: 4 blocks */
#define Q8RB 80      /* bytes of a row of w in a step: 72 bytes, and 8 of pad */
#define Q8NS 3       /* the buffers of k_gemm_q8 */
#define Q8SMEM ((size_t)Q8NS * (T2M * (Q8K + 16) + T2N * Q8RB + T2M * (Q8K / 32) * 4))
/* X2 (the int16 form): the two planes of x in each row of a step, 2 buffers */
#define Q8SMEM_X2 ((size_t)2 * (T2M * (2 * Q8K + 16) + T2N * Q8RB + T2M * (Q8K / 32) * 4))

__device__ __forceinline__ void mma16832_x2(int *ci, const uint32_t *ah, const uint32_t *al,
                                            const uint32_t *b)
{
    mma16832(ci, ah, b);
    ci[0] *= 128;
    ci[1] *= 128;
    ci[2] *= 128;
    ci[3] *= 128;
    mma16832(ci, al, b);
}

__device__ __forceinline__ void cp_async8(void *smem, const void *gmem)
{
#if RC_SM80
    unsigned sa = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(sa), "l"(gmem));
#else
    *(uint2 *)smem = *(const uint2 *)gmem;
#endif
}
template <int AL, int X2 = 0>
__global__ void __launch_bounds__(256) k_gemm_q8(const int8_t *xq, const float *xs,
                                                 const uint8_t *w, float *out, int t, int rows,
                                                 int cols, const int8_t *xl = NULL);
__global__ void k_to_half(const float *x, __half *y, size_t n);

#define MT_MAX 16
template <int NT, int R = 1, bool Q4S = false>
__global__ void k_mt_gemv_n(const float *x, const uint8_t *w, float *out, int rows, int cols);
template <int NT, int R = 1, bool Q4S = false>
__global__ void k_mt_int4_rows(const float *x, const uint8_t *w, float *out, int rows, int cols);
int mt_rows_r(int t, int rows);
template <bool Q4S = false>
__global__ void k_mt_gemv(const float *x, const uint8_t *w, float *out, int t, int rows, int cols);
template <int NT, int R>
__global__ void k_mt_bf16_rows(const float *x, const uint16_t *w, float *out, int rows, int cols);
int mt_bf16_r(int t, int rows);
__global__ void k_mt_gemv_bf16(const float *x, const uint16_t *w, float *out, int t, int rows,
                               int cols);
__global__ void k_gelu_mul_rows(const gp_rec *r, const int64_t *e);

/* The last key that query j of a GP_ATTN_QC_MT record sees: pos + lim[j]
 * when the record has the array lim (operand 16: the tokens of an image see
 * each other), else its own position pos + j. */
__device__ __forceinline__ int64_t qc_last(const int *lim, int64_t pos, int j)
{
    return pos + (lim ? lim[j] : j);
}

/* The largest last key (less pos) of the queries j0 to jl. */
__device__ __forceinline__ int qc_tile_last(const int *lim, int j0, int jl)
{
    int m = jl;
    if (lim) {
        for (int a = j0; a <= jl; ++a) {
            m = max(m, lim[a]);
        }
    }
    return m;
}

/* The attention of a group of queries over the int16 cache, as FlashAttention
 * does it. The record GP_ATTN_QC_MT:
 *
 *     q, kq, ks, vq, vs, scores, out, q_heads, kv_heads, head_dim, t, pos,
 *     base, window, lo, n, lim
 *
 * lim (optional, int32, t values) gives the last key of each query less pos
 * (qc_last). Without it query j sees the keys up to its own position.
 *
 * The cache addresses point at buffer row 0, whose position is base. Query j
 * has the position pos + j. It sees the rows of the positions pos + j -
 * window + 1 to pos + j, or from position 0 when window is 0.
 *
 * Block (h, tile) takes query head h and QT queries. Thread x keeps query
 * x / 16 and head_dim / 16 of its values, and the same values of the output.
 * The block reads KT key rows at a time to shared memory. Each thread
 * computes its part of the dot of its query with each key. The 16 threads of
 * a query add the parts with shuffles. Then each thread updates its output
 * with the online softmax. */
#define QT 16
#define KT 8
__global__ void k_attn_qc_mt(const gp_rec *r, const int64_t *e);

/* A faster form of k_attn_qc_mt for a large group. It uses tiles of FQ
 * queries by FK keys, as FlashAttention-2 does, but without tensor cores.
 *
 * Block (h, tile) takes query head h and FQ queries. Thread x belongs to
 * query x / 8 and to slice x % 8. For each tile of FK keys:
 *
 * 1. The scores: the block reads the queries and the keys to shared memory,
 *    64 values of each at a time. Thread (q, s) computes the scores of query
 *    q with keys s, s + 8, s + 16, and s + 24.
 * 2. The 8 threads of a query find the maximum and the sum of the tile with
 *    shuffles. They update the running maximum m and sum l.
 * 3. The values: the block reads the value rows to shared memory, 64 values
 *    at a time. Thread (q, s) keeps the output values s, s + 8, s + 16, ...
 *    of query q.
 *
 * The block has 256 threads. head_dim is 256 or 512. */
#define FQ 32
#define FK 32
#define FD 64

/* F32H 0: GP_ATTN_QC_MT, the int16 cache of the 26B (rows, heads, dim).
 * F32H 1: GP_ATTN_F32H, the float cache of the E4B (heads, positions, dim).
 * Its operands: q, k, v, scores, out, q_heads, kv_heads, head_dim, t, pos,
 * head_stride, window, slide. Its buffer row 0 has position 0. */
template <int F32H>
__device__ __forceinline__ float flash_kv(const gp_rec *r, const int64_t *e, int key,
                                          int64_t kp, int kv, int d)
{
    if (F32H) {
        const float *b = DP(const float, key ? 1 : 2);
        return b[(size_t)kv * di(r, e, 10) + (size_t)kp * DI(7) + d];
    }
    size_t o = (size_t)(kp - di(r, e, 12)) * DI(8) * DI(9) + (size_t)kv * DI(9) + d;
    const int16_t *q = DP(const int16_t, key ? 1 : 3);
    const float *sc = DP(const float, key ? 2 : 4);
    return (float)q[o] * sc[o / 32];
}
template <int F32H>
__global__ void k_flash_qc_mt(const gp_rec *r, const int64_t *e);

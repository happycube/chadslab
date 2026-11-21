/* The interface of head.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once
/* ---------- the output head ---------- */

/* dequantize_row_q6_K ported from ggml (ggml/src/ggml-quants.c; MIT License; Copyright (c)
 * 2023-2026 The ggml authors). See THIRD_PARTY_NOTICES.md. */

/* x (cols), a Q6_K matrix, out (rows). One warp for each row. A Q6_K block
 * holds 256 weights in 210 bytes: ql[128], qh[64], scales[16] (int8), and a
 * float16 scale d. The function dequantize_row_q6_K of ggml gives weight y
 * of the block. For half n (0 or 1) and l from 0 to 31:
 *
 *     y[128n + l]      = d sc[8n + l/16 + 0] (ql[64n + l]      & 15 | (qh[32n + l] >> 0 & 3) << 4) - 32
 *     y[128n + l + 32] = d sc[8n + l/16 + 2] (ql[64n + l + 32] & 15 | (qh[32n + l] >> 2 & 3) << 4) - 32
 *     y[128n + l + 64] = d sc[8n + l/16 + 4] (ql[64n + l]      >> 4 | (qh[32n + l] >> 4 & 3) << 4) - 32
 *     y[128n + l + 96] = d sc[8n + l/16 + 6] (ql[64n + l + 32] >> 4 | (qh[32n + l] >> 6 & 3) << 4) - 32
 *
 * Lane l computes these eight values of each block. With cap > 0, the
 * result is cap tanh(out / cap), the soft cap of the logits. */
#define HEAD_MAX 16

/* A Q6_K value m - 32 (m the 6 bits, 0 to 63) as a float without a
 * conversion of an integer (a quarter of the rate on Maxwell and Pascal):
 * the bits of 2^23 + m, less 2^23 + 32. Exact, so the bits do not change
 * (MAXWELL_PLAN.md, section 3.2: the head reads 0.74 G weights a token). */
__device__ __forceinline__ float q6v(int m)
{
    return __uint_as_float((uint32_t)m | 0x4B000000u) - 8388640.f;
}
template <int NX>
__global__ void k_q6k_head(const uint8_t *w, const float *x, float *out, int rows, int cols,
                           float cap, int nx);
template <int NX, int NB>
__global__ void __launch_bounds__(32 * ROWS_PER_BLOCK) k_q6k_head_s(const uint8_t *w, const float *x,
                                                                   float *out, int rows, int cols,
                                                                   float cap, int nx);

/* Byte K (0 to 3) of the 6-bit values c (each below 64) less 32, as a float: as i4m (gemv.cu), the byte
 * masked in place with the bits of 2^23 and one FMA by 2^-8K; byte 3 from c >> 8 (h). Exact. */
template <int K>
__device__ __forceinline__ float q6m(uint32_t c, uint32_t h)
{
    const uint32_t v = K == 3 ? h : c;
    constexpr int S = K == 3 ? 16 : 8 * K;
    const float f = __uint_as_float((v & (0x3Fu << S)) | 0x4B000000u);
    return fmaf(f, 1.f / (float)(1u << S), -(8388608.f / (float)(1u << S) + 32.f));
}
template <int RW, int NX>
__global__ void __launch_bounds__(256) k_q6r_head(const uint8_t *w, const float *x, float *out, int rows, int cols,
                                                  float cap, int nx);
__global__ void __launch_bounds__(256) k_q6r_qx(const float *x, int8_t *xq, float *xs, int n);
template <int RW>
__global__ void __launch_bounds__(256) k_q6r_head_x8(const uint8_t *w, const int8_t *xq, const float *xs, float *out,
                                                    int rows, int cols, int nx);
template <int NX, int NB>
__global__ void __launch_bounds__(32 * ROWS_PER_BLOCK) k_q6k_head_m(const uint8_t *w, const float *x,
                                                                   float *out, int rows, int cols,
                                                                   float cap, int nx);
template <int NB>
__global__ void __launch_bounds__(32 * ROWS_PER_BLOCK) k_q6k_head_m1(const uint8_t *w, const float *x,
                                                                    float *out, int rows, float cap);
template <int NX, int R, int U>
__global__ void k_q4_head(const uint8_t *w, const float *x, float *out, int rows, int cols,
                          float cap, int nx);

/* The candidates of sampling (reclank/core/sampling.py, Sampler.sample_sparse):
 * the K largest logits of each row (a block for each row), the row max, and
 * the sum of exp((l - max) inv_t). The host then copies K ids and values in
 * place of the whole row. A radix select of 8 bits at a time finds the K-th
 * largest key (the bits of the float in an order of the values); the values
 * above it, and the values equal to it up to K, go out in no order. */
#define TOPK_T 1024

__device__ __forceinline__ uint32_t topk_key(float f)
{
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ float topk_block_reduce(float v, float *red, bool is_max)
#if defined(__CUDA_ARCH__)
{
    for (int o = 16; o > 0; o >>= 1) {
        float w = __shfl_xor_sync(RC_FULL_MASK, v, o);
        v = is_max ? fmaxf(v, w) : v + w;
    }
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    __syncthreads();
    if (lane == 0) {
        red[warp] = v;
    }
    __syncthreads();
    if (warp == 0) {
        v = lane < (int)(blockDim.x / 32) ? red[lane] : (is_max ? -INFINITY : 0.f);
        for (int o = 16; o > 0; o >>= 1) {
            float w = __shfl_xor_sync(RC_FULL_MASK, v, o);
            v = is_max ? fmaxf(v, w) : v + w;
        }
        if (lane == 0) {
            red[0] = v;
        }
    }
    __syncthreads();
    return red[0];
}
#else
;
#endif
__global__ void __launch_bounds__(TOPK_T) k_topk_rows(const float *x, int vocab, int K, float inv_t,
                                                      int *ids, float *vals, float *stat);

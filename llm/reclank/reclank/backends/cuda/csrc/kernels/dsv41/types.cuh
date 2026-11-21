/* The interface of types.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once
/* DeepSeek V4.1 Flash on the GPU (DEEPSEEK_V41_PLAN.md 3, Phase 3): the products
 * of its two weight types (csrc/kernels/kq/mxx.c of the CPU gives the forms).
 *
 * k_mxx_rows_x2: the rows of a KQ_MXX matrix (MXFP4 in groups of 16 rows) on
 * int16 x (the planes of k_quant_x2, the bits of kq_quant_part16), with the
 * operations of the CPU (kq_mxx_rows2): for each block of 32 columns the
 * exact int32 sum a = 128 sum(hi w) + sum(lo w) (w = 2 e2m1, by dp4a; the
 * same integer whatever the order), p = a 2^(e - 127) (exact), then for
 * each row f = fma(p, xs, f) over the blocks in order, and 0.5 f. The bits
 * of the CPU: an expert gives the same output on either.
 *
 * k_fp8b32_gemv: the rows of an FP8 matrix with E8M0 scales of each 32 x 32
 * block on float32 x (near; the exact mode rounds x first, k_dsv41_act).
 * A warp for each row, 4 values a lane a step; not the bits of the CPU (the
 * dense weights run only on the GPU). groups > 1: the rows in that many equal
 * groups, group g on the columns g cols .. (g + 1) cols - 1 of an x row of
 * groups cols values (the block-diagonal wo_a of the attention).
 */
#define MXX_BB 272
#define MXX_NB 512          /* the most blocks of 32 columns (16384 columns) */

__device__ __forceinline__ float e8m0f(uint8_t e)
{
    return __int_as_float((int)e << 23);       /* e = 0 gives 0 (as the VNNI path of the CPU) */
}

/* The 16 rows of the KQ_MXX group wg on the int16 x of one token (xh, xl,
 * xs), by the KS warps of the block, into out[0..15] (the operations above). */
template <int KS>
__device__ __forceinline__ void mxx_group_x2(const uint8_t *wg, int cols, const int8_t *xhj, const int8_t *xlj,
                                             const float *xsj, float *out)
{
    __shared__ float pb[MXX_NB][16];
    int nb = cols / 32;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, st = lane / 4, q = lane % 4;
    for (int b = warp; b < nb; b += KS) {
        const uint8_t *blk = wg + (size_t)b * MXX_BB;
        uint2 c = *(const uint2 *)(blk + 8 * lane);
        int xv = *(const int *)(xhj + 32 * b + 4 * st);
        int xlv = *(const int *)(xlj + 32 * b + 4 * st);
        int wv[4] = {(int)kt_e2m1x4(c.x), (int)kt_e2m1x4(c.y), (int)kt_e2m1x4(c.x >> 4),
                     (int)kt_e2m1x4(c.y >> 4)};
        int a[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            a[i] = 128 * rc_dp4a(wv[i], xv, 0) + rc_dp4a(wv[i], xlv, 0);
            a[i] += __shfl_xor_sync(RC_FULL_MASK, a[i], 4);
            a[i] += __shfl_xor_sync(RC_FULL_MASK, a[i], 8);
            a[i] += __shfl_xor_sync(RC_FULL_MASK, a[i], 16);
        }
        if (lane < 4) {
            /* rows 2q, 2q + 1 (the low halves of the bytes), 2q + 8, 2q + 9 (the high) */
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int row = 2 * q + (i & 1) + (i >> 1) * 8;
                pb[b][row] = __fmul_rn((float)a[i], e8m0f(blk[256 + row]));
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < 16) {
        float f = 0.f;
        for (int b = 0; b < nb; ++b) {
            f = fmaf(pb[b][threadIdx.x], xsj[b], f);
        }
        out[threadIdx.x] = __fmul_rn(f, 0.5f);
    }
}
template <int KS>
__global__ void __launch_bounds__(32 * KS) k_mxx_rows_x2(const uint8_t *w, int cols, const int8_t *xh,
                                                       const int8_t *xl, const float *xs, float *out, int rows);

/* The value of an E4M3 code (no NaN), from its bits: a normal code is 2^(e -
 * 7) (1 + m / 8), so its exponent field is e + 120 and its mantissa m << 20;
 * a subnormal is m 2^-9. The sign of a zero is kept. */
__device__ __forceinline__ float e4m3f(uint32_t b)
{
    uint32_t e = (b >> 3) & 15, m = b & 7;
    float v = e ? __uint_as_float(((e + 120) << 23) | (m << 20)) : (float)m * (1.f / 512.f);
    return __uint_as_float(__float_as_uint(v) | ((b & 128u) << 24));
}

/* out[j * rows + i] for t tokens: a warp for R rows (R divides 32: the rows of
 * one E8M0 scale), 8 warps a block, the tokens NT at a time. Each word of the
 * R rows is read and decoded once for the NT tokens, and each token's x once
 * for the R rows (a verify group of DSpark: one pass of the weights, not t);
 * the operations of each row and token are those of one at a time, in the
 * same order (the same bits). R = NT = 1: a step. */
/* One step of 4 columns of k_fp8b32_gemv: the words q of its R rows decoded
 * once, then for each of the tokens (x at the step's columns) and each row
 * p = w0 x0 + w1 x1 + w2 x2 + w3 x3 (in that order), acc = fma(p, s, acc). */
/* The 4 E4M3 values of a word without the table: each code's bits (sign,
 * exponent, mantissa) at bits 15, 13..7 of a half are its value times 2^-8,
 * the subnormals too (half: 2^-14 m / 8 = m 2^-9 2^-8); the half to float
 * and the 256 are exact: the values of e4m3f to the bit. (The table of
 * e4m3f in shared memory: 5% more time in the products of a step, its
 * lookups conflicting.) */
__device__ __forceinline__ void fp8x4_f16(uint32_t q, float *w)
{
    uint32_t a = __byte_perm(q, 0u, 0x5140), b = __byte_perm(q, 0u, 0x5342);
    uint32_t ha = ((a & 0x00800080u) << 8) | ((a & 0x007f007fu) << 7);
    uint32_t hb = ((b & 0x00800080u) << 8) | ((b & 0x007f007fu) << 7);
    float2 fa = __half22float2(*reinterpret_cast<const __half2 *>(&ha));
    float2 fb = __half22float2(*reinterpret_cast<const __half2 *>(&hb));
    w[0] = fa.x * 256.f;
    w[1] = fa.y * 256.f;
    w[2] = fb.x * 256.f;
    w[3] = fb.y * 256.f;
}

template <int R, int NT>
__device__ __forceinline__ void fp8_step(const uint32_t *q, float s, const float *x, size_t xstride, int tn,
                                         float (*acc)[NT])
{
    float wv[R][4];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        fp8x4_f16(q[r], wv[r]);
    }
#pragma unroll
    for (int jj = 0; jj < NT; ++jj) {
        if (NT == 1 || jj < tn) {
            float4 xv = *(const float4 *)(x + jj * xstride);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float p = wv[r][0] * xv.x;
                p = fmaf(wv[r][1], xv.y, p);
                p = fmaf(wv[r][2], xv.z, p);
                p = fmaf(wv[r][3], xv.w, p);
                acc[r][jj] = fmaf(p, s, acc[r][jj]);
            }
        }
    }
}
template <int R, int NT>
__global__ void __launch_bounds__(256) k_fp8b32_gemv(const uint8_t *w, const uint8_t *sc, int rows, int cols,
                                                    const float *x, int t, float *out, int groups);

/* GP_DS_FP8_LINEAR for a group (t > 8, the tensor cores): mma m16n8k8 tf32.
 * The E4M3 values of w are exact in tf32; x goes in as two tf32 parts (hi =
 * x with the low 13 bits cleared, lo = x - hi: about 21 bits of x, as
 * bf12_tc.cu). For each block of 32 columns the 4 k-steps sum into a
 * partial (fp32), then acc = fma(partial, the E8M0 scale of the block of 32
 * x 32, acc). A block: 4 warps, 64 rows x 32 tokens (warp w: rows 16 w ..
 * 16 w + 15, the 4 tiles of 8 tokens); w and x of each block of 32 columns
 * through shared memory. The rows of a block are in one group (rows /
 * groups a multiple of 64). */
#define F8T_BM 64
#define F8T_BN 32
__global__ void __launch_bounds__(128) k_fp8b32_tc(const uint8_t *w, const uint8_t *sc, int rows, int cols,
                                                  const float *x, int t, float *out, int groups);

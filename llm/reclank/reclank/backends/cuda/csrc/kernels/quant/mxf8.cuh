/* The interface of mxf8.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once
/* KQ_MXF8 (FP4-Local, docs/FP4LOCAL_PLAN.md): the MXFP8 matrices of the checkpoint as they are, a
 * row of cols E4M3 codes, then the E8M0 scale of each 32 (value e4m3 2^(s - 127)), zeros to 16
 * bytes. The products are b12x's a16 mode: x in bfloat16 values (rounded here when it is not),
 * the weights exact, float32 sums, the output rounded to bfloat16.
 *
 * k_mxf8_gemv: a step or a few tokens, as k_fp8b32_gemv (kernels/dsv41/types.cu): a warp for R
 * rows, 4 values a lane a step, each word decoded once for the NT tokens; the scale of each row's
 * block of 32. The operations of a row and token are those of one alone (the same bits).
 *
 * k_mxf8_tc: a group (t > 8) on the tensor cores, mma m16n8k8 tf32 (the E4M3 values and the
 * bfloat16 values of x are exact in tf32: one part each), as k_fp8b32_tc with the scales of the
 * rows; 64 rows x 32 tokens a block. */

__device__ __forceinline__ float4 mxf8_bf16r4(float4 v)
{
    return make_float4(rc_bf16r_k(v.x), rc_bf16r_k(v.y), rc_bf16r_k(v.z), rc_bf16r_k(v.w));
}

template <int R, int NT>
__device__ __forceinline__ void mxf8_step(const uint32_t *q, const float *s, const float *x, size_t xstride, int tn,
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
            float4 xv = mxf8_bf16r4(kq_ldx4((const float4 *)(x + jj * xstride)));
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float p = wv[r][0] * xv.x;
                p = fmaf(wv[r][1], xv.y, p);
                p = fmaf(wv[r][2], xv.z, p);
                p = fmaf(wv[r][3], xv.w, p);
                acc[r][jj] = fmaf(p, s[r], acc[r][jj]);
            }
        }
    }
}
template <int R, int NT>
__global__ void __launch_bounds__(256) k_mxf8_gemv(const uint8_t *w, int rows, int cols, const float *x, int t,
                                                  float *out, float sc,
        const gp_rec *rp, const int64_t *re);
template <int R, int NT>
__global__ void __launch_bounds__(256) k_mxf8_gemv_s(const uint8_t *w, int rows, int cols, const float *x, int t,
                                                    float *out, float sc,
        const gp_rec *rp, const int64_t *re);

#define MXT_BM 64
#define MXT_BN 32
__global__ void __launch_bounds__(128) k_mxf8_tc(const uint8_t *w, int rows, int cols, const float *x, int t,
                                                float *out, float osc,
        const gp_rec *rp, const int64_t *re);

/* k_mxf8_tc's place without the tensor cores (Pascal: Super's dense rows of a prompt group; k_mxf8_gemv took 8 tokens
 * a pass, every row again for each 8): a block for 64 rows x 64 tokens, a thread 4 x 4 of them in float32; each 32
 * columns the rows' E4M3 values (a table) and the tokens' bfloat16 x into shared memory (column-major: a thread's 4
 * rows and 4 tokens one 16-byte load each), the next 32's loaded into registers during these; the sums of each 32
 * then times the row's scale, as k_mxf8_tc's (the order of the 32 terms its own: not the same bits). */
#define MXF_BM 64
#define MXF_BN 64
__global__ void __launch_bounds__(256) k_mxf8_gemm_f(const uint8_t *w, int rows, int cols, const float *x, int t,
                                                    float *out, float osc,
        const gp_rec *rp, const int64_t *re);

/* k_mxf8_gemm_f's place on Pascal with dp4a (RECLANK_GPU_MXF8_G8, default on: Super's dense rows of a prompt group,
 * slight differences): each 32 of a row's E4M3 values (as floats) and of a token's x to int8 by their largest |value|
 * (127 steps) in the loader, the next step's words in registers while the step at hand is summed (as nm.cu
 * k_nm_gemm8d); a part's int sum (32 terms) to float by the magic number, times the row's scale (E8M0 times its int8
 * step) and x's step into the sum; the output rounded to bfloat16 times osc. Against k_mxf8_gemm_f (random rows,
 * Gaussian x): 0.8% relative RMS, as int8 x of the other int8 products. On the P6000, 4096 tokens: the Mamba in
 * (18560 x 4096) 133 -> 77 ms (G8R 4, NP 2), out (4096 x 8192) 59 -> 28.5 (G8R 8, NP 1), attention q / o 29.7 -> 14.7. */
#define MX8_SW(r, w) (NP >= 4 ? (((((w) >> 2) ^ ((r) & 7)) << 2) | ((w) & 3)) \
                              : (((((w) >> 2) ^ ((r) & (2 * NP - 1))) << 2) | ((w) & 3)))
__device__ __forceinline__ float mx8_i2f(int c) { return __int_as_float(c + 0x4B400000) - 12582912.f; }
/* 8 floats to int8 by the largest |value| of the 4 lanes' 32 (lanes 4 apart in tid: a quad), into two words; its step */
__device__ __forceinline__ float mx8_q8(const float *v, int &w0, int &w1)
{
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(v[i]));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    const float iv = m > 0.f ? 127.f / m : 0.f;
    uint32_t a = 0, b = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        a |= (uint32_t)(__float2int_rn(v[i] * iv) & 255) << (8 * i);
        b |= (uint32_t)(__float2int_rn(v[4 + i] * iv) & 255) << (8 * i);
    }
    w0 = (int)a; w1 = (int)b;
    return m * (1.f / 127.f);
}
template <int G8R, int G8T, int NP>
__global__ void __launch_bounds__(256, 2) k_mxf8_g8(const uint8_t *w, int rows, int cols, const float *x, int t, float *out,
                                                   float osc, const gp_rec *rp, const int64_t *re);
int mxf8_g8_on(void);
int mxf8_f_on(void);
__global__ void k_mxf8_to_bf16(const uint8_t *w, int n, int cols, uint16_t *dst);
__global__ void k_round_bf16_n(float *out, size_t n, float sc);
int mxf8_x1_on(void);
int mxf8_stage_on(void);
int mxf8_linear_launch(const float *x, const uint8_t *w, int rows, int cols, int t, float *out, float sc,
                              uint16_t *w16, size_t w16_n, uint16_t *xb, size_t xb_n, cudaStream_t s,
                              const gp_rec *rp = NULL, const int64_t *re = NULL);

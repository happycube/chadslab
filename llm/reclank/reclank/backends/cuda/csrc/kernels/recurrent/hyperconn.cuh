/* The interface of hyperconn.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once
/* ---------- the gated residual and the n-gram layer of Qwen3.8 ----------
 * The records of backends/cpu/csrc/common/hyperconn.c; the operands are the same. */

__device__ __forceinline__ float hc_sig(float v)
{
    return 1.f / (1.f + expf(-v));
}

/* GP_HC_NORM: x, w, out, t, groups, hid, eps. A block for each group of
 * each row. */
__device__ void row_quant8(const float *x, int n, size_t b0, int8_t *q, float *xs, float *xsum);
__global__ void k_hc_norm(const gp_rec *r, const int64_t *e, int8_t *q = NULL, float *qs = NULL,
                          float *qsum = NULL);

/* The int8 x (quant8_block, the bits of k_kq_quant_x) of the n values at x
 * (written by this block before a __syncthreads), from block b0 of 32 on:
 * all the threads of the block call it. */
__device__ void row_quant8(const float *x, int n, size_t b0, int8_t *q, float *xs, float *xsum)
#if defined(__CUDA_ARCH__)
{
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, nw = blockDim.x / 32, nb = n / 32;
    for (int base = warp * 4; base < nb; base += nw * 4) {
        int b = base + lane / 8;
        bool live = b < nb;
        float4 v = live ? *(const float4 *)(x + (size_t)b * 32 + 4 * (lane % 8))
                        : make_float4(0.f, 0.f, 0.f, 0.f);
        quant8_block(v, live, b0 + (size_t)b, lane % 8, q, xs, xsum);
    }
}
#else
;
#endif
__global__ void k_hc_act(const gp_rec *r, const int64_t *e);
__global__ void k_hc_mix(const gp_rec *r, const int64_t *e);
__global__ void k_hc_add(const gp_rec *r, const int64_t *e);
__global__ void k_hc_add_norm(const gp_rec *r, const int64_t *e, const gp_rec *r2, int8_t *q,
                              float *qs, float *qsum);
__global__ void k_hc_act_q(const gp_rec *r, const int64_t *e, int8_t *q, float *qs, float *qsum);
__global__ void k_hc_mix_q(const gp_rec *r, const int64_t *e, int8_t *q, float *qs, float *qsum);
int hc_fuse_on(void);
int topk_split_on(void);
__global__ void k_ple_gate(const gp_rec *r, const int64_t *e);
__global__ void k_ple_conv(const gp_rec *r, const int64_t *e);
__global__ void k_hc_cat(const gp_rec *r, const int64_t *e);

/* GP_HC_PRE: hn, wd, wu, wi, out, inj, part, t, hc, hid, lr, scale. The input
 * of a block from the normed streams hn (t x hc x hid), in place of the
 * records KQ_LINEAR (down: lr x hc hid, BF12), HC_ACT, KQ_LINEAR (up: hc hid
 * x lr, BF12), HC_MIX, and KQ_LINEAR (inject: hc x hc hid, float32, or none;
 * gpu35._fuse_hc). Two kernels, t <= HC_PRE_T:
 *
 * k_hc_pre_down: block (rows 8 b .. 8 b + 7 of down and inject, stream s) with
 *   the hid values of stream s of each token in shared memory; a warp a row,
 *   the sum over the columns of stream s into part[s][j][row].
 * k_hc_pre_up: lo = the sum of the parts, loa = silu(lo scale) in shared
 *   memory; a warp for each column c of out: the hc rows c + s hid of up on
 *   loa, then out[j][c] = mean over s of sigmoid(g_s) hn[j][s][c]; block 0
 *   writes inj (the sum of the parts of the inject rows).
 *
 * The 7 launches of a site became 3 (k_hc_add_norm, these two), and the
 * products read their x from shared memory, not each row its 40 KB. */
#define HC_PRE_T 4

/* The x of the products in shared memory: float4 q of the chunk of 16
 * values k at 4 k + (q ^ (k / 2 % 4)). The lanes of a warp take the chunks
 * k = lane (+ 32 i); the 8 lanes of a phase of a float4 load then cover the
 * 32 banks (in order, 4 lanes on the same 4 banks). */
__device__ __forceinline__ int hc_sw4(int f)
{
    return (f & ~3) | ((f ^ (f >> 3)) & 3);
}

/* kq_bf12_fma16 with x in that order (the same products and sums) */
template <int NT>
__device__ __forceinline__ void hc_fma16(const uint32_t *p, const float *x, int cols, int c, int t, float *sum)
{
    float wv[16];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        wv[2 * i] = __uint_as_float(p[i] << 16);
        wv[2 * i + 1] = __uint_as_float(p[i] & 0xffff0000u);
    }
    const int k = c >> 4, sw = (k >> 1) & 3;
    #pragma unroll
    for (int j = 0; j < NT; ++j) {
        if (j < t) {
            const float4 *x4 = (const float4 *)(x + (size_t)j * cols) + 4 * k;
            float s = sum[j];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4 a = x4[i ^ sw];
                s = fmaf(wv[4 * i], a.x, s);
                s = fmaf(wv[4 * i + 1], a.y, s);
                s = fmaf(wv[4 * i + 2], a.z, s);
                s = fmaf(wv[4 * i + 3], a.w, s);
            }
            sum[j] = s;
        }
    }
}
__global__ void __launch_bounds__(256) k_hc_pre_down(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(256) k_hc_pre_up(const gp_rec *r, const int64_t *e);
void hc_pre_q8_launch(const gp_rec *dr, const int64_t *denv, int64_t t, int64_t hc, int64_t hid,
                      int64_t lr, int64_t rows, int inj_q8, cudaStream_t s);

/* The interface of small.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once
/* ---------- small operations ---------- */

/* Programmatic dependent launch. In a graph with programmatic edges
 * (gg_pdl_edges), a kernel can start before the kernel before it ends. Each
 * kernel waits for the data of the kernels before it (griddepcontrol.wait),
 * then lets the next kernel start (griddepcontrol.launch_dependents). The
 * next kernel starts only when every block of this kernel has passed that
 * point. Outside such a graph the two instructions do nothing. The
 * instructions need sm_90 or later; an older GPU (the 3090 is sm_86) runs
 * the graphs with ordinary edges (gg_pdl_on). */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define PDL_START()                                                           \
    asm volatile("griddepcontrol.wait;\n" ::: "memory");                      \
    asm volatile("griddepcontrol.launch_dependents;\n" :::)
#else
#define PDL_START() do { } while (0)
#endif
__global__ void k_rms_norm(const gp_rec *r, const int64_t *e, int xk, int wk, int ok,
                           int ck, int ek);

/* GP_FFN_OUT: m, w1, ex, w2, w, x, out, rows, cols, eps, scale, wn, out2.
 * The end of a layer of the 26B in one pass (program.py, ffn_out):
 * f = norm(m) w1 + norm(ex) w2; out = (x + norm(f) w) scale; with wn,
 * out2 = norm(out) wn (the input norm of the next layer). The operations and
 * their order are those of k_rms_norm, k_add, and k_mul_s, so the values are
 * the same. out can be x. One block of 256 threads for each row; f stays in
 * shared memory (cols at most FFN_COLS). */
#define FFN_COLS 4096
__global__ void k_ffn_out(const gp_rec *r, const int64_t *e);
__global__ void k_bf16_round(const gp_rec *r, const int64_t *e);
__global__ void k_add(const gp_rec *r, const int64_t *e);
__global__ void k_mul_s(const gp_rec *r, const int64_t *e);
__global__ void k_add_norm(const gp_rec *r, const int64_t *e);

/* k_add_norm with the values of a row in registers: each thread holds up to
 * AN_V float4 of the row, so the kernel reads o, x, and w once and does not
 * read out back. cols % 4 == 0, cols <= 4 AN_V blockDim.x, and 16-byte
 * addresses. With q, it also writes the int8 x of the final values (out2, or
 * out without it) for the product that follows (as k_kq_quant_x). */
#define AN_V 4
__global__ void k_add_norm_v(const gp_rec *r, const int64_t *e, int8_t *q, float *xs, float *xsum);
__global__ void k_gelu_mul_rows_v(const gp_rec *r, const int64_t *e, int8_t *q, float *xs,
                                  float *xsum);
__global__ void k_count(const gp_rec *r, const int64_t *e);
__global__ void k_copy(const gp_rec *r, const int64_t *e);
__global__ void k_gelu(const gp_rec *r, const int64_t *e);
__global__ void k_mul(const gp_rec *r, const int64_t *e);
__global__ void k_gelu_mul(const gp_rec *r, const int64_t *e);

/* k, v, kd, vd, kqd, ksd, vqd, vsd, n: store n values of the key and of the
 * value. A null kd skips the float cache, and a null kqd skips the int16
 * cache. The int16 form is the form of gemma_quant_group32_i16. Each group
 * of 32 values has a scale of max |x| / 32767. Each value is x / scale,
 * rounded to the nearest integer. quant32_i16_warp does a group with a warp:
 * lane l holds x[l]. */
__device__ __forceinline__ void quant32_i16_warp(float xl, int16_t *q, float *scale, int l)
{
    float amax = fabsf(xl);
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(RC_FULL_MASK, amax, o));
    }
    float sc = amax > 0.f ? amax / 32767.0f : 1e-12f;
    int v = __float2int_rn(xl / sc);
    q[l] = (int16_t)max(-32767, min(32767, v));
    if (l == 0) {
        *scale = sc;
    }
}

/* A warp for each group of 32 values (KVW_WARPS warps in a block). A thread
 * for each group took 8.6 us for a layer of the 12B (64 groups): the loads
 * of a thread are not coalesced, and its loop is serial. */
#define KVW_WARPS 4
__global__ void k_kv_write(const gp_rec *r, const int64_t *e);

/* k_kv_write for the int8 cache: a scale of max |x| / 127 for each group of
 * 32 values, as gemma_quant_group32_i8 of the CPU. The int8 cache has no
 * float rows. */
/* FP4-Local's FP8 cache (docs/FP4LOCAL_PLAN.md 2.9, vLLM's --kv-cache-dtype fp8): the bytes of the int8
 * cache are E4M3 codes and the scales 1 (K8 = e4m3_rne_satfinite(x / 1.0)); a state of the process
 * (rc_gpu_set_kv_e4m3) that the writes and every reader of the int8 cache take. */
static __device__ int gg_kv_e4m3_d = 0;
RC_SYM(gg_kv_e4m3_d);
extern int gg_kv_e4m3_v;
extern "C" int rc_gpu_set_kv_e4m3(int on);

/* the E4M3 code of x (to nearest even, subnormals, saturating at 448: cvt.rn.satfinite.e4m3) */
__device__ __forceinline__ uint8_t rc_e4m3_code(float x)
{
    uint8_t s = (__float_as_uint(x) >> 24) & 0x80;
    float a = fabsf(x);
    if (!(a < 448.f)) {
        return s | (a == a ? 0x7E : 0x7F);          /* (NaN stays NaN) */
    }
    if (a < 0.015625f) {
        return s | (uint8_t)(int)rintf(a * 512.f);  /* subnormal codes 0-7, 8 = 2^-6 */
    }
    int e;
    float m = frexpf(a, &e);
    int q = (int)rintf((m * 2.f - 1.f) * 8.f);
    int E = e - 1 + 7;
    if (q == 8) {
        q = 0;
        ++E;
    }
    int c = (E << 3) | q;
    return s | (uint8_t)(c > 0x7E ? 0x7E : c);
}

__device__ __forceinline__ float rc_e4m3_val(uint32_t b)
{
    int e = (b >> 3) & 15, m = b & 7;
    float v = e == 0 ? (float)m * (1.f / 512.f) : __uint_as_float(((uint32_t)(e + 120) << 23) | ((uint32_t)m << 20));
    return (b & 0x80) ? -v : v;
}

/* a byte of the int8 cache: int8, or E4M3 with the FP8 cache */
__device__ __forceinline__ float rc_kv8_val(uint32_t b)
{
    return gg_kv_e4m3_d ? rc_e4m3_val(b & 0xff) : (float)(int8_t)(b & 0xff);
}
template <bool K8>
__global__ void k_kv_write8(const gp_rec *r, const int64_t *e);

/* The TQ6 cache of the Qwen models (reclank/formats/tq6.py). The tables and the
 * order of the operations are those of tq6_* of the CPU, so both give the
 * same bits: a warp for each group of 32 values, lane l with value l. */
#include "tq6_tables.h"
static __device__ const float tq6_cb_d[64] = TQ6_CODEBOOK;
static __device__ const float tq6_edges_d[63] = TQ6_EDGES;

/* The rotation (inverse false) of the 32 values of a warp, or its inverse. */
__device__ __forceinline__ float tq6_rot_warp(float x, int l, bool inverse)
{
    bool neg = (TQ6_SIGNS >> l) & 1u;
    if (!inverse && neg) {
        x = -x;
    }
    #pragma unroll
    for (int h = 1; h < 32; h *= 2) {
        float p = __shfl_xor_sync(RC_FULL_MASK, x, h);
        x = (l & h) ? p - x : x + p;
    }
    x *= 0.17677669529663687f;
    return inverse && neg ? -x : x;
}
__global__ void k_kv_write_tq(const gp_rec *r, const int64_t *e);
__global__ void k_tq_rot(const gp_rec *r, const int64_t *e);

/* Values o to o + 7 (o a multiple of 8) of the TQ6 groups at p: the values
 * of the codebook, without the norm. Byte j < 16 of a group has the low 4
 * bits of indices j and j + 16; byte 16 + j has the high 2 bits of indices
 * j, j + 8, j + 16, j + 24. */
__device__ __forceinline__ void tq6x8(const uint8_t *p, size_t o, float *out,
                                      const float *cb = tq6_cb_d)
{
    const uint8_t *b = p + (o / 32) * 24;
    int w = (int)(o % 32);
    uint2 nb = *(const uint2 *)(b + (w & 15)), hb = *(const uint2 *)(b + 16);
    int ns = w >= 16 ? 4 : 0, hs = 2 * (w / 8);
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        uint32_t nw = t < 4 ? nb.x : nb.y, hw = t < 4 ? hb.x : hb.y;
        int sh = 8 * (t % 4);
        uint32_t idx = ((nw >> (sh + ns)) & 15u) | (((hw >> (sh + hs)) & 3u) << 4);
        out[t] = cb[idx];
    }
}

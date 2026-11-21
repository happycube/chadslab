/* The interface of b12x.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once
/* FP4-Local's contract on the prompt rows (docs/FP4LOCAL_PLAN.md 2.2: b12x's A4 prefill), for
 * GP_KQ_GROUP_MOE on KQ_NVX experts (gg_moe_rot 8): the rows of h quantized to NVFP4 with the
 * layer's gs1 (the threshold quantizer of quantize_block_fp4), the int8 tensor cores on the codes
 * (twice the E2M1 values) with a scale for each 16 of x (kt_tile A4), g, u = bf16(alpha1 acc), the
 * act bf16(bf16(g sigma(g)) u), requantized with the expert's gs2, the down product, each pair's row
 * y = bf16(alpha2 acc), and the sum of w y in float32 (k_qmoe_sum). The A4 global scales are in
 * bytes 4-7 of the heads of the KQ_NVX groups (gate and up: gs1, down: gs2; fp4local_st). The shared
 * expert runs outside (KQ_LINEAR, B12X_GLU), and MOE_B12X_OUT adds it to the routed sum.
 *
 * Ported from flashinfer's b12x (local-inference-lab/flashinfer, flashinfer/experimental/b12x;
 * Apache License 2.0; Copyright (c) 2025 by the b12x authors; Copyright 2023-2026 FlashInfer
 * community; Copyright 2025-2026 NVIDIA). See THIRD_PARTY_NOTICES.md.
 *
 * The scales of x go where k_kq_quant_x puts xs and xsum (a float for each block of 32): the scale
 * of the first 16 of a block in xs, that of the second in xsum. */

/* the nearest E4M3 value of v (to nearest even; subnormals; saturating at 448), v >= 0 */
__device__ __forceinline__ float rc_e4m3_rne(float v)
{
    if (!(v > 0.f)) {
        return 0.f;
    }
    if (v >= 448.f) {
        return 448.f;
    }
    if (v < 0.015625f) {
        return rintf(v * 512.f) * (1.f / 512.f);        /* the subnormals: steps of 2^-9 */
    }
    int e;
    float m = frexpf(v, &e);            /* v = m 2^e, m in [0.5, 1) */
    float q = rintf((m * 2.f - 1.f) * 8.f);
    return ldexpf(1.f + q * 0.125f, e - 1);
}

/* the A4 form of 16 values of x (x in bfloat16 values): their scale, and twice the E2M1 code of
 * each (int8) */
__device__ __forceinline__ float rc_a4_16(const float *x, float gs, int8_t *q)
{
    float v[16], amax = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        v[i] = rc_bf16r(x[i]);
        amax = fmaxf(amax, fabsf(v[i]));
    }
    float sf = rc_e4m3_rne(fminf(__fdiv_rn(__fmul_rn(amax, gs), 6.f), 448.f));
    uint32_t w[4] = {0, 0, 0, 0};
    if (sf > 0.f && gs != 0.f) {
        float vs = __fdiv_rn(sf, gs);
        float t1 = vs * 0.25f, t2 = vs * 0.75f, t3 = vs * 1.25f, t4 = vs * 1.75f, t5 = vs * 2.5f, t6 = vs * 3.5f,
              t7 = vs * 5.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            float a = fabsf(v[i]);
            int c = a > t7 ? 12 : a >= t6 ? 8 : a > t5 ? 6 : a >= t4 ? 4 : a > t3 ? 3 : a >= t2 ? 2 : a > t1 ? 1 : 0;
            c = v[i] < 0.f ? -c : c;
            w[i / 4] |= (uint32_t)(uint8_t)(int8_t)c << (8 * (i % 4));
        }
    }
    *(uint4 *)q = make_uint4(w[0], w[1], w[2], w[3]);
    return sf;
}

/* the A4 global scale in a KQ_NVX matrix's head */
__device__ __forceinline__ float nvx_a4_gs(const uint8_t *w)
{
    return *(const float *)(w + 4);
}

/* the expert of pair row p of the sort (start[x] <= p < start[x + 1]) */
__device__ __forceinline__ int qmoe_expert_of(const int *start, int E, int p)
{
    int lo = 0, hi = E + 1;
    while (hi - lo > 1) {
        int m = (lo + hi) / 2;
        if (start[m] <= p) {
            lo = m;
        } else {
            hi = m;
        }
    }
    return lo;
}
__global__ void k_a4_quant_h(const gp_rec *r, const int64_t *e, int8_t *q, float *slo, float *shi);
__global__ void k_qmoe_act_a4(const gp_rec *r, const int64_t *e);
__global__ void k_a4_quant_pairs(const gp_rec *r, const int64_t *e, int8_t *q, float *slo, float *shi);
__global__ void k_qmoe_y_a4(const gp_rec *r, const int64_t *e);
__global__ void k_mx8_act(const gp_rec *r, const int64_t *e);
__global__ void k_b12x_glu(const gp_rec *r, const int64_t *e);
__global__ void k_moe_b12x_out(const gp_rec *r, const int64_t *e);

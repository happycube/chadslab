#include "rc_all.cuh"
/* the rows of h of GP_KQ_GROUP_MOE in the A4 form (gs1 of the gate matrix of the first tile's expert;
 * every expert of the layer has the same) */
__global__ void k_a4_quant_h(const gp_rec *r, const int64_t *e, int8_t *q, float *slo, float *shi)
{
    PDL_START();
    qmoe_w w = qmoe_work(r, e);
    int t = DI(3), E = DI(5), hidden = DI(6);
    int nt = DP(const int, 18)[0];
    if (nt == 0 || w.tiles[0] >= E) {
        return;
    }
    float gs1 = nvx_a4_gs((const uint8_t *)(intptr_t)DP(const int64_t, 8)[w.tiles[0]]);
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int nh = hidden / 16;
    if (i >= (int64_t)t * nh) {
        return;
    }
    int row = (int)(i / nh), h = (int)(i % nh);
    float sf = rc_a4_16(DP(const float, 0) + (size_t)row * hidden + 16 * h, gs1, q + (size_t)row * hidden + 16 * h);
    (h % 2 ? shi : slo)[(size_t)row * (hidden / 32) + h / 2] = sf;
}

/* the act of the routed pairs: g, u = bf16(acc 0.5 / gs1) (the tiles' acc is 2 g sum(q sf E2M1 s)),
 * h = bf16(bf16(g sigma(g)) u) */
__global__ void k_qmoe_act_a4(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    qmoe_w w = qmoe_work(r, e);
    int E = DI(5), inner = DI(7);
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)w.start[E] * inner) {
        return;
    }
    int p = (int)(i / inner), c = (int)(i % inner);
    int x = qmoe_expert_of(w.start, E, p);
    float sc = 0.5f / nvx_a4_gs((const uint8_t *)(intptr_t)DP(const int64_t, 8)[x]);
    const float *a = DP(const float, 19) + (size_t)p * 2 * inner;
    DP(float, 20)[i] = moe_b12x_act(a[c] * sc, a[inner + c] * sc);
}

/* the act of the routed pairs in the A4 form with the gs2 of each pair's expert */
__global__ void k_a4_quant_pairs(const gp_rec *r, const int64_t *e, int8_t *q, float *slo, float *shi)
{
    PDL_START();
    qmoe_w w = qmoe_work(r, e);
    int E = DI(5), inner = DI(7), nh = inner / 16;
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)w.start[E] * nh) {
        return;
    }
    int p = (int)(i / nh), h = (int)(i % nh);
    int x = qmoe_expert_of(w.start, E, p);
    float gs2 = nvx_a4_gs((const uint8_t *)(intptr_t)DP(const int64_t, 10)[x]);
    float sf = rc_a4_16(DP(const float, 20) + (size_t)p * inner + 16 * h, gs2, q + (size_t)p * inner + 16 * h);
    (h % 2 ? shi : slo)[(size_t)p * (inner / 32) + h / 2] = sf;
}

/* y = bf16(acc 0.5 / gs2) of each routed pair's down row (in place in de) */
__global__ void k_qmoe_y_a4(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    qmoe_w w = qmoe_work(r, e);
    int E = DI(5), hidden = DI(6);
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)w.start[E] * hidden) {
        return;
    }
    int p = (int)(i / hidden);
    int x = qmoe_expert_of(w.start, E, p);
    float sc = 0.5f / nvx_a4_gs((const uint8_t *)(intptr_t)DP(const int64_t, 10)[x]);
    float *d = DP(float, 21);
    d[i] = rc_bf16r(d[i] * sc);
}

/* GP_MX8_ACT: x, n. Each 32 values as dynamic MXFP8 in place (FP4-Local's vision attention): e =
 * clamp(ceil(log2(amax / 448)), -127, 127), x = e4m3(x / 2^e) 2^e (a warp a group, as the CPU). */
__global__ void k_mx8_act(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    int g = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, l = threadIdx.x % 32;
    if (g >= DI(1) / 32) {
        return;
    }
    float *x = DP(float, 0) + (size_t)32 * g;
    float v = x[l], amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(RC_FULL_MASK, amax, o));
    }
    int ex = 0;
    if (amax > 0.f) {
        int p;
        float m = frexpf(__fdiv_rn(amax, 448.f), &p);
        ex = m == 0.5f ? p - 1 : p;
        ex = ex < -127 ? -127 : ex > 127 ? 127 : ex;
    }
    float q = rc_e4m3_rne(fabsf(ldexpf(v, -ex)));
    x[l] = ldexpf(v < 0.f ? -q : q, ex);
}

/* GP_B12X_GLU: g, u, out, n. out = bf16(bf16(g' sigma(g')) u') with g' = bf16(g), u' = bf16(u) (the
 * act of the contract: the shared expert of a prompt group). */
__global__ void k_b12x_glu(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (int64_t)DI(3)) {
        DP(float, 2)[i] = moe_b12x_act(DP(const float, 0)[i], DP(const float, 1)[i]);
    }
}

/* GP_MOE_B12X_OUT: routed (the GPU's sum of w y), cpu (its part, or none), s (the shared expert's down
 * rows, or none), slog (its gate logits), out, t, hidden. out = bf16(bf16(routed + cpu) + bf16(
 * bf16(sigmoid(bf16(slog))) bf16(s))) (moe_b12x_out). */
__global__ void k_moe_b12x_out(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    int c = blockIdx.x * blockDim.x + threadIdx.x, tok = blockIdx.y;
    int hidden = DI(6);
    if (c >= hidden) {
        return;
    }
    size_t o = (size_t)tok * hidden + c;
    float acc = DP(const float, 0)[o];
    if (r->tag[1] != GP_T_NONE && DP(const float, 1) != NULL) {
        acc += DP(const float, 1)[o];
    }
    int has = r->tag[2] != GP_T_NONE && DP(const float, 2) != NULL;
    DP(float, 4)[o] = moe_b12x_out(acc, has, has ? DP(const float, 3)[tok] : 0.f, has ? DP(const float, 2)[o] : 0.f);
}

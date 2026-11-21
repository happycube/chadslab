/* The interface of nm.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once
/* ---------- Nemotron 3.5 Bolt on the GPU (docs/NEMOTRON_BOLT_PLAN.md, P4) ----------
 * The records of compile_nemotron_step (reclank/models/nemotron/kq.py) as the CPU runs them
 * (backends/cpu/csrc/common/nemotron.c has the math). Float32 math everywhere (Pascal's fp16 is
 * slow), no tensor cores, no cp.async: every kernel runs on sm_61.
 *
 * GP_NM_MAMBA: k_nm_conv (a thread for each channel: the causal conv over the rows of the state and
 * the group, silu, then the state's new rows), k_nm_scan (a warp for each value of each head: the
 * 128 values of its state row, 4 a lane; the tokens in order), k_nm_gnorm (a block for each token
 * and group: the gated RMSNorm).
 * GP_RELU2: relu(x)^2.
 * GP_NM_ATTN: q (t x nq x hd, scaled), K, V (the float rows of the cache, position-major: [n, nk,
 * hd]), out, nq, nk, hd, t, pos: a warp for each token and query head, the positions up to its
 * own (no RoPE: the rows as they are), an online softmax.
 * GP_NM_SPLIT: idx, slots (the GPU slot of each expert, or -1), cold (the pairs the CPU computes:
 * the expert, or -1), count (the cold pairs), t * k, k, nreal.
 * GP_NM_HOT_MOE: x (t x L), idx, val, slots, up, down (the hot experts' blocks by slot), act
 * (t k x inner), de (t k x L), out (t x L), k, L, inner, t: the hot pairs' up rows, relu^2, the
 * down rows times the weight (zero rows for the cold pairs), the sum of each token's pairs. */

/* The x of the int8 products (NM_QX) from the kernel that makes it: the 32 values of a warp (lane l:
 * value l of a 32-group, at index at of the rows) to q, its scale s[at / 32], ql (the two planes; NULL:
 * int8 x in q); the bits of nm_qx32 / nm_qx32_2. GP_NM_ADDNORM (operands 8-10), GP_NM_MAMBA (20-22),
 * GP_RELU2 (3-5) and GP_NM_HOT_MOE (19-21) take q, s, ql: their output also as NM_QX's. */
__device__ __forceinline__ void nm_qx_warp(float v, size_t at, int8_t *q, float *s, int8_t *ql)
{
    float m = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(RC_FULL_MASK, m, o));
    }
    if (ql != NULL) {
        const float iv = m > 0.f ? NM_Q16 / m : 0.f;
        const int qv = __float2int_rn(v * iv), hi = (qv + 128) >> 8;
        q[at] = (int8_t)hi;
        ql[at] = (int8_t)(qv - 256 * hi);
        if (at % 32 == 0) {
            s[at / 32] = m / NM_Q16;
        }
    } else {
        const float iv = m > 0.f ? 127.f / m : 0.f;
        q[at] = (int8_t)__float2int_rn(v * iv);
        if (at % 32 == 0) {
            s[at / 32] = m / 127.f;
        }
    }
}

/* operand i of a record as an int8 / float pointer, NULL when none */
#define NM_OPQ(i) (r->tag[i] != GP_T_NONE && DP(int8_t, i) != NULL ? DP(int8_t, i) : (int8_t *)NULL)

/* GP_NM_MAMBA: zxd, conv, cw, cb, A_log, D, dt_bias, nw, ssm, y, scr, t, heads, hdim, groups,
 * nstate, kernel, eps, dt_min, nreal (, q, s, ql, sd). sd (more than one token): the new conv rows
 * and state sd bytes from the ones read (both), which stay as they were (the verify group of spec
 * decoding and its replay: the states in two sets, no copies); none or 0: in place. */
__device__ __forceinline__ int64_t nm_sd(const gp_rec *r, const int64_t *e)
{
    return r->tag[23] == GP_T_NONE ? 0 : di(r, e, 23) / 4;
}
__global__ void k_nm_conv(const gp_rec *r, const int64_t *e);
__global__ void k_nm_scan(const gp_rec *r, const int64_t *e);

/* The xor butterfly of DPW sums at once (DPW a power of 2): at each of the first log2(DPW) levels a lane keeps
 * half of its values and its partner the other half, so each sum adds the pairs of k_nm_scan's butterfly (lane
 * and lane ^ o) in its order (a + b == b + a: the same bits); then the plain levels. A lane whose bits at offsets
 * 16, 8, ... read i holds sum i (nm_multi_idx). */
template <int DPW>
__device__ __forceinline__ float nm_multi_bfly(float *v, int lane)
{
    int c = DPW;
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
        if (c > 1) {
            const bool hi = (lane & o) != 0;
#pragma unroll
            for (int i = 0; i < DPW / 2; ++i) {
                if (i < c / 2) {
                    const float send = hi ? v[i] : v[i + c / 2];
                    const float keep = hi ? v[i + c / 2] : v[i];
                    v[i] = keep + __shfl_xor_sync(RC_FULL_MASK, send, o);
                }
            }
            c /= 2;
        } else {
            v[0] += __shfl_xor_sync(RC_FULL_MASK, v[0], o);
        }
    }
    return v[0];
}

template <int DPW>
__device__ __forceinline__ int nm_multi_idx(int lane)
{
    int idx = 0, c = DPW;
    for (int o = 16; o >= 1 && c > 1; o >>= 1) {
        c /= 2;
        idx += (lane & o) ? c : 0;
    }
    return idx;
}

/* k_nm_scan in blocks of W warps of one head, DPW values of hdim a warp, U tokens a step (k_nm_scan's warps each
 * read their group's B and C rows for every token: at 4096 rows ~34 GB of L1/L2 traffic a layer, 37 ms on the
 * RTX 3060). Each chunk of T tokens' B, C, x, dt and dA goes into shared memory once for the block; a warp reads
 * a token's B and C once for its DPW values, and their sums go through one butterfly (nm_multi_bfly; U tokens'
 * at once); y goes out through shared memory by rows. Each value's state and sums are k_nm_scan's: 4 values of
 * the state a lane, its contractions written out as nvcc makes them there, the same order: the same bits. At
 * W 4, DPW 8, T 16, U 2: 4096 rows 37 -> 6.8 ms a layer on the 3060, 46 -> 11.9 on the GTX 1070; 1024 rows 9.7
 * -> 1.8. RECLANK_NM_SCAN=1: k_nm_scan. */
#define SCM_W 4
#define SCM_DPW 8
template <int W, int DPW, int T, int U>
__global__ void __launch_bounds__(32 * W) k_nm_scanm(const gp_rec *r, const int64_t *e);
int nm_scan2_on(void);
__global__ void __launch_bounds__(256) k_nm_mamba1(const gp_rec *r, const int64_t *e);
template <bool ST>
__global__ void k_nm_gnorm(const gp_rec *r, const int64_t *e);
__global__ void k_nm_relu2(const gp_rec *r, const int64_t *e);
__global__ void k_nm_attn(const gp_rec *r, const int64_t *e);
__global__ void k_nm_split(const gp_rec *r, const int64_t *e);

/* GP_NM_TAKE (Super on a small CPU: models/nemotron/gpu.py TAKE): cold (in and out: a pair's expert or -1,
 * GP_NM_SPLIT's), count (in and out), slots (the pool's: the GPU's slot of each expert, or -1), held (or none:
 * the expert device's experts, 1: left to the CPU's task, which posts them), gsl (out: E + 1 slots, the
 * pool's with the taken experts 0, the last -1), tk, E, g, pup, pdn (the pool's tables: each expert's
 * address, the mapped host memory for a cold one), gup, gdn (out: those with the taken experts' in stage),
 * stage (g experts' rows), pu, pd (the bytes of an expert's up and down rows), list (out: the count taken,
 * then their experts). Of the cold experts the expert device lacks, the g with the most pairs (on a tie the
 * one of the first pair) are the GPU's: their pairs leave cold, GP_NM_PULL (k_nm_pull, the same operands, after
 * the SIGNAL: the CPU's task starts first) copies their rows across the link into stage beside the CPU's task,
 * and NM_HOT_NV4 runs them on gsl, gup, gdn. One block. */
#define NM_TAKE_E 1024
__global__ void __launch_bounds__(1024) k_nm_take(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(256) k_nm_pull(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(1024) k_nm_staged(const gp_rec *r, const int64_t *e);

/* GP_NM_PLAN (Super's prompt groups, S6 of docs/NEMOTRON_SUPER_PLAN.md; Bolt's on a GPU without dp4a): idx,
 * slots (the GPU's slot of each expert, or -1), cold (out: the CPU's pairs, their expert or -1), count
 * (out: their count), gidx (out: the GPU's pairs), tk, k, nreal, E, a (the CPU's cost of a pair), b (the
 * GPU's cost of a cold expert: its copy over the link), g (or none: the GPU's cost of each pair it runs,
 * hot ones too: Maxwell's float tiles, where the copies hide behind the products). The pairs of each
 * expert counted; the cold experts of at most c pairs are the CPU's, the others and every hot one the
 * GPU's, c the count where the CPU's time (a for each of its pairs) and the GPU's (b for each of its
 * cold experts, g for each of its pairs) are the most even (a = 0: none the CPU's). One block. */
#define NM_PLAN_E 4096
#define NM_PLAN_T 4096
__global__ void __launch_bounds__(1024) k_nm_plan(const gp_rec *r, const int64_t *e);
__global__ void k_nm_hot_sum(const gp_rec *r, const int64_t *e);

/* GP_NM_HOT_NV4 (Super's NVFP4 experts in KQ_NV4 rows): the operands of GP_NM_HOT_MOE, x float (A16,
 * the contract of Ampere: docs/NEMOTRON_SUPER_PLAN.md section 7). A warp a row: lane l takes the
 * bytes 4 (l % 4) .. + 3 of every 8th block from l / 4 (k_nv4_gemv's decode: column 32 b + i low,
 * 32 b + 16 + i high; an E4M3 scale for each 16; the row's float32 g after the scales); the sum
 * over the warp; every lane gets it. x 16-byte aligned, cols a multiple of 32. */
__device__ __forceinline__ float nm_nv4_row_f(const uint8_t *w, const float *x, int cols)
{
    const int lane = threadIdx.x % 32, k0 = 4 * (lane % 4), nb = cols / 32;
    float acc = 0.f;
    for (int b = lane / 4; b < nb; b += 8) {
        const uint32_t c = *(const uint32_t *)(w + 16 * b + k0);
        const uint16_t sc = *(const uint16_t *)(w + cols / 2 + 2 * b);
        const float4 xl = *(const float4 *)(x + 32 * b + k0);
        const float4 xh = *(const float4 *)(x + 32 * b + 16 + k0);
        const float pl = kq_e2m1x2(c & 15) * xl.x + kq_e2m1x2((c >> 8) & 15) * xl.y +
                         kq_e2m1x2((c >> 16) & 15) * xl.z + kq_e2m1x2((c >> 24) & 15) * xl.w;
        const float ph = kq_e2m1x2((c >> 4) & 15) * xh.x + kq_e2m1x2((c >> 12) & 15) * xh.y +
                         kq_e2m1x2((c >> 20) & 15) * xh.z + kq_e2m1x2((c >> 28) & 15) * xh.w;
        acc += kq_e4m3s(sc & 0xff) * pl + kq_e4m3s(sc >> 8) * ph;
    }
    for (int o = 16; o > 0; o >>= 1) {
        acc += __shfl_xor_sync(RC_FULL_MASK, acc, o);
    }
    /* 0.5 g (the codes are twice the E2M1 values), and the 2^8 of kq_e4m3s */
    return (128.f * *(const float *)(w + cols / 2 + cols / 16)) * acc;
}

__device__ __forceinline__ size_t nm_nv4_rb(int cols)
{
    return kq_row_bytes(KQ_NV4, cols);
}

/* the rows of expert ex (its slot): operand 13 / 14 (or none), a table of each expert's device address
 * (the slots then only mark the hot experts: NemotronGPU's pool of segments), else the slot's place in
 * the stack (operand 4 / 5) */
__device__ __forceinline__ const uint8_t *nm_hot_rows(const gp_rec *r, const int64_t *e, int down, int ex, int slot,
                                                      size_t stride)
{
    if (r->tag[13 + down] != GP_T_NONE) {
        return (const uint8_t *)(intptr_t)DP(const int64_t, 13 + down)[ex];
    }
    return DP(const uint8_t, 4 + down) + (size_t)slot * stride;
}
__global__ void k_nm_hot_up_nv4(const gp_rec *r, const int64_t *e);
__global__ void k_nm_hot_down_nv4(const gp_rec *r, const int64_t *e);
template <bool DOWN, int R, int U, int NIT = 1, int MINB = 1>
__global__ void __launch_bounds__(256, MINB) k_nm_hot_nv4b(const gp_rec *r, const int64_t *e);
int nm_hot_b_on(void);

/* GP_NM_QX: x, rows, cols, q, s: the float rows as int8 with a scale of each 32 (max |x| / 127,
 * rounded to the nearest even); a thread for each 32. */
__device__ __forceinline__ void nm_qx32(const float *x, int8_t *q, float *s)
{
    float v[32], m = 0.f;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        float4 a = ((const float4 *)x)[u];
        v[4 * u] = a.x; v[4 * u + 1] = a.y; v[4 * u + 2] = a.z; v[4 * u + 3] = a.w;
    }
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        m = fmaxf(m, fabsf(v[i]));
    }
    const float iv = m > 0.f ? 127.f / m : 0.f;
    *s = m / 127.f;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        int a = __float2int_rn(v[4 * u] * iv), b = __float2int_rn(v[4 * u + 1] * iv);
        int c = __float2int_rn(v[4 * u + 2] * iv), d = __float2int_rn(v[4 * u + 3] * iv);
        ((uint32_t *)q)[u] = (uint32_t)(a & 255) | ((uint32_t)(b & 255) << 8) | ((uint32_t)(c & 255) << 16) |
                             ((uint32_t)(d & 255) << 24);
    }
}

/* The two planes of 32 values (iq2.cuh): hi to qh, lo to ql, the scale to *s. */
__device__ __forceinline__ void nm_qx32_2(const float *x, int8_t *qh, int8_t *ql, float *s)
{
    float v[32], m = 0.f;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        float4 a = ((const float4 *)x)[u];
        v[4 * u] = a.x; v[4 * u + 1] = a.y; v[4 * u + 2] = a.z; v[4 * u + 3] = a.w;
    }
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        m = fmaxf(m, fabsf(v[i]));
    }
    const float iv = m > 0.f ? NM_Q16 / m : 0.f;
    *s = m / NM_Q16;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        uint32_t h = 0, l = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int q = __float2int_rn(v[4 * u + k] * iv), hi = (q + 128) >> 8, lo = q - 256 * hi;
            h |= (uint32_t)(hi & 255) << (8 * k);
            l |= (uint32_t)(lo & 255) << (8 * k);
        }
        ((uint32_t *)qh)[u] = h;
        ((uint32_t *)ql)[u] = l;
    }
}
__global__ void __launch_bounds__(1024) k_nm_addnorm(const gp_rec *r, const int64_t *e);
__global__ void k_nm_qx(const gp_rec *r, const int64_t *e);

/* GP_NM_IQ2_LIN: q, s (of NM_QX), w (IQ2_XXS rows), rows, cols, t, out: a warp for each NM_LR rows
 * (nm_iq2_rows_x2), the tokens in turn. */
#define NM_LR 2
__global__ void k_nm_iq2_lin(const gp_rec *r, const int64_t *e);
int nm_q2_form(void);
template <int R, int U, bool X2>
__global__ void __launch_bounds__(256) k_nm_q2_lin(const gp_rec *r, const int64_t *e);

template <int R, int U>
static void nm_q2_lin_launch(bool x2, unsigned nb, cudaStream_t s, const gp_rec *dr, const int64_t *denv)
{
    if (x2) {
        k_nm_q2_lin<R, U, true><<<nb, 256, 0, s>>>(dr, denv);
    } else {
        k_nm_q2_lin<R, U, false><<<nb, 256, 0, s>>>(dr, denv);
    }
}

/* the rows of a warp of the hot experts (k_nm_hot_up8, k_nm_hot_down8) */
#define NM_HR 4
__global__ void k_nm_hot_up8(const gp_rec *r, const int64_t *e);
__global__ void k_nm_hot_qa(const gp_rec *r, const int64_t *e);

/* the down rows of the k pairs of token blockIdx.y (a warp a pair: blockDim k warps, NM_LR rows a
 * block), times their weights, summed in the order of the slots (k_nm_hot_sum's) through shared
 * memory: straight to the sum (operand 8). (The global tables of the grid: blocks of a few rows
 * each filling the shared copy cost more than the lookups.) */
#define NM_KMAX 16
__global__ void k_nm_hot_down8(const gp_rec *r, const int64_t *e);
__global__ void k_nm_hot_qx(const gp_rec *r, const int64_t *e);

/* ---------- the hot experts of a small group by expert (GP_NM_HOT_MOE, int8 x, 2 <= t <= NM_HG) ----------
 * The pairs of a verify group share experts (the tokens of a block are alike: 40 experts for the 72
 * pairs of a layer on the code prompt): a block for each pair (grid y), and only the first pair of
 * each expert works, for all the pairs of that expert (nm_hg_pairs: at most one a token). Each warp
 * decodes the weights of its R rows once a part and adds their products with the x of P pairs at a
 * time (more: the weights decoded again); the sum of each pair in the order of the one-pair kernels
 * (the same floats). k_nm_hg_up: relu^2 to act (then k_nm_hot_qa); k_nm_hg_down: times the weight,
 * to de (operand 7); k_nm_hg_sum: the slots of each token in order. 4 warps a block, at most 102
 * registers (NM_HGB: the spills of more pairs a pass cost more than the decodes they save). The
 * kernels are bound by the LSU pipe (the grid lookups, the x loads, the shuffles: nm_wsum); R = 4,
 * P = 2 on the 3090: the hot experts of a verify group 7.0 -> 5.95 ms. X2 (two planes, operands 17 and
 * 18) at compile time: one plane does no products of the low one; the block sums to float by the magic
 * number (nm_t8_i2f: exact, so the same floats). */
#define NM_HG 8
#ifndef NM_HGB
#define NM_HGB 5                    /* the blocks of an SM (the registers: 102) */
#endif

/* the pairs of the expert of pair p in the order of the pairs to pr[] (shared), their count (0: pair p
 * is not the first of its expert, or a cold one); blockDim >= t k (<= 128 pairs) */
__device__ __forceinline__ int nm_hg_pairs(const gp_rec *r, const int64_t *e, int p, int np, int *pr)
{
    __shared__ uint32_t mk[4];
    __shared__ int before;
    const int i = threadIdx.x;
    const int sp = nm_hot_key(r, e, p);
    const int si = i < np ? nm_hot_key(r, e, i) : -1;
    if (i == 0) {
        before = 0;
    }
    __syncthreads();
    if (i < p && si == sp) {
        before = 1;
    }
    const uint32_t b = __ballot_sync(RC_FULL_MASK, i >= p && i < np && si == sp);
    if (i < 128 && i % 32 == 0) {
        mk[i / 32] = b;
    }
    __syncthreads();
    if (sp < 0 || before) {
        return 0;
    }
    int n = 0;
    for (int w = 0; w < 4; ++w) {
        for (uint32_t m = mk[w]; m; m &= m - 1) {
            if (i == 0 && n < NM_HG) {
                pr[n] = 32 * w + __ffs(m) - 1;
            }
            ++n;
        }
    }
    __syncthreads();
    return min(n, NM_HG);
}

/* an int32 block sum c (|c| < 2^22) as a float exactly: float(c + 0x4B400000) - 12582912 (I2F is a quarter of the
 * rate on Pascal; this is two full-rate ops) */
__device__ __forceinline__ float nm_t8_i2f(int c)
{
    return __int_as_float(c + 0x4B400000) - 12582912.f;
}

/* acc[m][r] += the products of R rows (row0, rb apart) with the x of n <= P pairs (x of pair m: qh +
 * xo[m] (shared), its scales xs + xo[m] / 32): the weights of a part decoded once for all */
template <int R, int P, bool X2>
__device__ __forceinline__ void nm_hg_rows(const uint8_t *row0, size_t rb, int cols, int n, const int *xo,
                                           const int8_t *qh, const int8_t *ql, const float *xs, int lane,
                                           const uint64_t *grid, float (&acc)[P][R])
{
    const int np = cols / 32;
    for (int c0 = 0; c0 < np; c0 += 32) {
        uint2 pt[1][R];
        uint32_t dh[1][R];
        nm_q2_load<R, 1>(row0, rb, cols, c0, lane, pt, dh);
        const int p = c0 + lane;
        if (p >= np) {
            continue;
        }
        int w[R][8];
        float db[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                nm_q2_wl(pt[0][r].x, pt[0][r].y, l, grid, &w[r][2 * l], &w[r][2 * l + 1]);
            }
            db[r] = nm_q2_db((uint16_t)dh[0][r], pt[0][r].y);
        }
#pragma unroll
        for (int m = 0; m < P; ++m) {
            if (m < n) {
                const int8_t *q = qh + xo[m] + 32 * p;
                const int4 h0 = __ldg((const int4 *)q), h1 = __ldg((const int4 *)(q + 16));
                int4 l0 = make_int4(0, 0, 0, 0), l1 = l0;
                if (X2) {
                    l0 = __ldg((const int4 *)(ql + xo[m] + 32 * p));
                    l1 = __ldg((const int4 *)(ql + xo[m] + 32 * p + 16));
                }
                const int hx[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
                const int lx[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
                const float sx = __ldg(xs + xo[m] / 32 + p);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int sh = 0, sl = 0;
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        sh = rc_dp4a(w[r][2 * l + 1], hx[2 * l + 1], rc_dp4a(w[r][2 * l], hx[2 * l], sh));
                        if (X2) {
                            sl = rc_dp4a(w[r][2 * l + 1], lx[2 * l + 1], rc_dp4a(w[r][2 * l], lx[2 * l], sl));
                        }
                    }
                    /* (256 sh + sl as an int's conversion: fma rounds the exact sum once) */
                    const float c = X2 ? __fmaf_rn(nm_t8_i2f(sh), 256.f, nm_t8_i2f(sl)) : nm_t8_i2f(sh);
                    acc[m][r] += c * db[r] * sx;
                }
            }
        }
    }
}
template <int R, int P, bool X2>
__global__ void __launch_bounds__(128, NM_HGB) k_nm_hg_up(const gp_rec *r, const int64_t *e);
template <int R, int P, bool X2>
__global__ void __launch_bounds__(128, NM_HGB) k_nm_hg_down(const gp_rec *r, const int64_t *e);
int nm_hg_form(void);

template <int R, int P, bool X2>
static void nm_hg_launch_x(int64_t t, int64_t k, int64_t L, int64_t inner, cudaStream_t s, const gp_rec *dr,
                           const int64_t *denv)
{
    k_nm_hg_up<R, P, X2><<<dim3((unsigned)(inner / (4 * R)), (unsigned)(t * k)), 128, 0, s>>>(dr, denv);
    k_nm_hot_qa<<<(unsigned)((t * k * inner / 32 + 127) / 128), 128, 0, s>>>(dr, denv);
    k_nm_hg_down<R, P, X2><<<dim3((unsigned)(L / (4 * R)), (unsigned)(t * k)), 128, 0, s>>>(dr, denv);
}

/* x2: x and act in two planes (operands 17 and 18) */
template <int R, int P>
static void nm_hg_launch(int64_t t, int64_t k, int64_t L, int64_t inner, cudaStream_t s, const gp_rec *dr,
                         const int64_t *denv, bool x2)
{
    if (x2) {
        nm_hg_launch_x<R, P, true>(t, k, L, inner, s, dr, denv);
    } else {
        nm_hg_launch_x<R, P, false>(t, k, L, inner, s, dr, denv);
    }
}
__global__ void k_nm_hg_sum(const gp_rec *r, const int64_t *e);
__global__ void k_nm_hot_oq(const gp_rec *r, const int64_t *e);

/* ---------- the attention on the bfloat16 cache ----------
 * GP_NM_KV: k, v (t x per float32), K, V (the cache rows, bfloat16 bits, position-major), per,
 * t, pos: rounded to the nearest even (as torch's bfloat16).
 * GP_NM_ATTN2: q (t x nq x hd, raw), K, V, out, nq, nk, hd (128), t, pos, scratch, scale. A block
 * for each token, KV head and chunk of the positions the token sees (pos + j + 1, in NM_NCH(t)
 * chunks: the grid does not depend on pos, so a graph holds it): its 16 query heads over tiles of
 * 32 keys in shared memory, an online softmax; then k_nm_attn_merge adds the chunks of each query
 * head. Float32 math (Pascal). */
#define NM_HD 128
#define NM_QH 16
#define NM_TILE 32
#define NM_PARTS 256
__host__ __device__ __forceinline__ int nm_nch(int t)
{
    return t >= NM_PARTS ? 1 : (t == 1 ? 128 : NM_PARTS / t);
}

__device__ __forceinline__ uint16_t nm_bf16(float x)
{
    uint32_t u = __float_as_uint(x);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
__global__ void k_nm_kv(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(256) k_nm_attn2(const gp_rec *r, const int64_t *e);

/* GP_NM_ATTN2 of a group (t >= NM_FA_MIN) on the tensor cores, FlashAttention-2's form: a block for 8 tokens and
 * a KV head, warp w taking token j0 + w's 16 query heads (an m16 tile: the causal end pos + j + 1 the warp's
 * own); the keys and values of 64 positions a step in shared memory (bfloat16 as cached; the values as
 * columns), shared by the 8 tokens (k_nm_attn2 read every key again for each token: 51 ms a layer of a group
 * of 4096 at 8K). q times scale and P to bfloat16 (as the flash kernels of the reference's runtime), the
 * sums and the online softmax float32. Writes out directly (no chunks to merge). */
#define NM_FA_MIN 64
#define NM_FA_KT 64
#define NM_FA_KW (NM_HD + 8)            /* the bfloat16 of a key row in shared memory (16 bytes of padding) */
#define NM_FA_VW (NM_FA_KT + 8)         /* of a value column */
__device__ __forceinline__ uint32_t nm_bf2(float lo, float hi)
{
    return (uint32_t)nm_bf16(lo) | ((uint32_t)nm_bf16(hi) << 16);
}
__global__ void __launch_bounds__(256) k_nm_fattn(const gp_rec *r, const int64_t *e);
int nm_fa_on(void);
__global__ void k_nm_attn_merge(const gp_rec *r, const int64_t *e);

/* ---------- the experts of a prompt group (GP_NM_GROUP_MOE) ----------
 * Every pair of the group on the GPU: the experts it holds from their slots, the others straight
 * from the host memory the GPU maps (zero copy: each expert crosses PCIe once for the group, at
 * ~11-12 GB/s on PCIe 3.0 x16), so no buffer of copies takes the memory of a small card.
 * Operands: x (t x L), idx, val, pup, pdn (the device address of each expert's up and down rows,
 * int64), qx, sx (t x L int8, t x L / 32), act (t k x inner), qa, sa, de (t k x L), out (t x L),
 * work (int32: E + 1 starts, E counts, t k pairs), k, L, inner, t, E, nreal. A pair of idx -1 is
 * left out (another GPU runs it: NemotronGPU's expert device, models/nemotron/gpu.py).
 * k_nm_gsort (one block): the pairs of the real tokens by expert. k_nm_gup: a block for each
 * expert and tile of 32 up rows: the tile into shared memory once, then every pair of the expert
 * (dp4a on int8 x), relu^2. k_nm_gqa: the act to int8. k_nm_gdown: as k_nm_gup on the down rows,
 * times the weight. k_nm_gsum: the slots of each token in their order. */
#define NM_GROWS 32
#define NM_GMAXB 10                 /* the blocks of 256 of a row: inner <= 2560 */
__global__ void k_nm_gqx(const gp_rec *r, const int64_t *e);

/* GP_NM_GROUP_MOE's operand 23 (or none): a chunk of the experts and a window of its pairs, x0 | nx << 16 | pass << 32 |
 * cap << 40 (models/nemotron/gpu.py: Super's stage in chunks on a small GPU). The chunk's tiles are those of the nx
 * experts from x0; with cap, its pairs (their sorted positions from start[x0]) in windows of cap, pass the one of
 * this record: the act and the outputs of a window's pairs in the scratch by their position in it (a window's, not
 * a group's, scratch), added to the tokens' rows after it (k_nm_gsumw). */
struct nm_win {
    int x0, nx, w0, w1, cap, first;
};
__device__ __forceinline__ nm_win nm_window(const gp_rec *r, const int64_t *e, const int *start, int E)
{
    nm_win w = {0, E, 0, 0, 0, 1};
    if (r->tag[23] != GP_T_NONE) {
        const int64_t c = di(r, e, 23);
        w.x0 = (int)(c & 0xffff);
        w.nx = (int)((c >> 16) & 0xffff);
        const int pass = (int)((c >> 32) & 0xff);
        w.cap = (int)(c >> 40);
        w.first = w.x0 == 0 && pass == 0;
        if (w.cap > 0) {
            const int a1 = start[w.x0 + w.nx];
            w.w0 = start[w.x0] + pass * w.cap;
            w.w1 = min(w.w0 + w.cap, a1);
        }
    }
    return w;
}
__global__ void __launch_bounds__(1024) k_nm_gsort(const gp_rec *r, const int64_t *e);

/* the tile: nrow rows of rb bytes from src (8-byte aligned) into dst */
__device__ __forceinline__ void nm_tile_load(uint8_t *dst, const uint8_t *src, size_t nbytes)
{
    const uint2 *s = (const uint2 *)src;
    uint2 *d = (uint2 *)dst;
    for (size_t i = threadIdx.x; i < nbytes / 8; i += blockDim.x) {
        d[i] = s[i];
    }
}
__global__ void __launch_bounds__(256) k_nm_gup(const gp_rec *r, const int64_t *e);
__global__ void k_nm_gqa(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(256) k_nm_gdown(const gp_rec *r, const int64_t *e);
__global__ void k_nm_gsumw(const gp_rec *r, const int64_t *e);
__global__ void k_nm_gsum(const gp_rec *r, const int64_t *e);

/* GP_NM_IQ2_LIN of a prompt group (t > 16): a block for each tile of 32 rows, the tile in shared
 * memory once (cols <= 5376: 1392 bytes a row, 44 KB); warp w takes rows w, w + 8, ...,
 * NM_TT tokens at a time (nm_row_tt: each lane's weights decoded once for them). */
#define NM_LMAXB 21
__global__ void __launch_bounds__(256) k_nm_iq2_gemm(const gp_rec *r, const int64_t *e);

/* ---------- the tiled int8 product of a prompt group (GP_NM_GEMM8) ----------
 * q, s (the int8 rows of x and their scales of each 32: NM_QX), w, type (KQ_IQ2R, KQ_NV4 or
 * KQ_Q8_0), rows, cols, t, out (t x rows). A block of 256 threads makes a tile of 64 rows x 64
 * tokens; for each 32 columns it decodes the 64 rows to int8 in shared memory once (the 8 values
 * of a grid index of IQ2_XXS, 4 E2M1 codes through kt_e2m1x4, or the Q8_0 bytes) with the scale of
 * each (two for NVFP4: a scale for each 16), loads the 64 int8 rows of x, then each thread adds a
 * 4 x 4 patch with dp4a (8 for each 32, as two halves for NVFP4). Float32 sums of the scaled int32
 * of each 32 (16). Pascal: 48 KB of shared memory is plenty, dp4a on sm_61. */
#define G8_BM 64
#define G8_BN 64
template <int F, bool X2>
__global__ void __launch_bounds__(256) k_nm_gemm8(const gp_rec *r, const int64_t *e);

/* ---------- the experts of a prompt group as tiles (k_nm_gup8 / k_nm_gdown8) ----------
 * A block for each expert and 32 rows of its up (or down) matrix: the 32 raw IQ2_XXS rows into
 * shared memory once (from the GPU's slot or the mapped host memory: each expert crosses PCIe once),
 * then for each 32 of the expert's pairs and each 32 columns: the rows decoded to int8 (one grid
 * index a thread), the pairs' x (one or two planes), and a 2 x 2 patch of dot products a thread
 * (dp4a). up: relu^2 into act; down: times the weight into de. Same sums for any count of pairs. */
#define GM_BM 32
#define GM_BN 32
template <bool DOWN, bool X2>
__global__ void __launch_bounds__(256) k_nm_gtile(const gp_rec *r, const int64_t *e);
template <bool DOWN, bool X2>
__global__ void __launch_bounds__(256) k_nm_gtile_tc(const gp_rec *r, const int64_t *e);

__host__ static size_t nm_gtile_smem(int cols)
{
    const size_t rb = nm_q2_rb(cols);
    return ((GM_BM * rb + 15) & ~(size_t)15) + (size_t)(GM_BM + 2 * GM_BN) * 9 * 4 + (GM_BM + GM_BN) * 4;
}

/* k_nm_gemm8 with 128 columns a step (G8_BK): a quarter of the barriers, 4 parts of 32 (8 for the
 * scales of NVFP4) in flight a step. The weights: 64 rows x 128 values, 4 quarter-rows a thread
 * (one 32-part each of the 4); x: 64 tokens x 128 (x 2 planes), 8 words a thread. */
#define G8_BK 128
/* the word w of row r of k_nm_gemm8k's tiles: the 16-byte chunks of a row in the order chunk ^ (r / 4
 * % 8), so the 16 rows of tokens a warp reads (4 apart) are in other banks; read 4 words at a time
 * (the rows padded to 33 words and read a word at a time took 96 loads for 256 dp4a a part) */
#define G8_SW(r, w) (((((w) >> 2) ^ (((r) >> 2) & 7)) << 2) | ((w) & 3))
template <int F, bool X2>
__global__ void __launch_bounds__(256, 2) k_nm_gemm8k(const gp_rec *r, const int64_t *e);

/* k_nm_gemm8k's products of one x plane (X2 false) on Pascal, double-buffered in registers: the next step's global
 * words (the weights' raw words, x's) are loaded while the step at hand is summed, and decoded into shared memory at
 * the top of the next step; G8R rows x G8T tokens a thread (16 x 16 threads: tiles of 16 G8R rows x 16 G8T tokens; rows
 * ty + 16 i, tokens tx + 16 j), NP parts of 32 columns a step, the 16-byte chunks of a row swizzled by its index
 * (the 16 tokens a warp reads on other banks); each half's int sum to float by the magic number (exact below 2^22:
 * a half is at most 16 * 128 * 127). The same float steps as k_nm_gemm8k (p = (float)c1 * a1, then fma((float)c0, a0,
 * p), then fma(that, xsc, acc), as nvcc contracts its sum there), so the same bits. On the P6000 (Bolt's prompt of
 * 1K, bench of the kernel alone): the NVFP4 Mamba in 25.1 -> 16.0 ms (G8R 4, NP 4), its out 11.2 -> 7.0, the IQ2
 * shared expert's 5.5 / 5.9 -> 4.5 / 4.4, the Q8_0 q / o 7.2 -> 4.0 (G8R 8, NP 1). The old kernel loaded each step's
 * words after the barrier and waited for them; larger tiles than these spill. */
#define G8D_SW(r, w) (NP >= 4 ? (((((w) >> 2) ^ ((r) & 7)) << 2) | ((w) & 3)) \
                              : (((((w) >> 2) ^ ((r) & (2 * NP - 1))) << 2) | ((w) & 3)))

__device__ __forceinline__ float nm_g8d_i2f(int c)
{
    return __int_as_float(c + 0x4B400000) - 12582912.f;
}

template <int F, int NP>
struct nm_g8d_raw {
    uint32_t a[NP], b[NP], c[NP];
};

/* the raw words of a row's NP parts from column k0 (lane l of 4): IQ2R the part and the block's d, NVFP4 the 4 bytes
 * of codes and the 2 scales, Q8_0 the 8 bytes and the d */
template <int F, int NP>
__device__ __forceinline__ void nm_g8d_load(nm_g8d_raw<F, NP> &o, const uint8_t *wr, int cols, int k0, int l, bool ok)
{
#pragma unroll
    for (int part = 0; part < NP; ++part) {
        const int kk = k0 + 32 * part;
        o.a[part] = o.b[part] = o.c[part] = 0;
        if (!ok || kk >= cols) {
            continue;
        }
        if (F == KQ_IQ2R) {
            const uint2 pt = nm_q2_part(wr, kk / 256, (kk % 256) / 32);
            o.a[part] = pt.x;
            o.b[part] = pt.y;
            o.c[part] = nm_q2_dh(wr, cols, kk / 256);
        } else if (F == KQ_NV4) {
            o.a[part] = *(const uint32_t *)(wr + (size_t)(kk / 32) * 16 + 4 * l);
            o.b[part] = *(const uint16_t *)(wr + cols / 2 + 2 * (kk / 32));
        } else {
            const uint8_t *blk = wr + (size_t)(kk / 32) * 34;
            const uint16_t *b16 = (const uint16_t *)(blk + 2 + 8 * l);
            o.a[part] = (uint32_t)b16[0] | ((uint32_t)b16[1] << 16);
            o.b[part] = (uint32_t)b16[2] | ((uint32_t)b16[3] << 16);
            o.c[part] = *(const uint16_t *)blk;
        }
    }
}
template <int F, int G8R, int G8T, int NP>
__global__ void __launch_bounds__(256, 2) k_nm_gemm8d(const gp_rec *r, const int64_t *e);
int nm_g8d_on(void);

/* k_nm_gemm8d of a matrix: 8 x 4 tiles and steps of one part for 2048-8192 rows, else 4 x 4 and 4 parts (the
 * bench's best of each of Bolt's shapes) */
template <int F>
static void nm_g8d_launch(int64_t rows, int64_t t, cudaStream_t s, const gp_rec *dr, const int64_t *denv)
{
    if (rows >= 2048 && rows <= 8192) {
        dim3 gr((unsigned)((rows + 127) / 128), (unsigned)((t + 63) / 64));
        k_nm_gemm8d<F, 8, 4, 1><<<gr, 256, 0, s>>>(dr, denv);
    } else {
        dim3 gr((unsigned)((rows + 63) / 64), (unsigned)((t + 63) / 64));
        k_nm_gemm8d<F, 4, 4, 4><<<gr, 256, 0, s>>>(dr, denv);
    }
}
template <int F, bool X2>
__global__ void __launch_bounds__(256) k_nm_gemm8_tc(const gp_rec *r, const int64_t *e);

/* k_nm_gemm8_tc8: a group of at most 8 tokens (a verify group of the drafter's block; the drafter's
 * own block): one n8 tile. Each warp its own 16 rows and its own copy of the x tile, 128 columns a
 * step, so no barrier of the block (4 warps: a block of 64 rows); the decode of k_nm_gemm8_tc (each
 * weight decoded once for the 8 tokens; the raw words of a step loaded before the decode), the same
 * mma forms. (k_nm_gemm8_tc's 64 x 64 tiles did 8 times the work; a first form with the block's
 * barriers and 180 registers ran at 19% of the DRAM rate.) */
#define G8S_BM 64
int nm_ks_env(void);
template <int F, bool X2>
__global__ void __launch_bounds__(128, 4) k_nm_gemm8_tc8(const gp_rec *r, const int64_t *e);

/* k_nm_t8: KQ_NV4, IQ2_XXS or Q8_0 rows on a group of at most 8 tokens (the drafter's verify group, its block)
 * on the tensor cores. A block of 8 warps takes 128 rows (16 a warp); x (the two planes of the 8
 * tokens) staged for the block 512 columns at a time; each warp decodes its rows 128 columns a step:
 * lane l the 32 code bytes of row l / 2, parts 2 (l % 2) and 2 (l % 2) + 1 (two 16-byte loads), as
 * int8 words in the order of the values (kt_e2m1x4), rows 36 words apart (the A fragments without
 * bank conflicts, 16-byte stores), and its 4 scales from one 4-byte load. gridDim.y > 1: the columns
 * in shares, each block's sums to part (gridDim.y x t x rows), added in order by k_nm_t8_sum. */
#define NV8_BM 128
#define NV8_XK 512
#define NV8_WS 36
template <int F, bool X2>
__global__ void __launch_bounds__(256) k_nm_t8(const gp_rec *r, const int64_t *e, float *part);
__global__ void k_nm_t8_sum(const gp_rec *r, const int64_t *e, const float *part, int ks);

/* ---------- k_nm_t8v: rows on a group of at most 8 tokens, the weights streamed ----------
 * As k_nm_t8 (a block of 8 warps, 16 rows a warp; the tensor cores; x the two planes of NM_QX), with
 * the latency of the weights hidden: each warp copies the raw bytes of its 16 rows for a step of 128
 * columns to shared memory (cp.async, coalesced; T8_ST steps in flight), and each lane decodes from
 * there just the values of its A fragments into registers (rows g, g + 8: per 32 columns 2 words a
 * row; NVFP4 2 halves of 16 for the scales). The block's column share (at most T8_XK) of x is
 * staged once. The shares (gridDim.y, nm_t8_ks) so that every matrix fills the GPU; their sums to
 * part, added in order by k_nm_t8_sum. k_nm_t8 took 40-130 us a product (the lanes' loads of their
 * own rows: 34 2-byte loads a step for Q8_0, the IQ2 grid from global memory, 1-2 blocks an SM). */
#ifndef T8_XK
#define T8_XK 512
#endif

/* the bytes of a row of a stage of S steps, padded to words = rem mod m (the lanes of a fragment in
 * other banks: NVFP4, Q8_0 4 mod 8 (and 16-byte rows), IQ2 2 mod 4) */
__host__ __device__ constexpr int t8_pad(int need, int m, int rem)
{
    return (((need + 3) / 4 - rem + m - 1) / m * m + rem) * 4;
}

template <int F, int S>
__host__ __device__ constexpr int t8_rb()
{
    return F == KQ_NV4 ? t8_pad(72 * S, 8, 4) : F == KQ_IQ2R ? t8_pad(32 * S + 4 * ((S + 1) / 2), 4, 2)
                                                             : t8_pad(136 * S, 8, 4);
}

/* XK: the most columns of a share (x staged once: NVFP4 2048, a share of the long rows' in_proj
 * half its columns; the others 512, two blocks an SM) */
template <int F>
__host__ __device__ constexpr int t8_xk()
{
    return F == KQ_NV4 ? 2048 : T8_XK;
}

template <int F, bool X2, int S, int ST>
__host__ __device__ constexpr size_t t8_smem()
{
    return (size_t)(X2 ? 2 : 1) * 8 * (t8_xk<F>() + 16) + 8 * (t8_xk<F>() / 32) * 4 + (F == KQ_IQ2R ? 256 * 8 : 0) +
           (size_t)8 * ST * 16 * t8_rb<F, S>();
}
int nm_t8_ks(int64_t rows, int64_t cols, int *spb, int S = 1, int xk = T8_XK);

__device__ __forceinline__ void nm_cp(void *smem, const void *gmem, int bytes)
{
#if RC_SM80
    unsigned sa = (unsigned)__cvta_generic_to_shared(smem);
    if (bytes == 16) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(gmem));
    } else if (bytes == 8) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(sa), "l"(gmem));
    } else {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(sa), "l"(gmem));
    }
#else
    memcpy(smem, gmem, bytes);
#endif
}

template <int N>
__device__ __forceinline__ void nm_cp_wait()
{
#if RC_SM80
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

/* the end of a group of nm_cp (nothing below sm_80, where nm_cp is a plain
 * copy: a bare commit_group broke the real sm_61 build) */
__device__ __forceinline__ void nm_cp_commit()
{
#if RC_SM80
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

/* E2M1 codes to int8 (kt_e2m1x4's values; the signs as (v ^ m) + (m & 1): no __vsub4). The sign of a
 * zero (code 8, -0: Super's checkpoint has them) is dropped: its 0xff + 1 carried into the next byte */
__device__ __forceinline__ uint32_t nm_e2m1x4(uint32_t q)
{
    const uint32_t c = q & 0x0f0f0f0fu, i = c & 0x07070707u, t = i | (i >> 4);
    const uint32_t sel = (t & 0xffu) | ((t >> 8) & 0xff00u);
    const uint32_t mag = __byte_perm(0x03020100u, 0x0c080604u, sel);
    const uint32_t nz = ((mag + 0x7f7f7f7fu) >> 7) & 0x01010101u;     /* (mag <= 12: no carry) */
    const uint32_t b = (c >> 3) & nz;
    return (mag ^ (b * 0xffu)) + b;
}

/* the int8x4 word of half h of grid index l of an IQ2 part (ix, aux) */
__device__ __forceinline__ uint32_t nm_q2_half(uint32_t ix, uint32_t aux, int l, int h, const uint64_t *grid)
{
    const uint32_t s7 = (aux >> (7 * l)) & 127, s8 = s7 | ((__popc(s7) & 1) << 7);
    const uint32_t b = (((s8 >> (4 * h)) & 15) * 0x204081u) & 0x01010101u;
    const uint64_t gg = grid[(ix >> (8 * l)) & 255];
    return ((uint32_t)(h ? gg >> 32 : gg) ^ (b * 255u)) + b;
}

/* two E4M3 bytes (the low 16 bits of b) as floats, 2^-8 times their values (kq_e4m3s: the bits in a
 * float16; the 256 goes to the row's scale, so the products are those of kq_e4m3) */
__device__ __forceinline__ float2 nm_e4m3x2(uint32_t b)
{
    const uint32_t h = ((b & 0x7fu) << 7) | ((b & 0x80u) << 8) | ((b & 0x7f00u) << 15) | ((b & 0x8000u) << 16);
    return __half22float2(*(const __half2 *)&h);
}

/* a Q8_0 word at byte off (2-aligned) of a row of the stage */
__device__ __forceinline__ uint32_t nm_q8w(const uint8_t *row, int off)
{
    if (off & 2) {
        return __byte_perm(*(const uint32_t *)(row + off - 2), *(const uint32_t *)(row + off + 2), 0x5432);
    }
    return *(const uint32_t *)(row + off);
}
template <int F, bool X2, int S, int ST>
__global__ void __launch_bounds__(256) k_nm_t8v(const gp_rec *r, const int64_t *e, float *part, int spb);
int nm_t8v_on(void);

template <int F, bool X2, int S, int ST>
static void nm_t8v_go(dim3 gv, cudaStream_t s, const gp_rec *dr, const int64_t *denv, float *part, int spb)
{
    static int attr = 0;
    if (attr != gg_epoch) {
        cudaFuncSetAttribute(k_nm_t8v<F, X2, S, ST>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)t8_smem<F, X2, S, ST>());
        attr = gg_epoch;
    }
    k_nm_t8v<F, X2, S, ST><<<gv, 256, t8_smem<F, X2, S, ST>(), s>>>(dr, denv, part, spb);
}
int nm_t8_form(int type);

/* GP_NM_GEMM8 of rows x cols on t <= 8 tokens by k_nm_t8v: false when the shares do not fit part */
template <int F, bool X2>
static bool nm_t8v_launch(int64_t rows, int64_t cols, int64_t t, cudaStream_t s, const gp_rec *dr,
                          const int64_t *denv, float *part, size_t part_n)
{
    const int f = nm_t8_form(F), S = f / 10;
    if (cols % (128 * S) != 0) {
        return false;
    }
    int spb = 0;
    const int ks = nm_t8_ks(rows, cols, &spb, S, t8_xk<F>());
    if (ks > 1 && (size_t)ks * t * rows > part_n) {
        return false;
    }
    dim3 gv((unsigned)((rows + 127) / 128), (unsigned)ks);
    switch (f) {
    case 12: nm_t8v_go<F, X2, 1, 2>(gv, s, dr, denv, part, spb); break;
    case 14: nm_t8v_go<F, X2, 1, 4>(gv, s, dr, denv, part, spb); break;
    case 22: nm_t8v_go<F, X2, 2, 2>(gv, s, dr, denv, part, spb); break;
    case 23: nm_t8v_go<F, X2, 2, 3>(gv, s, dr, denv, part, spb); break;
    case 42: nm_t8v_go<F, X2, 4, 2>(gv, s, dr, denv, part, spb); break;
    default: nm_t8v_go<F, X2, 1, 3>(gv, s, dr, denv, part, spb); break;
    }
    if (ks > 1) {
        k_nm_t8_sum<<<(unsigned)((t * rows + 255) / 256), 256, 0, s>>>(dr, denv, part, ks);
    }
    return true;
}

/* ---------- k_nm_t8d: NVFP4, IQ2_XXS or Q8_0 rows on a group of at most 8 tokens with dp4a (no tensor cores) ----------
 * The products of a verify group on Pascal (k_nm_gemm8k's tiles of 64 tokens did 8: 92 of the 103 ms
 * of a group). As k_nm_q2_lin: warps over groups of R rows, a lane a block of 32 values; each lane
 * decodes its block of each row once into 8 int8 words (the scales: Q8_0 one, NVFP4 one a half)
 * and adds their products with the two planes of x of every token (dp4a, the int32 sums of a block,
 * then its scales). x from global memory (a group's x: 8 rows of 2 planes). The sums of the lanes in
 * a transposed butterfly (nm_wsum). IQ2_XXS: a lane a part (KQ_IQ2R), the grid in shared memory; its
 * sums those of k_nm_q2_lin (the int32 sum of a part, the same order of the parts, the same tree):
 * the same floats, the part decoded once for all the tokens. */
/* the raw words of block bb of R rows from row (k_nm_t8d: NVFP4 4 words of codes and the 2 scales;
 * IQ2 the part and d; Q8_0 9 aligned words) */
template <int F, int R>
__device__ __forceinline__ void nm_t8d_fetch(const uint8_t *W, size_t rb, int row, int rows, int cols, int bb,
                                             uint32_t (&rw)[R][9])
{
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
        const uint8_t *wr = W + (size_t)min(row + rr, rows - 1) * rb;
        if (F == KQ_IQ2R) {
            const uint2 pt = __ldg((const uint2 *)(wr + 8 * (size_t)bb));
            rw[rr][0] = pt.x;
            rw[rr][1] = pt.y;
            rw[rr][2] = __ldg((const unsigned short *)(wr + cols / 4 + 2 * (size_t)(bb >> 3)));
        } else if (F == KQ_NV4) {
            const uint4 q = __ldg((const uint4 *)(wr + 16 * (size_t)bb));
            rw[rr][0] = q.x;
            rw[rr][1] = q.y;
            rw[rr][2] = q.z;
            rw[rr][3] = q.w;
            rw[rr][4] = __ldg((const unsigned short *)(wr + cols / 2 + 2 * (size_t)bb));
        } else {
            const size_t o = 34 * (size_t)bb;
#pragma unroll
            for (int k = 0; k < 9; ++k) {
                rw[rr][k] = __ldg((const uint32_t *)(wr + (o & ~(size_t)3)) + k);
            }
        }
    }
}
template <int F, int R>
__global__ void __launch_bounds__(256) k_nm_t8d(const gp_rec *r, const int64_t *e);
int nm_t8d_on(void);
template <int F, int R, bool X2, bool ONE>
__global__ void __launch_bounds__(256) k_nm_t8s(const gp_rec *r, const int64_t *e, int ct);

/* k_nm_t8s on a group of t <= 8 tokens (x2: two planes), else -1 (RECLANK_NM_T8S=0: k_nm_t8d): the tile
 * of the shared memory (48 KB a block less the IQ2 grid) and 2 blocks an SM */
template <int F>
static int nm_t8s_launch(int64_t rows, int64_t cols, int64_t t, bool x2, cudaStream_t s, const gp_rec *dr,
                         const int64_t *denv)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RECLANK_NM_T8S");
        on = v ? atoi(v) != 0 : 1;
    }
    if (!on || t < 1 || t > 8) {
        return -1;
    }
    const int nb = (int)(cols / 32), per = (int)t * (32 * (x2 ? 2 : 1) + 4);
    const int room = (48 * 1024 - (F == KQ_IQ2R ? 2048 : 16)) / per;
    const int ct = nb <= room ? nb : room / 32 * 32;
    if ((ct < 32 && nb > ct) || (x2 && nb > ct)) {
        /* (two planes in tiles: slower than k_nm_t8d, Mamba in_proj 350 -> 433 us) */
        return -1;
    }
    const size_t smem = (size_t)ct * per;
    const unsigned groups = (unsigned)((rows + 15) / 16), cap = (unsigned)(nv4_sms() * 8);
    const unsigned nbl = groups < cap ? groups : cap;
    if (x2) {
        if (nb <= ct) k_nm_t8s<F, 2, true, true><<<nbl, 256, smem, s>>>(dr, denv, ct);
        else k_nm_t8s<F, 2, true, false><<<nbl, 256, smem, s>>>(dr, denv, ct);
    } else {
        if (nb <= ct) k_nm_t8s<F, 2, false, true><<<nbl, 256, smem, s>>>(dr, denv, ct);
        else k_nm_t8s<F, 2, false, false><<<nbl, 256, smem, s>>>(dr, denv, ct);
    }
    return 0;
}
int nm_tc_on(void);
int nm_gc_on(void);
int nm_hg_on(void);
template <bool DOWN, bool X2>
__global__ void __launch_bounds__(256) k_nm_gtile_nv4(const gp_rec *r, const int64_t *e);

/* k_nm_gtile_nv4 in tiles of 64 rows x 64 pairs (8 warps of 32 x 16), the columns 64 a stage: the next
 * stage's codes, scales and x loaded into registers while the stage before runs on the tensor cores, one
 * barrier a stage (k_nm_gtile_nv4: 32 x 32, its x from global memory each 32 columns, two barriers: ~13
 * TOPS on a group of 4096). Each lane decodes its own fragments from the codes (nm_e2m1x4), the scales and
 * the sums in k_nm_gtile_nv4's order: the same bits. The expert's rows are read once for each 64 of its
 * pairs: for experts in the GPU's memory (the stage buffers and the slots; operand 22), not the mapped host
 * memory. rows and cols multiples of 64. */
#define GC_BM 64
#define GC_BN 64
/* the shared memory of a 64 x 64 tile (nm_nv4c_mma): the codes, scales and x of two stages, 128 g of each row,
 * the row of x of each pair (or -1) */
struct NmTileSm {
    uint32_t wc[2][GC_BM][9];
    uint32_t wsb[2][GC_BM];
    uint32_t xh[2][GC_BN][17];
    uint32_t xl[2][GC_BN][17];
    float2 xsc[2][GC_BN];
    float gg[GC_BM];
    int xr[GC_BN];
};

/* The sums of a 64 x 64 tile: the KQ_NV4 rows at wbase (rb bytes apart, cols columns) on the 64 rows of x
 * sm.xr names (their planes Qh, Ql and scales S; -1: none), sm.gg ready; into acc (zeroed here) of the lane:
 * [m tile][n tile][the mma's 4]. 256 threads; the codes and x of the next 64 columns loaded into registers
 * while the tensor cores take these, one barrier a stage. */
template <bool X2>
__device__ __forceinline__ void nm_nv4c_mma(NmTileSm &sm, const uint8_t *wbase, size_t rb, int cols, const int8_t *Qh,
                                            const int8_t *Ql, const float *S, float (&acc)[2][2][4])
{
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane >> 2, c4 = lane & 3;
    const int wm = 32 * (warp % 2), wn = 16 * (warp / 2);
    const int nk = cols / 64;
    uint4 rc = make_uint4(0, 0, 0, 0), rh = make_uint4(0, 0, 0, 0), rl = make_uint4(0, 0, 0, 0);
    uint32_t rs = 0;
    float2 rx = make_float2(0.f, 0.f);
    const int xpp = tid >> 2, xpart = tid & 3, xrr = sm.xr[xpp];
    const int spp = tid - 192, srr = spp >= 0 ? sm.xr[spp] : -1;
    auto load = [&](int k0) {
        if (tid < 128) {
            rc = *(const uint4 *)(wbase + (size_t)(tid >> 1) * rb + k0 / 2 + 16 * (tid & 1));
        } else if (tid < 192) {
            rs = *(const uint32_t *)(wbase + (size_t)(tid - 128) * rb + cols / 2 + k0 / 16);
        }
        if (xrr >= 0) {
            rh = *(const uint4 *)(Qh + (size_t)xrr * cols + k0 + 16 * xpart);
            if (X2) {
                rl = *(const uint4 *)(Ql + (size_t)xrr * cols + k0 + 16 * xpart);
            }
        }
        if (srr >= 0) {
            rx = *(const float2 *)(S + (size_t)srr * (cols / 32) + k0 / 32);
        }
    };
    auto store = [&](int b) {
        if (tid < 128) {
            uint32_t *d = &sm.wc[b][tid >> 1][4 * (tid & 1)];
            d[0] = rc.x; d[1] = rc.y; d[2] = rc.z; d[3] = rc.w;
        } else if (tid < 192) {
            sm.wsb[b][tid - 128] = rs;
        }
        uint32_t *dh = &sm.xh[b][xpp][4 * xpart];
        dh[0] = rh.x; dh[1] = rh.y; dh[2] = rh.z; dh[3] = rh.w;
        if (X2) {
            uint32_t *dl = &sm.xl[b][xpp][4 * xpart];
            dl[0] = rl.x; dl[1] = rl.y; dl[2] = rl.z; dl[3] = rl.w;
        }
        if (spp >= 0) {
            sm.xsc[b][spp] = rx;
        }
    };
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q)
                acc[mt][nt][q] = 0.f;
    load(0);
    store(0);
    __syncthreads();
    for (int kc = 0; kc < nk; ++kc) {
        const int b = kc & 1;
        if (kc + 1 < nk) {
            load(64 * (kc + 1));
        }
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            uint32_t a[2][2][2];        /* [mt][hf][row g / g + 8] */
            float wsc[2][2][2];         /* [mt][row g / g + 8][hf] */
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int h8 = 0; h8 < 2; ++h8) {
                    const int rr = wm + 16 * mt + g + 8 * h8;
                    const uint32_t w = sm.wc[b][rr][4 * s + c4];
                    a[mt][0][h8] = nm_e2m1x4(w);
                    a[mt][1][h8] = nm_e2m1x4(w >> 4);
                    const float2 f = nm_e4m3x2((sm.wsb[b][rr] >> (16 * s)) & 0xffffu);
                    wsc[mt][h8][0] = sm.gg[rr] * f.x;
                    wsc[mt][h8][1] = sm.gg[rr] * f.y;
                }
            }
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int pb = wn + 8 * nt + g, pj = wn + 8 * nt + 2 * c4;
                const float xs0 = s ? sm.xsc[b][pj].y : sm.xsc[b][pj].x;
                const float xs1 = s ? sm.xsc[b][pj + 1].y : sm.xsc[b][pj + 1].x;
                uint32_t bh[2], bl[2];
#pragma unroll
                for (int hf = 0; hf < 2; ++hf) {
                    bh[hf] = sm.xh[b][pb][8 * s + 4 * hf + c4];
                    bl[hf] = X2 ? sm.xl[b][pb][8 * s + 4 * hf + c4] : 0u;
                }
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int ch[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
#pragma unroll
                    for (int hf = 0; hf < 2; ++hf) {
                        mma16816s8(ch[hf], a[mt][hf][0], a[mt][hf][1], bh[hf]);
                        if (X2) {
                            int cl[4] = {0, 0, 0, 0};
                            mma16816s8(cl, a[mt][hf][0], a[mt][hf][1], bl[hf]);
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                ch[hf][q] = 256 * ch[hf][q] + cl[q];
                            }
                        }
                    }
                    acc[mt][nt][0] += ((float)ch[0][0] * wsc[mt][0][0] + (float)ch[1][0] * wsc[mt][0][1]) * xs0;
                    acc[mt][nt][1] += ((float)ch[0][1] * wsc[mt][0][0] + (float)ch[1][1] * wsc[mt][0][1]) * xs1;
                    acc[mt][nt][2] += ((float)ch[0][2] * wsc[mt][1][0] + (float)ch[1][2] * wsc[mt][1][1]) * xs0;
                    acc[mt][nt][3] += ((float)ch[0][3] * wsc[mt][1][0] + (float)ch[1][3] * wsc[mt][1][1]) * xs1;
                }
            }
        }
        if (kc + 1 < nk) {
            store(b ^ 1);
        }
        __syncthreads();
    }
}
template <bool DOWN, bool X2>
__global__ void __launch_bounds__(256) k_nm_gtile_nv4c(const gp_rec *r, const int64_t *e);
template <bool X2>
__global__ void __launch_bounds__(256) k_nm_gemm8_nv4c(const gp_rec *r, const int64_t *e);

/* ---------- KQ_NV4 in the tiles of the GPU (NV4T: the stage buffers of a prompt group) ----------
 * A matrix of R x C (both multiples of 64) as tiles of 64 x 64 (row tile major), each 2304 bytes: the codes
 * of its 4 groups of 16 rows, each lane's 16 bytes together (lane g, c4 of group m: the code words of rows
 * 16 m + g and + 8, bytes 16 s + 4 c4 of each 32-column step s of the tile: s0 r, s0 r + 8, s1 r, s1 r + 8),
 * then each group's 8 x 8 bytes of scales (rows g and g + 8: the 4 E4M3 scales of the tile's 64 columns
 * each); after the tiles each row's float g. A lane of k_nm_gtile_nv4t reads its fragments of a 64-column
 * stage in one 16-byte load (and 8 of scales): no weights in shared memory. k_nm_tile_pull writes it from
 * the rows of KQ_NV4 (the copies of a stage). */
#define NV4T_TILE 2304

__host__ __device__ __forceinline__ size_t nv4t_bytes(int rows, int cols)
{
    return (size_t)(rows / 64) * (cols / 64) * NV4T_TILE + (size_t)rows * 4;
}
__global__ void __launch_bounds__(256) k_nm_tile_pull(const int64_t *__restrict__ rg, int count, int cols0, int cols1);

/* k_nm_gtile_nv4c on NV4T experts (the stage buffers: operand 22 = 2): 8 warps as 4 groups of 16 rows x 2 of 32
 * pairs; each lane's codes and scales of the next 64 columns loaded into registers while the tensor cores take
 * these, x in shared memory by cp.async three stages deep (one barrier a stage). The fragments, scales and sums
 * of k_nm_gtile_nv4c in its order: the same bits. */
#define GT_ST 3
#define GT_XW 20            /* the words of a pair's row of x in shared memory: 16 and 4 of padding (80 bytes) */
template <bool DOWN, bool X2>
__global__ void __launch_bounds__(256) k_nm_gtile_nv4t(const gp_rec *r, const int64_t *e);

__host__ static size_t nm_gtile_nv4_smem(int cols)
{
    const size_t rb = kq_row_bytes(KQ_NV4, cols);
    return ((GM_BM * rb + 15) & ~(size_t)15) + (size_t)(GM_BM + 2 * GM_BN) * 9 * 4 + (2 * GM_BM + GM_BN) * 4;
}

/* ---------- the KQ_NV4 experts of a prompt group on dp4a (no tensor cores: Pascal; Super's prompts) ----------
 * k_nm_gtile_nv4's place without the tensor cores (or RECLANK_NM_NV4P=1: a check against it). A block for an expert and
 * NV4P_BM rows of its matrix (32 of up, 16 of down: Pascal's 48 KB a block hold 16 rows of 2688 columns), the raw rows
 * in shared memory once (from the GPU's slot or the mapped host memory: each expert crosses PCIe once for the group),
 * then for each 32 of its pairs and each 128 columns: the rows decoded to int8 (nm_e2m1x4: twice the E2M1 values) with
 * the scale of each 16 (128 g times its E4M3), the pairs' x (two planes: int16) into shared memory (the next 128
 * columns' loaded into registers during these), and a thread's rows x pairs (up 2 x 4, down 4 x 1): 4 dp4a a half of 16 columns,
 * row, pair and plane. The sums of each 32 columns as k_nm_gtile_nv4's ((half 0 times its scale + half 1 times its)
 * times x's), in its order: the same bits. up: relu^2, each pair's 32 rows quantized as k_nm_gtile_nv4's; down: times
 * the weight into de. Operand 23 (or none): a chunk of the experts and a window of its pairs (nm_window; the mapped
 * memory's chunks: each expert crosses PCIe once, the pairs' scratch a window's). */
#define NV4P_BN 32
#define NV4P_KS 128
#define NV4P_W (NV4P_KS / 4 + 4)        /* the words of a row of ws / x in shared memory (16-byte aligned, 4 of padding) */
template <bool DOWN, bool X2>
__global__ void __launch_bounds__(128) k_nm_gtile_nv4p(const gp_rec *r, const int64_t *e);
template <bool DOWN, bool X2, int NB>
__global__ void __launch_bounds__(128) k_nm_gtile_nv4pc(const gp_rec *r, const int64_t *e);

__host__ static size_t nm_gtile_nv4p_smem(int cols, bool down)
{
    return (size_t)(down ? 16 : 32) * kq_row_bytes(KQ_NV4, cols);
}
int nm_nv4p_on(void);

/* ---------- the IQ2_XXS experts of a prompt group in the GPU's memory (operand 22 = 1: Bolt's staged groups) ----------
 * The KQ_IQ2R rows of each expert read where they are (a hot expert's slot, a cold one's place in a stage buffer:
 * NemotronGPU._bstage_setup), no weights in shared memory: a block for 64 rows of an expert's matrix and each 32 of its
 * pairs, 4 warps of 16 rows x the 32 pairs (4 m16n8k32 a step of 32 columns and plane; the n tiles past the pairs
 * skipped). Each lane loads its two rows' parts of the next 64 columns into registers while the tensor cores take these,
 * and decodes the grid index c4 of each part (the k of the m16n8k32 in the order of the grid: a lane's 8 contiguous
 * values of a part, in a and in b alike: the same int32 sums; the signs from their bits, nm_q2_wl: a table's gathers
 * had the shared memory's banks the limit); x by cp.async three stages deep, one barrier a stage. The float sums as
 * k_nm_gtile_tc's, in the same order: bit-equal to it. Bolt's prompt of 4K on the RTX 3060 (4 groups of 1024, int8 x):
 * 0.98 s of tiles; k_nm_gtile_tc, which decodes its 32 rows again in shared memory for each 32 pairs (two barriers each
 * 32 columns, one m16n8k32 a warp), ~2.7 s on the same rows. */
#define Q2V_BM 64
#define Q2V_BN 32
#define Q2V_ST 3
#define Q2V_XW 24           /* the words of a pair's row of x in shared memory: 16 and 8 of padding (the lanes' 8-byte
                             * loads of 4 pairs a half-warp in other banks) */
template <bool DOWN, bool X2>
__global__ void __launch_bounds__(128) k_nm_gtile_q2v(const gp_rec *r, const int64_t *e);

/* (forward: the launcher of k_nm_gtile_q2p below) */
int nm_q2p_form(void);
int nm_q2v_on(void);

/* ---------- the IQ2_XXS experts of a prompt group in the GPU's memory on dp4a (operand 22 = 1 without the tensor cores:
 * Pascal) ----------
 * k_nm_gtile_q2v's place for a GPU of dp4a only. The KQ_IQ2R rows read where they are (a hot expert's slot, a cold one's
 * place in a stage buffer): a block for Q2P_BM rows of an expert's matrix and each Q2P_BN of its pairs, a thread for
 * Q2P_R rows (tid, tid + the threads, ...: a warp's loads of a part are 32 rows apart by rb, each 8 bytes, the rest of
 * their sector the next parts). For each part (32 columns) the thread decodes its rows' grid indices once into registers (nm_q2_wl: the
 * grid in shared memory, the signs from their bits), then 8 dp4a a row, pair and plane on the pairs' x in shared memory
 * (the same words for every lane: broadcasts); x and its scales by Q2P_KC columns, the next chunk's loaded into
 * registers during these (one barrier a chunk). The sums as k_nm_gtile's (the int32 of each part, then the row's and
 * the pair's scales), in its order: the same bits. up: relu^2 into the float act (k_nm_gqa after, as k_nm_gtile's);
 * down: times the weight into de. Q2P_R rows a thread, Q2P_BN pairs a pass (nm_q2p_form); each part's words of the
 * next part loaded during it. k_nm_gtile decodes its 32 rows again for every 32 pairs and 32 columns, a 2 x 2 patch
 * of dot products a thread between two barriers: Bolt's prompt of 4K on the GTX 1070, the tiles 14.8 -> ~4 s. */
#define Q2P_KC 256
#define Q2P_BM 256                  /* the rows of a block: rows and columns multiples of it (and of Q2P_KC) */
template <bool DOWN, bool X2, int Q2P_R, int Q2P_BN>
__global__ void __launch_bounds__(Q2P_BM / Q2P_R) k_nm_gtile_q2p(const gp_rec *r, const int64_t *e);
__global__ void k_nm_dprep(const gp_rec *r, const int64_t *e);

#define NM_DWIN 2064                /* the most keys of a query (window + block: DFlash 2, 2048 + 8) */
__global__ void __launch_bounds__(128) k_nm_dattn(const gp_rec *r, const int64_t *e);
template <int REP, int HD>
__global__ void __launch_bounds__(256) k_nm_dattn_g(const gp_rec *r, const int64_t *e);
__global__ void k_nm_dconv(const gp_rec *r, const int64_t *e);
int nm_q2p_form(void);

/* the up tiles, k_nm_gqa, the down tiles of k_nm_gtile_q2p on the experts of a chunk (nx from the record's x0) */
template <bool X2, int R, int BN>
static void nm_q2p_go(int64_t L, int64_t inner, int64_t tkI, int nx, cudaStream_t s, const gp_rec *dr, const int64_t *denv)
{
    dim3 pu((unsigned)(inner / Q2P_BM), (unsigned)nx), pd((unsigned)(L / Q2P_BM), (unsigned)nx);
    k_nm_gtile_q2p<false, X2, R, BN><<<pu, Q2P_BM / R, 0, s>>>(dr, denv);
    k_nm_gqa<<<(unsigned)((tkI / 32 + 127) / 128), 128, 0, s>>>(dr, denv);
    k_nm_gtile_q2p<true, X2, R, BN><<<pd, Q2P_BM / R, 0, s>>>(dr, denv);
}
void nm_q2p_launch(bool x2, int64_t L, int64_t inner, int64_t tkI, int nx, cudaStream_t s, const gp_rec *dr,
                          const int64_t *denv);

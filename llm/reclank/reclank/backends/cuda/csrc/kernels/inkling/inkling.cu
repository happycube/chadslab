#include "rc_all.cuh"
/* the parts of GP_INK_ATTN split along the keys (k_ink_attn with gridDim.z > 1; the programs run on one
 * stream, so one scratch) */
static __device__ float g_ink_part[INK_AT_TMAX * 32 * INK_AT_NS * INK_AT_PART];

/* The sum over the block of a value of each thread (blockDim a multiple of 32, at most 1024); every
 * thread gets it. */
__device__ __forceinline__ float ink_bsum(float v, float *ws)
{
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(RC_FULL_MASK, v, o);
    }
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32, nw = blockDim.x / 32;
    __syncthreads();
    if (lane == 0) {
        ws[w] = v;
    }
    __syncthreads();
    float s = 0.f;
    for (int i = 0; i < nw; ++i) {
        s += ws[i];
    }
    return s;
}

/* row j of GP_INK_ATTN_RES (a block of INK_AR_T threads: k_ink_attn_res, k_ink_chain) */
__device__ __forceinline__ void ink_attn_res_row(const gp_rec *r, const int64_t *e, const int j)
{
    const int nb = DI(2), nq = DI(5), t = DI(6), H = DI(7);
    const int64_t bstride = di(r, e, 8), ostride = di(r, e, 9);
    const float eps = df(r, e, 10);
    const float *qv = DP(const float, 0), *blocks = DP(const float, 1), *partial = DP(const float, 3);
    float *out = DP(float, 4);
    const int ns = nb + 1;
    const float *row[INK_AR_MAXS];
    for (int s = 0; s < ns; ++s) {
        row[s] = s < nb ? blocks + (size_t)s * bstride + (size_t)j * H : partial + (size_t)j * H;
    }
    /* the sums of squares of each state, and each query's dot with it */
    float acc[INK_AR_MAXS * (INK_AR_MAXQ + 1)];
    #pragma unroll
    for (int i = 0; i < INK_AR_MAXS * (INK_AR_MAXQ + 1); ++i) {
        acc[i] = 0.f;
    }
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        float qc[INK_AR_MAXQ];
        #pragma unroll
        for (int q = 0; q < INK_AR_MAXQ; ++q) {
            qc[q] = q < nq ? qv[(size_t)q * H + c] : 0.f;
        }
        #pragma unroll
        for (int s = 0; s < INK_AR_MAXS; ++s) {
            if (s < ns) {
                const float x = row[s][c];
                acc[s * (INK_AR_MAXQ + 1)] += x * x;
                #pragma unroll
                for (int q = 0; q < INK_AR_MAXQ; ++q) {
                    acc[s * (INK_AR_MAXQ + 1) + 1 + q] += qc[q] * x;
                }
            }
        }
    }
    /* all the sums in one pass: each warp's, then the warps' (thread i the sum i) */
    constexpr int NV = INK_AR_MAXS * (INK_AR_MAXQ + 1);
    __shared__ float wsum[INK_AR_T / 32][NV];
    __shared__ float tot[NV];
    const int wi = threadIdx.x / 32, lane = threadIdx.x % 32;
    #pragma unroll
    for (int i = 0; i < NV; ++i) {
        float v = acc[i];
        for (int o = 16; o > 0; o >>= 1) {
            v += __shfl_xor_sync(RC_FULL_MASK, v, o);
        }
        if (lane == 0) {
            wsum[wi][i] = v;
        }
    }
    __syncthreads();
    if (threadIdx.x < NV) {
        float v = 0.f;
        for (int w = 0; w < (int)(blockDim.x / 32); ++w) {
            v += wsum[w][threadIdx.x];
        }
        tot[threadIdx.x] = v;
    }
    __syncthreads();
    /* the coefficient of state s for query q: softmax_s(rs_s dot / sqrt(H)) rs_s */
    __shared__ float coef[INK_AR_MAXQ][INK_AR_MAXS];
    if (threadIdx.x < nq) {
        const int q = threadIdx.x;
        float rs[INK_AR_MAXS], sc[INK_AR_MAXS], mx = -INFINITY;
        for (int s = 0; s < ns; ++s) {
            rs[s] = rsqrtf(tot[s * (INK_AR_MAXQ + 1)] / (float)H + eps);
            sc[s] = rs[s] * tot[s * (INK_AR_MAXQ + 1) + 1 + q] / sqrtf((float)H);
            mx = fmaxf(mx, sc[s]);
        }
        float sum = 0.f;
        for (int s = 0; s < ns; ++s) {
            sc[s] = expf(sc[s] - mx);
            sum += sc[s];
        }
        for (int s = 0; s < ns; ++s) {
            coef[q][s] = sc[s] / sum * rs[s];
        }
    }
    __syncthreads();
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        float x[INK_AR_MAXS];
        #pragma unroll
        for (int s = 0; s < INK_AR_MAXS; ++s) {
            x[s] = s < ns ? row[s][c] : 0.f;
        }
        for (int q = 0; q < nq; ++q) {
            float v = 0.f;
            #pragma unroll
            for (int s = 0; s < INK_AR_MAXS; ++s) {
                if (s < ns) {
                    v += coef[q][s] * x[s];
                }
            }
            out[(size_t)q * ostride + (size_t)j * H + c] = v;
        }
    }
    (void)t;
}

__global__ void INK_AR_BOUNDS k_ink_attn_res(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    ink_attn_res_row(r, e, blockIdx.x);
}

/* GP_INK_ATTN_RES of a prompt's group, a warp a row (4 a block of 128): each lane's channels (lane + 32 i) of the
 * states' sums of squares and the queries' dots, one reduction of the warp (every lane the totals), each lane the
 * coefficients, then the outputs. k_ink_attn_res's block of INK_AR_T threads a row (2 or 3 channels a thread) was
 * bound by its 30 reductions in 32 warps and its syncs: 3.1 ms a group of 1024 rows on the P6000. Not its order of
 * sums. */
__global__ void __launch_bounds__(128) k_ink_attn_res_w(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    constexpr int NQ1 = INK_AR_MAXQ + 1, NV = INK_AR_MAXS * NQ1;
    const int nb = DI(2), nq = DI(5), t = DI(6), H = DI(7);
    const int64_t bstride = di(r, e, 8), ostride = di(r, e, 9);
    const float eps = df(r, e, 10);
    const int j = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (j >= t) {
        return;
    }
    const float *qv = DP(const float, 0), *blocks = DP(const float, 1), *partial = DP(const float, 3);
    float *out = DP(float, 4);
    const int ns = nb + 1;
    const float *row[INK_AR_MAXS];
    #pragma unroll
    for (int s = 0; s < INK_AR_MAXS; ++s) {
        row[s] = s < nb ? blocks + (size_t)s * bstride + (size_t)j * H : partial + (size_t)j * H;
    }
    float acc[NV];
    #pragma unroll
    for (int i = 0; i < NV; ++i) {
        acc[i] = 0.f;
    }
    for (int c = lane; c < H; c += 32) {
        float qc[INK_AR_MAXQ];
        #pragma unroll
        for (int q = 0; q < INK_AR_MAXQ; ++q) {
            qc[q] = q < nq ? qv[(size_t)q * H + c] : 0.f;
        }
        #pragma unroll
        for (int s = 0; s < INK_AR_MAXS; ++s) {
            if (s < ns) {
                const float x = row[s][c];
                acc[s * NQ1] = fmaf(x, x, acc[s * NQ1]);
                #pragma unroll
                for (int q = 0; q < INK_AR_MAXQ; ++q) {
                    acc[s * NQ1 + 1 + q] = fmaf(qc[q], x, acc[s * NQ1 + 1 + q]);
                }
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < NV; ++i) {
        if (i / NQ1 < ns && (i % NQ1 == 0 || i % NQ1 - 1 < nq)) {
            for (int o = 16; o > 0; o >>= 1) {
                acc[i] += __shfl_xor_sync(RC_FULL_MASK, acc[i], o);
            }
        }
    }
    /* the coefficient of state s for query q: softmax_s(rs_s dot / sqrt(H)) rs_s */
    float coef[INK_AR_MAXQ][INK_AR_MAXS];
    const float sh = sqrtf((float)H);
    #pragma unroll
    for (int q = 0; q < INK_AR_MAXQ; ++q) {
        float rs[INK_AR_MAXS], sc[INK_AR_MAXS], mx = -INFINITY, sum = 0.f;
        #pragma unroll
        for (int s = 0; s < INK_AR_MAXS; ++s) {
            rs[s] = s < ns ? rsqrtf(acc[s * NQ1] / (float)H + eps) : 0.f;
            sc[s] = s < ns ? rs[s] * acc[s * NQ1 + 1 + q] / sh : -INFINITY;
            mx = fmaxf(mx, sc[s]);
        }
        #pragma unroll
        for (int s = 0; s < INK_AR_MAXS; ++s) {
            sc[s] = s < ns ? expf(sc[s] - mx) : 0.f;
            sum += sc[s];
        }
        #pragma unroll
        for (int s = 0; s < INK_AR_MAXS; ++s) {
            coef[q][s] = sc[s] / sum * rs[s];
        }
    }
    for (int c = lane; c < H; c += 32) {
        float x[INK_AR_MAXS];
        #pragma unroll
        for (int s = 0; s < INK_AR_MAXS; ++s) {
            x[s] = s < ns ? row[s][c] : 0.f;
        }
        #pragma unroll
        for (int q = 0; q < INK_AR_MAXQ; ++q) {
            if (q < nq) {
                float v = 0.f;
                #pragma unroll
                for (int s = 0; s < INK_AR_MAXS; ++s) {
                    v = fmaf(coef[q][s], x[s], v);
                }
                out[(size_t)q * ostride + (size_t)j * H + c] = v;
            }
        }
    }
}

/* GP_INK_ATTN_RES of many queries (a pass's messages: 48) on a few rows: a block a (query, row) */
__global__ void __launch_bounds__(256) k_ink_attn_res_q(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    const int q = blockIdx.x, j = blockIdx.y, nb = DI(2), H = DI(7);
    const int64_t bstride = di(r, e, 8), ostride = di(r, e, 9);
    const float eps = df(r, e, 10);
    const float *qv = DP(const float, 0) + (size_t)q * H, *blocks = DP(const float, 1);
    const float *partial = DP(const float, 3);
    float *out = DP(float, 4) + (size_t)q * ostride + (size_t)j * H;
    const int ns = nb + 1;
    constexpr int S = INK_AR_MAXS;
    float sq[S], dq[S];
    #pragma unroll
    for (int s_ = 0; s_ < S; ++s_) {
        sq[s_] = 0.f;
        dq[s_] = 0.f;
    }
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        const float qc = qv[c];
        #pragma unroll
        for (int s_ = 0; s_ < S; ++s_) {
            if (s_ < ns) {
                const float x = s_ < nb ? blocks[(size_t)s_ * bstride + (size_t)j * H + c] : partial[(size_t)j * H + c];
                sq[s_] += x * x;
                dq[s_] += qc * x;
            }
        }
    }
    __shared__ float ws[8][2 * S];
    __shared__ float cf[S];
    const int wi = threadIdx.x / 32, lane = threadIdx.x % 32;
    #pragma unroll
    for (int i = 0; i < 2 * S; ++i) {
        float v = i < S ? sq[i] : dq[i - S];
        for (int o = 16; o > 0; o >>= 1) {
            v += __shfl_xor_sync(RC_FULL_MASK, v, o);
        }
        if (lane == 0) {
            ws[wi][i] = v;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float rs[S], sc[S], mx = -INFINITY;
        for (int s_ = 0; s_ < ns; ++s_) {
            float a = 0.f, d = 0.f;
            for (int w = 0; w < (int)(blockDim.x / 32); ++w) {
                a += ws[w][s_];
                d += ws[w][S + s_];
            }
            rs[s_] = rsqrtf(a / (float)H + eps);
            sc[s_] = rs[s_] * d / sqrtf((float)H);
            mx = fmaxf(mx, sc[s_]);
        }
        float sum = 0.f;
        for (int s_ = 0; s_ < ns; ++s_) {
            sc[s_] = expf(sc[s_] - mx);
            sum += sc[s_];
        }
        for (int s_ = 0; s_ < ns; ++s_) {
            cf[s_] = sc[s_] / sum * rs[s_];
        }
    }
    __syncthreads();
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        float v = 0.f;
        #pragma unroll
        for (int s_ = 0; s_ < S; ++s_) {
            if (s_ < ns) {
                v += cf[s_] * (s_ < nb ? blocks[(size_t)s_ * bstride + (size_t)j * H + c] : partial[(size_t)j * H + c]);
            }
        }
        out[c] = v;
    }
}

__device__ __forceinline__ void ink_rmscat_row(const gp_rec *r, const int64_t *e, const int j)
{
    const int H = DI(4);
    const float eps = df(r, e, 5);
    const float *h = DP(const float, 0) + (size_t)j * H, *m = DP(const float, 1) + (size_t)j * H;
    float *out = DP(float, 2) + (size_t)j * 2 * H;
    float sh = 0.f, sm = 0.f;
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        sh += h[c] * h[c];
        sm += m[c] * m[c];
    }
    __shared__ float ws[INK_AR_T / 32];
    sh = ink_bsum(sh, ws);
    sm = ink_bsum(sm, ws);
    const float rh = rsqrtf(sh / (float)H + eps), rm = rsqrtf(sm / (float)H + eps);
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        out[c] = h[c] * rh;
        out[H + c] = m[c] * rm;
    }
}

__global__ void __launch_bounds__(INK_AR_T) k_ink_rmscat(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    ink_rmscat_row(r, e, blockIdx.x);
}

__global__ void k_ink_gate_mix(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= di(r, e, 5)) {
        return;
    }
    const float h = DP(const float, 0)[i], m = DP(const float, 1)[i];
    const float f = tanhf(DP(const float, 2)[i]), g = tanhf(DP(const float, 3)[i]);
    DP(float, 4)[i] = (1.f - f) * h + g * m;
}

/* x (n values in a warp: lane l has v[0 .. per)) times its scale, L2-clipped, times tau */
__device__ __forceinline__ void ink_clip_warp(float *v, int per, float thr, float tau)
{
    float s = 0.f;
    for (int u = 0; u < per; ++u) {
        s += v[u] * v[u];
    }
    for (int o = 16; o > 0; o >>= 1) {
        s += __shfl_xor_sync(RC_FULL_MASK, s, o);
    }
    const float f = fminf(thr / (sqrtf(s) + 1e-6f), 1.f) * tau;
    for (int u = 0; u < per; ++u) {
        v[u] *= f;
    }
}

__device__ __forceinline__ void ink_qr_row(const gp_rec *r, const int64_t *e, const int j)
{
    const int nh = DI(6), hd = DI(7), dr = DI(8), logs = DI(11);
    const float qclip = df(r, e, 9), rclip = df(r, e, 10), alpha = df(r, e, 12), floor_ = df(r, e, 13);
    const int64_t p = di(r, e, 4) + j;
    const float tau = logs ? 1.f + alpha * logf(fmaxf((float)(p + 1) / floor_, 1.f)) : 1.f;
    float *q = DP(float, 0) + (size_t)j * nh * hd, *rr = DP(float, 1) + (size_t)j * nh * dr;
    const float *qs = DP(const float, 2), *rs = DP(const float, 3);
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32, nw = blockDim.x / 32;
    for (int h = w; h < nh; h += nw) {
        float v[4];
        const int per = hd / 32;
        for (int u = 0; u < per; ++u) {
            const int c = h * hd + lane * per + u;
            v[u] = q[c] * qs[c];
        }
        ink_clip_warp(v, per, qclip, tau);
        for (int u = 0; u < per; ++u) {
            q[h * hd + lane * per + u] = v[u];
        }
        float x = 0.f;
        if (lane < dr) {
            x = rr[h * dr + lane] * rs[h * dr + lane];
        }
        ink_clip_warp(&x, 1, rclip, tau);
        if (lane < dr) {
            rr[h * dr + lane] = x;
        }
    }
}

__global__ void __launch_bounds__(256) k_ink_qr(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    ink_qr_row(r, e, blockIdx.x);
}

/* Input row q (-K + 1 <= q < t) of a conv: the state's rows before the run, then x */
__device__ __forceinline__ float ink_conv_in(const float *x, const float *state, int q, int c, int C)
{
    return q >= 0 ? x[(size_t)q * C + c] : state[(size_t)(INK_CONV_K - 1 + q) * C + c];
}

/* a run of one row (one block): the new state in the same kernel. Each thread reads and writes only its own
 * channels (the same c of k_ink_conv's loops), so no other thread's read can see it. */
__device__ __forceinline__ void ink_conv_state1(const float *x, float *state, int C)
{
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float a = state[(size_t)1 * C + c], b = state[(size_t)2 * C + c];
        state[c] = a;
        state[(size_t)C + c] = b;
        state[(size_t)2 * C + c] = x[c];
    }
}

/* row j of GP_INK_CONV (a block of 256); one: the run is this one row (its state made here) */
__device__ __forceinline__ void ink_conv_row(const gp_rec *r, const int64_t *e, const int j, const bool one)
{
    const int C = DI(7), heads = DI(8), hd = DI(9), mode = DI(10), norm = DI(11);
    const float thr = df(r, e, 12), eps = df(r, e, 13);
    const int to_cache = DI(14);
    const float *x = DP(const float, 0), *w = DP(const float, 2), *state = DP(const float, 3);
    const float *dyn = r->tag[1] == GP_T_NONE ? NULL : DP(const float, 1);
    float *out = DP(float, 4);
    const int K = INK_CONV_K;
    __shared__ float ys[INK_CONV_MAXC];
    __shared__ float fac[64];
    __shared__ float ws[8];
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float acc = 0.f;
        if (mode == 0) {
            for (int jj = 0; jj < K; ++jj) {
                acc += w[(size_t)c * K + jj] * ink_conv_in(x, state, j - (K - 1) + jj, c, C);
            }
            acc = (acc + x[(size_t)j * C + c]) * rsqrtf((float)(K + 1));
        } else {
            const float *dj = dyn + (size_t)j * heads * K + (size_t)(c / hd) * K;
            for (int lag = 0; lag < K; ++lag) {
                acc += ink_conv_in(x, state, j - lag, c, C) * (w[(size_t)lag * C + c] + dj[lag]);
            }
            acc = (acc + x[(size_t)j * C + c]) * rsqrtf((float)(2 * K + 1));
        }
        ys[c] = acc;
    }
    __syncthreads();
    if (norm != 0) {
        const int wi = threadIdx.x / 32, lane = threadIdx.x % 32, nw = blockDim.x / 32;
        for (int h = wi; h < heads; h += nw) {
            float s = 0.f;
            for (int c = lane; c < hd; c += 32) {
                const float v = ys[h * hd + c];
                s += v * v;
            }
            for (int o = 16; o > 0; o >>= 1) {
                s += __shfl_xor_sync(RC_FULL_MASK, s, o);
            }
            if (lane == 0) {
                fac[h] = norm == 1 ? fminf(thr / (sqrtf(s) + 1e-6f), 1.f) : rsqrtf(s / (float)hd + eps);
            }
        }
        __syncthreads();
    }
    if (to_cache) {
        /* a row of the visit's float16 cache: pos + j, or its place in a ring of ring rows (operand 16) */
        const int64_t ring = r->tag[16] == GP_T_NONE ? 0 : di(r, e, 16);
        int64_t row = di(r, e, 5) + j;
        if (ring > 0) {
            row %= ring;
        }
        __half *o = (__half *)out + (size_t)row * C;
        for (int c = threadIdx.x; c < C; c += blockDim.x) {
            o[c] = __float2half_rn(norm != 0 ? ys[c] * fac[c / hd] : ys[c]);
        }
        if (one && !(r->tag[17] != GP_T_NONE && di(r, e, 17) != 0)) {
            ink_conv_state1(x, DP(float, 3), C);
        }
        return;
    }
    float *o = out + (size_t)j * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        o[c] = norm != 0 ? ys[c] * fac[c / hd] : ys[c];
    }
    if (one && !(r->tag[17] != GP_T_NONE && di(r, e, 17) != 0)) {
        ink_conv_state1(x, DP(float, 3), C);
    }
    (void)ws;
}

__global__ void __launch_bounds__(256) k_ink_conv(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    ink_conv_row(r, e, blockIdx.x, gridDim.x == 1);
}

/* the state after the run: the last K - 1 inputs (of the nreal rows; operand 15) */
__global__ void k_ink_conv_state(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    const int c = blockIdx.x * blockDim.x + threadIdx.x, C = DI(7);
    if (c >= C) {
        return;
    }
    int t = DI(6);
    if (r->tag[15] != GP_T_NONE) {
        const int n = (int)di(r, e, 15);
        if (n > 0 && n < t) {
            t = n;
        }
    }
    const float *x = DP(const float, 0);
    float *state = DP(float, 3);
    float v[INK_CONV_K - 1];
    for (int s = 0; s < INK_CONV_K - 1; ++s) {
        v[s] = ink_conv_in(x, state, t - (INK_CONV_K - 1) + s, c, C);
    }
    for (int s = 0; s < INK_CONV_K - 1; ++s) {
        state[(size_t)s * C + c] = v[s];
    }
}

__global__ void __launch_bounds__(32 * INK_AT_W) k_ink_attn(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    const int h = blockIdx.x, j = blockIdx.y;
    const int nh = DI(9), nkv = DI(10), hd = DI(11), dr = DI(12), ext = DI(13), win = DI(14);
    const float scale = df(r, e, 15);
    const int64_t pos0 = di(r, e, 6), qp = pos0 + j;
    const int bidir = r->tag[17] != GP_T_NONE && di(r, e, 17) != 0, anchor = r->tag[18] != GP_T_NONE && di(r, e, 18) != 0;
    /* the last key (p) and the first (lo) of the query */
    const int64_t p = bidir ? pos0 + DI(8) - 1 : qp;
    const int64_t w0 = anchor ? pos0 : qp;
    const int64_t lo = win > 0 ? (w0 - win + 1 > 0 ? w0 - win + 1 : 0) : 0;
    const int g = h / (nh / nkv);
    const float *q = DP(const float, 0) + (size_t)j * nh * hd + (size_t)h * hd;
    const float *rs = DP(const float, 1) + (size_t)j * nh * dr + (size_t)h * dr;
    const __half *K = DP(const __half, 2), *V = DP(const __half, 3);
    const float *proj = DP(const float, 4);
    const int64_t ring = r->tag[16] == GP_T_NONE ? 0 : di(r, e, 16);
    const float sink = DP(const float, 5)[(size_t)j * nh + h];
    float *out = DP(float, 7) + (size_t)j * nh * hd + (size_t)h * hd;
    __shared__ float rel[INK_AT_EXT];
    __shared__ float wm[INK_AT_W], wl[INK_AT_W];
    __shared__ float wacc[INK_AT_W][128];
    /* the keys of this block: all, or range z of gridDim.z (k_ink_attn_join adds the parts and the sink) */
    const int64_t nk = p - lo + 1, ns = gridDim.z, z = blockIdx.z;
    const int64_t k0 = lo + nk * z / ns, k1 = lo + nk * (z + 1) / ns;
    /* the relative bias of the distances of its keys only (d = p - k, k0 <= k < k1, d < ext) */
    {
        const int64_t dlo = p - (k1 - 1), dhi = p - k0;
        const int d0 = dlo < 0 ? 0 : (int)dlo, d1 = dhi >= ext ? ext - 1 : (int)dhi;
        for (int d = d0 + (int)threadIdx.x; d <= d1; d += blockDim.x) {
            float v = 0.f;
            for (int i = 0; i < dr; ++i) {
                v += rs[i] * proj[(size_t)i * ext + d];
            }
            rel[d] = v;
        }
    }
    __syncthreads();
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
    const size_t kst = (size_t)nkv * hd;
    float qv[4], acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int u = 0; u < 4; ++u) {
        qv[u] = q[lane * 4 + u];
    }
    float m = -INFINITY, l = 0.f;
    for (int64_t k = k0 + w; k < k1; k += INK_AT_W) {
        const size_t kr = (size_t)(ring > 0 ? k % ring : k) * kst + (size_t)g * hd + lane * 4;
        const float2 k01 = __half22float2(*(const __half2 *)(K + kr)), k23 = __half22float2(*(const __half2 *)(K + kr + 2));
        float s = qv[0] * k01.x + qv[1] * k01.y + qv[2] * k23.x + qv[3] * k23.y;
        for (int o = 16; o > 0; o >>= 1) {
            s += __shfl_xor_sync(RC_FULL_MASK, s, o);
        }
        const int64_t d = p - k;
        s = s * scale + (d < ext ? rel[d] : 0.f);
        const float mn = fmaxf(m, s), corr = expf(m - mn), pe = expf(s - mn);
        const float2 v01 = __half22float2(*(const __half2 *)(V + kr)), v23 = __half22float2(*(const __half2 *)(V + kr + 2));
        l = l * corr + pe;
        acc[0] = acc[0] * corr + pe * v01.x;
        acc[1] = acc[1] * corr + pe * v01.y;
        acc[2] = acc[2] * corr + pe * v23.x;
        acc[3] = acc[3] * corr + pe * v23.y;
        m = mn;
    }
    if (lane == 0) {
        wm[w] = m;
        wl[w] = l;
    }
    for (int u = 0; u < 4; ++u) {
        wacc[w][lane * 4 + u] = acc[u];
    }
    __syncthreads();
    if (ns > 1) {
        /* this range's part (no sink): the max, the sum, the 128 values, in g_ink_part */
        float *pp = g_ink_part + (((size_t)j * nh + h) * INK_AT_NS + z) * INK_AT_PART;
        if (threadIdx.x < hd) {
            float M = -INFINITY;
            for (int i = 0; i < INK_AT_W; ++i) {
                M = fmaxf(M, wm[i]);
            }
            float L = 0.f, o = 0.f;
            if (M != -INFINITY) {
                for (int i = 0; i < INK_AT_W; ++i) {
                    if (wm[i] != -INFINITY) {
                        const float f = expf(wm[i] - M);
                        L += wl[i] * f;
                        o += wacc[i][threadIdx.x] * f;
                    }
                }
            }
            pp[2 + threadIdx.x] = o;
            if (threadIdx.x == 0) {
                pp[0] = M;
                pp[1] = L;
            }
        }
        return;
    }
    if (threadIdx.x < hd) {
        float M = sink;
        for (int i = 0; i < INK_AT_W; ++i) {
            M = fmaxf(M, wm[i]);
        }
        float L = expf(sink - M), o = 0.f;
        for (int i = 0; i < INK_AT_W; ++i) {
            if (wm[i] != -INFINITY) {
                const float f = expf(wm[i] - M);
                L += wl[i] * f;
                o += wacc[i][threadIdx.x] * f;
            }
        }
        out[threadIdx.x] = o / L;
    }
}

/* k_ink_attn_g's counts of the ranges done of each (query, key head) (atomicInc: back to 0 by the last) */
static __device__ unsigned int g_ink_at_cnt[INK_AT_TMAX][64];

/* GP_INK_ATTN of a small group (t <= INK_AT_TMAX) with G query heads a key head: a block a (key head, query, range
 * of the keys), the G heads' scores of each key from one load of its K and V row; each warp KB keys at once (their
 * G KB dot products' sums interleaved, one online-softmax update for the KB; the first keys' loads before the
 * relative bias); the bias of the range's distances for the G heads. Its part to g_ink_part; the last range of
 * the (query, key head) joins the parts with the sink (k_ink_attn_join's) for the G heads, and with rg (the
 * GP_SIGMUL of the out after the record, or null) times sigmoid(gate). Not k_ink_attn's order of sums. */
template <int G, bool RPOW2>
__global__ void __launch_bounds__(32 * INK_AT_W, 2) k_ink_attn_g(const gp_rec *r, const int64_t *e, const gp_rec *rg)
{
    PDL_START();
    constexpr int KB = 4;
    const int g = blockIdx.x, j = blockIdx.y;
    const int nh = DI(9), nkv = DI(10), hd = DI(11), dr = DI(12), ext = DI(13), win = DI(14);
    const float scale = df(r, e, 15);
    const int64_t pos0 = di(r, e, 6), qp = pos0 + j;
    const int bidir = r->tag[17] != GP_T_NONE && di(r, e, 17) != 0, anchor = r->tag[18] != GP_T_NONE && di(r, e, 18) != 0;
    const int64_t p = bidir ? pos0 + DI(8) - 1 : qp;
    const int64_t w0 = anchor ? pos0 : qp;
    const int64_t lo = win > 0 ? (w0 - win + 1 > 0 ? w0 - win + 1 : 0) : 0;
    const float *qb = DP(const float, 0) + (size_t)j * nh * hd + (size_t)g * G * hd;
    const float *rsb = DP(const float, 1) + (size_t)j * nh * dr + (size_t)g * G * dr;
    const __half *K = DP(const __half, 2), *V = DP(const __half, 3);
    const float *proj = DP(const float, 4);
    const int64_t ring = r->tag[16] == GP_T_NONE ? 0 : di(r, e, 16);
    const int64_t rmask = ring - 1;
    const float *gate = rg != NULL ? (const float *)(intptr_t)di(rg, e, 1) : NULL;
    float *out = DP(float, 7);
    __shared__ float rel[G][INK_AT_EXT];
    __shared__ float wm[G][INK_AT_W], wl[G][INK_AT_W];
    __shared__ float wacc[G][INK_AT_W][128];
    __shared__ unsigned int last;
    const int64_t nk = p - lo + 1, ns = gridDim.z, z = blockIdx.z;
    const int64_t k0 = lo + nk * z / ns, k1 = lo + nk * (z + 1) / ns;
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
    const size_t kst = (size_t)nkv * hd;
    float kv[KB][4], vv[KB][4];
    /* the keys kb .. kb + KB - 1 (the last valid one again past k1) into kv, vv */
    auto load = [&](int64_t kb) {
        #pragma unroll
        for (int i = 0; i < KB; ++i) {
            const int64_t k = kb + i < k1 ? kb + i : kb;
            const int64_t row = ring > 0 ? (RPOW2 ? (k & rmask) : (k % ring)) : k;
            const size_t kr = (size_t)row * kst + (size_t)g * hd + lane * 4;
            const uint2 k2 = kq_ldcg((const uint2 *)(K + kr));
            const uint2 v2 = kq_ldcg((const uint2 *)(V + kr));
            const float2 k01 = __half22float2(*(const __half2 *)&k2.x), k23 = __half22float2(*(const __half2 *)&k2.y);
            const float2 v01 = __half22float2(*(const __half2 *)&v2.x), v23 = __half22float2(*(const __half2 *)&v2.y);
            kv[i][0] = k01.x, kv[i][1] = k01.y, kv[i][2] = k23.x, kv[i][3] = k23.y;
            vv[i][0] = v01.x, vv[i][1] = v01.y, vv[i][2] = v23.x, vv[i][3] = v23.y;
        }
    };
    int64_t kb = k0 + (int64_t)w * KB;
    if (kb < k1) {
        load(kb);
    }
    {
        const int64_t dlo = p - (k1 - 1), dhi = p - k0;
        const int d0 = dlo < 0 ? 0 : (int)dlo;
        const int d1 = dhi >= ext ? ext - 1 : (int)dhi;
        const int nd = d1 >= d0 ? d1 - d0 + 1 : 0;
        for (int idx = threadIdx.x; idx < G * nd; idx += blockDim.x) {
            const int hh = idx / nd, d = d0 + idx % nd;
            const float *rs = rsb + (size_t)hh * dr;
            float v = 0.f;
            #pragma unroll 16
            for (int i = 0; i < dr; ++i) {
                v += kq_ldca(rs + i) * kq_ldca(proj + (size_t)i * ext + d);
            }
            rel[hh][d] = v;
        }
    }
    float qv[G][4], acc[G][4], m[G], l[G];
    #pragma unroll
    for (int hh = 0; hh < G; ++hh) {
        const float4 q4 = kq_ldx4((const float4 *)(qb + (size_t)hh * hd + lane * 4));
        qv[hh][0] = q4.x, qv[hh][1] = q4.y, qv[hh][2] = q4.z, qv[hh][3] = q4.w;
        acc[hh][0] = acc[hh][1] = acc[hh][2] = acc[hh][3] = 0.f;
        m[hh] = -INFINITY;
        l[hh] = 0.f;
    }
    __syncthreads();
    for (; kb < k1; kb += (int64_t)INK_AT_W * KB) {
        if (kb != k0 + (int64_t)w * KB) {
            load(kb);
        }
        float sc[G][KB];
        #pragma unroll
        for (int hh = 0; hh < G; ++hh) {
            #pragma unroll
            for (int i = 0; i < KB; ++i) {
                sc[hh][i] = qv[hh][0] * kv[i][0] + qv[hh][1] * kv[i][1] + qv[hh][2] * kv[i][2] + qv[hh][3] * kv[i][3];
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            #pragma unroll
            for (int hh = 0; hh < G; ++hh) {
                #pragma unroll
                for (int i = 0; i < KB; ++i) {
                    sc[hh][i] += __shfl_xor_sync(RC_FULL_MASK, sc[hh][i], o);
                }
            }
        }
        #pragma unroll
        for (int hh = 0; hh < G; ++hh) {
            float mn = m[hh];
            #pragma unroll
            for (int i = 0; i < KB; ++i) {
                const int64_t d = p - (kb + i);
                sc[hh][i] = kb + i < k1 ? sc[hh][i] * scale + (d < ext ? rel[hh][d] : 0.f) : -INFINITY;
                mn = fmaxf(mn, sc[hh][i]);
            }
            const float corr = expf(m[hh] - mn);
            l[hh] *= corr;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                acc[hh][u] *= corr;
            }
            #pragma unroll
            for (int i = 0; i < KB; ++i) {
                const float pe = expf(sc[hh][i] - mn);
                l[hh] += pe;
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    acc[hh][u] = fmaf(pe, vv[i][u], acc[hh][u]);
                }
            }
            m[hh] = mn;
        }
    }
    #pragma unroll
    for (int hh = 0; hh < G; ++hh) {
        if (lane == 0) {
            wm[hh][w] = m[hh];
            wl[hh][w] = l[hh];
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            wacc[hh][w][lane * 4 + u] = acc[hh][u];
        }
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < G * hd; idx += blockDim.x) {
        const int hh = idx / hd, c = idx % hd, h = g * G + hh;
        float M = -INFINITY;
        for (int i = 0; i < INK_AT_W; ++i) {
            M = fmaxf(M, wm[hh][i]);
        }
        if (ns > 1) {
            float L = 0.f, o = 0.f;
            if (M != -INFINITY) {
                for (int i = 0; i < INK_AT_W; ++i) {
                    if (wm[hh][i] != -INFINITY) {
                        const float f = expf(wm[hh][i] - M);
                        L += wl[hh][i] * f;
                        o += wacc[hh][i][c] * f;
                    }
                }
            }
            float *pp = g_ink_part + (((size_t)j * nh + h) * INK_AT_NS + z) * INK_AT_PART;
            pp[2 + c] = o;
            if (c == 0) {
                pp[0] = M;
                pp[1] = L;
            }
        } else {
            const float sink = DP(const float, 5)[(size_t)j * nh + h];
            M = fmaxf(M, sink);
            float L = expf(sink - M), o = 0.f;
            for (int i = 0; i < INK_AT_W; ++i) {
                if (wm[hh][i] != -INFINITY) {
                    const float f = expf(wm[hh][i] - M);
                    L += wl[hh][i] * f;
                    o += wacc[hh][i][c] * f;
                }
            }
            const size_t oi = (size_t)j * nh * hd + (size_t)h * hd + c;
            float v = o / L;
            if (gate != NULL) {
                v = v / (1.f + expf(-gate[oi]));
            }
            out[oi] = v;
        }
    }
    if (ns == 1) {
        return;
    }
    /* the last range of the (query, key head): the join (k_ink_attn_join's, its G heads) */
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        last = atomicInc(&g_ink_at_cnt[j][g], (unsigned)ns - 1) == (unsigned)ns - 1;
    }
    __syncthreads();
    if (!last) {
        return;
    }
    __threadfence();
    for (int idx = threadIdx.x; idx < G * hd; idx += blockDim.x) {
        const int hh = idx / hd, c = idx % hd, h = g * G + hh;
        const float *pp = g_ink_part + ((size_t)j * nh + h) * INK_AT_NS * INK_AT_PART;
        const float sink = DP(const float, 5)[(size_t)j * nh + h];
        /* (the parts' loads all at once: ns is INK_AT_NSG) */
        float mz[INK_AT_NSG], lz[INK_AT_NSG], oz[INK_AT_NSG];
        #pragma unroll
        for (int zz = 0; zz < INK_AT_NSG; ++zz) {
            mz[zz] = zz < ns ? __ldcg(pp + (size_t)zz * INK_AT_PART) : -INFINITY;
            lz[zz] = zz < ns ? __ldcg(pp + (size_t)zz * INK_AT_PART + 1) : 0.f;
            oz[zz] = zz < ns ? __ldcg(pp + (size_t)zz * INK_AT_PART + 2 + c) : 0.f;
        }
        float M = sink;
        #pragma unroll
        for (int zz = 0; zz < INK_AT_NSG; ++zz) {
            M = fmaxf(M, mz[zz]);
        }
        float L = expf(sink - M), o = 0.f;
        #pragma unroll
        for (int zz = 0; zz < INK_AT_NSG; ++zz) {
            if (mz[zz] != -INFINITY) {
                const float f = expf(mz[zz] - M);
                L += lz[zz] * f;
                o += oz[zz] * f;
            }
        }
        const size_t oi = (size_t)j * nh * hd + (size_t)h * hd + c;
        float v = o / L;
        if (gate != NULL) {
            v = v / (1.f + expf(-gate[oi]));
        }
        out[oi] = v;
    }
}
template __global__ void k_ink_attn_g<3, false>(gp_rec const*, long const*, gp_rec const*);
template __global__ void k_ink_attn_g<3, true>(gp_rec const*, long const*, gp_rec const*);

/* the parts of k_ink_attn's ranges (gridDim.z of it: ns) and the sink, of a (head, query) */
__global__ void __launch_bounds__(128) k_ink_attn_join(const gp_rec *r, const int64_t *e, int ns, const gp_rec *rg)
{
    PDL_START();
    const int h = blockIdx.x, j = blockIdx.y, nh = DI(9), hd = DI(11), c = threadIdx.x;
    const float *pp = g_ink_part + ((size_t)j * nh + h) * INK_AT_NS * INK_AT_PART;
    const float sink = DP(const float, 5)[(size_t)j * nh + h];
    float M = sink;
    for (int z = 0; z < ns; ++z) {
        M = fmaxf(M, pp[(size_t)z * INK_AT_PART]);
    }
    float L = expf(sink - M), o = 0.f;
    for (int z = 0; z < ns; ++z) {
        const float mz = pp[(size_t)z * INK_AT_PART];
        if (mz == -INFINITY) {
            continue;
        }
        const float f = expf(mz - M);
        L += pp[(size_t)z * INK_AT_PART + 1] * f;
        o += pp[(size_t)z * INK_AT_PART + 2 + c] * f;
    }
    if (c < hd) {
        const size_t i = (size_t)j * nh * hd + (size_t)h * hd + c;
        float v = o / L;
        if (rg != NULL) {
            /* (the GP_SIGMUL after it: v sigmoid(gate)) */
            v = v / (1.f + expf(-((const float *)(intptr_t)di(rg, e, 1))[i]));
        }
        DP(float, 7)[i] = v;
    }
}

__global__ void __launch_bounds__(256) k_ink_mixnorm(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    const int j = blockIdx.x, H = DI(5);
    const float eps = df(r, e, 6);
    const int64_t ts = di(r, e, 7), ring = r->tag[8] == GP_T_NONE ? 0 : di(r, e, 8);
    const float *taps = DP(const float, 0), *alpha = DP(const float, 1), *w = DP(const float, 2);
    __shared__ float ys[INK_CONV_MAXC];
    __shared__ float ws[8];
    float ss = 0.f;
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        float v = 0.f;
        for (int k = 0; k < 4; ++k) {
            v += alpha[k] * taps[(size_t)k * ts + (size_t)j * H + c];
        }
        ys[c] = v;
        ss += v * v;
    }
    ss = ink_bsum(ss, ws);
    const float rs = rsqrtf(ss / (float)H + eps);
    int64_t row = j;
    if (ring > 0) {
        row = (di(r, e, 9) + j) % ring;
    }
    float *o = DP(float, 3) + (size_t)row * H;
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        o[c] = ys[c] * rs * w[c];
    }
}

__global__ void k_ink_dprep(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    const int nh = DI(5), hd = DI(6), rope = DI(9), cache = DI(10);
    const int j = blockIdx.x / nh, h = blockIdx.x % nh, d = threadIdx.x, half = hd / 2;
    const float theta = df(r, e, 7), eps = df(r, e, 8);
    const int64_t pos = di(r, e, 3) + j, ring = r->tag[11] == GP_T_NONE ? 0 : di(r, e, 11);
    const float *x = DP(const float, 0) + ((size_t)j * nh + h) * hd;
    const float *w = r->tag[1] == GP_T_NONE ? NULL : DP(const float, 1);
    __shared__ float v[512];
    __shared__ float ws[16];
    float xv = x[d];
    if (w != NULL) {
        const float ss = ink_bsum(xv * xv, ws);
        xv = xv * rsqrtf(ss / (float)hd + eps) * w[d];
    }
    v[d] = xv;
    __syncthreads();
    float y = xv;
    if (rope) {
        const int i = d < half ? d : d - half;
        const double ang = (double)pos * pow((double)theta, -2.0 * i / hd);
        const float c = (float)cos(ang), s = (float)sin(ang);
        y = d < half ? v[d] * c - v[d + half] * s : v[d] * c + v[d - half] * s;
    }
    if (cache) {
        const int64_t row = ring > 0 ? pos % ring : pos;
        ((__half *)DP(void, 2))[(size_t)row * nh * hd + (size_t)h * hd + d] = __float2half_rn(y);
    } else {
        DP(float, 2)[((size_t)j * nh + h) * hd + d] = y;
    }
}

__global__ void k_ink_rnn(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    const int R = DI(3);
    const float *pr = DP(const float, 0);
    float *state = DP(float, 1), *lat = DP(float, 2);
    for (int c = threadIdx.x; c < R; c += blockDim.x) {
        const float g = 1.f / (1.f + expf(-pr[c]));
        state[c] = g * state[c] + (1.f - g) * tanhf(pr[R + c]);
        lat[c] = tanhf(pr[2 * R + c]);
    }
}

__global__ void k_ink_conv_state_n(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    /* (gridDim.y records from r, apart from one another: a commit's, the runner's batch) */
    r += blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x, C = DI(2);
    if (c >= C) {
        return;
    }
    const int n = (int)di(r, e, 3);
    if (n <= 0) {
        return;
    }
    const float *x = DP(const float, 0);
    float *state = DP(float, 1);
    float v[INK_CONV_K - 1];
    for (int s = 0; s < INK_CONV_K - 1; ++s) {
        v[s] = ink_conv_in(x, state, n - (INK_CONV_K - 1) + s, c, C);
    }
    for (int s = 0; s < INK_CONV_K - 1; ++s) {
        state[(size_t)s * C + c] = v[s];
    }
}

/* The records r0 .. r0 + n - 1 of a step (one row each; the runner's ink_chain): each record's row as its own
 * kernel does it (the same code, the same bits), in order, the block's threads synced between them (a record
 * reads what those before it wrote). A block of INK_AR_T. Records apart from one another (GP_INK_QR, GP_INK_CONV
 * to the cache) of a small group: gridDim.y its rows, block (b, j) record b's row j (a conv of more rows leaves
 * its state to the group's commit: the runner's ink_chain_t). */
__global__ void INK_AR_BOUNDS k_ink_chain(const gp_rec *r0, const int64_t *e, int n)
{
    PDL_START();
    /* (par: gridDim.x = n, block b runs record b alone: records apart from one another) */
    const bool par = gridDim.x > 1;
    const int j = blockIdx.y;
    for (int k = par ? (int)blockIdx.x : 0; k < (par ? (int)blockIdx.x + 1 : n); ++k) {
        const gp_rec *r = r0 + k;
        switch (r->op) {
        case GP_INK_CONV:
            ink_conv_row(r, e, j, gridDim.y == 1);
            break;
        case GP_INK_ATTN_RES:
            ink_attn_res_row(r, e, 0);
            break;
        case GP_INK_RMSCAT:
            ink_rmscat_row(r, e, 0);
            break;
        case GP_INK_QR:
            ink_qr_row(r, e, j);
            break;
        case GP_INK_GATE_MIX: {
            const int64_t m = di(r, e, 5);
            for (int64_t i = threadIdx.x; i < m; i += blockDim.x) {
                const float h = DP(const float, 0)[i], mm = DP(const float, 1)[i];
                const float f = tanhf(DP(const float, 2)[i]), g = tanhf(DP(const float, 3)[i]);
                DP(float, 4)[i] = (1.f - f) * h + g * mm;
            }
            break;
        }
        case GP_RMS_NORM: {
            /* (k_rms_norm's row: x 0, w 1, out 2, cols 4, eps 5) */
            const int cols = DI(4);
            const float *x = DP(const float, 0), *w = DP(const float, 1);
            float *out = DP(float, 2);
            const float eps = df(r, e, 5);
            float ss = 0.f;
            for (int i = threadIdx.x; i < cols; i += blockDim.x) {
                ss += x[i] * x[i];
            }
            ss = block_sum(ss);
            const float sc = 1.0f / sqrtf(ss / (float)cols + eps);
            for (int i = threadIdx.x; i < cols; i += blockDim.x) {
                out[i] = w ? x[i] * sc * w[i] : x[i] * sc;
            }
            break;
        }
        case GP_ADD: {
            const int64_t m = di(r, e, 3);
            for (int64_t i = threadIdx.x; i < m; i += blockDim.x) {
                DP(float, 2)[i] = DP(const float, 0)[i] + DP(const float, 1)[i];
            }
            break;
        }
        case GP_SIGMUL: {
            const int64_t m = di(r, e, 3);
            for (int64_t i = threadIdx.x; i < m; i += blockDim.x) {
                DP(float, 2)[i] = DP(const float, 0)[i] / (1.f + expf(-DP(const float, 1)[i]));
            }
            break;
        }
        case GP_COPY: {
            const int64_t m = di(r, e, 2);
            const uint8_t *src = DP(const uint8_t, 0);
            uint8_t *dst = DP(uint8_t, 1);
            if (m % 4 == 0 && ((uintptr_t)src | (uintptr_t)dst) % 4 == 0) {
                for (int64_t i = threadIdx.x; i < m / 4; i += blockDim.x) {
                    ((uint32_t *)dst)[i] = ((const uint32_t *)src)[i];
                }
            } else {
                for (int64_t i = threadIdx.x; i < m; i += blockDim.x) {
                    dst[i] = src[i];
                }
            }
            break;
        }
        default:
            break;
        }
        __syncthreads();
    }
}

/* k_ink_resn / k_ink_mixn sums of each block and grid-wide barrier across the NP blocks.
 * Processing all t rows in two phases across one barrier of NP blocks (gridDim = (NP, 1)):
 * (1) eliminates cross-row aliasing races when alloc.pack reuses dead pre-barrier buffers (conv.out, add.b,
 * mix f/g) for post-barrier outputs (ar.out, cat.out, norm.out) at different row strides/offsets;
 * (2) keeps the grid to NP blocks (16 on Pascal, 32 on Ampere) so the grid-wide barrier can never deadlock. */
#define INK_RN_SUMS (INK_AR_MAXS * (INK_AR_MAXQ + 1) + INK_AR_MAXS * (INK_AR_MAXS - 1) / 2 + INK_AR_MAXQ)
static __device__ float g_ink_rn_part[2][INK_RN_MAXT][INK_RN_P][INK_RN_SUMS];
static __device__ unsigned int g_ink_rn_bar[2];

template <int NP>
__device__ __forceinline__ void ink_rn_barrier()
{
    /* fence all threads' global stores (g_ink_rn_part + pre-barrier outputs) before thread 0 signals */
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned int *bar = &g_ink_rn_bar[NP == INK_RN_PP ? 1 : 0];
        const unsigned int old = atomicAdd(bar, 1u);
        const unsigned int target = (old / (unsigned int)NP + 1u) * (unsigned int)NP;
        unsigned int cur;
        do {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur) : "l"(bar) : "memory");
#else
            /* no ld.acquire before Volta (the P6000's build): a volatile load, the fence below orders the reads */
            cur = *(volatile unsigned int *)bar;
#endif
        } while ((int)(cur - target) < 0);
        __threadfence();
    }
    __syncthreads();
}

/* The runner's fused records of a step (ink_resn): [GP_INK_CONV (static, no norm, to rows)] [GP_ADD (the partial)]
 * [GP_COPY of the partial]... GP_INK_ATTN_RES (over the blocks and the partial), then nn norms of its queries'
 * outputs: GP_RMS_NORM, or GP_INK_RMSCAT with a message (cv, ad, nc: the conv, the add, the copies there or not).
 * INK_RN_P blocks of INK_RN_T, a block a
 * part of the channels (the loads of a step's records over the SMs: one SM alone reads its DRAM at ~10 GB/s),
 * each thread one channel through all the records: its conv, add, copies and sums of the attention residual
 * (and the states' Gram matrix, whose product with the coefficients gives each output's sum of squares for the
 * norms); a barrier; every block adds the blocks' sums in order (the same bits in each), the coefficients, its
 * outputs and their norms. The conv and the add have their kernels' bits; the sums are in this kernel's order.
 * A small group (gridDim.y = its rows t, at most INK_RN_MAXT: a verify group's): row j of every record by the
 * blocks (x, j), each row as a step's (its own barrier and sums: a row has the bits of a step's); the conv of
 * more than one row leaves its state (k_ink_conv's rule: GP_INK_CONV_STATE makes it). */
template <int NP, int NT_TH, int MQ>
__global__ void __launch_bounds__(NT_TH) k_ink_resn(const gp_rec *r0, const int64_t *e, int cv, int ad, int nc,
                                                    int nn)
{
    PDL_START();
    /* nn < 0: no attention residual (the conv, the add, the copies only); H their rows' */
    const bool has_ar = nn >= 0;
    nn = nn < 0 ? 0 : nn;
    /* every operand first (a store could alias the records, so a read after one is not moved before it) */
    const gp_rec *ra = r0 + cv + ad + nc;
    const gp_rec *r = has_ar ? ra : r0;
    const int t = DI(6);
    const int nb = has_ar ? DI(2) : 0, nq = has_ar ? DI(5) : 0;
    const int H = has_ar ? DI(7) : (cv ? DI(7) : (ad ? DI(3) : (int)(di(r0, e, 2) / 4)));
    r = ra;
    const int ns = nb + 1;
    const int64_t bstride = has_ar ? di(r, e, 8) : 0, ostride = has_ar ? di(r, e, 9) : 1;
    const float aeps = has_ar ? df(r, e, 10) : 0.f;
    const float *qv = has_ar ? DP(const float, 0) : NULL, *blocks = has_ar ? DP(const float, 1) : NULL;
    /* (no conv nor add: the partial is the first copy's source, or the attention residual's) */
    const float *part_in0 = !cv && !ad && nc > 0 ? (const float *)(intptr_t)di(r0, e, 0)
                                                 : (has_ar ? DP(const float, 3) : NULL);
    /* (the outputs' base, the queries' x of the norms: row j's at + j H) */
    float *aout0 = has_ar ? DP(float, 4) : NULL;
    const float *cx = NULL, *cw = NULL, *aa0 = NULL, *bb0 = NULL;
    float *cst = NULL, *cout0 = NULL, *aout20 = NULL;
    int64_t C = 0;
    bool keep = false, conv_a = false;
    if (cv) {
        r = r0;
        cx = DP(const float, 0), cw = DP(const float, 2), cst = DP(float, 3), cout0 = DP(float, 4);
        C = di(r, e, 7);
        keep = (r->tag[17] != GP_T_NONE && di(r, e, 17) != 0) || t > 1;
    }
    if (ad) {
        r = r0 + cv;
        aa0 = DP(const float, 0), bb0 = DP(const float, 1);
        aout20 = DP(float, 2);
        conv_a = cv && aa0 == cout0;
    }
    /* the sums: each state's squares and dots with the queries (NV), the states' products of pairs s < s2 (NG:
     * the outputs' sums of squares for the norms, from the coefficients), the messages' squares (Q) */
    constexpr int S = INK_AR_MAXS, Q = MQ, NV = S * (Q + 1), NG = S * (S - 1) / 2, NT = NV + NG + Q;
    const int per = (H + NP - 1) / NP;
    const int c = blockIdx.x * per + threadIdx.x;
    const bool own = threadIdx.x < per && c < H;
    /* norm metadata loaded once; nwv holds weight (GP_RMS_NORM) or row-0 message (GP_INK_RMSCAT) */
    float nwv[Q];
    int nqi[Q];
    bool cat[Q];
    const float *rnw[Q];
    #pragma unroll
    for (int k = 0; k < Q; ++k) {
        nwv[k] = 1.f;
        nqi[k] = 0;
        cat[k] = false;
        rnw[k] = NULL;
        if (k < nn) {
            const gp_rec *rn = ra + 1 + k;
            cat[k] = rn->op == GP_INK_RMSCAT;
            nqi[k] = (int)((di(rn, e, 0) - (int64_t)(intptr_t)aout0) / (int64_t)(4 * ostride));
            rnw[k] = (const float *)(intptr_t)di(rn, e, 1);
            if (own && !cat[k] && rnw[k]) {
                nwv[k] = kq_ldcg(rnw[k] + c);
            }
        }
    }
    __shared__ float wsum[NT_TH / 32][NT];
    __shared__ float tot[NT];
    __shared__ float coef[Q][S];
    __shared__ float nsc[Q], msc[Q], osq[Q];
    const int wi = threadIdx.x / 32, lane = threadIdx.x % 32, nw = NT_TH / 32;
    /* keep pv of each row in registers across the barrier (and xs for t == 1) so Phase 2 never touches
     * pre-barrier buffers that alloc.pack may have reused for post-barrier outputs */
    float pv_s[INK_RN_MAXT];
    float xs[S];
    #pragma unroll
    for (int s_ = 0; s_ < S; ++s_) {
        xs[s_] = 0.f;
    }
    /* Phase 1: conv, add, copies, and partial sums for all rows j = 0 .. t - 1 */
    for (int j = 0; j < t; ++j) {
        float acc[NV], gram[NG], macc[Q];
        #pragma unroll
        for (int i = 0; i < NV; ++i) {
            acc[i] = 0.f;
        }
        #pragma unroll
        for (int i = 0; i < NG; ++i) {
            gram[i] = 0.f;
        }
        #pragma unroll
        for (int k = 0; k < Q; ++k) {
            macc[k] = 0.f;
            if (k < nn && cat[k] && own) {
                const float mv = rnw[k] ? kq_ldcg(rnw[k] + (size_t)j * H + c) : 1.f;
                nwv[k] = mv;
                macc[k] = mv * mv;
            }
        }
        if (own) {
            float pv;
            if (cv) {
                const float s0 = ink_conv_in(cx, cst, j - 3, c, (int)C), s1 = ink_conv_in(cx, cst, j - 2, c, (int)C),
                            s2 = ink_conv_in(cx, cst, j - 1, c, (int)C), x0 = kq_ldcg(cx + (size_t)j * C + c);
                const float w0 = kq_ldcg(cw + (size_t)c * 4 + 0), w1 = kq_ldcg(cw + (size_t)c * 4 + 1),
                            w2 = kq_ldcg(cw + (size_t)c * 4 + 2), w3 = kq_ldcg(cw + (size_t)c * 4 + 3);
                const float bv = ad ? (conv_a ? kq_ldcg(bb0 + (size_t)j * H + c) : kq_ldcg(aa0 + (size_t)j * H + c))
                                    : 0.f;
                float a = 0.f;
                a += w0 * s0;
                a += w1 * s1;
                a += w2 * s2;
                a += w3 * x0;
                a = (a + x0) * rsqrtf((float)(INK_CONV_K + 1));
                cout0[(size_t)j * C + c] = a;
                if (!keep) {
                    cst[c] = s1;
                    cst[(size_t)C + c] = s2;
                    cst[(size_t)2 * C + c] = x0;
                }
                pv = a;
                if (ad) {
                    pv = conv_a ? a + bv : bv + a;
                    aout20[(size_t)j * H + c] = pv;
                }
            } else if (ad) {
                pv = kq_ldcg(aa0 + (size_t)j * H + c) + kq_ldcg(bb0 + (size_t)j * H + c);
                aout20[(size_t)j * H + c] = pv;
            } else {
                pv = kq_ldcg(part_in0 + (size_t)j * H + c);
            }
            pv_s[j] = pv;
            for (int k = 0; k < nc; ++k) {
                const gp_rec *rc = r0 + cv + ad + k;
                ((float *)(intptr_t)di(rc, e, 1))[(size_t)j * H + c] = pv;
            }
            if (has_ar) {
                #pragma unroll
                for (int s_ = 0; s_ < S; ++s_) {
                    xs[s_] = s_ < nb ? kq_ldcg(blocks + (size_t)s_ * bstride + (size_t)j * H + c)
                                     : (s_ == nb ? pv : 0.f);
                }
                #pragma unroll
                for (int q = 0; q < Q; ++q) {
                    const float qc = q < nq ? kq_ldcg(qv + (size_t)q * H + c) : 0.f;
                    #pragma unroll
                    for (int s_ = 0; s_ < S; ++s_) {
                        if (s_ < ns) {
                            acc[s_ * (Q + 1) + 1 + q] += qc * xs[s_];
                        }
                    }
                }
                #pragma unroll
                for (int s_ = 0; s_ < S; ++s_) {
                    if (s_ < ns) {
                        acc[s_ * (Q + 1)] += xs[s_] * xs[s_];
                    }
                }
                if (nn > 0) {
                    int g = 0;
                    #pragma unroll
                    for (int a = 0; a < S; ++a) {
                        #pragma unroll
                        for (int b2 = a + 1; b2 < S; ++b2, ++g) {
                            if (b2 < ns) {
                                gram[g] += xs[a] * xs[b2];
                            }
                        }
                    }
                }
            }
        }
        /* unconditional sync so nvcc cannot jump-thread if (has_ar) across if (own) on sm_61 */
        __syncthreads();
        if (has_ar) {
            #pragma unroll
            for (int i = 0; i < NT; ++i) {
                float v = i < NV ? acc[i] : (i < NV + NG ? gram[i - NV] : macc[i - NV - NG]);
                for (int o = 16; o > 0; o >>= 1) {
                    v += __shfl_xor_sync(RC_FULL_MASK, v, o);
                }
                if (lane == 0) {
                    wsum[wi][i] = v;
                }
            }
            __syncthreads();
            if (threadIdx.x < NT) {
                float v = 0.f;
                for (int w = 0; w < nw; ++w) {
                    v += wsum[w][threadIdx.x];
                }
                g_ink_rn_part[0][j][blockIdx.x][threadIdx.x] = v;
            }
            if (j + 1 < t) {
                __syncthreads();
            }
        }
    }
    if (!has_ar) {
        return;
    }
    ink_rn_barrier<NP>();
    /* Phase 2: reduce block totals and write attention-residual + norm outputs for all rows j = 0 .. t - 1 */
    for (int j = 0; j < t; ++j) {
        if (threadIdx.x < NT) {
            float v = 0.f;
            for (int b = 0; b < NP; ++b) {
                v += __ldcg(&g_ink_rn_part[0][j][b][threadIdx.x]);
            }
            tot[threadIdx.x] = v;
        }
        __syncthreads();
        if (threadIdx.x < nq) {
            const int q = threadIdx.x;
            float rs[S], sc[S], mx = -INFINITY;
            #pragma unroll
            for (int s_ = 0; s_ < S; ++s_) {
                if (s_ < ns) {
                    rs[s_] = rsqrtf(tot[s_ * (Q + 1)] / (float)H + aeps);
                    sc[s_] = rs[s_] * tot[s_ * (Q + 1) + 1 + q] / sqrtf((float)H);
                    mx = fmaxf(mx, sc[s_]);
                }
            }
            float sum = 0.f;
            #pragma unroll
            for (int s_ = 0; s_ < S; ++s_) {
                if (s_ < ns) {
                    sc[s_] = expf(sc[s_] - mx);
                    sum += sc[s_];
                }
            }
            #pragma unroll
            for (int s_ = 0; s_ < S; ++s_) {
                if (s_ < ns) {
                    coef[q][s_] = sc[s_] / sum * rs[s_];
                }
            }
            float o2 = 0.f;
            int g = 0;
            #pragma unroll
            for (int a = 0; a < S; ++a) {
                if (a < ns) {
                    o2 += coef[q][a] * coef[q][a] * tot[a * (Q + 1)];
                }
                #pragma unroll
                for (int b2 = a + 1; b2 < S; ++b2, ++g) {
                    if (b2 < ns) {
                        o2 += 2.f * coef[q][a] * coef[q][b2] * tot[NV + g];
                    }
                }
            }
            osq[q] = o2;
        }
        __syncthreads();
        if (t > 1 && own) {
            #pragma unroll
            for (int s_ = 0; s_ < S; ++s_) {
                xs[s_] = s_ < nb ? kq_ldcg(blocks + (size_t)s_ * bstride + (size_t)j * H + c)
                                 : (s_ == nb ? pv_s[j] : 0.f);
            }
        }
        float *aout = aout0 + (size_t)j * H;
        float ov[Q];
        #pragma unroll
        for (int q = 0; q < Q; ++q) {
            ov[q] = 0.f;
            if (q < nq && own) {
                float v = 0.f;
                #pragma unroll
                for (int s_ = 0; s_ < S; ++s_) {
                    if (s_ < ns) {
                        v += coef[q][s_] * xs[s_];
                    }
                }
                aout[(size_t)q * ostride + c] = v;
                ov[q] = v;
            }
        }
        if (nn > 0) {
            if (threadIdx.x < nn) {
                const int k = threadIdx.x;
                const float eps = df(ra + 1 + k, e, 5), v = osq[nqi[k]];
                /* (GP_RMS_NORM's 1 / sqrt; GP_INK_RMSCAT's rsqrt of each half) */
                nsc[k] = cat[k] ? rsqrtf(v / (float)H + eps) : 1.0f / sqrtf(v / (float)H + eps);
                msc[k] = rsqrtf(tot[NV + NG + k] / (float)H + eps);
            }
            __syncthreads();
            #pragma unroll
            for (int k = 0; k < Q; ++k) {
                if (k < nn && own) {
                    const gp_rec *rn = ra + 1 + k;
                    float *out = (float *)(intptr_t)di(rn, e, 2);
                    float o = 0.f;
                    #pragma unroll
                    for (int q = 0; q < Q; ++q) {
                        o = q == nqi[k] ? ov[q] : o;
                    }
                    const float sc = nsc[k];
                    out += (size_t)j * (cat[k] ? 2 : 1) * H;
                    if (cat[k]) {
                        const float mv = t > 1 ? (rnw[k] ? kq_ldcg(rnw[k] + (size_t)j * H + c) : 1.f) : nwv[k];
                        out[c] = o * sc;
                        out[H + c] = mv * msc[k];
                    } else {
                        out[c] = rnw[k] ? o * sc * nwv[k] : o * sc;
                    }
                }
            }
        }
        if (j + 1 < t) {
            __syncthreads();
        }
    }
}

template __global__ void k_ink_resn<INK_RN_P, INK_RN_T, 1>(gp_rec const*, long const*, int, int, int, int);
template __global__ void k_ink_resn<INK_RN_P, INK_RN_T, INK_AR_MAXQ>(gp_rec const*, long const*, int, int, int, int);
template __global__ void k_ink_resn<INK_RN_PP, INK_RN_TP, 1>(gp_rec const*, long const*, int, int, int, int);
template __global__ void k_ink_resn<INK_RN_PP, INK_RN_TP, INK_AR_MAXQ>(gp_rec const*, long const*, int, int, int, int);

/* The runner's [GP_INK_GATE_MIX].. [GP_RMS_NORM].. of a step or small group (ink_mixn: na mixes, then nn norms
 * each of a mix's out): NP blocks of NT_TH, a thread a channel; Phase 1 computes mixes + partial sums for all t
 * rows, one barrier across NP blocks, Phase 2 writes the normed outputs from registers (no cross-row aliasing). */
template <int NP, int NT_TH>
__global__ void __launch_bounds__(NT_TH) k_ink_mixn(const gp_rec *r0, const int64_t *e, int na, int nn)
{
    PDL_START();
    constexpr int Q = INK_AR_MAXQ;
    const int t = (int)di(r0 + na, e, 3), H = (int)di(r0 + na, e, 4);
    const int per = (H + NP - 1) / NP;
    const int c0 = blockIdx.x * per + threadIdx.x;
    const bool own = threadIdx.x < per && c0 < H;
    int64_t mp[Q];
    #pragma unroll
    for (int a = 0; a < Q; ++a) {
        mp[a] = a < na ? di(r0 + a, e, 4) : -1;
    }
    float nwv[Q];
    int src[Q];
    #pragma unroll
    for (int k = 0; k < Q; ++k) {
        nwv[k] = 1.f;
        src[k] = 0;
        if (k < nn) {
            const gp_rec *r = r0 + na + k;
            const int64_t x = di(r, e, 0);
            #pragma unroll
            for (int a = 0; a < Q; ++a) {
                src[k] = mp[a] == x ? a : src[k];
            }
            const float *w = DP(const float, 1);
            if (own) {
                nwv[k] = w ? kq_ldcg(w + c0) : 1.f;
            }
        }
    }
    __shared__ float wsum[NT_TH / 32][Q];
    __shared__ float nsc[Q];
    const int wi = threadIdx.x / 32, lane = threadIdx.x % 32, nw = NT_TH / 32;
    float mo_s[INK_RN_MAXT][Q];
    for (int j = 0; j < t; ++j) {
        const int c = j * H + c0;
        float mo[Q];
        #pragma unroll
        for (int a = 0; a < Q; ++a) {
            mo[a] = 0.f;
            if (a < na && own) {
                const gp_rec *r = r0 + a;
                const float h = kq_ldcg(DP(const float, 0) + c), m = kq_ldcg(DP(const float, 1) + c);
                const float f = tanhf(kq_ldcg(DP(const float, 2) + c)), g = tanhf(kq_ldcg(DP(const float, 3) + c));
                mo[a] = (1.f - f) * h + g * m;
                ((float *)(intptr_t)mp[a])[c] = mo[a];
            }
            mo_s[j][a] = mo[a];
        }
        /* force full-warp reconvergence before __shfl_xor_sync when last warp has partial own (sm_61) */
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < Q; ++k) {
            float o = 0.f;
            #pragma unroll
            for (int a = 0; a < Q; ++a) {
                o = a == src[k] ? mo[a] : o;
            }
            float v = k < nn && own ? o * o : 0.f;
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_xor_sync(RC_FULL_MASK, v, off);
            }
            if (lane == 0) {
                wsum[wi][k] = v;
            }
        }
        __syncthreads();
        if (threadIdx.x < Q) {
            float v = 0.f;
            for (int w = 0; w < nw; ++w) {
                v += wsum[w][threadIdx.x];
            }
            g_ink_rn_part[1][j][blockIdx.x][threadIdx.x] = v;
        }
        if (j + 1 < t) {
            __syncthreads();
        }
    }
    ink_rn_barrier<NP>();
    for (int j = 0; j < t; ++j) {
        const int c = j * H + c0;
        if (threadIdx.x < nn) {
            float v = 0.f;
            for (int b = 0; b < NP; ++b) {
                v += __ldcg(&g_ink_rn_part[1][j][b][threadIdx.x]);
            }
            nsc[threadIdx.x] = 1.0f / sqrtf(v / (float)H + df(r0 + na + threadIdx.x, e, 5));
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < Q; ++k) {
            if (k < nn && own) {
                const gp_rec *r = r0 + na + k;
                float o = 0.f;
                #pragma unroll
                for (int a = 0; a < Q; ++a) {
                    o = a == src[k] ? mo_s[j][a] : o;
                }
                const float *w = DP(const float, 1);
                DP(float, 2)[c] = w ? o * nsc[k] * nwv[k] : o * nsc[k];
            }
        }
        if (j + 1 < t) {
            __syncthreads();
        }
    }
}
template __global__ void k_ink_mixn<INK_RN_P, INK_RN_T>(gp_rec const*, long const*, int, int);
template __global__ void k_ink_mixn<INK_RN_PP, INK_RN_TP>(gp_rec const*, long const*, int, int);

/* k_ink_router's count of the blocks done of each row (atomicInc: back to 0 by the last) */
static __device__ unsigned int g_ink_rt_cnt[INK_RN_MAXT];

/* The runner's GP_KQ_LINEAR of the router (float32 rows, one token) and the GP_ROUTER_SIG of its logits (ink_router):
 * k_kq_linear's rows (a warp a row: its bits), then the last block's first warp makes k_router_sig's choices (E <=
 * 4 x 32: the scores in registers, the same order of choice, sum and weights). */
__global__ void __launch_bounds__(32 * KQ_RPB) k_ink_router(const gp_rec *r, const int64_t *e, const gp_rec *rs)
{
    PDL_START();
    /* (a small group: gridDim.y its tokens, token j's rows by the blocks (x, j) and its choices by the last of
     * them, as a step's) */
    const int j = blockIdx.y;
    {
        const int row = blockIdx.x * KQ_RPB + threadIdx.x / 32;
        const int rows = DI(6), cols = DI(7), lane = threadIdx.x % 32;
        if (row < rows) {
            /* ink_router_ok checks KQ_F32 and cols % 4 == 0: avoid inlining all-format kq_row (80 regs, 64B stack) */
            const float4 *w4 = (const float4 *)(DP(const uint8_t, 4) + (size_t)row * (size_t)cols * 4);
            const float4 *x4 = (const float4 *)(DP(const float, 3) + (size_t)j * cols);
            float v = 0.f;
            for (int c = lane; c < cols / 4; c += 32) {
                const float4 a = kq_ldcg(w4 + c), b = kq_ldx4(x4 + c);
                v += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            }
            for (int o = 16; o > 0; o >>= 1) {
                v += __shfl_xor_sync(RC_FULL_MASK, v, o);
            }
            if (lane == 0) {
                DP(float, 9)[(size_t)j * rows + row] = v;
            }
        }
    }
    __shared__ unsigned int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        last = atomicInc(&g_ink_rt_cnt[j], gridDim.x - 1) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last || threadIdx.x >= 32) {
        return;
    }
    __threadfence();
    r = rs;
    const int E = DI(2), k = DI(3), lane = threadIdx.x;
    const float *l = DP(const float, 0) + (size_t)j * E;
    const float *bias = r->tag[6] == GP_T_NONE ? NULL : DP(const float, 6);
    float sv[4], cv[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int x = lane + 32 * u;
        sv[u] = 0.f;
        cv[u] = -INFINITY;
        if (x < E) {
            sv[u] = 1.f / (1.f + expf(-__ldcg(l + x)));
            cv[u] = sv[u] + (bias != NULL ? bias[x] : 0.f);
        }
    }
    float *val = DP(float, 4) + (size_t)j * k;
    int *idx = DP(int, 5) + (size_t)j * k;
    float sum = 0.f, mine = 0.f;
    int mi = 0;
    for (int s2 = 0; s2 < k; ++s2) {
        float bv = -INFINITY, bs = 0.f;
        int bi = 0x7fffffff;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int x = lane + 32 * u;
            if (cv[u] != -INFINITY && (cv[u] > bv || (cv[u] == bv && x < bi))) {
                bv = cv[u];
                bi = x;
                bs = sv[u];
            }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float v2 = __shfl_xor_sync(RC_FULL_MASK, bv, o);
            const int i2 = __shfl_xor_sync(RC_FULL_MASK, bi, o);
            const float s3 = __shfl_xor_sync(RC_FULL_MASK, bs, o);
            if (v2 > bv || (v2 == bv && i2 < bi)) {
                bv = v2;
                bi = i2;
                bs = s3;
            }
        }
        sum += bs;
        if (lane == s2) {
            mi = bi;
            mine = bs;
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (lane + 32 * u == bi) {
                cv[u] = -INFINITY;
            }
        }
    }
    const float sc = df(r, e, 7), eps = r->tag[8] == GP_T_NONE ? 1e-6f : df(r, e, 8);
    if (lane < k) {
        idx[lane] = (mi >= 0 && mi < E) ? mi : lane;
        val[lane] = mine / (sum + eps) * sc;
    }
}

/* Fused BF12 forget+gain [H, 64] + GP_INK_GATE_MIX + GP_RMS_NORM (RECLANK_GPU_INK_FGN_MIXN=0 to disable).
 * Collapses na pairs of BF12 [H, 64] linears + na gate mixes + nn rms norms (12 ops for attn, 4 for ffn)
 * into one cooperative launch (H/32 blocks x 128 threads = 72 blocks = 88% of 3090 SMs in 1 wave).
 * Each row uses 4 lanes (sub=0..3, 16 cols/lane, bit-exact with k_kq_linear_bf12), then lane sub owns
 * token j = sub (t <= 4) for gate mix, writes out[a], reduces ss across blocks via 1 barrier, and norms. */
int ink_fgn_mixn_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RECLANK_GPU_INK_FGN_MIXN");
        on = !(v && v[0] == '0');
    }
    return on;
}

#define INK_FG_MAXB 128
static __device__ float g_ink_fg_part[INK_RN_MAXT][INK_FG_MAXB][INK_AR_MAXQ];
static __device__ unsigned int g_ink_fg_cnt;
static __device__ unsigned int g_ink_fg_gen;

static __device__ __forceinline__ void ink_fg_barrier(unsigned int nb)
{
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        const unsigned int gen = *(volatile unsigned int *)&g_ink_fg_gen;
        if (atomicInc(&g_ink_fg_cnt, nb - 1u) == nb - 1u) {
            *(volatile unsigned int *)&g_ink_fg_gen = gen + 1u;
            __threadfence();
        } else {
            unsigned int cur;
            do {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur) : "l"(&g_ink_fg_gen) : "memory");
#else
                cur = *(volatile unsigned int *)&g_ink_fg_gen;
#endif
            } while (cur == gen);
            __threadfence();
        }
    }
    __syncthreads();
}

template <int NT>
static __device__ __forceinline__ void ink_bf12_fma16_sm(const uint32_t *p, const float *xs, int c, int t, float *sum)
{
    float wv[16];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        wv[2 * i] = __uint_as_float(p[i] << 16);
        wv[2 * i + 1] = __uint_as_float(p[i] & 0xffff0000u);
    }
    #pragma unroll
    for (int j = 0; j < NT; ++j) {
        if (NT == 1 || j < t) {
            const float4 *x4 = (const float4 *)(xs + j * 64 + c);
            float s = sum[j];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 a = x4[i];
                s = fmaf(wv[4 * i], a.x, s);
                s = fmaf(wv[4 * i + 1], a.y, s);
                s = fmaf(wv[4 * i + 2], a.z, s);
                s = fmaf(wv[4 * i + 3], a.w, s);
            }
            sum[j] = s;
        }
    }
}

template <int NT>
__global__ void __launch_bounds__(256)
k_ink_fgn_mixn(const gp_rec *r0, const int64_t *e, int na, int nn)
{
    PDL_START();
    constexpr int Q = INK_AR_MAXQ;
    __shared__ float gs[Q][NT * 64];
    __shared__ float wsum[8][NT][Q];
    __shared__ float nsc[NT][Q];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, sub = tid & 3;
    const int row = blockIdx.x * 64 + (tid >> 2);
    const int H = (int)di(r0, e, 6), t = (int)di(r0, e, 8);
    const size_t rb = kq_row_bytes(KQ_BF12, 64);
    for (int a = 0; a < na; ++a) {
        const float *gx = (const float *)(intptr_t)di(r0 + 2 * a, e, 3);
        const int nval = t * 64;
        for (int i = tid; i < nval; i += 256) {
            gs[a][i] = gx[i];
        }
    }
    __syncthreads();
    const bool own = row < H;
    const int c = 16 * sub;
    float mo[Q];
    int64_t mp[Q];
    #pragma unroll
    for (int a = 0; a < Q; ++a) {
        mo[a] = 0.f;
        mp[a] = -1;
        if (a < na) {
            const gp_rec *rf = r0 + 2 * a, *rg = r0 + 2 * a + 1, *rm = r0 + 2 * na + a;
            mp[a] = di(rm, e, 4);
            float fsum[NT], gsum[NT];
            #pragma unroll
            for (int j = 0; j < NT; ++j) {
                fsum[j] = 0.f;
                gsum[j] = 0.f;
            }
            if (own) {
                const uint8_t *wf = (const uint8_t *)(intptr_t)di(rf, e, 4) + (size_t)row * rb;
                const uint8_t *wg = (const uint8_t *)(intptr_t)di(rg, e, 4) + (size_t)row * rb;
                const uint4 Lf = kq_ldw16(wf + c), Hf = kq_ldw16(wf + 64 + 16 * (c >> 5));
                const int Ef = kq_ldw1(wf + 96 + (c >> 5));
                const uint4 Lg = kq_ldw16(wg + c), Hg = kq_ldw16(wg + 64 + 16 * (c >> 5));
                const int Eg = kq_ldw1(wg + 96 + (c >> 5));
                uint32_t pw[8];
                kq_bf12_dec16(Lf, Hf, Ef, sub & 1, pw);
                ink_bf12_fma16_sm<NT>(pw, gs[a], c, t, fsum);
                kq_bf12_dec16(Lg, Hg, Eg, sub & 1, pw);
                ink_bf12_fma16_sm<NT>(pw, gs[a], c, t, gsum);
            }
            #pragma unroll
            for (int j = 0; j < NT; ++j) {
                fsum[j] += __shfl_xor_sync(RC_FULL_MASK, fsum[j], 1);
                fsum[j] += __shfl_xor_sync(RC_FULL_MASK, fsum[j], 2);
                gsum[j] += __shfl_xor_sync(RC_FULL_MASK, gsum[j], 1);
                gsum[j] += __shfl_xor_sync(RC_FULL_MASK, gsum[j], 2);
            }
            if (own && sub < t) {
                float fv = fsum[0], gv = gsum[0];
                if (NT >= 2 && sub == 1) {
                    fv = fsum[1];
                    gv = gsum[1];
                }
                if (NT >= 4 && sub == 2) {
                    fv = fsum[2];
                    gv = gsum[2];
                }
                if (NT >= 4 && sub == 3) {
                    fv = fsum[3];
                    gv = gsum[3];
                }
                const size_t idx = (size_t)sub * H + row;
                const float h = ((const float *)(intptr_t)di(rm, e, 0))[idx];
                const float m = ((const float *)(intptr_t)di(rm, e, 1))[idx];
                const float v = (1.f - tanhf(fv)) * h + tanhf(gv) * m;
                mo[a] = v;
                ((float *)(intptr_t)mp[a])[idx] = v;
            }
        }
    }
    float nwv[Q];
    int src[Q];
    #pragma unroll
    for (int k = 0; k < Q; ++k) {
        nwv[k] = 1.f;
        src[k] = 0;
        float ss = 0.f;
        if (k < nn) {
            const gp_rec *rn = r0 + 3 * na + k;
            const int64_t x = di(rn, e, 0);
            #pragma unroll
            for (int a = 0; a < Q; ++a) {
                src[k] = mp[a] == x ? a : src[k];
            }
            const float *w = (const float *)(intptr_t)di(rn, e, 1);
            if (own && sub < t) {
                nwv[k] = w ? w[row] : 1.f;
                float o = 0.f;
                #pragma unroll
                for (int a = 0; a < Q; ++a) {
                    o = a == src[k] ? mo[a] : o;
                }
                ss = o * o;
            }
        }
        ss += __shfl_xor_sync(RC_FULL_MASK, ss, 4);
        ss += __shfl_xor_sync(RC_FULL_MASK, ss, 8);
        ss += __shfl_xor_sync(RC_FULL_MASK, ss, 16);
        if ((lane & ~3) == 0 && sub < NT) {
            wsum[warp][sub][k] = ss;
        }
    }
    __syncthreads();
    if (tid < NT * Q) {
        const int j = tid / Q, k = tid % Q;
        if (j < t && k < nn) {
            float v = 0.f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                v += wsum[w][j][k];
            }
            g_ink_fg_part[j][blockIdx.x][k] = v;
        }
    }
    ink_fg_barrier(gridDim.x);
    if (tid < NT * Q) {
        const int j = tid / Q, k = tid % Q;
        if (j < t && k < nn) {
            float v = 0.f;
            for (unsigned int b = 0; b < gridDim.x; ++b) {
                v += __ldcg(&g_ink_fg_part[j][b][k]);
            }
            nsc[j][k] = rsqrtf(v / (float)H + df(r0 + 3 * na + k, e, 5));
        }
    }
    __syncthreads();
    if (own && sub < t) {
        const size_t idx = (size_t)sub * H + row;
        #pragma unroll
        for (int k = 0; k < Q; ++k) {
            if (k < nn) {
                const gp_rec *rn = r0 + 3 * na + k;
                float o = 0.f;
                #pragma unroll
                for (int a = 0; a < Q; ++a) {
                    o = a == src[k] ? mo[a] : o;
                }
                const float *w = (const float *)(intptr_t)di(rn, e, 1);
                ((float *)(intptr_t)di(rn, e, 2))[idx] = w ? o * nsc[sub][k] * nwv[k] : o * nsc[sub][k];
            }
        }
    }
}

void ink_fgn_mixn_launch(const gp_rec *dr, const int64_t *denv, int na, int nn, int H, int t, cudaStream_t s)
{
    const unsigned nb = (unsigned)((H + 63) / 64);
    if (t <= 1) {
        k_ink_fgn_mixn<1><<<nb, 256, 0, s>>>(dr, denv, na, nn);
    } else if (t == 2) {
        k_ink_fgn_mixn<2><<<nb, 256, 0, s>>>(dr, denv, na, nn);
    } else {
        k_ink_fgn_mixn<4><<<nb, 256, 0, s>>>(dr, denv, na, nn);
    }
}

/* a block of 32 columns of k_ink_nvx: lane (rr, its block) of words c, x of the block (xv, xlv: X2), the parts of
 * rows rr and rr + 8 into pb */
template <bool X2>
__device__ __forceinline__ void ink_nvx_blk(const uint32_t *c, const uint8_t *sc, const int *xs8, const int *xl8,
                                            int rr, float *pa, float *pb8)
{
    int xv[8], xlv[8];
    {
        const int4 xa = *(const int4 *)xs8, xb = *(const int4 *)(xs8 + 4);
        xv[0] = xa.x, xv[1] = xa.y, xv[2] = xa.z, xv[3] = xa.w, xv[4] = xb.x, xv[5] = xb.y, xv[6] = xb.z, xv[7] = xb.w;
    }
    if (X2) {
        const int4 la = *(const int4 *)xl8, lb = *(const int4 *)(xl8 + 4);
        xlv[0] = la.x, xlv[1] = la.y, xlv[2] = la.z, xlv[3] = la.w;
        xlv[4] = lb.x, xlv[5] = lb.y, xlv[6] = lb.z, xlv[7] = lb.w;
    }
    /* row rr (the low 4 bits) and rr + 8 (the high): the sums of steps 0-3 (columns 0-15) and 4-7 */
    int alo_h = 0, ahi_h = 0, blo_h = 0, bhi_h = 0;
    int alo_l = 0, ahi_l = 0, blo_l = 0, bhi_l = 0;
    #pragma unroll
    for (int st = 0; st < 8; ++st) {
        const int w0 = (int)kt_e2m1x4(c[st]), w1 = (int)kt_e2m1x4(c[st] >> 4);
        if (st < 4) {
            alo_h = rc_dp4a(w0, xv[st], alo_h);
            blo_h = rc_dp4a(w1, xv[st], blo_h);
            if (X2) {
                alo_l = rc_dp4a(w0, xlv[st], alo_l);
                blo_l = rc_dp4a(w1, xlv[st], blo_l);
            }
        } else {
            ahi_h = rc_dp4a(w0, xv[st], ahi_h);
            bhi_h = rc_dp4a(w1, xv[st], bhi_h);
            if (X2) {
                ahi_l = rc_dp4a(w0, xlv[st], ahi_l);
                bhi_l = rc_dp4a(w1, xlv[st], bhi_l);
            }
        }
    }
    const int alo = X2 ? (alo_h << 7) + alo_l : alo_h;
    const int ahi = X2 ? (ahi_h << 7) + ahi_l : ahi_h;
    const int blo = X2 ? (blo_h << 7) + blo_l : blo_h;
    const int bhi = X2 ? (bhi_h << 7) + bhi_l : bhi_h;
    *pa = fmaf((float)ahi, kq_e4m3s(sc[1]), __fmul_rn((float)alo, kq_e4m3s(sc[0])));
    *pb8 = fmaf((float)bhi, kq_e4m3s(sc[3]), __fmul_rn((float)blo, kq_e4m3s(sc[2])));
}

/* GP_KQ_HOT_MOE's KQ_NVX products of a step on int8 (or int16: X2, two planes) x, as k_kqh_nvx_q (its grid, its
 * bits: the same integer sums, scales and order of the float sums), with a lane per row pair (r, r + 8) of a block
 * of 32 columns: the lane's 8 words of the 8 steps, both halves' sums in its registers (k_kqh_nvx_q added the
 * steps' parts across lanes, 12 shuffles each 8 bytes: its LSU pipe 79% busy); x and its scales staged in shared
 * memory (dynamic: nb (64 + 64 + 4) bytes, nb the blocks of a row). A warp 4 blocks of columns at a time,
 * INK_NVX_NQ such at once (their loads in flight from the start); KS warps. */
/* k_ink_nvx's counts of the down blocks done of each (token, group of 16 rows) (dn 2: the sum of the pairs by the
 * last; atomicInc: back to 0) */
static __device__ unsigned int g_ink_dn_cnt[INK_NVX_TMAX][KQH_NVX_NB * 2];

/* dn 2 (the down products, each token's k pairs of a group then summed by the block of the last to end, as
 * k_kqh_sum: the routed pairs with their weights in the order of the slots, into operand 10) */
__device__ __forceinline__ void ink_nvx_sum(const gp_rec *r, const int64_t *e, int grp, int j)
{
    __shared__ unsigned int last;
    const int k = DI(11), hidden = DI(13), tok = j / k;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        last = atomicInc(&g_ink_dn_cnt[tok][grp], (unsigned)k - 1) == (unsigned)k - 1;
    }
    __syncthreads();
    if (!last || threadIdx.x >= 16) {
        return;
    }
    __threadfence();
    const int c = 16 * grp + threadIdx.x;
    const float *val = DP(const float, 1), *de = DP(const float, 9);
    float acc = 0.f;
    for (int s2 = 0; s2 < k; ++s2) {
        const int jj = tok * k + s2;
        if (kqh_on(r, e, jj)) {
            /* (k_kqh_sum's: the product rounded, then the add) */
            acc = __fadd_rn(acc, __fmul_rn(val[jj], __ldcg(de + (size_t)jj * hidden + c)));
        }
    }
    DP(float, 10)[(size_t)tok * hidden + c] = acc;
}

template <int KS, bool X2>
__global__ void __launch_bounds__(32 * KS) k_ink_nvx(const gp_rec *r, const int64_t *e, int dn, const int8_t *xq,
                                                    const int8_t *xl, const float *xs)
{
    PDL_START();
    extern __shared__ __align__(16) int ink_nvx_sm[];
    const int grp = blockIdx.x, j = blockIdx.y, up = blockIdx.z;
    const int slot = kqh_slot(r, e, j), zc = slot < 0 && kqh_zc(r, e, j);
    if (slot < 0 && !zc) {
        if (dn == 2) {
            ink_nvx_sum(r, e, grp, j);
        }
        return;
    }
    const int sum = dn == 2;
    dn = dn != 0;
    const int inner = DI(12), hidden = DI(13), k = DI(11);
    const int cols = dn ? inner : hidden, nb = cols / 32;
    int *xh_s = ink_nvx_sm, *xl_s = ink_nvx_sm + 8 * nb;
    float *pb = (float *)(ink_nvx_sm + 16 * nb), *xs_s = pb + 16 * nb;
    const size_t rb = kq_row_bytes(KQ_NVX, cols);
    const uint8_t *w;
    if (zc) {
        const size_t ex = (size_t)DP(const int, 2)[j];
        const int64_t *zt = DP(const int64_t, 23);
        w = dn ? (const uint8_t *)(intptr_t)zt[2] + ex * hidden * rb
               : (const uint8_t *)(intptr_t)zt[up ? 1 : 0] + ex * inner * rb;
    } else {
        w = dn ? kqh_wslot(r, e, slot, 2, (size_t)hidden * rb) : kqh_wslot(r, e, slot, up, (size_t)inner * rb);
    }
    const uint8_t *wg = w + (size_t)16 * grp * rb;
    /* the int8 row: the act of pair j (down), else token j / k */
    const size_t x0 = dn ? (size_t)j * inner : (size_t)(j / k) * hidden;
    for (int i = threadIdx.x; i < cols / 4; i += blockDim.x) {
        xh_s[i] = kq_ldca((const int *)(xq + x0 + 4 * (size_t)i));
        if (X2) {
            xl_s[i] = kq_ldca((const int *)(xl + x0 + 4 * (size_t)i));
        }
    }
    for (int i = threadIdx.x; i < nb; i += blockDim.x) {
        xs_s[i] = kq_ldca(xs + x0 / 32 + i);
    }
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, rr = lane % 8, bq = lane / 8;
    /* the warp's NQ quads of blocks (quad warp + i KS) at once, their loads before the sync of x.
     * On Pascal NQ=1 keeps registers under 64 (higher occupancy and zero spills on sm_61). */
#if KQ_PASCAL_LD
    constexpr int NQ = 1;
#else
    constexpr int NQ = INK_NVX_NQ;
#endif
    for (int q0 = 0; 4 * q0 < nb; q0 += NQ * KS) {
        uint32_t c[NQ][8];
        uint8_t sc[NQ][4];
        #pragma unroll
        for (int i = 0; i < NQ; ++i) {
            const int b = 4 * (q0 + warp + i * KS) + bq;
            if (b < nb) {
                const uint8_t *blk = wg + 16 + (size_t)b * KQ_NVX_BB;
                #pragma unroll
                for (int st = 0; st < 8; ++st) {
                    c[i][st] = kq_ldcg((const uint32_t *)(blk + 32 * st + 4 * rr));
                }
                sc[i][0] = kq_ldca(blk + 256 + rr), sc[i][1] = kq_ldca(blk + 272 + rr);
                sc[i][2] = kq_ldca(blk + 256 + rr + 8), sc[i][3] = kq_ldca(blk + 272 + rr + 8);
            }
        }
        if (q0 == 0) {
            __syncthreads();
        }
        #pragma unroll
        for (int i = 0; i < NQ; ++i) {
            const int b = 4 * (q0 + warp + i * KS) + bq;
            if (b < nb) {
                ink_nvx_blk<X2>(c[i], sc[i], xh_s + 8 * b, xl_s + 8 * b, rr, pb + 16 * b + rr, pb + 16 * b + rr + 8);
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < 16) {
        float f = 0.f;
        for (int b = 0; b < nb; ++b) {
            f = fmaf(pb[16 * b + threadIdx.x], xs_s[b], f);
        }
        f = __fmul_rn(f, __fmul_rn(128.f, kq_ldca((const float *)wg)));     /* 0.5 g, and 2^8 of kq_e4m3s */
        if (dn) {
            DP(float, 9)[(size_t)j * hidden + 16 * grp + threadIdx.x] = f;
        } else {
            DP(float, 7)[(size_t)j * 2 * inner + up * inner + 16 * grp + threadIdx.x] = f;
        }
    }
    if (sum) {
        ink_nvx_sum(r, e, grp, j);
    }
}

/* GP_KQ_HOT_MOE's act of each pair (k_kqh_act's: moe_act, rot without its bit 1; the pairs off left) and its
 * int16 form in two planes (k_quant_x2's: 8 threads each 32 values, 4 a thread), one kernel: n values (pairs
 * inner, a multiple of 32) */
__global__ void __launch_bounds__(256) k_ink_actq(const gp_rec *r, const int64_t *e, int rot, int8_t *qh, int8_t *ql,
                                                  float *xs, float *xsum, int n)
{
    PDL_START();
    const int inner = DI(12);
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x, bi = tid / 8;
    const int sub = threadIdx.x % 8;
    const bool live = bi < (size_t)n / 32;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (live) {
        const size_t i0 = bi * 32 + sub * 4;
        const int j = (int)(i0 / inner), i = (int)(i0 % inner);
        float *act = DP(float, 8) + i0;
        if (kqh_on(r, e, j)) {
            const float *g = DP(const float, 7) + (size_t)j * 2 * inner;
            float a[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                a[u] = moe_act(g[i + u], g[inner + i + u], rot);
                act[u] = a[u];
            }
            v = make_float4(a[0], a[1], a[2], a[3]);
        } else {
            v = *(const float4 *)act;
        }
    }
    float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    for (int o = 4; o > 0; o >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(RC_FULL_MASK, m, o));
    }
    const float s2 = __fdiv_rn(m, (float)X2_QMAX);
    const float iv = m > 0.f ? __fdiv_rn((float)X2_QMAX, m) : 0.f;
    const float vv[4] = {v.x, v.y, v.z, v.w};
    int q[4], h[4], sm = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        q[k] = min(X2_QMAX, max(-X2_QMAX, __float2int_rn(__fmul_rn(vv[k], iv))));
        h[k] = (q[k] + 64) >> 7;
        sm += q[k];
    }
    for (int o = 4; o > 0; o >>= 1) {
        sm += __shfl_xor_sync(RC_FULL_MASK, sm, o);
    }
    if (!live) {
        return;
    }
    *(char4 *)(qh + bi * 32 + sub * 4) = make_char4((signed char)h[0], (signed char)h[1], (signed char)h[2],
                                                    (signed char)h[3]);
    *(char4 *)(ql + bi * 32 + sub * 4) = make_char4((signed char)(q[0] - 128 * h[0]), (signed char)(q[1] - 128 * h[1]),
                                                    (signed char)(q[2] - 128 * h[2]), (signed char)(q[3] - 128 * h[3]));
    if (sub == 0) {
        xs[bi] = s2;
        if (xsum != NULL) {
            xsum[bi] = s2 * (float)sm;
        }
    }
}
template __global__ void k_ink_nvx<6, true>(gp_rec const*, long const*, int, signed char const*, signed char const*,
                                            float const*);
template __global__ void k_ink_nvx<3, true>(gp_rec const*, long const*, int, signed char const*, signed char const*,
                                            float const*);
template __global__ void k_ink_nvx<6, false>(gp_rec const*, long const*, int, signed char const*, signed char const*,
                                             float const*);
template __global__ void k_ink_nvx<3, false>(gp_rec const*, long const*, int, signed char const*, signed char const*,
                                             float const*);

/* ---------- Fused NVFP4 Hot MoE (RECLANK_GPU_INK_NVX_FUSE=0 to disable) ----------
 * Replaces k_ink_nvx(dn=0) + k_ink_actq + k_ink_nvx(dn=2) with 2 low-register, zero-pb kernels:
 *   1. k_ink_nvx_gu_actq: 32 rows (2x16 groups) of gate + up in one block (4x fewer x loads,
 *      zero global gate/up writes), fused with exact X2 int16 quantization of moe_act(g, u)
 *      written at non-overlapping offset in g->kqx/kt_lo/xs.
 *   2. k_ink_nvx_dn: register-accumulated down projection (no pb[16*nb] smem or serial 36-step
 *      tail, <= 56 regs -> ~2x higher SM occupancy than k_ink_nvx<3, true>'s 94 regs) + ink_nvx_sum. */
int ink_nvx_fuse_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RECLANK_GPU_INK_NVX_FUSE");
        on = !(v && v[0] == '0');
    }
    return on;
}

static __device__ __forceinline__ void ink_nvx_ld(const uint8_t *blk, int rr, uint32_t *c, uint8_t *sc)
{
    #pragma unroll
    for (int st = 0; st < 8; ++st) {
        c[st] = *(const uint32_t *)(blk + 32 * st + 4 * rr);
    }
    sc[0] = blk[256 + rr];
    sc[1] = blk[272 + rr];
    sc[2] = blk[256 + rr + 8];
    sc[3] = blk[272 + rr + 8];
}

static __device__ __forceinline__ void ink_nvx_dot_sm(const uint32_t *c, const uint8_t *sc,
                                                      const int *xh_b, const int *xl_b, float xs,
                                                      float *fa, float *fb)
{
    int alo_h = 0, blo_h = 0, alo_l = 0, blo_l = 0;
    {
        const int4 xa = *(const int4 *)xh_b, la = *(const int4 *)xl_b;
        const int xv[4] = {xa.x, xa.y, xa.z, xa.w}, xlv[4] = {la.x, la.y, la.z, la.w};
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            const int w0 = (int)kt_e2m1x4(c[st]), w1 = (int)kt_e2m1x4(c[st] >> 4);
            alo_h = rc_dp4a(w0, xv[st], alo_h);
            blo_h = rc_dp4a(w1, xv[st], blo_h);
            alo_l = rc_dp4a(w0, xlv[st], alo_l);
            blo_l = rc_dp4a(w1, xlv[st], blo_l);
        }
    }
    const int alo = (alo_h << 7) + alo_l, blo = (blo_h << 7) + blo_l;
    int ahi_h = 0, bhi_h = 0, ahi_l = 0, bhi_l = 0;
    {
        const int4 xb = *(const int4 *)(xh_b + 4), lb = *(const int4 *)(xl_b + 4);
        const int xv[4] = {xb.x, xb.y, xb.z, xb.w}, xlv[4] = {lb.x, lb.y, lb.z, lb.w};
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            const int w0 = (int)kt_e2m1x4(c[4 + st]), w1 = (int)kt_e2m1x4(c[4 + st] >> 4);
            ahi_h = rc_dp4a(w0, xv[st], ahi_h);
            bhi_h = rc_dp4a(w1, xv[st], bhi_h);
            ahi_l = rc_dp4a(w0, xlv[st], ahi_l);
            bhi_l = rc_dp4a(w1, xlv[st], bhi_l);
        }
    }
    const int ahi = (ahi_h << 7) + ahi_l, bhi = (bhi_h << 7) + bhi_l;
    const float pa = fmaf((float)ahi, kq_e4m3s(sc[1]), __fmul_rn((float)alo, kq_e4m3s(sc[0])));
    const float pb8 = fmaf((float)bhi, kq_e4m3s(sc[3]), __fmul_rn((float)blo, kq_e4m3s(sc[2])));
    *fa = fmaf(pa, xs, *fa);
    *fb = fmaf(pb8, xs, *fb);
}

static __device__ __forceinline__ float ink_bq_sum(float v)
{
    v += __shfl_xor_sync(RC_FULL_MASK, v, 8);
    v += __shfl_xor_sync(RC_FULL_MASK, v, 16);
    return v;
}

template <int KS>
__global__ void __launch_bounds__(32 * KS, 4)
k_ink_nvx_gu_actq(const gp_rec *r, const int64_t *e, int rot, const int8_t *xq, const int8_t *xl,
                  const float *xs, int8_t *qh_out, int8_t *ql_out, float *xs_out)
{
    PDL_START();
    extern __shared__ __align__(16) int sm[];
    __shared__ float red[KS][64];
    __shared__ float g32[32], u32[32];
    const int grp0 = blockIdx.x * 2, j = blockIdx.y;
    const int slot = kqh_slot(r, e, j), zc = slot < 0 && kqh_zc(r, e, j);
    if (slot < 0 && !zc) {
        return;
    }
    const int inner = DI(12), hidden = DI(13), k = DI(11);
    const int nb = hidden >> 5;
    int *xh_s = sm, *xl_s = sm + 8 * nb;
    float *xs_s = (float *)(sm + 16 * nb);
    const size_t x0 = (size_t)(j / k) * hidden;
    for (int i = threadIdx.x; i < hidden / 4; i += 32 * KS) {
        xh_s[i] = *(const int *)(xq + x0 + 4 * (size_t)i);
        xl_s[i] = *(const int *)(xl + x0 + 4 * (size_t)i);
    }
    for (int i = threadIdx.x; i < nb; i += 32 * KS) {
        xs_s[i] = xs[x0 / 32 + i];
    }
    const size_t rb = kq_row_bytes(KQ_NVX, hidden);
    const uint8_t *wg_b, *wu_b;
    if (zc) {
        const size_t ex = (size_t)DP(const int, 2)[j];
        const int64_t *zt = DP(const int64_t, 23);
        wg_b = (const uint8_t *)(intptr_t)zt[0] + ex * inner * rb;
        wu_b = (const uint8_t *)(intptr_t)zt[1] + ex * inner * rb;
    } else {
        wg_b = kqh_wslot(r, e, slot, 0, (size_t)inner * rb);
        wu_b = kqh_wslot(r, e, slot, 1, (size_t)inner * rb);
    }
    const uint8_t *wg0 = wg_b + (size_t)16 * grp0 * rb;
    const uint8_t *wg1 = wg0 + (size_t)16 * rb;
    const uint8_t *wu0 = wu_b + (size_t)16 * grp0 * rb;
    const uint8_t *wu1 = wu0 + (size_t)16 * rb;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, rr = lane & 7, bq = lane >> 3;
    uint32_t cA[8], cB[8];
    uint8_t sA[4], sB[4];
    const int b_init = warp * 4 + bq;
    if (b_init < nb) {
        const size_t bo = 16 + (size_t)b_init * KQ_NVX_BB;
        ink_nvx_ld(wg0 + bo, rr, cA, sA);
        ink_nvx_ld(wu0 + bo, rr, cB, sB);
    }
    __syncthreads();
    float fg0a = 0.f, fg0b = 0.f, fu0a = 0.f, fu0b = 0.f;
    float fg1a = 0.f, fg1b = 0.f, fu1a = 0.f, fu1b = 0.f;
    for (int b0 = warp * 4; b0 < nb; b0 += KS * 4) {
        const int b = b0 + bq;
        if (b < nb) {
            const int *xh_b = xh_s + 8 * b, *xl_b = xl_s + 8 * b;
            const float xsc = xs_s[b];
            const size_t bo = 16 + (size_t)b * KQ_NVX_BB;
            const int b_nxt = b + KS * 4;
            const size_t bo_nxt = 16 + (size_t)b_nxt * KQ_NVX_BB;
            ink_nvx_dot_sm(cA, sA, xh_b, xl_b, xsc, &fg0a, &fg0b);
            ink_nvx_ld(wg1 + bo, rr, cA, sA);
            ink_nvx_dot_sm(cB, sB, xh_b, xl_b, xsc, &fu0a, &fu0b);
            ink_nvx_ld(wu1 + bo, rr, cB, sB);
            ink_nvx_dot_sm(cA, sA, xh_b, xl_b, xsc, &fg1a, &fg1b);
            if (b_nxt < nb) {
                ink_nvx_ld(wg0 + bo_nxt, rr, cA, sA);
            }
            ink_nvx_dot_sm(cB, sB, xh_b, xl_b, xsc, &fu1a, &fu1b);
            if (b_nxt < nb) {
                ink_nvx_ld(wu0 + bo_nxt, rr, cB, sB);
            }
        }
    }
    fg0a = ink_bq_sum(fg0a), fg0b = ink_bq_sum(fg0b);
    fg1a = ink_bq_sum(fg1a), fg1b = ink_bq_sum(fg1b);
    fu0a = ink_bq_sum(fu0a), fu0b = ink_bq_sum(fu0b);
    fu1a = ink_bq_sum(fu1a), fu1b = ink_bq_sum(fu1b);
    if (bq == 0) {
        red[warp][0 + rr] = fg0a, red[warp][8 + rr] = fg0b;
        red[warp][16 + rr] = fg1a, red[warp][24 + rr] = fg1b;
        red[warp][32 + rr] = fu0a, red[warp][40 + rr] = fu0b;
        red[warp][48 + rr] = fu1a, red[warp][56 + rr] = fu1b;
    }
    __syncthreads();
    if (threadIdx.x < 64) {
        float f = 0.f;
        #pragma unroll
        for (int w = 0; w < KS; ++w) {
            f += red[w][threadIdx.x];
        }
        const uint8_t *wsrc = threadIdx.x < 16 ? wg0 : threadIdx.x < 32 ? wg1 : threadIdx.x < 48 ? wu0 : wu1;
        f = __fmul_rn(f, __fmul_rn(128.f, *(const float *)wsrc));
        if (threadIdx.x < 32) {
            g32[threadIdx.x] = f;
        } else {
            u32[threadIdx.x - 32] = f;
        }
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        const float a = moe_act(g32[lane], u32[lane], rot);
        float m = fabsf(a);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(RC_FULL_MASK, m, o));
        }
        const float s2 = __fdiv_rn(m, (float)X2_QMAX);
        const float iv = m > 0.f ? __fdiv_rn((float)X2_QMAX, m) : 0.f;
        const int q = min(X2_QMAX, max(-X2_QMAX, __float2int_rn(__fmul_rn(a, iv))));
        const int h = (q + 64) >> 7;
        const size_t bi = (size_t)j * (inner >> 5) + blockIdx.x;
        qh_out[bi * 32 + lane] = (signed char)h;
        ql_out[bi * 32 + lane] = (signed char)(q - 128 * h);
        if (lane == 0) {
            xs_out[bi] = s2;
        }
    }
}

template <int KS>
__global__ void __launch_bounds__(32 * KS, 8)
k_ink_nvx_dn(const gp_rec *r, const int64_t *e, int sum, const int8_t *xq, const int8_t *xl, const float *xs)
{
    PDL_START();
    extern __shared__ __align__(16) int sm[];
    __shared__ float red[KS][16];
    const int grp = blockIdx.x, j = blockIdx.y;
    const int slot = kqh_slot(r, e, j), zc = slot < 0 && kqh_zc(r, e, j);
    if (slot < 0 && !zc) {
        if (sum) {
            ink_nvx_sum(r, e, grp, j);
        }
        return;
    }
    const int inner = DI(12), hidden = DI(13), nb = inner >> 5;
    int *xh_s = sm, *xl_s = sm + 8 * nb;
    float *xs_s = (float *)(sm + 16 * nb);
    const size_t x0 = (size_t)j * inner;
    for (int i = threadIdx.x; i < inner / 4; i += 32 * KS) {
        xh_s[i] = *(const int *)(xq + x0 + 4 * (size_t)i);
        xl_s[i] = *(const int *)(xl + x0 + 4 * (size_t)i);
    }
    for (int i = threadIdx.x; i < nb; i += 32 * KS) {
        xs_s[i] = xs[x0 / 32 + i];
    }
    const size_t rb = kq_row_bytes(KQ_NVX, inner);
    const uint8_t *w;
    if (zc) {
        const size_t ex = (size_t)DP(const int, 2)[j];
        const int64_t *zt = DP(const int64_t, 23);
        w = (const uint8_t *)(intptr_t)zt[2] + ex * hidden * rb;
    } else {
        w = kqh_wslot(r, e, slot, 2, (size_t)hidden * rb);
    }
    const uint8_t *wg = w + (size_t)16 * grp * rb;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, rr = lane & 7, bq = lane >> 3;
    uint32_t cA[8], cB[8];
    uint8_t sA[4], sB[4];
    const int b_init = warp * 4 + bq;
    if (b_init < nb) {
        ink_nvx_ld(wg + 16 + (size_t)b_init * KQ_NVX_BB, rr, cA, sA);
    }
    __syncthreads();
    float fa = 0.f, fb = 0.f;
    for (int b0 = warp * 4; b0 < nb; b0 += KS * 4) {
        const int b = b0 + bq;
        if (b < nb) {
            const int b_nxt = b + KS * 4;
            if (b_nxt < nb) {
                ink_nvx_ld(wg + 16 + (size_t)b_nxt * KQ_NVX_BB, rr, cB, sB);
            }
            ink_nvx_dot_sm(cA, sA, xh_s + 8 * b, xl_s + 8 * b, xs_s[b], &fa, &fb);
            if (b_nxt < nb) {
                #pragma unroll
                for (int st = 0; st < 8; ++st) {
                    cA[st] = cB[st];
                }
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    sA[q] = sB[q];
                }
            }
        }
    }
    fa = ink_bq_sum(fa), fb = ink_bq_sum(fb);
    if (bq == 0) {
        red[warp][rr] = fa;
        red[warp][rr + 8] = fb;
    }
    __syncthreads();
    if (threadIdx.x < 16) {
        float f = 0.f;
        #pragma unroll
        for (int w2 = 0; w2 < KS; ++w2) {
            f += red[w2][threadIdx.x];
        }
        f = __fmul_rn(f, __fmul_rn(128.f, *(const float *)wg));
        DP(float, 9)[(size_t)j * hidden + 16 * grp + threadIdx.x] = f;
    }
    if (sum) {
        ink_nvx_sum(r, e, grp, j);
    }
}

void ink_nvx_fuse_launch(const gp_rec *dr, const int64_t *denv, int rot, int dsum, unsigned tk,
                         int64_t inner, int64_t hidden, int8_t *kqx, int8_t *kqx_lo, float *xs,
                         size_t act_off, cudaStream_t s)
{
    k_ink_nvx_gu_actq<6><<<dim3((unsigned)(inner / 32), tk), 32 * 6, (size_t)(hidden / 32) * 68, s>>>(
        dr, denv, rot, kqx, kqx_lo, xs, kqx + act_off, kqx_lo + act_off, xs + act_off / 32);
    k_ink_nvx_dn<3><<<dim3((unsigned)(hidden / 16), tk), 32 * 3, (size_t)(inner / 32) * 68, s>>>(
        dr, denv, dsum, kqx + act_off, kqx_lo + act_off, xs + act_off / 32);
}

/* 4 E4M3 codes of q to floats times 2^-8 (exact): each code's sign to the half's, its 7 bits of exponent and
 * mantissa to the half's exponent and mantissa (E4M3's bias 7, the half's 15; the subnormals too) */
__device__ __forceinline__ void ink_e4m3x4(uint32_t q, float *v)
{
    const uint32_t lo = __byte_perm(q, 0u, 0x4140u), hi = __byte_perm(q, 0u, 0x4342u);
    const uint32_t hl = ((lo << 8) & 0x80008000u) | ((lo << 7) & 0x3F803F80u);
    const uint32_t hh = ((hi << 8) & 0x80008000u) | ((hi << 7) & 0x3F803F80u);
    const float2 a = __half22float2(*(const __half2 *)&hl), b = __half22float2(*(const __half2 *)&hh);
    v[0] = a.x, v[1] = a.y, v[2] = b.x, v[3] = b.y;
}

/* GP_KQ_HOT_MOE's KQ_MXF8 products of a step's routed pairs (Inkling's layers 20-23; k_kqh_gu and k_kqh_dn's
 * kq_row: x in bfloat16 values, each lane's 16 codes a load, their sum times the 2^(s - 127) of their 32), with x
 * rounded once into shared memory, the codes by ink_e4m3x4, R rows a warp at once. dn 0: gate and up
 * (blockIdx.z), 1: down. A block of 4 warps; the sums in this kernel's order (not kq_row's bits). */
template <int R>
__global__ void __launch_bounds__(128) k_ink_mxf8(const gp_rec *r, const int64_t *e, int dn)
{
    PDL_START();
    extern __shared__ __align__(16) float ink_mx_x[];
    const int j = blockIdx.y, up = blockIdx.z;
    const int slot = kqh_slot(r, e, j);
    if (slot < 0) {
        return;
    }
    const int inner = DI(12), hidden = DI(13), k = DI(11);
    const int cols = dn ? inner : hidden, rows = dn ? hidden : inner;
    const size_t rb = kq_row_bytes(KQ_MXF8, cols);
    const uint8_t *w = dn ? kqh_wslot(r, e, slot, 2, (size_t)hidden * rb) : kqh_wslot(r, e, slot, up, (size_t)inner * rb);
    const float *x = dn ? DP(const float, 8) + (size_t)j * inner : DP(const float, 0) + (size_t)(j / k) * hidden;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        ink_mx_x[c] = rc_bf16r_k(kq_ldca(x + c));
    }
    __syncthreads();
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int row0 = (blockIdx.x * 4 + warp) * R;
    float sum[R];
    #pragma unroll
    for (int i = 0; i < R; ++i) {
        sum[i] = 0.f;
    }
    for (int c = 16 * lane; c < cols; c += 512) {
        const float4 *x4 = (const float4 *)(ink_mx_x + c);
        const float4 xa = x4[0], xb = x4[1], xc = x4[2], xd = x4[3];
        const float xv[16] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w,
                              xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w};
        uint4 q[R];
        uint8_t sc[R];
        #pragma unroll
        for (int i = 0; i < R; ++i) {
            const uint8_t *wr = w + (size_t)min(row0 + i, rows - 1) * rb;
            q[i] = kq_ldw16(wr + c);
            sc[i] = (uint8_t)kq_ldw1(wr + cols + c / 32);
        }
        #pragma unroll
        for (int i = 0; i < R; ++i) {
            const uint32_t qq[4] = {q[i].x, q[i].y, q[i].z, q[i].w};
            float acc = 0.f;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float v[4];
                ink_e4m3x4(qq[u], v);
                acc = fmaf(v[0], xv[4 * u], acc);
                acc = fmaf(v[1], xv[4 * u + 1], acc);
                acc = fmaf(v[2], xv[4 * u + 2], acc);
                acc = fmaf(v[3], xv[4 * u + 3], acc);
            }
            /* (2^(s - 127) of the 32, times the 2^8 of ink_e4m3x4) */
            sum[i] = fmaf(acc, __int_as_float((int)sc[i] << 23) * 256.f, sum[i]);
        }
    }
    #pragma unroll
    for (int i = 0; i < R; ++i) {
        float v = sum[i];
        for (int o = 16; o > 0; o >>= 1) {
            v += __shfl_xor_sync(RC_FULL_MASK, v, o);
        }
        if (lane == 0 && row0 + i < rows) {
            if (dn) {
                DP(float, 9)[(size_t)j * hidden + row0 + i] = v;
            } else {
                DP(float, 7)[(size_t)j * 2 * inner + up * inner + row0 + i] = v;
            }
        }
    }
}
template __global__ void k_ink_mxf8<4>(gp_rec const*, long const*, int);

/* ---------- Fused MXFP8 Hot MoE (RECLANK_GPU_INK_MXF8_FUSE=0 to disable) ----------
 * 1. k_ink_mxf8_gu_act<2>: 2 gate + 2 up rows/warp (8 output rows/block), halving x staging &
 *    smem x reads, fusing moe_act directly to act2 (eliminates k_kqh_act + global act buffer).
 * 2. k_ink_mxf8_dn<4>: 16 output rows/block (4 rows/warp), fused with ink_nvx_sum (eliminates k_kqh_sum). */
int ink_mxf8_fuse_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RECLANK_GPU_INK_MXF8_FUSE");
        on = !(v && v[0] == '0');
    }
    return on;
}

template <int R>
__global__ void __launch_bounds__(128)
k_ink_mxf8_gu_act(const gp_rec *r, const int64_t *e, int rot)
{
    PDL_START();
    extern __shared__ __align__(16) float ink_mx_x[];
    const int j = blockIdx.y;
    const int slot = kqh_slot(r, e, j);
    if (slot < 0) {
        return;
    }
    const int inner = DI(12), hidden = DI(13), k = DI(11);
    const size_t rb = kq_row_bytes(KQ_MXF8, hidden);
    const uint8_t *wg = kqh_wslot(r, e, slot, 0, (size_t)inner * rb);
    const uint8_t *wu = kqh_wslot(r, e, slot, 1, (size_t)inner * rb);
    const float *x = DP(const float, 0) + (size_t)(j / k) * hidden;
    for (int c4 = threadIdx.x; c4 < hidden / 4; c4 += 128) {
        const float4 v = ((const float4 *)x)[c4];
        ((float4 *)ink_mx_x)[c4] = make_float4(rc_bf16r_k(v.x), rc_bf16r_k(v.y), rc_bf16r_k(v.z), rc_bf16r_k(v.w));
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row0 = (blockIdx.x * 4 + warp) * R;
    float sg[R], su[R];
    #pragma unroll
    for (int i = 0; i < R; ++i) {
        sg[i] = 0.f;
        su[i] = 0.f;
    }
    for (int c = 16 * lane; c < hidden; c += 512) {
        const float4 *x4 = (const float4 *)(ink_mx_x + c);
        const float4 xa = x4[0], xb = x4[1], xc = x4[2], xd = x4[3];
        const float xv[16] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w,
                              xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w};
        uint4 qg[R], qu[R];
        uint8_t scg[R], scu[R];
        #pragma unroll
        for (int i = 0; i < R; ++i) {
            const size_t ro = (size_t)min(row0 + i, inner - 1) * rb;
            const uint8_t *rg = wg + ro, *ru = wu + ro;
            qg[i] = *(const uint4 *)(rg + c);
            scg[i] = rg[hidden + (c >> 5)];
            qu[i] = *(const uint4 *)(ru + c);
            scu[i] = ru[hidden + (c >> 5)];
        }
        #pragma unroll
        for (int i = 0; i < R; ++i) {
            const uint32_t gg[4] = {qg[i].x, qg[i].y, qg[i].z, qg[i].w};
            float acc = 0.f;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float v[4];
                ink_e4m3x4(gg[u], v);
                acc = fmaf(v[0], xv[4 * u], acc);
                acc = fmaf(v[1], xv[4 * u + 1], acc);
                acc = fmaf(v[2], xv[4 * u + 2], acc);
                acc = fmaf(v[3], xv[4 * u + 3], acc);
            }
            sg[i] = fmaf(acc, __int_as_float((int)scg[i] << 23) * 256.f, sg[i]);
            const uint32_t uu[4] = {qu[i].x, qu[i].y, qu[i].z, qu[i].w};
            float accu = 0.f;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float v[4];
                ink_e4m3x4(uu[u], v);
                accu = fmaf(v[0], xv[4 * u], accu);
                accu = fmaf(v[1], xv[4 * u + 1], accu);
                accu = fmaf(v[2], xv[4 * u + 2], accu);
                accu = fmaf(v[3], xv[4 * u + 3], accu);
            }
            su[i] = fmaf(accu, __int_as_float((int)scu[i] << 23) * 256.f, su[i]);
        }
    }
    #pragma unroll
    for (int i = 0; i < R; ++i) {
        float vg = sg[i], vu = su[i];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            vg += __shfl_xor_sync(RC_FULL_MASK, vg, o);
            vu += __shfl_xor_sync(RC_FULL_MASK, vu, o);
        }
        if (lane == 0 && row0 + i < inner) {
            DP(float, 8)[(size_t)j * inner + row0 + i] = moe_act(vg, vu, rot);
        }
    }
}

template <int R>
__global__ void __launch_bounds__(128)
k_ink_mxf8_dn(const gp_rec *r, const int64_t *e, int sum)
{
    PDL_START();
    extern __shared__ __align__(16) float ink_mx_x[];
    const int grp = blockIdx.x, j = blockIdx.y;
    const int slot = kqh_slot(r, e, j);
    if (slot < 0) {
        if (sum) {
            ink_nvx_sum(r, e, grp, j);
        }
        return;
    }
    const int inner = DI(12), hidden = DI(13);
    const size_t rb = kq_row_bytes(KQ_MXF8, inner);
    const uint8_t *w = kqh_wslot(r, e, slot, 2, (size_t)hidden * rb);
    const float *x = DP(const float, 8) + (size_t)j * inner;
    for (int c4 = threadIdx.x; c4 < inner / 4; c4 += 128) {
        const float4 v = ((const float4 *)x)[c4];
        ((float4 *)ink_mx_x)[c4] = make_float4(rc_bf16r_k(v.x), rc_bf16r_k(v.y), rc_bf16r_k(v.z), rc_bf16r_k(v.w));
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row0 = (grp * 4 + warp) * R;
    float acc_r[R];
    #pragma unroll
    for (int i = 0; i < R; ++i) {
        acc_r[i] = 0.f;
    }
    for (int c = 16 * lane; c < inner; c += 512) {
        const float4 *x4 = (const float4 *)(ink_mx_x + c);
        const float4 xa = x4[0], xb = x4[1], xc = x4[2], xd = x4[3];
        const float xv[16] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w,
                              xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w};
        uint4 q[R];
        uint8_t sc[R];
        #pragma unroll
        for (int i = 0; i < R; ++i) {
            const uint8_t *wr = w + (size_t)min(row0 + i, hidden - 1) * rb;
            q[i] = *(const uint4 *)(wr + c);
            sc[i] = wr[inner + (c >> 5)];
        }
        #pragma unroll
        for (int i = 0; i < R; ++i) {
            const uint32_t qq[4] = {q[i].x, q[i].y, q[i].z, q[i].w};
            float acc = 0.f;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float v[4];
                ink_e4m3x4(qq[u], v);
                acc = fmaf(v[0], xv[4 * u], acc);
                acc = fmaf(v[1], xv[4 * u + 1], acc);
                acc = fmaf(v[2], xv[4 * u + 2], acc);
                acc = fmaf(v[3], xv[4 * u + 3], acc);
            }
            acc_r[i] = fmaf(acc, __int_as_float((int)sc[i] << 23) * 256.f, acc_r[i]);
        }
    }
    #pragma unroll
    for (int i = 0; i < R; ++i) {
        float v = acc_r[i];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            v += __shfl_xor_sync(RC_FULL_MASK, v, o);
        }
        if (lane == 0 && row0 + i < hidden) {
            DP(float, 9)[(size_t)j * hidden + row0 + i] = v;
        }
    }
    if (sum) {
        ink_nvx_sum(r, e, grp, j);
    }
}

void ink_mxf8_fuse_launch(const gp_rec *dr, const int64_t *denv, int rot, int dsum, unsigned tk,
                          int64_t inner, int64_t hidden, cudaStream_t s)
{
    k_ink_mxf8_gu_act<2><<<dim3((unsigned)cdiv(inner, 8), tk), 128, (size_t)hidden * 4, s>>>(dr, denv, rot);
    k_ink_mxf8_dn<4><<<dim3((unsigned)cdiv(hidden, 16), tk), 128, (size_t)inner * 4, s>>>(dr, denv, dsum);
}

/* n consecutive GP_KQ_LINEAR records of KQ_BF12 rows of one token, few and long (the message gates' downs: 64 x
 * 4608; the runner's ink_down_batch), in one launch: a block INK_DN_R rows of a record, its warp w the columns
 * 512 w .. 512 w + 511 of them (kq_bf12_row's part w of nw), the warps' sums added in order. */
__global__ void __launch_bounds__(32 * INK_DN_W) k_ink_down_n(const gp_rec *r0, const int64_t *e, int n)
{
    PDL_START();
    int b = blockIdx.x;
    const gp_rec *r = r0;
    for (int k = 0; k < n; ++k) {
        const int nb = (int)((di(r0 + k, e, 6) + INK_DN_R - 1) / INK_DN_R);
        if (b < nb) {
            r = r0 + k;
            break;
        }
        b -= nb;
    }
    const int rows = DI(6), cols = DI(7), nw = blockDim.x / 32, w = threadIdx.x / 32, lane = threadIdx.x % 32;
    const uint8_t *wt = DP(const uint8_t, 4);
    const float *x = DP(const float, 3);
    float *out = DP(float, 9);
    const size_t rb = kq_row_bytes(KQ_BF12, cols);
    __shared__ float red[INK_DN_W][INK_DN_R];
    /* (kq_bf12_row's part w, nw parts covering the row: one 16 values a lane; the rows' loads all first) */
    float sm[INK_DN_R];
    const int c = 16 * lane + 512 * w, h = lane & 1;
    uint4 L[INK_DN_R], H[INK_DN_R];
    int E[INK_DN_R];
    #pragma unroll
    for (int i = 0; i < INK_DN_R; ++i) {
        sm[i] = 0.f;
        const int row = min(b * INK_DN_R + i, rows - 1);
        const uint8_t *wr = wt + (size_t)row * rb;
        if (c < cols) {
            L[i] = kq_ldw16(wr + c);
            H[i] = kq_ldw16(wr + cols + 16 * (c >> 5));
            E[i] = kq_ldw1(wr + cols + cols / 2 + (c >> 5));
        }
    }
    if (c < cols) {
        #pragma unroll
        for (int i = 0; i < INK_DN_R; ++i) {
            uint32_t pw[8];
            kq_bf12_dec16(L[i], H[i], E[i], h, pw);
            kq_bf12_fma16<1>(pw, x, cols, c, 1, &sm[i]);
        }
    }
    #pragma unroll
    for (int i = 0; i < INK_DN_R; ++i) {
        float v = sm[i];
        for (int o = 16; o > 0; o >>= 1) {
            v += __shfl_xor_sync(RC_FULL_MASK, v, o);
        }
        if (lane == 0) {
            red[w][i] = v;
        }
    }
    __syncthreads();
    if (threadIdx.x < INK_DN_R) {
        const int row = b * INK_DN_R + threadIdx.x;
        float v = 0.f;
        for (int k = 0; k < nw; ++k) {
            v += red[k][threadIdx.x];
        }
        if (row < rows) {
            out[row] = v;
        }
    }
}

/* Multi-token version of k_ink_down_n for verify groups (t = 2..4): reads each BF12 weight row ONCE
 * across all t tokens and parallelizes across 512-col warp splits (9 warps for cols=4608). */
template <int NT>
__global__ void __launch_bounds__(32 * INK_DN_W)
k_ink_down_nt(const gp_rec *r0, const int64_t *e, int n)
{
    PDL_START();
    int b = blockIdx.x;
    const gp_rec *r = r0;
    for (int k = 0; k < n; ++k) {
        const int nb = (int)((di(r0 + k, e, 6) + INK_DN_R - 1) / INK_DN_R);
        if (b < nb) {
            r = r0 + k;
            break;
        }
        b -= nb;
    }
    const int rows = DI(6), cols = DI(7), t = DI(8);
    const int nw = blockDim.x / 32, w = threadIdx.x / 32, lane = threadIdx.x % 32;
    const uint8_t *wt = DP(const uint8_t, 4);
    const float *x = DP(const float, 3);
    float *out = DP(float, 9);
    const size_t rb = kq_row_bytes(KQ_BF12, cols);
    __shared__ float red[INK_DN_W][INK_DN_R][NT];
    float sm[INK_DN_R][NT];
    const int c = 16 * lane + 512 * w, h = lane & 1;
    uint4 L[INK_DN_R], H[INK_DN_R];
    int E[INK_DN_R];
    #pragma unroll
    for (int i = 0; i < INK_DN_R; ++i) {
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            sm[i][j] = 0.f;
        }
        const int row = min(b * INK_DN_R + i, rows - 1);
        const uint8_t *wr = wt + (size_t)row * rb;
        if (c < cols) {
            L[i] = kq_ldw16(wr + c);
            H[i] = kq_ldw16(wr + cols + 16 * (c >> 5));
            E[i] = kq_ldw1(wr + cols + cols / 2 + (c >> 5));
        }
    }
    if (c < cols) {
        #pragma unroll
        for (int i = 0; i < INK_DN_R; ++i) {
            uint32_t pw[8];
            kq_bf12_dec16(L[i], H[i], E[i], h, pw);
            kq_bf12_fma16<NT>(pw, x, cols, c, t, sm[i]);
        }
    }
    #pragma unroll
    for (int i = 0; i < INK_DN_R; ++i) {
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            float v = sm[i][j];
            for (int o = 16; o > 0; o >>= 1) {
                v += __shfl_xor_sync(RC_FULL_MASK, v, o);
            }
            if (lane == 0) {
                red[w][i][j] = v;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < INK_DN_R * NT) {
        const int i = threadIdx.x / NT, j = threadIdx.x % NT;
        const int row = b * INK_DN_R + i;
        if (row < rows && j < t) {
            float v = 0.f;
            for (int k = 0; k < nw; ++k) {
                v += red[k][i][j];
            }
            out[(size_t)j * rows + row] = v;
        }
    }
}

void ink_down_nt_launch(const gp_rec *dr, const int64_t *denv, int n, int t, unsigned db, unsigned dw, cudaStream_t s)
{
    if (t <= 1) {
        k_ink_down_n<<<db, 32 * dw, 0, s>>>(dr, denv, n);
    } else if (t <= 2) {
        k_ink_down_nt<2><<<db, 32 * dw, 0, s>>>(dr, denv, n);
    } else {
        k_ink_down_nt<4><<<db, 32 * dw, 0, s>>>(dr, denv, n);
    }
}

/* GP_KQ_GROUP_MOE's KQ_NVX experts of a prompt's group (Inkling's: no shared expert) on the tensor cores with x
 * in its int16 form (k_quant_x2's two planes: xq the hi, xl the lo; kt_tile X2, two stages: 76 KB), as
 * k_qmoe_gu_tc (DN 0: gate and up of the tokens' rows) and k_qmoe_dn_tc (DN 1: down of the pairs' act rows) */
template <int DN>
__global__ void __launch_bounds__(256) k_ink_qmoe_x2(const gp_rec *r, const int64_t *e, const int8_t *xq,
                                                     const int8_t *xl, const float *xs, const float *xsum)
{
    PDL_START();
    extern __shared__ __align__(16) uint8_t ktsm[];
    qmoe_w w = qmoe_work(r, e);
    const int tile = blockIdx.y;
    if (tile >= DP(const int, 18)[0]) {
        return;
    }
    const int x = w.tiles[3 * tile], p0 = w.tiles[3 * tile + 1], n = w.tiles[3 * tile + 2];
    const int E = DI(5), hidden = DI(6), inner = DI(7);
    if (x >= E) {
        return;
    }
    if (DN == 0) {
        const int row0 = blockIdx.x * KT_BN, up = row0 >= inner;
        float *out = DP(float, 19) + (size_t)p0 * 2 * inner + (up ? inner : 0);
        const uint8_t *W = (const uint8_t *)(intptr_t)DP(const int64_t, up ? 9 : 8)[x];
        kt_tile<KT_NVX, 64, 2, 1, 0>(W, kq_row_bytes(DI(11), hidden), inner, row0 - (up ? inner : 0), hidden, xq, xs,
                                     xsum, w.ptok + p0, n, out, (size_t)2 * inner, ktsm, xl);
    } else {
        const size_t pr = (size_t)p0;
        const uint8_t *W = (const uint8_t *)(intptr_t)DP(const int64_t, 10)[x];
        kt_tile<KT_NVX, 64, 2, 1, 0>(W, kq_row_bytes(DI(12), inner), hidden, blockIdx.x * KT_BN, inner,
                                     xq + pr * inner, xs + pr * (inner / 32), xsum + pr * (inner / 32), NULL, n,
                                     DP(float, 21) + pr * hidden, (size_t)hidden, ktsm, xl + pr * inner);
    }
}
template __global__ void k_ink_qmoe_x2<0>(gp_rec const*, long const*, signed char const*, signed char const*,
                                          float const*, float const*);
template __global__ void k_ink_qmoe_x2<1>(gp_rec const*, long const*, signed char const*, signed char const*,
                                          float const*, float const*);

/* float32 x to fp16 hi and lo parts (hi + lo: about 21 bits of x) */
__device__ __forceinline__ void ink_h2split(float x, __half *hi, __half *lo)
{
    *hi = __float2half_rn(x);
    *lo = __float2half_rn(x - __half2float(*hi));
}

/* GP_INK_ATTN of a prompt's group (t > INK_AT_TMAX; no bidir, no anchor; hd 128, dr 16) on the tensor cores,
 * FlashAttention-2 of mma.sync m16n8k16 (fp16 operands, float32 sums): a block a (head, INK_TC_Q queries), a warp
 * 16 of them (Q in its registers as fp16), the keys in tiles of INK_TC_K (from the visit's fp16 cache; ring, window,
 * causal). Each warp's relative bias of its rows at the tile's distances (rs . proj[:, d]) on the tensor cores too,
 * rs and proj each as fp16 hi and lo parts (hi hi + hi lo + lo hi: ~21 bits), to shared memory; then the scores
 * s scale + bias (d < ext), the online softmax, P (fp16) V; the sink at the end. */
__global__ void __launch_bounds__(128, 2) k_ink_attn_tc(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    constexpr int A_QT = INK_TC_Q, A_KT = INK_TC_K, A_HD = 128, A_DR = 16, A_LD = A_HD + 8, A_VLD = A_KT + 8;
    constexpr int A_NU = 16 + A_KT - 1 + 1;              /* a warp's distances: 16 rows x A_KT keys */
    constexpr int A_NUT = (A_NU + 7) / 8;                /* their n-tiles */
    constexpr int A_NB = A_QT + A_KT;                      /* the block's distances (staged proj) */
    __shared__ __align__(16) __half ks[A_KT * A_LD];
    __shared__ __align__(16) __half vt[A_HD * A_VLD];
    __shared__ __align__(16) __half pbh[A_NB * A_DR], pbl[A_NB * A_DR];
    __shared__ float bw[A_QT / 16][16][A_NUT * 8];
    const int h = blockIdx.x, q0 = blockIdx.y * A_QT;
    const int t = DI(8), nh = DI(9), nkv = DI(10), ext = DI(13), win = DI(14);
    const float scale = df(r, e, 15);
    const int64_t pos = di(r, e, 6);
    const int64_t ring = r->tag[16] == GP_T_NONE ? 0 : di(r, e, 16);
    const float *Q = DP(const float, 0), *RS = DP(const float, 1), *proj = DP(const float, 4);
    const float *SINK = DP(const float, 5);
    const __half *K = DP(const __half, 2), *V = DP(const __half, 3);
    float *out = DP(float, 7);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, c = lane % 4;
    const int kvh = h / (nh / nkv);
    const size_t kst = (size_t)nkv * A_HD;
    const int ja = q0 + warp * 16 + g, jb = ja + 8;          /* the rows of the lane */
    const bool la = ja < t, lb = jb < t;
    const int64_t pa = pos + ja, pb = pos + jb;
    /* Q of the warp's 16 rows as the A fragments of the 8 steps of 16 dims */
    uint32_t qa[8][4];
    {
        const float *qra = Q + (size_t)(la ? ja : 0) * nh * A_HD + (size_t)h * A_HD;
        const float *qrb = Q + (size_t)(lb ? jb : 0) * nh * A_HD + (size_t)h * A_HD;
        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int d0 = kk * 16 + 2 * c;
            __half2 v;
            v = __floats2half2_rn(la ? qra[d0] : 0.f, la ? qra[d0 + 1] : 0.f);
            qa[kk][0] = *(uint32_t *)&v;
            v = __floats2half2_rn(lb ? qrb[d0] : 0.f, lb ? qrb[d0 + 1] : 0.f);
            qa[kk][1] = *(uint32_t *)&v;
            v = __floats2half2_rn(la ? qra[d0 + 8] : 0.f, la ? qra[d0 + 9] : 0.f);
            qa[kk][2] = *(uint32_t *)&v;
            v = __floats2half2_rn(lb ? qrb[d0 + 8] : 0.f, lb ? qrb[d0 + 9] : 0.f);
            qa[kk][3] = *(uint32_t *)&v;
        }
    }
    /* rs of the rows (dr 16: one step) as hi and lo A fragments */
    uint32_t rh[4], rl[4];
    {
        const float *ra = RS + (size_t)(la ? ja : 0) * nh * A_DR + (size_t)h * A_DR;
        const float *rb = RS + (size_t)(lb ? jb : 0) * nh * A_DR + (size_t)h * A_DR;
        const float vals[4][2] = {{la ? ra[2 * c] : 0.f, la ? ra[2 * c + 1] : 0.f},
                                  {lb ? rb[2 * c] : 0.f, lb ? rb[2 * c + 1] : 0.f},
                                  {la ? ra[2 * c + 8] : 0.f, la ? ra[2 * c + 9] : 0.f},
                                  {lb ? rb[2 * c + 8] : 0.f, lb ? rb[2 * c + 9] : 0.f}};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            __half h0, l0, h1, l1;
            ink_h2split(vals[i][0], &h0, &l0);
            ink_h2split(vals[i][1], &h1, &l1);
            __half2 hh = __halves2half2(h0, h1), ll = __halves2half2(l0, l1);
            rh[i] = *(uint32_t *)&hh;
            rl[i] = *(uint32_t *)&ll;
        }
    }
    /* the keys of the block: up to its last row's position, from the window of its first */
    const int jl = min(t, q0 + A_QT) - 1;
    const int64_t khi = pos + jl;
    const int64_t klo = win > 0 ? max((int64_t)0, pos + q0 - win + 1) : 0;
    float o[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    }
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    for (int64_t k0 = klo; k0 <= khi; k0 += A_KT) {
        __syncthreads();
        /* K and V of the tile (V transposed), zeros past khi */
        for (int x = threadIdx.x; x < A_KT * (A_HD / 8); x += blockDim.x) {
            const int a = x / (A_HD / 8), d = (x % (A_HD / 8)) * 8;
            const int64_t kp = k0 + a;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u), vv = make_uint4(0u, 0u, 0u, 0u);
            if (kp <= khi) {
                const size_t o2 = (size_t)(ring > 0 ? kp % ring : kp) * kst + (size_t)kvh * A_HD + d;
                kv = *(const uint4 *)(K + o2);
                vv = *(const uint4 *)(V + o2);
            }
            *(uint4 *)&ks[a * A_LD + d] = kv;
            const __half *vh = (const __half *)&vv;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                vt[(d + u) * A_VLD + a] = vh[u];
            }
        }
        /* proj at the block's distances: u = d - dB, dB = pos + q0 - k0 - (A_KT - 1) */
        const int64_t dB = pos + q0 - k0 - (A_KT - 1);
        for (int x = threadIdx.x; x < A_NB * A_DR; x += blockDim.x) {
            const int u = x / A_DR, i = x % A_DR;
            const int64_t d = dB + u;
            const float v = d >= 0 && d < ext ? proj[(size_t)i * ext + d] : 0.f;
            ink_h2split(v, &pbh[x], &pbl[x]);
        }
        __syncthreads();
        /* S = Q K^T: 16 rows x A_KT keys */
        float sc[A_KT / 8][4];
        #pragma unroll
        for (int nt = 0; nt < A_KT / 8; ++nt) {
            sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                uint32_t b[2];
                b[0] = *(const uint32_t *)&ks[(nt * 8 + g) * A_LD + kk * 16 + 2 * c];
                b[1] = *(const uint32_t *)&ks[(nt * 8 + g) * A_LD + kk * 16 + 2 * c + 8];
                mma16816(sc[nt], qa[kk], b);
            }
        }
        /* the warp's bias: row r' (0..15), u' = r' - kc + A_KT - 1 (0 .. A_NU - 1) at the block's u = 16 warp + u' */
        #pragma unroll
        for (int nt = 0; nt < A_NUT; ++nt) {
            float bc[4] = {0.f, 0.f, 0.f, 0.f};
            const int u = warp * 16 + nt * 8 + g;
            uint32_t bh[2], bl[2];
            bh[0] = *(const uint32_t *)&pbh[u * A_DR + 2 * c];
            bh[1] = *(const uint32_t *)&pbh[u * A_DR + 2 * c + 8];
            bl[0] = *(const uint32_t *)&pbl[u * A_DR + 2 * c];
            bl[1] = *(const uint32_t *)&pbl[u * A_DR + 2 * c + 8];
            mma16816(bc, rh, bh);
            mma16816(bc, rh, bl);
            mma16816(bc, rl, bh);
            bw[warp][g][nt * 8 + 2 * c] = bc[0];
            bw[warp][g][nt * 8 + 2 * c + 1] = bc[1];
            bw[warp][g + 8][nt * 8 + 2 * c] = bc[2];
            bw[warp][g + 8][nt * 8 + 2 * c + 1] = bc[3];
        }
        __syncwarp();
        /* the scores, the masks, the online softmax */
        float mx0 = m0, mx1 = m1;
        #pragma unroll
        for (int nt = 0; nt < A_KT / 8; ++nt) {
            #pragma unroll
            for (int uu = 0; uu < 2; ++uu) {
                const int kc = nt * 8 + 2 * c + uu;
                const int64_t kp = k0 + kc;
                const bool ok0 = la && kp <= pa && (win == 0 || pa - kp < win);
                const bool ok1 = lb && kp <= pb && (win == 0 || pb - kp < win);
                sc[nt][uu] = ok0 ? sc[nt][uu] * scale + bw[warp][g][g - kc + A_KT - 1] : -INFINITY;
                sc[nt][2 + uu] = ok1 ? sc[nt][2 + uu] * scale + bw[warp][g + 8][g + 8 - kc + A_KT - 1] : -INFINITY;
                mx0 = fmaxf(mx0, sc[nt][uu]);
                mx1 = fmaxf(mx1, sc[nt][2 + uu]);
            }
        }
        #pragma unroll
        for (int off = 1; off < 4; off <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(RC_FULL_MASK, mx0, off));
            mx1 = fmaxf(mx1, __shfl_xor_sync(RC_FULL_MASK, mx1, off));
        }
        const float cr0 = mx0 == -INFINITY ? 1.f : expf(m0 - mx0), cr1 = mx1 == -INFINITY ? 1.f : expf(m1 - mx1);
        float ls0 = 0.f, ls1 = 0.f;
        uint32_t pa_[A_KT / 16][4];
        #pragma unroll
        for (int nt = 0; nt < A_KT / 8; ++nt) {
            const float e0 = sc[nt][0] == -INFINITY ? 0.f : expf(sc[nt][0] - mx0);
            const float e1 = sc[nt][1] == -INFINITY ? 0.f : expf(sc[nt][1] - mx0);
            const float e2 = sc[nt][2] == -INFINITY ? 0.f : expf(sc[nt][2] - mx1);
            const float e3 = sc[nt][3] == -INFINITY ? 0.f : expf(sc[nt][3] - mx1);
            ls0 += e0 + e1;
            ls1 += e2 + e3;
            __half2 h01 = __floats2half2_rn(e0, e1), h23 = __floats2half2_rn(e2, e3);
            pa_[nt / 2][(nt % 2) * 2 + 0] = *(uint32_t *)&h01;
            pa_[nt / 2][(nt % 2) * 2 + 1] = *(uint32_t *)&h23;
        }
        #pragma unroll
        for (int off = 1; off < 4; off <<= 1) {
            ls0 += __shfl_xor_sync(RC_FULL_MASK, ls0, off);
            ls1 += __shfl_xor_sync(RC_FULL_MASK, ls1, off);
        }
        l0 = l0 * cr0 + ls0;
        l1 = l1 * cr1 + ls1;
        m0 = mx0;
        m1 = mx1;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            o[nt][0] *= cr0;
            o[nt][1] *= cr0;
            o[nt][2] *= cr1;
            o[nt][3] *= cr1;
            #pragma unroll
            for (int ks2 = 0; ks2 < A_KT / 16; ++ks2) {
                const int d = nt * 8 + g;
                uint32_t b[2];
                b[0] = *(const uint32_t *)&vt[d * A_VLD + ks2 * 16 + 2 * c];
                b[1] = *(const uint32_t *)&vt[d * A_VLD + ks2 * 16 + 2 * c + 8];
                mma16816(o[nt], pa_[ks2], b);
            }
        }
        __syncwarp();
    }
    /* the sink: a logit with a zero value */
    const float sa = la ? SINK[(size_t)ja * nh + h] : 0.f, sb = lb ? SINK[(size_t)jb * nh + h] : 0.f;
    const float Ma = fmaxf(m0, sa), Mb = fmaxf(m1, sb);
    const float fa = m0 == -INFINITY ? 0.f : expf(m0 - Ma), fb = m1 == -INFINITY ? 0.f : expf(m1 - Mb);
    const float ia = 1.f / (l0 * fa + expf(sa - Ma)), ib = 1.f / (l1 * fb + expf(sb - Mb));
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        const int d = nt * 8 + 2 * c;
        if (la) {
            float *oa = out + (size_t)ja * nh * A_HD + (size_t)h * A_HD + d;
            oa[0] = o[nt][0] * fa * ia;
            oa[1] = o[nt][1] * fa * ia;
        }
        if (lb) {
            float *ob = out + (size_t)jb * nh * A_HD + (size_t)h * A_HD + d;
            ob[0] = o[nt][2] * fb * ib;
            ob[1] = o[nt][3] * fb * ib;
        }
    }
}

/* float32 to the bits of the nearest bfloat16 (ties to even; no NaN here) */
__device__ __forceinline__ uint16_t ink_bf16(float v)
{
    const uint32_t u = __float_as_uint(v);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ void ink_mma_bf16(float *c, const uint32_t *a, const uint32_t *b)
{
#if RC_SM80
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    __trap();
#endif
}

/* GP_KQ_GROUP_MOE's KQ_MXF8 experts of a prompt's group (Inkling's layers 20-23: no shared expert) on the
 * tensor cores in bfloat16: each E4M3 code times its 2^(s - 127) is a bfloat16 (exact), x as two bfloat16 planes
 * (hi + lo: ~16 bits, the float32 products' k_qmoe_gu read float32 x), float32 sums; as k_qmoe_gu (DN 0: gate and
 * up of the tokens' rows) and k_qmoe_dn (DN 1: down of the act rows), with the window (w0, wn) of the sort. A
 * block 64 pairs of a tile by 128 rows, 8 warps of 32 x 32, steps of 64 columns. */
template <int DN>
__global__ void __launch_bounds__(256) k_ink_qmoe_mx(const gp_rec *r, const int64_t *e, int w0, int wn)
{
    PDL_START();
    constexpr int MS = 64, NS_ = 128, KS = 64, ALD = KS + 8;
    __shared__ __align__(16) uint16_t ah[MS * ALD], al[MS * ALD], ws[NS_ * ALD];
    qmoe_w w = qmoe_work(r, e);
    const int tile = blockIdx.y;
    if (tile >= DP(const int, 18)[0]) {
        return;
    }
    const int x = w.tiles[3 * tile];
    int p0 = w.tiles[3 * tile + 1], n = w.tiles[3 * tile + 2];
    const int E = DI(5), hidden = DI(6), inner = DI(7);
    if (x >= E) {
        return;
    }
    if (wn > 0) {
        const int a = p0 > w0 ? p0 : w0, b = p0 + n < w0 + wn ? p0 + n : w0 + wn;
        if (a >= b) {
            return;
        }
        p0 = a;
        n = b - a;
    }
    const int cols = DN ? inner : hidden, rows = DN ? hidden : inner;
    const int row0g = blockIdx.x * NS_;
    const int up = DN ? 0 : row0g >= inner;
    const int row0 = DN ? row0g : row0g - (up ? inner : 0);
    const uint8_t *W = (const uint8_t *)(intptr_t)DP(const int64_t, DN ? 10 : (up ? 9 : 8))[x];
    const size_t rb = kq_row_bytes(KQ_MXF8, cols);
    const float *X = DN ? DP(const float, 20) : DP(const float, 0);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, c = lane % 4;
    const int wm = (warp / 4) * 32, wn_ = (warp % 4) * 32;
    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
        }
    }
    for (int k0 = 0; k0 < cols; k0 += KS) {
        __syncthreads();
        /* x of the pairs: rows of h by token (gate and up) or the act rows (down), as hi and lo planes */
        for (int q = threadIdx.x; q < MS * (KS / 4); q += blockDim.x) {
            const int m = q / (KS / 4), kk = (q % (KS / 4)) * 4;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (m < n && k0 + kk < cols) {
                const int p = p0 + m;
                const size_t xr = DN ? (size_t)(p - w0) * inner : (size_t)w.ptok[p] * hidden;
                v = *(const float4 *)(X + xr + k0 + kk);
            }
            const float vv[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint16_t hb = ink_bf16(vv[u]);
                ah[m * ALD + kk + u] = hb;
                al[m * ALD + kk + u] = ink_bf16(vv[u] - __uint_as_float((uint32_t)hb << 16));
            }
        }
        /* the rows' codes times their scales (bfloat16, exact): a thread 32 codes of a row */
        for (int q = threadIdx.x; q < NS_ * (KS / 32); q += blockDim.x) {
            const int nn = q / (KS / 32), b32 = (q % (KS / 32)) * 32;
            const int row = row0 + nn;
            uint4 c0 = make_uint4(0u, 0u, 0u, 0u), c1 = c0;
            float sc = 0.f;
            if (row < rows && k0 + b32 < cols) {
                const uint8_t *wr = W + (size_t)row * rb;
                c0 = *(const uint4 *)(wr + k0 + b32);
                c1 = *(const uint4 *)(wr + k0 + b32 + 16);
                sc = __int_as_float((int)wr[cols + (k0 + b32) / 32] << 23);
            }
            const uint8_t *cb0 = (const uint8_t *)&c0, *cb1 = (const uint8_t *)&c1;
            #pragma unroll
            for (int u = 0; u < 16; ++u) {
                ws[nn * ALD + b32 + u] = ink_bf16(kq_e4m3(cb0[u]) * sc);
                ws[nn * ALD + b32 + 16 + u] = ink_bf16(kq_e4m3(cb1[u]) * sc);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < KS; kk += 16) {
            uint32_t bf[4][2];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int nn = wn_ + j * 8 + g;
                bf[j][0] = *(const uint32_t *)&ws[nn * ALD + kk + 2 * c];
                bf[j][1] = *(const uint32_t *)&ws[nn * ALD + kk + 2 * c + 8];
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int r0 = wm + i * 16;
                uint32_t a[4], b2[4];
                a[0] = *(const uint32_t *)&ah[(r0 + g) * ALD + kk + 2 * c];
                a[1] = *(const uint32_t *)&ah[(r0 + g + 8) * ALD + kk + 2 * c];
                a[2] = *(const uint32_t *)&ah[(r0 + g) * ALD + kk + 2 * c + 8];
                a[3] = *(const uint32_t *)&ah[(r0 + g + 8) * ALD + kk + 2 * c + 8];
                b2[0] = *(const uint32_t *)&al[(r0 + g) * ALD + kk + 2 * c];
                b2[1] = *(const uint32_t *)&al[(r0 + g + 8) * ALD + kk + 2 * c];
                b2[2] = *(const uint32_t *)&al[(r0 + g) * ALD + kk + 2 * c + 8];
                b2[3] = *(const uint32_t *)&al[(r0 + g + 8) * ALD + kk + 2 * c + 8];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    ink_mma_bf16(acc[i][j], a, bf[j]);
                    ink_mma_bf16(acc[i][j], b2, bf[j]);
                }
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = row0 + wn_ + j * 8 + 2 * c;
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int m = wm + i * 16 + g + 8 * hh;
                if (m >= n) {
                    continue;
                }
                const size_t pr = (size_t)(p0 + m - w0);
                float *o = DN ? DP(float, 21) + pr * hidden : DP(float, 19) + pr * 2 * inner + (up ? inner : 0);
                if (col < rows) {
                    o[col] = acc[i][j][2 * hh];
                }
                if (col + 1 < rows) {
                    o[col + 1] = acc[i][j][2 * hh + 1];
                }
            }
        }
    }
}
template __global__ void k_ink_qmoe_mx<0>(gp_rec const*, long const*, int, int);
template __global__ void k_ink_qmoe_mx<1>(gp_rec const*, long const*, int, int);

/* Pascal (no tensor cores) float32 tiled GEMM for GP_KQ_GROUP_MOE KQ_MXF8 (Inkling layers 20-23):
 * 128 rows x BN pairs (BN 16/32 for tail tiles, 64 otherwise), 16 columns a step, double-buffered in
 * shared memory (25.6 KB -> 2 blocks/SM on sm_61), decoding 8 E4M3 codes/thread via ink_e4m3x4. */
template <int DN, int BN>
__device__ __forceinline__ void ink_qmoe_mx_f_tile(const gp_rec *r, const int64_t *e, const qmoe_w &w,
                                                   const uint8_t *W, size_t rb, int rows, int cols, int row0, int up,
                                                   int inner, int hidden, int p0, int n, int w0, float *sm)
{
    constexpr int BM = 128, BK = 16, WLD = BM + 4, XLD = BN + 4, KTN = BN / 16;
    float (*Ws)[BK][WLD] = (float (*)[BK][WLD])sm;
    float (*Xs)[BK][XLD] = (float (*)[BK][XLD])(sm + 2 * BK * WLD);
    const float *X = DN ? DP(const float, 20) : DP(const float, 0);
    const int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
    const int lr = tid % 128, lk = 8 * (tid / 128);
    const uint8_t *wrow = W + (size_t)(row0 + lr) * rb;
    const bool xact = tid < BN * 4;
    const int xr = tid % BN, xk = 4 * ((tid / BN) & 3);
    const float *xrow = NULL;
    if (xact && xr < n) {
        const int p = p0 + xr;
        xrow = X + (DN ? (size_t)(p - w0) * inner : (size_t)w.ptok[p] * hidden);
    }
    uint2 wq;
    uint8_t wsc = 0;
    float4 xv;
    auto load = [&](int k0) {
        wq = kq_ldcg((const uint2 *)(wrow + k0 + lk));
        wsc = kq_ldcg(wrow + cols + ((k0 + lk) >> 5));
        if (xact) {
            xv = xrow != NULL ? kq_ldx4((const float4 *)(xrow + k0 + xk)) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    auto store = [&](int buf) {
        float wv[8];
        ink_e4m3x4(wq.x, wv);
        ink_e4m3x4(wq.y, wv + 4);
        const float sc = __int_as_float((int)wsc << 23) * 256.f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            Ws[buf][lk + u][lr] = wv[u] * sc;
        }
        if (xact) {
            Xs[buf][xk + 0][xr] = xv.x;
            Xs[buf][xk + 1][xr] = xv.y;
            Xs[buf][xk + 2][xr] = xv.z;
            Xs[buf][xk + 3][xr] = xv.w;
        }
    };
    float acc[8][KTN];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        #pragma unroll
        for (int j = 0; j < KTN; ++j) {
            acc[i][j] = 0.f;
        }
    }
    load(0);
    store(0);
    __syncthreads();
    int buf = 0;
    for (int k0 = 0; k0 < cols; k0 += BK) {
        const bool more = k0 + BK < cols;
        if (more) {
            load(k0 + BK);
        }
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            const float4 a0 = *(const float4 *)&Ws[buf][kk][4 * ty], a1 = *(const float4 *)&Ws[buf][kk][64 + 4 * ty];
            const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            float b[KTN];
            if (KTN == 4) {
                const float4 b0 = *(const float4 *)&Xs[buf][kk][4 * tx];
                b[0] = b0.x; b[1] = b0.y; b[2] = b0.z; b[3] = b0.w;
            } else if (KTN == 2) {
                const float2 b0 = *(const float2 *)&Xs[buf][kk][2 * tx];
                b[0] = b0.x; b[1] = b0.y;
            } else {
                b[0] = Xs[buf][kk][tx];
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                #pragma unroll
                for (int j = 0; j < KTN; ++j) {
                    acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
                }
            }
        }
        if (more) {
            store(buf ^ 1);
            __syncthreads();
            buf ^= 1;
        }
    }
    #pragma unroll
    for (int j = 0; j < KTN; ++j) {
        const int m = KTN * tx + j;
        if (m >= n) {
            continue;
        }
        const size_t pr = (size_t)(p0 + m - w0);
        float *ob = DN ? DP(float, 21) + pr * hidden : DP(float, 19) + pr * 2 * inner + (up ? inner : 0);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = row0 + 64 * h + 4 * ty;
            *(float4 *)(ob + row) = make_float4(acc[4 * h][j], acc[4 * h + 1][j], acc[4 * h + 2][j],
                                                acc[4 * h + 3][j]);
        }
    }
}

template <int DN>
__global__ void __launch_bounds__(256) k_ink_qmoe_mx_f(const gp_rec *r, const int64_t *e, int w0, int wn)
{
    PDL_START();
    __shared__ __align__(16) float sm[2 * 16 * (128 + 4 + 64 + 4)];
    qmoe_w w = qmoe_work(r, e);
    const int tile = blockIdx.y;
    if (tile >= DP(const int, 18)[0]) {
        return;
    }
    const int x = w.tiles[3 * tile];
    int p0 = w.tiles[3 * tile + 1], n = w.tiles[3 * tile + 2];
    const int E = DI(5), hidden = DI(6), inner = DI(7);
    if (x >= E) {
        return;
    }
    if (wn > 0) {
        const int a = p0 > w0 ? p0 : w0, b = p0 + n < w0 + wn ? p0 + n : w0 + wn;
        if (a >= b) {
            return;
        }
        p0 = a;
        n = b - a;
    }
    const int cols = DN ? inner : hidden, rows = DN ? hidden : inner;
    const int row0g = blockIdx.x * 128;
    const int up = DN ? 0 : row0g >= inner;
    const int row0 = DN ? row0g : row0g - (up ? inner : 0);
    const uint8_t *W = (const uint8_t *)(intptr_t)DP(const int64_t, DN ? 10 : (up ? 9 : 8))[x];
    const size_t rb = kq_row_bytes(KQ_MXF8, cols);
    if (n <= 16) {
        ink_qmoe_mx_f_tile<DN, 16>(r, e, w, W, rb, rows, cols, row0, up, inner, hidden, p0, n, w0, sm);
    } else if (n <= 32) {
        ink_qmoe_mx_f_tile<DN, 32>(r, e, w, W, rb, rows, cols, row0, up, inner, hidden, p0, n, w0, sm);
    } else {
        ink_qmoe_mx_f_tile<DN, 64>(r, e, w, W, rb, rows, cols, row0, up, inner, hidden, p0, n, w0, sm);
    }
}
template __global__ void k_ink_qmoe_mx_f<0>(gp_rec const*, long const*, int, int);
template __global__ void k_ink_qmoe_mx_f<1>(gp_rec const*, long const*, int, int);

/* k_ink_attn_f's part of a tile's K or V rows (INK_AF_K x 128 halves: 16-byte loads, 4 a thread of 128) into
 * registers, and from there to the tile's float32 rows */
template <bool RPOW2>
__device__ __forceinline__ void ink_af_fetch(uint4 *pf, const __half *src, int64_t kt0, int64_t kmax, int64_t ring,
                                             size_t kst, int g)
{
    const int64_t rmask = ring - 1;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int idx = threadIdx.x + 128 * u, kk = idx / 16, c8 = idx % 16;
        const int64_t kp = kt0 + kk;
        pf[u] = make_uint4(0u, 0u, 0u, 0u);
        if (kp <= kmax) {
            const int64_t row = ring > 0 ? (RPOW2 ? (kp & rmask) : (kp % ring)) : kp;
            pf[u] = kq_ldcg((const uint4 *)(src + (size_t)row * kst + (size_t)g * 128 + 8 * c8));
        }
    }
}

template <int PK>
__device__ __forceinline__ void ink_af_store(const uint4 *pf, float (*kv)[PK])
{
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int idx = threadIdx.x + 128 * u, kk = idx / 16, c8 = idx % 16;
        const __half2 *h2 = (const __half2 *)&pf[u];
        const float2 a = __half22float2(h2[0]), b = __half22float2(h2[1]), c = __half22float2(h2[2]),
                     d = __half22float2(h2[3]);
        *(float4 *)&kv[kk][8 * c8] = make_float4(a.x, a.y, b.x, b.y);
        *(float4 *)&kv[kk][8 * c8 + 4] = make_float4(c.x, c.y, d.x, d.y);
    }
}

/* GP_INK_ATTN of a prompt's group without the tensor cores (Pascal: no mma.sync for k_ink_attn_tc, and k_ink_attn,
 * a block a (head, query), built the relative bias from proj and read every key again for each query and head: 1.7 s
 * of a 2000-token prompt's 6.8 on the P6000). FlashAttention on the CUDA cores, float32: a block a (key head g,
 * INK_AF_Q queries), the rows of its queries' G heads (row qq G + hh: head g G + hh); a warp INK_AF_Q / 4 queries'
 * rows. Keys from the lowest of the first query's window to the last query, in tiles of INK_AF_K: K's halves to
 * float32 rows in shared memory (V then in the same buffer; each tile's other half loaded into registers during the
 * products before); the scores with a lane a key (q broadcast from shared memory) times the scale, plus the relative
 * bias of the distance (rs . proj[:, d] for d < ext; the tile's distances' columns staged), causal and in the
 * window; the online softmax by the warp's reductions; P V with a lane 4 of the 128 values; the sink at the end. Not
 * k_ink_attn's order of sums. */
template <int G, bool RPOW2>
__global__ void __launch_bounds__(128) k_ink_attn_f(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    constexpr int AF_HD = 128, AF_DR = 16, AF_QT = INK_AF_Q, AF_KT = INK_AF_K, AF_R = AF_QT * G, AF_RW = AF_QT / 4 * G, AF_PK = AF_HD + 4;
    constexpr int AF_ND = AF_QT + AF_KT - 1;
    __shared__ __align__(16) float qs[AF_R][AF_HD];
    __shared__ __align__(16) float kv[AF_KT][AF_PK];
    __shared__ float ps[AF_R][AF_KT];
    __shared__ float rss[AF_R][AF_DR];
    __shared__ float pjs[AF_DR][AF_ND + 1];
    const int g = blockIdx.x, j0 = blockIdx.y * AF_QT;
    const int t = DI(8), nh = DI(9), nkv = DI(10), ext = DI(13), win = DI(14);
    const float scale = df(r, e, 15);
    const int64_t pos0 = di(r, e, 6), ring = r->tag[16] == GP_T_NONE ? 0 : di(r, e, 16);
    const float *Q = DP(const float, 0), *RS = DP(const float, 1), *proj = DP(const float, 4), *SK = DP(const float, 5);
    const __half *K = DP(const __half, 2), *V = DP(const __half, 3);
    float *out = DP(float, 7);
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
    const size_t kst = (size_t)nkv * AF_HD;
    for (int i = threadIdx.x; i < AF_R * AF_HD / 4; i += 128) {
        const int ri = i / (AF_HD / 4), c4 = i % (AF_HD / 4), jj = j0 + ri / G, hh = ri % G;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (jj < t) {
            v = kq_ldx4((const float4 *)(Q + ((size_t)jj * nh + g * G + hh) * AF_HD + 4 * c4));
        }
        *(float4 *)&qs[ri][4 * c4] = v;
    }
    for (int i = threadIdx.x; i < AF_R * AF_DR; i += 128) {
        const int ri = i / AF_DR, c = i % AF_DR, jj = j0 + ri / G, hh = ri % G;
        rss[ri][c] = jj < t ? kq_ldca(RS + ((size_t)jj * nh + g * G + hh) * AF_DR + c) : 0.f;
    }
    const int jl = (j0 + AF_QT < t ? j0 + AF_QT : t) - 1;
    const int64_t qf = pos0 + j0, kmax = pos0 + jl;
    const int64_t kmin = win > 0 ? (qf - win + 1 > 0 ? qf - win + 1 : 0) : 0;
    /* this warp's rows: their query's position, the first key of its window, live */
    int64_t qp[AF_RW], lo[AF_RW];
    bool live[AF_RW];
    float acc[AF_RW][4], m[AF_RW], l[AF_RW];
    #pragma unroll
    for (int rr = 0; rr < AF_RW; ++rr) {
        const int jj = j0 + (w * AF_RW + rr) / G;
        live[rr] = jj < t;
        qp[rr] = pos0 + jj;
        lo[rr] = win > 0 ? (qp[rr] - win + 1 > 0 ? qp[rr] - win + 1 : 0) : 0;
        m[rr] = -INFINITY, l[rr] = 0.f;
        acc[rr][0] = acc[rr][1] = acc[rr][2] = acc[rr][3] = 0.f;
    }
    uint4 pf[4];
    ink_af_fetch<RPOW2>(pf, K, kmin, kmax, ring, kst, g);
    for (int64_t kt0 = kmin; kt0 <= kmax; kt0 += AF_KT) {
        __syncthreads();
        ink_af_store<AF_PK>(pf, kv);
        const int64_t dmin = qf - (kt0 + AF_KT - 1);
        for (int i = threadIdx.x; i < AF_DR * AF_ND; i += 128) {
            const int c = i / AF_ND, dd = i % AF_ND;
            const int64_t d = dmin + dd;
            pjs[c][dd] = d >= 0 && d < ext ? kq_ldca(proj + (size_t)c * ext + d) : 0.f;
        }
        __syncthreads();
        ink_af_fetch<RPOW2>(pf, V, kt0, kmax, ring, kst, g);
        /* the scores of key kt0 + lane */
        const int64_t kp = kt0 + lane;
        float sc[AF_RW];
        #pragma unroll
        for (int rr = 0; rr < AF_RW; ++rr) {
            sc[rr] = 0.f;
        }
        #pragma unroll 4
        for (int c4 = 0; c4 < AF_HD / 4; ++c4) {
            const float4 k4 = *(const float4 *)&kv[lane][4 * c4];
            #pragma unroll
            for (int rr = 0; rr < AF_RW; ++rr) {
                const float4 q4 = *(const float4 *)&qs[w * AF_RW + rr][4 * c4];
                sc[rr] = fmaf(q4.x, k4.x, sc[rr]);
                sc[rr] = fmaf(q4.y, k4.y, sc[rr]);
                sc[rr] = fmaf(q4.z, k4.z, sc[rr]);
                sc[rr] = fmaf(q4.w, k4.w, sc[rr]);
            }
        }
        #pragma unroll
        for (int rr = 0; rr < AF_RW; ++rr) {
            const int ri = w * AF_RW + rr;
            const bool ok = live[rr] && kp >= lo[rr] && kp <= qp[rr];
            float s = -INFINITY;
            if (ok) {
                const int64_t d = qp[rr] - kp;
                float b = 0.f;
                if (d < ext) {
                    const int dd = (int)(d - dmin);
                    #pragma unroll
                    for (int c = 0; c < AF_DR; ++c) {
                        b = fmaf(rss[ri][c], pjs[c][dd], b);
                    }
                }
                s = fmaf(sc[rr], scale, b);
            }
            float mx = s;
            for (int o = 16; o > 0; o >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(RC_FULL_MASK, mx, o));
            }
            const float mn = fmaxf(m[rr], mx);
            float p = 0.f, corr = 1.f;
            if (mn != -INFINITY) {
                p = ok ? expf(s - mn) : 0.f;
                corr = m[rr] == -INFINITY ? 0.f : expf(m[rr] - mn);
            }
            float ls = p;
            for (int o = 16; o > 0; o >>= 1) {
                ls += __shfl_xor_sync(RC_FULL_MASK, ls, o);
            }
            l[rr] = l[rr] * corr + ls;
            m[rr] = mn;
            acc[rr][0] *= corr, acc[rr][1] *= corr, acc[rr][2] *= corr, acc[rr][3] *= corr;
            ps[ri][lane] = p;
        }
        __syncthreads();
        ink_af_store<AF_PK>(pf, kv);
        if (kt0 + AF_KT <= kmax) {
            ink_af_fetch<RPOW2>(pf, K, kt0 + AF_KT, kmax, ring, kst, g);
        }
        __syncthreads();
        /* P V: values 4 lane .. 4 lane + 3 */
        #pragma unroll 4
        for (int kk = 0; kk < AF_KT; ++kk) {
            const float4 v4 = *(const float4 *)&kv[kk][4 * lane];
            #pragma unroll
            for (int rr = 0; rr < AF_RW; ++rr) {
                const float pv = ps[w * AF_RW + rr][kk];
                acc[rr][0] = fmaf(pv, v4.x, acc[rr][0]);
                acc[rr][1] = fmaf(pv, v4.y, acc[rr][1]);
                acc[rr][2] = fmaf(pv, v4.z, acc[rr][2]);
                acc[rr][3] = fmaf(pv, v4.w, acc[rr][3]);
            }
        }
    }
    #pragma unroll
    for (int rr = 0; rr < AF_RW; ++rr) {
        if (!live[rr]) {
            continue;
        }
        const int ri = w * AF_RW + rr, jj = j0 + ri / G, h = g * G + ri % G;
        const float sink = kq_ldca(SK + (size_t)jj * nh + h);
        const float M = fmaxf(m[rr], sink);
        const float f = m[rr] == -INFINITY ? 0.f : expf(m[rr] - M);
        const float L = l[rr] * f + expf(sink - M);
        float4 o;
        o.x = acc[rr][0] * f / L, o.y = acc[rr][1] * f / L, o.z = acc[rr][2] * f / L, o.w = acc[rr][3] * f / L;
        *(float4 *)(out + ((size_t)jj * nh + h) * AF_HD + 4 * lane) = o;
    }
}
template __global__ void k_ink_attn_f<3, false>(gp_rec const*, long const*);
template __global__ void k_ink_attn_f<3, true>(gp_rec const*, long const*);

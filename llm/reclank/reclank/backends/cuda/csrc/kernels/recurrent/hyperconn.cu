#include "rc_all.cuh"
__global__ void k_hc_norm(const gp_rec *r, const int64_t *e, int8_t *q, float *qs,
                          float *qsum)
{
    PDL_START();
    int groups = DI(4), hid = DI(5);
    size_t o = (size_t)blockIdx.x * hid;
    const float *x = DP(const float, 0) + o;
    const float *w = DP(const float, 1) + (size_t)(blockIdx.x % groups) * hid;
    float *out = DP(float, 2) + o;
    float ss = 0.f;
    for (int c = threadIdx.x; c < hid; c += blockDim.x) {
        ss += x[c] * x[c];
    }
    ss = block_sum(ss);
    float inv = 1.f / sqrtf(ss / (float)hid + df(r, e, 6));
    for (int c = threadIdx.x; c < hid; c += blockDim.x) {
        out[c] = x[c] * inv * w[c];
    }
    if (q != NULL) {
        __syncthreads();
        row_quant8(out, hid, (size_t)blockIdx.x * (hid / 32), q, qs, qsum);
    }
}

/* GP_HC_ACT: x, out, n, scale. out = silu(x * scale). */
__global__ void k_hc_act(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < di(r, e, 2)) {
        float v = DP(const float, 0)[i] * df(r, e, 3);
        DP(float, 1)[i] = v * hc_sig(v);
    }
}

/* GP_HC_MIX: hn, g, out, t, hc, hid. A thread for each value of out. */
__global__ void k_hc_mix(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    int hc = DI(4), hid = DI(5);
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)DI(3) * hid) {
        return;
    }
    int64_t j = i / hid, c = i % hid;
    const float *hn = DP(const float, 0), *g = DP(const float, 1);
    float s = 0.f;
    for (int k = 0; k < hc; ++k) {
        size_t x = ((size_t)j * hc + k) * hid + c;
        s += hc_sig(g[x]) * hn[x];
    }
    DP(float, 2)[i] = s / (float)hc;
}

/* GP_HC_ADD: H, out, inject, t, hc, hid, scale. A thread for each value of
 * H. */
__global__ void k_hc_add(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    int hc = DI(4), hid = DI(5);
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)DI(3) * hc * hid) {
        return;
    }
    int64_t rg = i / hid, j = rg / hc, c = i % hid;
    float w = 2.f * hc_sig(DP(const float, 2)[rg] * df(r, e, 6));
    float o = DP(const float, 1)[j * hid + c];
    if (r->tag[7] != GP_T_NONE) {
        o += DP(const float, 7)[j * hid + c];     /* the add before (gpu35._fuse: the MoE parts) */
    }
    DP(float, 0)[i] += o * w;
}

/* GP_HC_ADD (r) and the GP_HC_NORM of the same H that follows (r2), one
 * block for each stream of each row: the add, then the norm with the sums
 * of k_hc_norm in the same order (the same bits, one kernel in place of two;
 * RECLANK_GPU_HC_FUSE). q: the int8 x of the norm (row_quant8). */
__global__ void k_hc_add_norm(const gp_rec *r, const int64_t *e, const gp_rec *r2, int8_t *q,
                              float *qs, float *qsum)
{
    PDL_START();
    int hc = DI(4), hid = DI(5);
    int rg = blockIdx.x, j = rg / hc;
    float wv = 2.f * hc_sig(DP(const float, 2)[rg] * df(r, e, 6));
    float *H = DP(float, 0) + (size_t)rg * hid;
    const float *o = DP(const float, 1) + (size_t)j * hid;
    const float *o2 = r->tag[7] != GP_T_NONE ? DP(const float, 7) + (size_t)j * hid : NULL;
    float ss = 0.f;
    for (int c = threadIdx.x; c < hid; c += blockDim.x) {
        H[c] += (o2 != NULL ? o[c] + o2[c] : o[c]) * wv;
        ss += H[c] * H[c];
    }
    {
        const gp_rec *r0 = r;
        r = r2;
        int groups = DI(4);
        const float *w = DP(const float, 1) + (size_t)(rg % groups) * hid;
        float *out = DP(float, 2) + (size_t)rg * hid;
        ss = block_sum(ss);
        float inv = 1.f / sqrtf(ss / (float)hid + df(r, e, 6));
        for (int c = threadIdx.x; c < hid; c += blockDim.x) {
            out[c] = H[c] * inv * w[c];
        }
        if (q != NULL) {
            __syncthreads();
            row_quant8(out, hid, (size_t)rg * (hid / 32), q, qs, qsum);
        }
        r = r0;
    }
}

/* GP_HC_ACT and GP_HC_MIX with the int8 x of their output for the next
 * product: 4 values for each thread, 8 threads for a block of 32. */
__global__ void k_hc_act_q(const gp_rec *r, const int64_t *e, int8_t *q, float *qs, float *qsum)
{
    PDL_START();
    int64_t n = di(r, e, 2), i4 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    bool live = 4 * i4 < n;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (live) {
        float4 x = *(const float4 *)(DP(const float, 0) + 4 * i4);
        float sc = df(r, e, 3), a;
        a = x.x * sc; v.x = a * hc_sig(a);
        a = x.y * sc; v.y = a * hc_sig(a);
        a = x.z * sc; v.z = a * hc_sig(a);
        a = x.w * sc; v.w = a * hc_sig(a);
        *(float4 *)(DP(float, 1) + 4 * i4) = v;
    }
    quant8_block(v, live, (size_t)(i4 / 8), threadIdx.x % 8, q, qs, qsum);
}

__global__ void k_hc_mix_q(const gp_rec *r, const int64_t *e, int8_t *q, float *qs, float *qsum)
{
    PDL_START();
    int hc = DI(4), hid = DI(5);
    int64_t i4 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    bool live = 4 * i4 < (int64_t)DI(3) * hid;
    float vv[4] = {0.f, 0.f, 0.f, 0.f};
    if (live) {
        const float *hn = DP(const float, 0), *g = DP(const float, 1);
        for (int u = 0; u < 4; ++u) {
            int64_t i = 4 * i4 + u, j = i / hid, c = i % hid;
            float sm = 0.f;
            for (int k = 0; k < hc; ++k) {
                size_t x = ((size_t)j * hc + k) * hid + c;
                sm += hc_sig(g[x]) * hn[x];
            }
            vv[u] = sm / (float)hc;
        }
    }
    float4 v = make_float4(vv[0], vv[1], vv[2], vv[3]);
    if (live) {
        *(float4 *)(DP(float, 2) + 4 * i4) = v;
    }
    quant8_block(v, live, (size_t)(i4 / 8), threadIdx.x % 8, q, qs, qsum);
}

int hc_fuse_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RECLANK_GPU_HC_FUSE");
        on = !(v && v[0] == '0');
    }
    return on;
}

int topk_split_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RECLANK_GPU_TOPK_SPLIT");
        on = !(v && v[0] == '0');
    }
    return on;
}

/* GP_PLE_GATE: keyn, qn, value, gated, t, hc, hid. A block for each stream
 * of each row. */
__global__ void k_ple_gate(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    int hc = DI(5), hid = DI(6);
    size_t o = (size_t)blockIdx.x * hid;
    const float *k = DP(const float, 0) + o, *q = DP(const float, 1) + o;
    float s = 0.f;
    for (int c = threadIdx.x; c < hid; c += blockDim.x) {
        s += k[c] * q[c];
    }
    s = block_sum(s) / sqrtf((float)hid);
    float mag = sqrtf(fabsf(s) > 1e-6f ? fabsf(s) : 1e-6f);
    float g = hc_sig(s < 0.f ? -mag : (s > 0.f ? mag : 0.f));
    const float *v = DP(const float, 2) + (size_t)(blockIdx.x / hc) * hid;
    float *out = DP(float, 3) + o;
    for (int c = threadIdx.x; c < hid; c += blockDim.x) {
        out[c] = g * v[c];
    }
}

/* GP_PLE_CONV: gn, gated, H, state, w, t, channels, kernel, dilation. A
 * thread for each channel: the rows in order, then the new state. */
__global__ void k_ple_conv(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    int t = DI(5), channels = DI(6), kernel = DI(7), dil = DI(8);
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) {
        return;
    }
    const float *gn = DP(const float, 0), *gated = DP(const float, 1), *w = DP(const float, 4);
    float *H = DP(float, 2), *state = DP(float, 3);
    int hist = (kernel - 1) * dil;
    for (int j = 0; j < t; ++j) {
        float v = 0.f;
        for (int k = 0; k < kernel; ++k) {
            int rr = j - (kernel - 1 - k) * dil;
            float x = rr >= 0 ? gn[(size_t)rr * channels + c]
                              : state[(size_t)(hist + rr) * channels + c];
            v += w[(size_t)c * kernel + k] * x;
        }
        size_t i = (size_t)j * channels + c;
        H[i] += gated[i] + v * hc_sig(v);
    }
    for (int rr = 0; rr < hist; ++rr) {
        int src = t - hist + rr;
        state[(size_t)rr * channels + c] = src >= 0 ? gn[(size_t)src * channels + c]
                                                    : state[(size_t)(hist + src) * channels + c];
    }
}

/* GP_HC_CAT: e, hn, out, t, hc, hid. For each stream: the row of e, then
 * the stream. */
__global__ void k_hc_cat(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    int hc = DI(4), hid = DI(5);
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)DI(3) * hc * 2 * hid) {
        return;
    }
    int64_t rg = i / (2 * hid), c = i % (2 * hid);
    DP(float, 2)[i] = c < hid ? DP(const float, 0)[(rg / hc) * hid + c]
                              : DP(const float, 1)[rg * hid + c - hid];
}

__global__ void __launch_bounds__(256) k_hc_pre_down(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    extern __shared__ float hx[];               /* t x hid */
    const int t = DI(7), hc = DI(8), hid = DI(9), lr = DI(10), s = blockIdx.y;
    const int ni = DP(const float, 3) != NULL ? hc : 0, rows = lr + ni, HD = hc * hid;
    const float *hn = DP(const float, 0);
    for (int i = threadIdx.x; i < t * hid / 4; i += 256) {
        int j = i / (hid / 4), c = i % (hid / 4);
        ((float4 *)hx)[j * (hid / 4) + hc_sw4(c)] = kq_ldx4((const float4 *)(hn + ((size_t)j * hc + s) * hid) + c);
    }
    __syncthreads();
    const int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) {
        return;
    }
    float sum[HC_PRE_T] = {0.f, 0.f, 0.f, 0.f};
    if (row < lr) {
        const uint8_t *w = DP(const uint8_t, 1) + (size_t)row * kq_row_bytes(KQ_BF12, HD);
        const int h = lane & 1;
        for (int c0 = s * hid + 16 * lane; c0 < (s + 1) * hid; c0 += 512) {
            uint4 L = *(const uint4 *)(w + c0);
            uint4 H = *(const uint4 *)(w + HD + 16 * (c0 >> 5));
            uint32_t pw[8];
            kq_bf12_dec16(L, H, w[HD + HD / 2 + (c0 >> 5)], h, pw);
            hc_fma16<HC_PRE_T>(pw, hx, hid, c0 - s * hid, t, sum);
        }
    } else {
        const float *w = DP(const float, 3) + (size_t)(row - lr) * HD + (size_t)s * hid;
        for (int c = 4 * lane; c < hid; c += 128) {
            float4 a = *(const float4 *)(w + c);
            #pragma unroll
            for (int j = 0; j < HC_PRE_T; ++j) {
                if (j < t) {
                    float4 b = ((const float4 *)(hx + (size_t)j * hid))[hc_sw4(c / 4)];
                    sum[j] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
                }
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < HC_PRE_T; ++j) {
        float v = sum[j];
        for (int o = 16; o > 0; o >>= 1) {
            v += __shfl_xor_sync(RC_FULL_MASK, v, o);
        }
        if (lane == 0 && j < t) {
            DP(float, 6)[((size_t)s * t + j) * rows + row] = v;
        }
    }
}

__global__ void __launch_bounds__(256) k_hc_pre_up(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    extern __shared__ float la[];               /* t x lr */
    const int t = DI(7), hc = DI(8), hid = DI(9), lr = DI(10);
    const int ni = DP(const float, 3) != NULL ? hc : 0, rows = lr + ni, HD = hc * hid;
    const float scale = df(r, e, 11);
    const float *part = DP(const float, 6);
    for (int i = threadIdx.x; i < t * lr; i += 256) {
        int j = i / lr, q = i % lr;
        float v = 0.f;
        for (int s = 0; s < hc; ++s) {
            v += part[((size_t)s * t + j) * rows + q];
        }
        v *= scale;
        la[j * lr + 4 * hc_sw4(q / 4) + q % 4] = v * hc_sig(v);
    }
    if (blockIdx.x == 0 && ni > 0) {
        for (int i = threadIdx.x; i < t * ni; i += 256) {
            int j = i / ni, q = i % ni;
            float v = 0.f;
            for (int s = 0; s < hc; ++s) {
                v += part[((size_t)s * t + j) * rows + lr + q];
            }
            DP(float, 5)[(size_t)j * hc + q] = v;
        }
    }
    __syncthreads();
    const size_t rb = kq_row_bytes(KQ_BF12, lr);
    const float *hn = DP(const float, 0);
    if (lr <= 256) {
        /* 16 lanes per output column (2 columns per warp): 100% warp utilization for lr == 256 */
        const int c = blockIdx.x * 16 + threadIdx.x / 16, lane = threadIdx.x & 15, h = lane & 1;
        if (c >= hid) {
            return;
        }
        float acc[HC_PRE_T] = {0.f, 0.f, 0.f, 0.f};
        const int c0 = 16 * lane;
        for (int s = 0; s < hc; ++s) {
            const uint8_t *w = DP(const uint8_t, 2) + (size_t)(s * hid + c) * rb;
            float g[HC_PRE_T] = {0.f, 0.f, 0.f, 0.f};
            if (c0 < lr) {
                uint4 L = *(const uint4 *)(w + c0);
                uint4 H = *(const uint4 *)(w + lr + 16 * (c0 >> 5));
                uint32_t pw[8];
                kq_bf12_dec16(L, H, w[lr + lr / 2 + (c0 >> 5)], h, pw);
                hc_fma16<HC_PRE_T>(pw, la, lr, c0, t, g);
            }
            #pragma unroll
            for (int j = 0; j < HC_PRE_T; ++j) {
                float v = g[j];
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) {
                    v += __shfl_xor_sync(RC_FULL_MASK, v, o);
                }
                if (j < t) {
                    acc[j] += hc_sig(v) * hn[((size_t)j * hc + s) * hid + c];
                }
            }
        }
        if (lane == 0) {
            for (int j = 0; j < t; ++j) {
                DP(float, 4)[(size_t)j * hid + c] = acc[j] / (float)hc;
            }
        }
        (void)HD;
        return;
    }
    const int c = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32, h = lane & 1;
    if (c >= hid) {
        return;
    }
    float acc[HC_PRE_T] = {0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < hc; ++s) {
        const uint8_t *w = DP(const uint8_t, 2) + (size_t)(s * hid + c) * rb;
        float g[HC_PRE_T] = {0.f, 0.f, 0.f, 0.f};
        for (int c0 = 16 * lane; c0 < lr; c0 += 512) {
            uint4 L = *(const uint4 *)(w + c0);
            uint4 H = *(const uint4 *)(w + lr + 16 * (c0 >> 5));
            uint32_t pw[8];
            kq_bf12_dec16(L, H, w[lr + lr / 2 + (c0 >> 5)], h, pw);
            hc_fma16<HC_PRE_T>(pw, la, lr, c0, t, g);
        }
        #pragma unroll
        for (int j = 0; j < HC_PRE_T; ++j) {
            float v = g[j];
            for (int o = 16; o > 0; o >>= 1) {
                v += __shfl_xor_sync(RC_FULL_MASK, v, o);
            }
            if (j < t) {
                acc[j] += hc_sig(v) * hn[((size_t)j * hc + s) * hid + c];
            }
        }
    }
    if (lane == 0) {
        for (int j = 0; j < t; ++j) {
            DP(float, 4)[(size_t)j * hid + c] = acc[j] / (float)hc;
        }
    }
    (void)HD;
}

/* Compact NT-specialized planar Q8_0 FMA without float wv[16]: decodes 4 int8s per float4 on the fly. */
template <int NT>
static __device__ __forceinline__ void hc_q8_fma16_nt(uint4 q, float d, const float *x, int cols,
                                                      int c, int t, float *sum)
{
    const uint32_t qq[4] = {q.x, q.y, q.z, q.w};
    const int k = c >> 4, sw = (k >> 1) & 3;
    #pragma unroll
    for (int j = 0; j < NT; ++j) {
        if (NT == 1 || j < t) {
            const float4 *x4 = (const float4 *)(x + (size_t)j * cols) + 4 * k;
            float s = 0.f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 a = x4[i ^ sw];
                const uint32_t w4 = qq[i];
                s = fmaf((float)(int8_t)(w4 & 255), a.x, s);
                s = fmaf((float)(int8_t)((w4 >> 8) & 255), a.y, s);
                s = fmaf((float)(int8_t)((w4 >> 16) & 255), a.z, s);
                s = fmaf((float)(int8_t)(w4 >> 24), a.w, s);
            }
            sum[j] = fmaf(d, s, sum[j]);
        }
    }
}

/* Planar Q8_0 (KQ_Q8_R) variant of GP_HC_PRE, specialized on NT (1, 2, 4).
 * Handles Q8_R down and up weights, plus either Q8_R (inj_q8 != 0) or F32 inject weights. */
template <int NT>
__global__ void __launch_bounds__(256) k_hc_pre_down_q8_t(const gp_rec *r, const int64_t *e, int inj_q8)
{
    PDL_START();
    extern __shared__ float hx[];               /* t x hid */
    const int t = DI(7), hc = DI(8), hid = DI(9), lr = DI(10), s = blockIdx.y;
    const int ni = DP(const float, 3) != NULL ? hc : 0, rows = lr + ni, HD = hc * hid;
    const float *hn = DP(const float, 0);
    for (int i = threadIdx.x; i < t * hid / 4; i += 256) {
        int j = i / (hid / 4), c = i % (hid / 4);
        ((float4 *)hx)[j * (hid / 4) + hc_sw4(c)] = kq_ldx4((const float4 *)(hn + ((size_t)j * hc + s) * hid) + c);
    }
    __syncthreads();
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= rows) {
        return;
    }
    float sum[NT];
    #pragma unroll
    for (int j = 0; j < NT; ++j) {
        sum[j] = 0.f;
    }
    if (row < lr || inj_q8) {
        const size_t rb = kq_row_bytes(KQ_Q8_R, HD);
        const uint8_t *w = (row < lr ? DP(const uint8_t, 1) + (size_t)row * rb
                                     : DP(const uint8_t, 3) + (size_t)(row - lr) * rb);
        const __half *ds = (const __half *)(w + HD);
        for (int c0 = s * hid + 16 * lane; c0 < (s + 1) * hid; c0 += 512) {
            uint4 q = kq_ldcg((const uint4 *)(w + c0));
            float d = __half2float(kq_ldca(ds + (c0 >> 5)));
            hc_q8_fma16_nt<NT>(q, d, hx, hid, c0 - s * hid, t, sum);
        }
    } else {
        const float *w = DP(const float, 3) + (size_t)(row - lr) * HD + (size_t)s * hid;
        for (int c = 4 * lane; c < hid; c += 128) {
            float4 a = *(const float4 *)(w + c);
            #pragma unroll
            for (int j = 0; j < NT; ++j) {
                if (NT == 1 || j < t) {
                    float4 b = ((const float4 *)(hx + (size_t)j * hid))[hc_sw4(c / 4)];
                    sum[j] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
                }
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < NT; ++j) {
        float v = sum[j];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            v += __shfl_xor_sync(RC_FULL_MASK, v, o);
        }
        if (lane == 0 && (NT == 1 || j < t)) {
            DP(float, 6)[((size_t)s * t + j) * rows + row] = v;
        }
    }
}

template <int NT>
__global__ void __launch_bounds__(256) k_hc_pre_up_q8_t(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    extern __shared__ float la[];               /* t x lr */
    const int t = DI(7), hc = DI(8), hid = DI(9), lr = DI(10);
    const int ni = DP(const float, 3) != NULL ? hc : 0, rows = lr + ni;
    const float scale = df(r, e, 11);
    const float *part = DP(const float, 6);
    for (int i = threadIdx.x; i < t * lr; i += 256) {
        int j = i / lr, q = i % lr;
        float v = 0.f;
        for (int s = 0; s < hc; ++s) {
            v += part[((size_t)s * t + j) * rows + q];
        }
        v *= scale;
        la[j * lr + 4 * hc_sw4(q / 4) + q % 4] = v * hc_sig(v);
    }
    if (blockIdx.x == 0 && ni > 0) {
        for (int i = threadIdx.x; i < t * ni; i += 256) {
            int j = i / ni, q = i % ni;
            float v = 0.f;
            for (int s = 0; s < hc; ++s) {
                v += part[((size_t)s * t + j) * rows + lr + q];
            }
            DP(float, 5)[(size_t)j * hc + q] = v;
        }
    }
    __syncthreads();
    const size_t rb = kq_row_bytes(KQ_Q8_R, lr);
    const float *hn = DP(const float, 0);
    if (lr <= 256) {
        const int c = blockIdx.x * 16 + (threadIdx.x >> 4), lane = threadIdx.x & 15;
        if (c >= hid) {
            return;
        }
        float acc[NT];
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            acc[j] = 0.f;
        }
        const int c0 = 16 * lane;
        for (int s = 0; s < hc; ++s) {
            const uint8_t *w = DP(const uint8_t, 2) + (size_t)(s * hid + c) * rb;
            const __half *ds = (const __half *)(w + lr);
            float g[NT];
            #pragma unroll
            for (int j = 0; j < NT; ++j) {
                g[j] = 0.f;
            }
            if (c0 < lr) {
                uint4 q = kq_ldcg((const uint4 *)(w + c0));
                float d = __half2float(kq_ldca(ds + (c0 >> 5)));
                hc_q8_fma16_nt<NT>(q, d, la, lr, c0, t, g);
            }
            #pragma unroll
            for (int j = 0; j < NT; ++j) {
                float v = g[j];
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) {
                    v += __shfl_xor_sync(RC_FULL_MASK, v, o);
                }
                if (NT == 1 || j < t) {
                    acc[j] += hc_sig(v) * hn[((size_t)j * hc + s) * hid + c];
                }
            }
        }
        if (lane == 0) {
            #pragma unroll
            for (int j = 0; j < NT; ++j) {
                if (NT == 1 || j < t) {
                    DP(float, 4)[(size_t)j * hid + c] = acc[j] / (float)hc;
                }
            }
        }
        return;
    }
    const int c = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (c >= hid) {
        return;
    }
    float acc[NT];
    #pragma unroll
    for (int j = 0; j < NT; ++j) {
        acc[j] = 0.f;
    }
    for (int s = 0; s < hc; ++s) {
        const uint8_t *w = DP(const uint8_t, 2) + (size_t)(s * hid + c) * rb;
        const __half *ds = (const __half *)(w + lr);
        float g[NT];
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            g[j] = 0.f;
        }
        for (int c0 = 16 * lane; c0 < lr; c0 += 512) {
            uint4 q = *(const uint4 *)(w + c0);
            float d = __half2float(ds[c0 >> 5]);
            hc_q8_fma16_nt<NT>(q, d, la, lr, c0, t, g);
        }
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            float v = g[j];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                v += __shfl_xor_sync(RC_FULL_MASK, v, o);
            }
            if (NT == 1 || j < t) {
                acc[j] += hc_sig(v) * hn[((size_t)j * hc + s) * hid + c];
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            if (NT == 1 || j < t) {
                DP(float, 4)[(size_t)j * hid + c] = acc[j] / (float)hc;
            }
        }
    }
}

void hc_pre_q8_launch(const gp_rec *dr, const int64_t *denv, int64_t t, int64_t hc, int64_t hid,
                      int64_t lr, int64_t rows, int inj_q8, cudaStream_t s)
{
    dim3 gd((unsigned)cdiv(rows, 8), (unsigned)hc);
    unsigned gu = (unsigned)cdiv(hid, lr <= 256 ? 16 : 8);
    size_t sm_d = (size_t)(t * hid * 4), sm_u = (size_t)(t * lr * 4);
    if (t <= 1) {
        k_hc_pre_down_q8_t<1><<<gd, 256, sm_d, s>>>(dr, denv, inj_q8);
        k_hc_pre_up_q8_t<1><<<gu, 256, sm_u, s>>>(dr, denv);
    } else if (t == 2) {
        k_hc_pre_down_q8_t<2><<<gd, 256, sm_d, s>>>(dr, denv, inj_q8);
        k_hc_pre_up_q8_t<2><<<gu, 256, sm_u, s>>>(dr, denv);
    } else {
        k_hc_pre_down_q8_t<HC_PRE_T><<<gd, 256, sm_d, s>>>(dr, denv, inj_q8);
        k_hc_pre_up_q8_t<HC_PRE_T><<<gu, 256, sm_u, s>>>(dr, denv);
    }
}

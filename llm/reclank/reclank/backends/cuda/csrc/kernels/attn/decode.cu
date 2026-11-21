#include "rc_all.cuh"
/* The norm of each head of q, k, and v, in place. One block for each row of
 * head_dim values. A row of v has no weight. */
__global__ void k_qkv_norm(const gp_rec *r, const int64_t *e, qkv_ix ix)
{
    PDL_START();
    int row = blockIdx.x;
    int qr = DI(ix.qr), kr = DI(ix.kr), hd = DI(ix.hd);
    float *x;
    const float *w;
    if (row < qr) {
        x = DP(float, ix.q) + (size_t)row * hd;
        w = DP(const float, ix.qw);
    } else if (row < qr + kr) {
        x = DP(float, ix.k) + (size_t)(row - qr) * hd;
        w = DP(const float, ix.kw);
    } else {
        x = DP(float, ix.v) + (size_t)(row - qr - kr) * hd;
        w = NULL;
    }
    float ss = 0.f;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        ss += x[i] * x[i];
    }
    ss = block_sum(ss);
    float s = 1.0f / sqrtf(ss / (float)hd + df(r, e, ix.eps));
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        x[i] = w ? x[i] * s * w[i] : x[i] * s;
    }
}

/* The rope of each head of q and k, in place. One block for each row. As
 * gemma_rope_body. */
__global__ void k_rope(const gp_rec *r, const int64_t *e, rope_ix ix)
{
    PDL_START();
    int row = blockIdx.x;
    int qr = DI(ix.qr), hd = DI(ix.hd), d = hd / 2;
    float *x;
    int tok;
    if (row < qr) {
        x = DP(float, ix.q) + (size_t)row * hd;
        tok = row / DI(ix.qh);
    } else {
        x = DP(float, ix.k) + (size_t)(row - qr) * hd;
        tok = (row - qr) / DI(ix.kh);
    }
    const float *c = DP(const float, ix.cos) + (size_t)tok * hd;
    const float *s = DP(const float, ix.sin) + (size_t)tok * hd;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float a = x[i], b = x[i + d];
        x[i] = a * c[i] - b * s[i];
        x[i + d] = b * c[i] + a * s[i];
    }
}

/* k_qkv_norm and then k_rope in one kernel (GP_QKV_NORM_ROPE): 128 threads
 * for a row, and thread t keeps the values t + 128 k (k < NK = head_dim /
 * 128) in registers. The sum of the squares and the values are those of the
 * two kernels: the same order, and the rope reads the same floats. The rope
 * pairs value i with value i + head_dim / 2, which is k with k + NK / 2. */
template <int NK>
__global__ void __launch_bounds__(128) k_qkv_norm_rope(const gp_rec *r, const int64_t *e,
                                                       qkv_ix ix, rope_ix rx)
{
    PDL_START();
    int row = blockIdx.x;
    int qr = DI(ix.qr), kr = DI(ix.kr), hd = DI(ix.hd);
    float *x;
    const float *w;
    int tok = -1;
    if (row < qr) {
        x = DP(float, ix.q) + (size_t)row * hd;
        w = DP(const float, ix.qw);
        tok = row / DI(rx.qh);
    } else if (row < qr + kr) {
        x = DP(float, ix.k) + (size_t)(row - qr) * hd;
        w = DP(const float, ix.kw);
        tok = (row - qr) / DI(rx.kh);
    } else {
        x = DP(float, ix.v) + (size_t)(row - qr - kr) * hd;
        w = NULL;
    }
    float v[NK];
    float ss = 0.f;
    #pragma unroll
    for (int k = 0; k < NK; ++k) {
        v[k] = x[threadIdx.x + 128 * k];
        ss += v[k] * v[k];
    }
    ss = block_sum(ss);
    float s = 1.0f / sqrtf(ss / (float)hd + df(r, e, ix.eps));
    #pragma unroll
    for (int k = 0; k < NK; ++k) {
        int i = threadIdx.x + 128 * k;
        v[k] = w ? v[k] * s * w[i] : v[k] * s;
    }
    if (tok >= 0) {
        const float *c = DP(const float, rx.cos) + (size_t)tok * hd;
        const float *sn = DP(const float, rx.sin) + (size_t)tok * hd;
        #pragma unroll
        for (int k = 0; k < NK / 2; ++k) {
            int i = threadIdx.x + 128 * k;
            float a = v[k], b = v[k + NK / 2];
            v[k] = a * c[i] - b * sn[i];
            v[k + NK / 2] = b * c[i] + a * sn[i];
        }
    }
    #pragma unroll
    for (int k = 0; k < NK; ++k) {
        x[threadIdx.x + 128 * k] = v[k];
    }
}

/* k, v, kbuf, vbuf, head_stride, pos, tokens, kv_heads, head_dim. One block
 * for each head of each token. */
__global__ void k_kv_write_heads(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    int kvh = DI(7), hd = DI(8);
    int j = blockIdx.x / kvh, h = blockIdx.x % kvh;
    size_t src = ((size_t)j * kvh + h) * hd;
    size_t hs = (size_t)di(r, e, 4);
    size_t dst = (size_t)h * hs + (size_t)(di(r, e, 5) + j) * kv_rs(hs, kvh, hd);
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        DP(float, 2)[dst + i] = DP(const float, 0)[src + i];
        DP(float, 3)[dst + i] = DP(const float, 1)[src + i];
    }
}

__global__ void k_attn_part(const gp_rec *r, const int64_t *e, float *part, int hg, int z0)
{
    PDL_START();
    __shared__ float qs[ATTN_REP * 512];
    __shared__ float ps[ATTN_REP * ATTN_TILE];
    __shared__ float red[ATTN_REP * 512];
    __shared__ float cbs[64];
    attn_d a = attn_get(r, e);
    if (z0 >= 0) {
        attn_as_step(a, r, e, z0 + (int)blockIdx.z);
        part += (size_t)blockIdx.z * a.qh * ATTN_CHUNKS * (a.hd + 2);
    }
    if (a.tq) {
        if (threadIdx.x < 64) {
            cbs[threadIdx.x] = tq6_cb_d[threadIdx.x];
        }
        a.cb = cbs;
    }
    int kv = blockIdx.x / hg, c = blockIdx.y;
    int n = a.n, hd = a.hd, rep = a.qh / a.kvh / hg;
    int qb = kv * (a.qh / a.kvh) + (blockIdx.x % hg) * rep;
    int len = attn_len(n);
    int j0 = c * len, j1 = min(n, j0 + len);
    if (j0 >= n) {
        return;
    }
    for (int i = threadIdx.x; i < rep * hd; i += blockDim.x) {
        qs[i] = a.q[(size_t)qb * hd + i];
        red[i] = 0.f;
    }
    __syncthreads();
    /* The scores: each warp takes ATTN_KEYS keys at a time. Lane l reads
     * values 8 l to 8 l + 7 of each part of 256 values of each key. The loads
     * of the keys come first, and the sums of the lanes of the keys follow
     * each other, so more loads are in flight. */
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, nw = blockDim.x / 32;
    for (int jb = j0 + warp * ATTN_KEYS; jb < j1; jb += nw * ATTN_KEYS) {
        float s[ATTN_KEYS][ATTN_REP];
        #pragma unroll
        for (int kk = 0; kk < ATTN_KEYS; ++kk) {
            #pragma unroll
            for (int h = 0; h < ATTN_REP; ++h) {
                s[kk][h] = 0.f;
            }
        }
        for (int base = 0; base < hd; base += 256) {
            int i = base + 8 * lane;
            float kv8[ATTN_KEYS][8];
            #pragma unroll
            for (int kk = 0; kk < ATTN_KEYS; ++kk) {
                if (jb + kk < j1) {
                    attn_kv8(a, 1, kv, jb + kk, i, kv8[kk]);
                } else {
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        kv8[kk][u] = 0.f;
                    }
                }
            }
            #pragma unroll
            for (int h = 0; h < ATTN_REP; ++h) {
                if (h < rep) {
                    const float *qh = qs + h * hd + i;
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        float qv = qh[u];
                        #pragma unroll
                        for (int kk = 0; kk < ATTN_KEYS; ++kk) {
                            s[kk][h] += qv * kv8[kk][u];
                        }
                    }
                }
            }
        }
        /* The 32 sums (ATTN_KEYS keys by ATTN_REP heads) over the lanes, as a
         * reduce-scatter: at each step a lane keeps half of its values and
         * sends the other half, so 31 shuffles leave value kk * ATTN_REP + h
         * on lane kk * ATTN_REP + h (a full sum for each value took 160). */
        float v[ATTN_KEYS * ATTN_REP];
        #pragma unroll
        for (int kk = 0; kk < ATTN_KEYS; ++kk) {
            #pragma unroll
            for (int h = 0; h < ATTN_REP; ++h) {
                v[kk * ATTN_REP + h] = s[kk][h];
            }
        }
        #pragma unroll
        for (int off = 16, nv = 32; off > 0; off >>= 1, nv >>= 1) {
            bool up = (lane & off) != 0;
            #pragma unroll
            for (int x = 0; x < nv / 2; ++x) {
                float keep = up ? v[x + nv / 2] : v[x];
                float send = up ? v[x] : v[x + nv / 2];
                v[x] = keep + __shfl_xor_sync(RC_FULL_MASK, send, off);
            }
        }
        {
            int kk = lane / ATTN_REP, h = lane % ATTN_REP, j = jb + kk;
            if (h < rep && j < j1) {
                int64_t kp = a.rows ? a.rows[j] : a.kp0 + j;
                bool masked = kp > a.p || (a.window > 0 && a.p - kp >= a.window);
                a.sc[(size_t)(qb + h) * n + j] = masked ? -INFINITY : v[0];
            }
        }
    }
    __syncthreads();
    float m[ATTN_REP], l[ATTN_REP];
    #pragma unroll
    for (int h = 0; h < ATTN_REP; ++h) {
        m[h] = -INFINITY;
        l[h] = 0.f;
        if (h >= rep) {
            continue;
        }
        float *sc = a.sc + (size_t)(qb + h) * n;
        float mh = -INFINITY;
        for (int j = j0 + threadIdx.x; j < j1; j += blockDim.x) {
            mh = fmaxf(mh, sc[j]);
        }
        mh = block_max(mh);
        float lh = 0.f;
        for (int j = j0 + threadIdx.x; j < j1; j += blockDim.x) {
            float x = mh == -INFINITY ? 0.f : expf(sc[j] - mh);
            sc[j] = x;
            lh += x;
        }
        l[h] = block_sum(lh);
        m[h] = mh;
    }
    __syncthreads();
    /* The value rows. Thread t keeps values 8 d to 8 d + 7 of every query
     * head, where d = t mod (hd / 8). The threads with the same d form
     * groups, and group g takes the keys g, g + groups, and so on, of each
     * tile. At the end, the groups add their sums in shared memory. */
    int nd = hd / 8, groups = blockDim.x / nd;
    int d = threadIdx.x % nd, grp = threadIdx.x / nd;
    float acc[ATTN_REP][8];
    #pragma unroll
    for (int h = 0; h < ATTN_REP; ++h) {
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            acc[h][u] = 0.f;
        }
    }
    for (int t0 = j0; t0 < j1; t0 += ATTN_TILE) {
        int tn = min(ATTN_TILE, j1 - t0);
        for (int x = threadIdx.x; x < rep * tn; x += blockDim.x) {
            int h = x / tn, jj = x % tn;
            ps[h * ATTN_TILE + jj] = a.sc[(size_t)(qb + h) * n + t0 + jj];
        }
        __syncthreads();
        #pragma unroll 8
        for (int jj = grp; jj < tn; jj += groups) {
            float vv[8];
            attn_kv8(a, 0, kv, t0 + jj, 8 * d, vv);
            #pragma unroll
            for (int h = 0; h < ATTN_REP; ++h) {
                if (h < rep) {
                    float p = ps[h * ATTN_TILE + jj];
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        acc[h][u] += p * vv[u];
                    }
                }
            }
        }
        __syncthreads();
    }
    /* The groups add their sums one after the other, in the order of the
     * group. An atomic add gives the order of arrival, and the router of the
     * 26B turns such a difference in the last bit into another expert. */
    for (int gi = 0; gi < groups; ++gi) {
        if (grp == gi) {
            #pragma unroll
            for (int h = 0; h < ATTN_REP; ++h) {
                if (h < rep) {
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        red[h * hd + 8 * d + u] += acc[h][u];
                    }
                }
            }
        }
        __syncthreads();
    }
    for (int x = threadIdx.x; x < rep * hd; x += blockDim.x) {
        int h = x / hd, i = x % hd;
        part[((size_t)(qb + h) * ATTN_CHUNKS + c) * (hd + 2) + i] = red[x];
    }
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int h = 0; h < ATTN_REP; ++h) {
            if (h < rep) {
                float *o = part + ((size_t)(qb + h) * ATTN_CHUNKS + c) * (hd + 2);
                o[hd] = m[h];
                o[hd + 1] = l[h];
            }
        }
    }
}

/* Block (h, x) joins the values x * 128 to x * 128 + 127 of query head h.
 * The weight exp(m_c - M) of each chunk goes to shared memory first. nb 0:
 * the chunks of attn_len; else the nb chunks of k_attn_fdtc (ft_len) of the
 * gridDim.x / qh queries of the record, head h of query h / qh (its n +
 * h / qh keys, its chunks), chunk stride nb. */
__global__ void k_attn_join(const gp_rec *r, const int64_t *e, const float *part, int nb, int z0)
{
    PDL_START();
    __shared__ float w[ATTN_CHUNKS];
    attn_d a = attn_get(r, e);
    if (z0 >= 0) {
        attn_as_step(a, r, e, z0 + (int)blockIdx.z);
        part += (size_t)blockIdx.z * a.qh * ATTN_CHUNKS * (a.hd + 2);
    }
    int h = blockIdx.x, hd = a.hd;
    int n = a.n, stride = ATTN_CHUNKS, len;
    if (nb > 0) {
        stride = nb;
        n = a.n + h / a.qh;
        len = ft_len(n, nb);
    } else {
        len = attn_len(a.n);
    }
    int nc = (n + len - 1) / len;
    const float *ph = part + (size_t)h * stride * (hd + 2);
    float M = -INFINITY;
    for (int c = threadIdx.x; c < nc; c += blockDim.x) {
        M = fmaxf(M, ph[(size_t)c * (hd + 2) + hd]);
    }
    M = block_max(M);
    float wl = 0.f;
    for (int c = threadIdx.x; c < nc; c += blockDim.x) {
        float mc = ph[(size_t)c * (hd + 2) + hd];
        float wc = mc == -INFINITY ? 0.f : expf(mc - M);
        w[c] = wc;
        wl += wc * ph[(size_t)c * (hd + 2) + hd + 1];
    }
    float wsum = block_sum(wl);
    float inv = wsum > 0.f ? 1.0f / wsum : 0.f;
    __syncthreads();
    int i = blockIdx.y * blockDim.x + threadIdx.x;
    if (i < hd) {
        float acc = 0.f;
        for (int c = 0; c < nc; ++c) {
            acc += w[c] * ph[(size_t)c * (hd + 2) + i];
        }
        a.out[(size_t)h * hd + i] = acc * inv;
    }
}

/* The forms of this unit's template kernels that other units launch (build.py --instances). */
template __global__ void k_qkv_norm_rope<2>(gp_rec const*, long const*, qkv_ix, rope_ix);
template __global__ void k_qkv_norm_rope<4>(gp_rec const*, long const*, qkv_ix, rope_ix);

#include "rc_all.cuh"
static __device__ float g_hy_hcp[HY_HCP_T * HY_HCP_B * (HY_MIX + 1)];

__global__ void __launch_bounds__(256) k_hy_hc_part(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    const int b = blockIdx.x, j = blockIdx.y, hid = DI(8), hc = DI(9), nm = DI(10), n = hid * hc;
    const float *H = DP(const float, 0) + (size_t)j * n, *fn = DP(const float, 1);
    const int c0 = (int)((int64_t)n * b / gridDim.x), c1 = (int)((int64_t)n * (b + 1) / gridDim.x);
    float acc[HY_MIX + 1];
    #pragma unroll
    for (int k = 0; k <= HY_MIX; ++k) {
        acc[k] = 0.f;
    }
    for (int c = c0 + threadIdx.x; c < c1; c += blockDim.x) {
        float v = H[c];
        acc[HY_MIX] += v * v;
        #pragma unroll
        for (int k = 0; k < HY_MIX; ++k) {
            if (k < nm) {
                acc[k] += fn[(size_t)k * n + c] * v;
            }
        }
    }
    __shared__ float ws[8][HY_MIX + 1];
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
    #pragma unroll
    for (int k = 0; k <= HY_MIX; ++k) {
        float v = acc[k];
        for (int o = 16; o > 0; o >>= 1) {
            v += __shfl_xor_sync(RC_FULL_MASK, v, o);
        }
        if (lane == 0) {
            ws[w][k] = v;
        }
    }
    __syncthreads();
    if (threadIdx.x <= HY_MIX) {
        float v = 0.f;
        for (int i = 0; i < (int)(blockDim.x / 32); ++i) {
            v += ws[i][threadIdx.x];
        }
        g_hy_hcp[((size_t)j * gridDim.x + b) * (HY_MIX + 1) + threadIdx.x] = v;
    }
}

/* parts: 0, the sums of the block itself; else the partial sums of k_hy_hc_part (parts blocks) */
__global__ void __launch_bounds__(1024) k_hy_hc_pre(const gp_rec *r, const int64_t *e, int parts)
{
    PDL_START();
    const int j = blockIdx.x, hid = DI(8), hc = DI(9), nm = DI(10), n = hid * hc;
    const float *H = DP(const float, 0) + (size_t)j * n, *fn = DP(const float, 1);
    const float eps = df(r, e, 11);
    __shared__ float coef[HY_MIX], tot[HY_MIX + 1];
    if (parts > 0) {
        if (threadIdx.x <= HY_MIX) {
            float v = 0.f;
            for (int b = 0; b < parts; ++b) {
                v += g_hy_hcp[((size_t)j * parts + b) * (HY_MIX + 1) + threadIdx.x];
            }
            tot[threadIdx.x] = v;
        }
        __syncthreads();
    } else {
        float acc[HY_MIX + 1];
        #pragma unroll
        for (int k = 0; k <= HY_MIX; ++k) {
            acc[k] = 0.f;
        }
        for (int c = threadIdx.x; c < n; c += blockDim.x) {
            float v = H[c];
            acc[HY_MIX] += v * v;
            #pragma unroll
            for (int k = 0; k < HY_MIX; ++k) {
                if (k < nm) {
                    acc[k] += fn[(size_t)k * n + c] * v;
                }
            }
        }
        float ss = block_sum(acc[HY_MIX]);
        if (threadIdx.x == 0) {
            tot[HY_MIX] = ss;
        }
        for (int k = 0; k < nm; ++k) {
            float m = block_sum(acc[k]);
            if (threadIdx.x == 0) {
                tot[k] = m;
            }
        }
        __syncthreads();
    }
    float rstd = rsqrtf(tot[HY_MIX] / (float)n + eps);
    if (threadIdx.x < nm) {
        const int k = threadIdx.x;
        const float *sc = DP(const float, 2), *base = DP(const float, 3);
        float z = tot[k] * rstd * sc[k < hc ? 0 : 1] + base[k];
        float sg = 1.f / (1.f + expf(-z));
        coef[k] = k < hc ? sg + df(r, e, 12) : sg * df(r, e, 13) + df(r, e, 12);
    }
    __syncthreads();
    float *post = DP(float, 6);
    if (post != NULL && threadIdx.x < nm - hc) {
        post[(size_t)j * hc + threadIdx.x] = coef[hc + threadIdx.x];
    }
    float *x = DP(float, 5) + (size_t)j * hid;
    float s2 = 0.f;
    for (int c = threadIdx.x; c < hid; c += blockDim.x) {
        float v = 0.f;
        for (int i = 0; i < hc; ++i) {
            v += coef[i] * H[(size_t)i * hid + c];
        }
        x[c] = v;
        s2 += v * v;
    }
    s2 = block_sum(s2);
    float rs = rsqrtf(s2 / (float)hid + eps);
    const float *w = DP(const float, 4);
    for (int c = threadIdx.x; c < hid; c += blockDim.x) {
        x[c] = x[c] * rs * w[c];
    }
}

/* GP_HY_HC_POST: y [t, hid], H [t, hc hid], post [t, hc], t, hid, hc: H_i +=
 * post_i y (Hy4Model.hc_post). */
__global__ void __launch_bounds__(256) k_hy_hc_post(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    const int j = blockIdx.y, hid = DI(4), hc = DI(5);
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hid) {
        return;
    }
    const float y = DP(const float, 0)[(size_t)j * hid + c];
    const float *post = DP(const float, 2) + (size_t)j * hc;
    float *H = DP(float, 1) + (size_t)j * hc * hid + c;
    for (int i = 0; i < hc; ++i) {
        H[(size_t)i * hid] += post[i] * y;
    }
}

/* GP_HY_KV: kv [t, dl + rd] (kv_a_mqa x), w [dl], cache [*, dl + rd]
 * (float16), cs [*, rd / 2] (cos, sin of each position and pair), pos, t, eps,
 * dl, rd: row pos + j of the cache gets the latent rmsnorm(kv[:dl]) w and the
 * rope key (ggml's NORM rope: pairs 2i, 2i + 1) of position pos + j. A block
 * of dl + rd threads for each token. */
__global__ void __launch_bounds__(1024) k_hy_kv(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    const int j = blockIdx.x, dl = DI(7), rd = DI(8), c = threadIdx.x, w = dl + rd;
    const int64_t p = di(r, e, 4) + j;
    const float *kv = DP(const float, 0) + (size_t)j * w;
    const float v = c < w ? kv[c] : 0.f;
    const float ss = block_sum(c < dl ? v * v : 0.f);
    if (c >= w) {
        return;
    }
    __half *row = DP(__half, 2) + (size_t)p * w;
    if (c < dl) {
        row[c] = hy_h(v * rsqrtf(ss / (float)dl + df(r, e, 6)) * DP(const float, 1)[c]);
        return;
    }
    const int rc = c - dl, i = rc / 2;
    const float2 cs = DP(const float2, 3)[p * (rd / 2) + i];
    const float a = kv[dl + 2 * i], b = kv[dl + 2 * i + 1];
    row[c] = hy_h(rc % 2 == 0 ? a * cs.x - b * cs.y : a * cs.y + b * cs.x);
}
__global__ void __launch_bounds__(256) k_hy_attn(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    const int j = blockIdx.y, h0 = blockIdx.x * HY_HB, H = DI(8), win = DI(9), z = blockIdx.z, ns = gridDim.z;
    const int64_t p = di(r, e, 6) + j, lo = hy_lo(p, win);
    /* the keys: lo .. p, or the selected ones of the query (operands 13, 14, 15: the indexer) */
    const int *sel = hy_sel(r, e, j);
    const int64_t nk = sel ? DP(const int, 14)[j] : p - lo + 1;
    const int64_t chunk = (nk + ns - 1) / ns, i0 = z * chunk, i1 = i0 + chunk < nk ? i0 + chunk : nk;
    __shared__ __align__(16) float qs[HY_HB][HY_DK];
    __shared__ float ps[HY_HB][HY_KC];
    __shared__ float st[HY_HB][3];        /* the max, the sum, the factor of the chunk */
    /* (the loops unrolled: their loads in flight together, each sum in its order: the same bits; a step
     * of Hy4-flash: 24 us of the 3090's serial path, the loads of the keys one after another) */
    #pragma unroll 6
    for (int i = threadIdx.x; i < HY_HB * HY_DK; i += blockDim.x) {
        qs[i / HY_DK][i % HY_DK] = hy_qv(r, e, j, h0 + i / HY_DK, i % HY_DK, p);
    }
    if (threadIdx.x < HY_HB) {
        st[threadIdx.x][0] = -INFINITY;
        st[threadIdx.x][1] = 0.f;
    }
    __syncthreads();
    const __half *cache = DP(const __half, 2);
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    float o[HY_HB][2];
    #pragma unroll
    for (int a = 0; a < HY_HB; ++a) {
        o[a][0] = o[a][1] = 0.f;
    }
    for (int64_t c0 = i0; c0 < i1; c0 += HY_KC) {
        /* the scores: warp w the keys c0 + 4 w .. + 3 */
        #pragma unroll
        for (int u = 0; u < HY_KC / 8; ++u) {
            const int kk = warp * (HY_KC / 8) + u;
            const int64_t ii = c0 + kk;
            float d[HY_HB];
            #pragma unroll
            for (int a = 0; a < HY_HB; ++a) {
                d[a] = 0.f;
            }
            if (ii < i1) {
                const __half2 *kr = (const __half2 *)(cache + (size_t)HY_KEY(sel, lo, ii) * HY_DK);
                #pragma unroll
                for (int i = lane; i < HY_DK / 2; i += 32) {
                    const float2 kv = __half22float2(kr[i]);
                    #pragma unroll
                    for (int a = 0; a < HY_HB; ++a) {
                        d[a] += qs[a][2 * i] * kv.x + qs[a][2 * i + 1] * kv.y;
                    }
                }
            }
            #pragma unroll
            for (int a = 0; a < HY_HB; ++a) {
                for (int s = 16; s > 0; s >>= 1) {
                    d[a] += __shfl_xor_sync(RC_FULL_MASK, d[a], s);
                }
            }
            if (lane < HY_HB) {
                float v = 0.f;
                #pragma unroll
                for (int a = 0; a < HY_HB; ++a) {
                    v = a == lane ? d[a] : v;
                }
                ps[lane][kk] = ii < i1 ? v : -INFINITY;
            }
        }
        __syncthreads();
        /* the online softmax: warp a for head a */
        if (warp < HY_HB) {
            const float sv = ps[warp][lane];
            float mx = sv;
            for (int s = 16; s > 0; s >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(RC_FULL_MASK, mx, s));
            }
            const float mo = st[warp][0], mn = fmaxf(mo, mx);
            const float pv = sv == -INFINITY ? 0.f : expf(sv - mn);
            float sum = pv;
            for (int s = 16; s > 0; s >>= 1) {
                sum += __shfl_xor_sync(RC_FULL_MASK, sum, s);
            }
            ps[warp][lane] = pv;
            __syncwarp();
            if (lane == 0) {
                const float f = mo == -INFINITY ? 0.f : expf(mo - mn);
                st[warp][0] = mn;
                st[warp][1] = st[warp][1] * f + sum;
                st[warp][2] = f;
            }
        }
        __syncthreads();
        /* the outputs: values 2 tid, 2 tid + 1 of each head */
        #pragma unroll
        for (int a = 0; a < HY_HB; ++a) {
            o[a][0] *= st[a][2];
            o[a][1] *= st[a][2];
        }
        const int kn = (int)(i1 - c0 < HY_KC ? i1 - c0 : HY_KC);
        #pragma unroll 8
        for (int kk = 0; kk < kn; ++kk) {
            const float2 v = __half22float2(
                ((const __half2 *)(cache + (size_t)HY_KEY(sel, lo, c0 + kk) * HY_DK))[threadIdx.x]);
            #pragma unroll
            for (int a = 0; a < HY_HB; ++a) {
                o[a][0] += ps[a][kk] * v.x;
                o[a][1] += ps[a][kk] * v.y;
            }
        }
        __syncthreads();
    }
    float *part = DP(float, 11);
    #pragma unroll
    for (int a = 0; a < HY_HB; ++a) {
        const int h = h0 + a;
        if (part != NULL) {
            float *pp = part + (((size_t)j * H + h) * ns + z) * 514;
            pp[2 + 2 * threadIdx.x] = o[a][0];
            pp[3 + 2 * threadIdx.x] = o[a][1];
            if (threadIdx.x == 0) {
                pp[0] = st[a][0];
                pp[1] = st[a][1];
            }
        } else {
            const float mx = st[a][0], sink = DP(const float, 4)[h];
            const float den = st[a][1] + expf(sink - mx);
            float *out = DP(float, 5) + ((size_t)j * H + h) * 512;
            out[2 * threadIdx.x] = o[a][0] / den;
            out[2 * threadIdx.x + 1] = o[a][1] / den;
        }
    }
}

/* The ranges of a split GP_HY_ATTN with the sink: out = sum_z o_z e^(m_z -
 * M) / (sum_z l_z e^(m_z - M) + e^(sink - M)). A block of 512 for each head
 * and query. */
__global__ void __launch_bounds__(512) k_hy_attn_join(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    const int h = blockIdx.x, j = blockIdx.y, H = DI(8), ns = HY_NS, c = threadIdx.x;
    const float *pp = DP(const float, 11) + ((size_t)j * H + h) * ns * 514;
    const float sink = DP(const float, 4)[h];
    float M = sink;
    for (int z = 0; z < ns; ++z) {
        M = fmaxf(M, pp[(size_t)z * 514]);
    }
    float den = expf(sink - M), v = 0.f;
    for (int z = 0; z < ns; ++z) {
        const float mz = pp[(size_t)z * 514];
        if (mz == -INFINITY) {
            continue;
        }
        const float f = expf(mz - M);
        den += pp[(size_t)z * 514 + 1] * f;
        v += pp[(size_t)z * 514 + 2 + c] * f;
    }
    DP(float, 5)[((size_t)j * H + h) * 512 + c] = v / den;
}
__global__ void __launch_bounds__(256, 1) k_hy_attn_tc(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    extern __shared__ __align__(16) unsigned char hasm[];
    __half (*Qs)[HA_LD] = (__half (*)[HA_LD])hasm;
    __half (*Ks)[HA_LD] = (__half (*)[HA_LD])(hasm + 64 * HA_LD * 2);
    float (*Ss)[HA_KC + 1] = (float (*)[HA_KC + 1])(hasm + (64 + HA_KC) * HA_LD * 2);
    __shared__ float rm[64], rl[64], rs[64];
    /* with the indexer's keys (operand 13) one query a block (the queries' lists differ) */
    const int H = DI(8), t = DI(7), win = DI(9), qpb = hy_sel(r, e, 0) ? 1 : 64 / H;
    const int j0 = blockIdx.x * qpb;
    const int64_t pos = di(r, e, 6);
    const int jl = j0 + qpb - 1 < t ? j0 + qpb - 1 : t - 1;
    const int64_t lo_b = hy_lo(pos + j0, win), hi_b = pos + jl;
    const int *sel = hy_sel(r, e, j0);
    const int64_t nkb = sel ? DP(const int, 14)[j0] : hi_b - lo_b + 1;
    const __half *cache = DP(const __half, 2);
    for (int i = threadIdx.x; i < 64 * HY_DK; i += 256) {
        const int row = i / HY_DK, c = i % HY_DK, j = j0 + row / H;
        Qs[row][c] = __float2half_rn(row / H < qpb && j < t ? hy_qv(r, e, j, row % H, c, pos + j) : 0.f);
    }
    if (threadIdx.x < 64) {
        rm[threadIdx.x] = -INFINITY;
        rl[threadIdx.x] = 0.f;
    }
    const int lane = threadIdx.x % 32, w = threadIdx.x / 32, g = lane / 4, c = lane % 4;
    const int h0 = 16 * (w % 4), kt = 8 * (w / 4), d0 = 256 * (w / 4);
    float o[32][4];
    #pragma unroll
    for (int n = 0; n < 32; ++n) {
        o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    }
    for (int64_t i0 = 0; i0 < nkb; i0 += HA_KC) {
        __syncthreads();
        for (int i = threadIdx.x; i < HA_KC * (HY_DK / 8); i += 256) {
            const int kk = i / (HY_DK / 8), c8 = (i % (HY_DK / 8)) * 8;
            uint4 u = make_uint4(0u, 0u, 0u, 0u);
            if (i0 + kk < nkb) {
                u = *(const uint4 *)(cache + (size_t)HY_KEY(sel, lo_b, i0 + kk) * HY_DK + c8);
            }
            *(uint4 *)&Ks[kk][c8] = u;
        }
        __syncthreads();
        float s[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll 4
        for (int k0 = 0; k0 < HY_DK; k0 += 16) {
            uint32_t a[4], b[2];
            a[0] = *(const uint32_t *)&Qs[h0 + g][k0 + 2 * c];
            a[1] = *(const uint32_t *)&Qs[h0 + g + 8][k0 + 2 * c];
            a[2] = *(const uint32_t *)&Qs[h0 + g][k0 + 2 * c + 8];
            a[3] = *(const uint32_t *)&Qs[h0 + g + 8][k0 + 2 * c + 8];
            b[0] = *(const uint32_t *)&Ks[kt + g][k0 + 2 * c];
            b[1] = *(const uint32_t *)&Ks[kt + g][k0 + 2 * c + 8];
            mma16816(s, a, b);
        }
        Ss[h0 + g][kt + 2 * c] = s[0];
        Ss[h0 + g][kt + 2 * c + 1] = s[1];
        Ss[h0 + g + 8][kt + 2 * c] = s[2];
        Ss[h0 + g + 8][kt + 2 * c + 1] = s[3];
        __syncthreads();
        if (threadIdx.x < 64) {
            const int row = threadIdx.x, j = j0 + row / H;
            const int64_t p = pos + j, lo = hy_lo(p, win);
            float sv[HA_KC];
            float mo = rm[row], mn = mo;
            #pragma unroll
            for (int kk = 0; kk < HA_KC; ++kk) {
                const int64_t m = lo_b + i0 + kk;
                const bool live = row / H < qpb && j < t && (sel ? i0 + kk < nkb : m >= lo && m <= p);
                sv[kk] = live ? Ss[row][kk] : -INFINITY;
                mn = fmaxf(mn, sv[kk]);
            }
            const float sc = mn == -INFINITY ? 1.f : expf(mo - mn);
            float l = rl[row] * sc;
            __half *pr = (__half *)&Ss[row][0];
            #pragma unroll
            for (int kk = 0; kk < HA_KC; ++kk) {
                const __half ph = __float2half_rn(sv[kk] == -INFINITY ? 0.f : expf(sv[kk] - mn));
                pr[kk] = ph;
                l += __half2float(ph);
            }
            rm[row] = mn;
            rl[row] = l;
            rs[row] = sc;
        }
        __syncthreads();
        const float sc0 = rs[h0 + g], sc1 = rs[h0 + g + 8];
        const __half *p0 = (const __half *)&Ss[h0 + g][0], *p1 = (const __half *)&Ss[h0 + g + 8][0];
        uint32_t a[4];
        a[0] = *(const uint32_t *)&p0[2 * c];
        a[1] = *(const uint32_t *)&p1[2 * c];
        a[2] = *(const uint32_t *)&p0[2 * c + 8];
        a[3] = *(const uint32_t *)&p1[2 * c + 8];
        const int mat = lane / 8, rr = lane % 8;
        #pragma unroll
        for (int n = 0; n < 32; n += 2) {
            o[n][0] *= sc0;
            o[n][1] *= sc0;
            o[n][2] *= sc1;
            o[n][3] *= sc1;
            o[n + 1][0] *= sc0;
            o[n + 1][1] *= sc0;
            o[n + 1][2] *= sc1;
            o[n + 1][3] *= sc1;
            uint32_t bb[4];
            ldsm_x4_trans(bb, &Ks[(mat & 1) * 8 + rr][d0 + 8 * n + (mat >> 1) * 8]);
            uint32_t b0[2] = {bb[0], bb[1]}, b1[2] = {bb[2], bb[3]};
            mma16816(o[n], a, b0);
            mma16816(o[n + 1], a, b1);
        }
    }
    __syncthreads();
    const float *sink = DP(const float, 4);
    float *out = DP(float, 5);
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int row = h0 + g + 8 * half, j = j0 + row / H, h = row % H;
        if (row / H >= qpb || j >= t) {
            continue;
        }
        const float den = rl[row] + expf(sink[h] - rm[row]);
        const float inv = den > 0.f ? 1.f / den : 0.f;
        float *orow = out + ((size_t)j * H + h) * 512;
        #pragma unroll
        for (int n = 0; n < 32; ++n) {
            const int d = d0 + 8 * n + 2 * c;
            *(float2 *)&orow[d] = make_float2(o[n][2 * half] * inv, o[n][2 * half + 1] * inv);
        }
    }
}

template <int T>
__global__ void __launch_bounds__(256) k_q8g_gemv(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    const int rows = DI(3), cols = DI(4), t = DI(5), groups = DI(6) > 1 ? DI(6) : 1;
    const int64_t xr = di(r, e, 7), xg = di(r, e, 8);
    const int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) {
        return;
    }
    const int gi = row / (rows / groups);
    const uint8_t *w = DP(const uint8_t, 1) + (size_t)row * (cols / 32) * 34;
    const float *x = DP(const float, 0) + (size_t)gi * xg;
    float acc[T];
    #pragma unroll
    for (int u = 0; u < T; ++u) {
        acc[u] = 0.f;
    }
    for (int b = 0; b < cols / 32; ++b) {
        const float wv = q8_w(w, 32 * b + lane);
        #pragma unroll
        for (int u = 0; u < T; ++u) {
            if (u < t) {
                acc[u] += wv * x[(size_t)u * xr + 32 * b + lane];
            }
        }
    }
    float *out = DP(float, 2);
    #pragma unroll
    for (int u = 0; u < T; ++u) {
        float v = acc[u];
        for (int s = 16; s > 0; s >>= 1) {
            v += __shfl_xor_sync(RC_FULL_MASK, v, s);
        }
        if (lane == 0 && u < t) {
            out[(size_t)u * rows + row] = v;
        }
    }
}
/* k_q8g_gemv's rows 4 values a lane: two halfword loads of the int8 values (Q8_0's blocks are 34 bytes)
 * and a float4 of x; LPR lanes a row (16: two rows a warp, k_b's 192 columns), 8 warps a block. x, xr,
 * xg 16-byte aligned (GP_Q8_GLINEAR checks; else k_q8g_gemv; RECLANK_GPU_Q8G4=0 too). k_q8g_gemv's
 * byte a lane took k_b 26.6 and v_b 24.7 us (250 and 360 GB/s) of a layer of 64 heads on the RTX 3090;
 * this form, the GPU's part of a step's layer 385 -> 367 us (median). The sums of 4 products a lane:
 * a new order (check_hy4_ops: the same dB against the reference). */
template <int T, int LPR>
__global__ void __launch_bounds__(256) k_q8g_gemv4(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    constexpr int RPW = 32 / LPR;
    const int rows = DI(3), cols = DI(4), t = DI(5), groups = DI(6) > 1 ? DI(6) : 1;
    const int64_t xr = di(r, e, 7), xg = di(r, e, 8);
    const int lane = threadIdx.x % 32, li = lane % LPR;
    const int row = (blockIdx.x * 8 + threadIdx.x / 32) * RPW + lane / LPR;
    const bool live = row < rows;
    const int rr = live ? row : rows - 1;     /* (every lane in the shuffles) */
    const int gi = rr / (rows / groups);
    const uint8_t *w = DP(const uint8_t, 1) + (size_t)rr * (cols / 32) * 34;
    const float *x = DP(const float, 0) + (size_t)gi * xg;
    float acc[T];
    #pragma unroll
    for (int u = 0; u < T; ++u) {
        acc[u] = 0.f;
    }
    for (int g = li; g < cols / 4; g += LPR) {
        const uint8_t *blk = w + (size_t)(g / 8) * 34;
        const uint16_t *q = (const uint16_t *)(blk + 2 + 4 * (g % 8));
        const uint32_t a = q[0], c = q[1];
        const float d = __half2float(__ushort_as_half(*(const uint16_t *)blk));
        const float w0 = (float)(int8_t)(a & 255), w1 = (float)(int8_t)(a >> 8);
        const float w2 = (float)(int8_t)(c & 255), w3 = (float)(int8_t)(c >> 8);
        #pragma unroll
        for (int u = 0; u < T; ++u) {
            if (u < t) {
                const float4 xv = *(const float4 *)(x + (size_t)u * xr + 4 * g);
                acc[u] += d * (w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w);
            }
        }
    }
    float *out = DP(float, 2);
    #pragma unroll
    for (int u = 0; u < T; ++u) {
        float v = acc[u];
        #pragma unroll
        for (int s = LPR / 2; s > 0; s >>= 1) {
            v += __shfl_xor_sync(RC_FULL_MASK, v, s);
        }
        if (li == 0 && live && u < t) {
            out[(size_t)u * rows + row] = v;
        }
    }
}
__global__ void __launch_bounds__(256) k_q8g_tile(const gp_rec *r, const int64_t *e)
{
    __shared__ float ws[Q8G_BK][Q8G_BM + 4], xs_[Q8G_BK][Q8G_BN + 4];
    const int rows = DI(3), cols = DI(4), t = DI(5), groups = DI(6) > 1 ? DI(6) : 1;
    const int r0 = blockIdx.x * Q8G_BM, j0 = blockIdx.y * Q8G_BN;
    const int gi = r0 / (rows / groups);
    PDL_START();
    const uint8_t *w = DP(const uint8_t, 1);
    const size_t rb = (size_t)(cols / 32) * 34;
    const int64_t xr = di(r, e, 7);
    const float *x = DP(const float, 0) + (size_t)gi * di(r, e, 8);
    const int tr = threadIdx.x / 16, tc = threadIdx.x % 16;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < cols; k0 += Q8G_BK) {
        for (int zi = threadIdx.x; zi < Q8G_BM * Q8G_BK; zi += 256) {
            const int rr = zi / Q8G_BK, kk = zi % Q8G_BK;
            ws[kk][rr] = r0 + rr < rows ? q8_w(w + (size_t)(r0 + rr) * rb, k0 + kk) : 0.f;
            const int jj = j0 + rr;
            xs_[kk][rr] = jj < t ? x[(size_t)jj * xr + k0 + kk] : 0.f;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < Q8G_BK; ++kk) {
            float a[4], b[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                a[u] = ws[kk][tr * 4 + u];
                b[u] = xs_[kk][tc * 4 + u];
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    acc[u][v] += a[u] * b[v];
                }
            }
        }
        __syncthreads();
    }
    float *out = DP(float, 2);
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        const int jj = j0 + tc * 4 + v;
        if (jj < t) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (r0 + tr * 4 + u < rows) {
                    out[(size_t)jj * rows + r0 + tr * 4 + u] = acc[u][v];
                }
            }
        }
    }
}

/* GP_HY_ENGRAM_ROWS: codes [n, dim] (E4M3), lnorm [ncol, dim], out [n, dim],
 * n, dim, ncol, eps: each row's values (e4m3f), divided by their RMS, times
 * the lookup norm of its column (row % ncol). A warp a row (dim <= 128). */
__global__ void __launch_bounds__(256) k_hy_engram_rows(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    const int64_t n = di(r, e, 3), row = (int64_t)blockIdx.x * 8 + threadIdx.x / 32;
    const int dim = DI(4), ncol = DI(5), lane = threadIdx.x % 32;
    if (row >= n) {
        return;
    }
    const uint8_t *cd = DP(const uint8_t, 0) + (size_t)row * dim;
    float v[4], ss = 0.f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int c = lane + 32 * u;
        v[u] = c < dim ? e4m3f(cd[c]) : 0.f;
        ss += v[u] * v[u];
    }
    for (int s = 16; s > 0; s >>= 1) {
        ss += __shfl_xor_sync(RC_FULL_MASK, ss, s);
    }
    const float rs = rsqrtf(ss / (float)dim + df(r, e, 6));
    const float *ln = DP(const float, 1) + (size_t)(row % ncol) * dim;
    float *out = DP(float, 2) + (size_t)row * dim;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int c = lane + 32 * u;
        if (c < dim) {
            out[c] = v[u] * rs * ln[c];
        }
    }
}

/* GP_HY_ENGRAM: kv [t, (hc + 1) hid] (engram_kv of the rows), bias [hc + 1,
 * hid], gate [hc, hid], gamma [hid], hcs [hc, hid], H [t, hc hid], t, hid,
 * hc, eps (Hy4Model.engram): key_i = kv_i + b_i, value = kv_hc + b_hc;
 * d = sum(rms(H_i) rms(key_i) gate_i) / sqrt(hid), g = sigmoid(sign(d)
 * sqrt(max(|d|, 1e-6))); H_i += rms(value) gamma (g + hcs_i). A block for each
 * stream and token. */
__global__ void __launch_bounds__(1024) k_hy_engram(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    const int i = blockIdx.x, j = blockIdx.y, hid = DI(7), hc = DI(8);
    const float eps = df(r, e, 9);
    const float *kv = DP(const float, 0) + (size_t)j * (hc + 1) * hid, *b = DP(const float, 1);
    const float *gw = DP(const float, 2) + (size_t)i * hid;
    float *h = DP(float, 5) + ((size_t)j * hc + i) * hid;
    float sh = 0.f, sk = 0.f, sd = 0.f, sv = 0.f;
    for (int c = threadIdx.x; c < hid; c += blockDim.x) {
        const float x = h[c], k = kv[(size_t)i * hid + c] + b[(size_t)i * hid + c];
        const float v = kv[(size_t)hc * hid + c] + b[(size_t)hc * hid + c];
        sh += x * x;
        sk += k * k;
        sd += x * k * gw[c];
        sv += v * v;
    }
    sh = block_sum(sh);
    sk = block_sum(sk);
    sd = block_sum(sd);
    sv = block_sum(sv);
    const float d = sd * rsqrtf(sh / (float)hid + eps) * rsqrtf(sk / (float)hid + eps) * rsqrtf((float)hid);
    const float gt = 1.f / (1.f + expf(-copysignf(sqrtf(fmaxf(fabsf(d), 1e-6f)), d)));
    const float rv = rsqrtf(sv / (float)hid + eps);
    const float *gamma = DP(const float, 3), *hcs = DP(const float, 4) + (size_t)i * hid;
    for (int c = threadIdx.x; c < hid; c += blockDim.x) {
        const float v = kv[(size_t)hc * hid + c] + b[(size_t)hc * hid + c];
        h[c] += v * rv * gamma[c] * (gt + hcs[c]);
    }
}

/* The forms of this unit's template kernels that other units launch (build.py --instances). */
template __global__ void k_q8g_gemv<1>(gp_rec const*, long const*);
template __global__ void k_q8g_gemv<4>(gp_rec const*, long const*);
template __global__ void k_q8g_gemv<8>(gp_rec const*, long const*);
template __global__ void k_q8g_gemv4<1, 16>(gp_rec const*, long const*);
template __global__ void k_q8g_gemv4<1, 32>(gp_rec const*, long const*);
template __global__ void k_q8g_gemv4<4, 16>(gp_rec const*, long const*);
template __global__ void k_q8g_gemv4<4, 32>(gp_rec const*, long const*);
template __global__ void k_q8g_gemv4<8, 16>(gp_rec const*, long const*);
template __global__ void k_q8g_gemv4<8, 32>(gp_rec const*, long const*);

/* GP_HY_IDX_POOL: vg [t, 2 d] (the value and gate of each token: indexer_compressor_value and _gate of
 * its normed key), ivg [*, 2 d] (their cache), pooled [*, d] (the pooled keys), ape [kp, d], pnorm [d],
 * cs [*, rd / 2] (the rope of the layer), pos, t, d, kp, rd, eps. k_hy_idx_put: the rows of the run
 * into ivg; k_hy_idx_pool: each group g that the run completes (its last position kp g + kp - 1 in
 * pos .. pos + t - 1): the sum of its values weighted by the softmax over its kp tokens of gate + ape
 * (each column apart), RMS-normed (pnorm), the last rd values turned at position kp g, into pooled[g]
 * (Hy4Model.index_keep). A block of d threads for each group. */
__global__ void __launch_bounds__(512) k_hy_idx_put(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    const int j = blockIdx.x, w = 2 * DI(8);
    const int64_t p = di(r, e, 6) + j;
    for (int c = threadIdx.x; c < w; c += blockDim.x) {
        DP(float, 1)[(size_t)p * w + c] = DP(const float, 0)[(size_t)j * w + c];
    }
}

__global__ void __launch_bounds__(512) k_hy_idx_pool(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    const int t = DI(7), d = DI(8), kp = DI(9), rd = DI(10), c = threadIdx.x;
    const int64_t pos = di(r, e, 6), g = pos / kp + blockIdx.x, last = g * kp + kp - 1;
    if (last < pos || last >= pos + t) {
        return;
    }
    __shared__ float y[512];
    const float *ivg = DP(const float, 1), *ape = DP(const float, 3);
    float v[8], lg[8], mx = -INFINITY;
    for (int i = 0; i < kp; ++i) {
        const float *row = ivg + (size_t)(g * kp + i) * 2 * d;
        v[i] = row[c];
        lg[i] = row[d + c] + ape[(size_t)i * d + c];
        mx = fmaxf(mx, lg[i]);
    }
    float den = 0.f;
    for (int i = 0; i < kp; ++i) {
        lg[i] = expf(lg[i] - mx);
        den += lg[i];
    }
    float pk = 0.f;
    for (int i = 0; i < kp; ++i) {
        pk += lg[i] / den * v[i];
    }
    const float ss = block_sum(pk * pk);
    y[c] = pk * rsqrtf(ss / (float)d + df(r, e, 11)) * DP(const float, 4)[c];
    __syncthreads();
    float out = y[c];
    if (c >= d - rd) {
        const int rc = c - (d - rd), i = rc / 2;
        const float2 cs = DP(const float2, 5)[(size_t)(g * kp) * (rd / 2) + i];
        const float a = y[d - rd + 2 * i], b = y[d - rd + 2 * i + 1];
        out = rc % 2 == 0 ? a * cs.x - b * cs.y : a * cs.y + b * cs.x;
    }
    DP(float, 2)[(size_t)g * d + c] = out;
}

/* GP_HY_IDX_SCORE: iq [t, IH d] (indexer_attn_q_b of the q latent), wts [t, IH] (indexer_proj x),
 * pooled [*, d], cs, pos, t, IH, d, kp, scale, scores [t, stride], stride, rd: the score of each pool g
 * the query at p = pos + j sees (g < p / kp): sum over the heads of relu(q_h . pooled[g]) wts_h scale,
 * q_h with its last rd values turned at p. A block for HS_PB pools of a query, a warp a pool. */
__global__ void __launch_bounds__(256) k_hy_idx_score(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    const int j = blockIdx.y, IH = DI(6), d = DI(7), kp = DI(8), rd = DI(12);
    const int64_t p = di(r, e, 4) + j, nv = p / kp, g0 = (int64_t)blockIdx.x * HS_PB;
    if (g0 >= nv) {
        return;
    }
    __shared__ __align__(16) float qs[HS_QMAX];
    __shared__ float ws[32];
    const float *q = DP(const float, 0) + (size_t)j * IH * d;
    for (int i = threadIdx.x; i < IH * d; i += blockDim.x) {
        const int c = i % d;
        float v = q[i];
        if (c >= d - rd) {
            const int rc = c - (d - rd), k = rc / 2;
            const float2 cs = DP(const float2, 3)[(size_t)p * (rd / 2) + k];
            const float a = q[i - c + d - rd + 2 * k], b = q[i - c + d - rd + 2 * k + 1];
            v = rc % 2 == 0 ? a * cs.x - b * cs.y : a * cs.y + b * cs.x;
        }
        qs[i] = v;
    }
    if (threadIdx.x < IH) {
        ws[threadIdx.x] = DP(const float, 1)[(size_t)j * IH + threadIdx.x] * df(r, e, 9);
    }
    __syncthreads();
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, nw = blockDim.x / 32;
    const int64_t g1 = g0 + HS_PB < nv ? g0 + HS_PB : nv;
    const float *pooled = DP(const float, 2);
    float *out = DP(float, 10) + (size_t)j * di(r, e, 11);
    for (int64_t g = g0 + warp; g < g1; g += nw) {
        const float *kr = pooled + (size_t)g * d;
        float acc = 0.f;
        for (int h = 0; h < IH; ++h) {
            float s = 0.f;
            for (int c = lane; c < d; c += 32) {
                s += qs[h * d + c] * kr[c];
            }
            for (int o = 16; o > 0; o >>= 1) {
                s += __shfl_xor_sync(RC_FULL_MASK, s, o);
            }
            acc += fmaxf(s, 0.f) * ws[h];
        }
        if (lane == 0) {
            out[g] = acc;
        }
    }
}

/* GP_HY_EXPAND: psel [t, kpn] (the chosen pools of each query, ascending: GP_DS_TOPK), pcnt [t], sel
 * [t, maxk], cnt [t], pos, t, kp, kpn, maxk: the positions of the chosen pools, then the query's own
 * group up to it (the tail), ascending. A block for each query. */
__global__ void __launch_bounds__(256) k_hy_expand(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    const int j = blockIdx.x, kp = DI(6), kpn = DI(7), maxk = DI(8);
    const int64_t p = di(r, e, 4) + j, tail0 = p / kp * kp;
    const int n = DP(const int, 1)[j], nt = (int)(p - tail0 + 1);
    const int *ps = DP(const int, 0) + (size_t)j * kpn;
    int *sel = DP(int, 2) + (size_t)j * maxk;
    for (int i = threadIdx.x; i < n * kp + nt; i += blockDim.x) {
        sel[i] = i < n * kp ? ps[i / kp] * kp + i % kp : (int)(tail0 + i - n * kp);
    }
    if (threadIdx.x == 0) {
        DP(int, 3)[j] = n * kp + nt;
    }
}


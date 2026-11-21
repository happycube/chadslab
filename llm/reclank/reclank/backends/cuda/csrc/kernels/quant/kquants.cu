#include "rc_all.cuh"
__global__ void __launch_bounds__(32 * KQ_SPLIT) k_kq_linear_split(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    __shared__ float red[KQ_SPLIT][MT_MAX];
    int row = blockIdx.x, w = threadIdx.x / 32;
    int rows = DI(6), cols = DI(7), type = DI(5), t = DI(8);
    const uint8_t *wr = DP(const uint8_t, 4) + (size_t)row * kq_row_bytes(type, cols);
    for (int j = 0; j < t; ++j) {
        float v = kq_row_part(type, wr, DP(const float, 3) + (size_t)j * cols, cols, w, KQ_SPLIT);
        if (threadIdx.x % 32 == 0) {
            red[w][j] = v;
        }
    }
    __syncthreads();
    if (threadIdx.x < t) {
        float s = 0.f;
        #pragma unroll
        for (int k = 0; k < KQ_SPLIT; ++k) {
            s += red[k][threadIdx.x];
        }
        DP(float, 9)[(size_t)threadIdx.x * rows + row] = s;
    }
}

/* RECLANK_GPU_KQ_SPLIT=0 keeps k_kq_linear (a warp for each row), for a
 * test. */
int kq_split_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RECLANK_GPU_KQ_SPLIT");
        on = !(v && v[0] == '0');
    }
    return on;
}

/* GP_KQ_LINEAR: xq, xs, xm, x, w, type, rows, cols, t, out. */
__global__ void k_kq_linear(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    int row = blockIdx.x * KQ_RPB + threadIdx.x / 32;
    int rows = DI(6), cols = DI(7), type = DI(5), t = DI(8);
    if (row >= rows) {
        return;
    }
    const uint8_t *w = DP(const uint8_t, 4) + (size_t)row * kq_row_bytes(type, cols);
    for (int j = 0; j < t; ++j) {
        float v = kq_row(type, w, DP(const float, 3) + (size_t)j * cols, cols);
        if (threadIdx.x % 32 == 0) {
            DP(float, 9)[(size_t)j * rows + row] = v;
        }
    }
}

/* GP_SIGMUL: x, g, out, n. out = x sigmoid(g). */
__global__ void k_sigmul(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < di(r, e, 3)) {
        DP(float, 2)[i] = DP(const float, 0)[i] / (1.f + expf(-DP(const float, 1)[i]));
    }
}

/* GP_Q16: x, out, n (a multiple of 128): the int16 values, then a float32
 * scale for each 128 (ops_qwen.c gp_q16_body); a warp for each 128. GP_DQ16:
 * in, x, n. */
__global__ void k_q16(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    const int64_t n = di(r, e, 2), b = (int64_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (b >= n / 128) {
        return;
    }
    float4 v = ((const float4 *)(DP(const float, 0) + 128 * b))[lane];
    float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    for (int o = 16; o > 0; o >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(RC_FULL_MASK, m, o));
    }
    const float inv = m > 0.f ? 32767.f / m : 0.f;
    uint8_t *out = DP(uint8_t, 1);
    ((short4 *)((int16_t *)out + 128 * b))[lane] =
        make_short4((short)__float2int_rn(v.x * inv), (short)__float2int_rn(v.y * inv),
                    (short)__float2int_rn(v.z * inv), (short)__float2int_rn(v.w * inv));
    if (lane == 0) {
        ((float *)(out + 2 * n))[b] = m / 32767.f;
    }
}

__global__ void k_dq16(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    const int64_t n = di(r, e, 2), b = (int64_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (b >= n / 128) {
        return;
    }
    const uint8_t *in = DP(const uint8_t, 0);
    const float s = ((const float *)(in + 2 * n))[b];
    short4 q = ((const short4 *)((const int16_t *)in + 128 * b))[lane];
    ((float4 *)(DP(float, 1) + 128 * b))[lane] = make_float4(q.x * s, q.y * s, q.z * s, q.w * s);
}

__global__ void k_router_topk(const gp_rec *r, const int64_t *e, const gp_rec *r2)
{
    PDL_START();
    int j = blockIdx.x, E = DI(2), k = DI(3);
    const float *l = DP(const float, 0) + (size_t)j * E;
    /* operands 6 and 7 (or none): map (the slot of each expert on the GPU,
     * or -1) and bias: the choice takes the logit + bias of each expert on
     * the GPU (RECLANK_GPU_RESIDENT_BIAS), the weights the plain softmax.
     * Operands 8 and 9 (or none): swap and sel: from the lightest, a chosen
     * expert not on the GPU gives its place to the best expert on the GPU
     * not chosen when that one has at least swap times its weight (the first
     * that has none ends it), and sel (or null) gets the choice before the
     * swaps, for HotCache (RECLANK_GPU_HOT_SWAP). */
    const int *map = r->tag[6] == GP_T_NONE ? NULL : DP(const int, 6);
    const float wb = map != NULL ? expf(df(r, e, 7)) : 1.f;
    const float swap = map != NULL && r->tag[8] != GP_T_NONE ? df(r, e, 8) : 0.f;
    int *sel = map != NULL && r->tag[9] != GP_T_NONE ? DP(int, 9) : NULL;
    float p[4];
    float m = -INFINITY;
    for (int u = 0; u < 4; ++u) {
        int x = threadIdx.x + 256 * u;
        p[u] = x < E ? l[x] : -INFINITY;
        m = fmaxf(m, p[u]);
    }
    m = block_max(m);
    float s = 0.f;
    for (int u = 0; u < 4; ++u) {
        int x = threadIdx.x + 256 * u;
        p[u] = x < E ? expf(p[u] - m) : -1.f;
        s += x < E ? p[u] : 0.f;
        if (map != NULL && x < E && map[x] >= 0) {
            p[u] *= wb;             /* (the sum s has the plain values) */
        }
    }
    s = block_sum(s);
    float vs = 0.f;
    float *val = DP(float, 4) + (size_t)j * k;
    int *idx = DP(int, 5) + (size_t)j * k;
    for (int s2 = 0; s2 < k; ++s2) {
        float bv = -1.f;
        int bi = 0x7fffffff;
        for (int u = 0; u < 4; ++u) {
            int x = threadIdx.x + 256 * u;
            if (p[u] >= 0.f && (p[u] > bv || (p[u] == bv && x < bi))) {
                bv = p[u];
                bi = x;
            }
        }
        block_argmax(bv, bi, &bv, &bi);
        if (map != NULL) {
            bv = expf(l[bi] - m);   /* the plain value of the choice */
        }
        if (threadIdx.x == 0) {
            idx[s2] = bi;
            val[s2] = bv / s;
        }
        vs += bv / s;
        if (bi % 256 == (int)threadIdx.x) {
            p[bi / 256] = -1.f;
        }
    }
    __syncthreads();
    if (swap > 0.f) {
        if (sel != NULL && threadIdx.x < (unsigned)k) {
            sel[(size_t)j * k + threadIdx.x] = idx[threadIdx.x];
        }
        for (int s2 = k - 1; s2 >= 0; --s2) {
            const int c = idx[s2];
            const float cv = val[s2];
            if (map[c] >= 0) {
                continue;
            }
            float bv = -1.f;
            int bi = 0x7fffffff;
            for (int u = 0; u < 4; ++u) {
                int x = threadIdx.x + 256 * u;
                if (x < E && p[u] >= 0.f && map[x] >= 0 && (p[u] > bv || (p[u] == bv && x < bi))) {
                    bv = p[u];
                    bi = x;
                }
            }
            block_argmax(bv, bi, &bv, &bi);
            if (bv < 0.f) {
                break;
            }
            const float cp = expf(l[bi] - m) / s;
            if (cp < swap * cv) {
                break;
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                idx[s2] = bi;
                val[s2] = cp;
            }
            vs += cp - cv;
            if (bi % 256 == (int)threadIdx.x) {
                p[bi / 256] = -1.f;
            }
            __syncthreads();
        }
    }
    if (threadIdx.x < (unsigned)k) {
        val[threadIdx.x] /= vs;
    }
    if (r2 != NULL) {
        __syncthreads();
        if (threadIdx.x == 0) {
            hot_split_body(r2, e);
        }
    }
}

/* GP_ATTN_PREP: qg, kk, vv, qn, kn, cos, sin, K, V, hs, pos, t, nq, nk, hd, rot, eps,
 * scale, qout, gate, kout[, f20] (gp_attn_prep_body of the CPU; with a null K the
 * key goes to kout, for GP_KV_WRITE; with a null gate, LFM2, qg holds the
 * query alone, hd values a head). One block of hd threads
 * for each (token, head). Operand 21 (or none: 0): 1 (RECLANK_QWEN_KV_F20SIM, a trial of the
 * quality of F20 rows) the keys and values written to K and V take the values of F20 rows; 2 K and V
 * are F20 rows (uint8, positions x nk x f20_row_bytes(hd): the F20 form of the first full attention
 * layer, qwen35.layer_kv_form), the values of form 1; 3 (RECLANK_QWEN_KV_ULPSIM, a control of the
 * trials) the last bit of each key and value flipped. */
__global__ void k_attn_prep(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    __shared__ float ys[1024];
    int nq = DI(12), nk = DI(13), hd = DI(14), rot = DI(15), half = rot / 2;
    int j = blockIdx.x / (nq + nk), h = blockIdx.x % (nq + nk), d = threadIdx.x;
    int64_t hs = di(r, e, 9), pos = di(r, e, 10);
    const float *src, *w;
    float *dst, sc;
    bool f20 = false;
    uint8_t *k20 = NULL;
    if (h < nq) {
        if (DP(float, 19) != NULL) {
            src = DP(const float, 0) + ((size_t)j * nq + h) * 2 * hd;
            DP(float, 19)[((size_t)j * nq + h) * hd + d] = src[hd + d];
        } else {
            src = DP(const float, 0) + ((size_t)j * nq + h) * hd;
        }
        dst = DP(float, 18) + ((size_t)j * nq + h) * hd;
        w = DP(const float, 3);
        sc = df(r, e, 17);
    } else {
        int kh = h - nq;
        src = DP(const float, 1) + ((size_t)j * nk + kh) * hd;
        f20 = DP(float, 7) != NULL && r->tag[21] != GP_T_NONE && DI(21) != 0;
        if (f20 && DI(21) == 2) {
            /* F20 rows: the value row now, the key row after the rope */
            const size_t rb = f20_row_bytes(hd), at = ((size_t)(pos + j) * nk + kh) * rb;
            k20 = DP(uint8_t, 7) + at;
            f20_store_warp(DP(const float, 2)[((size_t)j * nk + kh) * hd + d], DP(uint8_t, 8) + at, hd, d);
            dst = NULL;
        } else if (DP(float, 7) == NULL) {
            dst = DP(float, 20) + ((size_t)j * nk + kh) * hd;
        } else {
            size_t rs = kv_rs((size_t)hs, nk, hd);
            dst = DP(float, 7) + (size_t)kh * hs + (size_t)(pos + j) * rs;
            const float vv = DP(const float, 2)[((size_t)j * nk + kh) * hd + d];
            DP(float, 8)[(size_t)kh * hs + (size_t)(pos + j) * rs + d] =
                f20 && DI(21) == 3 ? __uint_as_float(__float_as_uint(vv) ^ 1u) : f20 ? f20_value_warp(vv) : vv;
        }
        w = DP(const float, 4);
        sc = 1.f;
    }
    float v = src[d];
    /* no norm weights (Nemotron): the rows as they are (w is null for the whole block) */
    float y = v;
    if (w != NULL) {
        float ss = block_sum(v * v);
        y = v * (1.f / sqrtf(ss / (float)hd + df(r, e, 16))) * w[d];
    }
    ys[d] = y;
    __syncthreads();
    const float *c = DP(const float, 5) + (size_t)j * rot, *sn = DP(const float, 6) + (size_t)j * rot;
    float o;
    if (d < half) {
        o = (ys[d] * c[d] - ys[d + half] * sn[d]) * sc;
    } else if (d < rot) {
        o = (ys[d] * c[d] + ys[d - half] * sn[d]) * sc;
    } else {
        o = y * sc;
    }
    if (k20 != NULL) {
        f20_store_warp(o, k20, hd, d);
    } else if (f20 && DI(21) == 3) {
        dst[d] = __uint_as_float(__float_as_uint(o) ^ 1u);
    } else {
        dst[d] = f20 ? f20_value_warp(o) : o;
    }
}

__global__ void k_gdn_conv(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    int kernel = DI(3), t = DI(13);
    int cd = 2 * DI(14) * DI(16) + DI(15) * DI(17);
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cd) {
        return;
    }
    const float *qkv = DP(const float, 0);
    float *conv = DP(float, 1), *cv = DP(float, 12), *log = DP(float, 19);
    const float *w = DP(const float, 2) + (size_t)c * kernel;
    /* (flag 4, KDA: a decay for each channel in the log, 3 k_dim values a head) */
    size_t lrow = (size_t)cd + (size_t)DI(15) * ((DI(20) & 4) ? 3 * DI(16) : DI(16) + DI(17) + 1);
    float hist[8];
    for (int j = 0; j < kernel - 1; ++j) {
        hist[j] = conv[(size_t)j * cd + c];
    }
    t = gdn_nreal(r, e);
    for (int i = 0; i < t; ++i) {
        if (log != NULL) {
            log[(size_t)i * lrow + c] = qkv[(size_t)i * cd + c];
        }
        float xin = qkv[(size_t)i * cd + c];
        float v = w[kernel - 1] * xin;
        for (int j = 0; j < kernel - 1; ++j) {
            v += w[j] * hist[j];
        }
        cv[(size_t)i * cd + c] = qw_silu(v);
        for (int j = 0; j < kernel - 2; ++j) {
            hist[j] = hist[j + 1];
        }
        hist[kernel - 2] = xin;
    }
    if (log == NULL) {
        for (int j = 0; j < kernel - 1; ++j) {
            conv[(size_t)j * cd + c] = hist[j];
        }
    }
}

/* k_gdn_heads: one block for each value head; thread e keeps column e of the
 * state of the head (KD values) in registers. KD = k_dim = v_dim = the
 * threads of the block. */
template <int KD>
__global__ void __launch_bounds__(KD) k_gdn_heads(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    __shared__ float qsh[KD], ksh[KD], dsh[KD];
    int kh = DI(14), vh = DI(15), t = gdn_nreal(r, e), flags = DI(20), tiled = flags & 1;
    int ch = (flags & 4) != 0;          /* KDA: a decay for each channel (see k_gdn_scan) */
    int kd = kh * KD, vd = vh * KD, cd = 2 * kd + vd;
    float *log = DP(float, 19);
    const int lh = ch ? 3 * KD : 2 * KD + 1;     /* the log of a head: k, delta, the decay(s) */
    size_t lrow = (size_t)cd + (size_t)vh * lh;
    int hv = blockIdx.x, c = threadIdx.x;
    int hk = tiled ? hv % kh : hv / (vh / kh);
    float *Sh = DP(float, 10) + (size_t)hv * KD * KD;
    float S[KD];
    #pragma unroll
    for (int d = 0; d < KD; ++d) {
        S[d] = Sh[(size_t)d * KD + c];
    }
    const float *cv = DP(const float, 12);
    float Aexp = expf(DP(const float, 7)[hv]), dtb = ch ? 0.f : DP(const float, 8)[hv];
    float eps = df(r, e, 18);
    for (int i = 0; i < t; ++i) {
        const float *row = cv + (size_t)i * cd;
        float qv = row[hk * KD + c], kv = row[kd + hk * KD + c];
        float nq = block_sum(qv * qv), nk = block_sum(kv * kv);
        qsh[c] = qv * (1.f / sqrtf(nq + 1e-6f) / sqrtf((float)KD));
        ksh[c] = kv * (1.f / sqrtf(nk + 1e-6f));
        float decay = 1.f;
        if (ch) {
            float g = Aexp * (DP(const float, 5)[(size_t)i * vd + (size_t)hv * KD + c] +
                              DP(const float, 8)[(size_t)hv * KD + c]);
            dsh[c] = expf(-5.f / (1.f + expf(-g)));
        } else {
            float av = DP(const float, 5)[(size_t)i * vh + hv] + dtb;
            float sp = av > 20.f ? av : log1pf(expf(av));
            decay = expf(-Aexp * sp);
        }
        __syncthreads();
        float beta = 1.f / (1.f + expf(-DP(const float, 6)[(size_t)i * vh + hv]));
        /* The updates of S use explicit roundings, as rc_gpu_gdn_commit does, so
         * a commit gives the state of plain steps. */
        float s1 = 0.f;
        #pragma unroll
        for (int d = 0; d < KD; ++d) {
            S[d] = __fmul_rn(S[d], ch ? dsh[d] : decay);
            s1 += ksh[d] * S[d];
        }
        float delta = (row[2 * kd + hv * KD + c] - s1) * beta;
        if (log != NULL) {
            float *lg = log + (size_t)i * lrow + cd + (size_t)hv * lh;
            lg[c] = ksh[c];
            lg[KD + c] = delta;
            if (ch) {
                lg[2 * KD + c] = dsh[c];
            } else if (c == 0) {
                lg[2 * KD] = decay;
            }
        }
        float o = 0.f;
        #pragma unroll
        for (int d = 0; d < KD; ++d) {
            S[d] = __fmaf_rn(ksh[d], delta, S[d]);
            o += qsh[d] * S[d];
        }
        float ss = block_sum(o * o);
        float inv = 1.f / sqrtf(ss / (float)KD + eps);
        size_t oi = (size_t)i * vd + (size_t)hv * KD + c;
        float zv = DP(const float, 4)[oi];
        float zg = (flags & 2) ? 1.f / (1.f + expf(-zv)) : qw_silu(zv);
        DP(float, 11)[oi] = o * inv * DP(const float, 9)[c] * zg;
        __syncthreads();
    }
    /* The padding rows (after nreal) get zeros: the products after read
     * them, and their buffer can hold anything (the packed temporaries of
     * ir/alloc.py; a NaN there made a router choose no expert). */
    for (int i = t; i < DI(13); ++i) {
        DP(float, 11)[(size_t)i * vd + (size_t)hv * KD + c] = 0.f;
    }
    if (log == NULL) {
        #pragma unroll
        for (int d = 0; d < KD; ++d) {
            Sh[(size_t)d * KD + c] = S[d];
        }
    }
}

/* The forms of this unit's template kernels that other units launch (build.py --instances). */
template __global__ void k_gdn_heads<128>(gp_rec const*, long const*);

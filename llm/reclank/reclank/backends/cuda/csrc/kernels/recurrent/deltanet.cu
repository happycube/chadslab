#include "rc_all.cuh"
/* ---------- the DeltaNet of a large group (no log): parallel forms ----------
 * k_gdn_heads runs one block for each value head (48 blocks) and three block
 * sums for each token: about 4 us a token, 1.25 s of a bf16 prompt of 8192
 * tokens. But only the state needs the order of the tokens, and each column
 * of the state is on its own: the norms of q and k, the decay and beta do
 * not read it, and the norm of the output is a pass after it. So:
 *
 *   k_gdn_conv_par  the convolution, one thread for each (token, channel)
 *                   (the same sums, in the same order, as k_gdn_conv);
 *   k_gdn_prep      q and k of each head to their norms (in place in cv),
 *                   decay and beta to operands 5 and 6 (in place), and the
 *                   last kernel - 1 inputs to the state of the convolution;
 *   k_gdn_scan      the state: GS threads for each column, each with KD / GS
 *                   values of it, the tokens in steps of GDN_TC in shared
 *                   memory; the output without its norm to operand 11;
 *   k_gdn_out       the norm of the output and the gate.
 *
 * The sums of a column go in GS parts, so the bits differ a little from those
 * of the steps. A group with a log (the MTP verify) keeps k_gdn_heads.
 *
 * Flag 4 (KDA, GLM-5.3): a decay for each channel of the keys, not each
 * head. Operand 5 is [t, vh KD] (f_b f_a x), dt_bias [vh KD], and the decay
 * exp(-5 sigmoid(exp(A_log[h]) (a + dt_bias))) scales row d of the state of
 * head h (k_gdn_scan<.., CH>: the decays of a step in shared memory too, in
 * steps of 16 tokens). */
__global__ void k_gdn_conv_par(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    int kernel = DI(3);
    int cd = 2 * DI(14) * DI(16) + DI(15) * DI(17);
    int c = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    if (c >= cd || i >= gdn_nreal(r, e)) {
        return;
    }
    const float *qkv = DP(const float, 0), *conv = DP(const float, 1);
    const float *w = DP(const float, 2) + (size_t)c * kernel;
    float v = w[kernel - 1] * qkv[(size_t)i * cd + c];
    for (int j = 0; j < kernel - 1; ++j) {
        int p = i - (kernel - 1) + j;
        float h = p >= 0 ? qkv[(size_t)p * cd + c] : conv[(size_t)(p + kernel - 1) * cd + c];
        v += w[j] * h;
    }
    DP(float, 12)[(size_t)i * cd + c] = qw_silu(v);
}

template <int KD>
__global__ void __launch_bounds__(KD) k_gdn_prep(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    int kh = DI(14), vh = DI(15), t = gdn_nreal(r, e), kernel = DI(3);
    int kd = kh * KD, cd = 2 * kd + vh * KD;
    int i = blockIdx.x, x = blockIdx.y, c = threadIdx.x;
    if (x < kh) {
        if (i >= t) {
            return;
        }
        float *row = DP(float, 12) + (size_t)i * cd;
        float qv = row[x * KD + c], kv = row[kd + x * KD + c];
        float nq = block_sum(qv * qv), nk = block_sum(kv * kv);
        row[x * KD + c] = qv * (1.f / sqrtf(nq + 1e-6f) / sqrtf((float)KD));
        row[kd + x * KD + c] = kv * (1.f / sqrtf(nk + 1e-6f));
    } else if (x == kh) {
        if (i >= t) {
            return;
        }
        if (DI(20) & 4) {
            /* KDA: the decay of each channel */
            float *a = DP(float, 5) + (size_t)i * vh * KD;
            for (int ch = c; ch < vh * KD; ch += KD) {
                float g = expf(DP(const float, 7)[ch / KD]) * (a[ch] + DP(const float, 8)[ch]);
                a[ch] = expf(-5.f / (1.f + expf(-g)));
            }
            if (c < vh) {
                float *b = DP(float, 6) + (size_t)i * vh + c;
                *b = 1.f / (1.f + expf(-*b));
            }
            return;
        }
        if (c >= vh) {
            return;
        }
        float Aexp = expf(DP(const float, 7)[c]);
        float *a = DP(float, 5) + (size_t)i * vh + c, *b = DP(float, 6) + (size_t)i * vh + c;
        float av = *a + DP(const float, 8)[c];
        float sp = av > 20.f ? av : log1pf(expf(av));
        *a = expf(-Aexp * sp);
        *b = 1.f / (1.f + expf(-*b));
    } else {
        /* the state of the convolution: the last kernel - 1 inputs (rows of
         * the old state when t < kernel - 1; row j reads row t + j > j) */
        const float *qkv = DP(const float, 0);
        float *conv = DP(float, 1);
        for (int ch = i * KD + c; ch < cd; ch += gridDim.x * KD) {
            for (int j = 0; j < kernel - 1; ++j) {
                int p = t - (kernel - 1) + j;
                conv[(size_t)j * cd + ch] = p >= 0 ? qkv[(size_t)p * cd + ch]
                                                   : conv[(size_t)(t + j) * cd + ch];
            }
        }
    }
}
template <int KD, int GS, bool CH, int TC>
__global__ void __launch_bounds__(128) k_gdn_scan(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    constexpr int NV = KD / GS, CB = 128 / GS;     /* values of a thread, columns of a block */
    __shared__ __align__(16) float qs[TC][KD], ks[TC][KD], dch[CH ? TC : 1][KD];
    __shared__ float dec[TC], bet[TC];
    int kh = DI(14), vh = DI(15), t = gdn_nreal(r, e), tiled = DI(20) & 1;
    int kd = kh * KD, vd = vh * KD, cd = 2 * kd + vd;
    int hv = blockIdx.x, part = threadIdx.x % GS;
    int col = blockIdx.y * CB + threadIdx.x / GS;
    int hk = tiled ? hv % kh : hv / (vh / kh);
    const float *cv = DP(const float, 12), *da = DP(const float, 5), *db = DP(const float, 6);
    float *Sh = DP(float, 10) + (size_t)hv * KD * KD, *out = DP(float, 11);
    /* thread value u: d = 4 GS (u / 4) + 4 part + u % 4 (float4 reads of q and
     * k with no bank conflicts) */
    float S[NV];
    #pragma unroll
    for (int u = 0; u < NV; ++u) {
        S[u] = Sh[(size_t)(4 * GS * (u / 4) + 4 * part + u % 4) * KD + col];
    }
    for (int i0 = 0; i0 < t; i0 += TC) {
        int n = min(TC, t - i0);
        __syncthreads();
        for (int z = threadIdx.x; z < n * KD / 4; z += 128) {
            int ii = z / (KD / 4), d4 = (z % (KD / 4)) * 4;
            const float *row = cv + (size_t)(i0 + ii) * cd;
            *(float4 *)&qs[ii][d4] = *(const float4 *)(row + hk * KD + d4);
            *(float4 *)&ks[ii][d4] = *(const float4 *)(row + kd + hk * KD + d4);
            if (CH) {
                *(float4 *)&dch[ii][d4] = *(const float4 *)(da + (size_t)(i0 + ii) * vd + hv * KD + d4);
            }
        }
        if (threadIdx.x < n && !CH) {
            dec[threadIdx.x] = da[(size_t)(i0 + threadIdx.x) * vh + hv];
        }
        if (threadIdx.x < n) {
            bet[threadIdx.x] = db[(size_t)(i0 + threadIdx.x) * vh + hv];
        }
        __syncthreads();
        for (int ii = 0; ii < n; ++ii) {
            float decay = dec[ii], beta = bet[ii];
            float vv = cv[(size_t)(i0 + ii) * cd + 2 * kd + hv * KD + col];
            float s0 = 0.f, s1 = 0.f;
            #pragma unroll
            for (int u4 = 0; u4 < NV / 4; ++u4) {
                float4 k4 = *(const float4 *)&ks[ii][4 * GS * u4 + 4 * part];
                float4 d4 = CH ? *(const float4 *)&dch[ii][4 * GS * u4 + 4 * part]
                               : make_float4(decay, decay, decay, decay);
                S[4 * u4 + 0] = __fmul_rn(S[4 * u4 + 0], d4.x);
                S[4 * u4 + 1] = __fmul_rn(S[4 * u4 + 1], d4.y);
                S[4 * u4 + 2] = __fmul_rn(S[4 * u4 + 2], d4.z);
                S[4 * u4 + 3] = __fmul_rn(S[4 * u4 + 3], d4.w);
                s0 += k4.x * S[4 * u4 + 0] + k4.y * S[4 * u4 + 1];
                s1 += k4.z * S[4 * u4 + 2] + k4.w * S[4 * u4 + 3];
            }
            float sk = s0 + s1;
            #pragma unroll
            for (int o2 = 1; o2 < GS; o2 <<= 1) {
                sk += __shfl_xor_sync(RC_FULL_MASK, sk, o2);
            }
            float delta = (vv - sk) * beta;
            float o0 = 0.f, o1 = 0.f;
            #pragma unroll
            for (int u4 = 0; u4 < NV / 4; ++u4) {
                float4 k4 = *(const float4 *)&ks[ii][4 * GS * u4 + 4 * part];
                float4 q4 = *(const float4 *)&qs[ii][4 * GS * u4 + 4 * part];
                S[4 * u4 + 0] = __fmaf_rn(k4.x, delta, S[4 * u4 + 0]);
                S[4 * u4 + 1] = __fmaf_rn(k4.y, delta, S[4 * u4 + 1]);
                S[4 * u4 + 2] = __fmaf_rn(k4.z, delta, S[4 * u4 + 2]);
                S[4 * u4 + 3] = __fmaf_rn(k4.w, delta, S[4 * u4 + 3]);
                o0 += q4.x * S[4 * u4 + 0] + q4.y * S[4 * u4 + 1];
                o1 += q4.z * S[4 * u4 + 2] + q4.w * S[4 * u4 + 3];
            }
            float o = o0 + o1;
            #pragma unroll
            for (int o2 = 1; o2 < GS; o2 <<= 1) {
                o += __shfl_xor_sync(RC_FULL_MASK, o, o2);
            }
            if (part == 0) {
                out[(size_t)(i0 + ii) * vd + hv * KD + col] = o;
            }
        }
    }
    #pragma unroll
    for (int u = 0; u < NV; ++u) {
        Sh[(size_t)(4 * GS * (u / 4) + 4 * part + u % 4) * KD + col] = S[u];
    }
}

template <int KD>
__global__ void __launch_bounds__(KD) k_gdn_out(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    int vh = DI(15), flags = DI(20);
    int i = blockIdx.x, hv = blockIdx.y, c = threadIdx.x;
    size_t oi = (size_t)i * vh * KD + (size_t)hv * KD + c;
    float *out = DP(float, 11);
    if (i >= gdn_nreal(r, e)) {
        out[oi] = 0.f;          /* a padding row: zeros (see k_gdn_heads) */
        return;
    }
    float o = out[oi];
    float ss = block_sum(o * o);
    float inv = 1.f / sqrtf(ss / (float)KD + df(r, e, 18));
    float zv = DP(const float, 4)[oi];
    float zg = (flags & 2) ? 1.f / (1.f + expf(-zv)) : qw_silu(zv);
    out[oi] = o * inv * DP(const float, 9)[c] * zg;
}
int gdn_par_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RECLANK_GPU_GDN_PAR");
        on = v == NULL ? 4 : atoi(v);
    }
    return on;
}

/* rc_gpu_gdn_commit: the first n tokens of a log to conv and S. */
__global__ void k_gdn_commit_conv(float *conv, const float *log, int n, int kernel, int cd,
                                  size_t lrow)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cd) {
        return;
    }
    float hist[8];
    for (int j = 0; j < kernel - 1; ++j) {
        hist[j] = conv[(size_t)j * cd + c];
    }
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < kernel - 2; ++j) {
            hist[j] = hist[j + 1];
        }
        hist[kernel - 2] = log[(size_t)i * lrow + c];
    }
    for (int j = 0; j < kernel - 1; ++j) {
        conv[(size_t)j * cd + c] = hist[j];
    }
}

template <int KD>
__global__ void __launch_bounds__(KD) k_gdn_commit_heads(float *S, const float *log, int n,
                                                         int cd, size_t lrow, int ch)
{
    int hv = blockIdx.x, c = threadIdx.x;
    float *Sh = S + (size_t)hv * KD * KD;
    float st[KD];
    #pragma unroll
    for (int d = 0; d < KD; ++d) {
        st[d] = Sh[(size_t)d * KD + c];
    }
    for (int i = 0; i < n; ++i) {
        /* a head: k, delta, then its decay (or with ch, the decay of each row) */
        const float *lg = log + (size_t)i * lrow + cd + (size_t)hv * (ch ? 3 * KD : 2 * KD + 1);
        float delta = lg[KD + c];
        #pragma unroll
        for (int d = 0; d < KD; ++d) {
            st[d] = __fmul_rn(st[d], lg[2 * KD + (ch ? d : 0)]);
        }
        #pragma unroll
        for (int d = 0; d < KD; ++d) {
            st[d] = __fmaf_rn(lg[d], delta, st[d]);
        }
    }
    #pragma unroll
    for (int d = 0; d < KD; ++d) {
        Sh[(size_t)d * KD + c] = st[d];
    }
}

/* GP_KQ_HOT_MOE: the experts that the GPU holds, and the shared expert.
 *
 *     h, val, idx, map, gate, up, down, act, act2, de, out, top_k, inner,
 *     hidden, gtype, dtype, t, sgate, sup, sdown, stype, slog
 *
 * gate, up, and down hold the experts of the slots (map gives the slot of
 * each expert, or -1), one after the other. Pair j < t top_k is slot
 * j % top_k of token j / top_k; pair t top_k + j is the shared expert of
 * token j (always on the GPU), with the weight sigmoid(slog[j]). The steps
 * are those of GP_HOT_MOE: gate and up, silu(gate) up, down, and the sum. */
/* The pool of HotCache (gpu.ExpertPool): expert blocks on the GPU in
 * segments of GG_POOL_K blocks that come and go (the room lent by the image
 * encoder, the free memory). A slot value KQH_WARM + i is block i: segment
 * i / GG_POOL_K, place i % GG_POOL_K, at a stride of its part (the bytes of
 * an expert of the layers that use the pool). rc_gpu_set_pool writes the table;
 * the graphs read it at run time, and a change adds segments or clears ones
 * that no slot uses. The host sets the count of segments (enough for the
 * memory of the GPU); the table lives in device memory. */
/* (KQH_WARM, GG_POOL_K and the table of the device: kernels/operands.cu) */
const uint8_t **gg_pool_tab;             /* the device table */
int gg_pool_cap;                          /* its segments */

/* tab: the host table of the pool (moe.c moe_pool_addr): the 3 strides, the
 * count n of segments, then 3 n segment addresses, part by part */
extern "C" int rc_gpu_set_pool(const int64_t *tab)
{
    const int n = (int)tab[3];
    if (n <= 0) {
        return -1;
    }
    if (n > gg_pool_cap) {
        const uint8_t **d = NULL;
        if (cudaMalloc((void **)&d, (size_t)3 * n * sizeof(*d)) != cudaSuccess) {
            return -1;
        }
        if (gg_pool_tab != NULL) {
            cudaFree(gg_pool_tab);
        }
        gg_pool_tab = d;
        gg_pool_cap = n;
        if (RC_TO_SYMBOL(gg_pool_seg, &d, sizeof(d)) != cudaSuccess) {
            return -1;
        }
    }
    if (cudaMemcpy(gg_pool_tab, tab + 4, (size_t)3 * n * sizeof(int64_t),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        return -1;
    }
    size_t st[3] = {(size_t)tab[0], (size_t)tab[1], (size_t)tab[2]};
    if (RC_TO_SYMBOL(gg_pool_nseg, &n, sizeof(n)) != cudaSuccess) {
        return -1;
    }
    return RC_TO_SYMBOL(gg_pool_stride, st, sizeof(st)) == cudaSuccess ? 0 : -1;
}
cudaEvent_t gg_fev[GG_FENCES];
int64_t gg_fseq;
int gg_fev_ep;           /* the epoch of the events */
int64_t gg_fev_base;     /* the fences of an older context: done (the reset waited for them) */

extern "C" int64_t rc_gpu_fence(void)
{
    if (gg_fev_ep != gg_epoch) {
        for (int k = 0; k < GG_FENCES; ++k) {
            if (cudaEventCreateWithFlags(&gg_fev[k], cudaEventDisableTiming) != cudaSuccess) {
                return -1;
            }
        }
        gg_fev_ep = gg_epoch;
        gg_fev_base = gg_fseq;
    }
    int64_t n = ++gg_fseq;
    if (cudaEventRecord(gg_fev[n % GG_FENCES], gg_stream) != cudaSuccess) {
        return -1;
    }
    return n;
}

extern "C" int rc_gpu_fence_done(int64_t n, int wait)
{
    if (n <= 0 || gg_fseq - n >= GG_FENCES || n <= gg_fev_base || gg_fev_ep != gg_epoch) {
        return 1;
    }
    cudaEvent_t ev = gg_fev[n % GG_FENCES];
    cudaError_t e = wait ? cudaEventSynchronize(ev) : cudaEventQuery(ev);
    if (e == cudaErrorNotReady) {
        return 0;
    }
    return e == cudaSuccess ? 1 : -1;
}

extern "C" int rc_gpu_pool_dims(int *k)
{
    *k = GG_POOL_K;
    return 0;
}

__global__ void k_kqh_gu(const gp_rec *r, const int64_t *e, int jofs)
{
    PDL_START();
    int j = blockIdx.y + jofs, slot = kqh_slot(r, e, j), up = blockIdx.z;
    int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / 32;
    int inner = DI(12), hidden = DI(13), k = DI(11), tk = DI(16) * k;
    if (slot < 0 || row >= inner) {
        return;
    }
    int shared = j >= tk;
    int type = shared ? DI(20) : DI(14);
    size_t rb = kq_row_bytes(type, hidden);
    const uint8_t *w = shared ? DP(const uint8_t, up ? 18 : 17)
                              : kqh_wslot(r, e, slot, up, (size_t)inner * rb);
    int tok = shared ? j - tk : j / k;
    if (type == KQ_NVX) {
        /* a warp for each group of 16 rows (row counts the groups) */
        if (row >= inner / 16) {
            return;
        }
        float v[4];
        kq_nvx_group(w + (size_t)16 * row * rb, DP(const float, 0) + (size_t)tok * hidden, hidden, v);
        int l = threadIdx.x % 32;
        if (l < 4) {
            float *o = DP(float, 7) + (size_t)j * 2 * inner + up * inner + 16 * row;
            o[2 * l] = v[0];
            o[2 * l + 1] = v[1];
            o[2 * l + 8] = v[2];
            o[2 * l + 9] = v[3];
        }
        return;
    }
    float v = kq_row(type, w + (size_t)row * rb, DP(const float, 0) + (size_t)tok * hidden, hidden);
    if (threadIdx.x % 32 == 0) {
        DP(float, 7)[(size_t)j * 2 * inner + up * inner + row] = v;
    }
}

/* The act of the MoE kernels (k_kqh_act, k_qmoe_act), bits of a state of
 * the process: 1, RQ8_0 experts (gguf.RQ8_0, Qwen4GPU): the act of each pair
 * rotated before the down product, as kquants.c kq_moe_rot (the program
 * rotates their x); 2, GLM-5.3: the SwiGLU clamped, silu(min(g, 10))
 * clamp(u, -10, 10), as act bit 512 of the CPU (the experts and the shared
 * expert). */
int gg_moe_rot = 0;

extern "C" void rc_gpu_set_moe_rot(int on)
{
    gg_moe_rot = (gg_moe_rot & ~1) | (on ? 1 : 0);
}

extern "C" void rc_gpu_set_moe_clamp(int on)
{
    gg_moe_rot = (gg_moe_rot & ~2) | (on ? 2 : 0);
}

/* 16: Inkling 2's act, softcap(g, 4) sigmoid(g) softcap(u, 25) (moe_act) */
extern "C" void rc_gpu_set_moe_inkling(int on)
{
    gg_moe_rot = (gg_moe_rot & ~16) | (on ? 16 : 0);
}

/* 4: the contract of FP4-Local (docs/FP4LOCAL_PLAN.md, b12x's W4A16): the KQ_NVX hot experts on
 * float32 x (bfloat16 values: BF16_ROUND before the MoE), the act kq_b12x_act, each pair's down
 * row y = bf16(bf16(D2) bf16(w g)) (k_kqh_nvx), and the combine of the rows as they are, bf16(sum),
 * the shared expert bf16(bf16(sigmoid(bf16(gate))) bf16(s)), out = bf16(routed + shared) */
extern "C" void rc_gpu_set_moe_contract(int on)
{
    /* on: bit 0 the A16 contract of steps and verify groups (4), bit 1 the A4 contract of the prompt
     * groups (8: GP_KQ_GROUP_MOE, kernels/moe/b12x.cu) */
    gg_moe_rot = (gg_moe_rot & ~12) | ((on & 1) ? 4 : 0) | ((on & 2) ? 8 : 0);
}

/* rot: the bits of gg_moe_rot: 1, the act rotated in each 32 values (a warp
 * a group; inner and blockDim are multiples of 32); 2, clamped */
__global__ void k_kqh_act(const gp_rec *r, const int64_t *e, int rot)
{
    PDL_START();
    int j = blockIdx.x;
    if (!kqh_on(r, e, j)) {
        return;
    }
    int inner = DI(12);
    const float *g = DP(const float, 7) + (size_t)j * 2 * inner;
    for (int i = threadIdx.x; i < inner; i += blockDim.x) {
        float v = moe_act(g[i], g[inner + i], rot);
        if (rot & 1) {
            v = tq6_rot_warp(v, i % 32, false);
        }
        DP(float, 8)[(size_t)j * inner + i] = v;
    }
}

__global__ void k_kqh_dn(const gp_rec *r, const int64_t *e, int jofs)
{
    PDL_START();
    int j = blockIdx.y + jofs, slot = kqh_slot(r, e, j);
    int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / 32;
    int inner = DI(12), hidden = DI(13), tk = DI(16) * DI(11);
    if (slot < 0 || row >= hidden) {
        return;
    }
    int shared = j >= tk;
    int type = shared ? DI(20) : DI(15);
    size_t rb = kq_row_bytes(type, inner);
    const uint8_t *w = shared ? DP(const uint8_t, 19)
                              : kqh_wslot(r, e, slot, 2, (size_t)hidden * rb);
    if (type == KQ_NVX) {
        if (row >= hidden / 16) {
            return;
        }
        float v[4];
        kq_nvx_group(w + (size_t)16 * row * rb, DP(const float, 8) + (size_t)j * inner, inner, v);
        int l = threadIdx.x % 32;
        if (l < 4) {
            float *o = DP(float, 9) + (size_t)j * hidden + 16 * row;
            o[2 * l] = v[0];
            o[2 * l + 1] = v[1];
            o[2 * l + 8] = v[2];
            o[2 * l + 9] = v[3];
        }
        return;
    }
    float v = kq_row(type, w + (size_t)row * rb, DP(const float, 8) + (size_t)j * inner, inner);
    if (threadIdx.x % 32 == 0) {
        DP(float, 9)[(size_t)j * hidden + row] = v;
    }
}
template <int FIVE, int NB, int DN, int STAGE>
__global__ void __launch_bounds__(32 * ROWS_PER_BLOCK) k_kqh_k(const gp_rec *r, const int64_t *e)
{
    constexpr int BS = FIVE ? 176 : 144, RB = NB * BS, NV = KQH_K_R * RB / 16;
    constexpr int PER = STAGE ? (NV + 31) / 32 : 1;
    __shared__ __align__(16) uint8_t sm[STAGE ? ROWS_PER_BLOCK : 1][STAGE ? KQH_K_R * RB : 16];
    PDL_START();
    int j = blockIdx.y, up = DN ? 2 : blockIdx.z, slot = kqh_slot(r, e, j);
    int inner = DI(12), hidden = DI(13), k = DI(11);
    int rows = DN ? hidden : inner;
    int row0 = (blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / 32) * KQH_K_R;
    if (slot < 0 || row0 >= rows) {
        return;
    }
    int l = threadIdx.x % 32, c = l / 8, sub = l % 8;
    const uint8_t *wr = kqh_wslot(r, e, slot, up, (size_t)rows * RB) + (size_t)row0 * RB;
    int nr = min(KQH_K_R, rows - row0);
    const int st = STAGE && ((uintptr_t)wr & 15) == 0;     /* (else the direct loads) */
    if (st) {
        uint8_t *buf = sm[threadIdx.x / 32];
        const uint4 *src = (const uint4 *)wr;
        int nv = nr * RB / 16;
        #pragma unroll
        for (int p = 0; p < PER; ++p) {
            int i = l + 32 * p;
            if (i < nv) {
                ((uint4 *)buf)[i] = __ldg(src + i);
            }
        }
        wr = buf;
    }
    const float *xt = DN ? DP(const float, 8) + (size_t)j * inner : DP(const float, 0) + (size_t)(j / k) * hidden;
    float4 xl[NB], xh[NB];
    float sl[NB], sh[NB];
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
        const float *xb = xt + b * 256 + 64 * c + 4 * sub;
        xl[b] = *(const float4 *)xb;
        xh[b] = *(const float4 *)(xb + 32);
        sl[b] = xl[b].x + xl[b].y + xl[b].z + xl[b].w;
        sh[b] = xh[b].x + xh[b].y + xh[b].z + xh[b].w;
    }
    if (st) {
        __syncwarp();
    }
    float *out = DN ? DP(float, 9) + (size_t)j * hidden : DP(float, 7) + (size_t)j * 2 * inner + up * inner;
    #pragma unroll
    for (int rr = 0; rr < KQH_K_R; ++rr) {
        if (rr >= nr) {
            break;
        }
        const uint8_t *w = wr + (size_t)rr * RB;
        float sum = 0.f;
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            const uint8_t *blk = w + b * BS;
            const uint8_t *qs = blk + (FIVE ? 48 : 16);
            uint32_t q = *(const uint32_t *)(qs + 32 * c + 4 * sub);
            uint32_t lo = q & 0x0f0f0f0fu, hi = (q >> 4) & 0x0f0f0f0fu;
            if (FIVE) {
                uint32_t h = *(const uint32_t *)(blk + 16 + 4 * sub);
                lo |= ((h >> (2 * c)) & 0x01010101u) << 4;
                hi |= ((h >> (2 * c + 1)) & 0x01010101u) << 4;
            }
            int s0, m0, s1, m1;
            kq_scale_min(blk + 4, 2 * c, &s0, &m0);
            kq_scale_min(blk + 4, 2 * c + 1, &s1, &m1);
            float d = kq_half(blk), dm = kq_half(blk + 2);
            sum += d * ((float)s0 * kq_dot4(lo, xl[b]) + (float)s1 * kq_dot4(hi, xh[b])) -
                   dm * ((float)m0 * sl[b] + (float)m1 * sh[b]);
        }
        for (int o = 16; o > 0; o >>= 1) {
            sum += __shfl_xor_sync(RC_FULL_MASK, sum, o);
        }
        if (l == 0) {
            out[row0 + rr] = sum;
        }
    }
}

/* k_kqh_k on GPUs without dp4a (Maxwell; the float x): the operations of each lane and the sums of k_kqh_k (the
 * same bits) in fewer instructions. Its scales and mins came from kq_scale_min (a branch on 2c < 4 within each
 * warp, byte loads), the codes and scales through I2F: 13 instructions a weight, the M4000 at 22-44 GB/s.
 * Here the 6-bit scales and mins of sub-blocks 2c, 2c + 1 come from the three words of the 12 bytes without a
 * branch (bytes 2(c & 1), 2(c & 1) + 1 of each to bytes 0 and 1; c < 2: S = a & 0x3f3f, M = b & 0x3f3f; else
 * S = (cw & 0x0f0f) | ((a >> 2) & 0x3030), M = ((cw >> 4) & 0x0f0f) | ((b >> 2) & 0x3030)) and every float
 * from its bits (kq_fbyte). R rows a warp; XREG: x of each lane in registers and the loads of the R rows
 * first (short rows: down), else x and the sums of each lane's 4 values in shared memory. Qwen3.6's expert
 * jobs on the M4000 (bench: 1, 2, 3, 6 pairs): gate and up (R 2) 54, 81, 106, 208 -> 26, 44, 62, 110 us;
 * down (R 4, XREG) 24, 37, 50, 88 -> 17, 28, 40, 71 us. The RTX 3060 (4, 6, 8 pairs): gate and up 26.4, 35.5,
 * 47.9 -> 21.5, 30.2, 41.9 us, down 18.5, 23.4, 29.1 -> 14.3, 19.3, 26.4; Qwen's steps 2.35 -> 1.95 ms of
 * these kernels, but the 3060 waits on the CPU's experts instead (k_await +0.27 ms): the rate the same. */
template <int FIVE, int NB, int DN, int R, int XREG>
__global__ void __launch_bounds__(32 * ROWS_PER_BLOCK, 4) k_kqh_kf(const gp_rec *r, const int64_t *e)
{
    constexpr int BS = FIVE ? 176 : 144, RB = NB * BS, RL = XREG ? R : 1;
    __shared__ __align__(16) float xs[XREG ? 4 : NB * 256];
    __shared__ float xsum[XREG ? 1 : NB * 64];
    PDL_START();
    int j = blockIdx.y, up = DN ? 2 : blockIdx.z, slot = kqh_slot(r, e, j);
    int inner = DI(12), hidden = DI(13), k = DI(11);
    int rows = DN ? hidden : inner;
    if (slot < 0) {
        return;
    }
    const float *xt = DN ? DP(const float, 8) + (size_t)j * inner : DP(const float, 0) + (size_t)(j / k) * hidden;
    if (!XREG) {
        for (int i = threadIdx.x; i < NB * 64; i += blockDim.x) {
            const float4 v = ((const float4 *)xt)[i];
            ((float4 *)xs)[i] = v;
            xsum[i] = v.x + v.y + v.z + v.w;
        }
        __syncthreads();
    }
    int row0 = (blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / 32) * R;
    if (row0 >= rows) {
        return;
    }
    const int l = threadIdx.x % 32, c = l / 8, sub = l % 8;
    float4 xlr[XREG ? NB : 1], xhr[XREG ? NB : 1];
    float slr[XREG ? NB : 1], shr[XREG ? NB : 1];
    if (XREG) {
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            const float *xb = xt + b * 256 + 64 * c + 4 * sub;
            xlr[b] = *(const float4 *)xb;
            xhr[b] = *(const float4 *)(xb + 32);
            slr[b] = xlr[b].x + xlr[b].y + xlr[b].z + xlr[b].w;
            shr[b] = xhr[b].x + xhr[b].y + xhr[b].z + xhr[b].w;
        }
    }
    const uint32_t psel = (c & 1) ? 0x4432u : 0x4410u;
    const bool hs = c >= 2;
    const int sh = hs ? 2 : 0;
    const uint32_t keep = hs ? 0x0f0fu : 0x3f3fu, top = hs ? 0x3030u : 0u;
    const uint8_t *wb = kqh_wslot(r, e, slot, up, (size_t)rows * RB);
    float *out = DN ? DP(float, 9) + (size_t)j * hidden : DP(float, 7) + (size_t)j * 2 * inner + up * inner;
    #pragma unroll
    for (int r0 = 0; r0 < R; r0 += RL) {
        if (row0 + r0 >= rows) {
            break;
        }
        uint32_t q[RL][NB], h[RL][NB], s4[RL][NB][3], dd[RL][NB];
        #pragma unroll
        for (int p = 0; p < RL; ++p) {
            const uint8_t *w = wb + (size_t)min(row0 + r0 + p, rows - 1) * RB;
            #pragma unroll
            for (int b = 0; b < NB; ++b) {
                const uint8_t *blk = w + b * BS;
                q[p][b] = __ldg((const uint32_t *)(blk + (FIVE ? 48 : 16) + 32 * c + 4 * sub));
                h[p][b] = FIVE ? __ldg((const uint32_t *)(blk + 16 + 4 * sub)) : 0;
                dd[p][b] = __ldg((const uint32_t *)blk);
                s4[p][b][0] = __ldg((const uint32_t *)(blk + 4));
                s4[p][b][1] = __ldg((const uint32_t *)(blk + 8));
                s4[p][b][2] = __ldg((const uint32_t *)(blk + 12));
            }
        }
        #pragma unroll
        for (int p = 0; p < RL; ++p) {
            float sum = 0.f;
            #pragma unroll
            for (int b = 0; b < NB; ++b) {
                float4 xl, xh;
                float sl, shh;
                if (XREG) {
                    xl = xlr[b];
                    xh = xhr[b];
                    sl = slr[b];
                    shh = shr[b];
                } else {
                    const float *xb = xs + b * 256 + 64 * c + 4 * sub;
                    xl = *(const float4 *)xb;
                    xh = *(const float4 *)(xb + 32);
                    sl = xsum[b * 64 + 16 * c + sub];
                    shh = xsum[b * 64 + 16 * c + 8 + sub];
                }
                uint32_t lo = q[p][b] & 0x0f0f0f0fu, hi = (q[p][b] >> 4) & 0x0f0f0f0fu;
                if (FIVE) {
                    const uint32_t hc = h[p][b] >> (2 * c);
                    lo |= (hc << 4) & 0x10101010u;
                    hi |= (hc << 3) & 0x10101010u;
                }
                const uint32_t a2 = __byte_perm(s4[p][b][0], 0, psel), b2 = __byte_perm(s4[p][b][1], 0, psel);
                const uint32_t c2 = __byte_perm(s4[p][b][2], 0, psel);
                const uint32_t S = ((hs ? c2 : a2) & keep) | ((a2 >> sh) & top);
                const uint32_t M = ((hs ? c2 >> 4 : b2) & keep) | ((b2 >> sh) & top);
                const float d = __half2float(__ushort_as_half((unsigned short)(dd[p][b] & 0xffff)));
                const float dm = __half2float(__ushort_as_half((unsigned short)(dd[p][b] >> 16)));
                sum += d * (kq_fbyte<0>(S) * kq_dot4f(lo, xl) + kq_fbyte<1>(S) * kq_dot4f(hi, xh)) -
                       dm * (kq_fbyte<0>(M) * sl + kq_fbyte<1>(M) * shh);
            }
            for (int o = 16; o > 0; o >>= 1) {
                sum += __shfl_xor_sync(RC_FULL_MASK, sum, o);
            }
            if (l == 0 && row0 + r0 + p < rows) {
                out[row0 + r0 + p] = sum;
            }
        }
    }
}

/* RECLANK_GPU_KQH_K (1): k_kqh_k for the routed pairs of Q4_K and Q5_K experts
 * whose rows are 2, 4, 8, or 16 blocks; 0 keeps k_kqh_gu and k_kqh_dn (a test). */
int kqh_k_ok(int type, int cols)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RECLANK_GPU_KQH_K");
        on = v == NULL || atoi(v) != 0;
    }
    int nb = cols / 256;
    return on && (type == KQ_Q4_K || type == KQ_Q5_K) && cols % 256 == 0 &&
           (nb == 2 || nb == 4 || nb == 8 || nb == 16);
}

/* k_kqh_k for the tk routed pairs: gate and up (dn 0, rows inner, cols
 * hidden) or down (dn 1, rows hidden, cols inner; staged: its rows are short);
 * k_kqh_kf (gate and up 2 rows a warp, down 4 with x in registers when its
 * rows are at most 4 blocks, else 2) without dp4a, and with RECLANK_GPU_KQH_KF
 * (1) on the others */
void kqh_k_launch(const gp_rec *dr, const int64_t *denv, int type, int cols, int dn, unsigned tk,
                         int64_t rows, cudaStream_t s)
{
    static int kf = -1;
    if (kf < 0) {
        const char *v = getenv("RECLANK_GPU_KQH_KF");
        kf = v == NULL || atoi(v) != 0;
    }
    const int five = type == KQ_Q5_K, nb = cols / 256, W = 32 * ROWS_PER_BLOCK;
    if (kf || !gg_caps.dp4a) {
        const int R = dn && nb <= 4 ? 4 : 2;
        dim3 gf((unsigned)((rows + ROWS_PER_BLOCK * R - 1) / (ROWS_PER_BLOCK * R)), tk, dn ? 1 : 2);
#define KQH_KF(F, N) \
        if (five == F && nb == N) { \
            if (dn && N <= 4) { \
                k_kqh_kf<F, N, 1, 4, 1><<<gf, W, 0, s>>>(dr, denv); \
            } else if (dn) { \
                k_kqh_kf<F, N, 1, 2, 0><<<gf, W, 0, s>>>(dr, denv); \
            } else { \
                k_kqh_kf<F, N, 0, 2, 0><<<gf, W, 0, s>>>(dr, denv); \
            } \
            return; \
        }
        KQH_KF(0, 2) KQH_KF(0, 4) KQH_KF(0, 8) KQH_KF(0, 16)
        KQH_KF(1, 2) KQH_KF(1, 4) KQH_KF(1, 8) KQH_KF(1, 16)
#undef KQH_KF
    }
    dim3 grid((unsigned)((rows + ROWS_PER_BLOCK * KQH_K_R - 1) / (ROWS_PER_BLOCK * KQH_K_R)), tk, dn ? 1 : 2);
#define KQH_K(F, N) \
    if (five == F && nb == N) { \
        if (dn) { \
            k_kqh_k<F, N, 1, (N <= 4)><<<grid, W, 0, s>>>(dr, denv); \
        } else { \
            k_kqh_k<F, N, 0, 0><<<grid, W, 0, s>>>(dr, denv); \
        } \
        return; \
    }
    KQH_K(0, 2) KQH_K(0, 4) KQH_K(0, 8) KQH_K(0, 16)
    KQH_K(1, 2) KQH_K(1, 4) KQH_K(1, 8) KQH_K(1, 16)
#undef KQH_K
}

/* ---------- dedicated KQ_BF12 hot-MoE kernels (GP_KQ_HOT_MOE) ----------
 * Specialized for KQ_BF12 routed + shared experts with __launch_bounds__,
 * fused gate+up+moe_act (eliminating k_kqh_act and intermediate gu traffic),
 * and multi-token weight reuse for the shared expert (NT = 1, 2, 4).
 * RECLANK_GPU_KQH_BF12=0 falls back to generic k_kqh_gu / k_kqh_dn. */
int kqh_bf12_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RECLANK_GPU_KQH_BF12");
        on = v == NULL || atoi(v) != 0;
    }
    return on;
}

static __device__ __forceinline__ float kqh_bf12_wsum(float v)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(RC_FULL_MASK, v, o);
    }
    return v;
}

/* Fused gate+up+moe_act for KQ_BF12 routed pairs (blockIdx.y < tk) AND shared expert
 * (blockIdx.y == tk, processing all NT tokens in one weight pass) in a single launch.
 * 2 warps (64 threads) per block gives 256 blocks/expert at inner=512 to saturate all SMs. */
template <int NT>
__global__ void __launch_bounds__(64, NT == 1 ? 16 : 4)
k_kqh_bf12_gu_all(const gp_rec *r, const int64_t *e, int rot)
{
    PDL_START();
    int j = blockIdx.y;
    int row = blockIdx.x * 2 + threadIdx.x / 32;
    int inner = DI(12), hidden = DI(13), k = DI(11), t = DI(16), tk = t * k;
    if (row >= inner) {
        return;
    }
    size_t rb = kq_row_bytes(KQ_BF12, hidden);
    if (j < tk) {
        int slot = kqh_slot(r, e, j);
        if (slot < 0) {
            return;
        }
        const uint8_t *wg = kqh_wslot(r, e, slot, 0, (size_t)inner * rb) + (size_t)row * rb;
        const uint8_t *wu = kqh_wslot(r, e, slot, 1, (size_t)inner * rb) + (size_t)row * rb;
        const float *x = DP(const float, 0) + (size_t)(j / k) * hidden;
        float sg[1] = {0.f}, su[1] = {0.f};
        kq_bf12_row<1>(wg, x, hidden, 1, 0, 1, sg);
        float vg = kqh_bf12_wsum(sg[0]);
        kq_bf12_row<1>(wu, x, hidden, 1, 0, 1, su);
        float vu = kqh_bf12_wsum(su[0]);
        if (threadIdx.x % 32 == 0) {
            DP(float, 8)[(size_t)j * inner + row] = moe_act(vg, vu, rot);
        }
        return;
    }
    /* shared expert: t tokens at once */
    const uint8_t *wg = DP(const uint8_t, 17) + (size_t)row * rb;
    const uint8_t *wu = DP(const uint8_t, 18) + (size_t)row * rb;
    const float *x = DP(const float, 0);
    float sg[NT], su[NT];
    #pragma unroll
    for (int q = 0; q < NT; ++q) {
        sg[q] = 0.f;
        su[q] = 0.f;
    }
    kq_bf12_row<NT>(wg, x, hidden, t, 0, 1, sg);
    kq_bf12_row<NT>(wu, x, hidden, t, 0, 1, su);
    #pragma unroll
    for (int q = 0; q < NT; ++q) {
        float vg = kqh_bf12_wsum(sg[q]);
        float vu = kqh_bf12_wsum(su[q]);
        if (threadIdx.x % 32 == 0 && q < t) {
            DP(float, 8)[(size_t)(tk + q) * inner + row] = moe_act(vg, vu, rot);
        }
    }
}

/* Down projection for KQ_BF12 routed pairs (blockIdx.y < tk) AND shared expert
 * (blockIdx.y == tk, processing all NT tokens in one weight pass) in a single launch. */
template <int NT>
__global__ void __launch_bounds__(128, NT == 1 ? BF12_MINB : 2)
k_kqh_bf12_dn_all(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    int j = blockIdx.y;
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    int inner = DI(12), hidden = DI(13), t = DI(16), tk = t * DI(11);
    if (row >= hidden) {
        return;
    }
    size_t rb = kq_row_bytes(KQ_BF12, inner);
    if (j < tk) {
        int slot = kqh_slot(r, e, j);
        if (slot < 0) {
            return;
        }
        const uint8_t *wd = kqh_wslot(r, e, slot, 2, (size_t)hidden * rb) + (size_t)row * rb;
        const float *x = DP(const float, 8) + (size_t)j * inner;
        float sd[1] = {0.f};
        kq_bf12_row<1>(wd, x, inner, 1, 0, 1, sd);
        float vd = kqh_bf12_wsum(sd[0]);
        if (threadIdx.x % 32 == 0) {
            DP(float, 9)[(size_t)j * hidden + row] = vd;
        }
        return;
    }
    const uint8_t *wd = DP(const uint8_t, 19) + (size_t)row * rb;
    const float *x = DP(const float, 8) + (size_t)tk * inner;
    float sd[NT];
    #pragma unroll
    for (int q = 0; q < NT; ++q) {
        sd[q] = 0.f;
    }
    kq_bf12_row<NT>(wd, x, inner, t, 0, 1, sd);
    #pragma unroll
    for (int q = 0; q < NT; ++q) {
        float vd = kqh_bf12_wsum(sd[q]);
        if (threadIdx.x % 32 == 0 && q < t) {
            DP(float, 9)[(size_t)(tk + q) * hidden + row] = vd;
        }
    }
}

/* Fallback for t > 4 (e.g. small prompt groups t=8..256): per-pair routed + shared. */
__global__ void __launch_bounds__(128, BF12_MINB)
k_kqh_bf12_gu_many(const gp_rec *r, const int64_t *e, int rot)
{
    PDL_START();
    int j = blockIdx.y, slot = kqh_slot(r, e, j);
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    int inner = DI(12), hidden = DI(13), k = DI(11), tk = DI(16) * k;
    if (slot < 0 || row >= inner) {
        return;
    }
    int shared = j >= tk;
    size_t rb = kq_row_bytes(KQ_BF12, hidden);
    const uint8_t *wg = (shared ? DP(const uint8_t, 17) : kqh_wslot(r, e, slot, 0, (size_t)inner * rb)) + (size_t)row * rb;
    const uint8_t *wu = (shared ? DP(const uint8_t, 18) : kqh_wslot(r, e, slot, 1, (size_t)inner * rb)) + (size_t)row * rb;
    int tok = shared ? j - tk : j / k;
    const float *x = DP(const float, 0) + (size_t)tok * hidden;
    float sg[1] = {0.f}, su[1] = {0.f};
    kq_bf12_row<1>(wg, x, hidden, 1, 0, 1, sg);
    float vg = kqh_bf12_wsum(sg[0]);
    kq_bf12_row<1>(wu, x, hidden, 1, 0, 1, su);
    float vu = kqh_bf12_wsum(su[0]);
    if (threadIdx.x % 32 == 0) {
        DP(float, 8)[(size_t)j * inner + row] = moe_act(vg, vu, rot);
    }
}

__global__ void __launch_bounds__(128, BF12_MINB)
k_kqh_bf12_dn_many(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    int j = blockIdx.y, slot = kqh_slot(r, e, j);
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    int inner = DI(12), hidden = DI(13), tk = DI(16) * DI(11);
    if (slot < 0 || row >= hidden) {
        return;
    }
    int shared = j >= tk;
    size_t rb = kq_row_bytes(KQ_BF12, inner);
    const uint8_t *wd = (shared ? DP(const uint8_t, 19) : kqh_wslot(r, e, slot, 2, (size_t)hidden * rb)) + (size_t)row * rb;
    const float *x = DP(const float, 8) + (size_t)j * inner;
    float sd[1] = {0.f};
    kq_bf12_row<1>(wd, x, inner, 1, 0, 1, sd);
    float vd = kqh_bf12_wsum(sd[0]);
    if (threadIdx.x % 32 == 0) {
        DP(float, 9)[(size_t)j * hidden + row] = vd;
    }
}

void kqh_bf12_launch(const gp_rec *dr, const int64_t *denv, unsigned t, unsigned tk,
                     int64_t inner, int64_t hidden, int has_sh, int rot, cudaStream_t s)
{
    unsigned gh = (unsigned)cdiv(hidden, 4);
    if (t <= 4) {
        unsigned gi2 = (unsigned)cdiv(inner, 2);
        unsigned ny = tk + (has_sh ? 1u : 0u);
        if (t == 1) {
            k_kqh_bf12_gu_all<1><<<dim3(gi2, ny), 64, 0, s>>>(dr, denv, rot);
            k_kqh_bf12_dn_all<1><<<dim3(gh, ny), 128, 0, s>>>(dr, denv);
        } else if (t == 2) {
            k_kqh_bf12_gu_all<2><<<dim3(gi2, ny), 64, 0, s>>>(dr, denv, rot);
            k_kqh_bf12_dn_all<2><<<dim3(gh, ny), 128, 0, s>>>(dr, denv);
        } else {
            k_kqh_bf12_gu_all<4><<<dim3(gi2, ny), 64, 0, s>>>(dr, denv, rot);
            k_kqh_bf12_dn_all<4><<<dim3(gh, ny), 128, 0, s>>>(dr, denv);
        }
        return;
    }
    unsigned gi4 = (unsigned)cdiv(inner, 4);
    unsigned pairs = tk + (has_sh ? t : 0u);
    k_kqh_bf12_gu_many<<<dim3(gi4, pairs), 128, 0, s>>>(dr, denv, rot);
    k_kqh_bf12_dn_many<<<dim3(gh, pairs), 128, 0, s>>>(dr, denv);
}

/* ---------- dedicated KQ_Q6_K + KQ_Q8_R hot-MoE kernels (GP_KQ_HOT_MOE) ----------
 * Replaces the 7-launch int16 path (2x kt_quant_x2 + k_kqh_x2c<0/1> + k_kqh_gu/dn_i8 +
 * k_kqh_act) with 2 launches: fused gate+up+moe_act (routed Q6_K + shared Q8_R/Q6_K)
 * and down (routed Q6_K + shared Q8_R/Q6_K), reading float32 x directly with shared-x
 * reuse between gate and up. RECLANK_GPU_KQH_Q6K=0 falls back to the generic path. */
int kqh_q6k_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RECLANK_GPU_KQH_Q6K");
        on = v == NULL || atoi(v) != 0;
    }
    return on;
}

static __device__ __forceinline__ void kqh_q6k_row2_f32(const uint8_t *wg, const uint8_t *wu,
                                                        const float *x, int cols, float *og, float *ou)
{
    const int lane = threadIdx.x & 31;
    float sg = 0.f, su = 0.f;
    for (int b = 0; b < cols / 256; ++b) {
        const uint8_t *qlg = wg + (size_t)b * 210, *qhg = qlg + 128;
        const int8_t *scg = (const int8_t *)(qlg + 192);
        const uint8_t *qlu = wu + (size_t)b * 210, *qhu = qlu + 128;
        const int8_t *scu = (const int8_t *)(qlu + 192);
        float dg = kq_half(qlg + 208), du = kq_half(qlu + 208);
        float ag = 0.f, au = 0.f;
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const float *xb = x + b * 256 + 128 * n + lane;
            float x0 = xb[0], x1 = xb[32], x2 = xb[64], x3 = xb[96];
            int is = 8 * n + (lane >> 4);
            int a = qlg[64 * n + lane], bq = qlg[64 * n + lane + 32], hq = qhg[32 * n + lane];
            ag = fmaf((float)((((a & 15) | ((hq & 3) << 4)) - 32) * (int)scg[is + 0]), x0, ag);
            ag = fmaf((float)((((bq & 15) | (((hq >> 2) & 3) << 4)) - 32) * (int)scg[is + 2]), x1, ag);
            ag = fmaf((float)((((a >> 4) | (((hq >> 4) & 3) << 4)) - 32) * (int)scg[is + 4]), x2, ag);
            ag = fmaf((float)((((bq >> 4) | (((hq >> 6) & 3) << 4)) - 32) * (int)scg[is + 6]), x3, ag);
            int a2 = qlu[64 * n + lane], bq2 = qlu[64 * n + lane + 32], hq2 = qhu[32 * n + lane];
            au = fmaf((float)((((a2 & 15) | ((hq2 & 3) << 4)) - 32) * (int)scu[is + 0]), x0, au);
            au = fmaf((float)((((bq2 & 15) | (((hq2 >> 2) & 3) << 4)) - 32) * (int)scu[is + 2]), x1, au);
            au = fmaf((float)((((a2 >> 4) | (((hq2 >> 4) & 3) << 4)) - 32) * (int)scu[is + 4]), x2, au);
            au = fmaf((float)((((bq2 >> 4) | (((hq2 >> 6) & 3) << 4)) - 32) * (int)scu[is + 6]), x3, au);
        }
        sg = fmaf(dg, ag, sg);
        su = fmaf(du, au, su);
    }
    *og = kqh_bf12_wsum(sg);
    *ou = kqh_bf12_wsum(su);
}

static __device__ __forceinline__ float kqh_q6k_row1_f32(const uint8_t *w, const float *x, int cols)
{
    const int lane = threadIdx.x & 31;
    float s = 0.f;
    for (int b = 0; b < cols / 256; ++b) {
        const uint8_t *ql = w + (size_t)b * 210, *qh = ql + 128;
        const int8_t *sc = (const int8_t *)(ql + 192);
        float d = kq_half(ql + 208);
        float a0 = 0.f;
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const float *xb = x + b * 256 + 128 * n + lane;
            int is = 8 * n + (lane >> 4);
            int a = ql[64 * n + lane], bq = ql[64 * n + lane + 32], hq = qh[32 * n + lane];
            a0 = fmaf((float)((((a & 15) | ((hq & 3) << 4)) - 32) * (int)sc[is + 0]), xb[0], a0);
            a0 = fmaf((float)((((bq & 15) | (((hq >> 2) & 3) << 4)) - 32) * (int)sc[is + 2]), xb[32], a0);
            a0 = fmaf((float)((((a >> 4) | (((hq >> 4) & 3) << 4)) - 32) * (int)sc[is + 4]), xb[64], a0);
            a0 = fmaf((float)((((bq >> 4) | (((hq >> 6) & 3) << 4)) - 32) * (int)sc[is + 6]), xb[96], a0);
        }
        s = fmaf(d, a0, s);
    }
    return kqh_bf12_wsum(s);
}

template <int NT>
static __device__ __forceinline__ void kqh_q8r_row_nt(const uint8_t *w, const float *x, int cols, int t, float *out)
{
    const int lane = threadIdx.x & 31;
    const __half *ds = (const __half *)(w + cols);
    float sum[NT];
    #pragma unroll
    for (int q = 0; q < NT; ++q) {
        sum[q] = 0.f;
    }
    for (int c = 16 * lane; c < cols; c += 512) {
        uint4 qv = *(const uint4 *)(w + c);
        uint32_t qq[4] = {qv.x, qv.y, qv.z, qv.w};
        float d = __half2float(ds[c >> 5]);
        #pragma unroll
        for (int q = 0; q < NT; ++q) {
            if (q < t) {
                const float4 *x4 = (const float4 *)(x + (size_t)q * cols + c);
                float acc = 0.f;
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    float4 xv = x4[u];
                    uint32_t w4 = qq[u];
                    acc = fmaf((float)(int8_t)(w4 & 255), xv.x, acc);
                    acc = fmaf((float)(int8_t)((w4 >> 8) & 255), xv.y, acc);
                    acc = fmaf((float)(int8_t)((w4 >> 16) & 255), xv.z, acc);
                    acc = fmaf((float)(int8_t)(w4 >> 24), xv.w, acc);
                }
                sum[q] = fmaf(d, acc, sum[q]);
            }
        }
    }
    #pragma unroll
    for (int q = 0; q < NT; ++q) {
        out[q] = kqh_bf12_wsum(sum[q]);
    }
}

template <int NT>
__global__ void __launch_bounds__(64, NT == 1 ? 16 : 4)
k_kqh_q6k_gu_all(const gp_rec *r, const int64_t *e, int rot)
{
    PDL_START();
    int j = blockIdx.y;
    int row = blockIdx.x * 2 + threadIdx.x / 32;
    int inner = DI(12), hidden = DI(13), k = DI(11), t = DI(16), tk = t * k;
    if (row >= inner) {
        return;
    }
    if (j < tk) {
        int slot = kqh_slot(r, e, j);
        if (slot < 0) {
            return;
        }
        size_t rb = kq_row_bytes(KQ_Q6_K, hidden);
        const uint8_t *wg = kqh_wslot(r, e, slot, 0, (size_t)inner * rb) + (size_t)row * rb;
        const uint8_t *wu = kqh_wslot(r, e, slot, 1, (size_t)inner * rb) + (size_t)row * rb;
        const float *x = DP(const float, 0) + (size_t)(j / k) * hidden;
        float vg, vu;
        kqh_q6k_row2_f32(wg, wu, x, hidden, &vg, &vu);
        if ((threadIdx.x & 31) == 0) {
            DP(float, 8)[(size_t)j * inner + row] = moe_act(vg, vu, rot);
        }
        return;
    }
    int st = DI(20);
    size_t rbs = kq_row_bytes(st, hidden);
    const uint8_t *wg = DP(const uint8_t, 17) + (size_t)row * rbs;
    const uint8_t *wu = DP(const uint8_t, 18) + (size_t)row * rbs;
    const float *x = DP(const float, 0);
    if (st == KQ_Q8_R) {
        float sg[NT], su[NT];
        kqh_q8r_row_nt<NT>(wg, x, hidden, t, sg);
        kqh_q8r_row_nt<NT>(wu, x, hidden, t, su);
        if ((threadIdx.x & 31) == 0) {
            #pragma unroll
            for (int q = 0; q < NT; ++q) {
                if (q < t) {
                    DP(float, 8)[(size_t)(tk + q) * inner + row] = moe_act(sg[q], su[q], rot);
                }
            }
        }
    } else {
        for (int q = 0; q < t; ++q) {
            float vg, vu;
            kqh_q6k_row2_f32(wg, wu, x + (size_t)q * hidden, hidden, &vg, &vu);
            if ((threadIdx.x & 31) == 0) {
                DP(float, 8)[(size_t)(tk + q) * inner + row] = moe_act(vg, vu, rot);
            }
        }
    }
}

template <int NT>
__global__ void __launch_bounds__(128, NT == 1 ? 8 : 2)
k_kqh_q6k_dn_all(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    int j = blockIdx.y;
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    int inner = DI(12), hidden = DI(13), t = DI(16), tk = t * DI(11);
    if (row >= hidden) {
        return;
    }
    if (j < tk) {
        int slot = kqh_slot(r, e, j);
        if (slot < 0) {
            return;
        }
        size_t rb = kq_row_bytes(KQ_Q6_K, inner);
        const uint8_t *wd = kqh_wslot(r, e, slot, 2, (size_t)hidden * rb) + (size_t)row * rb;
        const float *x = DP(const float, 8) + (size_t)j * inner;
        float vd = kqh_q6k_row1_f32(wd, x, inner);
        if ((threadIdx.x & 31) == 0) {
            DP(float, 9)[(size_t)j * hidden + row] = vd;
        }
        return;
    }
    int st = DI(20);
    size_t rbs = kq_row_bytes(st, inner);
    const uint8_t *wd = DP(const uint8_t, 19) + (size_t)row * rbs;
    const float *x = DP(const float, 8) + (size_t)tk * inner;
    if (st == KQ_Q8_R) {
        float sd[NT];
        kqh_q8r_row_nt<NT>(wd, x, inner, t, sd);
        if ((threadIdx.x & 31) == 0) {
            #pragma unroll
            for (int q = 0; q < NT; ++q) {
                if (q < t) {
                    DP(float, 9)[(size_t)(tk + q) * hidden + row] = sd[q];
                }
            }
        }
    } else {
        for (int q = 0; q < t; ++q) {
            float vd = kqh_q6k_row1_f32(wd, x + (size_t)q * inner, inner);
            if ((threadIdx.x & 31) == 0) {
                DP(float, 9)[(size_t)(tk + q) * hidden + row] = vd;
            }
        }
    }
}

void kqh_q6k_launch(const gp_rec *dr, const int64_t *denv, unsigned t, unsigned tk,
                    int64_t inner, int64_t hidden, int has_sh, int rot, cudaStream_t s)
{
    unsigned gi2 = (unsigned)cdiv(inner, 2);
    unsigned gh = (unsigned)cdiv(hidden, 4);
    unsigned ny = tk + (has_sh ? 1u : 0u);
    if (t == 1) {
        k_kqh_q6k_gu_all<1><<<dim3(gi2, ny), 64, 0, s>>>(dr, denv, rot);
        k_kqh_q6k_dn_all<1><<<dim3(gh, ny), 128, 0, s>>>(dr, denv);
    } else if (t == 2) {
        k_kqh_q6k_gu_all<2><<<dim3(gi2, ny), 64, 0, s>>>(dr, denv, rot);
        k_kqh_q6k_dn_all<2><<<dim3(gh, ny), 128, 0, s>>>(dr, denv);
    } else {
        k_kqh_q6k_gu_all<4><<<dim3(gi2, ny), 64, 0, s>>>(dr, denv, rot);
        k_kqh_q6k_dn_all<4><<<dim3(gh, ny), 128, 0, s>>>(dr, denv);
    }
}

/* ---------- __dp4a fused Q6_K + Q8_R Hot MoE (RECLANK_GPU_KQH_Q6K_I8=0 to disable) ----------
 * Uses int8 x (32-element block scale via kt_quant) with __dp4a + __vsub4:
 *   - gu_i8: 1 warp/row (4 superblocks/step), fuses gate + up + moe_act + shared Q8_R.
 *   - dn_i8: 16 lanes/row (2 superblocks/step -> 1 unrolled pass for inner=512), 8 rows/block. */
int kqh_q6k_i8_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RECLANK_GPU_KQH_Q6K_I8");
        on = v == NULL || atoi(v) != 0;
    }
    return on;
}

static __device__ __forceinline__ float kqh_hsum16(float v)
{
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
        v += __shfl_xor_sync(RC_FULL_MASK, v, o);
    }
    return v;
}

static __device__ __forceinline__ void kqh_q6k_row2_i8(const uint8_t *wg, const uint8_t *wu,
                                                       const int8_t *xq, const float *xs, int cols,
                                                       float *og, float *ou)
{
    const int lane = threadIdx.x & 31;
    const int hf = lane & 1, u = (lane >> 1) & 1, n = (lane >> 2) & 1, sbk = lane >> 3;
    const int sh_l = 2 * u, sh_h = 2 * u + 4;
    const int sc_l = 8 * n + hf + 2 * u, sc_h = sc_l + 4;
    float sg = 0.f, su = 0.f;
    for (int b = sbk; b < cols / 256; b += 4) {
        const int base = b * 256 + 128 * n + 32 * u + 16 * hf;
        const uint4 xl = *(const uint4 *)(xq + base);
        const uint4 xh = *(const uint4 *)(xq + base + 64);
        const uint32_t xlv[4] = {xl.x, xl.y, xl.z, xl.w};
        const uint32_t xhv[4] = {xh.x, xh.y, xh.z, xh.w};
        const float sl = xs[base >> 5], sh = xs[(base >> 5) + 2];

        const uint8_t *qlg = wg + (size_t)b * 210;
        const uint16_t *plg = (const uint16_t *)(qlg + 64 * n + 32 * u + 16 * hf);
        const uint16_t *phg = (const uint16_t *)(qlg + 128 + 32 * n + 16 * hf);
        const int8_t *scg = (const int8_t *)(qlg + 192);
        const float dg = kq_half(qlg + 208);
        int dlg = 0, dhg = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t lq = (uint32_t)plg[2 * k] | ((uint32_t)plg[2 * k + 1] << 16);
            uint32_t hq = (uint32_t)phg[2 * k] | ((uint32_t)phg[2 * k + 1] << 16);
            uint32_t cl = __vsub4((lq & 0x0f0f0f0fu) | (((hq >> sh_l) & 0x03030303u) << 4), 0x20202020u);
            uint32_t ch = __vsub4(((lq >> 4) & 0x0f0f0f0fu) | (((hq >> sh_h) & 0x03030303u) << 4), 0x20202020u);
            dlg = rc_dp4a((int)cl, (int)xlv[k], dlg);
            dhg = rc_dp4a((int)ch, (int)xhv[k], dhg);
        }
        sg = fmaf(dg * (float)scg[sc_l] * sl, (float)dlg,
                  fmaf(dg * (float)scg[sc_h] * sh, (float)dhg, sg));

        const uint8_t *qlu = wu + (size_t)b * 210;
        const uint16_t *plu = (const uint16_t *)(qlu + 64 * n + 32 * u + 16 * hf);
        const uint16_t *phu = (const uint16_t *)(qlu + 128 + 32 * n + 16 * hf);
        const int8_t *scu = (const int8_t *)(qlu + 192);
        const float du = kq_half(qlu + 208);
        int dlu = 0, dhu = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t lq = (uint32_t)plu[2 * k] | ((uint32_t)plu[2 * k + 1] << 16);
            uint32_t hq = (uint32_t)phu[2 * k] | ((uint32_t)phu[2 * k + 1] << 16);
            uint32_t cl = __vsub4((lq & 0x0f0f0f0fu) | (((hq >> sh_l) & 0x03030303u) << 4), 0x20202020u);
            uint32_t ch = __vsub4(((lq >> 4) & 0x0f0f0f0fu) | (((hq >> sh_h) & 0x03030303u) << 4), 0x20202020u);
            dlu = rc_dp4a((int)cl, (int)xlv[k], dlu);
            dhu = rc_dp4a((int)ch, (int)xhv[k], dhu);
        }
        su = fmaf(du * (float)scu[sc_l] * sl, (float)dlu,
                  fmaf(du * (float)scu[sc_h] * sh, (float)dhu, su));
    }
    *og = kqh_bf12_wsum(sg);
    *ou = kqh_bf12_wsum(su);
}

static __device__ __forceinline__ float kqh_q6k_row1_i8_half(const uint8_t *w, const int8_t *xq,
                                                             const float *xs, int cols)
{
    const int lane = threadIdx.x & 15;
    const int hf = lane & 1, u = (lane >> 1) & 1, n = (lane >> 2) & 1, sbk = lane >> 3;
    const int sh_l = 2 * u, sh_h = 2 * u + 4;
    const int sc_l = 8 * n + hf + 2 * u, sc_h = sc_l + 4;
    float s = 0.f;
    for (int b = sbk; b < cols / 256; b += 2) {
        const int base = b * 256 + 128 * n + 32 * u + 16 * hf;
        const uint4 xl = kq_ldca((const uint4 *)(xq + base));
        const uint4 xh = kq_ldca((const uint4 *)(xq + base + 64));
        const uint32_t xlv[4] = {xl.x, xl.y, xl.z, xl.w};
        const uint32_t xhv[4] = {xh.x, xh.y, xh.z, xh.w};
        const float sl = kq_ldca(xs + (base >> 5)), sh = kq_ldca(xs + (base >> 5) + 2);

        const uint8_t *ql = w + (size_t)b * 210;
        const uint16_t *pl = (const uint16_t *)(ql + 64 * n + 32 * u + 16 * hf);
        const uint16_t *ph = (const uint16_t *)(ql + 128 + 32 * n + 16 * hf);
        const int8_t *sc = (const int8_t *)(ql + 192);
        const float d = __half2float(kq_ldca((const __half *)(ql + 208)));
        int dl = 0, dh = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t lq = (uint32_t)kq_ldca(pl + 2 * k) | ((uint32_t)kq_ldca(pl + 2 * k + 1) << 16);
            uint32_t hq = (uint32_t)kq_ldca(ph + 2 * k) | ((uint32_t)kq_ldca(ph + 2 * k + 1) << 16);
            uint32_t cl = __vsub4((lq & 0x0f0f0f0fu) | (((hq >> sh_l) & 0x03030303u) << 4), 0x20202020u);
            uint32_t ch = __vsub4(((lq >> 4) & 0x0f0f0f0fu) | (((hq >> sh_h) & 0x03030303u) << 4), 0x20202020u);
            dl = rc_dp4a((int)cl, (int)xlv[k], dl);
            dh = rc_dp4a((int)ch, (int)xhv[k], dh);
        }
        s = fmaf(d * (float)kq_ldca(sc + sc_l) * sl, (float)dl,
                 fmaf(d * (float)kq_ldca(sc + sc_h) * sh, (float)dh, s));
    }
    return kqh_hsum16(s);
}

template <int NT, bool HALF>
static __device__ __forceinline__ void kqh_q8r_row_i8_nt(const uint8_t *w, const int8_t *xq,
                                                         const float *xs, int cols, int t, float *out)
{
    const int lane = threadIdx.x & (HALF ? 15 : 31);
    const int np = cols >> 5;
    const __half *ds = (const __half *)(w + cols);
    float sum[NT];
    #pragma unroll
    for (int q = 0; q < NT; ++q) {
        sum[q] = 0.f;
    }
    for (int c = 16 * lane; c < cols; c += HALF ? 256 : 512) {
        const uint4 qw = kq_ldcg((const uint4 *)(w + c));
        const float dc = __half2float(kq_ldca(ds + (c >> 5)));
        #pragma unroll
        for (int q = 0; q < NT; ++q) {
            if (q < t) {
                const uint4 xv = kq_ldca((const uint4 *)(xq + (size_t)q * cols + c));
                int si = rc_dp4a((int)qw.x, (int)xv.x, 0);
                si = rc_dp4a((int)qw.y, (int)xv.y, si);
                si = rc_dp4a((int)qw.z, (int)xv.z, si);
                si = rc_dp4a((int)qw.w, (int)xv.w, si);
                sum[q] = fmaf((float)si, dc * kq_ldca(xs + (size_t)q * np + (c >> 5)), sum[q]);
            }
        }
    }
    #pragma unroll
    for (int q = 0; q < NT; ++q) {
        out[q] = HALF ? kqh_hsum16(sum[q]) : kqh_bf12_wsum(sum[q]);
    }
}

template <int NT>
__global__ void __launch_bounds__(128, 8)
k_kqh_q6k_gu_i8(const gp_rec *r, const int64_t *e, const int8_t *xq, const float *xs, int rot)
{
    PDL_START();
    const int j = blockIdx.y;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int inner = DI(12), hidden = DI(13), k = DI(11), t = DI(16), tk = t * k;
    if (row >= inner) {
        return;
    }
    if (j < tk) {
        const int slot = kqh_slot(r, e, j);
        if (slot < 0) {
            return;
        }
        const size_t rb = kq_row_bytes(KQ_Q6_K, hidden);
        const uint8_t *wg = kqh_wslot(r, e, slot, 0, (size_t)inner * rb) + (size_t)row * rb;
        const uint8_t *wu = kqh_wslot(r, e, slot, 1, (size_t)inner * rb) + (size_t)row * rb;
        const int tok = j / k;
        float vg, vu;
        kqh_q6k_row2_i8(wg, wu, xq + (size_t)tok * hidden, xs + (size_t)tok * (hidden >> 5), hidden, &vg, &vu);
        if ((threadIdx.x & 31) == 0) {
            DP(float, 8)[(size_t)j * inner + row] = moe_act(vg, vu, rot);
        }
        return;
    }
    const int st = DI(20);
    const size_t rbs = kq_row_bytes(st, hidden);
    const uint8_t *wg = DP(const uint8_t, 17) + (size_t)row * rbs;
    const uint8_t *wu = DP(const uint8_t, 18) + (size_t)row * rbs;
    if (st == KQ_Q8_R) {
        float sg[NT], su[NT];
        kqh_q8r_row_i8_nt<NT, false>(wg, xq, xs, hidden, t, sg);
        kqh_q8r_row_i8_nt<NT, false>(wu, xq, xs, hidden, t, su);
        if ((threadIdx.x & 31) == 0) {
            #pragma unroll
            for (int q = 0; q < NT; ++q) {
                if (q < t) {
                    DP(float, 8)[(size_t)(tk + q) * inner + row] = moe_act(sg[q], su[q], rot);
                }
            }
        }
    } else {
        for (int q = 0; q < t; ++q) {
            float vg, vu;
            kqh_q6k_row2_i8(wg, wu, xq + (size_t)q * hidden, xs + (size_t)q * (hidden >> 5), hidden, &vg, &vu);
            if ((threadIdx.x & 31) == 0) {
                DP(float, 8)[(size_t)(tk + q) * inner + row] = moe_act(vg, vu, rot);
            }
        }
    }
}

template <int NT>
__global__ void __launch_bounds__(128, 8)
k_kqh_q6k_dn_i8(const gp_rec *r, const int64_t *e, const int8_t *axq, const float *axs)
{
    PDL_START();
    const int j = blockIdx.y;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 4);
    const int inner = DI(12), hidden = DI(13), t = DI(16), tk = t * DI(11);
    if (row >= hidden) {
        return;
    }
    if (j < tk) {
        const int slot = kqh_slot(r, e, j);
        if (slot < 0) {
            return;
        }
        const size_t rb = kq_row_bytes(KQ_Q6_K, inner);
        const uint8_t *wd = kqh_wslot(r, e, slot, 2, (size_t)hidden * rb) + (size_t)row * rb;
        const float vd = kqh_q6k_row1_i8_half(wd, axq + (size_t)j * inner, axs + (size_t)j * (inner >> 5), inner);
        if ((threadIdx.x & 15) == 0) {
            DP(float, 9)[(size_t)j * hidden + row] = vd;
        }
        return;
    }
    const int st = DI(20);
    const size_t rbs = kq_row_bytes(st, inner);
    const uint8_t *wd = DP(const uint8_t, 19) + (size_t)row * rbs;
    const int8_t *axq_s = axq + (size_t)tk * inner;
    const float *axs_s = axs + (size_t)tk * (inner >> 5);
    if (st == KQ_Q8_R) {
        float sd[NT];
        kqh_q8r_row_i8_nt<NT, true>(wd, axq_s, axs_s, inner, t, sd);
        if ((threadIdx.x & 15) == 0) {
            #pragma unroll
            for (int q = 0; q < NT; ++q) {
                if (q < t) {
                    DP(float, 9)[(size_t)(tk + q) * hidden + row] = sd[q];
                }
            }
        }
    } else {
        for (int q = 0; q < t; ++q) {
            const float vd = kqh_q6k_row1_i8_half(wd, axq_s + (size_t)q * inner, axs_s + (size_t)q * (inner >> 5), inner);
            if ((threadIdx.x & 15) == 0) {
                DP(float, 9)[(size_t)(tk + q) * hidden + row] = vd;
            }
        }
    }
}

void kqh_q6k_i8_gu_launch(const gp_rec *dr, const int64_t *denv, const int8_t *xq, const float *xs,
                          unsigned t, unsigned tk, int64_t inner, int has_sh, int rot, cudaStream_t s)
{
    unsigned gi4 = (unsigned)cdiv(inner, 4);
    unsigned ny = tk + (has_sh ? 1u : 0u);
    if (t == 1) {
        k_kqh_q6k_gu_i8<1><<<dim3(gi4, ny), 128, 0, s>>>(dr, denv, xq, xs, rot);
    } else if (t == 2) {
        k_kqh_q6k_gu_i8<2><<<dim3(gi4, ny), 128, 0, s>>>(dr, denv, xq, xs, rot);
    } else {
        k_kqh_q6k_gu_i8<4><<<dim3(gi4, ny), 128, 0, s>>>(dr, denv, xq, xs, rot);
    }
}

void kqh_q6k_i8_dn_launch(const gp_rec *dr, const int64_t *denv, const int8_t *axq, const float *axs,
                          unsigned t, unsigned tk, int64_t hidden, int has_sh, cudaStream_t s)
{
    unsigned gh8 = (unsigned)cdiv(hidden, 8);
    unsigned ny = tk + (has_sh ? 1u : 0u);
    if (t == 1) {
        k_kqh_q6k_dn_i8<1><<<dim3(gh8, ny), 128, 0, s>>>(dr, denv, axq, axs);
    } else if (t == 2) {
        k_kqh_q6k_dn_i8<2><<<dim3(gh8, ny), 128, 0, s>>>(dr, denv, axq, axs);
    } else {
        k_kqh_q6k_dn_i8<4><<<dim3(gh8, ny), 128, 0, s>>>(dr, denv, axq, axs);
    }
}

/* The KQ_NVX experts of GP_KQ_HOT_MOE (the pairs j < t top_k): a block of KS
 * warps for each group of 16 rows (blockIdx.x), pair (blockIdx.y), and
 * matrix (blockIdx.z: gate or up; down with dn). Warp w takes the blocks
 * of 32 columns w, w + KS, ... of the group (kq_nvx_group for a part of
 * the columns), and the warps add their sums in shared memory. With a warp
 * for each whole group (k_kqh_gu) a step had about 250 KB of loads in
 * flight: 166 GB/s, 72 us for the gate and up of a layer. */
template <int KS>
__global__ void __launch_bounds__(32 * KS) k_kqh_nvx(const gp_rec *r, const int64_t *e, int dn, int ct)
{
    PDL_START();
    __shared__ float red[KS][16];
    int grp = blockIdx.x, j = blockIdx.y, up = blockIdx.z;
    int slot = kqh_slot(r, e, j), zc = slot < 0 && kqh_zc(r, e, j);
    if (slot < 0 && !zc) {
        return;
    }
    int inner = DI(12), hidden = DI(13), k = DI(11);
    int cols = dn ? inner : hidden;
    size_t rb = kq_row_bytes(KQ_NVX, cols);
    const uint8_t *w;
    if (zc) {
        /* expert idx[j] of the copy in host memory, over PCIe */
        size_t ex = (size_t)DP(const int, 2)[j];
        const int64_t *zt = DP(const int64_t, 23);
        w = dn ? (const uint8_t *)(intptr_t)zt[2] + ex * hidden * rb
               : (const uint8_t *)(intptr_t)zt[up ? 1 : 0] + ex * inner * rb;
    } else {
        w = dn ? kqh_wslot(r, e, slot, 2, (size_t)hidden * rb)
               : kqh_wslot(r, e, slot, up, (size_t)inner * rb);
    }
    const uint8_t *wg = w + (size_t)16 * grp * rb;
    const float *x = dn ? DP(const float, 8) + (size_t)j * inner
                        : DP(const float, 0) + (size_t)(j / k) * hidden;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, st = lane / 4, q = lane % 4, h = st / 4;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll 2
    for (int b = warp; b < cols / 32; b += KS) {
        const uint8_t *blk = wg + 16 + (size_t)b * KQ_NVX_BB;
        uint2 c = *(const uint2 *)(blk + 8 * lane);
        float4 xv = *(const float4 *)(x + 32 * b + 4 * st);
        uint32_t s01 = *(const uint16_t *)(blk + 256 + 16 * h + 2 * q);
        uint32_t s89 = *(const uint16_t *)(blk + 256 + 16 * h + 8 + 2 * q);
        acc[0] += kq_e4m3s(s01 & 255) * kq_dot4s8(kt_e2m1x4(c.x), xv);
        acc[1] += kq_e4m3s(s01 >> 8) * kq_dot4s8(kt_e2m1x4(c.y), xv);
        acc[2] += kq_e4m3s(s89 & 255) * kq_dot4s8(kt_e2m1x4(c.x >> 4), xv);
        acc[3] += kq_e4m3s(s89 >> 8) * kq_dot4s8(kt_e2m1x4(c.y >> 4), xv);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        for (int o = 4; o < 32; o <<= 1) {
            acc[i] += __shfl_xor_sync(RC_FULL_MASK, acc[i], o);
        }
    }
    if (lane < 4) {
        red[warp][2 * lane] = acc[0];
        red[warp][2 * lane + 1] = acc[1];
        red[warp][2 * lane + 8] = acc[2];
        red[warp][2 * lane + 9] = acc[3];
    }
    __syncthreads();
    if (threadIdx.x < 16) {
        float sm = 0.f;
        #pragma unroll
        for (int i = 0; i < KS; ++i) {
            sm += red[i][threadIdx.x];
        }
        if (ct && dn) {
            /* the contract (gg_moe_rot 4): y = bf16(bf16(D2) bf16(w g)) of the pair */
            float d2 = sm * 128.f, wg_ = rc_bf16r(DP(const float, 1)[j] * *(const float *)wg);
            sm = rc_bf16r(rc_bf16r(d2) * wg_);
        } else {
            sm *= 128.f * *(const float *)wg;        /* 0.5 g, and the 2^8 of kq_e4m3s */
        }
        if (dn) {
            DP(float, 9)[(size_t)j * hidden + 16 * grp + threadIdx.x] = sm;
        } else {
            DP(float, 7)[(size_t)j * 2 * inner + up * inner + 16 * grp + threadIdx.x] = sm;
        }
    }
}
__global__ void __launch_bounds__(KQH_CT_T) k_kqh_nvx_ct(const gp_rec *r, const int64_t *e, int dn)
{
    PDL_START();
    __shared__ float th[16][KQH_CT_NH + 1];
    __shared__ uint8_t scb[16][KQH_CT_NH + 4];     /* (the scale byte of each row and half: the serial sums
                                                     * below read shared memory, not a global load a step) */
    int grp = blockIdx.x, j = blockIdx.y, up = blockIdx.z;
    int slot = kqh_slot(r, e, j), zc = slot < 0 && kqh_zc(r, e, j);
    if (slot < 0 && !zc) {
        return;
    }
    int inner = DI(12), hidden = DI(13), k = DI(11);
    int cols = dn ? inner : hidden, nh = cols / 16;
    size_t rb = kq_row_bytes(KQ_NVX, cols);
    const uint8_t *w;
    if (zc) {
        size_t ex = (size_t)DP(const int, 2)[j];
        const int64_t *zt = DP(const int64_t, 23);
        w = dn ? (const uint8_t *)(intptr_t)zt[2] + ex * hidden * rb
               : (const uint8_t *)(intptr_t)zt[up ? 1 : 0] + ex * inner * rb;
    } else {
        w = dn ? kqh_wslot(r, e, slot, 2, (size_t)hidden * rb)
               : kqh_wslot(r, e, slot, up, (size_t)inner * rb);
    }
    const uint8_t *wg = w + (size_t)16 * grp * rb;
    const float *x = dn ? DP(const float, 8) + (size_t)j * inner : DP(const float, 0) + (size_t)(j / k) * hidden;
    /* the E2M1 values of the 16 codes (sign bit 8), in shared memory (an array of the thread indexed
     * by the code lands in local memory) */
    __shared__ float e2s[16];
    if (threadIdx.x < 16) {
        const int c = threadIdx.x & 7, m = c & 1, ex = c >> 1;
        const float v = ex == 0 ? 0.5f * (float)m : ldexpf(1.f + 0.5f * (float)m, ex - 1);
        e2s[threadIdx.x] = threadIdx.x & 8 ? -v : v;
    }
    __syncthreads();
#pragma unroll 2
    for (int q = threadIdx.x; q < 16 * nh; q += blockDim.x) {
        int row = q % 16, h = q / 16, b = h / 2;
        const uint8_t *blk = wg + 16 + (size_t)b * KQ_NVX_BB;
        int sh = row < 8 ? 0 : 4, r8 = row % 8, k0 = 4 * (h % 2);
        float a[4] = {0.f, 0.f, 0.f, 0.f};
        /* (the 4 codes of a step in one word, the 4 values of x in one float4: the loads of the
         * step; the products and sums in the order of the CPU's kq_nvx_rows_f) */
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int kk = k0 + i;
            const uint32_t cw = kq_ldcg((const uint32_t *)(blk + 32 * kk + 4 * r8));
            const float4 xv = kq_ldx4((const float4 *)(x + 32 * b + 4 * kk));
            const float xs4[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                a[u] = fmaf(e2s[(cw >> (8 * u + sh)) & 15], xs4[u], a[u]);
            }
        }
        th[row][h] = __fadd_rn(__fadd_rn(a[0], a[1]), __fadd_rn(a[2], a[3]));
        scb[row][h] = kq_ldcg(blk + 256 + 16 * (h % 2) + row);
    }
    __syncthreads();
    if (threadIdx.x < 16) {
        int row = threadIdx.x;
        float f = 0.f;
#pragma unroll 8
        for (int h = 0; h < nh; ++h) {
            f = fmaf(th[row][h], kq_e4m3s(scb[row][h]), f);
        }
        float g = kq_ldcg((const float *)wg);
        if (dn) {
            float wq = rc_bf16r(__fmul_rn(DP(const float, 1)[j], g));
            DP(float, 9)[(size_t)j * hidden + 16 * grp + row] = rc_bf16r(__fmul_rn(rc_bf16r(__fmul_rn(f, 256.f)), wq));
        } else {
            DP(float, 7)[(size_t)j * 2 * inner + up * inner + 16 * grp + row] = __fmul_rn(f, __fmul_rn(256.f, g));
        }
    }
}
template <int KS, bool X2>
__global__ void __launch_bounds__(32 * KS) k_kqh_nvx_q(const gp_rec *r, const int64_t *e, int dn,
                                                       const int8_t *xq, const int8_t *xl, const float *xs)
{
    PDL_START();
    __shared__ float pb[KQH_NVX_NB][16];
    int grp = blockIdx.x, j = blockIdx.y, up = blockIdx.z;
    int slot = kqh_slot(r, e, j), zc = slot < 0 && kqh_zc(r, e, j);
    if (slot < 0 && !zc) {
        return;
    }
    int inner = DI(12), hidden = DI(13), k = DI(11);
    int cols = dn ? inner : hidden, nb = cols / 32;
    size_t rb = kq_row_bytes(KQ_NVX, cols);
    const uint8_t *w;
    if (zc) {
        size_t ex = (size_t)DP(const int, 2)[j];
        const int64_t *zt = DP(const int64_t, 23);
        w = dn ? (const uint8_t *)(intptr_t)zt[2] + ex * hidden * rb
               : (const uint8_t *)(intptr_t)zt[up ? 1 : 0] + ex * inner * rb;
    } else {
        w = dn ? kqh_wslot(r, e, slot, 2, (size_t)hidden * rb)
               : kqh_wslot(r, e, slot, up, (size_t)inner * rb);
    }
    const uint8_t *wg = w + (size_t)16 * grp * rb;
    /* the int8 row: the act of pair j (down), else token j / k */
    size_t x0 = dn ? (size_t)j * inner : (size_t)(j / k) * hidden;
    const int8_t *xh = xq + x0;
    const float *xsr = xs + x0 / 32;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, st = lane / 4, q = lane % 4;
    for (int b = warp; b < nb; b += KS) {
        const uint8_t *blk = wg + 16 + (size_t)b * KQ_NVX_BB;
        uint2 c = *(const uint2 *)(blk + 8 * lane);
        int xv = *(const int *)(xh + 32 * b + 4 * st);
        int wv[4] = {(int)kt_e2m1x4(c.x), (int)kt_e2m1x4(c.y), (int)kt_e2m1x4(c.x >> 4),
                     (int)kt_e2m1x4(c.y >> 4)};
        int a[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            a[i] = rc_dp4a(wv[i], xv, 0);
        }
        if (X2) {
            int xlv = *(const int *)(xl + x0 + 32 * b + 4 * st);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                a[i] = 128 * a[i] + rc_dp4a(wv[i], xlv, 0);
            }
        }
        /* the 4 steps of each half (lane bits 2 and 3), then the other half */
        int o[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            a[i] += __shfl_xor_sync(RC_FULL_MASK, a[i], 4);
            a[i] += __shfl_xor_sync(RC_FULL_MASK, a[i], 8);
            o[i] = __shfl_xor_sync(RC_FULL_MASK, a[i], 16);
        }
        if (lane < 4) {
            /* rows 2q, 2q + 1 (low 4 bits), 2q + 8, 2q + 9 (high) */
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int row = 2 * q + (i & 1) + (i >> 1) * 8;
                float s0 = kq_e4m3s(blk[256 + row]), s1 = kq_e4m3s(blk[272 + row]);
                pb[b][row] = fmaf((float)o[i], s1, __fmul_rn((float)a[i], s0));
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < 16) {
        float f = 0.f;
        for (int b = 0; b < nb; ++b) {
            f = fmaf(pb[b][threadIdx.x], xsr[b], f);
        }
        f = __fmul_rn(f, __fmul_rn(128.f, *(const float *)wg));     /* 0.5 g, and 2^8 of kq_e4m3s */
        if (dn) {
            DP(float, 9)[(size_t)j * hidden + 16 * grp + threadIdx.x] = f;
        } else {
            DP(float, 7)[(size_t)j * 2 * inner + up * inner + 16 * grp + threadIdx.x] = f;
        }
    }
}

int kqh_nvx_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RECLANK_GPU_KQH_NVX");
        on = !(v && v[0] == '0');
    }
    return on;
}

__global__ void k_kqh_sum(const gp_rec *r, const int64_t *e, int ct)
{
    PDL_START();
    int c = blockIdx.x * blockDim.x + threadIdx.x, tok = blockIdx.y;
    int hidden = DI(13), k = DI(11), tk = DI(16) * k;
    if (c >= hidden) {
        return;
    }
    const float *val = DP(const float, 1), *de = DP(const float, 9);
    float acc = 0.f;
    for (int s2 = 0; s2 < k; ++s2) {
        int j = tok * k + s2;
        if (kqh_on(r, e, j)) {
            acc += ct ? de[(size_t)j * hidden + c] : val[j] * de[(size_t)j * hidden + c];
        }
    }
    if (ct) {
        int has = DP(const uint8_t, 17) != NULL;
        DP(float, 10)[(size_t)tok * hidden + c] = moe_b12x_out(
            acc, has, has ? DP(const float, 21)[tok] : 0.f, has ? de[(size_t)(tk + tok) * hidden + c] : 0.f);
        return;
    }
    if (DP(const uint8_t, 17) != NULL) {
        float sw = 1.f / (1.f + expf(-DP(const float, 21)[tok]));
        acc += sw * de[(size_t)(tk + tok) * hidden + c];
    }
    DP(float, 10)[(size_t)tok * hidden + c] = acc;
}
/* GP_MOE_COMBINE: val, idx, slots, zc, de, rows, out, k, hidden, t, slog,
 * cold. The output of the experts of t tokens in the order of the router,
 * wherever each one ran: slot s of token j (pair p = j k + s) adds val[p]
 * times its row, the de of GP_KQ_HOT_MOE for a hot pair (slots[idx[p]] >=
 * 0, or zc[p]: the copy in host memory), else the row of the CPU in rows
 * (pinned host memory: the KQ_MOE rows form, act bit 64): row p of a
 * group, row n of a step (its n-th cold slot: GP_HOT_SPLIT lists them in
 * their order). A pair of a group with no cold expert there (cold[p] < 0,
 * the padding rows) adds nothing. Then the shared expert (row t k + j of de)
 * times sigmoid(slog[j]), as k_kqh_sum. So a token has the same bits
 * whichever experts the GPU holds (the hot and the cold experts give the
 * same bits: scripts/check_nvx_hot.py). */
__global__ void k_moe_combine(const gp_rec *r, const int64_t *e, int ct)
{
    PDL_START();
    int c = blockIdx.x * blockDim.x + threadIdx.x, tok = blockIdx.y;
    int k = DI(7), hidden = DI(8), t = DI(9);
    if (c >= hidden) {
        return;
    }
    const float *val = DP(const float, 0), *de = DP(const float, 4), *rows = DP(const float, 5);
    const int *idx = DP(const int, 1), *slots = DP(const int, 2);
    const int *zc = r->tag[3] != GP_T_NONE ? DP(const int, 3) : NULL;
    const int *cold = r->tag[11] != GP_T_NONE ? DP(const int, 11) : NULL;
    float v[KQH_TOPK_MAX];
    int n = 0;
    #pragma unroll 4
    for (int s = 0; s < k; ++s) {
        int p = tok * k + s;
        if (slots[idx[p]] >= 0 || (zc != NULL && zc[p])) {
            v[s] = de[(size_t)p * hidden + c];
        } else if (t > 1 && cold != NULL && cold[p] < 0) {
            v[s] = 0.f;
        } else {
            v[s] = __ldcv(rows + (size_t)(t == 1 ? n++ : p) * hidden + c);
        }
    }
    float acc = 0.f;
    if (ct) {
        /* the contract: the rows are the y of each pair (weighted, rounded) */
        for (int s = 0; s < k; ++s) {
            acc += v[s];
        }
        int has = r->tag[10] != GP_T_NONE && DP(const float, 10) != NULL;
        DP(float, 6)[(size_t)tok * hidden + c] = moe_b12x_out(
            acc, has, has ? DP(const float, 10)[tok] : 0.f, has ? de[(size_t)(t * k + tok) * hidden + c] : 0.f);
        return;
    }
    for (int s = 0; s < k; ++s) {
        acc += val[tok * k + s] * v[s];
    }
    if (r->tag[10] != GP_T_NONE && DP(const float, 10) != NULL) {     /* (no shared expert: LFM2) */
        float sw = 1.f / (1.f + expf(-DP(const float, 10)[tok]));
        acc += sw * de[(size_t)(t * k + tok) * hidden + c];
    }
    DP(float, 6)[(size_t)tok * hidden + c] = acc;
}

/* GP_ADD_RMS: x, o, w, h, rows, cols, eps. x += o, then h = rms_norm(x) w
 * (GP_ADD and GP_RMS_NORM of compile_qwen_step in one kernel). One block
 * for each row. */
__global__ void k_add_rms(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    int cols = DI(5);
    float *x = DP(float, 0) + (size_t)blockIdx.x * cols;
    const float *o = DP(const float, 1) + (size_t)blockIdx.x * cols;
    const float *w = DP(const float, 2);
    float *h = DP(float, 3) + (size_t)blockIdx.x * cols;
    float ss = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float v = x[i] + o[i];
        x[i] = v;
        ss += v * v;
    }
    ss = block_sum(ss);
    float s = 1.0f / sqrtf(ss / (float)cols + df(r, e, 6));
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        h[i] = x[i] * s * w[i];
    }
}

/* The forms of this unit's template kernels that other units launch (build.py --instances). */
template __global__ void k_gdn_commit_heads<128>(float*, float const*, int, int, unsigned long, int);
template __global__ void k_gdn_out<128>(gp_rec const*, long const*);
template __global__ void k_gdn_prep<128>(gp_rec const*, long const*);
template __global__ void k_gdn_scan<128, 4, false, 32>(gp_rec const*, long const*);
template __global__ void k_gdn_scan<128, 4, true, 16>(gp_rec const*, long const*);
template __global__ void k_gdn_scan<128, 8, false, 32>(gp_rec const*, long const*);
template __global__ void k_gdn_scan<128, 8, true, 16>(gp_rec const*, long const*);
template __global__ void k_kqh_nvx<4>(gp_rec const*, long const*, int, int);
template __global__ void k_kqh_nvx<8>(gp_rec const*, long const*, int, int);
template __global__ void k_kqh_nvx_q<4, false>(gp_rec const*, long const*, int, signed char const*, signed char const*, float const*);
template __global__ void k_kqh_nvx_q<4, true>(gp_rec const*, long const*, int, signed char const*, signed char const*, float const*);
template __global__ void k_kqh_nvx_q<8, false>(gp_rec const*, long const*, int, signed char const*, signed char const*, float const*);
template __global__ void k_kqh_nvx_q<8, true>(gp_rec const*, long const*, int, signed char const*, signed char const*, float const*);

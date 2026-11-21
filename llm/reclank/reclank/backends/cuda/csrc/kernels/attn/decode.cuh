/* The interface of decode.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once
/* ---------- attention ---------- */

/* The operands of the norm of the query, the key, and the value. GP_QKV_NORM
 * has them in this order. GP_QKV_NORM_ROPE has head_dim and eps at 12 and
 * 13. */
struct qkv_ix {
    int q, qw, qr, k, kw, kr, v, vr, hd, eps;
};
__global__ void k_qkv_norm(const gp_rec *r, const int64_t *e, qkv_ix ix);

/* The operands of the rope. GP_ROPE has them in this order. */
struct rope_ix {
    int q, qr, qh, k, kr, kh, cos, sin, hd;
};
__global__ void k_rope(const gp_rec *r, const int64_t *e, rope_ix ix);
template <int NK>
__global__ void __launch_bounds__(128) k_qkv_norm_rope(const gp_rec *r, const int64_t *e,
                                                       qkv_ix ix, rope_ix rx);

/* The row stride of a float32 cache from its head stride hs: position-major
 * (positions, kv heads, hd) has hs == hd and rows of kvh hd values; the
 * head-major form (kv heads, positions, hd) has rows of hd. All the caches
 * are position-major now; the kernels take both. */
__host__ __device__ __forceinline__ size_t kv_rs(size_t hs, int kvh, int hd)
{
    return hs == (size_t)hd ? (size_t)kvh * hd : (size_t)hd;
}
__global__ void k_kv_write_heads(const gp_rec *r, const int64_t *e);

/* The attention in two kernels, with the method of FlashDecoding. A decode
 * step has few heads, so one block for each head leaves most of the GPU idle.
 * Here the keys of each key and value head go to chunks of len keys. The
 * value len is n / ATTN_CHUNKS, but at least ATTN_MIN_KEYS. Thus a short context gets
 * a few small chunks, and a long context gets ATTN_CHUNKS chunks.
 *
 * The launch
 * has ATTN_CHUNKS blocks for each head. A block past the last chunk does
 * nothing.
 *
 * The kernel k_attn_part: block (kv, c) takes chunk c of the keys of key and
 * value head kv. It does this for all the query heads of that head (rep
 * heads), so it reads each key and value row one time. For each query head h and chunk c,
 * it writes hd + 2 values to the scratch of the program:
 *
 * - the sum of exp(score - m) times the value rows;
 * - m, the maximum of the scores of the chunk;
 * - l, the sum of exp(score - m).
 *
 * The kernel k_attn_join: block h adds the parts of head h. Part c gets the
 * weight exp(m_c - M), where M is the largest m_c. The kernel then divides by
 * the sum of the weighted l_c. */
#define ATTN_CHUNKS 256
#define ATTN_MIN_KEYS 32
#define ATTN_TILE 128
#define ATTN_REP 8
#define ATTN_KEYS 4          /* ATTN_KEYS * ATTN_REP = 32, the lanes of a warp */

/* The keys of a chunk, and the count of chunks, for n keys. */
__device__ __forceinline__ int attn_len(int n)
{
    return max(ATTN_MIN_KEYS, (n + ATTN_CHUNKS - 1) / ATTN_CHUNKS);
}

/* The operands of one attention, for the three layouts of the cache. */
struct attn_d {
    const float *q;
    const float *k, *v;          /* the float cache */
    const int16_t *kq, *vq;      /* the int16 cache */
    const int8_t *kq8, *vq8;     /* the int8 keys (kf8) and values (vf8) */
    const float *ks, *vs;        /* its scale for each group of 32 values */
    float *sc, *out;
    int qh, kvh, hd, n, window, i16;  /* i16: a quantized cache */
    int kf8, vf8;                /* the keys, the values in int8 */
    int64_t kp0, p;              /* the position of key row 0, and of the query */
    size_t hstride, rstride;     /* the distance of two heads and of two rows */
    const int32_t *rows;         /* GP_ATTN_QSA: the rows of the keys, or null */
    const uint8_t *kt, *vt;      /* tq: the TQ6 cache (tq6x8), q and out rotated */
    int tq;
    const float *cb;             /* tq: the codebook (in shared memory, or tq6_cb_d) */
    const uint8_t *k20, *v20;    /* f20: the F20 rows of the cache at position 0 (kv_rb bytes a key head) */
    int f20;
    size_t kv_rb;
};

/* GP_ATTN_F32H reads the E4B cache, which has the shape (heads, positions,
 * head_dim). Its operands:
 *
 *     q, k, v, scores, out, q_heads, kv_heads, head_dim, tokens (1), pos,
 *     head_stride, window, slide
 *
 * The pointers k and v point at position 0. With slide, the keys start at
 * the first position of the window.
 *
 * GP_ATTN_F32 reads the float cache of the 26B model, which has the shape
 * (rows, kv_heads, head_dim). Its operands:
 *
 *     q, k, v, scores, out, q_heads, kv_heads, head_dim, n, pos, base, window
 *
 * The pointers k and v point at the first key row. Its position is base.
 *
 * GP_ATTN_QC reads the int16 cache of the 26B model, with the same shape.
 * Its operands:
 *
 *     q, kq, ks, vq, vs, scores, out, q_heads, kv_heads, head_dim, n
 *
 * The pointers point at the first key row. Every one of the n rows is in
 * the window of the query.
 *
 * GP_ATTN_QSA (Qwen3.8, backends/cpu/csrc/common/qsa.c) reads the int16 cache on the rows that
 * QSA_SELECT gave. On the GPU, a record has one query (t = 1):
 *
 *     q, kq, ks, vq, vs, scores, out, q_heads, kv_heads, head_dim, 1, pos,
 *     sel, cnt, maxsel
 *
 * cnt[0] is the count of the rows in sel, or -1 for the pos + 1 rows. */
__device__ attn_d attn_get(const gp_rec *r, const int64_t *e)
#if defined(__CUDA_ARCH__)
{
    attn_d a;
    memset(&a, 0, sizeof(a));
    a.q = DP(const float, 0);
    if (r->op == GP_ATTN_QC || r->op == GP_ATTN_QSA || r->op == GP_ATTN_Q8 ||
        r->op == GP_ATTN_V8 || r->op == GP_ATTN_TQ) {
        a.i16 = 1;
        a.tq = r->op == GP_ATTN_TQ || (r->op == GP_ATTN_QSA && DI(15) == 4);
        a.cb = tq6_cb_d;
        a.kt = DP(const uint8_t, 1);
        a.vt = DP(const uint8_t, 3);
        a.kf8 = r->op == GP_ATTN_Q8;
        a.vf8 = r->op == GP_ATTN_Q8 || r->op == GP_ATTN_V8;
        if (r->op == GP_ATTN_QSA) {
            /* operand 15 (or none): 0 int16, 1 int8, 2 int16 keys and int8
             * values (3 float32 and 4 TQ6 below) */
            int form = DI(15);
            a.kf8 = form == 1;
            a.vf8 = form >= 1;
        }
        a.kq = DP(const int16_t, 1);
        a.kq8 = DP(const int8_t, 1);
        a.vq8 = DP(const int8_t, 3);
        a.ks = DP(const float, 2);
        a.vq = DP(const int16_t, 3);
        a.vs = DP(const float, 4);
        a.sc = DP(float, 5);
        a.out = DP(float, 6);
        a.qh = DI(7);
        a.kvh = DI(8);
        a.hd = DI(9);
        a.n = DI(10);
        a.window = 0;
        a.kp0 = 0;
        a.p = a.n;
        if (r->op == GP_ATTN_QSA) {
            int c = DP(const int32_t, 13)[0];
            a.p = di(r, e, 11);
            a.n = c < 0 ? (int)(a.p + 1) : c;
            a.rows = c < 0 ? NULL : DP(const int32_t, 12);
        }
        a.hstride = (size_t)a.hd;
        a.rstride = (size_t)a.kvh * a.hd;
        if (r->op == GP_ATTN_QSA && DI(15) == 3) {
            /* float32 rows: head stride operand 16 (kv_rs) */
            a.i16 = 0;
            a.kf8 = a.vf8 = 0;
            a.k = DP(const float, 1);
            a.v = DP(const float, 3);
            a.hstride = (size_t)di(r, e, 16);
            a.rstride = kv_rs(a.hstride, a.kvh, a.hd);
        }
        return a;
    }
    a.sc = DP(float, 3);
    a.out = DP(float, 4);
    a.qh = DI(5);
    a.kvh = DI(6);
    a.hd = DI(7);
    a.p = di(r, e, 9);
    a.window = DI(11);
    if (r->op == GP_ATTN_F32H) {
        int64_t lo = (DI(12) && a.window > 0) ? a.p - a.window + 1 : 0;
        if (lo < 0) {
            lo = 0;
        }
        a.kp0 = lo;
        a.n = (int)(a.p + 1 - lo);
        a.hstride = (size_t)di(r, e, 10);
        a.rstride = kv_rs(a.hstride, a.kvh, a.hd);
        a.k = DP(const float, 1) + (size_t)lo * a.rstride;
        a.v = DP(const float, 2) + (size_t)lo * a.rstride;
        if (r->tag[14] != GP_T_NONE && DI(14) == 1) {
            /* operand 14: K and V are F20 rows (positions x kv_heads x f20_row_bytes(head_dim)) */
            a.f20 = 1;
            a.kv_rb = f20_row_bytes(a.hd);
            a.k20 = DP(const uint8_t, 1);
            a.v20 = DP(const uint8_t, 2);
        }
    } else {
        a.kp0 = di(r, e, 10);
        a.n = DI(8);
        a.hstride = (size_t)a.hd;
        a.rstride = (size_t)a.kvh * a.hd;
        a.k = DP(const float, 1);
        a.v = DP(const float, 2);
    }
    return a;
}
#else
;
#endif

/* Read 8 values as floats: values i to i + 7 of row j of head kv. With key
 * 1 they come from the key cache, and with key 0 from the value cache. The
 * index i is a multiple of 8. Thus one load of 16 bytes (int16) or two loads
 * of 16 bytes (float) read them. Wide loads keep more bytes in flight. A
 * load of one value for each lane reached only about 58 GB/s. */
__device__ __forceinline__ void attn_kv8(const attn_d &a, int key, int kv, int j, int i,
                                         float *out)
{
    size_t o = (size_t)(a.rows ? a.rows[j] : j) * a.rstride + (size_t)kv * a.hstride + i;
    if (a.f20) {
        /* row a.kp0 + j of key head kv */
        const uint8_t *w = (key ? a.k20 : a.v20) + ((size_t)(a.kp0 + (a.rows ? a.rows[j] : j)) * a.kvh + kv) * a.kv_rb;
        f20_dec8(f20_load8(w, a.hd, i), out);
    } else if (a.tq) {
        tq6x8(key ? a.kt : a.vt, o, out, a.cb);
        float sc = (key ? a.ks : a.vs)[o / 32];
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            out[t] *= sc;
        }
    } else if (key ? a.kf8 : a.vf8) {
        const int8_t *q = key ? a.kq8 : a.vq8;
        float sc = (key ? a.ks : a.vs)[o / 32];
        uint2 u = *(const uint2 *)(q + o);
        uint32_t w[2] = {u.x, u.y};
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            out[t] = (float)(int8_t)((w[t / 4] >> (8 * (t % 4))) & 0xff) * sc;
        }
    } else if (a.i16) {
        const int16_t *q = key ? a.kq : a.vq;
        float sc = (key ? a.ks : a.vs)[o / 32];
        uint4 u = *(const uint4 *)(q + o);
        uint32_t w[4] = {u.x, u.y, u.z, u.w};
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            out[2 * t] = (float)(int16_t)(w[t] & 0xffff) * sc;
            out[2 * t + 1] = (float)(int16_t)(w[t] >> 16) * sc;
        }
        if (!key && a.vq == a.kq && a.vs != a.ks && ko_turned(i)) {
            /* keys only (ko_tab): a turned value from its key and the partner */
            size_t po = o - i + ko_partner(i);
            float y[8];
            ko_i16x8(*(const uint4 *)(a.kq + po), a.vs[po / 32], y);
            ko_rot8(out, y, a.kp0 + (a.rows ? a.rows[j] : j), i);
        }
    } else {
        const float *p = (key ? a.k : a.v) + o;
        float4 x = *(const float4 *)p, y = *(const float4 *)(p + 4);
        out[0] = x.x; out[1] = x.y; out[2] = x.z; out[3] = x.w;
        out[4] = y.x; out[5] = y.y; out[6] = y.z; out[7] = y.w;
    }
}

/* The block has 256 threads. head_dim must be 256 or 512. The query heads
 * of a key head come in hg groups of at most ATTN_REP (12 heads of Qwen3.8:
 * 2 groups of 6); block x takes group x % hg of key head x / hg. qb is the
 * first query head of the block. */
/* A verify group of GP_ATTN_F32H as decode steps (operand 13: 1; attn_steps_launch): block z of
 * the launch takes query z0 + z of the group, at position pos + z0 + z, with the arithmetic of
 * a step on it (one query, its own window), its scores after those of the queries before it
 * (qh (pos + t) each) and its parts at z in part. One launch for the queries in place of one
 * for each. */
__device__ __forceinline__ void attn_as_step(attn_d &a, const gp_rec *r, const int64_t *e, int q)
{
    int64_t p0 = a.p, t = DI(8);
    a.q += (size_t)q * a.qh * a.hd;
    a.out += (size_t)q * a.qh * a.hd;
    a.sc += (size_t)q * a.qh * (size_t)(p0 + t);
    a.p = p0 + q;
    int64_t lo = (DI(12) && a.window > 0) ? a.p - a.window + 1 : 0;
    if (lo < 0) {
        lo = 0;
    }
    a.kp0 = lo;
    a.n = (int)(a.p + 1 - lo);
    a.k = DP(const float, 1) + (size_t)lo * a.rstride;
    a.v = DP(const float, 2) + (size_t)lo * a.rstride;
}
__global__ void k_attn_part(const gp_rec *r, const int64_t *e, float *part, int hg, int z0 = -1);

__device__ __forceinline__ int ft_len(int nl, int nb);
__global__ void k_attn_join(const gp_rec *r, const int64_t *e, const float *part, int nb, int z0 = -1);

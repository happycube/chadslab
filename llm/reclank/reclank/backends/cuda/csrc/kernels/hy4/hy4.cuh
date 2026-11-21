/* The interface of hy4.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once
/* ---------- Hy4-flash (docs/HY4_PLAN.md, models/hy4/program.py) ----------
 *
 * The parts of Hy4's layers that no other family has: the hyper-connections
 * without Sinkhorn (a pre and a post gate a stream), the absorbed MLA with a
 * rope key beside the latent (keys of 512 + 64, values the 512 latent, a
 * learned sink a head, a window of 512 on 30 layers), the grouped Q8_0
 * products of each head's k_b and v_b, and Engram. The reference is
 * models/hy4/model.py (Hy4Model). */

/* GP_HY_HC_PRE: H [t, hc hid], fn [nmix, hc hid] (float32), scale [2], base
 * [nmix], norm [hid], x [t, hid], post [t, hc] (or null), t, hid, hc, nmix,
 * eps, hc_eps, hc_mag. Of each token (Hy4Model.hc_pre): the mixes fn . flat
 * of the normed streams (flat = H / rms(H)), pre_i = sigmoid(mix_i scale[0]
 * + base_i) + hc_eps, post_i = hc_mag sigmoid(mix_{hc + i} scale[1] +
 * base_{hc + i}) + hc_eps (nmix = 2 hc; the head: nmix = hc, no post), then
 * x = rmsnorm(sum_i pre_i H_i) norm. A block for each token. */
#define HY_MIX 8
/* A step or a small group (t <= HY_HCP_T): the sums over the hc hid values of a token (the mixes and
 * the sum of squares) in HY_HCP_B blocks (k_hy_hc_part: their partial sums in a scratch of the unit),
 * then k_hy_hc_pre with parts = HY_HCP_B adds them (one block a token read the 393 KB of fn alone: 53
 * us of a step's layer, 4.6 ms of 46). (The scratch is one: the programs run on one stream.) */
#define HY_HCP_B 48
#define HY_HCP_T 16
__global__ void __launch_bounds__(256) k_hy_hc_part(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(1024) k_hy_hc_pre(const gp_rec *r, const int64_t *e, int parts);
__global__ void __launch_bounds__(256) k_hy_hc_post(const gp_rec *r, const int64_t *e);

/* float16 of v, saturated (a cache row: no inf) */
__device__ __forceinline__ __half hy_h(float v)
{
    return __float2half_rn(fminf(fmaxf(v, -65504.f), 65504.f));
}
__global__ void __launch_bounds__(1024) k_hy_kv(const gp_rec *r, const int64_t *e);

/* The keys of query j of GP_HY_ATTN: lo .. p (p = pos + j; with a window win,
 * the keys of q - k < win). */
__device__ __forceinline__ int64_t hy_lo(int64_t p, int win)
{
    return win > 0 && p - win + 1 > 0 ? p - win + 1 : 0;
}

/* The query value c (of dl + rd) of head h of query j: the latent query
 * qa[:dl] (q_nope through the head's k_b), then the rope part of q turned at
 * its position, times scale. */
__device__ __forceinline__ float hy_qv(const gp_rec *r, const int64_t *e, int j, int h, int c, int64_t p)
{
    const int H = DI(8), nope = DI(12), dl = 512, rd = 64;
    const float scale = df(r, e, 10);
    if (c < dl) {
        return DP(const float, 0)[((size_t)j * H + h) * dl + c] * scale;
    }
    const int rc = c - dl, i = rc / 2;
    const float *q = DP(const float, 1) + ((size_t)j * H + h) * (nope + rd) + nope;
    const float2 cs = DP(const float2, 3)[p * (rd / 2) + i];
    const float a = q[2 * i], b = q[2 * i + 1];
    return (rc % 2 == 0 ? a * cs.x - b * cs.y : a * cs.y + b * cs.x) * scale;
}

/* GP_HY_ATTN: qa [t, H, 512], q [t, H, nope + 64] (q_b x), cache [*, 576]
 * (float16), cs [*, 32], sink [H], out [t, H, 512], pos, t, H, win (0: all
 * the keys before), scale, part (or null), nope. Each head of query j over
 * the keys lo .. p of the cache (the rows of the group too: GP_HY_KV wrote
 * them first): s = q . key (576 values), the softmax with the head's sink
 * (Hy4Model.attention), out = sum p latent (the first 512 of a key).
 *
 * k_hy_attn: HY_HB heads a block (each key read once for them), the keys in
 * chunks of HY_KC (a warp 4 keys), an online softmax. With part ([t, H, ns,
 * 514]: the max, the sum, the output not yet divided) the keys are split in
 * gridDim.z ranges and k_hy_attn_join adds them with the sink; without it one
 * range, divided here. */
/* the selected keys of query j (operand 13, a row of maxk: operand 15), or null (lo .. p) */
__device__ __forceinline__ const int *hy_sel(const gp_rec *r, const int64_t *e, int j)
{
    if (r->tag[13] == GP_T_NONE || DP(const int, 13) == NULL) {
        return NULL;
    }
    return DP(const int, 13) + (size_t)j * DI(15);
}
/* key ii of a query: the ii-th selected one, or lo + ii */
#define HY_KEY(sel, lo, ii) ((sel) != NULL ? (int64_t)(sel)[ii] : (lo) + (ii))
#define HY_HB 8
#define HY_KC 32
#define HY_NS 16
#define HY_DK 576
__global__ void __launch_bounds__(256) k_hy_attn(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(512) k_hy_attn_join(const gp_rec *r, const int64_t *e);

/* GP_HY_ATTN of a prompt group on the tensor cores (k_glm_attn_tc's form):
 * a block for 64 rows (head, query): 64 heads of one query, or 32 heads of
 * two queries; the query rows in float16 (times the scale), the keys in chunks
 * of HA_KC rows of the cache (576 values: S over all of them, P V over the
 * first 512), an online softmax a row with the mask of its query (lo .. p),
 * the sink at the end. P in float16, sums in float32. Ps lives in the rows of
 * Ss (each row read whole by its thread before it writes). */
#define HA_KC 16
#define HA_LD 584
#define HA_SMEM ((size_t)(64 + HA_KC) * HA_LD * 2 + 64 * (HA_KC + 1) * 4)
__global__ void __launch_bounds__(256, 1) k_hy_attn_tc(const gp_rec *r, const int64_t *e);

/* GP_Q8_GLINEAR: x, w (Q8_0: rows x cols, 34 bytes each 32), out [t, rows],
 * rows, cols, t, groups, xr, xg: the rows in groups of rows / groups, group g
 * on the cols values of x at j xr + g xg (token j). Each head's k_b (q_nope,
 * 192 of each 256 of q) and v_b (the 512 latent of each head's output).
 * k_q8g_gemv: t <= T, a warp a row; k_q8g_tile: 64 x 64 tiles of out. */
__device__ __forceinline__ float q8_w(const uint8_t *row, int k)
{
    const uint8_t *b = row + (size_t)(k / 32) * 34;
    return __half2float(__ushort_as_half(*(const uint16_t *)b)) * (float)(int8_t)b[2 + k % 32];
}
template <int T>
__global__ void __launch_bounds__(256) k_q8g_gemv(const gp_rec *r, const int64_t *e);
template <int T, int LPR>
__global__ void __launch_bounds__(256) k_q8g_gemv4(const gp_rec *r, const int64_t *e);

#define Q8G_BM 64
#define Q8G_BN 64
#define Q8G_BK 16
__global__ void __launch_bounds__(256) k_q8g_tile(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(256) k_hy_engram_rows(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(1024) k_hy_engram(const gp_rec *r, const int64_t *e);

#define HS_PB 64            /* the pools of a block of k_hy_idx_score */
#define HS_QMAX 4096        /* its query's values (heads x dims) at most */
__global__ void __launch_bounds__(512) k_hy_idx_put(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(512) k_hy_idx_pool(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(256) k_hy_idx_score(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(256) k_hy_expand(const gp_rec *r, const int64_t *e);


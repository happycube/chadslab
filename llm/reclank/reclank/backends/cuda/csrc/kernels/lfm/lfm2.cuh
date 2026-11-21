/* The interface of lfm2.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once

__global__ void k_short_conv(const gp_rec *r, const int64_t *e);

/* GP_SHORT_CONV of a group: block (channels, row j). Row j reads B x of rows
 * j - kernel + 1 .. j: from the input rows, or from the state for the rows
 * before the group (the order of the sum of k_short_conv, so the same
 * values). The state does not change here (k_short_conv_state then). */
__device__ __forceinline__ float sc_bx(const float *in, const float *state, int j, int c, int ch,
                                       int kernel)
{
    if (j >= 0) {
        const float *row = in + (size_t)j * 3 * ch;
        return row[c] * row[2 * ch + c];
    }
    return state[(size_t)(kernel - 1 + j) * ch + c];
}
__global__ void k_short_conv_rows(const gp_rec *r, const int64_t *e);
__global__ void k_short_conv_state(const gp_rec *r, const int64_t *e);
__global__ void k_router_sig(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(256) k_router_sig_b(const gp_rec *r, const int64_t *e);

/* k_router_sig_b's choices by a bitonic sort (E <= 1024; N the power of two from E up, N / 2 threads a
 * block): the experts by score down, the index up on a tie (k_router_sig_b's order of choice: a total
 * order), so the first k are its slots in its order; then the sum in the order of the slots: the same
 * choices, sum and weights (k_router_sig_b's 22 rounds took 24 us a token on a 3090, a rank of each
 * expert 20). Operands past k_router_sig_b's (or none): 9 counts (each choice of the first nreal rows
 * adds 1: GP_COUNT's), 10 slots, 11 cold, 12 count (GP_NM_SPLIT's: a pair's expert when its slot is
 * -1, else -1; their count; the grid one block for all the rows), 13 nreal. */
/* The router's top k <= 16 of N = 2 blockDim.x scores (c, id in shared memory) by warps, into id[0 .. k):
 * the order of the bitonic sort below (score down, the index up on a tie: a total order), so the same
 * choices in the same order. Each warp sorts its two runs of 32 in registers (shuffles) and keeps the
 * best 16 of the 64; then pairs of lists in log2(warps) rounds. A token of Hy4-flash (512 experts, 16):
 * the bitonic sort's 45 rounds of __syncthreads took 14 us of the 3090's serial path. */
__device__ __forceinline__ bool rt_better(float ca, int ia, float cb, int ib)
{
    return ca > cb || (ca == cb && ia < ib);
}

__device__ __forceinline__ void rt_sort32(float &c, int &i)
{
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const float pc = __shfl_xor_sync(RC_FULL_MASK, c, j);
            const int pi = __shfl_xor_sync(RC_FULL_MASK, i, j);
            const bool pb = rt_better(pc, pi, c, i);
            if (((lane & j) == 0) == ((lane & k) == 0) ? pb : !pb) {
                c = pc;
                i = pi;
            }
        }
    }
}

__device__ void rt_topk_warps(const float *c, int *id, int k)
#if defined(__CUDA_ARCH__)
{
    __shared__ float cc[2][256];
    __shared__ int ci[2][256];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, W = blockDim.x >> 5;
    float a = c[w * 64 + lane], b = c[w * 64 + 32 + lane];
    int ia = id[w * 64 + lane], ib = id[w * 64 + 32 + lane];
    rt_sort32(a, ia);
    rt_sort32(b, ib);
    const float bb = __shfl_sync(RC_FULL_MASK, b, (lane - 16) & 31);
    const int ibb = __shfl_sync(RC_FULL_MASK, ib, (lane - 16) & 31);
    if (lane >= 16) {
        a = bb;
        ia = ibb;
    }
    rt_sort32(a, ia);
    int buf = 0;
    if (lane < 16) {
        cc[0][w * 16 + lane] = a;
        ci[0][w * 16 + lane] = ia;
    }
    for (int n = W; n > 1; n >>= 1) {
        __syncthreads();
        if (w < n / 2) {
            const int q = (2 * w + (lane >= 16)) * 16 + (lane & 15);
            float x = cc[buf][q];
            int ix = ci[buf][q];
            rt_sort32(x, ix);
            if (lane < 16) {
                cc[buf ^ 1][w * 16 + lane] = x;
                ci[buf ^ 1][w * 16 + lane] = ix;
            }
        }
        buf ^= 1;
    }
    __syncthreads();
    if ((int)threadIdx.x < k) {
        id[threadIdx.x] = ci[buf][threadIdx.x];
    }
}
#else
;
#endif

__device__ void router_sig_r_body(const gp_rec *r, const int64_t *e)
#if defined(__CUDA_ARCH__)
{
    __shared__ float s[1024], c[1024];
    __shared__ int id[1024], ncold;
    const int t = DI(1), E = DI(2), k = DI(3), tid = threadIdx.x, N = 2 * blockDim.x;
    const float *bias = r->tag[6] == GP_T_NONE ? NULL : DP(const float, 6);
    int *counts = r->tag[9] == GP_T_NONE ? NULL : DP(int, 9);
    const int *slots = r->tag[10] == GP_T_NONE ? NULL : DP(const int, 10);
    int nreal = r->tag[13] == GP_T_NONE ? t : DI(13);
    nreal = nreal > 0 && nreal < t ? nreal : t;
    const float sc = df(r, e, 7), eps = r->tag[8] == GP_T_NONE ? 1e-6f : df(r, e, 8);
    if (tid == 0) {
        ncold = 0;
    }
    const int j0 = slots != NULL ? 0 : blockIdx.x, j1 = slots != NULL ? t : blockIdx.x + 1;
    for (int j = j0; j < j1; ++j) {
        const float *l = DP(const float, 0) + (size_t)j * E;
        __syncthreads();
        for (int x = tid; x < N; x += blockDim.x) {
            if (x < E) {
                s[x] = 1.f / (1.f + expf(-l[x]));
                c[x] = s[x] + (bias != NULL ? bias[x] : 0.f);
            } else {
                c[x] = -INFINITY;
            }
            id[x] = x;
        }
        __syncthreads();
        /* (k <= 16: rt_topk_warps, the same choices; blockDim.x <= 512) */
        if (k <= 16 && N >= 64 && blockDim.x <= 512) {
            rt_topk_warps(c, id, k);
        } else
        for (int kk = 2; kk <= N; kk <<= 1) {
            for (int jj = kk >> 1; jj > 0; jj >>= 1) {
                const int i = (tid / jj) * 2 * jj + tid % jj, ix = i + jj;
                const float ca = c[i], cb = c[ix];
                const int ia = id[i], ib = id[ix];
                const bool bfirst = cb > ca || (cb == ca && ib < ia);
                if (bfirst == ((i & kk) == 0)) {
                    c[i] = cb;
                    c[ix] = ca;
                    id[i] = ib;
                    id[ix] = ia;
                }
                __syncthreads();
            }
        }
        float *val = DP(float, 4) + (size_t)j * k;
        int *idx = DP(int, 5) + (size_t)j * k;
        if (tid == 0) {
            float sum = 0.f;
            for (int q = 0; q < k; ++q) {
                sum += s[id[q]];
                idx[q] = id[q];
                val[q] = s[id[q]];
            }
            for (int q = 0; q < k; ++q) {
                val[q] = val[q] / (sum + eps) * sc;
            }
        }
        if (tid < k) {
            const int x = id[tid];
            if (counts != NULL && j < nreal) {
                atomicAdd(&counts[x], 1);
            }
            if (slots != NULL) {
                const int cx = j < nreal && slots[x] < 0 ? x : -1;
                DP(int, 11)[(size_t)j * k + tid] = cx;
                if (cx >= 0) {
                    atomicAdd(&ncold, 1);
                }
            }
        }
    }
    if (slots != NULL) {
        __syncthreads();
        if (tid == 0) {
            *DP(int, 12) = ncold;
        }
    }
}
#else
;
#endif
__global__ void __launch_bounds__(512) k_router_sig_r(const gp_rec *r, const int64_t *e);
int router_rank_on(void);

/* k_attn64: GP_ATTN_QC (int16, MODE 0) or GP_ATTN_Q8 (int8, MODE 1) with
 * head_dim 64: q, kq, ks, vq, vs, scores, out, q_heads, kv_heads, 64, n; or
 * GP_ATTN_F32H of one token (MODE 2, the float32 rows of the first full
 * layer of the Qwen cache): q, K, V, scores, out, q_heads, kv_heads, 64, 1,
 * pos, head_stride (n = pos + 1; key p of head kv at kv hs + p kv_rs).
 * Block (kv, c)
 * takes the keys c len .. (c + 1) len - 1 of key head kv (len: n over
 * A64_NB blocks) for its rep <= 8 query heads; warp w takes every fourth of
 * them. Lane l holds values 2 l and 2 l + 1 of each query and of its output;
 * the score of a key is a warp sum; each warp keeps the online softmax (m,
 * l, the output) of each query head, and the block adds those of its warps
 * into part ((head, c): m, l, 64 values). k_attn64_join adds the parts of a
 * head. The sizes are literals of the graph: the count of the blocks is
 * fixed, the keys of each come from n at run time. */
#define A64_NB 64
#define A64_REP 8
template <int MODE>
__global__ void __launch_bounds__(128) k_attn64(const gp_rec *r, const int64_t *e, float *part);
__global__ void k_attn64_join(const gp_rec *r, const int64_t *e, const float *part, int oo);

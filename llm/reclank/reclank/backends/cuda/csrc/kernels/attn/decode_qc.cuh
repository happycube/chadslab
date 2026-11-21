/* The interface of decode_qc.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once
/* ---------- the decode attention of one query over the quantized cache, in
 * one pass (flash decoding) ----------
 * The keys of each key head are cut into parts (FD_PARTS for each head, of
 * fd_len keys); each part keeps its softmax running (the maximum m and the
 * sum l of each head) and writes its sums of the values, m and l; a join
 * kernel adds the parts. The keys and the values stream without the phases
 * of k_attn_part, and no scores go to memory. The kernels: k_attn_fdq
 * (Qwen3.5 / 3.6: head_dim 256, 8 query heads a key head), k_attn_fds and
 * k_attn_fdg (the sliding and the global layers of the Gemma 4 26B), and
 * k_attn_fdt (the int8 forms of the 26B). */
#define FD_KEYS 4
#define FD_BLOCKS 32                       /* blocks for each key head (32 was best of 32 to 256) */
#define FD_PARTS (FD_BLOCKS * 4)           /* 4 warps for each block */

__device__ __forceinline__ int fd_len(int n)
{
    int len = (n + FD_PARTS - 1) / FD_PARTS;
    len = len < 16 ? 16 : len;
    return (len + FD_KEYS - 1) / FD_KEYS * FD_KEYS;
}

/* a if mask, else b: by bits, since nvcc makes up ? v[i] : v[j] into
 * v[up ? i : j] (an index it does not know: v in local memory) */
__device__ __forceinline__ float fd_sel(unsigned mask, float a, float b)
{
    return __uint_as_float((__float_as_uint(a) & mask) | (__float_as_uint(b) & ~mask));
}

/* the reduce-scatter of 32 sums over the warp: lane x gets the sum of
 * value x. A step of it for NV values: lane bit NV / 2 picks the half. The
 * steps are templates: in a loop nvcc kept a counter and v in local memory. */
template <int NV>
__device__ __forceinline__ void fd_scatter_step(float *v, int lane)
{
    unsigned up = (lane & (NV / 2)) ? ~0u : 0u;
    #pragma unroll
    for (int x = 0; x < NV / 2; ++x) {
        float keep = fd_sel(up, v[x + NV / 2], v[x]);
        float send = fd_sel(up, v[x], v[x + NV / 2]);
        v[x] = keep + __shfl_xor_sync(RC_FULL_MASK, send, NV / 2);
    }
}

__device__ __forceinline__ void fd_scatter32(float *v, int lane)
{
    fd_scatter_step<32>(v, lane);
    fd_scatter_step<16>(v, lane);
    fd_scatter_step<8>(v, lane);
    fd_scatter_step<4>(v, lane);
    fd_scatter_step<2>(v, lane);
}

__device__ __forceinline__ void fd_i8x8(uint2 u, float *out)
{
    uint32_t w[2] = {u.x, u.y};
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        out[t] = rc_kv8_val((w[t / 4] >> (8 * (t % 4))) & 0xff);
    }
}

__device__ __forceinline__ void fd_i16x8(uint4 u, float *out)
{
    uint32_t w[4] = {u.x, u.y, u.z, u.w};
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        out[2 * t] = (float)(int16_t)(w[t] & 0xffff);
        out[2 * t + 1] = (float)(int16_t)(w[t] >> 16);
    }
}
template <int HD, int G, bool KQ8 = false, bool VQ8 = false, int GH = G>
__global__ void __launch_bounds__(128) k_attn_fdt(const gp_rec *r, const int64_t *e, float *part);
template <int HD, int G, int GH = G>
__global__ void k_attn_fdt_join(const gp_rec *r, const int64_t *e, const float *part);
template <bool KQ8, bool VQ8, int G = 8>
__global__ void __launch_bounds__(256, 2) k_attn_fdq(const gp_rec *r, const int64_t *e, float *part);
__global__ void __launch_bounds__(128) k_attn_fds(const gp_rec *r, const int64_t *e, float *part);

/* k_attn_fdt for a global layer of the 26B (head_dim 512, 8 query heads for
 * each key head, int16 keys): block (key head, part) of 8 warps takes the
 * keys of its part in tiles of 16, which the 256 threads copy to shared
 * memory (with keys only, ko_tab with 64 pairs, the turned values too, as
 * floats). Warp w has half w & 1 of the values (lane l: 8 l to 8 l + 7 of
 * it), heads 4 ((w >> 1) & 1) to that + 3 (q of these in registers: 32), and
 * keys 8 (w >> 2) to that + 7 of the tile: each int16 it reads from shared
 * memory goes into 4 heads. The scores (32 sums, a reduce-scatter; the two
 * halves added in shared memory), then warp 0 keeps the running softmax of
 * the 8 heads, then each warp adds its values; the warps of the two sets of
 * keys join at the end. Values of their own (not keys only) come from global
 * memory. On the GTX 1070 at 8192 tokens: 0.33 ms a layer; k_attn_fdt took
 * 2 ms (255 registers and v in local memory, see fd_scatter32), and a warp
 * for each head that read the whole tile 0.65 ms (the reads of shared
 * memory). */
#define FDG_T 16
__global__ void __launch_bounds__(256, 2) k_attn_fdg(const gp_rec *r, const int64_t *e, float *part);

/* GP_ATTN_QSA of a large group (t > 1): the operands of the CPU record
 *
 *     q, kq, ks, vq, vs, scores, out, q_heads, kv_heads, head_dim (256), t,
 *     pos, sel, cnt, maxsel
 *
 * Block (j, x): query j, key head x / hg, and query heads (x % hg) * R to
 * + R - 1 of that key head (R = q_heads / kv_heads / hg, at most 8). The 4
 * warps take every 4th key of the query (the rows of sel, or all the
 * positions to pos + j) with a softmax that runs: lane l keeps values 8 l
 * to 8 l + 7 of each head. Then the warps join in shared memory. */
#define AQ_W 4
template <int R>
__global__ void __launch_bounds__(128) k_attn_qsa_mt(const gp_rec *r, const int64_t *e, int hg);

/* The interface of group_f32t.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once
/* ---------- the attention of a large group in float32 tiles (Pascal) ----------
 * k_flash_f32t: GP_ATTN_QC_MT, GP_ATTN_Q8_MT, GP_ATTN_V8_MT, and GP_ATTN_TQ_MT
 * (the int16, int8, int16-key int8-value, or TQ6 cache; the record of
 * k_flash_qc_mt; TQ6: the queries and the output in the rotated form of
 * tq6.py, GP_TQ_ROT before and after), and
 * GP_ATTN_F32H of a group (F32H: the float32 cache of the E4B) for a GPU
 * without the tensor cores. FlashAttention-2 in float32 with register tiles:
 * Pascal runs float16 at 1/64 of float32, and the probabilities of the
 * softmax keep their float32 bits.
 *
 * Block (h, tile): query head h and BQ queries (64 for head_dim 256, 32 for
 * 512), 256 threads; tx = thread % 16, ty = thread / 16. The tiles of the
 * last queries (the most keys) start first. For each tile of BK = 64 keys:
 *
 * 1. S = Q K^T: thread (tx, ty) holds QPT queries (ty QPT + u) by 4 keys
 *    (4 tx + v). The block reads 64 dims of the queries and of the keys
 *    (decoded from the cache) at a time to shared memory, both transposed
 *    (dim-major), so a thread reads its queries and its keys of a dim with
 *    one vector load each.
 * 2. The masks and the online softmax of each query: its 64 scores are in
 *    the 16 threads of a half warp (shuffles).
 * 3. O += P V: P to shared memory (key-major, in the place of the queries);
 *    thread (tx, ty) holds QPT queries by head_dim / 16 dims (64 c + 4 tx +
 *    w), 64 floats; the block reads 64 dims of the values at a time.
 *
 * 35 KB of shared memory. The queries come scaled (the record's form). */
#define F32T_BK 64
#define F32T_DC 64                 /* the dims of a step of S, and of P V */

template <int N>
__device__ __forceinline__ void f32t_ld(const float *p, float *v)
{
    if (N == 4) {
        float4 a = *(const float4 *)p;
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    } else {
        float2 a = *(const float2 *)p;
        v[0] = a.x; v[1] = a.y;
    }
}

/* Value w of the TQ6 group at b (tq6x8, one value): the low 4 bits of its
 * index in byte w % 16 (the high half for w >= 16), the high 2 bits in byte
 * 16 + w % 8. */
__device__ __forceinline__ float tq6_one(const uint8_t *b, int w, const float *cb)
{
    int lo = (b[w & 15] >> (w >= 16 ? 4 : 0)) & 15;
    int hi = (b[16 + (w & 7)] >> (2 * (w / 8))) & 3;
    return cb[lo | (hi << 4)];
}
template <int HD, bool KQ8, bool VQ8, bool F32H = false, bool TQ = false>
__global__ void __launch_bounds__(256) k_flash_f32t(const gp_rec *r, const int64_t *e);

/* k_flash_f32w: k_flash_f32t for head_dim 512 (the global layers of the 26B)
 * with more uses of each load of shared memory. k_flash_f32t loads 6 floats
 * for 8 products in S and in P V (2 queries by 4 keys or dims a thread), so
 * shared memory, not the arithmetic, set its rate (0.59 TFLOPS on the GTX
 * 1070 at 8192 tokens). Here, with W_BQ = 32 queries of head h a block:
 *
 * 1. S for W_BK = 128 keys: warp w holds queries 4w..4w+3, lane l keys
 *    4l..4l+3 (16 products for 8 floats); 32 dims of the queries and keys a
 *    step, transposed in shared memory. The softmax of a query is in its warp.
 * 2. P to shared memory [key][query], and the factor of each query's online
 *    softmax (rs: the rows of P V are not those of S).
 * 3. O += P V: thread (tr, td) = (tid / 64, tid % 64) holds queries
 *    8tr..8tr+7 by dims 8td..8td+7 (64 products for 16 floats); the values
 *    come W_VK = 8 keys of all 512 dims at a time.
 *
 * The rows of the softmax start again each 128 keys (64 in k_flash_f32t): the
 * same values but not the same bits. 40 KB of shared memory. */
#define W_BQ 32
#define W_BK 128
#define W_DC 32
#define W_VK 8
template <bool KQ8, bool VQ8>
__global__ void __launch_bounds__(256) k_flash_f32w(const gp_rec *r, const int64_t *e);
int f32w_on(void);
int f32t_on(void);

/* The interface of group_f32.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once
/* ---------- the attention of a large group over a float32 cache ----------
 * k_flash_f32h: FlashAttention-2 for the record GP_ATTN_F32H (the cache of
 * the E4B model). It gives the result of k_flash_tc<1>, but it is faster:
 *
 * 1. Block (kv, tile, z) takes key and value head kv, the 16 queries of the
 *    tile, and HB query heads of that key head. The query heads share the
 *    keys and the values in shared memory, so the block reads them one time
 *    for HB heads.
 * 2. The keys and the values come to shared memory as float32 with
 *    cp.async. With ST 2, the copy of the next step of FK3 keys runs during
 *    the compute of this step.
 * 3. The fragments become float16 in registers. The rows of K have HD + 8
 *    values and the rows of V have HD + 4, so the reads of a warp do not
 *    hit the same bank.
 * 4. For HD 256, the fragments of the queries stay in registers. For HD 512
 *    they are in shared memory as float16.
 *
 * Warp w takes query head w / NS and the 256 output values (w % NS) * 256.
 * NS is HD / 256. */
#define FK3 16

__device__ __forceinline__ void cp_async16_z(void *smem, const void *gmem, int bytes)
{
#if RC_SM80
    unsigned sa = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(sa), "l"(gmem), "r"(bytes));
#else
    if (bytes == 16) {
        *(int4 *)smem = *(const int4 *)gmem;
    } else {
        memset(smem, 0, 16);
        memcpy(smem, gmem, bytes);
    }
#endif
}

__device__ __forceinline__ uint32_t pack_h2(float a, float b)
{
    __half2 h = __floats2half2_rn(a, b);
    return *(uint32_t *)&h;
}

/* GP_ATTN_QSA of a large group on the tensor cores (int8 or TQ6 keys and
 * values). k_attn_qsa_mt runs the dot of each query head with each key in
 * float32 (1.3 s of a bf16 prompt of 8192 tokens), and each block decodes
 * the keys of its query again (two blocks for each key head). But the query
 * heads of a key head read the same keys: they are the 16 rows (12 used) of
 * an mma.m16n8k16 tile. Block (j, kv): query j, all its heads of key head kv;
 * 4 warps, each with its own keys (16 at a time from the rows of sel, or all
 * positions to pos + j), decoded to float16 times their scale in the shared
 * memory of the warp: S = Q K^T (Q2: q as two float16 planes, hi + lo, so q
 * keeps about 22 bits), a softmax that runs, then O += P V (P float16, V by
 * ldmatrix.trans). The warps join at the end in shared memory. */
#define QT_LD 264                    /* the row stride (halves) of the tiles */
#define QT_SMEM ((size_t)(2 * 16 + 4 * 16) * QT_LD * 2)
template <int Q2>
__global__ void __launch_bounds__(128) k_attn_qsa_tc(const gp_rec *r, const int64_t *e);

/* The decode attention of a global layer of the Gemma 4 26B (head_dim 512, 8
 * query heads for each key head: GP_ATTN_QC, GP_ATTN_Q8, GP_ATTN_V8) on the
 * tensor cores, for T = 1 to FT_TMAX queries in one record (operand 11 t:
 * an MTP verify group; query j sees n + j keys), in chunks (k_attn_join
 * with nb adds them). k_attn_fdt took 1.76 ms a layer at 100K
 * positions (about 250 GB/s of the int16 rows, 47% of a step), and a
 * verify group of 3 ran it for each query. RTX 3090, 100K rows
 * (scripts/bench_attn_fdtc.cu): one query 0.68 ms (int16; int8 0.48,
 * k16v8 0.62), a group of 3 0.82 ms (0.65, 0.72). The 26B at 100K: plain
 * decode 56 -> 87 tok/s, MTP (2 drafts) 121 tok/s, the same tokens. T 4
 * fills the two m16 tiles of T 3 (98 KB of shared memory); a larger group
 * takes records of at most FT_TMAX queries (gpu.py attn_rows_small).
 *
 * Block (kv, c), 8 warps: chunk c of the keys of key head kv (ft_len), 32
 * keys at a time (FT_TK: the tiles of the 56 blocks of the RTX 3060, 1.8
 * MB, stay in its L2 of 3 MB until O reads them again; tiles of 64, 3.5 MB,
 * read most rows from memory twice); the rows of the 8 T heads of the
 * queries (query j: rows 8 j to 8 j + 7) are the rows of the m16 tiles. The
 * rows of the cache go from memory to the registers of the fragments, with
 * the values in a free order (each load whole sectors):
 *   S = Q K^T: warp w the keys 8 (w & 3) .. + 7 (n8) over half of the 512
 *   values: 8 blocks of 32 (bt = w >> 2: blocks bt and bt + 8, then 2 .. 7
 *   or 10 .. 15); lane (g, cc) reads values 32 b + 8 cc .. + 7 of key g, the
 *   k16 of two steps (q as two float16 planes in shared memory, in the same
 *   order); the scores of the two halves to shared memory; each warp the
 *   softmax that runs, the same in all (rows 8 j + g, the sum of the halves);
 *   O^T += V^T P^T: warp w the values 64 w .. 64 w + 63; lane (g, cc) reads
 *   keys 2 cc, 2 cc + 1, 2 cc + 8, 2 cc + 9 of each k16 at values 64 w +
 *   8 g .. + 7 (8 lanes: 128 bytes of a row): value 64 w + 8 g + 2 t is row
 *   g of tile t, + 1 row g + 8; P^T the scores of the lane (n8: the 8 heads
 *   of query j); 4 tiles of 16 values for each query (16 T floats a lane).
 * A cache of keys only (ko_tab of at most 64 pairs): the turned values (0 ..
 * 63 and 256 .. 319: warps 0 and 4 in O) turn back in S, where a lane has
 * both of a pair (blocks bt and bt + 8: each warp one block of pairs), to
 * shared memory (rot), and warps 0 and 4 read them there. When they turned
 * in O (16 keys a lane, a partner row read after each key, two tables for
 * each value) the other 6 warps waited for those two at the barrier: on
 * the RTX 3060 (100 W) at 128K positions 2.31 ms, now 1.53 ms.
 * The chunks of query j depend on n + j in steps of 4096 keys only (a
 * group across a step: a second pass for the queries past it), and a tile
 * past the keys of a query changes nothing in it (all its scores -inf), so
 * a query of a group gets the numbers of a step (T 1) at its position: MTP
 * verifies with the numbers of the decode. The part of each head as
 * k_attn_part writes it (the sum of exp(score - m) v, m, l), head j * qh +
 * h, chunk stride gridDim.y. */
#define FT_TMAX 4
#define FT_KEYS 64
#define FT_TK 32
#define FT_SLD (FT_TK + 4)
/* q: 2 planes of rows of FT_QLD chunks of 16 bytes (T 1: 1088 bytes, the 8
 * rows of a load in different banks; else chunk x of a row at x ^ 4 (row &
 * 1), which takes registers for the addresses but fits T 4 in 99 KB), the
 * scores (2 tiles of 2 halves), rot (2 tiles; R: int16 keys and values) */
#define FT_QLD(T) ((T) == 1 ? 64 + 4 : 64)
#define FT_SMEM(T, R) ((size_t)(T) * 8 * FT_QLD(T) * 16 * 2 + (size_t)4 * (T) * 8 * FT_SLD * 4 + \
                       ((R) ? (size_t)2 * FT_TK * 256 : 0))

/* The keys of a chunk of nb chunks for nl keys (those of the last query):
 * from nl rounded up to 4096 keys, a multiple of FT_KEYS. */
__device__ __forceinline__ int ft_len(int nl, int nb)
{
    int nr = (nl + 4095) & ~4095;
    int len = (nr + nb - 1) / nb;
    return max(FT_KEYS, (len + FT_KEYS - 1) / FT_KEYS * FT_KEYS);
}

/* 8 values of the cache (B 16: int16, 8: int8) at o, raw */
template <int B>
__device__ __forceinline__ uint4 ft_ld(const void *p, size_t o)
{
    if (B == 16) {
        return *(const uint4 *)((const int16_t *)p + o);
    }
    uint2 u = *(const uint2 *)((const int8_t *)p + o);
    return make_uint4(u.x, u.y, 0u, 0u);
}

/* the 8 values of ft_ld times sc as 4 float16 pairs */
template <int B>
__device__ __forceinline__ void ft_h8(uint4 u, float sc, uint32_t *h)
{
    if (B == 16) {
        uint32_t w[4] = {u.x, u.y, u.z, u.w};
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            h[t] = pack_h2((float)(int16_t)(w[t] & 0xffff) * sc, (float)(int16_t)(w[t] >> 16) * sc);
        }
    } else {
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            uint32_t w = (t < 2 ? u.x : u.y) >> (16 * (t % 2));
            h[t] = pack_h2(rc_kv8_val(w & 0xff) * sc, rc_kv8_val((w >> 8) & 0xff) * sc);
        }
    }
}
template <int T, int KB, int VB>
__global__ void __launch_bounds__(256, T == 1 ? 2 : 1) k_attn_fdtc(const gp_rec *r, const int64_t *e, float *part);

/* The decode attention of a sliding layer of the Gemma 4 26B (head_dim 256,
 * 2 query heads for each key head, a window of W keys) on the tensor cores,
 * for T = 1 to FT_TMAX queries in one record: operands 10 n (the rows to
 * query 0, from row 0 of the buffer), 11 t, 12 W, 13 base (the position of
 * row 0); query j sees rows max(0, n + j - W) to n + j - 1. k_attn_fdt took 26 us a layer (a step at
 * any length: the window), and a verify group of 3 ran it for each query
 * (25 layers: 2 ms of a cycle).
 *
 * Block (kv, c), 4 warps: chunk c of FS_L rows from the chunk of the first
 * row of query 0, 32 rows at a time; the 2 T heads of the queries (query
 * j, head h: row 2 j + h) are the rows of one m16 tile and the columns of
 * one n8 tile (T 4: all 8 columns). The method of k_attn_fdtc: warp w the scores of rows 8 w ..
 * 8 w + 7 (lane (g, cc): values 32 b + 8 cc .. + 7 of row g), joined in
 * shared memory, each warp the softmax that runs, then O^T of values 64 w
 * .. 64 w + 63. The chunks and the tiles sit at multiples of FS_L and 32
 * positions (not rows: the buffer drops its old rows at other steps in a
 * decode and in MTP), a query masks the rows out of its window, a tile with
 * none of its rows changes nothing in it, and the join of query j reads its
 * own chunks only: each query gets the bits of a step (T 1) at its
 * position, MTP verifies with the numbers of the decode. Rows out of the
 * window of query 0 to the last are read as its first or last row (their
 * values finite; weight 0). */
#define FS_L 64
#define FS_SLD 36
#define FS_MAXC 64
template <int T, int KB, int VB>
__global__ void __launch_bounds__(128) k_attn_fdts(const gp_rec *r, const int64_t *e, float *part);
__global__ void k_attn_fdts_join(const gp_rec *r, const int64_t *e, const float *part, int ncs);
int fdtc_on(void);
int fdtc_chunks(int kvh);

template <int T>
static void fdts_run(int op, dim3 grid, const gp_rec *dr, const int64_t *denv, float *part)
{
    if (op == GP_ATTN_QC) {
        k_attn_fdts<T, 16, 16><<<grid, 128, 0, gg_stream>>>(dr, denv, part);
    } else if (op == GP_ATTN_Q8) {
        k_attn_fdts<T, 8, 8><<<grid, 128, 0, gg_stream>>>(dr, denv, part);
    } else {
        k_attn_fdts<T, 16, 8><<<grid, 128, 0, gg_stream>>>(dr, denv, part);
    }
}

template <int T>
static void fdtc_run(int op, dim3 grid, const gp_rec *dr, const int64_t *denv, float *part)
{
    static int attr = 0;
    if (attr != gg_epoch) {
        cudaFuncSetAttribute(k_attn_fdtc<T, 16, 16>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)FT_SMEM(T, 1));
        cudaFuncSetAttribute(k_attn_fdtc<T, 8, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)FT_SMEM(T, 0));
        cudaFuncSetAttribute(k_attn_fdtc<T, 16, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)FT_SMEM(T, 0));
        attr = gg_epoch;
    }
    if (op == GP_ATTN_QC) {
        k_attn_fdtc<T, 16, 16><<<grid, 256, FT_SMEM(T, 1), gg_stream>>>(dr, denv, part);
    } else if (op == GP_ATTN_Q8) {
        k_attn_fdtc<T, 8, 8><<<grid, 256, FT_SMEM(T, 0), gg_stream>>>(dr, denv, part);
    } else {
        k_attn_fdtc<T, 16, 8><<<grid, 256, FT_SMEM(T, 0), gg_stream>>>(dr, denv, part);
    }
}
template <int Q2>
__global__ void __launch_bounds__(128) k_attn_part_tc(const gp_rec *r, const int64_t *e, float *part);

/* GP_ATTN_QSA of a large group whose queries all see every position before
 * them (maxsel 0: cnt is -1 for each query; the dense attention of the MTP
 * layer) on the tensor cores. k_attn_qsa_tc decodes all the keys and values
 * again for each query: at 200K positions a group of 256 rows of the MTP
 * layer read 51 GB, 375 ms. Here block (j4, kv) takes the QD_W queries
 * QD_W j4 .. QD_W j4 + QD_W - 1, one for each warp (its query heads of key
 * head kv are the rows of its m16 tile, as in k_attn_qsa_tc), and the warps
 * share each tile of 16 keys and values: the threads of the block decode it
 * one time to shared memory for the QD_W queries. The math of each query is
 * that of k_attn_qsa_tc (q as two float16 planes with Q2, the softmax that
 * runs, P float16, V by ldmatrix.trans); one warp holds a query, so there is
 * no join. */
#define QD_W 4
#define QD_SMEM ((size_t)(QD_W * 2 * 16 + 2 * 16) * QT_LD * 2)
template <int Q2>
__global__ void __launch_bounds__(32 * QD_W) k_attn_dense_tc(const gp_rec *r, const int64_t *e);
int qsa_tc_on(void);
int part_tc_on(void);
int dense_tc_on(void);


template <int HD>
struct flash3_dims {
    static constexpr int NS = HD / 256;
    static constexpr int KLD = HD + 8;
    static constexpr int VLD = HD + 4;
    static constexpr int QLD = HD + 8;
};
template <int HD, int HB, int ST>
__global__ void __launch_bounds__(32 * HB * (HD / 256))
k_flash_f32h(const gp_rec *r, const int64_t *e);

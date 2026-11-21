/* The interface of group_qc.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once
/* ---------- the attention of a large group over the int16 cache ----------
 * k_flash_qc_tc: k_flash_f32h for the record GP_ATTN_QC_MT (the int16 cache
 * of the 26B: rows of (kv heads, head_dim) int16 values and a float scale
 * for each 32 values, from row base). The differences:
 *
 * 1. cp.async copies the int16 rows (half the bytes of float32) and their
 *    scales. A row has HD + 8 values in shared memory, so the reads of the
 *    fragments of K and of V do not hit the same bank.
 * 2. A fragment of K is 16 values of a row: they have one scale. A value of
 *    V gets the scale of its row and of its block of 32.
 *
 * The queries, the keys, the values, and the weights p become float16, and
 * the sums are float32, as in k_flash_tc. The queries and the keys of the
 * 26B have a norm, so float16 has no overflow here. */
template <int HD>
struct flash_qc_dims {
    static constexpr int NS = HD / 256;
    static constexpr int LD = HD + 8;          /* int16 values of a row of K or V */
    static constexpr int NB = HD / 32;         /* scales of a row */
    static constexpr int QLD = HD + 8;
    static constexpr size_t smem(int hb, int st)
    {
        return (size_t)st * FK3 * (2 * LD * sizeof(int16_t) + 2 * NB * sizeof(float)) +
               (NS == 1 ? 0 : (size_t)hb * 16 * QLD * sizeof(__half));
    }
};
template <int HD, int HB, int ST>
__global__ void __launch_bounds__(32 * HB * (HD / 256))
k_flash_qc_tc(const gp_rec *r, const int64_t *e);

/* k_flash_qc_h: k_flash_qc_tc for the attention of a prompt pass, with
 * the work of a block shared by more warps. A block takes HB query heads of
 * one key head and NQT tiles of 16 queries; a query head of HD values has NS
 * = HD / 256 warps for each tile, and warp dsl keeps the output values dsl
 * * 256 to + 255. The differences from k_flash_qc_tc:
 *
 * 1. The threads of the block convert the int16 keys and values of a step
 *    to float16 once (the keys by rows, the values by columns), and the
 *    warps read the fragments as two float16 values. In k_flash_qc_tc each
 *    warp converts each value that it reads. The copy of the next keys
 *    (cp.async) runs while the warps compute.
 * 2. With HD 512, each warp computes the scores over its 256 values only.
 *    The two warps then add the two parts in shared memory, the part of
 *    warp 0 first, so both have the same scores. k_flash_qc_tc computes
 *    the scores of all 512 values in both.
 * 3. Thus a warp keeps its 256 values of the queries in registers, and the
 *    queries need no shared memory.
 *
 * The float16 values are those of k_flash_qc_tc. With HD 512, the order of
 * the sums of the scores differs. The keys of a step are those of the
 * NQT tiles of the block; a tile masks the keys after its queries. */
template <int HD, int HB, int NQT, int FKS, bool KQ8 = false, bool VQ8 = false, bool TQ = false>
struct flash_h_dims {
    static constexpr int NS = HD / 256, WARPS = HB * NQT * NS;
    static constexpr int LD = HD + 8, NB = HD / 32, VLD = FKS + 8;
    /* the bytes of a row of the cache: int16, int8 (KQ8, VQ8), or TQ6 (3
     * bytes for 4 values) */
    static constexpr int RBK = TQ ? HD * 3 / 4 : (KQ8 ? HD : 2 * HD);
    static constexpr int RBV = TQ ? HD * 3 / 4 : (VQ8 ? HD : 2 * HD);
    /* the bytes of a staged row of keys or values */
    static constexpr int LDBK = TQ ? RBK + 16 : (KQ8 ? HD + 16 : 2 * (HD + 8));
    static constexpr int LDBV = TQ ? RBV + 16 : (VQ8 ? HD + 16 : 2 * (HD + 8));
    static constexpr size_t smem()
    {
        return (size_t)FKS * (LDBK + LDBV + 2 * NB * sizeof(float) + LD * sizeof(__half)) +
               (size_t)HD * VLD * sizeof(__half) +
               (NS == 2 ? (size_t)WARPS * 32 * (FKS / 2) * sizeof(float) : 0);
    }
};

/* The int16 at bit sh (0 or 16) of w as a float, exactly: the offset
 * binary value (q + 32768, the bits of q with the sign bit flipped) in the
 * mantissa of 2^23, minus 2^23 + 32768. Two full-rate operations, in place
 * of a conversion of an integer (a quarter of the rate), as i4f. */
__device__ __forceinline__ float i16f(uint32_t w, int sh)
{
    return __uint_as_float((((w >> sh) & 0xFFFFu) ^ 0x8000u) | 0x4B000000u) - 8421376.f;
}

/* The int8 at bit sh (0, 8, 16, 24) of w as a float, as i16f. */
__device__ __forceinline__ float i8f(uint32_t w, int sh)
{
    return __uint_as_float((((w >> sh) & 0xFFu) ^ 0x80u) | 0x4B000000u) - 8388736.f;
}
template <int HD, int HB, int NQT, int FKS, bool KQ8 = false, bool VQ8 = false, bool TQ = false>
__global__ void __launch_bounds__(32 * HB * NQT * (HD / 256))
k_flash_qc_h(const gp_rec *r, const int64_t *e);
__global__ void k_router_norm_mt(const gp_rec *r, const int64_t *e);

__device__ void router_top_warp(const float *logits, const float *per_expert, float *val,
                                int *idx, int experts, int top_k);
__global__ void k_router_logits_mt(const gp_rec *r, const int64_t *e);

/* A test of MTP for the 26B (rc_gpu_set_reuse): a value 1 + m lets token j > 0
 * of a group select only from the experts of token 0, the experts that the
 * GPU holds (operand 14, the slot of each expert, -1 for a cold expert), and
 * its own m best experts. With m = 0 the CPU runs only the cold experts of
 * token 0. The result is not the result of the model. */
static __device__ int g_reuse = 0;
RC_SYM(g_reuse);
__global__ void k_router_top_mt(const gp_rec *r, const int64_t *e);

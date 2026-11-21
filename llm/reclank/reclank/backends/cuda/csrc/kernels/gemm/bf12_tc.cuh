/* The interface of bf12_tc.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once
/* ---------- KQ_BF12 steps and small groups on the tensor cores ----------
 * The CUDA-core kernels pay an FMA and a load of x for each value and each
 * token (2 to 4 tokens: 1.3-1.8 times bfloat16). Here mma m16n8k8 tf32 takes
 * 8 tokens at once: the cost of a group is the decode of the weights, as for
 * one token. The bfloat16 values of w are exact in tf32; x goes in as two
 * tf32 parts (hi = x with the low 13 bits cleared, lo = x - hi: about 22
 * bits of x, two instructions). The tokens past t are zeros, and a column
 * of the mma does not depend on the others: a token alone and in a group
 * get the same bits.
 *
 * A block: KW warps and a tile of 16 rows (bt_cls); warp w takes the steps
 * of 64 columns w, w + KW, ...; the warps add their sums in shared memory in
 * a fixed order (by the shape alone). In a step thread (g, c) takes 16 columns of each of its
 * rows, 16c .. 16c + 15 (one half of a BF12 group: one load of the lo
 * bytes, one of the gap bytes, the exponent), as the k slots {c, c + 4} of
 * the 8 k-steps (k-step q: columns 16c + 2q, 16c + 2q + 1); the thread
 * (g', c) of x takes the same columns of token g'. GP_KQ_LINEAR (m < 0) or
 * the matrices of GP_KQ_MULTI of bt_shape (the blocks one after another). */

/* The 16 values of a BF12 row from column c0 (16 | c0) as 8 words of two
 * bfloat16 values (kq_bf12_dec16), or zeros past the row. */
__device__ __forceinline__ void bt_row16(const uint8_t *w, int cols, int c0, uint32_t *p)
{
    if (c0 >= cols) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            p[i] = 0;
        }
        return;
    }
    int g = c0 >> 5;
    kq_bf12_dec16(*(const uint4 *)(w + c0), *(const uint4 *)(w + cols + 16 * g),
                  w[cols + cols / 2 + g], (c0 >> 4) & 1, p);
}

/* A hot day (the GPU and the CPUs throttled), 1 / 2 / 4 tokens in us,
 * k_kq_bf12_tc against the CUDA-core kernels (bfloat16 in brackets):
 * 10240 x 2560 102 103 106 / 102 109 167 (126 126 129); 2560 x 6144 67 69
 * 71 / 70 86 129 (82 83 86); 320 x 10240 28 27 28 / 26 35 45 (28 29 32);
 * 10240 x 320 27 27 28 / 24 28 38 (35 30 33); the head 2126 2137 2157 /
 * 2136 2123 2910 (2735 2749 2767). One kernel for 1 to 8 tokens keeps the
 * bits of a step in a verify group (the CUDA-core kernel for a token alone
 * would save 2-3 us on the two small shapes only).
 *
 * The kernels by the shape (bt_cls): 0 the most, KW 8 warps a block, a
 * tile of 16 rows (two tiles, x shared by 32 rows, spilled and had too few
 * blocks: 10240 x 2560 129 us in place of 102, the head 3.06 ms in place of
 * 2.13); 1 fewer than BT_MIN_ROWS rows: also BT_KP blocks for each tile,
 * each a part of the columns (320 x 10240 had 20 blocks: 53 us for 1 to 4
 * tokens, the CUDA-core kernels 27 to 45); 2 at most 512 columns: KW 4 (8
 * steps or fewer of 64 columns: idle warps). */
#define BT_KP 8
__host__ __device__ __forceinline__ int bt_cls(int rows, int cols)
{
    return rows < BT_MIN_ROWS ? 1 : cols <= 512 ? 2 : 0;
}
template <int KW>
__global__ void __launch_bounds__(32 * KW, 3) k_kq_bf12_tc(const gp_rec *r, const int64_t *e, int multi,
                                                        int cls, float *part, int *cnt);
void bt_launch(const gp_rec *dr, const int64_t *denv, int multi, int cls, int64_t blocks,
                      float *part, int *cnt, cudaStream_t s);
int bt_on(void);
template <int NT>
__global__ void k_kq_multi_bf16(const gp_rec *r, const int64_t *e, int skip_bt = 0);

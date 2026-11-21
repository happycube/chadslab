/* The interface of prefill.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once
/* DeepSeek V4.1: the kernels of a prompt group that take most of its GPU
 * time, in a module of their own: reclank_cuda.cu includes it after step.cu,
 * and a bench builds it alone in seconds (bench/ds_prefill.cu, on operands
 * dumped from a real run: RECLANK_DS_DUMP). The attention of a group
 * (k_ds_attn_g; k_ds_attn_g2 its bits faster; k_ds_attn_tc on the tensor
 * cores); the experts' are in hot.cu. */
#pragma once
#include "../frag.cuh"
#include "common.cuh"

/* GP_DS_ATTN for a group (t > 8, no split): the operands of k_ds_attn; a
 * block for each DS_GHB heads of a query, one pass over its keys with an
 * online softmax: each chunk of DS_GKC keys decoded once into shared memory
 * (from any form of the caches) for the heads, a warp for each key's
 * scores, then thread h of the first DS_GHB the max and the sum of head h,
 * then every thread its 2 columns of the outputs of the heads. The sink
 * joins the sum at the end (model.py sparse_attn). */
#define DS_GHB 16
#define DS_GKC 4
__global__ void __launch_bounds__(256) k_ds_attn_g(const gp_rec *r, const int64_t *e);

/* k_ds_attn_g's sums (the same bits) in rounds of DS_G2KC keys (hd 512): the keys of a round decoded
 * once into shared memory; warp w the scores of heads 4 (w % 4) .. + 3 and keys 8 (w / 4) .. + 7, lane
 * L the sums of columns 4 L + 128 i (k_ds_attn_g's lane L) with its heads' q in registers, then the
 * 32 sums of the warp's (head, key) by a butterfly that leaves each in one lane (the tree of
 * k_ds_attn_g's xor shuffles: the same bits); the max and the correction of each chunk of DS_GKC
 * keys in order (16 threads), the exps (a thread each), and every thread its 2 columns of the outputs
 * of the heads, the chunks in order (a = a corr, then a += p k): 5 barriers a round, not 4 a chunk,
 * and no q from shared memory. */
#define DS_G2KC 16
/* a step of the butterfly over v (32 sums a lane, half of them left): the values chosen, not their
 * addresses (selp: the array stays in registers) */
#define DS_BFLY(v, W)                                                                                \
    do {                                                                                             \
        const int up_ = (lane & (W)) != 0;                                                           \
        _Pragma("unroll") for (int s_ = 0; s_ < (W); ++s_)                                           \
        {                                                                                            \
            float lo_ = v[s_], hi_ = v[s_ + (W)], keep_, send_;                                      \
            asm("{.reg .pred p; setp.ne.s32 p, %4, 0; selp.f32 %0, %2, %3, p; selp.f32 %1, %3, %2, p;}" \
                : "=f"(keep_), "=f"(send_) : "f"(hi_), "f"(lo_), "r"(up_));                           \
            v[s_] = keep_ + __shfl_xor_sync(RC_FULL_MASK, send_, (W));                               \
        }                                                                                            \
    } while (0)
__global__ void __launch_bounds__(256, 1) k_ds_attn_g2(const gp_rec *r, const int64_t *e);

/* GP_DS_ATTN for a group on the tensor cores (hd 512, 64 heads a block; RECLANK_DS_ATTN_TC=1):
 * k_glm_attn_tc's form with k_ds_attn_g's keys and sink. A block for each query, 8 warps; its 64
 * heads (times scale) in shared memory as float16, its keys DS_TKC at a time decoded from any form
 * of the caches to float16; a pass with a running softmax: warp w the scores of heads 16 (w % 4) ..
 * + 15 and keys 8 (w / 4) .. + 7 (mma.sync m16n8k16, float32 sums), the max and the sum of each
 * head (one thread a row), P float16, then warp w the output of its 16 heads and dims 256 (w / 4)
 * .. + 255 (V by ldmatrix.trans); the sink joins the sum at the end. Not the bits of k_ds_attn_g
 * (q, the keys and P rounded to float16). */
#define DS_TKC 16
#define DS_TLD 520
#define DS_TSMEM ((size_t)(64 + DS_TKC) * DS_TLD * 2 + 64 * (DS_TKC + 1) * 4 + 64 * (DS_TKC + 8) * 2)
__global__ void __launch_bounds__(256, 1) k_ds_attn_tc(const gp_rec *r, const int64_t *e);

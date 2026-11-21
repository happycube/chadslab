/* The interface of group_tc.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once
/* ---------- the attention of a large group on the tensor cores ----------
 * k_flash_tc: FlashAttention-2 with mma.sync m16n8k16. The queries, the
 * keys, the values, and the weights p become float16. The sums are float32.
 *
 * Block (h, tile) takes query head h and FQ2 queries. Warp w takes the 16
 * queries (w % 2) * 16 of the tile, and the 256 output values (w / 2) * 256
 * of each query. A head of 512 values has 4 warps. Each warp computes the
 * scores of its queries itself.
 *
 * For each step of FK2 keys:
 *
 * 1. S = Q K^T: the keys come to shared memory as float16.
 * 2. The online softmax on the fragments of S. The 4 lanes that hold a row
 *    find its maximum and its sum with shuffles.
 * 3. O += P V: the fragments of S are the fragments of A. The values come
 *    to shared memory with the keys as columns (Vt), so a fragment of B is
 *    two adjacent values.
 *
 * The record is GP_ATTN_QC_MT (F32H 0) or GP_ATTN_F32H (F32H 1). The kernel
 * k_flash_qc_mt takes the same records. head_dim is 256 or 512. */
#define FQ2 32
#define FK2 16
template <int F32H>
__global__ void k_flash_tc(const gp_rec *r, const int64_t *e);

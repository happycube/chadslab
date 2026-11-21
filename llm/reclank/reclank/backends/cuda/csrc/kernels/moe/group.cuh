/* The interface of group.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once
/* ---------- the experts of a large group on the GPU ----------
 * The operands of GP_MOE_GPU:
 *
 *     h, val, idx, t, top_k, 0, 0, gu_rows, cols, dn_rows, inner, cnt, off,
 *     fill, pair_tok, pair_of, tiles, act, act2, de, out, gu_tab, dn_tab
 *
 * The tables gu_tab and dn_tab give the device address of the int4 blocks
 * of each expert. A hot expert is on the GPU. A cold expert is in the
 * buffer that GP_FETCH fills. The steps:
 *
 * 1. k_moe_sort: count the pairs (token, slot) of each expert. Put the pairs
 *    in the order of the experts. The array pair_tok gets the token of each
 *    pair. The array pair_of gets the pair of each (token, slot).
 * 2. k_moe_tiles: make the list of the tiles: GM pairs of one expert each.
 * 3. k_moe_gemm (gate and up), k_moe_gelu, k_moe_gemm (down): the products
 *    of the tiles. A tile reads the weights of its expert one time for its
 *    GM pairs.
 * 4. k_moe_sum: out[j] = the sum over the slots of val[j][s] times the
 *    output of the pair of (j, s).
 *
 * The arrays cnt, off, and fill have one int for each expert, and off has
 * one more. The array tiles holds the tile count, then (expert, first pair)
 * for each tile. */
#define MOE_EXPERTS_MAX 256
__global__ void k_moe_sort(const gp_rec *r, const int64_t *e);
__global__ void k_moe_tiles(const gp_rec *r, const int64_t *e);
__global__ void k_moe_gemm(const gp_rec *r, const int64_t *e, const float *a, int gather,
                           const int64_t *wtab, int rows, int cols, float *out);
template <int TP = GM, bool SPLIT = false>
__global__ void __launch_bounds__(256, 2) k_moe_gemm8(const gp_rec *r, const int64_t *e, const float *a,
                                                      int gather, const int64_t *wtab, int rows, int cols,
                                                      float *out);
__global__ void k_moe_gemm_tc(const gp_rec *r, const int64_t *e, const void *a, int gather,
                              const int64_t *wtab, int rows, int cols, float *out);
__global__ void k_moe_gelu(const gp_rec *r, const int64_t *e);
__global__ void k_moe_sum(const gp_rec *r, const int64_t *e);

/* ---- a window of the pairs (operand 23: win pairs a window; models/gemma4/gpu.py MOE_WIN) ----
 * act, act2 and de hold the rows of one window of the sorted pairs (win + GM of them: an expert's last
 * tile in a window may run past its end into the slack, and the next window computes those pairs again).
 * The products of a window write and read them by the pair's sorted place less w0, and k_moe_sum_w adds
 * the window's outputs to the tokens' rows. k_moe_order puts each expert's pairs in the order of their
 * tokens, so the windows, and the order of the sums, are the same from run to run. */
#define MOE_ORDER_MAX 4096
__global__ void __launch_bounds__(256) k_moe_order(const gp_rec *r, const int64_t *e);
__global__ void k_moe_tiles_w(const gp_rec *r, const int64_t *e, int w0, int w1);
__global__ void k_moe_gelu_w(const gp_rec *r, const int64_t *e, int w0, int n);
__global__ void k_moe_sum_w(const gp_rec *r, const int64_t *e, int w0, int w1, int first);

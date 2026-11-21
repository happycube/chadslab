/* The interface of int4_dp4a.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once
/* ---------- the int4 product with int8 activations, on dp4a (Pascal) ----------
 * k_gemm_dp4a: the product of k_gemm_q8 for a GPU without the tensor cores
 * (caps.tc 0: the 1070, the P102-100, the 1080 Ti). The same inputs: the
 * rows of x as int8 with one float32 scale for each block of 32 (k_quant_q8),
 * or the int16 form (X2, k_quant_x2: the planes hi and lo, q = 128 hi + lo),
 * and the int4 blocks of w (18 bytes: a float16 scale, then 16 bytes; the low
 * 4 bits of byte i are value i, the high 4 bits value i + 16, each less 8).
 *
 * dp4a (sm_61) adds the 4 products of two words of 4 int8 values to an int32,
 * at the rate of a float32 FMA: 4 products for one instruction. The block of
 * the tile is 64 tokens by 128 rows, 256 threads; a thread takes 4 tokens
 * (tg + 16 u) and 8 rows (rg + 16 i). A step reads 4 blocks of 32 columns of
 * x and of w to shared memory; w as words of 4 values of 0 to 15 (the 4 bits
 * as they are), so the inner loop is dp4a alone. The 8 is taken off with the
 * sum of the block of x: sum (v - 8) x = sum v x - 8 sum x. The int32 sum of
 * a block is exact (|sum| < 2^22, i2f_exact); the kernel then multiplies it
 * by the scale of x and of w in float32, as k_gemm_q8 does. The order of the
 * float32 sums is that of the blocks, so the values are close to those of
 * k_gemm_q8, not the same.
 *
 * The rows of w in a step are read as 18-byte blocks, 2 bytes at a time
 * through the read-only cache (a row of w starts at a multiple of 2 bytes
 * only). A step of fewer than 4 blocks (cols % 128) reads zeros. */
#define DP_BM 64
#define DP_BN 128
#define DP_KB 4                    /* the blocks of 32 columns of a step */
#define DP_WS 12                   /* the words of a row of a block in shared memory (8 and 4 of pad) */
template <int X2>
__global__ void __launch_bounds__(256, 2) k_gemm_dp4a(const int8_t *xq, const float *xs,
                                                      const uint8_t *w, float *out, int t,
                                                      int rows, int cols, const int8_t *xl);
int dp4a_on(void);

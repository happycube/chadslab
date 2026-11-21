/* The interface of groups.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once
/* ---------- token groups: the prompt pass and the MTP group ----------
 * SPLIT_PLAN.md, phase 5. The program of a group of t tokens has the same
 * operations as the program of one token, in their group form. */

/* A matrix of int4 blocks or of float32 values times the rows of x. The
 * result is out[j][n] = sum_k x[j][k] W[n][k], for j < t and n < rows. The
 * array x has t rows of cols values, and out has t rows of rows values.
 *
 * For a small group (t <= 16), k_mt_gemv: one warp for each row of W. The
 * warp reads each block of the row one time and uses it for every token.
 *
 * For a large group, k_gemm: a tile of GM tokens by GN rows for each block.
 * The block reads a step of 32 columns of x and of W to shared memory. Then
 * each thread computes 4 by 4 values of the tile. */
#define GM 64
#define GN 64

template <int F32W>
__device__ __forceinline__ void w_block32(const void *w, int row, int cols, int g, float *out32)
{
    if (F32W == 2) {
        /* bfloat16 rows */
        const uint16_t *p = (const uint16_t *)w + (size_t)row * cols + (size_t)g * 32;
        for (int k = 0; k < 32; ++k) {
            out32[k] = __uint_as_float((uint32_t)p[k] << 16);
        }
    } else if (F32W) {
        const float *p = (const float *)w + (size_t)row * cols + (size_t)g * 32;
        for (int k = 0; k < 32; ++k) {
            out32[k] = p[k];
        }
    } else {
        /* F32W 3: the int4 row in Q4S (int4_blk) */
        const uint8_t *wr = (const uint8_t *)w + (size_t)row * (cols / 32) * 18;
        const uint8_t *blk = F32W == 3 ? wr + 16 * g - 2 : wr + (size_t)g * 18;
        const uint8_t *dp = F32W == 3 ? wr + cols / 2 + 2 * g : blk;
        float d = __half2float(__ushort_as_half((uint16_t)(dp[0] | (dp[1] << 8))));
        for (int k = 0; k < 16; ++k) {
            int b = blk[2 + k];
            out32[k] = (float)((b & 15) - 8) * d;
            out32[k + 16] = (float)((b >> 4) - 8) * d;
        }
    }
}
template <int F32W>
__global__ void k_gemm(const float *x, const void *w, float *out, int t, int rows, int cols);

/* k_gemm of an int4 matrix without int8 products (Maxwell: no tensor cores,
 * no dp4a; MAXWELL_PLAN.md, section 3.4): a tile of 128 tokens by 128 rows a
 * block of 256 threads, 8 by 8 values a thread. A step of 32 columns (one
 * int4 block of each row) goes to shared memory as float: x transposed, and
 * w decoded once for the tile by all the threads (2 a row, 16 values each:
 * i4m, then the scale, the values of w_block32) where k_gemm decoded it in 64
 * threads with conversions of integers (a quarter of the rate). A thread
 * reads its 8 values of x and of w as 4 float4 (the halves 0-63 and 64-127 of
 * the tile, so the lanes of a warp read a run: no conflicts): 64 FMA for 4
 * loads of shared memory, where k_gemm (4 by 4, scalar loads) had 16 for 8.
 * The loads of the next step go to registers while the tile works. Each value
 * adds its terms in the order of k_gemm, with the same FMA: the same bits. */
#define G8_B 128
#define G8_LD 132                  /* the floats of a row of the tiles in shared memory (4 of pad) */
template <bool Q4S = false>
__global__ void __launch_bounds__(256, 2) k_gemm8(const float *x, const uint8_t *w, float *out, int t,
                                                  int rows, int cols);
int gemm8_on(void);

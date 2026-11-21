/* The interface of int4_tc2.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once
/* ---------- the int4 product on the tensor cores, pipelined ----------
 * k_gemm_tc2: a tile of 128 tokens by 128 rows for each block of 8 warps.
 * Warp w takes 64 tokens by 32 rows: 4 by 4 tiles of the instruction.
 *
 * The block copies each step of 64 columns to shared memory with cp.async.
 * It copies the float16 rows of x and the raw int4 blocks of the rows of w
 * (36 bytes of each row). Two buffers take turns, so the copy of step s + 1 runs
 * while the tensor cores compute step s.
 *
 * A fragment of B comes from the raw bytes in registers. For a 4-bit number
 * n, the float16 bits 0x6400 | n give 1024 + n exactly; less 1032 gives
 * n - 8. Two such values fill one register. Thus the kernel needs no
 * float16 copy of the weights in shared memory. */
#define T2M 128
#define T2N 128
#define T2RB 40      /* bytes of one row of a step: 2 blocks of 18, and 4 to align */

/* Two float16 values n0 - 8 and n1 - 8 from two 4-bit numbers. */
__device__ __forceinline__ uint32_t nib2(uint32_t n0, uint32_t n1)
{
    uint32_t bits = 0x64006400u | n0 | (n1 << 16);
    __half2 h = *(__half2 *)&bits;
    h = __hsub2(h, __float2half2_rn(1032.0f));
    return *(uint32_t *)&h;
}
__global__ void __launch_bounds__(256) k_gemm_tc2(const __half *x, const uint8_t *w, float *out,
                                                  int t, int rows, int cols);

/* The interface of bf16_tc.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once
/* ---------- the product with a bfloat16 matrix on the tensor cores ----------
 * k_gemm_bh: as k_gemm_tc2, for a matrix of bfloat16 rows (GP_BF16_LINEAR,
 * the projection of the layer input of the E4B). The block copies steps of
 * BHK columns of x (float16) and of w (bfloat16) with cp.async into two
 * buffers. A fragment of B changes from bfloat16 to float16 in registers.
 * The sums are float32. */
#define BHK 32

__device__ __forceinline__ uint32_t bf2_to_h2(uint32_t v)
{
    __half2 h = __floats2half2_rn(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u));
    return *(uint32_t *)&h;
}
__global__ void __launch_bounds__(256) k_gemm_bh(const __half *x, const uint16_t *w, float *out,
                                                 int t, int rows, int cols);
__global__ void k_enc_to_half(const float *x, __half *y, size_t n, float imin, float imax);
__global__ void __launch_bounds__(256) k_enc_gemm_tc(const __half *x, const uint16_t *w,
                                                     const float *bias, float *out, int t,
                                                     int rows, int cols, float omin, float omax);

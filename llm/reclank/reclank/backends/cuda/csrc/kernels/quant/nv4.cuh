/* The interface of nv4.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once

template <int R, int NT>
__global__ void __launch_bounds__(256) k_nv4_gemv(const uint8_t *w, int rows, int cols, const float *x, int t,
                                                 float *out,
        const gp_rec *rp, const int64_t *re);

#define NV4_R 8             /* the rows of a warp */
#define NV4_SW 4096         /* the columns of a slice of x (k_nv4_gemv2) */
template <int R, int NT, int U>
__global__ void __launch_bounds__(256) k_nv4_gemv2(const uint8_t *w, int rows, int cols, const float *x, int t,
                                                  float *out,
        const gp_rec *rp, const int64_t *re);
int nv4_sms(void);
int nv4_gemv_off(void);
int nv4_gemv2_off(void);
int nv4_linear_launch(const float *x, const uint8_t *w, int rows, int cols, int t, float *out, cudaStream_t s,
                             const gp_rec *rp = NULL, const int64_t *re = NULL);

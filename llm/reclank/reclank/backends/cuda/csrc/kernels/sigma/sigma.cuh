/* The interface of sigma.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once
/* Nemotron-Labs-Sigma (models/sigma/gpu.py).
 *
 * SG_MEAN: the estimate of the clean latent of each row, out[i] = sum_v p[i, v] E[v] (p: the
 * softmax of the row's logits, t x vocab; E: the unit-row token table, vocab x 16). As a
 * float32 linear of 16 rows this was one block for k = 131072 (6.5 ms a pass of 64 rows). Here a
 * block takes a row and one of SGM_C parts of the vocabulary (its threads' sums by shuffles, the
 * warps' in order), and k_sg_mean_sum adds the parts of a row in order: the same bits each run. */
#define SGM_C 64
#define SGM_T 256
template <int ED>
__global__ void __launch_bounds__(SGM_T) k_sg_mean_part(const float *p, const float *E, int vocab, float *part);
__global__ void k_sg_mean_sum(const float *part, float *out, int t, int ed);
int sg_mean(const float *p, const float *E, float *out, float *part, int t, int vocab, int ed, cudaStream_t s);

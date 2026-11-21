/* The interface of q8r_f32.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once
/* KQ_Q8_R rows of a step or a few tokens on float x, for a GPU without dp4a (Maxwell: NemotronGPU's Q8_0
 * matrices, repacked at the load; models/nemotron/gpu.py Q8R). The generic k_kq_linear took a warp a row
 * and read x from global memory for each (4 times the bytes of the weights): on the Quadro M4000 the head
 * of 131072 x 4096 14.3 ms (40 GB/s), the 4096 x 1024 latent projections 0.2 ms (20 GB/s). Here a warp
 * takes R rows, lane l the 16 values 16 l + 512 k of each (one 16-byte load, the scale of its 32), every
 * load of a pass first; x staged in shared memory once a block, each weight made a float once for the
 * NT tokens. The M4000, one token (bench in the scratch of the change): 100-153 GB/s, the head 3.7 ms.
 * The sums are float32 in an order of their own. */
#define Q8G_SW 8192         /* the columns of x in shared memory a slice: NT x SW / NT floats, 32 KB */
template <int R, int NT>
__global__ void __launch_bounds__(256) k_q8r_gemv(const uint8_t *w, int rows, int cols, const float *x, int t,
                                                 float *out);
int q8r_linear_launch(const float *x, const uint8_t *w, int rows, int cols, int t, float *out, cudaStream_t s);

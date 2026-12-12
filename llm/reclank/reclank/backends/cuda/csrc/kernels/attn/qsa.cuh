/* The interface of qsa.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once
/* ---------- QSA (Qwen3.8): the selection of the keys (backends/cpu/csrc/common/qsa.c) ----------
 * GP_QSA_SELECT: iq, ik, idxk, blk, qn, kn, cos, sin, pos, t, heads, d,
 * ratio, budget, rot, theta, eps, sel, cnt, maxsel, scratch, nbmax, qpos,
 * sec (qpos: the M-RoPE positions of the rows, see qsa_rpos). idxk and blk
 * keep float32 values, as on the CPU. Three
 * kernels: the raw keys to idxk; the key of each block that is complete now;
 * the selection of each query (one block of QSA_T threads for each query;
 * scratch has nbmax 64-bit keys for each query of a launch: the queries go
 * in launches of QSA_ROWS, so the scratch is QSA_ROWS * nbmax keys at most,
 * 0.27 GB at 262144 positions, in place of t * nbmax: 1.9 GB for a group of
 * 4096 rows at 225K, which took the last of the memory of the GPU). */
#define QSA_T 1024
#define QSA_ROWS 512
/* The start of the scratch: the queries of a launch after their norm and
 * RoPE as two float16 planes (k_qsa_qprep, for k_qsa_score_tc: heads * d
 * <= 8 * 256 values); the keys of the queries follow. */
#define QSA_QBUF ((size_t)QSA_ROWS * 8 * 256 * 2 * 2)
extern "C" int rc_gpu_qsa_rows(void);
extern "C" int64_t rc_gpu_qsa_extra(void);

/* RMS norm of d values (d <= 256) times w, then RoPE on the first rot
 * values; x in shared memory, the threads of the block (or of one warp: the
 * sums use the threads that call). */
__device__ void qsa_norm_rope_block(float *x, const float *w, int d, float eps, int rot,
                                    const float *c, const float *sn)
#if defined(__CUDA_ARCH__)
{
    float ss = 0.f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        ss += x[i] * x[i];
    }
    ss = block_sum(ss);
    float inv = 1.f / sqrtf(ss / (float)d + eps);
    __syncthreads();
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        x[i] = x[i] * inv * w[i];
    }
    __syncthreads();
    int half = rot / 2;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float a = x[i], b = x[i + half];
        x[i] = a * c[i] - b * sn[i];
        x[i + half] = b * c[i + half] + a * sn[i + half];
    }
    __syncthreads();
}
#else
;
#endif
__global__ void k_qsa_copy(const gp_rec *r, const int64_t *e);
__global__ void k_qsa_blocks(const gp_rec *r, const int64_t *e);

/* The inclusive prefix sum of v over the block (QSA_T threads). */
__device__ int qsa_scan(int v, int *tmp)
#if defined(__CUDA_ARCH__)
{
    int lane = threadIdx.x % 32, w = threadIdx.x / 32;
    for (int o = 1; o < 32; o <<= 1) {
        int y = __shfl_up_sync(RC_FULL_MASK, v, o);
        v += lane >= o ? y : 0;
    }
    __syncthreads();
    if (lane == 31) {
        tmp[w] = v;
    }
    __syncthreads();
    if (w == 0) {
        int t = lane < QSA_T / 32 ? tmp[lane] : 0;
        for (int o = 1; o < 32; o <<= 1) {
            int y = __shfl_up_sync(RC_FULL_MASK, t, o);
            t += lane >= o ? y : 0;
        }
        tmp[lane] = t;
    }
    __syncthreads();
    return v + (w > 0 ? tmp[w - 1] : 0);
}
#else
;
#endif
__global__ void __launch_bounds__(128) k_qsa_qprep(const gp_rec *r, const int64_t *e, int j0);

/* Block (x, y): the 16 queries 16 y .. 16 y + 15 of the launch (rows rows),
 * the tiles of QS_KEYS block keys x, x + gridDim.x, ... up to the blocks of
 * its last query (the grid does not follow the position: the graph keeps
 * it). Warp w: queries 4 w .. 4 w + 3, their 4 heads the 16 rows of its m16
 * tile (row 4 query + head), the fragments of both planes in registers. The
 * float32 block keys go to shared memory as two float16 planes too (hi, lo);
 * a score is q_hi k_hi + q_lo k_hi + q_hi k_lo (three mma), about the float32
 * dot (q_lo k_lo is below its rounding). For
 * each key: relu of each head, the sum of the heads (lanes 4 apart), times
 * 1 / sqrt(d); the key (score bits << 32 | block) of each query that sees
 * the block, as k_qsa_query writes it. */
#define QS_KEYS 64             /* two planes of 64 keys: 34.8 KB of shared memory */
#define QS_LD 136
#define QS_GX 16
__global__ void __launch_bounds__(128) k_qsa_score_tc(const gp_rec *r, const int64_t *e, int j0, int rows);
int qsa_score_tc_on(void);
template <int SCORED>
__global__ void __launch_bounds__(QSA_T) k_qsa_query(const gp_rec *r, const int64_t *e, int j0);
__global__ void k_kq_multi(const gp_rec *r, const int64_t *e, int skip_bt = 0);
int kq_multi_f32_on(void);
void kq_multi_f32_launch(int64_t t, int64_t rows, cudaStream_t s, const gp_rec *dr, const int64_t *denv);

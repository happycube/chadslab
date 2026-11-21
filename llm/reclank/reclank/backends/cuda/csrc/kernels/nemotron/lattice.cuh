/* The interface of lattice.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once
/* ---------- the LiLiCorr head of Nemotron 3.5 Bolt's drafter on the GPU ----------
 * (reclank/models/nemotron/lilicorr.py: LiLiCorr.lattice is the reference; the CPU's records in
 * backends/cpu/csrc/common/nemotron.c.) The candidates of each slot (NM_LTOPK), the attention of
 * its 2 layers over the 56 candidates with the slot biases (NM_LATT), the rows plus a bias and an
 * activation (NM_LROWS), [x, anchor, x anchor] (NM_LCAT), and the scores of the lattice
 * (NM_LSCORE). The matrices are the records of the drafter (KQ_NV4 rows, ENC_LINEAR of bfloat16). */

#define NM_LK 8                     /* the candidates of a slot at most */
#define NM_LN 64                    /* the rows of the head at most (slots x candidates) */

/* a before b: the larger logit, then the smaller index (the reference's lexsort) */
__device__ __forceinline__ bool nm_lt_before(float av, int ai, float bv, int bi)
{
    return av > bv || (av == bv && ai < bi);
}

/* the best (v, i) of the warp's heads */
__device__ __forceinline__ void nm_lt_warp_best(float *v, int *i)
{
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(RC_FULL_MASK, *v, o);
        const int oi = __shfl_xor_sync(RC_FULL_MASK, *i, o);
        if (nm_lt_before(ov, oi, *v, *i)) {
            *v = ov;
            *i = oi;
        }
    }
}

/* the k best of the sorted lists (tv, ti) of the lanes: k rounds, the winner's list moves up */
template <int LK>
__device__ __forceinline__ void nm_lt_merge(float (&tv)[LK], int (&ti)[LK], int k, float *ov, int *oi)
{
    for (int q = 0; q < k; ++q) {
        float bv = tv[0];
        int bi = ti[0];
        nm_lt_warp_best(&bv, &bi);
        ov[q] = bv;
        oi[q] = bi;
        if (ti[0] == bi) {
#pragma unroll
            for (int u = 0; u < LK - 1; ++u) {
                tv[u] = tv[u + 1];
                ti[u] = ti[u + 1];
            }
            tv[LK - 1] = -INFINITY;
            ti[LK - 1] = INT_MAX;
        }
    }
}
template <int LK>
__global__ void __launch_bounds__(1024) k_nm_ltopk(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(128) k_nm_latt(const gp_rec *r, const int64_t *e);
__global__ void k_nm_lrows(const gp_rec *r, const int64_t *e);
__global__ void k_nm_lcat(const gp_rec *r, const int64_t *e);

/* the norm of a row of D (a warp; max(|v|, eps)) and the dot of two */
__device__ __forceinline__ float nm_ls_dot(const float *a, const float *b, int D, int lane)
{
    float s = 0.f;
    for (int d = lane; d < D; d += 32) {
        s += a[d] * b[d];
    }
    for (int o = 16; o > 0; o >>= 1) {
        s += __shfl_xor_sync(RC_FULL_MASK, s, o);
    }
    return s;
}
__global__ void __launch_bounds__(256) k_nm_lscore(const gp_rec *r, const int64_t *e);

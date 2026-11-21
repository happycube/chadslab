#include "rc_all.cuh"
__global__ void k_hot_split(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    if (blockDim.x >= 32) {
        hot_split_warp(r, e);       /* (top_k <= 32: the launch's choice) */
    } else {
        hot_split_body(r, e);
    }
}

int hot_xr_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RECLANK_GPU_HOT_XR");
        on = v == NULL || atoi(v) != 0;
    }
    return on;
}

/* Q4S: the experts of the record (operand 16 is 2) in Q4S (int4_blk, gemv.cu: the pool's blocks and the stores
 * packed after their copies on a GPU without dp4a). At most 64 registers: 4 blocks an SM (the Q4S form took 80,
 * 3 blocks: on the M4000 slower than int4_row on Q4_0) */
template <bool Q4S>
__global__ void __launch_bounds__(32 * ROWS_PER_BLOCK, 4) k_hot_gu_xr(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    int j = blockIdx.y, slot = hot_slot(r, e, j);
    int rows = DI(11), cols = DI(12);
    if (slot < 0) {
        return;
    }
    hot_rows_xr<Q4S>(hot_w(r, e, slot, 0, (size_t)rows * (cols / 32) * 18),
                DP(const float, 0) + (size_t)(j / DI(10)) * cols, rows, cols, DP(float, 6) + (size_t)j * rows);
}

template <bool Q4S>
__global__ void __launch_bounds__(32 * ROWS_PER_BLOCK, 4) k_hot_dn_xr(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    int j = blockIdx.y, slot = hot_slot(r, e, j);
    int rows = DI(13), inner = DI(14);
    if (slot < 0) {
        return;
    }
    hot_rows_xr<Q4S>(hot_w(r, e, slot, 1, (size_t)rows * (inner / 32) * 18),
                DP(const float, 7) + (size_t)j * inner, rows, inner, DP(float, 8) + (size_t)j * rows);
}

template <bool Q4S>
__global__ void k_hot_gu(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    int j = blockIdx.y, slot = hot_slot(r, e, j);
    int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / 32;
    int rows = DI(11), cols = DI(12);
    size_t rb = (size_t)(cols / 32) * 18;
    if (DI(16) == 1) {
        /* KQ_Q4X experts (operand 16): block x is a group of 16 rows */
        int grp = blockIdx.x;
        if (slot < 0 || grp >= rows / 16) {
            return;
        }
        q4x_group_block(hot_w(r, e, slot, 0, (size_t)rows * rb) + 16 * (size_t)grp * rb,
                        DP(const float, 0) + (size_t)(j / DI(10)) * cols, cols,
                        DP(float, 6) + (size_t)j * rows + 16 * grp);
        return;
    }
    if (slot < 0 || row >= rows) {
        return;
    }
    float v = int4_row<Q4S>(hot_w(r, e, slot, 0, (size_t)rows * rb) + (size_t)row * rb,
                            DP(const float, 0) + (size_t)(j / DI(10)) * cols, cols);
    if (threadIdx.x % 32 == 0) {
        DP(float, 6)[(size_t)j * rows + row] = v;
    }
}

__global__ void k_hot_gelu(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    int j = blockIdx.x;
    if (hot_slot(r, e, j) < 0) {
        return;
    }
    int inner = DI(14);
    const float *g = DP(const float, 6) + (size_t)j * 2 * inner;
    float *o = DP(float, 7) + (size_t)j * inner;
    for (int i = threadIdx.x; i < inner; i += blockDim.x) {
        float v = g[i];
        o[i] = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)))
               * g[inner + i];
    }
}

template <bool Q4S>
__global__ void k_hot_dn(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    int j = blockIdx.y, slot = hot_slot(r, e, j);
    int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / 32;
    int rows = DI(13), inner = DI(14);
    size_t rb = (size_t)(inner / 32) * 18;
    if (DI(16) == 1) {
        int grp = blockIdx.x;
        if (slot < 0 || grp >= rows / 16) {
            return;
        }
        q4x_group_block(hot_w(r, e, slot, 1, (size_t)rows * rb) + 16 * (size_t)grp * rb,
                        DP(const float, 7) + (size_t)j * inner, inner,
                        DP(float, 8) + (size_t)j * rows + 16 * grp);
        return;
    }
    if (slot < 0 || row >= rows) {
        return;
    }
    float v = int4_row<Q4S>(hot_w(r, e, slot, 1, (size_t)rows * rb) + (size_t)row * rb,
                            DP(const float, 7) + (size_t)j * inner, inner);
    if (threadIdx.x % 32 == 0) {
        DP(float, 8)[(size_t)j * rows + row] = v;
    }
}

__global__ void k_hot_sum(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int tok = blockIdx.y;
    int rows = DI(13), top_k = DI(10);
    if (c >= rows) {
        return;
    }
    const float *val = DP(const float, 1);
    const float *de = DP(const float, 8);
    float acc = 0.f;
    for (int s2 = 0; s2 < top_k; ++s2) {
        int j = tok * top_k + s2;
        if (hot_slot(r, e, j) >= 0) {
            acc += val[j] * de[(size_t)j * rows + c];
        }
    }
    DP(float, 9)[(size_t)tok * rows + c] = acc;
}

/* GP_HOT_SPLIT_MT: idx, val, map, cold_idx, cold_val, pairs. Some pairs of
 * a group use an expert that the GPU does not hold. For such a pair, write
 * the expert and its weight. For the other pairs, write -1 and 0. GP_MOE_MT of the CPU skips the pairs of -1
 * (the CPU part), and GP_HOT_MOE skips the other pairs (the GPU part).
 * Operand 8 (or none): gpu_idx gets idx with -1 for the experts that the
 * GPU does not hold, for GP_MOE_GPU (the mixed groups of a prompt). */
__global__ void k_hot_split_mt(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= DI(5)) {
        return;
    }
    int x = DP(const int, 0)[p];
    bool cold = DP(const int, 2)[x] < 0;
    /* With operands 6 and 7 (nreal, top_k): the pairs of the padding rows
     * go to neither part. */
    int k = r->tag[7] == GP_T_NONE ? 0 : DI(7);
    if (k > 0 && DI(6) > 0 && p >= DI(6) * k) {
        cold = false;
    }
    /* Operands 9 and 10 (or none): zc (a flag for each pair) and nzc. The
     * first nzc cold experts of the group (in the order of their first
     * pair) go to the GPU with all their pairs (k_kqh_nvx reads them from
     * the pinned copy in host memory), not to the CPU. */
    int to_gpu = 0;
    if (cold && r->tag[9] != GP_T_NONE && DI(10) > 0) {
        const int *ix = DP(const int, 0), *map = DP(const int, 2);
        int lim = (k > 0 && DI(6) > 0) ? DI(6) * k : DI(5);
        int first = p;
        for (int q = 0; q < p; ++q) {
            if (ix[q] == x) {
                first = q;
                break;
            }
        }
        int rank = 0;
        for (int q = 0; q < first && q < lim; ++q) {
            if (map[ix[q]] >= 0) {
                continue;
            }
            int dup = 0;
            for (int u = 0; u < q; ++u) {
                if (ix[u] == ix[q]) {
                    dup = 1;
                    break;
                }
            }
            rank += !dup;
        }
        to_gpu = rank < DI(10);
    }
    if (r->tag[9] != GP_T_NONE) {
        DP(int, 9)[p] = to_gpu;
    }
    if (to_gpu) {
        cold = false;
    }
    DP(int, 3)[p] = cold ? x : -1;
    DP(float, 4)[p] = cold ? DP(const float, 1)[p] : 0.f;
    if (r->tag[8] != GP_T_NONE && DP(int, 8) != NULL) {
        DP(int, 8)[p] = DP(const int, 2)[x] >= 0 ? x : -1;
    }
}

/* The forms of this unit's template kernels that other units launch (build.py --instances). */
template __global__ void k_hot_dn<false>(gp_rec const*, long const*);
template __global__ void k_hot_dn<true>(gp_rec const*, long const*);
template __global__ void k_hot_dn_xr<false>(gp_rec const*, long const*);
template __global__ void k_hot_dn_xr<true>(gp_rec const*, long const*);
template __global__ void k_hot_gu<false>(gp_rec const*, long const*);
template __global__ void k_hot_gu<true>(gp_rec const*, long const*);
template __global__ void k_hot_gu_xr<false>(gp_rec const*, long const*);
template __global__ void k_hot_gu_xr<true>(gp_rec const*, long const*);

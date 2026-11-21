/* The interface of iq2_f32.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once
/* ---------- the KQ_IQ2R products in float32, for a GPU without dp4a (Maxwell, sm_52) ----------
 * The weights decoded to float (iq2.cuh's rows), x float: no int8 x and act. The grid goes to shared
 * memory first: a lane's index is its own, and a gather of 32 of them from the 2 KB table in global
 * memory replays for each line it touches (kq_row_part's KQ_IQ2R, nm_q2_lane, which reads it there: a
 * matrix of the shared expert, 4096 x 5376, 1.5 ms on the Quadro M4000; k_nm_q2_lin_f 0.24 ms).
 *
 * k_nm_q2_lin_f: GP_KQ_LINEAR of KQ_IQ2R rows (x, w, type, rows, cols, t, out at operands 3, 4, 5, 6,
 *     7, 8, 9), at most T tokens a pass: a warp for 2 rows, a lane the 8 values of grid index l % 4
 *     of part l / 4 of each block, the sums over the lanes after.
 * k_nm_hot_up_f, k_nm_hot_down_f: GP_NM_HOT_MOE's float form (its operands, the slots or with
 *     operand 22 the tables of nm_hot_key / nm_hot_w), 2 rows a warp; k_nm_hot_sum (nm.cu) after.
 * k_nm_gtile_f: GP_NM_GROUP_MOE's tiles (k_nm_gtile's form): a block for each expert and 32 rows of
 *     its up (or down) matrix, the 32 raw rows in shared memory once (each expert crosses PCIe once
 *     for the group), then for each 32 of its pairs and each 32 columns (one part of a block of
 *     every row) the rows decoded to float with their scale, the pairs' x, and a 2 x 2 patch of the
 *     products a thread. up: relu^2 into act (float, operand 7); down: times the weight into de. The
 *     Quadro M4000, a group of 1024 tokens on 304 experts (L 1024, inner 2048, k 9): 97 ms up, 97
 *     down, 199 GMAC/s, the same from mapped host memory (tried and slower: 4 x 4 patches of a
 *     quarter of the columns each, 157 GMAC/s; 4 x 2 of a half, 192). */

/* the grid in shared memory, for the block */
#define NMF_GRID()                                                                                 \
    __shared__ uint64_t nmf_grid[256];                                                             \
    nmf_grid_fill(nmf_grid);                                                                       \
    __syncthreads()

__device__ __forceinline__ void nmf_grid_fill(uint64_t *grid)
{
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        grid[i] = nm_iq2_grid[i];
    }
}

/* the 8 values of grid index l of the part pt with their signs (no scale). (Tried and slower on the
 * M4000, a matrix of the shared expert at one token: the bytes as 2^23 + b less 2^23, no I2F, 240 ->
 * 284 us; the grid as floats in shared memory, two float4 an index, 293 us.) */
__device__ __forceinline__ void nmf_w8(uint2 pt, int l, const uint64_t *grid, float *w)
{
    const uint64_t g = grid[(pt.x >> (8 * l)) & 255];
    const int s7 = (pt.y >> (7 * l)) & 127, sg = s7 | ((__popc(s7) & 1) << 7);
    const uint32_t lo = (uint32_t)g, hi = (uint32_t)(g >> 32);
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const float a = (float)((lo >> (8 * u)) & 255), b = (float)((hi >> (8 * u)) & 255);
        w[u] = ((sg >> u) & 1) ? -a : a;
        w[u + 4] = ((sg >> (u + 4)) & 1) ? -b : b;
    }
}

__device__ __forceinline__ float nmf_dot8(const float *w, const float *x)
{
    const float4 a = *(const float4 *)x, c = *(const float4 *)(x + 4);
    return w[0] * a.x + w[1] * a.y + w[2] * a.z + w[3] * a.w + w[4] * c.x + w[5] * c.y + w[6] * c.z + w[7] * c.w;
}

__device__ __forceinline__ float nmf_wsum(float v)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(RC_FULL_MASK, v, o);
    }
    return v;
}

/* the dots of the rows r0 and r1 (rb bytes, cols values) with x (float, cols), a warp's lanes: U blocks a
 * pass, the loads of the pass first, at offsets of pointers stepped once a pass (a block a pass, its
 * addresses from the block's index: a matrix of the shared expert, 4096 x 5376, 241 us on the M4000; 4
 * blocks a pass 176) */
template <int U>
__device__ __forceinline__ void nmf_rows2(const uint8_t *r0, const uint8_t *r1, int cols, const float *x,
                                          const uint64_t *grid, int lane, float *s0, float *s1)
{
    const int j = lane >> 2, l = lane & 3, nb = cols / 256;
    const uint8_t *p0 = r0 + 8 * j, *p1 = r1 + 8 * j;
    const uint16_t *d0 = (const uint16_t *)(r0 + cols / 4), *d1 = (const uint16_t *)(r1 + cols / 4);
    const float *xp = x + 32 * j + 8 * l;
    float a = 0.f, b = 0.f;
    int bk = 0;
    for (; U > 1 && bk + U <= nb; bk += U, p0 += 64 * U, p1 += 64 * U, xp += 256 * U) {
        uint2 pa[U], pb[U];
        uint32_t ha[(U + 1) / 2], hb[(U + 1) / 2];
        /* (the d of the pass in one load: cols / 4 is a multiple of 64, bk of U) */
        #pragma unroll
        for (int u = 0; u < (U + 1) / 2; ++u) {
            ha[u] = ((const uint32_t *)(d0 + bk))[u];
            hb[u] = ((const uint32_t *)(d1 + bk))[u];
        }
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            pa[u] = *(const uint2 *)(p0 + 64 * u);
            pb[u] = *(const uint2 *)(p1 + 64 * u);
        }
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            float wa[8], wb[8];
            nmf_w8(pa[u], l, grid, wa);
            nmf_w8(pb[u], l, grid, wb);
            a += nm_q2_db((uint16_t)(ha[u / 2] >> (16 * (u % 2))), pa[u].y) * nmf_dot8(wa, xp + 256 * u);
            b += nm_q2_db((uint16_t)(hb[u / 2] >> (16 * (u % 2))), pb[u].y) * nmf_dot8(wb, xp + 256 * u);
        }
    }
    for (; bk < nb; ++bk, p0 += 64, p1 += 64, xp += 256) {
        const uint2 pa = *(const uint2 *)p0, pb = *(const uint2 *)p1;
        float wa[8], wb[8];
        nmf_w8(pa, l, grid, wa);
        nmf_w8(pb, l, grid, wb);
        a += nm_q2_db(d0[bk], pa.y) * nmf_dot8(wa, xp);
        b += nm_q2_db(d1[bk], pb.y) * nmf_dot8(wb, xp);
    }
    *s0 = nmf_wsum(a);
    *s1 = nmf_wsum(b);
}
template <int T>
__global__ void __launch_bounds__(256) k_nm_q2_lin_f(const gp_rec *r, const int64_t *e);

/* GP_NM_HOT_MOE (float): up, 2 rows of the up matrix a warp at a time, NMF_HR times (grid: inner / (16
 * NMF_HR), pairs), NMF_HU blocks a pass (nmf_rows2), at most 64 registers (NMF_HB blocks an SM). The M4000,
 * 9 pairs in GPU memory: a block for 16 rows, a block a pass 538 us; 4 passes, 2 blocks 452 (1 pass 508;
 * 4 blocks a pass 81 registers, 3 blocks an SM: 624; 6 blocks an SM, spilled: 912). */
#ifndef NMF_HR
#define NMF_HR 4
#endif
#ifndef NMF_HB
#define NMF_HB 4
#endif
#ifndef NMF_HU
#define NMF_HU 2
#endif
__global__ void __launch_bounds__(256, NMF_HB) k_nm_hot_up_f(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(256, NMF_HB) k_nm_hot_down_f(const gp_rec *r, const int64_t *e);

#define NMF_BM 32                   /* the rows of a block of k_nm_gtile_f */
#define NMF_BN 32                   /* the pairs of a pass */

/* the dynamic shared memory of k_nm_gtile_f for rows of cols values */
__host__ __device__ static inline size_t nmf_gtile_smem(int cols)
{
    return 256 * 8 + 2 * 32 * (NMF_BM + 2) * 4 + NMF_BM * nm_q2_rb(cols);
}
template <bool DOWN>
__global__ void __launch_bounds__(256) k_nm_gtile_f(const gp_rec *r, const int64_t *e);

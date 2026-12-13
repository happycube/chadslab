#include "rc_all.cuh"
/* One warp for each row of an int4 matrix. The arguments give the operands
 * of x, w, out, rows, and cols: 0, 1, 3, 4, 5 for GP_INT4_LINEAR, and 3, 4,
 * 6, 7, 8 for the matrix of GP_GELU_MUL_INT4. The kernel reads the float16
 * scale of each block, not the float32 scales. reclank/backends/cuda/runtime.py checks that
 * the two scales are equal. */
template <bool Q4S>
__global__ void k_int4_linear(const gp_rec *r, const int64_t *e, int xk, int wk, int ok,
                              int rk, int ck)
{
    int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / 32;
    int rows = DI(rk), cols = DI(ck);
    if (row >= rows) {
        return;
    }
    const uint8_t *wr = DP(const uint8_t, wk) + (size_t)row * (cols / 32) * 18;
    PDL_START();
    float v = int4_row<Q4S>(wr, DP(const float, xk), cols);
    if (threadIdx.x % 32 == 0) {
        DP(float, ok)[row] = v;
    }
}

/* Up to four int4 matrices on the same x. The operand xk is x and ck is
 * cols.
 *
 * Then come (w, s, out, rows) for each matrix, from operand m0. A null
 * w skips a matrix. The rows of the four matrices follow each other. The
 * values are 0, 1, 2 for GP_INT4_MULTI4 and 2, 3, 5 for GP_RMS_NORM_MULTI4.
 * The x of GP_RMS_NORM_MULTI4 is the scratch of its norm. */
__global__ void k_int4_multi4(const gp_rec *r, const int64_t *e, int xk, int ck, int m0)
{
    int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / 32;
    int cols = DI(ck);
    int m = 0;
    for (; m < 4; ++m) {
        int rows = DP(const uint8_t, m0 + 4 * m) ? DI(m0 + 3 + 4 * m) : 0;
        if (row < rows) {
            break;
        }
        row -= rows;
    }
    if (m == 4) {
        return;
    }
    const uint8_t *wr = DP(const uint8_t, m0 + 4 * m) + (size_t)row * (cols / 32) * 18;
    PDL_START();
    float v = int4_row(wr, DP(const float, xk), cols);
    if (threadIdx.x % 32 == 0) {
        DP(float, m0 + 2 + 4 * m)[row] = v;
    }
}

__global__ void __launch_bounds__(32 * ROWS_PER_BLOCK, 4) k_int4_multi4_r2(const gp_rec *r, const int64_t *e,
                                                                           int xk, int ck, int m0)
{
    int row0 = 2 * (blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / 32);
    const int cols = DI(ck);
    const size_t rb = (size_t)(cols / 32) * 18;
    const float *x = DP(const float, xk);
    int m = 0, rows = 0;
    for (; m < 4; ++m) {
        rows = DP(const uint8_t, m0 + 4 * m) ? DI(m0 + 3 + 4 * m) : 0;
        if (row0 < rows) {
            break;
        }
        row0 -= rows;
    }
    if (m == 4) {
        return;
    }
    PDL_START();
    if (row0 + 1 < rows) {
        const uint8_t *base = DP(const uint8_t, m0 + 4 * m);
        const uint8_t *wr[2] = {base + (size_t)row0 * rb, base + (size_t)(row0 + 1) * rb};
        float v[2];
        int4_rows_p<false, 2, false>(wr, x, cols, v);
        if (threadIdx.x % 32 == 0) {
            float *o = DP(float, m0 + 2 + 4 * m);
            o[row0] = v[0];
            o[row0 + 1] = v[1];
        }
        return;
    }
    /* boundary row: finish row0 of matrix m, then check if a next matrix has row 0 */
    float v0 = int4_row<false, false>(DP(const uint8_t, m0 + 4 * m) + (size_t)row0 * rb, x, cols);
    if (threadIdx.x % 32 == 0) {
        DP(float, m0 + 2 + 4 * m)[row0] = v0;
    }
    for (++m; m < 4; ++m) {
        if (DP(const uint8_t, m0 + 4 * m) && DI(m0 + 3 + 4 * m) > 0) {
            float v1 = int4_row<false, false>(DP(const uint8_t, m0 + 4 * m), x, cols);
            if (threadIdx.x % 32 == 0) {
                DP(float, m0 + 2 + 4 * m)[0] = v1;
            }
            break;
        }
    }
}

/* k_int4_linear with int4_row_s, or with Q4S two rows a warp (int4_rows_sq) (operands as there) */
template <bool Q4S>
__global__ void __launch_bounds__(256) k_int4_linear_s(const gp_rec *r, const int64_t *e, int xk, int wk, int ok,
                                                       int rk, int ck)
{
    extern __shared__ __align__(16) float i4xs[];
    const int rows = DI(rk), cols = DI(ck), nw = blockDim.x / 32;
    /* (the operands once: the stores to out could alias the record, so nvcc read it again for each row) */
    const uint8_t *w = DP(const uint8_t, wk);
    float *out = DP(float, ok);
    int4_stage_x(DP(const float, xk), cols, i4xs);
    __syncthreads();
    const size_t rb = (size_t)(cols / 32) * 18;
    if (Q4S) {
        for (int row = 2 * (blockIdx.x * nw + threadIdx.x / 32); row < rows; row += 2 * gridDim.x * nw) {
            float v0, v1;
            int4_rows_sq(w + (size_t)row * rb, w + (size_t)min(row + 1, rows - 1) * rb, i4xs, cols, &v0, &v1);
            if (threadIdx.x % 32 == 0) {
                out[row] = v0;
                if (row + 1 < rows) {
                    out[row + 1] = v1;
                }
            }
        }
        return;
    }
    for (int row = blockIdx.x * nw + threadIdx.x / 32; row < rows; row += gridDim.x * nw) {
        const float v = int4_row_s(w + (size_t)row * rb, i4xs, cols);
        if (threadIdx.x % 32 == 0) {
            out[row] = v;
        }
    }
}

/* q4s_pack: the rows of an int4 matrix in place into Q4S (int4_blk): a warp a row (rb bytes, a multiple of 4
 * at a multiple of 4: an even count of blocks), the row in shared memory, the words of Q4S from its halves.
 * (A block a row of bytes took ~100 us for an expert's matrix of the 26B on the M4000: 1.6 ms of a step's
 * copies.) */
__global__ void __launch_bounds__(256) k_q4s_pack(uint8_t *w, int cols, int rows)
{
    extern __shared__ __align__(16) uint32_t q4row[];
    const int nb = cols / 32, rw = nb * 18 / 4, lane = threadIdx.x % 32, wp = threadIdx.x / 32;
    const int row = blockIdx.x * (blockDim.x / 32) + wp;
    if (row >= rows) {
        return;
    }
    uint32_t *wr = (uint32_t *)(w + (size_t)row * nb * 18), *sr = q4row + (size_t)wp * rw;
    for (int i = lane; i < rw; i += 32) {
        sr[i] = wr[i];
    }
    __syncwarp();
    const uint16_t *sh = (const uint16_t *)sr;     /* block b at half 9 b: d, then the 8 halves of codes */
    for (int k = lane; k < 4 * nb; k += 32) {
        const int h = 9 * (k / 4) + 1 + 2 * (k % 4);
        wr[k] = (uint32_t)sh[h] | ((uint32_t)sh[h + 1] << 16);
    }
    for (int k = lane; k < nb / 2; k += 32) {
        wr[4 * nb + k] = (uint32_t)sh[18 * k] | ((uint32_t)sh[18 * k + 9] << 16);
    }
}

/* k_q4s_pack on the n bytes of rows of cols values at p (whole rows), on s */
cudaError_t q4s_pack_launch(uint8_t *p, size_t n, int cols, cudaStream_t s)
{
    const size_t rb = (size_t)(cols / 32) * 18, rows = n / rb;
    if (rows == 0) {
        return cudaSuccess;
    }
    size_t nw = (48 * 1024) / rb;
    nw = nw < 1 ? 1 : nw > 8 ? 8 : nw;
    k_q4s_pack<<<(unsigned)((rows + nw - 1) / nw), (unsigned)(32 * nw), nw * rb, s>>>(p, cols, (int)rows);
    return cudaGetLastError();
}
uintptr_t q4s_lo[Q4S_MAX], q4s_hi[Q4S_MAX];
int q4s_n;

/* 1 when the int4 matrix at w is in Q4S */
int q4s_is(const void *w)
{
    const uintptr_t p = (uintptr_t)w;
    int lo = 0, hi = q4s_n;
    while (lo < hi) {
        const int m = (lo + hi) / 2;
        if (q4s_hi[m] <= p) {
            lo = m + 1;
        } else {
            hi = m;
        }
    }
    return lo < q4s_n && q4s_lo[lo] <= p;
}

/* x, w, out, rows, cols, tokens (1). A bfloat16 matrix. One warp for each
 * row. Each lane reads 8 values at a time. cols must be a multiple of 8. */
__global__ void k_bf16_linear(const gp_rec *r, const int64_t *e)
{
    int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int rows = DI(3), cols = DI(4);
    if (row >= rows) {
        return;
    }
    const uint4 *w = (const uint4 *)(DP(const uint16_t, 1) + (size_t)row * cols);
    PDL_START();
    const float *x = DP(const float, 0);
    float sum = 0.f;
    for (int i = lane; i < cols / 8; i += 32) {
        uint4 q = w[i];
        const float *xi = x + i * 8;
        uint32_t u[4] = {q.x, q.y, q.z, q.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            sum += __uint_as_float(u[k] << 16) * xi[2 * k]
                 + __uint_as_float(u[k] & 0xffff0000u) * xi[2 * k + 1];
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        sum += __shfl_xor_sync(RC_FULL_MASK, sum, o);
    }
    if (lane == 0) {
        DP(float, 2)[row] = sum;
    }
}

/* The forms of this unit's template kernels that other units launch (build.py --instances). */
template __global__ void k_int4_linear<false>(gp_rec const*, long const*, int, int, int, int, int);
template __global__ void k_int4_linear<true>(gp_rec const*, long const*, int, int, int, int, int);
template __global__ void k_int4_linear_s<false>(gp_rec const*, long const*, int, int, int, int, int);
template __global__ void k_int4_linear_s<true>(gp_rec const*, long const*, int, int, int, int, int);

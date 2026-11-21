#include "rc_all.cuh"
template <int KS>
__global__ void __launch_bounds__(32 * KS) k_mxx_rows_x2(const uint8_t *w, int cols, const int8_t *xh,
                                                       const int8_t *xl, const float *xs, float *out, int rows)
{
    int grp = blockIdx.x, j = blockIdx.y, nb = cols / 32;
    mxx_group_x2<KS>(w + (size_t)grp * nb * MXX_BB, cols, xh + (size_t)j * cols, xl + (size_t)j * cols,
                     xs + (size_t)j * nb, out + (size_t)j * rows + 16 * grp);
}

template <int R, int NT>
__global__ void __launch_bounds__(256) k_fp8b32_gemv(const uint8_t *w, const uint8_t *sc, int rows, int cols,
                                                    const float *x, int t, float *out, int groups)
{
    int row0 = (blockIdx.x * 8 + threadIdx.x / 32) * R, lane = threadIdx.x % 32;
    if (row0 >= rows) {
        return;
    }
    int nb = cols / 32;
    const uint8_t *wr = w + (size_t)row0 * cols;
    const uint8_t *sr = sc + (size_t)(row0 / 32) * nb;
    const float *xg = x + (size_t)(row0 / (rows / groups)) * cols;
    size_t xstride = (size_t)cols * groups;
    for (int j0 = 0; j0 < t; j0 += NT) {
        int tn = t - j0 < NT ? t - j0 : NT;
        const float *x0 = xg + (size_t)j0 * xstride;
        float acc[R][NT];
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int jj = 0; jj < NT; ++jj) {
                acc[r][jj] = 0.f;
            }
        }
        /* the words of 4 steps of the columns loaded first (16 loads of a lane in
         * flight with R = 4; 8 or 16 steps: no faster), then each step in order */
        int c = 4 * lane;
        for (; c + 384 < cols; c += 512) {
            uint32_t q[4][R];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    q[u][r] = *(const uint32_t *)(wr + (size_t)r * cols + c + 128 * u);
                }
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                fp8_step<R, NT>(q[u], e8m0f(sr[(c + 128 * u) / 32]), x0 + c + 128 * u, xstride, tn, acc);
            }
        }
        for (; c < cols; c += 128) {
            uint32_t q[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                q[r] = *(const uint32_t *)(wr + (size_t)r * cols + c);
            }
            fp8_step<R, NT>(q, e8m0f(sr[c / 32]), x0 + c, xstride, tn, acc);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int jj = 0; jj < NT; ++jj) {
                if (NT == 1 || jj < tn) {
                    float v = acc[r][jj];
                    for (int o = 16; o > 0; o >>= 1) {
                        v += __shfl_xor_sync(RC_FULL_MASK, v, o);
                    }
                    if (lane == 0) {
                        out[(size_t)(j0 + jj) * rows + row0 + r] = v;
                    }
                }
            }
        }
    }
}
__global__ void __launch_bounds__(128) k_fp8b32_tc(const uint8_t *w, const uint8_t *sc, int rows, int cols,
                                                  const float *x, int t, float *out, int groups)
{
    __shared__ float tab[256];
    __shared__ float ws[F8T_BM][33];
    __shared__ float xh[F8T_BN][33], xl[F8T_BN][33];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        tab[i] = e4m3f((uint32_t)i);
    }
    int r0 = blockIdx.x * F8T_BM, n0 = blockIdx.y * F8T_BN;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, c = lane % 4;
    int nb = cols / 32, rg = rows / groups;
    const float *xg = x + (size_t)(r0 / rg) * cols;
    size_t xstride = (size_t)cols * groups;
    float acc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[nt][i] = 0.f;
        }
    }
    const uint8_t *srow = sc + (size_t)((r0 + 16 * warp) / 32) * nb;
    for (int b = 0; b < nb; ++b) {
        __syncthreads();
        {
            int rr = threadIdx.x / 2, half = threadIdx.x % 2;
            uint4 q = make_uint4(0, 0, 0, 0);
            if (r0 + rr < rows) {
                q = *(const uint4 *)(w + (size_t)(r0 + rr) * cols + 32 * b + 16 * half);
            }
            uint32_t wv[4] = {q.x, q.y, q.z, q.w};
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                ws[rr][16 * half + i] = tab[(wv[i / 4] >> (8 * (i % 4))) & 255];
            }
        }
        for (int i = threadIdx.x; i < F8T_BN * 32; i += blockDim.x) {
            int tk = i / 32, kk = i % 32;
            float v = n0 + tk < t ? xg[(size_t)(n0 + tk) * xstride + 32 * b + kk] : 0.f;
            float hi = __uint_as_float(__float_as_uint(v) & 0xffffe000u);
            xh[tk][kk] = hi;
            xl[tk][kk] = v - hi;
        }
        __syncthreads();
        float part[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                part[nt][i] = 0.f;
            }
        }
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
            int rw = 16 * warp + g;
            uint32_t a[4] = {__float_as_uint(ws[rw][ks + c]), __float_as_uint(ws[rw + 8][ks + c]),
                             __float_as_uint(ws[rw][ks + c + 4]), __float_as_uint(ws[rw + 8][ks + c + 4])};
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t bh[2] = {__float_as_uint(xh[8 * nt + g][ks + c]), __float_as_uint(xh[8 * nt + g][ks + c + 4])};
                uint32_t bl[2] = {__float_as_uint(xl[8 * nt + g][ks + c]), __float_as_uint(xl[8 * nt + g][ks + c + 4])};
                mma1688_tf32(part[nt], a, bh);
                mma1688_tf32(part[nt], a, bl);
            }
        }
        float s = e8m0f(srow[b]);
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[nt][i] = fmaf(part[nt][i], s, acc[nt][i]);
            }
        }
    }
    int row = r0 + 16 * warp + g;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        int tk = n0 + 8 * nt + 2 * c;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int rr = row + (i >= 2 ? 8 : 0), tt = tk + (i & 1);
            if (rr < rows && tt < t) {
                out[(size_t)tt * rows + rr] = acc[nt][i];
            }
        }
    }
}

/* The forms of this unit's template kernels that other units launch (build.py --instances). */
template __global__ void k_fp8b32_gemv<1, 1>(unsigned char const*, unsigned char const*, int, int, float const*, int, float*, int);
template __global__ void k_fp8b32_gemv<1, 2>(unsigned char const*, unsigned char const*, int, int, float const*, int, float*, int);
template __global__ void k_fp8b32_gemv<1, 4>(unsigned char const*, unsigned char const*, int, int, float const*, int, float*, int);
template __global__ void k_fp8b32_gemv<1, 8>(unsigned char const*, unsigned char const*, int, int, float const*, int, float*, int);
template __global__ void k_fp8b32_gemv<2, 2>(unsigned char const*, unsigned char const*, int, int, float const*, int, float*, int);
template __global__ void k_fp8b32_gemv<2, 4>(unsigned char const*, unsigned char const*, int, int, float const*, int, float*, int);
template __global__ void k_fp8b32_gemv<2, 8>(unsigned char const*, unsigned char const*, int, int, float const*, int, float*, int);
template __global__ void k_fp8b32_gemv<4, 2>(unsigned char const*, unsigned char const*, int, int, float const*, int, float*, int);
template __global__ void k_fp8b32_gemv<4, 4>(unsigned char const*, unsigned char const*, int, int, float const*, int, float*, int);
template __global__ void k_fp8b32_gemv<4, 8>(unsigned char const*, unsigned char const*, int, int, float const*, int, float*, int);
template __global__ void k_mxx_rows_x2<8>(unsigned char const*, int, signed char const*, signed char const*, float const*, float*, int);

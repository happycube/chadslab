#include "rc_all.cuh"
/* KQ_BF12 rows (n rows of cols values) to bfloat16 rows in dst: a thread
 * for each 16 values. */
__global__ void k_bf12_to_bf16(const uint8_t *w, int n, int cols, uint16_t *dst)
{
    PDL_START();
    int per = cols / 16;
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)n * per) {
        return;
    }
    int64_t row = i / per;
    int c = (int)(i % per) * 16;
    uint32_t b[16];
    kq_bf12_bits<16>(w + (size_t)row * kq_row_bytes(KQ_BF12, cols), cols, c, b);
    uint4 *o = (uint4 *)(dst + (size_t)row * cols + c);
    o[0] = make_uint4(b[0] | b[1] << 16, b[2] | b[3] << 16, b[4] | b[5] << 16, b[6] | b[7] << 16);
    o[1] = make_uint4(b[8] | b[9] << 16, b[10] | b[11] << 16, b[12] | b[13] << 16, b[14] | b[15] << 16);
}

/* As gg_gemm_bf16 for KQ_BF12 rows: k_gemm_bf16_tc<X2, 1> (bf12_fused_on),
 * else chunks of rows (at most w16_n values, a multiple of T2N rows) to
 * bfloat16 rows in the scratch w16 (k_bf12_to_bf16), then gg_gemm_bf16 (x
 * converted for the first chunk only). x1: x as one bfloat16 plane (the
 * program's x1); an X1 product of BF12_CHUNK_T tokens or more takes the chunks
 * also when fused: the fused kernel decodes each group again in each tile of
 * tokens (33 times for 4128 tokens), the chunks once: the same bits, less
 * work (the 3090 is held at its power limit: a 6B DiT's call 2.12 -> 2.00
 * s). */
void gg_gemm_bf12(const float *x, size_t ldx, const int *xrow0, const uint8_t *w, float *out,
                         size_t ldo, const int *orow0, int t, int rows, int cols, uint16_t *xb,
                         uint16_t *w16, size_t w16_n, cudaStream_t s, int x1)
{
    int chunk = x1 && t >= BF12_CHUNK_T && w16 != NULL && w16_n >= (size_t)cols;
    if (bf12_fused_on() && !chunk) {
        gg_gemm_bf16(x, ldx, xrow0, (const uint16_t *)w, out, ldo, orow0, t, rows, cols, xb, s, 1, x1);
        return;
    }
    int step = (int)(w16_n / (size_t)cols);
    step = step >= T2N ? step / T2N * T2N : step;
    size_t rb = kq_row_bytes(KQ_BF12, cols);
    for (int r0 = 0; r0 < rows; r0 += step) {
        int n = rows - r0 < step ? rows - r0 : step;
        k_bf12_to_bf16<<<(unsigned)(((int64_t)n * (cols / 16) + 255) / 256), 256, 0, s>>>(
            w + (size_t)r0 * rb, n, cols, w16);
        gg_gemm_bf16(x, ldx, xrow0, w16, out + r0, ldo, orow0, t, n, cols, xb, s, 0, x1, r0 > 0);
    }
}

int bf16_nt_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RECLANK_GPU_BF16_NT");
        on = !(v && v[0] == '0');
    }
    return on;
}

/* GP_KQ_LINEAR of a KQ_BF16, KQ_BF12 or KQ_F32 matrix for 2 to NT tokens (as k_kq_linear). */
template <int NT>
__global__ void k_kq_linear_bf16(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    int row = blockIdx.x * KQ_RPB + threadIdx.x / 32;
    int rows = DI(6), cols = DI(7), t = DI(8);
    if (row >= rows) {
        return;
    }
    float res[NT];
    kq_row_bf16_nt<NT>(DI(5), DP(const uint8_t, 4) + (size_t)row * kq_row_bytes(DI(5), cols),
                       DP(const float, 3), cols, t, 0, 1, res);
    if (threadIdx.x % 32 == 0) {
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            if (j < t) {
                DP(float, 9)[(size_t)j * rows + row] = res[j];
            }
        }
    }
}

/* As k_kq_linear_split (KQ_SPLIT warps for each row) for 2 to NT tokens. */
template <int NT>
__global__ void __launch_bounds__(32 * KQ_SPLIT) k_kq_linear_split_bf16(const gp_rec *r,
                                                                        const int64_t *e)
{
    PDL_START();
    __shared__ float red[KQ_SPLIT][NT];
    int row = blockIdx.x, w = threadIdx.x / 32;
    int rows = DI(6), cols = DI(7), t = DI(8);
    float res[NT];
    kq_row_bf16_nt<NT>(DI(5), DP(const uint8_t, 4) + (size_t)row * kq_row_bytes(DI(5), cols),
                       DP(const float, 3), cols, t, w, KQ_SPLIT, res);
    if (threadIdx.x % 32 == 0) {
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            red[w][j] = res[j];
        }
    }
    __syncthreads();
    if (threadIdx.x < t) {
        float sm = 0.f;
        #pragma unroll
        for (int k = 0; k < KQ_SPLIT; ++k) {
            sm += red[k][threadIdx.x];
        }
        DP(float, 9)[(size_t)threadIdx.x * rows + row] = sm;
    }
}
template <int NT>
__global__ void __launch_bounds__(32 * KQ_RPB, NT == 1 ? BF12_MINB : 1) k_kq_linear_bf12(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    int row = blockIdx.x * KQ_RPB + threadIdx.x / 32;
    int rows = DI(6), cols = DI(7), t = DI(8);
    if (row >= rows) {
        return;
    }
    float sum[NT];
    #pragma unroll
    for (int j = 0; j < NT; ++j) {
        sum[j] = 0.f;
    }
    kq_bf12_row<NT>(DP(const uint8_t, 4) + (size_t)row * kq_row_bytes(KQ_BF12, cols), DP(const float, 3),
                    cols, t, 0, 1, sum);
    #pragma unroll
    for (int j = 0; j < NT; ++j) {
        float v = sum[j];
        for (int o = 16; o > 0; o >>= 1) {
            v += __shfl_xor_sync(RC_FULL_MASK, v, o);
        }
        if (threadIdx.x % 32 == 0 && j < t) {
            DP(float, 9)[(size_t)j * rows + row] = v;
        }
    }
}

/* k_kq_linear_bf12 of n consecutive GP_KQ_LINEAR records in one launch (the runner's batch of a visit's
 * products: independent, each its own x, matrix and out): block b is block b - (the blocks of the records
 * before) of record k. Each row is k_kq_linear_bf12<NT>'s: the same bits. */
template <int NT>
__global__ void __launch_bounds__(32 * KQ_RPB, NT == 1 ? BF12_MINB : 1) k_kq_linear_bf12_n(const gp_rec *r0,
                                                                                          const int64_t *e, int n)
{
    PDL_START();
    int b = blockIdx.x;
    const gp_rec *r = r0;
    for (int k = 0; k < n; ++k) {
        const int nb = (int)((di(r0 + k, e, 6) + KQ_RPB - 1) / KQ_RPB);
        if (b < nb) {
            r = r0 + k;
            break;
        }
        b -= nb;
    }
    int row = b * KQ_RPB + threadIdx.x / 32;
    int rows = DI(6), cols = DI(7), t = DI(8);
    if (row >= rows) {
        return;
    }
    float sum[NT];
    #pragma unroll
    for (int j = 0; j < NT; ++j) {
        sum[j] = 0.f;
    }
    kq_bf12_row<NT>(DP(const uint8_t, 4) + (size_t)row * kq_row_bytes(KQ_BF12, cols), DP(const float, 3),
                    cols, t, 0, 1, sum);
    #pragma unroll
    for (int j = 0; j < NT; ++j) {
        float v = sum[j];
        for (int o = 16; o > 0; o >>= 1) {
            v += __shfl_xor_sync(RC_FULL_MASK, v, o);
        }
        if (threadIdx.x % 32 == 0 && j < t) {
            DP(float, 9)[(size_t)j * rows + row] = v;
        }
    }
}

/* k_kq_linear_bf12 for 2 to NT tokens on R rows a warp: the words of the R rows decoded, then each
 * token's 16 values of x loaded once for the R rows (k_kq_linear_bf12<NT> reads x again for each row:
 * 8 tokens are 160 KB, more than an SM's L1, so every row read them from L2: 0.75 ms more a token on
 * DeepSeek V4.1's head of 129280 x 5120). Each row and token gets the operations of kq_bf12_row in
 * its order: the bits of a token alone (k_kq_linear_bf12<1>, a verify group's rows those of a step). */
template <int NT, int R>
__global__ void __launch_bounds__(32 * KQ_RPB, 1) k_kq_linear_bf12_r(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    int row0 = (blockIdx.x * KQ_RPB + threadIdx.x / 32) * R;
    int rows = DI(6), cols = DI(7), t = DI(8);
    if (row0 >= rows) {
        return;
    }
    const size_t rb = kq_row_bytes(KQ_BF12, cols);
    const uint8_t *w0 = DP(const uint8_t, 4);
    const float *x = DP(const float, 3);
    int lane = threadIdx.x % 32, h = lane & 1;
    float sum[R][NT];
    #pragma unroll
    for (int q = 0; q < R; ++q) {
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            sum[q][j] = 0.f;
        }
    }
    const uint8_t *wr[R];
    #pragma unroll
    for (int q = 0; q < R; ++q) {
        wr[q] = w0 + (size_t)(row0 + q < rows ? row0 + q : row0) * rb;
    }
    for (int c = 16 * lane; c < cols; c += 512) {
        uint4 L[R], H[R];
        int E[R];
        #pragma unroll
        for (int q = 0; q < R; ++q) {
            L[q] = *(const uint4 *)(wr[q] + c);
            H[q] = *(const uint4 *)(wr[q] + cols + 16 * (c >> 5));
            E[q] = wr[q][cols + cols / 2 + (c >> 5)];
        }
        float wv[R][16];
        #pragma unroll
        for (int q = 0; q < R; ++q) {
            uint32_t pw[8];
            kq_bf12_dec16(L[q], H[q], E[q], h, pw);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                wv[q][2 * i] = __uint_as_float(pw[i] << 16);
                wv[q][2 * i + 1] = __uint_as_float(pw[i] & 0xffff0000u);
            }
        }
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            if (j < t) {
                const float4 *x4 = (const float4 *)(x + (size_t)j * cols + c);
                float4 a[4] = {x4[0], x4[1], x4[2], x4[3]};
                #pragma unroll
                for (int q = 0; q < R; ++q) {
                    float sv = sum[q][j];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        sv = fmaf(wv[q][4 * i], a[i].x, sv);
                        sv = fmaf(wv[q][4 * i + 1], a[i].y, sv);
                        sv = fmaf(wv[q][4 * i + 2], a[i].z, sv);
                        sv = fmaf(wv[q][4 * i + 3], a[i].w, sv);
                    }
                    sum[q][j] = sv;
                }
            }
        }
    }
    #pragma unroll
    for (int q = 0; q < R; ++q) {
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            float v = sum[q][j];
            for (int o = 16; o > 0; o >>= 1) {
                v += __shfl_xor_sync(RC_FULL_MASK, v, o);
            }
            if (threadIdx.x % 32 == 0 && j < t && row0 + q < rows) {
                DP(float, 9)[(size_t)j * rows + row0 + q] = v;
            }
        }
    }
}

/* The forms of this unit's template kernels that other units launch (build.py --instances). */
template __global__ void k_kq_linear_bf12<1>(gp_rec const*, long const*);
template __global__ void k_kq_linear_bf12<2>(gp_rec const*, long const*);
template __global__ void k_kq_linear_bf12<4>(gp_rec const*, long const*);
template __global__ void k_kq_linear_bf12<8>(gp_rec const*, long const*);
template __global__ void k_kq_linear_bf12_n<1>(gp_rec const*, long const*, int);
template __global__ void k_kq_linear_bf12_n<2>(gp_rec const*, long const*, int);
template __global__ void k_kq_linear_bf12_n<4>(gp_rec const*, long const*, int);
template __global__ void k_kq_linear_bf12_n<8>(gp_rec const*, long const*, int);
template __global__ void k_kq_linear_bf12_r<2, 4>(gp_rec const*, long const*);
template __global__ void k_kq_linear_bf12_r<4, 4>(gp_rec const*, long const*);
template __global__ void k_kq_linear_bf12_r<8, 4>(gp_rec const*, long const*);
template __global__ void k_kq_linear_bf16<2>(gp_rec const*, long const*);
template __global__ void k_kq_linear_bf16<4>(gp_rec const*, long const*);
template __global__ void k_kq_linear_bf16<8>(gp_rec const*, long const*);
template __global__ void k_kq_linear_split_bf16<4>(gp_rec const*, long const*);
template __global__ void k_kq_linear_split_bf16<8>(gp_rec const*, long const*);

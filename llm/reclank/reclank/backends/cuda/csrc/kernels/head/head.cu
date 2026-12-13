#include "rc_all.cuh"
/* NX 0: nx rows, up to HEAD_MAX. NX 1: one row (the decode step); the
 * compiler then keeps one sum and unrolls the loops. */
template <int NX>
__global__ void k_q6k_head(const uint8_t *w, const float *x, float *out, int rows, int cols,
                           float cap, int nx)
{
    constexpr int NS = NX ? NX : HEAD_MAX;
    if (NX) {
        nx = NX;
    }
    PDL_START();
    int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / 32;
    int l = threadIdx.x % 32;
    if (row >= rows) {
        return;
    }
    int nb = cols / 256;
    const uint8_t *wr = w + (size_t)row * nb * 210;
    float sum[NS];
    for (int k = 0; k < NS; ++k) {
        sum[k] = 0.f;
    }
    #pragma unroll 2
    for (int b = 0; b < nb; ++b) {
        const uint8_t *ql = wr + (size_t)b * 210;
        const uint8_t *qh = ql + 128;
        const int8_t *sc = (const int8_t *)(ql + 192);
        float d = __half2float(__ushort_as_half((uint16_t)(ql[208] | (ql[209] << 8))));
        float wv[8];
        int idx[8];
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            int a = ql[64 * n + l], bq = ql[64 * n + l + 32], hq = qh[32 * n + l];
            int is = 8 * n + l / 16;
            wv[4 * n + 0] = d * (float)sc[is + 0] * q6v(((a & 15) | ((hq & 3) << 4)));
            wv[4 * n + 1] = d * (float)sc[is + 2] * q6v(((bq & 15) | (((hq >> 2) & 3) << 4)));
            wv[4 * n + 2] = d * (float)sc[is + 4] * q6v(((a >> 4) | (((hq >> 4) & 3) << 4)));
            wv[4 * n + 3] = d * (float)sc[is + 6] * q6v(((bq >> 4) | (((hq >> 6) & 3) << 4)));
            idx[4 * n + 0] = b * 256 + 128 * n + l;
            idx[4 * n + 1] = idx[4 * n + 0] + 32;
            idx[4 * n + 2] = idx[4 * n + 0] + 64;
            idx[4 * n + 3] = idx[4 * n + 0] + 96;
        }
        for (int k = 0; k < NS; ++k) {
            if (k < nx) {
                const float *xk = x + (size_t)k * cols;
                float acc = 0.f;
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    acc += wv[u] * kq_ldca(xk + idx[u]);
                }
                sum[k] += acc;
            }
        }
    }
    for (int k = 0; k < NS; ++k) {
        if (k < nx) {
            float v = sum[k];
            for (int o = 16; o > 0; o >>= 1) {
                v += __shfl_xor_sync(RC_FULL_MASK, v, o);
            }
            if (l == 0) {
                out[(size_t)k * rows + row] = cap > 0.f ? cap * tanhf(v / cap) : v;
            }
        }
    }
}

/* k_q6k_head for rows of NB blocks: the warp first copies its row to shared
 * memory with 16-byte loads (the 16-byte span of the head that holds it: a row
 * of 11 blocks, the 26B's 2310 bytes, starts anywhere in a span; the span past
 * the last row stays in the allocation of the head, a cudaMalloc), then each
 * lane does the work of k_q6k_head from there, in the same order (the same
 * bits). The byte loads of k_q6k_head read the 417 MB head of Qwen3.6 at 68
 * GB/s on the GTX 1070 (6.1 ms a step); staged, 174 GB/s (2.4 ms). */
template <int NX, int NB>
__global__ void __launch_bounds__(32 * ROWS_PER_BLOCK) k_q6k_head_s(const uint8_t *w, const float *x,
                                                                   float *out, int rows, int cols,
                                                                   float cap, int nx)
{
    constexpr int NS = NX ? NX : HEAD_MAX;
    constexpr int RB = NB * 210, NV = RB / 16 + 2, PER = (NV + 31) / 32;
    __shared__ __align__(16) uint8_t sm[ROWS_PER_BLOCK][NV * 16];
    if (NX) {
        nx = NX;
    }
    PDL_START();
    int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / 32;
    int l = threadIdx.x % 32;
    if (row >= rows) {
        return;
    }
    size_t start = (size_t)row * RB, a0 = start & ~(size_t)15;
    int off = (int)(start - a0), nv = (off + RB + 15) / 16;
    uint8_t *buf = sm[threadIdx.x / 32];
    const uint4 *src = (const uint4 *)(w + a0);
    #pragma unroll
    for (int p = 0; p < PER; ++p) {
        int i = l + 32 * p;
        if (i < nv) {
#if KQ_PASCAL_LD
            ((uint4 *)buf)[i] = kq_ldcg(src + i);
#else
            ((uint4 *)buf)[i] = __ldg(src + i);
#endif
        }
    }
    const uint8_t *wr = buf + off;
    __syncwarp();
    float sum[NS];
    for (int k = 0; k < NS; ++k) {
        sum[k] = 0.f;
    }
    #pragma unroll 2
    for (int b = 0; b < NB; ++b) {
        const uint8_t *ql = wr + b * 210;
        const uint8_t *qh = ql + 128;
        const int8_t *sc = (const int8_t *)(ql + 192);
        float d = __half2float(__ushort_as_half((uint16_t)(ql[208] | (ql[209] << 8))));
        float wv[8];
        int idx[8];
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            int a = ql[64 * n + l], bq = ql[64 * n + l + 32], hq = qh[32 * n + l];
            int is = 8 * n + l / 16;
            wv[4 * n + 0] = d * (float)sc[is + 0] * q6v(((a & 15) | ((hq & 3) << 4)));
            wv[4 * n + 1] = d * (float)sc[is + 2] * q6v(((bq & 15) | (((hq >> 2) & 3) << 4)));
            wv[4 * n + 2] = d * (float)sc[is + 4] * q6v(((a >> 4) | (((hq >> 4) & 3) << 4)));
            wv[4 * n + 3] = d * (float)sc[is + 6] * q6v(((bq >> 4) | (((hq >> 6) & 3) << 4)));
            idx[4 * n + 0] = b * 256 + 128 * n + l;
            idx[4 * n + 1] = idx[4 * n + 0] + 32;
            idx[4 * n + 2] = idx[4 * n + 0] + 64;
            idx[4 * n + 3] = idx[4 * n + 0] + 96;
        }
        for (int k = 0; k < NS; ++k) {
            if (k < nx) {
                const float *xk = x + (size_t)k * cols;
                float acc = 0.f;
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    acc += wv[u] * kq_ldca(xk + idx[u]);
                }
                sum[k] += acc;
            }
        }
    }
    for (int k = 0; k < NS; ++k) {
        if (k < nx) {
            float v = sum[k];
            for (int o = 16; o > 0; o >>= 1) {
                v += __shfl_xor_sync(RC_FULL_MASK, v, o);
            }
            if (l == 0) {
                out[(size_t)k * rows + row] = cap > 0.f ? cap * tanhf(v / cap) : v;
            }
        }
    }
}

/* The Q6_K head in Q6R rows (gpu35 q6r_rows: the same values; a row of nb blocks is lo, nb x 128 bytes, values 2j
 * and 2j + 1 the nibbles of byte j; hi, nb x 64, values 4j .. 4j + 3 the 2-bit pairs of byte j; the nb x 16 scales,
 * a scale a 16 values; the nb float16 d's). A warp for RW rows, lane l for values 8 l .. 8 l + 7 of each block
 * (one 4-byte and one 2-byte load); each block's values of the RW rows first, then the rows of x one at a time
 * through the cache (x is not held for all of them: 134 -> 110 registers at RW 4, 2 blocks an SM in place of 1).
 * The head of Qwen3.8-27B (5120 columns) on the 3090 at 220 W, 1 / 4 / 5 / 7 / 8 rows of x: 3.0 / 3.4 / 3.7 / 4.4 /
 * 4.8 ms (x held: 3.0 / 5.3 / 5.5 / 6.1 / 6.4; k_q6k_head 4.4 / 7.6 / - / - / 10.9). Each row's sums have one order
 * for any NX, nx and RW (a verify group's rows get the bits of the steps). NX 0: nx up to 8. */
template <int RW, int NX>
__global__ void __launch_bounds__(256) k_q6r_head(const uint8_t *w, const float *x, float *out, int rows, int cols,
                                                  float cap, int nx)
{
    constexpr int NS = NX ? NX : 8;
    if (NX) {
        nx = NX;
    }
    PDL_START();
    const int nb = cols / 256, l = threadIdx.x % 32;
    const int row0 = (blockIdx.x * 8 + threadIdx.x / 32) * RW;
    const size_t rb = (size_t)nb * 210;
    float sum[RW][NS];
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        #pragma unroll
        for (int k = 0; k < NS; ++k) {
            sum[r][k] = 0.f;
        }
    }
    for (int b = 0; b < nb; ++b) {
        float wv[RW][8];
        #pragma unroll
        for (int r = 0; r < RW; ++r) {
            /* (a row past the end reads the last; its sums are not written) */
            const uint8_t *wr = w + (size_t)min(row0 + r, rows - 1) * rb;
            const uint32_t lo = __ldg((const uint32_t *)(wr + 128 * b + 4 * l));
            const uint32_t hi = __ldg((const uint16_t *)(wr + (size_t)nb * 128 + 64 * b + 2 * l));
            const float s = (float)(int8_t)__ldg(wr + (size_t)nb * 192 + 16 * b + l / 2);
            const float d = __half2float(__ushort_as_half(__ldg((const uint16_t *)(wr + (size_t)nb * 208 + 2 * b))));
            const float ds = d * s;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                wv[r][u] = ds * q6v((int)(((lo >> (4 * u)) & 15) | (((hi >> (2 * u)) & 3) << 4)));
            }
        }
        #pragma unroll
        for (int k = 0; k < NS; ++k) {
            if (k < nx) {
                const float4 *xp = (const float4 *)(x + (size_t)k * cols + 256 * b + 8 * l);
                const float4 p = __ldg(xp), q = __ldg(xp + 1);
                const float xv[8] = {p.x, p.y, p.z, p.w, q.x, q.y, q.z, q.w};
                #pragma unroll
                for (int r = 0; r < RW; ++r) {
                    float acc = 0.f;
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        acc += wv[r][u] * xv[u];
                    }
                    sum[r][k] += acc;
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int row = row0 + r;
        #pragma unroll
        for (int k = 0; k < NS; ++k) {
            if (k < nx) {
                float v = sum[r][k];
                for (int o = 16; o > 0; o >>= 1) {
                    v += __shfl_xor_sync(RC_FULL_MASK, v, o);
                }
                if (l == 0 && row < rows) {
                    out[(size_t)k * rows + row] = cap > 0.f ? cap * tanhf(v / cap) : v;
                }
            }
        }
    }
}

/* x rows to int8 for k_q6r_head_x8: groups of 32 values, a scale a group (max |x| / 127), a warp a group. */
__global__ void __launch_bounds__(256) k_q6r_qx(const float *x, int8_t *xq, float *xs, int n)
{
    PDL_START();
    const int g = blockIdx.x * 8 + threadIdx.x / 32, l = threadIdx.x % 32;
    if (g >= n / 32) {
        return;
    }
    const float v = x[(size_t)g * 32 + l];
    float m = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(RC_FULL_MASK, m, o));
    }
    const float sc = m / 127.f;
    xq[(size_t)g * 32 + l] = (int8_t)(sc > 0.f ? __float2int_rn(v / sc) : 0);
    if (l == 0) {
        xs[g] = sc;
    }
}

/* A drafter's head (DFlash 2's candidates, DSpark's drafts: their logits choose drafts only, the verify takes
 * k_q6r_head) on Q6R rows and int8 x (k_q6r_qx): lane l the values 8 l .. 8 l + 7 of each block (4 lanes a group
 * of x), the 6-bit values as int8 (q - 32), two dp4a a row of x, times d s and the scale of x. RW rows a warp, at
 * most 8 rows of x. The head of Qwen3.8-27B on the 3090 at 220 W, 7 / 8 rows of x (with k_q6r_qx): 3.6 / 3.8 ms
 * (k_q6r_head 4.4 / 4.8); against its logits: the largest difference 0.035 (of 5.4), the same top 16 in 98%. */
template <int RW>
__global__ void __launch_bounds__(256) k_q6r_head_x8(const uint8_t *w, const int8_t *xq, const float *xs, float *out,
                                                    int rows, int cols, int nx)
{
    PDL_START();
    const int nb = cols / 256, l = threadIdx.x % 32;
    const int row0 = (blockIdx.x * 8 + threadIdx.x / 32) * RW;
    const size_t rb = (size_t)nb * 210;
    float sum[RW][8];
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            sum[r][k] = 0.f;
        }
    }
    for (int b = 0; b < nb; ++b) {
        int wa[RW], wb[RW];
        float ds[RW];
        #pragma unroll
        for (int r = 0; r < RW; ++r) {
            const uint8_t *wr = w + (size_t)min(row0 + r, rows - 1) * rb;
            const uint32_t lo = __ldg((const uint32_t *)(wr + 128 * b + 4 * l));
            const uint32_t hi = __ldg((const uint16_t *)(wr + (size_t)nb * 128 + 64 * b + 2 * l));
            const float s = (float)(int8_t)__ldg(wr + (size_t)nb * 192 + 16 * b + l / 2);
            ds[r] = __half2float(__ushort_as_half(__ldg((const uint16_t *)(wr + (size_t)nb * 208 + 2 * b)))) * s;
            uint32_t a = 0, c = 0;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                a |= (((lo >> (4 * u)) & 15) | (((hi >> (2 * u)) & 3) << 4)) << (8 * u);
                c |= (((lo >> (4 * u + 16)) & 15) | (((hi >> (2 * u + 8)) & 3) << 4)) << (8 * u);
            }
            wa[r] = (int)__vsub4(a, 0x20202020u);
            wb[r] = (int)__vsub4(c, 0x20202020u);
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < nx) {
                const int2 xv = __ldg((const int2 *)(xq + (size_t)k * cols + 256 * b + 8 * l));
                const float sx = __ldg(xs + (size_t)k * (cols / 32) + 8 * b + l / 4);
                #pragma unroll
                for (int r = 0; r < RW; ++r) {
                    const int d = rc_dp4a(wb[r], xv.y, rc_dp4a(wa[r], xv.x, 0));
                    sum[r][k] += ds[r] * sx * (float)d;
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int row = row0 + r;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < nx) {
                float v = sum[r][k];
                for (int o = 16; o > 0; o >>= 1) {
                    v += __shfl_xor_sync(RC_FULL_MASK, v, o);
                }
                if (l == 0 && row < rows) {
                    out[(size_t)k * rows + row] = v;
                }
            }
        }
    }
}

/* k_q6k_head_s for a GPU without dp4a (Maxwell), the row staged as there: lane L takes 8 adjacent values
 * of each block, y[128 n + 32 j + l0 + u] for u < 8 (n = L / 16, j = L / 4 % 4, l0 = 8 (L % 4)), which
 * have one scale; their 6 bits 4 a word by masks (the low or high nibbles of 4 bytes of ql, 2 bits of 4
 * bytes of qh), each value by q6m (no shift, no conversion), x by 2 float4. k_q6k_head_s took a conversion
 * of the scale and two products a value and 14 byte loads for 8 (the Quadro M4000: the head of the 26B, 8.6
 * ms a step, 70 GB/s). The sums are in an order of their own; the steps and the verify groups take this
 * kernel alike. */
template <int NX, int NB>
__global__ void __launch_bounds__(32 * ROWS_PER_BLOCK) k_q6k_head_m(const uint8_t *w, const float *x,
                                                                   float *out, int rows, int cols,
                                                                   float cap, int nx)
{
    constexpr int NS = NX ? NX : HEAD_MAX;
    constexpr int RB = NB * 210, NV = RB / 16 + 2, PER = (NV + 31) / 32;
    __shared__ __align__(16) uint8_t sm[ROWS_PER_BLOCK][NV * 16];
    if (NX) {
        nx = NX;
    }
    PDL_START();
    int row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / 32;
    int l = threadIdx.x % 32;
    if (row >= rows) {
        return;
    }
    size_t start = (size_t)row * RB, a0 = start & ~(size_t)15;
    int off = (int)(start - a0), nv = (off + RB + 15) / 16;
    uint8_t *buf = sm[threadIdx.x / 32];
    const uint4 *src = (const uint4 *)(w + a0);
    #pragma unroll
    for (int p = 0; p < PER; ++p) {
        int i = l + 32 * p;
        if (i < nv) {
#if KQ_PASCAL_LD
            ((uint4 *)buf)[i] = kq_ldcg(src + i);
#else
            ((uint4 *)buf)[i] = __ldg(src + i);
#endif
        }
    }
    const uint8_t *wr = buf + off;
    __syncwarp();
    const int n = l >> 4, j = (l >> 2) & 3, l0 = 8 * (l & 3);
    const int oql = 64 * n + 32 * (j & 1) + l0, oqh = 128 + 32 * n + l0, osc = 192 + 8 * n + l0 / 16 + 2 * j;
    const int shl = j >= 2 ? 4 : 0, shh = 2 * j, ox = 128 * n + 32 * j + l0;
    float sum[NS];
    for (int k = 0; k < NS; ++k) {
        sum[k] = 0.f;
    }
    #pragma unroll 2
    for (int b = 0; b < NB; ++b) {
        const uint8_t *bp = wr + b * 210;      /* (an even address: 2-byte loads) */
        const uint16_t *pl = (const uint16_t *)(bp + oql), *ph = (const uint16_t *)(bp + oqh);
        const uint32_t wl0 = (uint32_t)pl[0] | ((uint32_t)pl[1] << 16), wl1 = (uint32_t)pl[2] | ((uint32_t)pl[3] << 16);
        const uint32_t wh0 = (uint32_t)ph[0] | ((uint32_t)ph[1] << 16), wh1 = (uint32_t)ph[2] | ((uint32_t)ph[3] << 16);
        const uint32_t c0 = ((wl0 >> shl) & 0x0F0F0F0Fu) | (((wh0 >> shh) & 0x03030303u) << 4);
        const uint32_t c1 = ((wl1 >> shl) & 0x0F0F0F0Fu) | (((wh1 >> shh) & 0x03030303u) << 4);
        const uint32_t h0 = c0 >> 8, h1 = c1 >> 8;
        const float d = __half2float(__ushort_as_half(*(const uint16_t *)(bp + 208)));
        const float ds = d * (__uint_as_float(((uint32_t)bp[osc] ^ 0x80u) | 0x4B000000u) - 8388736.f);
        const float v[8] = {q6m<0>(c0, h0), q6m<1>(c0, h0), q6m<2>(c0, h0), q6m<3>(c0, h0),
                            q6m<0>(c1, h1), q6m<1>(c1, h1), q6m<2>(c1, h1), q6m<3>(c1, h1)};
        for (int k = 0; k < NS; ++k) {
            if (k < nx) {
                const float4 *x4 = (const float4 *)(x + (size_t)k * cols + 256 * b + ox);
                const float4 xa = x4[0], xb = x4[1];
                float acc = v[0] * xa.x;
                acc = fmaf(v[1], xa.y, acc);
                acc = fmaf(v[2], xa.z, acc);
                acc = fmaf(v[3], xa.w, acc);
                acc = fmaf(v[4], xb.x, acc);
                acc = fmaf(v[5], xb.y, acc);
                acc = fmaf(v[6], xb.z, acc);
                acc = fmaf(v[7], xb.w, acc);
                sum[k] = fmaf(ds, acc, sum[k]);
            }
        }
    }
    for (int k = 0; k < NS; ++k) {
        if (k < nx) {
            float v = sum[k];
            for (int o = 16; o > 0; o >>= 1) {
                v += __shfl_xor_sync(RC_FULL_MASK, v, o);
            }
            if (l == 0) {
                out[(size_t)k * rows + row] = cap > 0.f ? cap * tanhf(v / cap) : v;
            }
        }
    }
}

/* k_q6k_head_m of one token, the lanes and the sums as there: a warp loops over rows (a grid of a few blocks
 * an SM), the lane's 8 NB values of x in registers for all of them (each row read x again, 11 KB from L1: 2.9
 * GB of a step of the 26B), the 16-byte loads of the next row in registers while this one works. */
template <int NB>
__global__ void __launch_bounds__(32 * ROWS_PER_BLOCK) k_q6k_head_m1(const uint8_t *w, const float *x,
                                                                    float *out, int rows, float cap)
{
    constexpr int RB = NB * 210, NV = RB / 16 + 2, PER = (NV + 31) / 32;
    __shared__ __align__(16) uint8_t sm[ROWS_PER_BLOCK][NV * 16];
    PDL_START();
    const int l = threadIdx.x % 32, nw = blockDim.x / 32;
    const int n = l >> 4, j = (l >> 2) & 3, l0 = 8 * (l & 3);
    const int oql = 64 * n + 32 * (j & 1) + l0, oqh = 128 + 32 * n + l0, osc = 192 + 8 * n + l0 / 16 + 2 * j;
    const int shl = j >= 2 ? 4 : 0, shh = 2 * j, ox = 128 * n + 32 * j + l0;
    float xr[NB][8];
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
        const float4 *x4 = (const float4 *)(x + 256 * b + ox);
        const float4 xa = x4[0], xb = x4[1];
        xr[b][0] = xa.x; xr[b][1] = xa.y; xr[b][2] = xa.z; xr[b][3] = xa.w;
        xr[b][4] = xb.x; xr[b][5] = xb.y; xr[b][6] = xb.z; xr[b][7] = xb.w;
    }
    uint8_t *buf = sm[threadIdx.x / 32];
    int row = blockIdx.x * nw + threadIdx.x / 32;
    uint4 nx4[PER];
    auto load = [&](int r) {
        const size_t a0 = ((size_t)r * RB) & ~(size_t)15;
        const uint4 *src = (const uint4 *)(w + a0);
        const int nv = ((int)((size_t)r * RB - a0) + RB + 15) / 16;
        #pragma unroll
        for (int p = 0; p < PER; ++p) {
            const int i = l + 32 * p;
            nx4[p] = r < rows && i < nv ? __ldg(src + i) : make_uint4(0, 0, 0, 0);
        }
    };
    load(row);
    for (; row < rows; row += gridDim.x * nw) {
        __syncwarp();
        #pragma unroll
        for (int p = 0; p < PER; ++p) {
            if (l + 32 * p < NV) {
                ((uint4 *)buf)[l + 32 * p] = nx4[p];
            }
        }
        __syncwarp();
        load(row + gridDim.x * nw);
        const uint8_t *wr = buf + (int)(((size_t)row * RB) & 15);
        float sum = 0.f;
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            const uint8_t *bp = wr + b * 210;
            const uint16_t *pl = (const uint16_t *)(bp + oql), *ph = (const uint16_t *)(bp + oqh);
            const uint32_t wl0 = (uint32_t)pl[0] | ((uint32_t)pl[1] << 16), wl1 = (uint32_t)pl[2] | ((uint32_t)pl[3] << 16);
            const uint32_t wh0 = (uint32_t)ph[0] | ((uint32_t)ph[1] << 16), wh1 = (uint32_t)ph[2] | ((uint32_t)ph[3] << 16);
            const uint32_t c0 = ((wl0 >> shl) & 0x0F0F0F0Fu) | (((wh0 >> shh) & 0x03030303u) << 4);
            const uint32_t c1 = ((wl1 >> shl) & 0x0F0F0F0Fu) | (((wh1 >> shh) & 0x03030303u) << 4);
            const uint32_t h0 = c0 >> 8, h1 = c1 >> 8;
            const float d = __half2float(__ushort_as_half(*(const uint16_t *)(bp + 208)));
            const float ds = d * (__uint_as_float(((uint32_t)bp[osc] ^ 0x80u) | 0x4B000000u) - 8388736.f);
            float acc = q6m<0>(c0, h0) * xr[b][0];
            acc = fmaf(q6m<1>(c0, h0), xr[b][1], acc);
            acc = fmaf(q6m<2>(c0, h0), xr[b][2], acc);
            acc = fmaf(q6m<3>(c0, h0), xr[b][3], acc);
            acc = fmaf(q6m<0>(c1, h1), xr[b][4], acc);
            acc = fmaf(q6m<1>(c1, h1), xr[b][5], acc);
            acc = fmaf(q6m<2>(c1, h1), xr[b][6], acc);
            acc = fmaf(q6m<3>(c1, h1), xr[b][7], acc);
            sum = fmaf(ds, acc, sum);
        }
        for (int o = 16; o > 0; o >>= 1) {
            sum += __shfl_xor_sync(RC_FULL_MASK, sum, o);
        }
        if (l == 0) {
            out[row] = cap > 0.f ? cap * tanhf(sum / cap) : sum;
        }
    }
}

/* The output head of a Q4_0 table (a GGUF file that keeps the tied head in
 * Q4_0): the work of k_q6k_head. A row is cols / 32 blocks of 18 bytes: a
 * float16 scale d and 16 bytes. Byte j holds value j (the low nibble) and
 * value j + 16 (the high nibble), each the nibble minus 8. A warp reads four
 * blocks at a time: lane l takes bytes 2 (l % 8) and 2 (l % 8) + 1 of block
 * 4 i + l / 8. A block starts at an even address, so the two bytes are one
 * 16-bit load, and the four x values are two float2 loads (x is 8-byte
 * aligned). This layout reads the weights in long runs; a lane for each
 * value of a block (coalesced x) took 1.48 ms in place of 1.00 ms for one
 * row of the 26B head on an RTX 5060 Ti. A warp does the R rows of w from
 * row0 (U: the unroll of the loop over the blocks). Each sum adds its terms
 * in the same order for all R and NX, so a group gives the bits of a step. */
template <int NX, int R, int U>
__global__ void k_q4_head(const uint8_t *w, const float *x, float *out, int rows, int cols,
                          float cap, int nx)
{
    constexpr int NS = NX ? NX : HEAD_MAX;
    if (NX) {
        nx = NX;
    }
    PDL_START();
    int row0 = (blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / 32) * R;
    int l = threadIdx.x % 32;
    if (row0 >= rows) {
        return;
    }
    int nb = cols / 32;
    int j = 2 * (l % 8);
    const uint8_t *wr[R];
    for (int r = 0; r < R; ++r) {
        /* A row past the end reads the last row; its sum is not written. */
        wr[r] = w + (size_t)min(row0 + r, rows - 1) * nb * 18;
    }
    float sum[R][NS];
    for (int r = 0; r < R; ++r) {
        for (int k = 0; k < NS; ++k) {
            sum[r][k] = 0.f;
        }
    }
    #pragma unroll (NX ? U : 1)
    for (int b = l / 8; b < nb; b += 4) {
        float w0[R], w1[R], w2[R], w3[R];
        for (int r = 0; r < R; ++r) {
            const uint8_t *blk = wr[r] + (size_t)b * 18;
            float d = __half2float(__ushort_as_half(*(const uint16_t *)blk));
            unsigned q = *(const uint16_t *)(blk + 2 + j);
            w0[r] = d * (float)((int)(q & 15) - 8);          /* value j */
            w1[r] = d * (float)((int)((q >> 8) & 15) - 8);   /* value j + 1 */
            w2[r] = d * (float)((int)((q >> 4) & 15) - 8);   /* value j + 16 */
            w3[r] = d * (float)((int)(q >> 12) - 8);         /* value j + 17 */
        }
        int c = b * 32 + j;
        for (int k = 0; k < NS; ++k) {
            if (k < nx) {
                const float *xk = x + (size_t)k * cols + c;
                float2 lo = *(const float2 *)xk, hi = *(const float2 *)(xk + 16);
                for (int r = 0; r < R; ++r) {
                    sum[r][k] += w0[r] * lo.x + w1[r] * lo.y + w2[r] * hi.x + w3[r] * hi.y;
                }
            }
        }
    }
    for (int r = 0; r < R; ++r) {
        for (int k = 0; k < NS; ++k) {
            if (k < nx) {
                float v = sum[r][k];
                for (int o = 16; o > 0; o >>= 1) {
                    v += __shfl_xor_sync(RC_FULL_MASK, v, o);
                }
                if (l == 0 && row0 + r < rows) {
                    out[(size_t)k * rows + row0 + r] = cap > 0.f ? cap * tanhf(v / cap) : v;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(TOPK_T) k_topk_rows(const float *x, int vocab, int K, float inv_t,
                                                      int *ids, float *vals, float *stat)
{
    __shared__ int hist[256];
    __shared__ float red[32];
    __shared__ uint32_t prefix_s;
    __shared__ int need_s, cnt_gt, cnt_eq;
    const float *row = x + (size_t)blockIdx.x * vocab;
    int *oid = ids + (size_t)blockIdx.x * K;
    float *oval = vals + (size_t)blockIdx.x * K;
    float mx = -INFINITY;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        mx = fmaxf(mx, row[i]);
    }
    mx = topk_block_reduce(mx, red, true);
    float sum = 0.f;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        sum += expf((row[i] - mx) * inv_t);
    }
    sum = topk_block_reduce(sum, red, false);
    uint32_t prefix = 0, mask = 0;
    int need = K;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) {
            hist[i] = 0;
        }
        __syncthreads();
        for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
            uint32_t k = topk_key(row[i]);
            if ((k & mask) == prefix) {
                atomicAdd(&hist[(k >> shift) & 255], 1);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int acc = 0;
            for (int b = 255; b >= 0; --b) {
                if (acc + hist[b] >= need) {
                    prefix_s = prefix | ((uint32_t)b << shift);
                    need_s = need - acc;
                    break;
                }
                acc += hist[b];
            }
            cnt_gt = 0;
            cnt_eq = 0;
        }
        __syncthreads();
        prefix = prefix_s;
        need = need_s;
        mask |= 0xFFu << shift;
    }
    /* prefix is the key of the K-th largest value; need of the values equal
     * to it take the last slots. */
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        uint32_t k = topk_key(row[i]);
        if (k > prefix) {
            int p = atomicAdd(&cnt_gt, 1);
            oid[p] = i;
            oval[p] = row[i];
        } else if (k == prefix) {
            int p = atomicAdd(&cnt_eq, 1);
            if (p < need) {
                oid[K - need + p] = i;
                oval[K - need + p] = row[i];
            }
        }
    }
    if (threadIdx.x == 0) {
        stat[2 * blockIdx.x] = mx;
        stat[2 * blockIdx.x + 1] = sum;
    }
}

/* The forms of this unit's template kernels that other units launch (build.py --instances). */
template __global__ void k_q4_head<0, 1, 1>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q4_head<1, 1, 2>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q4_head<2, 2, 4>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q4_head<3, 4, 1>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q4_head<4, 4, 1>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q4_head<5, 4, 1>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q4_head<6, 4, 1>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q4_head<7, 4, 1>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q4_head<8, 4, 1>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head<0>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head<1>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_m1<11>(unsigned char const*, float const*, float*, int, float);
template __global__ void k_q6k_head_m1<16>(unsigned char const*, float const*, float*, int, float);
template __global__ void k_q6k_head_m1<8>(unsigned char const*, float const*, float*, int, float);
template __global__ void k_q6k_head_m<0, 11>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_m<0, 16>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_m<0, 8>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_m<2, 11>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_m<2, 16>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_m<2, 8>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_m<3, 11>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_m<3, 16>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_m<3, 8>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_m<4, 11>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_m<4, 16>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_m<4, 8>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<0, 11>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<0, 16>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<0, 21>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<0, 8>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<1, 11>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<1, 16>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<1, 21>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<1, 8>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<2, 11>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<2, 16>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<2, 21>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<2, 8>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<3, 11>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<3, 16>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<3, 21>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<3, 8>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<4, 11>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<4, 16>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<4, 21>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<4, 8>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<5, 8>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<5, 11>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<5, 16>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<5, 21>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<6, 8>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<6, 11>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<6, 16>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<6, 21>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<7, 8>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<7, 11>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<7, 16>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<7, 21>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<8, 8>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<8, 11>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<8, 16>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_s<8, 21>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_m<5, 8>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_m<5, 11>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_m<5, 16>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_m<6, 8>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_m<6, 11>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_m<6, 16>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_m<7, 8>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_m<7, 11>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_m<7, 16>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_m<8, 8>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_m<8, 11>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6k_head_m<8, 16>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6r_head<1, 1>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6r_head<4, 0>(unsigned char const*, float const*, float*, int, int, float, int);
template __global__ void k_q6r_head_x8<8>(unsigned char const*, signed char const*, float const*, float*, int, int, int);

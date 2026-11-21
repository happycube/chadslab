#include "rc_all.cuh"
/* ylo (or null): the rest, x - hi, as bfloat16 too: hi + lo keeps about 16
 * bits of x (the X2 form of k_gemm_bf16_tc). */
__global__ void k_to_bf16(const float *x, size_t ldx, const int *xrow0, uint16_t *y, int rows, int n,
                          uint16_t *ylo)
{
    PDL_START();
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * n) {
        return;
    }
    size_t m = i / n, c = i % n;
    size_t r0 = xrow0 != NULL ? (size_t)*xrow0 : 0;
    float v = x[(r0 + m) * ldx + c];
    uint16_t h = f2bf_rn(v);
    y[i] = h;
    if (ylo != NULL) {
        ylo[i] = f2bf_rn(v - __uint_as_float((uint32_t)h << 16));
    }
}

/* SK: split K. Block z of gridDim.z takes the steps [z kper, (z + 1) kper) of the columns and writes its
 * sums to out + z t ldo (a part of the scratch skp, no orow0); k_sk_sum adds the parts in the order of
 * z (gg_gemm_bf16_sk). */
template <int X2, int W12, int NF, int GX, int F16, int SK>
__global__ void __launch_bounds__(256) k_gemm_bf16_tc(const uint16_t *x, const uint16_t *w, float *out,
                                                      size_t ldo, const int *orow0, int t, int rows,
                                                      int cols, const uint16_t *xlo, const int *gidx,
                                                      int gnb, const float *xinv)
{
    PDL_START();
    extern __shared__ __align__(16) uint16_t bfsm[];
    uint16_t (*as_)[T2M][BHK + 8] = (uint16_t (*)[T2M][BHK + 8])bfsm;
    uint16_t (*bs)[T2N][BHK + 8] = (uint16_t (*)[T2N][BHK + 8])(bfsm + 2 * T2M * (BHK + 8));
    uint16_t (*al_)[T2M][BHK + 8] = (uint16_t (*)[T2M][BHK + 8])(bfsm + 2 * (T2M + T2N) * (BHK + 8));
    /* W12: in the room of bs, for each of the two buffers: lo [T2N][BF12_LO],
     * hi [T2N][16], the exponent words [T2N] (2 x 8704 bytes of 2 x 10240) */
    const size_t w12_b = (size_t)T2N * (BF12_LO + 16 + 4);
    uint8_t *w12s = (uint8_t *)bs;
    const uint8_t *w8 = (const uint8_t *)w;
    const size_t rb12 = ((size_t)cols + cols / 2 + cols / 32 + 15) / 16 * 16;
    int m0 = (NF ? blockIdx.y : blockIdx.x) * T2M, n0 = (NF ? blockIdx.x : blockIdx.y) * T2N;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int wm = (warp / 4) * 64, wn = (warp % 4) * 32;
    int g = lane / 4, c = lane % 4;
    int steps = (cols + BHK - 1) / BHK;
    float acc[4][4][4];
    /* F16: x's blocks of BHK columns are scaled (k_to_f16_blocks), so the sums of
     * each step go into tot times 1 / the block's scale (xinv), rounded to
     * nearest: the float32 sums of the float16 products truncate, which over
     * thousands of columns drifts */
    float tot[4][4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
            tot[i][j][0] = tot[i][j][1] = tot[i][j][2] = tot[i][j][3] = 0.f;
        }
    }
    const int gc = cols / gnb;      /* GX: the values of a block */
    auto load = [&](int st, int b) {
        int k0 = st * BHK;
        for (int e = threadIdx.x; e < T2M * BHK / 8; e += blockDim.x) {
            int m = e / (BHK / 8), kk = (e % (BHK / 8)) * 8;
            int q = min(m0 + m, t - 1);
            if (GX) {
                int blk = k0 / gc, src = gidx[(size_t)q * gnb + blk];
                if (src >= 0) {
                    size_t o = (size_t)src * gc + (k0 - blk * gc) + kk;
                    cp_async16(&as_[b][m][kk], x + o);
                    if (X2) {
                        cp_async16(&al_[b][m][kk], xlo + o);
                    }
                } else {
                    *(uint4 *)&as_[b][m][kk] = make_uint4(0, 0, 0, 0);
                    if (X2) {
                        *(uint4 *)&al_[b][m][kk] = make_uint4(0, 0, 0, 0);
                    }
                }
                continue;
            }
            if (k0 + kk < cols) {
                cp_async16(&as_[b][m][kk], x + (size_t)q * cols + k0 + kk);
                if (X2) {
                    cp_async16(&al_[b][m][kk], xlo + (size_t)q * cols + k0 + kk);
                }
            } else {
                *(uint4 *)&as_[b][m][kk] = make_uint4(0, 0, 0, 0);
                if (X2) {
                    *(uint4 *)&al_[b][m][kk] = make_uint4(0, 0, 0, 0);
                }
            }
        }
        if (W12) {
            /* the group st of each row: 2 x 16 bytes of lo, 16 of hi, the
             * aligned word of its exponent (cols % 32 == 0) */
            uint8_t *lo = w12s + b * w12_b, *hi = lo + T2N * BF12_LO, *ex = hi + T2N * 16;
            for (int e = threadIdx.x; e < T2N * 4; e += blockDim.x) {
                int n = e / 4, part = e % 4;
                const uint8_t *wr = w8 + (size_t)min(n0 + n, rows - 1) * rb12;
                if (part < 2) {
                    cp_async16(lo + n * BF12_LO + 16 * part, wr + k0 + 16 * part);
                } else if (part == 2) {
                    cp_async16(hi + n * 16, wr + cols + k0 / 2);
                } else {
                    cp_async4(ex + n * 4, wr + cols + cols / 2 + (st & ~3));
                }
            }
            cp_async_commit();
            return;
        }
        for (int e = threadIdx.x; e < T2N * BHK / 8; e += blockDim.x) {
            int n = e / (BHK / 8), kk = (e % (BHK / 8)) * 8;
            int row = min(n0 + n, rows - 1);
            if (k0 + kk < cols) {
                cp_async16(&bs[b][n][kk], w + (size_t)row * cols + k0 + kk);
            } else {
                *(uint4 *)&bs[b][n][kk] = make_uint4(0, 0, 0, 0);
            }
        }
        cp_async_commit();
    };
    /* SK: this block's steps [st0, steps) */
    int st0 = 0;
    if (SK) {
        const int kper = (steps + gridDim.z - 1) / gridDim.z;
        st0 = blockIdx.z * kper;
        steps = min(steps, st0 + kper);
        out += (size_t)blockIdx.z * t * ldo;
        orow0 = NULL;
    }
    load(st0, 0);
    for (int st = st0; st < steps; ++st) {
        int b = (st - st0) & 1;
        if (st + 1 < steps) {
            load(st + 1, b ^ 1);
            cp_async_wait1();
        } else {
            cp_async_wait0();
        }
        __syncthreads();
        /* W12: the fragments of w of both halves of the step (columns 2c,
         * 2c + 1, 2c + 8, 2c + 9 of each half: the gaps of the second half
         * are the high nibbles of the same hi bytes) */
        uint32_t bf12[2][4][2];
        if (W12) {
            const uint8_t *lo = w12s + b * w12_b, *hi = lo + T2N * BF12_LO, *ex = hi + T2N * 16;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int n = wn + j * 8 + g;
                const uint8_t *lr = lo + n * BF12_LO + 2 * c, *hr = hi + n * 16 + 2 * c;
                uint32_t E = (ex[n * 4 + (st & 3)] | 256u) * 0x00010001u;     /* E + 256 in each lane */
                uint32_t h0 = *(const uint16_t *)hr, h1 = *(const uint16_t *)(hr + 8);
                bf12[0][j][0] = bf12_frag(*(const uint16_t *)lr, h0, 0, E);
                bf12[0][j][1] = bf12_frag(*(const uint16_t *)(lr + 8), h1, 0, E);
                bf12[1][j][0] = bf12_frag(*(const uint16_t *)(lr + 16), h0, 4, E);
                bf12[1][j][1] = bf12_frag(*(const uint16_t *)(lr + 24), h1, 4, E);
            }
        }
        #pragma unroll
        for (int ks = 0; ks < BHK / 16; ++ks) {
            int kk = ks * 16;
            uint32_t bf[4][2];
            if (W12) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    bf[j][0] = bf12[ks][j][0];
                    bf[j][1] = bf12[ks][j][1];
                }
            } else {
                /* two 8-row tiles of w a load: matrices (j, k 0-7), (j, k 8-15), (j + 1, k 0-7),
                 * (j + 1, k 8-15) */
                #pragma unroll
                for (int j = 0; j < 4; j += 2) {
                    uint32_t q[4];
                    ldsm_x4(q, &bs[b][wn + j * 8 + (lane & 7) + ((lane >> 4) << 3)][kk + (((lane >> 3) & 1) << 3)]);
                    bf[j][0] = q[0];
                    bf[j][1] = q[1];
                    bf[j + 1][0] = q[2];
                    bf[j + 1][1] = q[3];
                }
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int r0 = wm + i * 16;
                if (m0 + r0 >= t) {
                    /* rows of the tile past the tokens (their sums are not written): no products. A
                     * group of 64 tokens did twice the products it needs (the same bits) */
                    continue;
                }
                uint32_t a[4];
                /* matrices (rows 0-7, k 0-7), (8-15, 0-7), (0-7, 8-15), (8-15, 8-15) of the tile */
                ldsm_x4(a, &as_[b][r0 + (lane & 15)][kk + ((lane >> 4) << 3)]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    mma_x<F16>(acc[i][j], a, bf[j]);
                }
                if (X2) {
                    ldsm_x4(a, &al_[b][r0 + (lane & 15)][kk + ((lane >> 4) << 3)]);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        mma_x<F16>(acc[i][j], a, bf[j]);
                    }
                }
            }
        }
        if (F16) {
            /* the step's sums of each row, times 1 / the scale of the row's block of x */
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int ra = min(m0 + wm + i * 16 + g, t - 1), rb = min(m0 + wm + i * 16 + g + 8, t - 1);
                float ia = __ldg(&xinv[(size_t)ra * steps + st]), ib = __ldg(&xinv[(size_t)rb * steps + st]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    tot[i][j][0] += acc[i][j][0] * ia;
                    tot[i][j][1] += acc[i][j][1] * ia;
                    tot[i][j][2] += acc[i][j][2] * ib;
                    tot[i][j][3] += acc[i][j][3] * ib;
                    acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
                }
            }
        }
        __syncthreads();
    }
    if (F16) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    acc[i][j][u] = tot[i][j][u];
                }
            }
        }
    }
    size_t o0 = orow0 != NULL ? (size_t)*orow0 : 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int n = n0 + wn + j * 8 + 2 * c;
            int m = m0 + wm + i * 16 + g;
            if (m < t) {
                if (n < rows) out[(o0 + m) * ldo + n] = acc[i][j][0];
                if (n + 1 < rows) out[(o0 + m) * ldo + n + 1] = acc[i][j][1];
            }
            if (m + 8 < t) {
                if (n < rows) out[(o0 + m + 8) * ldo + n] = acc[i][j][2];
                if (n + 1 < rows) out[(o0 + m + 8) * ldo + n + 1] = acc[i][j][3];
            }
        }
    }
}

/* RECLANK_GPU_BF16_TC: 1 (the default) x as two bfloat16 planes (about 16
 * bits); 8: one plane (8 bits of x, about 1.8 times as fast); 0: float32
 * products (k_kq_gemm). */
int bf16_tc_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RECLANK_GPU_BF16_TC");
        on = v == NULL ? 1 : atoi(v);
    }
    return gg_caps.tc ? on : 0;   /* the tensor cores: sm_80 */
}

/* x (t rows of cols float32 at x, stride ldx, from row xrow0 on the device or
 * 0) times the bfloat16 rows of w into out (stride ldo, from row orow0):
 * k_to_bf16 into the scratch xb (and xb + t cols for the lo plane), then
 * k_gemm_bf16_tc. */
/* x1: x is bfloat16 values already (the low plane would be zeros: one product a fragment, the same sums);
 * xready: xb holds its bfloat16 rows already (an earlier call on the same x: no k_to_bf16) */
void gg_gemm_bf16(const float *x, size_t ldx, const int *xrow0, const uint16_t *w, float *out,
                         size_t ldo, const int *orow0, int t, int rows, int cols, uint16_t *xb,
                         cudaStream_t s, int w12, int x1, int xready)
{
    static int attr = 0;
    if (attr != gg_epoch) {
        cudaFuncSetAttribute(k_gemm_bf16_tc<1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)BF_SMEM(1));
        cudaFuncSetAttribute(k_gemm_bf16_tc<1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)BF_SMEM(1));
        cudaFuncSetAttribute(k_gemm_bf16_tc<1, 1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)BF_SMEM(1));
        attr = gg_epoch;
    }
    int x2 = bf16_tc_on() != 8 && !x1;
    uint16_t *xl = x2 ? xb + (size_t)t * cols : NULL;
    if (!xready) {
        k_to_bf16<<<(unsigned)(((int64_t)t * cols + 255) / 256), 256, 0, s>>>(x, ldx, xrow0, xb, t, cols, xl);
    }
    dim3 grid((unsigned)((t + T2M - 1) / T2M), (unsigned)((rows + T2N - 1) / T2N));
    /* many more tokens than rows (x far past the L2, w in it): the tiles of
     * rows of w fastest (NF); at 1500 x 1024 the order of tokens is faster */
    if (x2 && w12 && t >= 16 * rows) {
        k_gemm_bf16_tc<1, 1, 1><<<dim3(grid.y, grid.x), 256, BF_SMEM(1), s>>>(xb, w, out, ldo, orow0, t, rows,
                                                                            cols, xl);
    } else if (x2 && w12) {
        k_gemm_bf16_tc<1, 1><<<grid, 256, BF_SMEM(1), s>>>(xb, w, out, ldo, orow0, t, rows, cols, xl);
    } else if (w12) {
        k_gemm_bf16_tc<0, 1><<<grid, 256, BF_SMEM(0), s>>>(xb, w, out, ldo, orow0, t, rows, cols, NULL);
    } else if (x2) {
        k_gemm_bf16_tc<1><<<grid, 256, BF_SMEM(1), s>>>(xb, w, out, ldo, orow0, t, rows, cols, xl);
    } else {
        k_gemm_bf16_tc<0><<<grid, 256, BF_SMEM(0), s>>>(xb, w, out, ldo, orow0, t, rows, cols, NULL);
    }
}
int bf16_sk_plan(int t, int rows, int cols, int *kper)
{
    const int sms = gg_caps.sm_count > 0 ? gg_caps.sm_count : 16;
    const int steps = (cols + BHK - 1) / BHK;
    *kper = steps * BHK;
    if (t > BF_SK_TMAX || t <= 0) {
        return 1;
    }
    int s, least;
    if (t <= BS_TMAX && cols % 32 == 0) {
        const int nb = (rows + 63) / 64;
        s = (4 * sms + nb - 1) / nb;
        least = BS_U;
    } else if (cols % 32 == 0) {
        /* 65 to 128 tokens: k_gemm_bf16_tc's tiles (one of tokens by 128 rows of w, one block an SM). The
         * parts s that take the least time, (the waves of tiles s blocks) (the steps of a part + C): the
         * rule of 2 blocks an SM left last waves a third full (q: 192 blocks on 82 SMs) and parts of 8
         * steps (k, v). A guided pass of 64-token blocks (128 rows): its products 90 -> 83 ms on a 3090.
         * RECLANK_BS_C (default 4) and RECLANK_BS_LEAST (default 4 steps a part) */
        static int cst = -1, lst = -1;
        if (cst < 0) {
            const char *v = getenv("RECLANK_BS_C"), *u = getenv("RECLANK_BS_LEAST");
            cst = v != NULL ? max(0, atoi(v)) : 4;
            lst = u != NULL ? max(1, atoi(u)) : 4;
        }
        const int tiles = (rows + T2N - 1) / T2N;
        long best = -1;
        s = 1;
        for (int q = 1; q <= max(1, steps / lst); ++q) {
            const long waves = ((long)tiles * q + sms - 1) / sms, per = (steps + q - 1) / q;
            const long cost = waves * (per + cst);
            if (best < 0 || cost < best) {
                best = cost;
                s = q;
            }
        }
        least = 1;
    } else {
        const int tiles = ((t + T2M - 1) / T2M) * ((rows + T2N - 1) / T2N);
        s = (2 * sms + tiles - 1) / tiles;
        least = 8;
    }
    s = max(1, min(s, steps / least));
    const int per = (steps + s - 1) / s;
    *kper = per * BHK;
    return (steps + per - 1) / per;
}

int bf16_sk_splits(int t, int rows, int cols)
{
    int kper;
    return bf16_sk_plan(t, rows, cols, &kper);
}

template <int X2>
__global__ void __launch_bounds__(256) k_bf16_skinny(const uint16_t *xh, const uint16_t *xl, const uint16_t *w,
                                                     float *out, size_t ldo, int t, int rows, int cols, int kper)
{
    PDL_START();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
    const int n0 = (blockIdx.x * 8 + warp) * 8;
    if (n0 >= rows) {
        return;
    }
    const int kb = blockIdx.y * kper, ke = min(cols, kb + kper);
    out += (size_t)blockIdx.y * t * ldo;
    const int mt = (t + 15) / 16;
    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    }
    const uint16_t *wr = w + (size_t)min(n0 + g, rows - 1) * cols + 8 * c;
    size_t xo[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        xo[i][0] = (size_t)min(16 * i + g, t - 1) * cols + 8 * c;
        xo[i][1] = (size_t)min(16 * i + g + 8, t - 1) * cols + 8 * c;
    }
    for (int k = kb; k < ke; k += BS_U * 32) {
        uint4 wv[BS_U];
        #pragma unroll
        for (int u = 0; u < BS_U; ++u) {
            wv[u] = k + 32 * u < ke ? __ldg((const uint4 *)(wr + k + 32 * u)) : make_uint4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int u = 0; u < BS_U; ++u) {
            const int kk = k + 32 * u;
            if (kk >= ke) {
                break;
            }
            const uint32_t b0[2] = {wv[u].x, wv[u].y}, b1[2] = {wv[u].z, wv[u].w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (i >= mt) {
                    break;
                }
                #pragma unroll
                for (int pl = 0; pl < 1 + X2; ++pl) {
                    const uint16_t *xp = pl ? xl : xh;
                    const uint4 r0 = __ldg((const uint4 *)(xp + xo[i][0] + kk));
                    const uint4 r1 = __ldg((const uint4 *)(xp + xo[i][1] + kk));
                    const uint32_t a0[4] = {r0.x, r1.x, r0.y, r1.y}, a1[4] = {r0.z, r1.z, r0.w, r1.w};
                    mma16816_bf16(acc[i], a0, b0);
                    mma16816_bf16(acc[i], a1, b1);
                }
            }
        }
    }
    const int n = n0 + 2 * c;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = 16 * i + g;
        if (i < mt && m < t) {
            if (n < rows) out[(size_t)m * ldo + n] = acc[i][0];
            if (n + 1 < rows) out[(size_t)m * ldo + n + 1] = acc[i][1];
        }
        if (i < mt && m + 8 < t) {
            if (n < rows) out[(size_t)(m + 8) * ldo + n] = acc[i][2];
            if (n + 1 < rows) out[(size_t)(m + 8) * ldo + n + 1] = acc[i][3];
        }
    }
}

/* out (stride ldo, from row orow0) = the sum of the S parts (t x rows each, in skp), in the order of
 * the parts */
__global__ void k_sk_sum(const float *skp, int S, float *out, size_t ldo, const int *orow0, int t, int rows)
{
    PDL_START();
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)t * rows) {
        return;
    }
    size_t m = i / rows, n = i % rows;
    float a = skp[i];
    for (int z = 1; z < S; ++z) {
        a += skp[(size_t)z * t * rows + i];
    }
    size_t o0 = orow0 != NULL ? (size_t)*orow0 : 0;
    out[(o0 + m) * ldo + n] = a;
}

/* gg_gemm_bf16 (bfloat16 rows) in the parts of bf16_sk_plan (skp: S t rows floats; one part of at most
 * BS_TMAX tokens: no skp); x as two
 * bfloat16 planes, or one with x1 (the program's x1: half the products) */
void gg_gemm_bf16_sk(const float *x, size_t ldx, const int *xrow0, const uint16_t *w, float *out,
                            size_t ldo, const int *orow0, int t, int rows, int cols, uint16_t *xb, float *skp,
                            int S, cudaStream_t s, int x1)
{
    static int attr = 0;
    if (attr != gg_epoch) {
        cudaFuncSetAttribute(k_gemm_bf16_tc<1, 0, 0, 0, 0, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)BF_SMEM(1));
        cudaFuncSetAttribute(k_gemm_bf16_tc<0, 0, 0, 0, 0, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)BF_SMEM(0));
        attr = gg_epoch;
    }
    int kper;
    S = bf16_sk_plan(t, rows, cols, &kper);
    uint16_t *xl = x1 ? NULL : xb + (size_t)t * cols;
    k_to_bf16<<<(unsigned)(((int64_t)t * cols + 255) / 256), 256, 0, s>>>(x, ldx, xrow0, xb, t, cols, xl);
    if (t <= BS_TMAX && cols % 32 == 0) {
        /* (one part: straight into out; orow0 is NULL here) */
        dim3 grid((unsigned)((rows + 63) / 64), (unsigned)S);
        float *dst = S > 1 ? skp : out;
        const size_t ld = S > 1 ? (size_t)rows : ldo;
        if (x1) {
            k_bf16_skinny<0><<<grid, 256, 0, s>>>(xb, NULL, w, dst, ld, t, rows, cols, kper);
        } else {
            k_bf16_skinny<1><<<grid, 256, 0, s>>>(xb, xl, w, dst, ld, t, rows, cols, kper);
        }
        if (S == 1) {
            return;
        }
    } else {
        /* (one part: straight into out) */
        dim3 grid((unsigned)((t + T2M - 1) / T2M), (unsigned)((rows + T2N - 1) / T2N), (unsigned)S);
        float *dst = S > 1 ? skp : out;
        const size_t ld = S > 1 ? (size_t)rows : ldo;
        if (x1) {
            k_gemm_bf16_tc<0, 0, 0, 0, 0, 1><<<grid, 256, BF_SMEM(0), s>>>(xb, w, dst, ld, NULL, t, rows, cols, NULL);
        } else {
            k_gemm_bf16_tc<1, 0, 0, 0, 0, 1><<<grid, 256, BF_SMEM(1), s>>>(xb, w, dst, ld, NULL, t, rows, cols, xl);
        }
        if (S == 1) {
            return;
        }
    }
    k_sk_sum<<<(unsigned)(((int64_t)t * rows + 255) / 256), 256, 0, s>>>(skp, S, out, ldo, orow0, t, rows);
}

/* k_to_bf16 with the columns of each 128 in the order of k_bf12_skinny: column 32 c + 8 u + j at
 * 32 u + 8 c + j (n a multiple of 128) */
__global__ void k_to_bf16_p128(const float *x, size_t ldx, uint16_t *y, int rows, int n, uint16_t *ylo)
{
    PDL_START();
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * n) {
        return;
    }
    size_t m = i / n, c = i % n;
    float v = x[m * ldx + c];
    const int r = (int)(c & 127);
    const size_t o = m * n + (c - r) + 32 * ((r >> 3) & 3) + 8 * (r >> 5) + (r & 7);
    uint16_t h = f2bf_rn(v);
    y[o] = h;
    if (ylo != NULL) {
        ylo[o] = f2bf_rn(v - __uint_as_float((uint32_t)h << 16));
    }
}

/* k_bf16_skinny of KQ_BF12 rows, a group a lane: an iteration takes 128 columns (4 groups), lane (g, c)
 * group c of row n0 + g whole (its 32 lo bytes, 16 gap bytes, exponent: three 16-byte loads), and its step u
 * the columns 32 c + 8 u .. + 7 of x and w (a permutation of the columns of the mma, the same for x and w;
 * x so permuted in memory by k_to_bf16_p128, so the four lanes of a row read 64 bytes in a row). kper and cols
 * multiples of 128. */
template <int X2>
__global__ void __launch_bounds__(256) k_bf12_skinny(const uint16_t *xh, const uint16_t *xl, const uint8_t *w,
                                                     float *out, size_t ldo, int t, int rows, int cols, int kper)
{
    PDL_START();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
    const int n0 = (blockIdx.x * 8 + warp) * 8;
    if (n0 >= rows) {
        return;
    }
    const int kb = blockIdx.y * kper, ke = min(cols, kb + kper);
    out += (size_t)blockIdx.y * t * ldo;
    const int mt = (t + 15) / 16;
    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    }
    const uint8_t *wr = w + (size_t)min(n0 + g, rows - 1) * (cols + cols / 2 + cols / 32);
    size_t xo[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        xo[i][0] = (size_t)min(16 * i + g, t - 1) * cols + 8 * c;
        xo[i][1] = (size_t)min(16 * i + g + 8, t - 1) * cols + 8 * c;
    }
    /* the bytes of the next group in flight while the products of this one run */
    uint4 nl0, nl1, nhv;
    uint32_t nE;
    {
        const int gr = (kb >> 5) + c;
        nl0 = __ldg((const uint4 *)(wr + 32 * gr));
        nl1 = __ldg((const uint4 *)(wr + 32 * gr + 16));
        nhv = __ldg((const uint4 *)(wr + cols + 16 * gr));
        nE = wr[cols + cols / 2 + gr];
    }
    for (int k = kb; k < ke; k += 128) {
        const uint4 l0 = nl0, l1 = nl1, hv = nhv;
        const uint32_t E = (nE | 256u) * 0x00010001u;
        if (k + 128 < ke) {
            const int gr = ((k + 128) >> 5) + c;
            nl0 = __ldg((const uint4 *)(wr + 32 * gr));
            nl1 = __ldg((const uint4 *)(wr + 32 * gr + 16));
            nhv = __ldg((const uint4 *)(wr + cols + 16 * gr));
            nE = wr[cols + cols / 2 + gr];
        }
        /* step u: columns 8u .. 8u + 7 of the group: lo bytes 8u.., gaps of hi bytes 8 (u & 1).., high for u > 1 */
        const uint32_t L[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w}, H[4] = {hv.x, hv.y, hv.z, hv.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int sh = 4 * (u >> 1);
            const uint32_t la = L[2 * u], lb = L[2 * u + 1], ha = H[2 * (u & 1)], hb = H[2 * (u & 1) + 1];
            const uint32_t b0[2] = {bf12_frag(la, ha, sh, E), bf12_frag(la >> 16, ha >> 16, sh, E)};
            const uint32_t b1[2] = {bf12_frag(lb, hb, sh, E), bf12_frag(lb >> 16, hb >> 16, sh, E)};
            const int kk = k + 32 * u;   /* (x in the order of k_to_bf16_p128) */
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (i >= mt) {
                    break;
                }
                #pragma unroll
                for (int pl = 0; pl < 1 + X2; ++pl) {
                    const uint16_t *xp = pl ? xl : xh;
                    const uint4 r0 = __ldg((const uint4 *)(xp + xo[i][0] + kk));
                    const uint4 r1 = __ldg((const uint4 *)(xp + xo[i][1] + kk));
                    const uint32_t a0[4] = {r0.x, r1.x, r0.y, r1.y}, a1[4] = {r0.z, r1.z, r0.w, r1.w};
                    mma16816_bf16(acc[i], a0, b0);
                    mma16816_bf16(acc[i], a1, b1);
                }
            }
        }
    }
    const int n = n0 + 2 * c;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = 16 * i + g;
        if (i < mt && m < t) {
            if (n < rows) out[(size_t)m * ldo + n] = acc[i][0];
            if (n + 1 < rows) out[(size_t)m * ldo + n + 1] = acc[i][1];
        }
        if (i < mt && m + 8 < t) {
            if (n < rows) out[(size_t)(m + 8) * ldo + n] = acc[i][2];
            if (n + 1 < rows) out[(size_t)(m + 8) * ldo + n + 1] = acc[i][3];
        }
    }
}

/* KQ_BF12 rows w of at most BS_TMAX tokens in parts of a multiple of 128 columns (k_bf12_skinny; cols a
 * multiple of 256). Sigma's shapes on a 3090, 32 / 64 tokens, x in two planes: 1.07-1.13 / 1.08-1.16 times
 * the bfloat16 time (gg_gemm_bf16_sk), about 10% of a pass end to end, for 3.5 GB less of the card. The
 * products of so few tokens do not wait on DRAM (bfloat16 gate/up at 32 tokens: 470 GB/s of 936), so the
 * fewer bytes do not pay for the decode. A lane that decoded its 8 values a step (three narrow loads) took
 * 1.6-2.0 times; a group a lane without the prefetch of the next, 1.21 / 1.16 (the large shapes slower, the
 * small ones even); with x not permuted (k_to_bf16_p128), 1.21 / 1.48. */
int bf12_sk_ok(int t, int cols)
{
    return t > 0 && t <= BS_TMAX && cols % 256 == 0;
}

void gg_gemm_bf12_sk(const float *x, size_t ldx, const uint8_t *w, float *out, size_t ldo, int t, int rows,
                            int cols, uint16_t *xb, float *skp, cudaStream_t s, int x1)
{
    int kper;
    bf16_sk_plan(t, rows, cols, &kper);
    /* parts of a multiple of 128 columns (at most the parts of the plan: skp holds them) */
    kper = (kper + 127) / 128 * 128;
    const int S = (cols + kper - 1) / kper;
    uint16_t *xl = x1 ? NULL : xb + (size_t)t * cols;
    k_to_bf16_p128<<<(unsigned)(((int64_t)t * cols + 255) / 256), 256, 0, s>>>(x, ldx, xb, t, cols, xl);
    dim3 grid((unsigned)((rows + 63) / 64), (unsigned)S);
    float *dst = S > 1 ? skp : out;
    const size_t ld = S > 1 ? (size_t)rows : ldo;
    if (x1) {
        k_bf12_skinny<0><<<grid, 256, 0, s>>>(xb, NULL, w, dst, ld, t, rows, cols, kper);
    } else {
        k_bf12_skinny<1><<<grid, 256, 0, s>>>(xb, xl, w, dst, ld, t, rows, cols, kper);
    }
    if (S > 1) {
        k_sk_sum<<<(unsigned)(((int64_t)t * rows + 255) / 256), 256, 0, s>>>(skp, S, out, ldo, NULL, t, rows);
    }
}

/* Each block of BHK columns of each row of x (rows of cols float32), clamped
 * to [imin, imax], times a power of two s that takes its largest value to
 * [2^13, 2^14), as two float16 planes: hi, and lo = x s - hi (about 22 bits of
 * x; a block's small values stay clear of the float16 subnormals, though a
 * few channels of the row are far larger), and inv[row steps + block] = 1 /
 * s. A warp a block (BHK = 32 columns: a column a lane). The F16 form of
 * k_gemm_bf16_tc. */
__global__ void k_to_f16_blocks(const float *x, int rows, int cols, __half *hi, __half *lo, float *inv,
                                float imin, float imax)
{
    PDL_START();
    int steps = (cols + BHK - 1) / BHK;
    size_t wb = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (wb >= (size_t)rows * steps) {
        return;
    }
    size_t r = wb / steps;
    int c = (int)(wb % steps) * BHK + lane;
    float v = c < cols ? fminf(fmaxf(x[r * cols + c], imin), imax) : 0.f;
    float m = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(RC_FULL_MASK, m, off));
    }
    int e = 0;
    if (m > 0.f && isfinite(m)) {
        frexpf(m, &e);                       /* m = f 2^e, f in [0.5, 1) */
    }
    v *= ldexpf(1.f, 14 - e);
    if (c < cols) {
        __half h = __float2half_rn(v);
        hi[r * cols + c] = h;
        lo[r * cols + c] = __float2half_rn(v - __half2float(h));
    }
    if (lane == 0) {
        inv[wb] = ldexpf(1.f, e - 14);
    }
}

/* ENC_LINEAR of float16 rows w (wbf 2: a checkpoint's own float16 matrices):
 * x (t rows of cols float32) to its two float16 planes in xb (2 t cols
 * halves, then the t steps floats of the blocks' 1 / s: k_to_f16_blocks),
 * k_gemm_bf16_tc<1, 0, NF, 0, 1> (two products a fragment in float32 sums)
 * into out (t, rows), then the bias (or NULL) and the clamps omin, omax
 * (k_enc_bias_clamp). cols a multiple of 8. */
void gg_gemm_f16(const float *x, const uint16_t *w, const float *bias, float *out, int t, int rows,
                        int cols, uint16_t *xb, float imin, float imax, float omin, float omax, cudaStream_t s)
{
    static int attr = 0;
    if (attr != gg_epoch) {
        cudaFuncSetAttribute(k_gemm_bf16_tc<1, 0, 0, 0, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)BF_SMEM(1));
        cudaFuncSetAttribute(k_gemm_bf16_tc<1, 0, 1, 0, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)BF_SMEM(1));
        attr = gg_epoch;
    }
    size_t nk = (size_t)t * cols;
    int steps = (cols + BHK - 1) / BHK;
    uint16_t *xl = xb + nk;
    float *inv = (float *)(xb + 2 * nk);
    size_t warps = (size_t)t * steps;
    k_to_f16_blocks<<<(unsigned)((warps + 7) / 8), 256, 0, s>>>(x, t, cols, (__half *)xb, (__half *)xl, inv, imin,
                                                                imax);
    dim3 grid((unsigned)((t + T2M - 1) / T2M), (unsigned)((rows + T2N - 1) / T2N));
    if (t >= 16 * rows) {
        k_gemm_bf16_tc<1, 0, 1, 0, 1><<<dim3(grid.y, grid.x), 256, BF_SMEM(1), s>>>(xb, w, out, rows, NULL, t,
                                                                                   rows, cols, xl, NULL, 1, inv);
    } else {
        k_gemm_bf16_tc<1, 0, 0, 0, 1><<<grid, 256, BF_SMEM(1), s>>>(xb, w, out, rows, NULL, t, rows, cols, xl,
                                                                    NULL, 1, inv);
    }
    size_t nm = (size_t)t * rows;
    k_enc_bias_clamp<<<(unsigned)((nm + 255) / 256), 256, 0, s>>>(out, bias, t, rows, omin, omax);
}

/* ENC_GATHER_MM: the product of the KQ_BF12 rows w with the rows of
 * ENC_GATHER of x (src rows of gc values, idx (t, nb), -1 zeros), without the
 * gathered rows: x (src x gc, 9 times fewer values than the im2col of a conv
 * 3x3) to its bfloat16 planes in xb (xready: an earlier record did, the same
 * x), then k_gemm_bf16_tc<X2, 1, NF, 1>. The bits of ENC_GATHER then the
 * product (MuQ's convs: 4.4 ms of 32 a clip, and 1.3 GB, went to the copies). */
void gg_gemm_bf12_gather(const float *x, int src, int gc, const int *idx, int nb, const uint8_t *w,
                                float *out, int t, int rows, uint16_t *xb, cudaStream_t s, int xready)
{
    static int attr = 0;
    if (attr != gg_epoch) {
        cudaFuncSetAttribute(k_gemm_bf16_tc<1, 1, 0, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)BF_SMEM(1));
        cudaFuncSetAttribute(k_gemm_bf16_tc<1, 1, 1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)BF_SMEM(1));
        attr = gg_epoch;
    }
    int x2 = bf16_tc_on() != 8;
    int cols = nb * gc;
    uint16_t *xl = x2 ? xb + (size_t)src * gc : NULL;
    if (!xready) {
        k_to_bf16<<<(unsigned)(((int64_t)src * gc + 255) / 256), 256, 0, s>>>(x, gc, NULL, xb, src, gc, xl);
    }
    dim3 grid((unsigned)((t + T2M - 1) / T2M), (unsigned)((rows + T2N - 1) / T2N));
    const uint16_t *w16 = (const uint16_t *)w;
    if (x2 && t >= 16 * rows) {
        k_gemm_bf16_tc<1, 1, 1, 1><<<dim3(grid.y, grid.x), 256, BF_SMEM(1), s>>>(xb, w16, out, rows, NULL, t, rows,
                                                                                cols, xl, idx, nb);
    } else if (x2) {
        k_gemm_bf16_tc<1, 1, 0, 1><<<grid, 256, BF_SMEM(1), s>>>(xb, w16, out, rows, NULL, t, rows, cols, xl,
                                                                 idx, nb);
    } else {
        k_gemm_bf16_tc<0, 1, 0, 1><<<grid, 256, BF_SMEM(0), s>>>(xb, w16, out, rows, NULL, t, rows, cols, NULL,
                                                                 idx, nb);
    }
}

int bf12_fused_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RECLANK_GPU_BF12_FUSED");
        on = !(v && v[0] == '0');
    }
    return gg_caps.tc ? on : 0;   /* the tensor cores: sm_80 */
}

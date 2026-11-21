/* The interface of exl3.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once
/* ---------- EXL3 MUL1 matrices (KQ_E3; EXL3_PLAN.md) ----------
 *
 * Ported from ExLlamaV3 (turboderp-org/exllamav3,
 * exllamav3/exllamav3_ext/quant; MIT License; Copyright (c) 2025 Turboderp).
 * See THIRD_PARTY_NOTICES.md.
 *
 * The form of backends/cpu/csrc/kernels/kq/exl3.c: a matrix of k inputs and
 * n outputs, K bits, is one block: the trellis of the file of ExLlamaV3
 * ((k / 16) (n / 16) tiles of 16 x 16 weights, 32 K bytes each), suh (k
 * float16), svh (n float16). The product y = x W:
 *
 *     xh = H (x * suh)          H: the Hadamard transform of each 128
 *     y' = xh W'                W': the MUL1 values of the codes
 *     y  = (H y') * svh
 *
 * Three kernels: k_e3_had_in (xh as int8, a scale and a sum for each 128),
 * k_e3_gemv (y' of a slice of the inputs: parts), k_e3_had_out (the sum of
 * the parts, the constant of MUL1, the transform, svh). A MUL1 value is
 * (1024 + s) k_inv + k_bias with s the byte sum of code * 0x83DCD12D, so
 * dp4a of the bytes of the product (unsigned) and of x splat in 4 bytes
 * (signed) gives q s in one instruction (the int8 GEMV of ExLlamaV3,
 * exl3_gemv_int8_kernel.cuh, MIT license; here with a scale for each 128
 * values and no tensor cores, so Pascal (dp4a, sm_61) runs it as it is).
 *
 * A warp takes a tile column (16 outputs) of a slice of the inputs; lane l
 * the stream positions 8 l to 8 l + 7 of each tile: rows 2 (l % 4) + {0, 1,
 * 8, 9} of columns l / 4 and l / 4 + 8 (tensor_core_perm of ExLlamaV3).
 * Its 8 codes are in the bits [8 l K + K - 16, 8 l K + 8 K) of the circular
 * stream of the tile (4 words at most): aligned by a funnel shift, then at
 * constant places. The parts of the slices go to their own rows (no
 * atomics: the same bits in every run).
 *
 * A large group (E3_TC_MIN rows or more, on the tensor cores) takes
 * k_e3_mma in place of k_e3_gemv: the same integers on mma.sync m16n8k32
 * (u8 x s8). s (0 to 1020) is l + 256 h with l a byte and h 0 to 3, so two
 * MMAs give the sums of l q and of h q exactly, and s q = l q + 256 h q.
 * The fragment of A (16 outputs x 32 inputs, the two tiles of a tile
 * column at tile rows r and r + 1) takes the 8 codes of a lane as they are:
 * the inputs of the MMA are those of the tiles in another order (k = 4 c + i
 * of a tile is its input 2 c + (i & 1) + 8 (i >> 1)), and the rows of x
 * go to shared memory in that order. The integer of each block of 128
 * inputs of an MMA step (two tile rows) is exact; the float sums run in
 * another order than those of the GEMV (the bits differ a little from
 * k_e3_gemv). */

#define E3_BASE 70
/* The largest int16 value of x16 (k_e3_had_in, k_e3b_had_in): the high byte
 * of 256 h + l (l in [-128, 127]) stays within [-127, 127]. */
#define E3_Q16 32639
#define E3_NT 8             /* rows of x of a block of k_e3_gemv */
#define E3_SLICE_MAX 32     /* blocks of 128 inputs in a slice (the shared memory) */

__host__ __device__ __forceinline__ int kq_e3_k(int type)
{
    return type > E3_BASE && type <= E3_BASE + 8 ? type - E3_BASE : 0;
}

#define E3_KINV 0.0067672729492187500f      /* float16 0x1eee */
#define E3_KBIAS (-10.3828125f)             /* float16 0xc931 */

__device__ __forceinline__ int e3_dp4a_us(uint32_t a, uint32_t b, int c)
{
    return rc_dp4a_us(a, b, c);     /* (port.cuh: a scalar form below sm_61) */
}

/* Code m of a lane from its aligned window A0:A1:A2 (bit 0 the top of A0). */
template <int K, int m>
__device__ __forceinline__ uint32_t e3_code(uint32_t A0, uint32_t A1, uint32_t A2)
{
    constexpr int s = m * K, e = s + 16;
    if constexpr (e <= 32) {
        return (A0 >> (32 - e)) & 0xffffu;
    } else if constexpr (s < 32) {
        return __funnelshift_r(A1, A0, 64 - e) & 0xffffu;
    } else if constexpr (e <= 64) {
        return (A1 >> (64 - e)) & 0xffffu;
    } else if constexpr (s < 64) {
        return __funnelshift_r(A2, A1, 96 - e) & 0xffffu;
    } else {
        return (A2 >> (96 - e)) & 0xffffu;
    }
}

/* The 128-value Hadamard transform in shared memory v (128 threads; scaled
 * by 1 / sqrt(128)); returns the value of thread i. */
__device__ __forceinline__ float e3_fwht128(float *v, float a)
{
    int i = threadIdx.x;
    v[i] = a;
    __syncthreads();
    #pragma unroll
    for (int h = 1; h < 128; h <<= 1) {
        float u = v[i], w = v[i ^ h];
        __syncthreads();
        v[i] = (i & h) ? w - u : u + w;
        __syncthreads();
    }
    return v[i] * 0.08838834764831845f;
}

__device__ __forceinline__ float e3_block_max(float a, float *red)
{
    for (int o = 16; o > 0; o >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    }
    if (threadIdx.x % 32 == 0) {
        red[threadIdx.x / 32] = a;
    }
    __syncthreads();
    a = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    __syncthreads();
    return a;
}

/* e3_fwht128 by one warp, no barrier: lane l holds the values l + 32 j (j
 * 0 to 3) in a; the strides 1 to 16 between the lanes, 32 and 64 within
 * them, in the order of e3_fwht128 (the same sums: the same bits). */
__device__ __forceinline__ void e3_fwht128_w(float *a)
{
    const int lane = threadIdx.x % 32;
    #pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float w = __shfl_xor_sync(0xffffffffu, a[j], h);
            a[j] = (lane & h) ? w - a[j] : a[j] + w;
        }
    }
    float b0 = a[0] + a[1], b1 = a[0] - a[1], b2 = a[2] + a[3], b3 = a[2] - a[3];
    a[0] = (b0 + b2) * 0.08838834764831845f;
    a[1] = (b1 + b3) * 0.08838834764831845f;
    a[2] = (b0 - b2) * 0.08838834764831845f;
    a[3] = (b1 - b3) * 0.08838834764831845f;
}

__device__ __forceinline__ float e3_warp_max(float a)
{
    for (int o = 16; o > 0; o >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    }
    return a;
}

__device__ __forceinline__ float e3_warp_sum(float a)
{
    for (int o = 16; o > 0; o >>= 1) {
        a += __shfl_xor_sync(0xffffffffu, a, o);
    }
    return a;
}

__device__ __forceinline__ float e3_block_sum(float a, float *red)
{
    for (int o = 16; o > 0; o >>= 1) {
        a += __shfl_xor_sync(0xffffffffu, a, o);
    }
    if (threadIdx.x % 32 == 0) {
        red[threadIdx.x / 32] = a;
    }
    __syncthreads();
    a = (red[0] + red[1]) + (red[2] + red[3]);
    __syncthreads();
    return a;
}
__global__ void __launch_bounds__(128) k_e3_had_in(const float *x, size_t ldx, const __half *suh, int k,
                                                   int8_t *xq, float *xs, int *xn, int perm, int x16 = 0);
template <int K, int NT>
__global__ void __launch_bounds__(256) k_e3_gemv(const uint8_t *wm, int k, int n, const int8_t *xq,
                                                 const float *xs, int t, int S, float *part,
                                                 const uint8_t *const *tw = nullptr, int it0 = 0,
                                                 const int *ik = nullptr);

#define E3_TC_MIN 32         /* the rows of a group from which k_e3_mma runs */
#define E3_BN 64             /* rows of x of a block of k_e3_mma */
#define E3_XS 144            /* the bytes of a row of x in shared memory (128 + 16: aligned, no bank conflicts) */
#define E3_XS16 272          /* (int16 x: 256 + 16) */

__device__ __forceinline__ void e3_mma_u8s8(int *c, const uint32_t *a, const uint32_t *b)
{
#if RC_SM80
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    __trap();
#endif
}

/* The l and h bytes of the four codes m0 .. m0 + 3 of a lane (A0:A1:A2 its
 * aligned window), packed for a register of the A fragment. */
template <int K, int m0>
__device__ __forceinline__ void e3_lh(uint32_t A0, uint32_t A1, uint32_t A2, uint32_t &l, uint32_t &h)
{
    uint32_t s0 = e3_dp4a_us(e3_code<K, m0>(A0, A1, A2) * 0x83DCD12Du, 0x01010101u, 0);
    uint32_t s1 = e3_dp4a_us(e3_code<K, m0 + 1>(A0, A1, A2) * 0x83DCD12Du, 0x01010101u, 0);
    uint32_t s2 = e3_dp4a_us(e3_code<K, m0 + 2>(A0, A1, A2) * 0x83DCD12Du, 0x01010101u, 0);
    uint32_t s3 = e3_dp4a_us(e3_code<K, m0 + 3>(A0, A1, A2) * 0x83DCD12Du, 0x01010101u, 0);
    l = __byte_perm(__byte_perm(s0, s1, 0x0040), __byte_perm(s2, s3, 0x0040), 0x5410);
    h = __byte_perm(__byte_perm(s0, s1, 0x0051), __byte_perm(s2, s3, 0x0051), 0x5410);
}

/* The parts of y' of a large group (as k_e3_gemv): block (ob + slice (n /
 * 128), chunk of E3_BN rows); warp w the tile column 8 ob + w (16 outputs)
 * for the E3_BN rows, over the blocks of 128 inputs [b0, b1) of the slice.
 * Each block of inputs: its rows of x (xq in the order of the MMA inputs:
 * k_e3_had_in perm) in shared memory, two buffers, the next block read to
 * registers meanwhile; then 4 steps of two tile rows: the codes of the lane
 * to the l and h fragments, two MMAs for each 8 rows. */
/* The body of k_e3_mma for output block ob of slice s: the nt rows r0,
 * r0 + rs, .. of x (and of the part of the slice: part rows of t); a group
 * of the experts (k_e3g_mma) takes the rows of the pairs of a tile (gate 2 p,
 * up 2 p + 1 of the items). */
template <int K, bool X16 = false>
__device__ __forceinline__ void e3_mma_body(const uint8_t *wm, int k, int n, const int8_t *xq, const float *xs,
                                            int t, int S, float *part, int ob, int s, int r0, int rs, int nt)
{
    /* X16: each block of 128 values of a row of x is 256 bytes, the high
     * bytes then the low bytes of the int16 values (k_e3b_had_in x16) */
    constexpr int XB = X16 ? 256 : 128, XS = X16 ? E3_XS16 : E3_XS, NX = XB / 64;
    __shared__ __align__(16) uint8_t xsh2[2][E3_BN * XS];
    __shared__ float ssh2[2][E3_BN];
    const int nb = k / 128;
    const int b0 = s * nb / S, b1 = (s + 1) * nb / S;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int g = lane / 4, c = lane % 4;
    const int tj = 8 * ob + warp, tn = n / 16;
    constexpr int W = 8 * K;
    const int first = 8 * lane * K + K - 16 + 256 * K;
    const int fw = first >> 5, off = first & 31;
    const int i0 = fw % W, i1 = (fw + 1) % W, i2 = (fw + 2) % W, i3 = (fw + 3) % W;
    float facc[E3_BN / 8][4];
    #pragma unroll
    for (int q = 0; q < E3_BN / 8; ++q) {
        facc[q][0] = facc[q][1] = facc[q][2] = facc[q][3] = 0.f;
    }
    const size_t step = (size_t)tn * W;
    /* the rows of x of a block: E3_BN x XB / 16 int4, NX of them a thread */
    int4 nx[NX];
    float ns = 0.f;
    auto fetch = [&](int b) {
        #pragma unroll
        for (int e = 0; e < NX; ++e) {
            int u = threadIdx.x + 256 * e, jj = u / (XB / 16);
            nx[e] = jj < nt ? *((const int4 *)(xq + ((size_t)(r0 + jj * rs) * k + 128 * b) * (XB / 128)) +
                                u % (XB / 16))
                            : make_int4(0, 0, 0, 0);
        }
        ns = threadIdx.x < nt ? xs[(size_t)(r0 + (int)threadIdx.x * rs) * nb + b] : 0.f;
    };
    auto store = [&](int buf) {
        #pragma unroll
        for (int e = 0; e < NX; ++e) {
            int u = threadIdx.x + 256 * e;
            *(int4 *)(xsh2[buf] + (u / (XB / 16)) * XS + 16 * (u % (XB / 16))) = nx[e];
        }
        if (threadIdx.x < E3_BN) {
            ssh2[buf][threadIdx.x] = ns;
        }
    };
    /* X16: the rows of a block straight to shared memory (cp.async; the
     * registers of fetch spilled), the rows past nt zeros once */
    auto issue = [&](int b, int buf) {
        #pragma unroll
        for (int e = 0; e < NX; ++e) {
            int u = threadIdx.x + 256 * e, jj = u / (XB / 16);
            if (jj < nt) {
                cp_async16(xsh2[buf] + jj * XS + 16 * (u % (XB / 16)),
                           (const int4 *)(xq + ((size_t)(r0 + jj * rs) * k + 128 * b) * (XB / 128)) +
                               u % (XB / 16));
            }
        }
        if ((int)threadIdx.x < nt) {
            cp_async4(&ssh2[buf][threadIdx.x], xs + (size_t)(r0 + (int)threadIdx.x * rs) * nb + b);
        }
        cp_async_commit();
    };
    if (b0 < b1) {
        if constexpr (X16) {
            for (int u = threadIdx.x; u < 2 * E3_BN * (XB / 16); u += 256) {
                int bf = u / (E3_BN * (XB / 16)), v = u % (E3_BN * (XB / 16)), jj = v / (XB / 16);
                if (jj >= nt) {
                    *(int4 *)(xsh2[bf] + jj * XS + 16 * (v % (XB / 16))) = make_int4(0, 0, 0, 0);
                }
            }
            if ((int)threadIdx.x >= nt && threadIdx.x < E3_BN) {
                ssh2[0][threadIdx.x] = ssh2[1][threadIdx.x] = 0.f;
            }
            issue(b0, 0);
        } else {
            fetch(b0);
            store(0);
        }
    }
    for (int b = b0; b < b1; ++b) {
        const int buf = (b - b0) & 1;
        if constexpr (X16) {
#if RC_SM80
            asm volatile("cp.async.wait_group 0;\n" ::);
#endif
        }
        __syncthreads();
        if (b + 1 < b1) {
            if constexpr (X16) {
                issue(b + 1, buf ^ 1);
            } else {
                fetch(b + 1);
            }
        }
        const uint8_t *xsh = xsh2[buf];
        float sc[E3_BN / 8][2];
        #pragma unroll
        for (int q = 0; q < E3_BN / 8; ++q) {
            sc[q][0] = ssh2[buf][8 * q + 2 * c];
            sc[q][1] = ssh2[buf][8 * q + 2 * c + 1];
        }
        const uint32_t *p = (const uint32_t *)wm + ((size_t)(8 * b) * tn + tj) * W;
        #pragma unroll
        for (int pr = 0; pr < 4; ++pr) {
            uint32_t al[4], ah[4];
            #pragma unroll
            for (int h2 = 0; h2 < 2; ++h2) {
                const uint32_t *pt = p + (size_t)(2 * pr + h2) * step;
                uint32_t a0 = __ldg(pt + i0), a1 = __ldg(pt + i1), a2 = __ldg(pt + i2), a3 = __ldg(pt + i3);
                uint32_t A0 = __funnelshift_l(a1, a0, off), A1 = __funnelshift_l(a2, a1, off);
                uint32_t A2 = __funnelshift_l(a3, a2, off);
                e3_lh<K, 0>(A0, A1, A2, al[2 * h2], ah[2 * h2]);           /* output g */
                e3_lh<K, 4>(A0, A1, A2, al[2 * h2 + 1], ah[2 * h2 + 1]);   /* output g + 8 */
            }
            /* the integer of the 32 inputs of the step (exact), then the
             * scale of the block (few registers: two blocks an SM); X16:
             * s x = 256 s xh + s xl, a pass for the high bytes (the scale
             * times 256: exact), then one for the low bytes */
            #pragma unroll
            for (int pl = 0; pl < (X16 ? 2 : 1); ++pl) {
                const float f = X16 && pl == 0 ? 256.f : 1.f;
                #pragma unroll
                for (int q = 0; q < E3_BN / 8; ++q) {
                    const uint8_t *xr = xsh + (8 * q + g) * XS + 32 * pr + 4 * c + 128 * pl;
                    uint32_t bb[2] = {*(const uint32_t *)xr, *(const uint32_t *)(xr + 16)};
                    int il[4] = {0, 0, 0, 0}, ih[4] = {0, 0, 0, 0};
                    e3_mma_u8s8(il, al, bb);
                    e3_mma_u8s8(ih, ah, bb);
                    if constexpr (X16) {
                        facc[q][0] += f * sc[q][0] * (float)(il[0] + 256 * ih[0]);
                        facc[q][1] += f * sc[q][1] * (float)(il[1] + 256 * ih[1]);
                        facc[q][2] += f * sc[q][0] * (float)(il[2] + 256 * ih[2]);
                        facc[q][3] += f * sc[q][1] * (float)(il[3] + 256 * ih[3]);
                    } else {
                        facc[q][0] += sc[q][0] * (float)(il[0] + 256 * ih[0]);
                        facc[q][1] += sc[q][1] * (float)(il[1] + 256 * ih[1]);
                        facc[q][2] += sc[q][0] * (float)(il[2] + 256 * ih[2]);
                        facc[q][3] += sc[q][1] * (float)(il[3] + 256 * ih[3]);
                    }
                }
            }
        }
        if constexpr (!X16) {
            if (b + 1 < b1) {
                store(buf ^ 1);
            }
        }
    }
    #pragma unroll
    for (int q = 0; q < E3_BN / 8; ++q) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            int jj = 8 * q + 2 * c + e;
            if (jj < nt) {
                float *o = part + ((size_t)s * t + r0 + jj * rs) * n + 16 * tj;
                o[g] = E3_KINV * facc[q][e];
                o[g + 8] = E3_KINV * facc[q][2 + e];
            }
        }
    }
}
template <int K, bool X16 = false>
__global__ void __launch_bounds__(256, 2) k_e3_mma(const uint8_t *wm, int k, int n, const int8_t *xq,
                                                const float *xs, int t, int S, float *part);
template <int K, bool X16>
__global__ void __launch_bounds__(256, 2) k_e3g_mma(const gp_rec *r, const int64_t *e, int mode,
                                                 const uint8_t *const *tw, const int *ik, int k, int n,
                                                 const int8_t *xq, const float *xs, int ni, float *part,
                                                 int w0, int wn);
int e3_mma_slices(int64_t t, int k, int n);
int e3_tc_on(void);
__global__ void __launch_bounds__(128) k_e3_had_out(const float *part, int S, int t, int n, const float *xs,
                                                    const int *xn, int nb, const __half *svh, float *out,
                                                    size_t ldo, float cap);
__global__ void __launch_bounds__(128) k_e3b_had_in(const float *x, size_t ldx, const int *xr,
                                                    const uint8_t *const *tw, const uint8_t *const *su, int k,
                                                    int i0, int8_t *xq, float *xs, int *xn, int perm, int64_t nv,
                                                    int x16 = 0);
__global__ void __launch_bounds__(128) k_e3b_had_out(const float *part, int S, int ni, int n, const float *xs,
                                                     const int *xn, int nb, const uint8_t *const *tw,
                                                     const uint8_t *const *sv, int i0, float *out, size_t ldo,
                                                     int64_t nv);

/* The batch transforms of rows items: a warp for each block of 128 values,
 * a grid of x alone (4096 tokens of Qwen3.8 are 90112 items of gate and up:
 * more than the 65535 of gridDim.y). */
#define E3_ROWS_MAX 65535
void e3b_had_in_rows(int nb, int rows, cudaStream_t s, const float *x, size_t ldx, const int *xr,
                            const uint8_t *const *tw, const uint8_t *const *su, int k, int8_t *xq, float *xs,
                            int *xn, int perm = 0, int x16 = 0);
void e3b_had_out_rows(int nob, int rows, cudaStream_t s, const float *part, int S, int ni, int n,
                             const float *xs, const int *xn, int nb, const uint8_t *const *tw,
                             const uint8_t *const *sv, float *out, size_t ldo);
int e3_nt(int64_t t);
int e3_slices(int64_t t, int k, int n);
size_t e3_ws_bytes(int64_t t, int k, int n, int x16 = 0);
int e3_linear_launch(const uint8_t *w, int K, int n, int k, const float *x, size_t ldx, int64_t t,
                            float *out, size_t ldo, uint8_t *ws, size_t ws_n, float cap, cudaStream_t s,
                            int tc = 0, int x16 = 0);
extern uint8_t *e3_lib_ws;
extern size_t e3_lib_ws_n;
int e3_lib_linear(const void *w, int K, int n, int k, const float *x, int t, float *out, float cap,
                         int x16);
extern "C" int rc_gpu_e3_linear(const void *w, int K, int n, int k, const float *x, int t, float *out,
                                float cap);
extern "C" int rc_gpu_e3_linear_x16(const void *w, int K, int n, int k, const float *x, int t, float *out);
__global__ void k_e3h_setup(const gp_rec *r, const int64_t *e, int P, int Kr, int Kd, int Ks,
                            const uint8_t **tw, const uint8_t **su, const uint8_t **sv, int *xr);
int e3b_slices(int ni, int k, int n);
size_t e3_al(size_t n);
int e3_x16_on(void);
int64_t e3_win(int64_t P);
size_t e3h_ws_bytes(int64_t P, int hidden, int inner, int x16 = 0);
void e3b_gemv(int K, const uint8_t *const *tw, int k, int n, const int8_t *xq, const float *xs, int ni,
                     int S, float *part, int i0, int cnt, cudaStream_t s, const int *ik = nullptr);
int e3_hot_moe_launch(const gp_rec *dr, const int64_t *denv, int t, int k, int hidden, int inner,
                             int Kr, int Kd, int Ks, int shared, const float *x, float *act, const float *act2,
                             float *de, int sum, int rot, uint8_t *ws, size_t ws_n, cudaStream_t s);
__global__ void k_e3g_setup(const gp_rec *r, const int64_t *e, int P, int Kr, int Kd, int Ks,
                            const uint8_t **tw, const uint8_t **su, const uint8_t **sv, int *xr, int *ik, int w0);
void e3g_mma(int K, int mode, const gp_rec *dr, const int64_t *denv, const uint8_t *const *tw, const int *ik,
                    int k, int n, const int8_t *xq, const float *xs, int ni, float *part, unsigned tiles,
                    cudaStream_t s, int x16, int w0, int wn);
int e3_group_moe_launch(int phase, const gp_rec *dr, const int64_t *denv, int P, int hidden, int inner,
                               int Kr, int Kd, int Ks, const float *x, float *act, const float *act2, float *de,
                               uint8_t *ws, size_t ws_n, cudaStream_t s, unsigned tiles = 0, int tc = 0, int w0 = 0);

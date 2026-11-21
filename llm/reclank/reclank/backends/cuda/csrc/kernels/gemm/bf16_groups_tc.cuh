/* The interface of bf16_groups_tc.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once
/* ---------- bfloat16 products of large groups on the tensor cores ----------
 * RECLANK_DENSE=bf16 (Qwen3.8 with its dense matrices as they are): the
 * products of a prompt group ran in k_kq_gemm (float32, no tensor cores):
 * 4.6 s of 20 s for 8192 tokens. Here x goes to bfloat16 (k_to_bf16, round
 * to nearest even; bfloat16 has the range of float32, so no clamp), and
 * mma.sync m16n8k16 bf16 with float32 sums takes the bfloat16 rows of w as
 * they are. The tile is that of k_enc_gemm_tc: 128 tokens by 128 rows, 8
 * warps, steps of BHK columns in two buffers.
 *
 * out[(orow0 + m) * ldo + n] = sum_c x[(xrow0 + m) * ldx + c] w[n * cols + c]
 * for m < t, n < rows; xrow0 and orow0 (or null: 0) are read on the device
 * (the rows of the shared expert in the pairs of a group MoE). */
__device__ __forceinline__ void mma16816_bf16(float *c, const uint32_t *a, const uint32_t *b)
{
#if RC_SM80
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    __trap();
#endif
}

/* four 8 x 8 matrices of 16-bit values of shared memory (ldmatrix x4): lane l
 * gives the address of row l % 8 of matrix l / 8; thread (g, c) gets the
 * values (2c, 2c + 1) of row g of each, as four 32-bit loads of the same
 * places would (the same registers, so the same products) */
__device__ __forceinline__ void ldsm_x4(uint32_t *d, const void *p)
{
#if RC_SM80
    const unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a));
#else
    __trap();
#endif
}

/* rows of n values from x (row stride ldx, from row xrow0 or its device
 * value) to bfloat16 rows of n values in y */
__device__ __forceinline__ uint16_t f2bf_rn(float v)
{
    uint32_t u = __float_as_uint(v);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
__global__ void k_to_bf16(const float *x, size_t ldx, const int *xrow0, uint16_t *y, int rows, int n,
                          uint16_t *ylo = NULL);

/* X2: x = hi + lo, two bfloat16 planes (xlo: lo), two products for each
 * fragment of w, in the same float32 sums: the bits of x of a float32
 * product but for about 16 of them (in place of 8). */
#define BF_SMEM(X2) ((size_t)2 * ((1 + (X2)) * T2M + T2N) * (BHK + 8) * 2)
/* W12: w holds KQ_BF12 rows (backends/cpu/csrc/kernels/kq; KQ_BF12 below): a step of BHK
 * = 32 columns is one group of each row. The step copies the bytes of the
 * group as they are (the sign and mantissa bytes, 32 a row; the gap nibbles,
 * 16; the word of the group exponent) into shared memory in place of bs, and
 * each thread makes the bfloat16 bits of its fragments of w from them
 * (bf12_frag): no copy of w in bfloat16, the bits of k_bf12_to_bf16. */
#define BF12_LO 48          /* bytes of a row of the lo bytes in shared memory (32 + 16: no bank conflict) */
/* Two values in the two 16-bit lanes of a word: the bytes b of lo and the
 * gaps of hi (>> sh) spread to the lanes, the exponent E - gap from E + 256
 * (no borrow out of a lane), and the zero code (gap 15, b 0x80) by
 * __vcmpeq2. */
__device__ __forceinline__ uint32_t bf12_frag(uint32_t lo, uint32_t hi, int sh, uint32_t E2)
{
    uint32_t b = __byte_perm(lo, 0, 0x4140);
    uint32_t gap = (__byte_perm(hi, 0, 0x4140) >> sh) & 0x000f000fu;
    uint32_t ex = (E2 - gap) & 0x00ff00ffu;
    uint32_t v = (b & 0x00800080u) << 8 | ex << 7 | (b & 0x007f007fu);
    return v & ~__vcmpeq2(b | gap << 8, 0x0f800f80u);
}

/* NF: blockIdx.x is the tile of rows of w (else of tokens), so the blocks that
 * read the same tokens run together and x comes from DRAM one time: for many
 * more tokens than rows (MuQ's convs, 32000 x 4608 into 512: 8.45 -> 7.28 ms;
 * the bits are the same). */
/* GX: the rows of x are gathered (ENC_GATHER_MM, an im2col without its
 * copy): row m of x is gnb blocks of cols / gnb values, block j row gidx[m gnb
 * + j] of the bfloat16 rows x (and xlo) of cols / gnb values, or zeros where it
 * is < 0; cols / gnb a multiple of BHK, so a step reads one block. */
/* F16: x and w are float16 values (mma16816 in place of mma16816_bf16: the
 * checkpoint's own float16 matrices of ENC_LINEAR wbf 2), each product from
 * zero; the rest as is. */
template <int F16>
__device__ __forceinline__ void mma_x(float *c, const uint32_t *a, const uint32_t *b)
{
    if (F16) {
        /* from zero, then added rounded to nearest: the tensor cores truncate as
         * they add into c, a bias of about -1e-7 a product (Whisper's fc2) */
        float z[4] = {0.f, 0.f, 0.f, 0.f};
        mma16816(z, a, b);
        c[0] += z[0];
        c[1] += z[1];
        c[2] += z[2];
        c[3] += z[3];
    } else {
        mma16816_bf16(c, a, b);
    }
}
template <int X2, int W12 = 0, int NF = 0, int GX = 0, int F16 = 0, int SK = 0>
__global__ void __launch_bounds__(256) k_gemm_bf16_tc(const uint16_t *x, const uint16_t *w, float *out,
                                                      size_t ldo, const int *orow0, int t, int rows,
                                                      int cols, const uint16_t *xlo, const int *gidx = NULL,
                                                      int gnb = 1, const float *xinv = NULL);
int bf16_tc_on(void);
void gg_gemm_bf16(const float *x, size_t ldx, const int *xrow0, const uint16_t *w, float *out,
                         size_t ldo, const int *orow0, int t, int rows, int cols, uint16_t *xb,
                         cudaStream_t s, int w12 = 0, int x1 = 0, int xready = 0);

/* The split K of the bfloat16 rows' products of a program that asks for it (load bit 64, g->sk:
 * Nemotron-Labs-Sigma's passes of 32 and 64 rows). The 128 x 128 tiles of k_gemm_bf16_tc have few
 * blocks for few tokens (8 for a matrix of 1024 rows, 32 for 4096 on 82 SMs), and each step of a
 * block waits on 8 KB of w: an 8B model's matrices ran at about 155 GB/s at 64 rows.
 *
 * Up to BS_TMAX tokens: k_bf16_skinny, no shared memory. A warp takes 8 rows of w (n8) and every
 * token (up to 4 m16 tiles) over a part of the columns. In each step of 32 columns a thread loads
 * 16 bytes of its row (lane g = row, c = 8 columns), and those 8 values feed two mma m16n8k16
 * products: the step's columns are taken in the order 8c, 8c + 1, 8c + 2, 8c + 3 (the first product's
 * k 2c, 2c + 1, 2c + 8, 2c + 9), then 8c + 4 ... 8c + 7, for w and x alike (the same sum, another
 * order). x as two bfloat16 planes (or one: the program's x1) from the read-only cache (the whole of
 * x is 1 MB at 64 x 4096: L2). BS_U steps' loads of w are issued before their products.
 * More tokens, up to BF_SK_TMAX: k_gemm_bf16_tc with SK.
 *
 * The parts: at least 4 blocks an SM (skinny), each at least BS_U steps of 32 columns; the tiles of 65
 * to 128 tokens in the parts of the least waves times steps (bf16_sk_plan); else 2 blocks an SM, each
 * at least 8 steps. k_sk_sum adds them in order. bf16_sk_plan gives the parts and the columns of a part;
 * 1 part: the products write out directly. */
#define BF_SK_TMAX 128
#define BS_TMAX 64
#define BS_U 4
int bf16_sk_plan(int t, int rows, int cols, int *kper);
int bf16_sk_splits(int t, int rows, int cols);
template <int X2>
__global__ void __launch_bounds__(256) k_bf16_skinny(const uint16_t *xh, const uint16_t *xl, const uint16_t *w,
                                                     float *out, size_t ldo, int t, int rows, int cols, int kper);
__global__ void k_sk_sum(const float *skp, int S, float *out, size_t ldo, const int *orow0, int t, int rows);
void gg_gemm_bf16_sk(const float *x, size_t ldx, const int *xrow0, const uint16_t *w, float *out,
                            size_t ldo, const int *orow0, int t, int rows, int cols, uint16_t *xb, float *skp,
                            int S, cudaStream_t s, int x1 = 0);
__global__ void k_to_bf16_p128(const float *x, size_t ldx, uint16_t *y, int rows, int n, uint16_t *ylo);
template <int X2>
__global__ void __launch_bounds__(256) k_bf12_skinny(const uint16_t *xh, const uint16_t *xl, const uint8_t *w,
                                                     float *out, size_t ldo, int t, int rows, int cols, int kper);
int bf12_sk_ok(int t, int cols);
void gg_gemm_bf12_sk(const float *x, size_t ldx, const uint8_t *w, float *out, size_t ldo, int t, int rows,
                            int cols, uint16_t *xb, float *skp, cudaStream_t s, int x1 = 0);
__global__ void k_to_f16_blocks(const float *x, int rows, int cols, __half *hi, __half *lo, float *inv,
                                float imin, float imax);

__global__ void k_enc_bias_clamp(float *y, const float *b, int rows, int cols, float lo, float hi);
void gg_gemm_f16(const float *x, const uint16_t *w, const float *bias, float *out, int t, int rows,
                        int cols, uint16_t *xb, float imin, float imax, float omin, float omax, cudaStream_t s);
void gg_gemm_bf12_gather(const float *x, int src, int gc, const int *idx, int nb, const uint8_t *w,
                                float *out, int t, int rows, uint16_t *xb, cudaStream_t s, int xready);

/* RECLANK_GPU_BF12_FUSED: 1 (the default) the KQ_BF12 matrices of a large
 * group in k_gemm_bf16_tc<X2, 1> (the groups decoded into the fragments);
 * 0: chunks of bfloat16 rows in a scratch (gg_gemm_bf12), for a test. The
 * dense shapes of Qwen3.8 at 512 tokens (the 3090 at its 200 W cap): fused
 * 1.08-1.11 times the bfloat16 time, the scratch 1.07-1.35 (2.0 for 320 x
 * 10240); 2048 tokens: 1.10, 1.02-1.07. Without the decode (a test) the
 * fused kernel took 1.08: the cost is the three copies of a row of a step
 * (lo, hi, the exponent), not the decode. A decode of each tile once into
 * shared memory (an extra barrier a step) took 1.14. */
/* the tokens of an X1 product of KQ_BF12 rows from which it decodes its rows once (gg_gemm_bf12's chunks)
 * in place of in each tile of tokens */
#define BF12_CHUNK_T 1024
int bf12_fused_on(void);

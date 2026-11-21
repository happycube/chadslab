/* The interface of encoders.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once
/* The shapes of the encoders' launches (the runner's and the entry points'), and the SMs of the GPU. */
#define ELN_V 8
#define EGN_R 256
#define EKV_C 128
#define EAR_W 8
#define EAR_K 32
#define EA_Q 64
#define EAX_SMEM(HP) ((size_t)4 * 64 * ((HP) + 8) * sizeof(uint16_t))   /* 4 planes of EA_K rows of HP + 8 */
#define EAT_Q 128
#define EAT_K 32
#define EAT_SMEM(HP, BQ, HALF) ((size_t)((BQ) * (HP) + EAT_K * ((HALF) ? 64 : (HP) + 4) + \
                                         (BQ) * ((HALF) ? EAT_K : EAT_K + 4)) * sizeof(float))

static inline int enc_sms(void)
{
    static int n = 0;
    if (n == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
        n = n > 0 ? n : 1;
    }
    return n;
}

/* ---- The media encoders ---------------------------------------------------
 *
 * The kernels of the records GP_ENC_* (the encoders of images and audio,
 * reclank/encoders/runtime.py, as programs). The arrays are row major. */

#define EG_T 64
#define EG_K 16

/* F20 rows: kernels/quant/f20.cuh. The float32 value of row w at column kc. */
__device__ __forceinline__ float f20_at(const uint8_t *w, int k, int kc)
{
    const int g = kc >> 5, j = kc & 31;
    const int gap = (w[2 * (size_t)k + 16 * g + (j & 15)] >> (4 * (j >> 4))) & 15;
    return f20_val(((const uint16_t *)w)[kc], gap, w[2 * (size_t)k + k / 2 + g]);
}
__global__ void k_enc_gemm(const float *x, const void *w, int wbf, const float *b, float *y,
                           int n, int m, int k, float imin, float imax, float omin, float omax);

/* k_enc_gemm of float32 W (wbf 0) in tiles of 16 ETM x 16 ETN values of y
 * (ETM, ETN: 8 or 4): a block of 256 threads, ETM x ETN values a thread, k in
 * steps of 8 through shared memory (two buffers, the next step's values
 * loaded into registers while this one's products run; float4 loads where k
 * is a multiple of 4). Each value of y is k_enc_gemm's: fmaf(x, w, acc) over
 * k in order from 0 (the zeros past k change nothing), + b, the clamps: the
 * same bits. F20: W F20 rows (k a multiple of 32), thread tid < BN loading 8 values of k of row
 * tid of W's tile (f20_load8), decoded to their float32 (f20_dec8) as it stores them: the bits of
 * float32 W of the decoded values. */
#define ESG_K 8
template <int ETM, int ETN, bool F20>
__global__ void __launch_bounds__(256) k_enc_sgemm(const float *x, const void *w, const float *b, float *y,
                                                   int n, int m, int k, float imin, float imax, float omin,
                                                   float omax);

/* k_enc_sgemm in the largest tiles of which there are enough for the SMs
 * (128 x 128, 64 x 128, 64 x 64); f20: W F20 rows. */
template <bool F20>
static void enc_sgemm_t(const float *x, const void *w, const float *b, float *y, int n, int m, int k, float imin,
                        float imax, float omin, float omax, int sms, cudaStream_t s)
{
    auto blocks = [&](int bm, int bn) { return (long)((n + bm - 1) / bm) * ((m + bn - 1) / bn); };
    if (blocks(128, 128) >= sms) {
        k_enc_sgemm<8, 8, F20><<<dim3((unsigned)((m + 127) / 128), (unsigned)((n + 127) / 128)), 256, 0, s>>>(
            x, w, b, y, n, m, k, imin, imax, omin, omax);
    } else if (blocks(64, 128) >= sms) {
        k_enc_sgemm<4, 8, F20><<<dim3((unsigned)((m + 127) / 128), (unsigned)((n + 63) / 64)), 256, 0, s>>>(
            x, w, b, y, n, m, k, imin, imax, omin, omax);
    } else {
        k_enc_sgemm<4, 4, F20><<<dim3((unsigned)((m + 63) / 64), (unsigned)((n + 63) / 64)), 256, 0, s>>>(
            x, w, b, y, n, m, k, imin, imax, omin, omax);
    }
}
void enc_sgemm(const float *x, const void *w, int f20, const float *b, float *y, int n, int m, int k,
                      float imin, float imax, float omin, float omax, int sms, cudaStream_t s);
template <int T>
__global__ void __launch_bounds__(256) k_kq_f20_gemv(const uint8_t *w, int rows, int cols, const float *x, float *out);
int kq_f20_linear(const float *x, const uint8_t *w, int rows, int cols, int t, float *out, cudaStream_t s);
template <int ETM, int ETN>
__global__ void __launch_bounds__(256) k_enc_conv_mm(const float *src, const int *idx, const float *w,
                                                     const float *b, const float *res, const float *slope,
                                                     float *y, int n, int m, int taps, int cin, const int *scat,
                                                     int blk);
__global__ void __launch_bounds__(256) k_enc_conv_mm16(const float *src, const int *idx, const float *w,
                                                       const float *b, const float *res, const float *slope,
                                                       float *y, int n, int m, int taps, int cin, const int *scat,
                                                       int blk);

/* ENC_CONV_MM of bfloat16 W (wbf 1) on the tensor cores: the implicit im2col's x (float32 rows of src) rounded
 * to bfloat16 (to nearest even) as it is gathered, W's bfloat16 rows (rounded once by the program), mma.sync
 * m16n8k16 with float32 sums; then the epilogue of k_enc_conv_mm (+ b, + res, PReLU, scat). Not the bits of the
 * float32 records: the products of bfloat16 values (SeedVR2's official VAE runs in bfloat16). Tiles of 128 rows x
 * 128 outputs, 8 warps of 64 x 32, k in steps of 32 (cin a multiple of 32: a step within one tap, the tap and
 * its channel offset carried from step to step); W by cp.async, x through registers while a step's products run. */
#define CTC_M 128
#define CTC_N 128
#define CTC_K 32
__device__ __forceinline__ void mma16816_bf16_enc(float *c, const uint32_t *a, const uint32_t *b)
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

__device__ __forceinline__ uint32_t enc_bf2(float lo, float hi)
{
    uint32_t a = __float_as_uint(lo), b = __float_as_uint(hi);
    a = (a + 0x7fffu + ((a >> 16) & 1u)) >> 16;
    b = (b + 0x7fffu + ((b >> 16) & 1u)) >> 16;
    return a | (b << 16);
}

__device__ __forceinline__ void mma16816_f16_enc(float *c, const uint32_t *a, const uint32_t *b)
{
#if RC_SM80
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    __trap();
#endif
}

/* two float32 values to float16 (to nearest even), saturated at +-65504 (a NaN stays NaN) */
__device__ __forceinline__ uint32_t enc_h2(float lo, float hi)
{
    const __half2 h = __floats2half2_rn(fminf(fmaxf(lo, -65504.f), 65504.f), fminf(fmaxf(hi, -65504.f), 65504.f));
    return *(const uint32_t *)&h;
}
template <int XM, bool H, bool GATHER>
__global__ void __launch_bounds__(256) k_enc_conv_tc(const void *src, const int *idx, const uint16_t *w,
                                                     const float *b, const float *res, const float *slope,
                                                     float *y, int n, int m, int taps, int cin, const int *scat,
                                                     int blk, float imin, float imax, float omin, float omax);
void enc_linear_w16h(const float *x, const uint16_t *w, const float *b, float *y, int n, int m, int k, float imin,
                     float imax, float omin, float omax, cudaStream_t s);

/* I16 rows (W16I's, and x's: ENC_I16_PACK): values in groups of 64 along the row, each group an int16 q of each
 * value with a float32 scale s (the value q s): q = rint(v 32639 / mx) (mx the group's largest |v|; mx 0, or not
 * finite: q 0, s 0), s = mx / 32639; q as two int8, hi = floor((q + 128) / 256) and lo = q - 256 hi. A row of k
 * values: hi (k bytes), lo (k bytes), the k / 64 scales, padded to 16 bytes (i16_row_bytes). */
__host__ __device__ __forceinline__ size_t i16_row_bytes(int k)
{
    return ((size_t)2 * k + 4 * (size_t)(k / 64) + 15) / 16 * 16;
}

/* the group's inverse (32639 / mx) and scale (mx / 32639) of its largest |v| */
__device__ __forceinline__ void i16_scale(float mx, float &inv, float &sc)
{
    const bool ok = mx > 0.f && mx <= 3.402823466e38f;
    inv = ok ? __fdiv_rn(32639.f, mx) : 0.f;
    sc = ok ? __fdiv_rn(mx, 32639.f) : 0.f;
}

/* four values to their hi and lo bytes (packed in two words) */
__device__ __forceinline__ void i16_q4(float a, float b, float c, float d, float inv, uint32_t &h, uint32_t &l)
{
    const float v[4] = {a, b, c, d};
    h = l = 0u;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        int q = __float2int_rn(__fmul_rn(v[e], inv));
        q = q > 32639 ? 32639 : q < -32639 ? -32639 : q;
        const int hi = (q + 128) >> 8, lo = q - (hi << 8);
        h |= (uint32_t)(hi & 255) << (8 * e);
        l |= (uint32_t)(lo & 255) << (8 * e);
    }
}

/* four 8 x 16-byte matrices of shared memory (ldmatrix x4, b16): the int8 fragments of m16n8k32 */
__device__ __forceinline__ void ldsm_x4_enc(uint32_t *d, const void *p)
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

__device__ __forceinline__ void mma16832_s8_enc(int *c, const uint32_t *a, const uint32_t *b)
{
#if RC_SM80
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    __trap();
#endif
}
__global__ void k_enc_i16_pack(const float *x, uint8_t *y, int64_t rows, int cols);

/* ENC_CONV_MM of W16I rows on the tensor cores (wbf 5: x float32, each group of 64 of a gathered row quantized
 * as it is loaded, as ENC_I16_PACK; wbf 6: x's rows I16 already, ENC_I16_PACK's: the same bits), and ENC_LINEAR's
 * wbf 8 (GATHER false: src's rows, the input and output clamps). Each group of 64 k: mma.sync m16n8k32 s8 of hi
 * hi, hi lo and lo hi with int32 sums (lo lo left out), then the float32 sum += (256 hh + (hl + lh)) 256 s_x s_w.
 * Tiles of 128 rows x 64 outputs, 8 warps of 32 x 32, a group a buffer (x's one, W's two: 41.5 KB); cin (k) a
 * multiple of 64. */
#define CI_M 128
#define CI_N 64
#define CI_K 64
template <int XM, bool GATHER>
__global__ void __launch_bounds__(256) k_enc_conv_i16(const void *src, const int *idx, const uint8_t *w,
                                                      const float *b, const float *res, const float *slope,
                                                      float *y, int n, int m, int taps, int cin, const int *scat,
                                                      int blk, float imin, float imax, float omin, float omax);
void enc_linear_w16i(const float *x, const uint8_t *w, const float *b, float *y, int n, int m, int k, float imin,
                     float imax, float omin, float omax, cudaStream_t s);
__global__ void __launch_bounds__(256) k_enc_gemm_f20tc(const float *x, const uint8_t *w, const float *b, float *y,
                                                        int n, int m, int k, float imin, float imax, float omin,
                                                        float omax);
template <int NTM, int NTN, int BN, int KC>
__global__ void __launch_bounds__(256, 2) k_enc_conv_mm_nar(const float *src, const int *idx, const float *w,
                                                         const float *b, const float *res, const float *slope,
                                                         float *y, int n, int taps, int cin);
void enc_conv_mm(const float *src, const int *idx, const float *w, const float *b, const float *res,
                        const float *slope, float *y, int n, int m, int taps, int cin, const int *scat, int blk,
                        int sms, cudaStream_t s, int wbf);

/* ENC_CONV3: a 3 x 3 conv (zero padding) of an H x W image of pixel rows by direct tiles: a block
 * 8 x 32 pixels of all M outputs; for each chunk of 8 input channels the tile with its border (10 x
 * 34 pixels) and the chunk's 9 x 8 x M weights in shared memory, then each thread 8 pixels of a row
 * times NTN outputs (each input value read once a block, against 9 times from L2 / DRAM by the
 * implicit im2col of ENC_CONV_MM). The input channels are ng groups (offset, row stride, channels:
 * a multiple of 8) of x in order (Real-ESRGAN's dense blocks read their concatenation in place);
 * up: x is the H / 2 x W / 2 image, read upsampled 2x nearest. W rows (M, 9 cin) in im2col's order
 * (tap, channel). Each value: the sum over the chunks, then the channels, then the taps (float32,
 * fmaf; not ENC_CONV_MM's order), + b, then x rs + res when res is not NULL, then LeakyReLU of slope
 * when slope is not NULL. */
#define EC3_TH 8
#define EC3_TW 32
#define EC3_CK 8
template <int NTN, int M>
__global__ void __launch_bounds__(256, 2) k_enc_conv3(const float *x, const int *groups, const float *w,
                                                      const float *b, const float *res, const float *slope,
                                                      float *y, int H, int W, int cin, int up, int ng, float rs);
void enc_conv3(const float *x, const int *groups, const float *w, const float *b, const float *res,
                      const float *slope, float *y, int H, int W, int cin, int m, int up, int ng, float rs,
                      cudaStream_t s);
__global__ void k_enc_rms(const float *x, const float *w, float *y, int rows, int d, float eps);
__global__ void k_enc_lnorm(const float *x, const float *w, const float *b, float *y, int rows,
                            int d, float eps);

/* k_enc_lnorm with a block of 256 threads a row (few rows: a decoder's step,
 * where a warp a row waits on its loads three times), the values of x, w and
 * b in registers: d at most 256 ELN_V. */
#define ELN_V 8
__global__ void __launch_bounds__(256) k_enc_lnorm_row(const float *x, const float *w, const float *b, float *y,
                                                      int d, float eps);
__global__ void k_enc_gelu(const float *x, float *y, int64_t n, int use_erf);
__global__ void k_enc_gelu_mul(const float *g, const float *u, float *y, int64_t n, int use_erf);
__global__ void k_enc_silu_mul(const float *g, const float *u, float *y, int64_t n);
__global__ void k_enc_add(float *x, const float *y, int64_t n, float sc);
__global__ void k_enc_clamp(const float *x, float *y, int64_t n, float lo, float hi);
__global__ void k_enc_bias_clamp(float *y, const float *b, int rows, int cols, float lo, float hi);
__global__ void k_enc_silu(const float *x, float *y, int64_t n);
__global__ void k_enc_mul_vec(const float *x, const float *vec, float *y, int rows, int cols);
__global__ void k_enc_glu(const float *x, float *y, int rows, int cols);
__global__ void k_enc_dwconv(const float *x, const float *w, float *y, int t, int c, int kw);
__global__ void k_enc_local_attn(const float *q, const float *k, const float *v, const float *r,
                                 const int *valid, float *o, int t, int heads, int hd, int span,
                                 float cap);
__global__ void k_enc_rope2d(float *x, const int *pos, const float *inv, int n, int heads, int hd);
__global__ void k_enc_attn_bias(const float *q, const float *k, const float *v, float *o, const float *bias,
                                const int *wt, int heads, int hd, int g, float scale);

/* GroupNorm (ENC_GNORM) in three kernels: k_enc_gnorm_part, a block of
 * EGN_R rows of a group: its sums of x and x^2 (double) to part (groups x
 * chunks x 2); k_enc_gnorm_stats, a block a group: its mean and rstd (float)
 * after the parts; k_enc_gnorm_apply, a thread a value. */
#define EGN_R 256
__global__ void k_enc_gnorm_part(const float *x, int64_t rows, int cols, int cg, double *part);
__global__ void k_enc_gnorm_stats(const double *part, int nch, double count, float eps, float *stats);
__global__ void k_enc_gnorm_apply(const float *x, const float *w, const float *b, float *y, int64_t n, int cols,
                                  int cg, const float *stats, int silu);
__global__ void k_enc_rope_tab(float *x, const float *cs, const float *sn, int64_t n, int heads, int hd, int neox);
__global__ void k_enc_snake(const float *x, const float *al, const float *be, float *y, int64_t n, int cols);
__global__ void k_enc_elu(const float *x, float *y, int64_t n);
__global__ void k_enc_scatter(const float *x, const int *idx, float *y, int n, int cols);

/* The attention of query i over the rows [lo[i], hi[i]) of k and v (rows of
 * heads x hd; a cache of any rows), scale 1: a decoder's step. The keys of a
 * range in S parts of EKV_C: a block of EKV_T threads for each (query, head,
 * part) scores its keys (a key a warp, a lane hd / 32 of its values), then
 * thread t sums the values d = t % hd of the keys j = t / hd mod EKV_T / hd;
 * it writes its max, its sum of weights and its values (hd + 2 floats) to
 * part, and k_enc_attn_kv_join adds the S parts of a (query, head). hd a
 * multiple of 32 that divides EKV_T. */
#define EKV_T 128
#define EKV_C 128
template <int NI>
__global__ void __launch_bounds__(EKV_T) k_enc_attn_kv_part(const float *q, const float *k, const float *v,
                                                          const int *lo, const int *hi, int heads, float *part,
                                                          int kv_heads);
__global__ void k_enc_attn_kv_join(const float *part, float *o, int heads, int hd, int S);
template <int NR>
__global__ void __launch_bounds__(256) k_enc_gemv_f16(const float *x, const __half *w, const float *b, float *y,
                                                    int m, int k, float imin, float imax, float omin, float omax);
__global__ void k_enc_gather(const float *x, const int *idx, float *y, int64_t nb, int cols);
__global__ void k_enc_rope1d(float *x, const int *pos, const float *inv, int n, int heads, int hd);

/* The attention of each query i over the keys [lo[i], hi[i]), scale 1, with
 * KV heads shared by heads / kv_heads query heads (query head h reads KV head
 * h / (heads / kv_heads)). q and o are (n, heads, hd), k and v (n, kv_heads,
 * hd); hd a multiple of 32 of at most 512. The ranges give a bidirectional
 * window, every key, or the inputs packed in one pass (each its own keys).
 * One warp for each (query, head); the EAR_W warps of a block take EAR_W
 * queries of one head over the union of their ranges, a tile of EAR_K keys
 * in shared memory (then its values in the same place). Lane j scores key j
 * of a tile; the softmax is online. */
#define EAR_W 8
#define EAR_K 32
template <int NI>
__global__ void __launch_bounds__(32 * EAR_W) k_enc_attn_range_t(const float *q, const float *k, const float *v, float *o,
                                 const int *lo, const int *hi, int n, int heads, int kv_heads,
                                 int hd_);
__global__ void k_enc_attn(const float *q, const float *k, const float *v, float *o,
                           int n, int heads, int hd);

/* k_enc_attn on the tensor cores (mma.sync m16n8k16): q, k, and v are
 * float16 (n, heads, hd), from k_enc_to_half; the scores, the softmax, and
 * the sums are float32, the weights p float16 (as k_flash_tc). hd is a
 * multiple of 8 of at most HP, HP a multiple of 16 (the values past hd are
 * zeros). A block of 4 warps takes EA_Q queries of one head; warp w takes the
 * 16 queries 16 w, with their fragments of q in registers. For each step of
 * EA_K keys: K and V to shared memory, S = Q K^T, the online softmax on the
 * fragments of S (the 4 lanes of a row share its maximum and its sum), then
 * O += P V (the fragments of S are those of P; V by ldmatrix.trans). */
#define EA_K 64

__device__ __forceinline__ void ldsm_x2_trans(uint32_t *d, const void *p)
{
#if RC_SM80
    unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(d[0]), "=r"(d[1]) : "r"(a));
#else
    __trap();
#endif
}
template <int HP>
__global__ void __launch_bounds__(128) k_enc_attn_tc(const __half *q, const __half *k,
                                                     const __half *v, float *o, int n, int heads,
                                                     int hd);
template <int HP, int X1 = 0>
__global__ void __launch_bounds__(128) k_enc_attn_x2(const uint16_t *qp, const uint16_t *kp, const uint16_t *vp,
                                                     size_t nE, size_t nEk, float *o, const int *lo, const int *hi,
                                                     int n, int heads, int hd);

/* ENC_ATTN_TILE: ENC_ATTN_RANGE (no shared KV heads) in float32 on the CUDA
 * cores in register-blocked tiles, for heads of at most 128 (ENC_ATTN_X2's
 * float32 form). A block of NT threads takes BQ queries of one head and steps
 * of EAT_K keys over the union of their ranges (lo and hi do not decrease
 * from a query to the next), each row masked to its own; the steps start at
 * the first key of the query's group of EAT_Q (the same steps for every BQ: a
 * step of no key of a row changes nothing of it). Q stays in shared memory
 * (its float4s of odd rows swapped in pairs: the two rows a warp reads in
 * different banks); a step's K, then its V, in one buffer, the next one
 * loaded into registers while this one's products run; the weights P in a
 * third. HALF (heads of 128 in 48 KB): K and V in two halves of 64 columns
 * each (K's float4s of key j at d4 ^ (j % 8), P's swapped as Q's), the scores
 * summed over the first half, then the second. Thread (ty, tx) of NT / 16 x
 * 16 holds rows ty + NT / 16 i (i < BQ 16 / NT): the scores of keys tx and tx
 * + 16 of a step, and the values of columns 64 g + 4 tx .. + 3 (g < HP / 64).
 * A score is fmaf over d in order from 0, the softmax online with expf, a
 * step's sum of weights the tree of k_enc_attn_range_t's lanes, p v in order
 * of the keys: every form the same bits, and those of k_enc_attn_range_t
 * where the queries of its blocks and of these start at the same key (every
 * query over every key). A row with no key gives zeros. hd a multiple of 4 of
 * at most HP (64 or 128; zeros past hd); EAT_SMEM(HP, BQ, HALF). */
#define EAT_Q 128
#define EAT_K 32
template <int HP, int BQ, int NT, int MINB, bool HALF>
__global__ void __launch_bounds__(NT, MINB) k_enc_attn_tile(const float *q, const float *k, const float *v,
                                                            float *o, const int *lo, const int *hi, int n,
                                                            int heads, int hd);
void enc_attn_tile(const float *q, const float *k, const float *v, float *o, const int *lo, const int *hi,
                          int n, int heads, int hd, cudaStream_t s);
template <bool F16>
__global__ void __launch_bounds__(256, 1) k_enc_attn_blocks(const float *q, const void *kp, const void *vp,
                                                             float *o, const int *bl, int nqb_all, int qb0,
                                                             int heads, int hd, int nsel);
__global__ void k_bmask_scores(const float *qm, const float *km, const int *kr, const uint8_t *local, float *p, int nq,
                               int nk, int nb, int heads, int hd);
__global__ void __launch_bounds__(256) k_bmask_softmax(float *p, int nk);
__global__ void __launch_bounds__(1024) k_bmask_select(const float *p, float *thr, int64_t n, int64_t k);
__global__ void k_bmask_lists(const float *p, const float *thr, const int *ids, int *bl, int nq, int nk, int nb,
                              int heads, int q0, int nq_all, int nsel);
void enc_block_mask(const float *qm, const float *km, const int *kr, const uint8_t *local, const int *ids,
                           float *p, float *thr, int *bl, int nq, int nk, int nb, int heads, int hd, int64_t topk,
                           int q0, int nq_all, int nsel, cudaStream_t s);

/* ENC_ATTN_BLOCKS on the tensor cores (f16 2; sm_80, hd 128): k_enc_attn_tc's form (mma.sync m16n8k16: the
 * scores, the online softmax and the sums float32, q and the weights p float16) over the key blocks of a list: a
 * block of 8 warps takes query block blockIdx.x of head blockIdx.y, warp w its rows 16 w .. 16 w + 15 (their q
 * float16 in registers), and steps of EAB_K keys through the blocks bl[(h nqb_all + qb0 + qb) nsel ..] (-1 ends
 * them); K and V float16 by cp.async into two buffers (the next step's copies while a step's products run), K's
 * fragments by ldmatrix, V's by ldmatrix.trans. A query block with no key block gives zeros. */
#define EAB_K 64
#define EAB_LD (128 + 8)                                    /* the row stride (halves): 16 bytes apart */
#define EAB_SMEM ((size_t)4 * EAB_K * EAB_LD * sizeof(__half))  /* K and V, two buffers: 68 KB */
__global__ void __launch_bounds__(256, 1) k_enc_attn_blocks_tc(const float *q, const __half *k, const __half *v,
                                                                float *o, const int *bl, int nqb_all, int qb0,
                                                                int heads, int nsel);
void enc_attn_blocks(const float *q, const void *k, const void *v, float *o, const int *bl, int nq, int heads,
                            int hd, int nsel, int f16, int qb0, int nqb_all, cudaStream_t s, int *bad);
__global__ void k_enc_bf16_pack(const float *x, uint16_t *y, int64_t n, int h);
__global__ void k_transpose(const float *x, float *y, int rows, int cols);
__global__ void k_softmax_rows(float *s, int n);

/* ---------- 2D to stereo: ENC_RESIZE, ENC_DIBR, ENC_PACK_U8 ----------
 * The float operations of the CPU's (interp.c) one by one with the _rn
 * intrinsics (no contraction), so both give the same bits. */
__device__ __forceinline__ void enc_lerp_src(int64_t d, int64_t n_in, int64_t n_out, int mode, int64_t *i0,
                                             int64_t *i1, float *l0, float *l1)
{
    float src;
    if (mode == 1) {
        float scale = n_out > 1 ? __fdiv_rn((float)(n_in - 1), (float)(n_out - 1)) : 0.f;
        src = __fmul_rn(scale, (float)d);
    } else {
        float scale = __fdiv_rn((float)n_in, (float)n_out);
        src = __fsub_rn(__fmul_rn(scale, __fadd_rn((float)d, 0.5f)), 0.5f);
        if (src < 0.f) {
            src = 0.f;
        }
    }
    int64_t a = (int64_t)src;
    if (a > n_in - 1) {
        a = n_in - 1;
    }
    *i0 = a;
    *i1 = a < n_in - 1 ? a + 1 : a;
    *l1 = __fsub_rn(src, (float)a);
    *l0 = __fsub_rn(1.0f, *l1);
}
__global__ void k_enc_resize(const float *x, float *y, int64_t n, int64_t h, int64_t w, int64_t H, int64_t W,
                             int64_t C, int mode, int64_t xs, int64_t xo, int64_t ys, int64_t yo);
__global__ void k_enc_warp(const float *x, const float *fl, float *y, const float *gx, const float *gy, int64_t h,
                           int64_t w, int64_t C, int64_t xs, int64_t xo, int64_t fs, int64_t fo, int64_t ys,
                           int64_t yo, float dx, float dy, int zeros);

/* ---------- RIFE's block inputs and output without the full-resolution buffer (ENC_RIFE_IN, ENC_RIFE_OUT) ----------
 * The values the im2col program computes at full resolution (models/vfi/rife.py: the flow F, the
 * frames and heads warped by it, the upsampled mask and features: its buffer A) computed only at
 * the pixels a block's input resize reads, each by the same _rn operations in the same order as
 * k_vfi_resize, k_enc_mul_vec, k_enc_add, k_enc_warp and k_enc_mix: the same bits. */

/* the bilinear upsample (mode 0) of column c of a block's tmp (hs x ws pixels of 13) at (py, px) */
__device__ __forceinline__ float rife_up(const float *tmp, int64_t hs, int64_t ws, int64_t Hp, int64_t Wp, int c,
                                         int64_t py, int64_t px)
{
    int64_t y0, y1, x0, x1;
    float ly0, ly1, lx0, lx1;
    enc_lerp_src(py, hs, Hp, 0, &y0, &y1, &ly0, &ly1);
    enc_lerp_src(px, ws, Wp, 0, &x0, &x1, &lx0, &lx1);
    float top = __fadd_rn(__fmul_rn(lx0, tmp[(y0 * ws + x0) * 13 + c]), __fmul_rn(lx1, tmp[(y0 * ws + x1) * 13 + c]));
    float bot = __fadd_rn(__fmul_rn(lx0, tmp[(y1 * ws + x0) * 13 + c]), __fmul_rn(lx1, tmp[(y1 * ws + x1) * 13 + c]));
    return __fadd_rn(__fmul_rn(ly0, top), __fmul_rn(ly1, bot));
}

struct RifeTmps {
    const float *t[5];
    int s[5];               /* each block's scale (its tmp: Hp / s x Wp / s) */
    int n;                  /* the blocks done */
};

/* the flow at (py, px) after the blocks of tm: s0 up(tmp0) (k_enc_mul_vec), + s_k up(tmp_k) (k_enc_add) */
__device__ __forceinline__ void rife_flow(const RifeTmps &tm, int64_t Hp, int64_t Wp, int64_t py, int64_t px,
                                          float *f)
{
    for (int k = 0; k < tm.n; ++k) {
        const int64_t hs = Hp / tm.s[k], ws = Wp / tm.s[k];
        const float sk = (float)tm.s[k];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float d = rife_up(tm.t[k], hs, ws, Hp, Wp, c, py, px);
            f[c] = k == 0 ? __fmul_rn(d, sk) : __fadd_rn(f[c], __fmul_rn(sk, d));
        }
    }
}

/* k_enc_warp's sample of C channels of img (rows of C) at (i, j) plus the flow (fx, fy), into o */
__device__ __forceinline__ void rife_warp(const float *img, int C, const float *gx, const float *gy, int64_t h,
                                          int64_t w, int64_t i, int64_t j, float fx, float fy, float dx, float dy,
                                          float *o)
{
    float gxv = __fadd_rn(gx[j], __fdiv_rn(fx, dx)), gyv = __fadd_rn(gy[i], __fdiv_rn(fy, dy));
    float ix = __fmul_rn(__fdiv_rn(__fadd_rn(gxv, 1.f), 2.f), (float)(w - 1));
    float iy = __fmul_rn(__fdiv_rn(__fadd_rn(gyv, 1.f), 2.f), (float)(h - 1));
    ix = fminf((float)(w - 1), fmaxf(ix, 0.f));
    iy = fminf((float)(h - 1), fmaxf(iy, 0.f));
    float xw = floorf(ix), yn = floorf(iy), xe = __fadd_rn(xw, 1.f), ysth = __fadd_rn(yn, 1.f);
    float nw = __fmul_rn(__fsub_rn(xe, ix), __fsub_rn(ysth, iy));
    float ne = __fmul_rn(__fsub_rn(ix, xw), __fsub_rn(ysth, iy));
    float sw = __fmul_rn(__fsub_rn(xe, ix), __fsub_rn(iy, yn));
    float se = __fmul_rn(__fsub_rn(ix, xw), __fsub_rn(iy, yn));
    int64_t x0 = (int64_t)xw, y0 = (int64_t)yn, x1 = x0 + 1, y1 = y0 + 1;
    bool okw = x0 >= 0 && x0 < w, oke = x1 >= 0 && x1 < w, okn = y0 >= 0 && y0 < h, oks = y1 >= 0 && y1 < h;
    for (int c = 0; c < C; ++c) {
        float acc = 0.f;
        if (okw && okn) {
            acc = __fadd_rn(acc, __fmul_rn(img[(y0 * w + x0) * C + c], nw));
        }
        if (oke && okn) {
            acc = __fadd_rn(acc, __fmul_rn(img[(y0 * w + x1) * C + c], ne));
        }
        if (okw && oks) {
            acc = __fadd_rn(acc, __fmul_rn(img[(y1 * w + x0) * C + c], sw));
        }
        if (oke && oks) {
            acc = __fadd_rn(acc, __fmul_rn(img[(y1 * w + x1) * C + c], se));
        }
        o[c] = acc;
    }
}

/* A's 28 values at the full-resolution pixel (py, px) before block tm.n: the frames and heads
 * warped by the flow (0:14), 0 (t's column: the bias puts t), the last block's mask and features
 * (15:24), the flow (24:28) */
__device__ __forceinline__ void rife_a(const float *x0, const float *x1, const float *f0, const float *f1,
                                       const RifeTmps &tm, const float *gx, const float *gy, int64_t Hp, int64_t Wp,
                                       float dx, float dy, int64_t py, int64_t px, float *a)
{
    float fl[4];
    rife_flow(tm, Hp, Wp, py, px, fl);
    rife_warp(x0, 3, gx, gy, Hp, Wp, py, px, fl[0], fl[1], dx, dy, a + 0);
    rife_warp(x1, 3, gx, gy, Hp, Wp, py, px, fl[2], fl[3], dx, dy, a + 3);
    rife_warp(f0, 4, gx, gy, Hp, Wp, py, px, fl[0], fl[1], dx, dy, a + 6);
    rife_warp(f1, 4, gx, gy, Hp, Wp, py, px, fl[2], fl[3], dx, dy, a + 10);
    a[14] = 0.f;
    const int k = tm.n - 1;
    const int64_t hs = Hp / tm.s[k], ws = Wp / tm.s[k];
    #pragma unroll
    for (int c = 0; c < 9; ++c) {
        a[15 + c] = rife_up(tm.t[k], hs, ws, Hp, Wp, 4 + c, py, px);
    }
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        a[24 + c] = fl[c];
    }
}
__global__ void k_enc_rife_in(const float *x0, const float *x1, const float *f0, const float *f1, RifeTmps tm,
                              const float *gx, const float *gy, float *xs, const float *m, const float *tb,
                              int64_t Hp, int64_t Wp, int s, float dx, float dy);
__global__ void k_enc_rife_out(const float *x0, const float *x1, RifeTmps tm, const float *gx, const float *gy,
                               float *out, float *w0, float *w1, int64_t Hp, int64_t Wp, float dx, float dy);
void enc_rife_in(const gp_rec *r, const int64_t *e, int *bad, cudaStream_t s);
void enc_rife_out(const gp_rec *r, const int64_t *e, int *bad, cudaStream_t s);
__global__ void k_enc_prelu(const float *x, float *y, int64_t rows, int64_t cols, const float *a);
__global__ void k_enc_mix(const float *x, float *y, int64_t n, int64_t xs, int64_t ao, int64_t bo, int64_t mo,
                          int64_t C, int64_t ys, int64_t yo);
__global__ void k_enc_unpack_u8p(const unsigned char *x, float *y, int64_t h, int64_t w, int64_t Hp, int64_t Wp,
                                 int64_t C, float d);
__global__ void k_enc_pack_u8c(const float *x, unsigned char *y, int64_t h, int64_t w, int64_t Wp, int64_t C,
                               float s);
__global__ void k_enc_resample_u8(const unsigned char *x, unsigned char *y, const int *bounds, const int *k,
                                  int64_t outer, int64_t n, int64_t inner, int64_t sa, int64_t so, int64_t ks);
__global__ void k_enc_take_u8(const unsigned char *x, unsigned char *y, const int *rows, const int *cols,
                              int64_t nr, int64_t nc, int64_t w, int64_t C);
__global__ void k_enc_block_sums_u8(const unsigned char *x, int *y, const int *ry0, const int *ry1, const int *rx0,
                                    const int *rx1, int64_t nx, int64_t w);

__device__ __forceinline__ unsigned enc_orderable(float f)
{
    unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float enc_unorder(unsigned u)
{
    return __uint_as_float((u & 0x80000000u) ? (u & 0x7fffffffu) : ~u);
}
__global__ void k_dibr_splat(const float *s, unsigned long long *keys, int64_t H, int64_t W, float sign, float gap);
__global__ void k_dibr_resolve(const float *img, const float *s, const unsigned long long *keys, float *zb,
                               float *tmp, int64_t H, int64_t W, float sign);
__global__ void k_dibr_stretch(const unsigned long long *keys, float *zb, float *tmp, int64_t H, int64_t W);
__global__ void k_dibr_copy(const unsigned long long *keys, float *tmp, float *out, int64_t H, int64_t W,
                            int64_t off, int64_t stride, int what);
__global__ void k_dibr_fill(const unsigned long long *keys, const float *zb, const float *tmp, float *out, int64_t H,
                            int64_t W, int64_t off, int64_t stride, int mode, float tol);
__global__ void k_enc_pack_u8(const float *x, unsigned char *y, int64_t n);
__global__ void k_enc_resize_taps(const float *x, float *y, int64_t n, int64_t h, int64_t w, int64_t H, int64_t W,
                                  int64_t C, int64_t ky, const int *iy, const float *wy, int64_t kx, const int *ix,
                                  const float *wx);
__global__ void k_enc_unpack_u8(const unsigned char *x, float *y, int64_t n, float d);

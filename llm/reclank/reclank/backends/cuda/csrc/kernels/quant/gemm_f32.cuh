/* The interface of gemm_f32.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once
/* GP_KQ_LINEAR of a large group in float32, for a GPU without dp4a (Maxwell): the KQ_NV4, KQ_IQ2R and KQ_Q8_R
 * rows of Nemotron's prompt groups. The generic k_kq_gemm (kq_tile: 64 x 64, a thread 4 x 4, no second
 * buffer) took ~370 GMAC/s on the Quadro M4000, 30% of its float32 peak: a group of 1024 tokens of Bolt
 * 18.9 s of its 31. Here a block takes 128 rows x BN tokens (128, or 64 for a smaller group), a thread
 * 8 x BN / 16 (rows ty 4 + i and 64 + ty 4 + i, tokens tx 4 + j and 64 + tx 4 + j), 16 columns a step; the
 * bytes of the next step load before the products of this one and decode after them, into the other of
 * two buffers in shared memory. The M4000, NV4 18560 x 4096 of 1024 tokens: 108 ms, 721 GMAC/s (with the
 * decode right after the loads 621). The sums are float32 in an order of their own. */
#define KF_BM 128
#define KF_BK 16
#define KF_LD (KF_BM + 4)

/* the decoders (row(w, cols): a row's own; IQG: the IQ2 grid in shared memory): load(row, cols, c0) the bytes of the 8 values c0 .. c0 + 7 (c0 a multiple of 8), decode()
 * the values */
struct kf_nv4 {
    struct raw {
        uint2 q;
        uint32_t s;
    };
    float g;
    __device__ void row(const uint8_t *w, int cols)
    {
        g = 0.5f * *(const float *)(w + cols / 2 + cols / 16);
    }
    __device__ raw load(const uint8_t *w, int cols, int c0) const
    {
        const int b = c0 / 32, j = c0 % 32;
        raw r;
        r.q = *(const uint2 *)(w + 16 * b + (j % 16));
        r.s = w[cols / 2 + 2 * b + (j >= 16)];
        return r;
    }
    __device__ void decode(const raw &r, int c0, const uint64_t *, float *v) const
    {
        const int sh = (c0 % 32) >= 16 ? 4 : 0;
        const float sc = g * kq_e4m3((uint8_t)r.s);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const uint32_t q = u < 4 ? r.q.x >> (8 * u) : r.q.y >> (8 * (u - 4));
            v[u] = sc * kq_e2m1x2((q >> sh) & 15);
        }
    }
};

/* (iq2.cuh's rows: part j of block b, the d after the parts; the grid in shared memory) */
struct kf_iq2r {
    struct raw {
        uint2 pt;
        uint32_t dh;
    };
    __device__ void row(const uint8_t *, int) {}
    __device__ raw load(const uint8_t *w, int cols, int c0) const
    {
        raw r;
        r.pt = nm_q2_part(w, c0 / 256, (c0 % 256) / 32);
        r.dh = nm_q2_dh(w, cols, c0 / 256);
        return r;
    }
    __device__ void decode(const raw &r, int c0, const uint64_t *grid, float *v) const
    {
        const int l = (c0 % 32) / 8;
        const uint64_t g = grid[(r.pt.x >> (8 * l)) & 255];
        const int s7 = (r.pt.y >> (7 * l)) & 127, sg = s7 | ((__popc(s7) & 1) << 7);
        const float db = nm_q2_db((uint16_t)r.dh, r.pt.y);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const float q = db * (float)((g >> (8 * u)) & 255);
            v[u] = ((sg >> u) & 1) ? -q : q;
        }
    }
};

/* KQ_BF12 rows (a BF12 file of the Gemma 4 12B on Pascal: its prompt groups; k_kq_gemm took ~2.7 TFLOPS):
 * the low bytes of the 8 values, their gap nibbles (half (c0 / 16) % 2 of the 16 bytes of the group) and
 * the group's E, decoded by bf12_frag as kq_bf12_bits: the bfloat16 values as stored. */
struct kf_bf12 {
    struct raw {
        uint2 l, h;
        uint32_t e;
    };
    __device__ void row(const uint8_t *, int) {}
    __device__ raw load(const uint8_t *w, int cols, int c0) const
    {
        raw r;
        r.l = *(const uint2 *)(w + c0);
        r.h = *(const uint2 *)(w + cols + 16 * (c0 >> 5) + (c0 & 15));
        r.e = w[cols + cols / 2 + (c0 >> 5)];
        return r;
    }
    __device__ void decode(const raw &r, int c0, const uint64_t *, float *v) const
    {
        const int sh = 4 * ((c0 >> 4) & 1);
        const uint32_t E2 = (r.e | 256u) * 0x00010001u;
        const uint32_t lw[2] = {r.l.x, r.l.y}, hw[2] = {r.h.x, r.h.y};
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint32_t p0 = bf12_frag(lw[k], hw[k], sh, E2), p1 = bf12_frag(lw[k] >> 16, hw[k] >> 16, sh, E2);
            v[4 * k] = __uint_as_float(p0 << 16);
            v[4 * k + 1] = __uint_as_float(p0 & 0xffff0000u);
            v[4 * k + 2] = __uint_as_float(p1 << 16);
            v[4 * k + 3] = __uint_as_float(p1 & 0xffff0000u);
        }
    }
};
struct kf_q8r {
    struct raw {
        uint2 q;
        uint32_t dh;
    };
    __device__ void row(const uint8_t *, int) {}
    __device__ raw load(const uint8_t *w, int cols, int c0) const
    {
        raw r;
        r.q = *(const uint2 *)(w + c0);
        r.dh = ((const uint16_t *)(w + cols))[c0 / 32];
        return r;
    }
    __device__ void decode(const raw &r, int, const uint64_t *, float *v) const
    {
        const float d = __half2float(__ushort_as_half((uint16_t)r.dh));
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            v[u] = d * (float)(int8_t)((r.q.x >> (8 * u)) & 255);
            v[4 + u] = d * (float)(int8_t)((r.q.y >> (8 * u)) & 255);
        }
    }
};
template <class DQ, int BN, bool IQG>
__global__ void __launch_bounds__(256, 2) k_kq_gemm_f(const uint8_t *W, size_t rb, int rows, int cols, const float *X,
                                                    int t, float *O);

/* 1 when tiles of 64 tokens are taken for blocks row blocks of t tokens: t <= 64, or fewer tiles of 128 than SMs
 * (the message gates' downs of 64 x 4608, 8 blocks on 30 SMs: 1.06 -> 0.65 ms; a token's sums go in the same order
 * either way: the same bits; 32 blocks of rel and sink lost with 64) */
static inline int kf_bn64(int blocks, int t)
{
    static int sms = 0;
    if (sms == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) {
            sms = 1;
        }
    }
    return t <= 64 || (long)blocks * ((t + 127) / 128) < (long)sms;
}

/* the float32 GEMM of KQ_LINEAR (t > MT_MAX) for type, when it has a decoder here (else 1: k_kq_gemm) */
template <class DQ, bool IQG>
static void kq_gemm_f_go(const float *x, const uint8_t *w, size_t rb, int rows, int cols, int t, float *out,
                         cudaStream_t s)
{
    if (kf_bn64((rows + KF_BM - 1) / KF_BM, t)) {
        k_kq_gemm_f<DQ, 64, IQG><<<dim3((unsigned)((rows + KF_BM - 1) / KF_BM), (unsigned)((t + 63) / 64)), 256, 0, s>>>(
            w, rb, rows, cols, x, t, out);
    } else {
        k_kq_gemm_f<DQ, 128, IQG><<<dim3((unsigned)((rows + KF_BM - 1) / KF_BM), (unsigned)((t + 127) / 128)), 256, 0, s>>>(
            w, rb, rows, cols, x, t, out);
    }
}
int kq_gemm_f_launch(int type, const float *x, const uint8_t *w, size_t rb, int rows, int cols, int t,
                            float *out, cudaStream_t s);
/* kq_gemm_f_launch of n <= KF_NB independent KQ_BF12 products of the same tokens in one launch (k_kq_gemm_f_n: the
 * runner's batch of a visit's prompt products without the tensor cores, e.g. Inkling's q, rel, sink, gate, k, v:
 * 6 launches of 8 to 192 blocks, the smallest 8 on the P6000's 30 SMs); b0[k] the first row block of product k,
 * b0[n] their count. Returns 1 when it does not take them. */
#define KF_NB 12
struct kf_batch {
    const uint8_t *w[KF_NB];
    const float *x[KF_NB];
    float *o[KF_NB];
    long long rb[KF_NB];
    int rows[KF_NB], cols[KF_NB], b0[KF_NB + 1];
    int n;
};
int kq_gemm_f_batch(int type, const kf_batch &bt, int t, cudaStream_t s);

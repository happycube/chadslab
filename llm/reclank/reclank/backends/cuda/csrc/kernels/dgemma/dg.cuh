/* The interface of dg.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once

__global__ void k_dg_kv_put(const float *k, const float *v, float *K, float *V, const int *row, int t,
                            int kcols, int vcols);

/* A block: 8 warps, QPW queries a warp (DG_QB = 8 QPW queries), one query head. Keys in tiles of
 * DG_KT rows of k and v in shared memory; each lane holds HD / 32 values of each of its queries
 * (lane + 32 j) and of their outputs. A key outside a query's range adds nothing to it. */
#define DG_QPW 4
#define DG_QB (8 * DG_QPW)
template <int HD>
__global__ void __launch_bounds__(256) k_dg_attn(const float *q, const float *K, const float *V, float *out,
                                                 const int *lo, const int *hi, int t, int heads, int kvh);
void dg_attn(const float *q, const float *K, const float *V, float *out, const int *lo, const int *hi,
                    int t, int heads, int kvh, int hd, cudaStream_t s);

/* One block (1024 threads) a row. Thread j has the values j, j + 1024, ... (its chunk, in that
 * order); the sample is the first value of the cumulative sum, in the order of the chunks, past
 * u (the thread whose chunk holds it then walks it). praw (or null): each row's probability of
 * its argmax under the raw logits (the model's: no temperature, no ban), an online softmax of
 * the raw values in the first pass. */
#define DG_ST 1024

/* The merge of two online softmax sums (max m, sum s of exp(v - m)) into (m, s). */
__device__ __forceinline__ void dg_osm_merge(float &m, float &s, float om, float os)
{
    const float n = fmaxf(m, om);
    if (n == -INFINITY) {
        return;
    }
    s = (m == -INFINITY ? 0.f : s * expf(m - n)) + (om == -INFINITY ? 0.f : os * expf(om - n));
    m = n;
}
__global__ void __launch_bounds__(DG_ST) k_dg_sample(float *z, float *probs, int vocab, const float *temp,
                                                     const int *ban, const int *eos, int neos, const float *u,
                                                     float *ent, int *am, int *draw, float *pmax, float *praw);
void dg_sample(float *z, float *probs, int t, int vocab, const float *temp, const int *ban, const int *eos,
                      int neos, const float *u, float *ent, int *am, int *draw, float *pmax, float *praw,
                      cudaStream_t s);

/* DG_MOE: the routed experts of a layer on the GPU (BF12 rows; models/dgemma/gpu.py, the
 * layers whose experts the GPU holds), float32 products (the CUDA cores):
 *   route  the pairs (token, slot) by expert, in the order of the pairs (one thread: a counting
 *          sort, the same order each run): start[E + 1], ptok (each sorted pair's token), ppos
 *          (each pair's sorted position)
 *   gu     an expert and 32 of its gate rows with the 32 up rows of the same index (gu holds the
 *          gate rows then the up rows of each expert) on tiles of 16 of its pairs, 32 columns
 *          at a time in shared memory: act = gelu_tanh(gate) up
 *   dn     an expert and 64 of its down rows on the act rows of its pairs: de
 *   sum    each token: the sum of val de over its slots, in the order of the slots */
#define DGM_TM 16
#define DGM_KC 32

/* The pairs by slot: map (or null: the identity) gives each expert's slot among the experts the
 * GPU holds (-1: the CPU's), cidx (or null) the CPU's ids (-1 for the GPU's pairs). One block of
 * 32 warps; warp w takes pairs [w cs, (w + 1) cs); the counts of each warp by slot (match_any),
 * then each slot's starts and each warp's base, then the positions in the order of the pairs
 * (a warp's lanes in order, its rounds in order): the same each run. */
#define DGM_MAXS 128
__global__ void __launch_bounds__(1024) k_dg_moe_route(const int *idx, int P, int nslot, const int *map,
                                                       int *start, int *ptok, int *ppos, int k, int *tiles,
                                                       int *cidx, int tm);

__device__ __forceinline__ float dg_gelu(float x)
{
    return 0.5f * x * (1.f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

/* A block: a tile of DGM_TM = 16 pairs and 128 weight rows, 32 columns a stage, 128 threads;
 * shared memory holds x by column (xs[c][pair]) and the decoded rows by column (ws[c][row]), so
 * a thread reads its two pairs as a float2 and its rows as float4s.
 *   gu: rows 64 gate rows of the expert and the 64 up rows of the same index; thread (tp, tq):
 *       pairs 2 tp, 2 tp + 1 (tp 0..7), gate rows 4 tq .. 4 tq + 3 and the same up rows (tq 0..15):
 *       16 sums
 *   dn: 128 down rows; thread: pairs 2 tp, 2 tp + 1, rows 8 tq .. 8 tq + 7 (two float4s): 16 sums */
#define DGM_KS 32

__device__ __forceinline__ void dg_dec_rows(const uint8_t *w0, size_t rb, int cols, int k0, int nrows,
                                            float (*ws)[132], int tid)
{
    /* nrows x DGM_KS values: 16-value pieces (row, half), one a thread a round */
    for (int j = tid; j < nrows * 2; j += 128) {
        const int row = j >> 1, half = j & 1;
        uint32_t bits[16];
        kq_bf12_bits<16>(w0 + (size_t)row * rb, cols, k0 + 16 * half, bits);
        #pragma unroll
        for (int v = 0; v < 16; ++v) {
            ws[16 * half + v][row] = kq_bf16((uint16_t)bits[v]);
        }
    }
}
__global__ void __launch_bounds__(128) k_dg_moe_gu(const float *h, const uint8_t *gu, const int *start,
                                                   const int *ptok, const int *tiles, float *act, int hidden,
                                                   int inner, size_t rb);
__global__ void __launch_bounds__(128) k_dg_moe_dn(const float *act, const uint8_t *dn, const int *start,
                                                   const int *tiles, float *de, int hidden, int inner, size_t rb);

/* The tensor cores (mma m16n8k16, bfloat16 in, float32 sums): x in three bfloat16 planes
 * (hi + mid + lo: the 24 bits of float32), each plane times the bfloat16 values of the BF12 rows,
 * so the products are those of float32 (the sums in another order). A block of 4 warps: 16
 * pairs by 128 weight rows, 64 columns a stage in shared memory (rows of 72 halves: no bank
 * conflicts for the fragments).
 *   gu: rows 64 gate + the 64 up rows of the same index; warp w: gate rows 16 w .. 16 w + 15 and
 *       those up rows (two n blocks of 8 each), act = gelu(gate) up at the end
 *   dn: 128 down rows; warp w: rows 32 w .. 32 w + 31 (four n blocks) */
#define DGT_KS 64
#define DGT_LD 72

__device__ __forceinline__ void dg_split3(float v, uint16_t &h, uint16_t &m, uint16_t &l)
{
    h = f2bf_rn(v);
    float r = v - __uint_as_float((uint32_t)h << 16);
    m = f2bf_rn(r);
    r -= __uint_as_float((uint32_t)m << 16);
    l = f2bf_rn(r);
}

/* Tiles of DGT_TM = 32 pairs (two m blocks; the experts the GPU holds have ~30 pairs a layer, so
 * a decoded row serves twice the products of 16). The next stage's global loads (each thread its
 * row's 96 bytes of BF12, 64 columns, and 16 values of x) go out before the current stage's
 * products, in registers, then make the shared tiles. */
#define DGT_TM 32

struct dg_raw {
    uint4 lo[4], hi[2];
    uint32_t E;
    float4 x[4];
};

/* the next stage's bytes: row w of cols (64 columns from k0) and x (the pairs of the tile) */
__device__ __forceinline__ void dg_raw_load(dg_raw &r, const uint8_t *w, int cols, int k0, const float *x, size_t ld,
                                            const int *ptok, int s0, int n, int tid)
{
    const uint4 *lo = (const uint4 *)(w + k0), *hi = (const uint4 *)(w + cols + k0 / 2);
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        r.lo[q] = lo[q];
    }
    r.hi[0] = hi[0];
    r.hi[1] = hi[1];
    const uint8_t *E = w + cols + cols / 2 + k0 / 32;
    r.E = (uint32_t)E[0] | (uint32_t)E[1] << 8;
    const int i = tid >> 2, c = (tid & 3) * 16;
    if (i < n) {
        const float4 *xr = (const float4 *)(x + (ptok != NULL ? (size_t)ptok[s0 + i] : (size_t)(s0 + i)) * ld + k0 + c);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            r.x[q] = xr[q];
        }
    } else {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            r.x[q] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
}

/* the shared tiles from a stage's bytes: the thread's row of 64 bfloat16 values, and its 16 values
 * of x in the three planes */
__device__ __forceinline__ void dg_raw_store(const dg_raw &r, uint16_t (*ws)[DGT_LD], uint16_t (*xs)[DGT_TM][DGT_LD],
                                             int tid)
{
    const uint32_t *lw = (const uint32_t *)r.lo, *hw = (const uint32_t *)r.hi;
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        const uint32_t E2 = (((r.E >> (8 * g)) & 0xffu) | 256u) * 0x00010001u;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t p[8];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t l = lw[8 * g + 4 * h + k], hh = hw[4 * g + k];
                p[2 * k] = bf12_frag(l, hh, 4 * h, E2);
                p[2 * k + 1] = bf12_frag(l >> 16, hh >> 16, 4 * h, E2);
            }
            uint16_t *dst = ws[tid] + 32 * g + 16 * h;
            *(uint4 *)dst = make_uint4(p[0], p[1], p[2], p[3]);
            *(uint4 *)(dst + 8) = make_uint4(p[4], p[5], p[6], p[7]);
        }
    }
    const int i = tid >> 2, c = (tid & 3) * 16;
    const float *v = (const float *)r.x;
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        uint32_t ph[4], pm[4], pl[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint16_t h0, m0, l0, h1, m1, l1;
            dg_split3(v[8 * q + 2 * u], h0, m0, l0);
            dg_split3(v[8 * q + 2 * u + 1], h1, m1, l1);
            ph[u] = (uint32_t)h0 | (uint32_t)h1 << 16;
            pm[u] = (uint32_t)m0 | (uint32_t)m1 << 16;
            pl[u] = (uint32_t)l0 | (uint32_t)l1 << 16;
        }
        *(uint4 *)&xs[0][i][c + 8 * q] = make_uint4(ph[0], ph[1], ph[2], ph[3]);
        *(uint4 *)&xs[1][i][c + 8 * q] = make_uint4(pm[0], pm[1], pm[2], pm[3]);
        *(uint4 *)&xs[2][i][c + 8 * q] = make_uint4(pl[0], pl[1], pl[2], pl[3]);
    }
}

/* the products of k step kk: two m blocks (pairs 0..15, 16..31) by NB n blocks; each plane's 16
 * products from zero, then into the float32 sums (lo + mid, then hi) */
template <int NB>
__device__ __forceinline__ void dg_mma2(uint16_t (*xs)[DGT_TM][DGT_LD], uint16_t (*ws)[DGT_LD], int kk,
                                        const int *nb, float (*acc)[NB][4], int lane)
{
    const int g = lane >> 2, tg = lane & 3, c = kk + 2 * tg;
    uint32_t b[NB][2];
    #pragma unroll
    for (int j = 0; j < NB; ++j) {
        b[j][0] = *(const uint32_t *)&ws[nb[j] + g][c];
        b[j][1] = *(const uint32_t *)&ws[nb[j] + g][c + 8];
    }
    #pragma unroll
    for (int mb = 0; mb < 2; ++mb) {
        uint32_t a[3][4];
        #pragma unroll
        for (int pl = 0; pl < 3; ++pl) {
            a[pl][0] = *(const uint32_t *)&xs[pl][16 * mb + g][c];
            a[pl][1] = *(const uint32_t *)&xs[pl][16 * mb + g + 8][c];
            a[pl][2] = *(const uint32_t *)&xs[pl][16 * mb + g][c + 8];
            a[pl][3] = *(const uint32_t *)&xs[pl][16 * mb + g + 8][c + 8];
        }
        #pragma unroll
        for (int j = 0; j < NB; ++j) {
            float pp[3][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
            #pragma unroll
            for (int pl = 0; pl < 3; ++pl) {
                mma16816_bf16(pp[pl], a[pl], b[j]);
            }
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                acc[mb][j][q] += (pp[2][q] + pp[1][q]) + pp[0][q];
            }
        }
    }
}
__global__ void __launch_bounds__(128) k_dg_moe_gu_tc(const float *h, const uint8_t *gu, const int *start,
                                                      const int *ptok, const int *tiles, float *act, int hidden,
                                                      int inner, size_t rb);
__global__ void __launch_bounds__(128) k_dg_moe_dn_tc(const float *act, const uint8_t *dn, const int *start,
                                                      const int *tiles, float *de, int hidden, int inner, size_t rb);
int dg_moe_tc_on(void);
__global__ void k_dg_moe_sum(const float *de, const float *val, const int *ppos, float *out, int k, int hidden);
void dg_moe(const float *h, const int *idx, const float *val, const uint8_t *gu, const uint8_t *dn, float *out,
                   int *start, int *ptok, int *ppos, float *act, float *de, int t, int k, int E, int hidden,
                   int inner, const int *map, int *cidx, cudaStream_t s);
__global__ void k_dg_split(const int *idx, const int *map, int *cidx, int P);

/* DG_ATTN, tiled (the default; RECLANK_DG_ATTN_TILE=0: k_dg_attn above): float32 on the CUDA
 * cores, the same sums but in another order. A block: BR rows of (query, head) that read one KV
 * head (row r: query q0 + r / rep, head g rep + r % rep), one of DGA_NS parts of their keys
 * (split-K: the block's keys [least lo, largest hi) in DGA_NS equal parts; k_dg_attn_comb joins
 * the parts). 256 threads; keys in tiles of DGA_BK = 32:
 *   S = Q K^T, 32 dims a stage (Q's rows and K's keys in shared memory, read as float4): thread
 *     (ry, kx) the rows ry RPT .. + RPT - 1 and the keys 2 kx, 2 kx + 1 (RPT = BR / 16)
 *   the online softmax of each row (its 16 threads by shuffles), P into shared memory
 *   O += P V: the thread's rows and the dims kx 4 + 64 j (V's tile of 32 keys in shared memory)
 * D 128: BR 128 (Nemotron-Labs-Sigma); D 256: BR 64; D 512: BR 32 (the 64 sums of O a thread each way). */
#define DGA_BK 32
#define DGA_DC 32
#define DGA_NS 4
#define DGA_LD (DGA_DC + 4)
template <int D, int BR>
__global__ void __launch_bounds__(256) k_dg_attn_t(const float *q, const float *K, const float *V, float *part,
                                                   const int *lo, const int *hi, int t, int heads, int kvh);
__global__ void k_dg_attn_comb(const float *part, float *out, int rows, int D);
int dg_attn_tile_on(void);
size_t dg_attn_part_floats(int t, int heads, int hd);
void dg_attn_tiled(const float *q, const float *K, const float *V, float *out, float *part, const int *lo,
                          const int *hi, int t, int heads, int kvh, int hd, cudaStream_t s);

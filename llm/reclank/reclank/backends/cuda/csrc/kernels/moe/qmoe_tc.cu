#include "rc_all.cuh"
__global__ void k_kq_quant_x(const float *x, int8_t *q, float *xs, float *xsum, size_t blocks)
{
    PDL_START();
    kq_quant_x_dev(x, q, xs, xsum, blocks);
}

/* k_kq_quant_x of operand k of a record (a chain's body reads x there: runtime/graphs.cu) */
__global__ void k_kq_quant_x_rec(const gp_rec *rp, const int64_t *re, int k, int8_t *q, float *xs, float *xsum,
                                 size_t blocks)
{
    PDL_START();
    kq_quant_x_dev((const float *)(intptr_t)di(rp, re, k), q, xs, xsum, blocks);
}

/* GP_KQ_LINEAR of a large group on the tensor cores: blockIdx.x is the tile
 * of 128 tokens, blockIdx.y the tile of 128 rows. xq, xs, xsum: the scratch. */
template <int F>
__global__ void __launch_bounds__(256) k_kq_tc(const gp_rec *r, const int64_t *e, const int8_t *xq,
                                               const float *xs, const float *xsum)
{
    PDL_START();
    extern __shared__ __align__(16) uint8_t ktsm[];
    int rows = DI(6), cols = DI(7), t = DI(8), type = DI(5);
    int m0 = blockIdx.x * 128;
    kt_tile<F, 128, 2>(DP(const uint8_t, 4), kq_row_bytes(type, cols), rows, blockIdx.y * KT_BN, cols,
                       xq + (size_t)m0 * cols, xs + (size_t)m0 * (cols / 32),
                       xsum + (size_t)m0 * (cols / 32), NULL, min(128, t - m0),
                       DP(float, 9) + (size_t)m0 * rows, (size_t)rows, ktsm);
}

/* GP_KQ_LINEAR of a large group (t > MT_MAX). */
__global__ void __launch_bounds__(256) k_kq_gemm(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    int type = DI(5), rows = DI(6), cols = DI(7), t = DI(8);
    int j0 = blockIdx.y * KG_B;
    kq_tile(type, DP(const uint8_t, 4), kq_row_bytes(type, cols), rows, blockIdx.x * KG_B, cols,
            DP(const float, 3) + (size_t)j0 * cols, (size_t)cols, NULL, min(KG_B, t - j0),
            DP(float, 9) + (size_t)j0 * rows, (size_t)rows);
}

/* k_qmoe_sort with a block of threads: the counts and the places of the
 * pairs with atomics in shared memory, the starts and the tiles on thread 0.
 * The pairs of an expert can come in another order than in k_qmoe_sort; a
 * pair has the same values in any place of its tiles. One thread took 5 ms
 * for a group of 2048 tokens of Qwen3.8 (20480 pairs, 512 experts). */
__global__ void __launch_bounds__(1024) k_qmoe_sort_par(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    extern __shared__ int qs_sm[];
    int t = DI(3), k = DI(4), E = DI(5);
    int nr = DI(23);
    nr = nr > 0 && nr < t ? nr : t;
    const int *idx = DP(const int, 2);
    int *work = DP(int, 18);
    qmoe_w w = qmoe_work(r, e);
    int *scnt = qs_sm, *sfill = qs_sm + E + 2;
    for (int x = threadIdx.x; x <= E; x += blockDim.x) {
        scnt[x] = 0;
    }
    __syncthreads();
    for (int q = threadIdx.x; q < nr * k; q += blockDim.x) {
        if (idx[q] >= 0) {
            atomicAdd(&scnt[idx[q]], 1);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        scnt[E] = DP(const void, 13) != NULL ? nr : 0;     /* no shared expert: sgate null */
        int a = 0, nt = 0;
        for (int x = 0; x <= E; ++x) {
            w.start[x] = a;
            sfill[x] = a;
            for (int s2 = 0; s2 < scnt[x]; s2 += KG_B) {
                w.tiles[3 * nt] = x;
                w.tiles[3 * nt + 1] = a + s2;
                w.tiles[3 * nt + 2] = min(KG_B, scnt[x] - s2);
                ++nt;
            }
            a += scnt[x];
        }
        w.start[E + 1] = a;
        work[0] = nt;
        work[1] = a;
    }
    __syncthreads();
    for (int x = threadIdx.x; x <= E; x += blockDim.x) {
        w.cnt[x] = scnt[x];
    }
    for (int q = threadIdx.x; q < t * k; q += blockDim.x) {
        if (q / k >= nr || idx[q] < 0) {
            w.pof[q] = -1;
            continue;
        }
        int pos = atomicAdd(&sfill[idx[q]], 1);
        w.ptok[pos] = q / k;
        w.pof[q] = pos;
    }
    const int shared = DP(const void, 13) != NULL;
    for (int j = threadIdx.x; j < t; j += blockDim.x) {
        int pos = -1;
        if (j < nr && shared) {
            pos = w.start[E] + j;
            w.ptok[pos] = j;
        }
        w.pof[t * k + j] = pos;
    }
}

int qmoe_sort_par_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RECLANK_GPU_QMOE_SORT_PAR");
        on = !(v && v[0] == '0');
    }
    return on;
}

__global__ void k_qmoe_sort(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    if (threadIdx.x != 0) {
        return;
    }
    int t = DI(3), k = DI(4), E = DI(5);
    int nr = DI(23);
    nr = nr > 0 && nr < t ? nr : t;
    const int *idx = DP(const int, 2);
    int *work = DP(int, 18);
    qmoe_w w = qmoe_work(r, e);
    for (int x = 0; x <= E; ++x) {
        w.cnt[x] = 0;
    }
    for (int q = 0; q < nr * k; ++q) {
        if (idx[q] >= 0) {          /* -1: an expert of the CPU (GP_MOE_PLAN) */
            w.cnt[idx[q]]++;
        }
    }
    w.cnt[E] = DP(const void, 13) != NULL ? nr : 0;
    int a = 0, nt = 0;
    for (int x = 0; x <= E; ++x) {
        w.start[x] = a;
        for (int s = 0; s < w.cnt[x]; s += KG_B) {
            w.tiles[3 * nt] = x;
            w.tiles[3 * nt + 1] = a + s;
            w.tiles[3 * nt + 2] = min(KG_B, w.cnt[x] - s);
            ++nt;
        }
        a += w.cnt[x];
        w.cnt[x] = 0;
    }
    w.start[E + 1] = a;
    for (int q = 0; q < t * k; ++q) {
        if (q / k >= nr || idx[q] < 0) {
            w.pof[q] = -1;
            continue;
        }
        int x = idx[q], pos = w.start[x] + w.cnt[x]++;
        w.ptok[pos] = q / k;
        w.pof[q] = pos;
    }
    for (int j = 0; j < t; ++j) {
        int pos = -1;
        if (j < nr && DP(const void, 13) != NULL) {
            pos = w.start[E] + w.cnt[E]++;
            w.ptok[pos] = j;
        }
        w.pof[t * k + j] = pos;
    }
    work[0] = nt;
    work[1] = a;
}

/* (w0, wn: a window of the sort, qmoe_win, as k_qmoe_gu_tc) */
__global__ void __launch_bounds__(256) k_qmoe_gu(const gp_rec *r, const int64_t *e, int w0, int wn)
{
    PDL_START();
    qmoe_w w = qmoe_work(r, e);
    int tile = blockIdx.y;
    if (tile >= DP(const int, 18)[0]) {
        return;
    }
    int x = w.tiles[3 * tile], p0 = w.tiles[3 * tile + 1], n = w.tiles[3 * tile + 2];
    if (wn > 0) {
        const int a = p0 > w0 ? p0 : w0, b = p0 + n < w0 + wn ? p0 + n : w0 + wn;
        if (a >= b) {
            return;
        }
        p0 = a;
        n = b - a;
    }
    int E = DI(5), hidden = DI(6), inner = DI(7);
    int row0 = blockIdx.x * KG_B, up = row0 >= inner;
    int type = x < E ? DI(11) : DI(16);
    const uint8_t *W = x < E ? (const uint8_t *)(intptr_t)DP(const int64_t, up ? 9 : 8)[x]
                             : DP(const uint8_t, up ? 14 : 13);
    kq_tile(type, W, kq_row_bytes(type, hidden), inner, row0 - (up ? inner : 0), hidden,
            DP(const float, 0), (size_t)hidden, w.ptok + p0, n,
            DP(float, 19) + (size_t)(p0 - w0) * 2 * inner + (up ? inner : 0), (size_t)2 * inner);
}

/* rot: as k_kqh_act (the warps cover whole groups: the count is a
 * multiple of 32) */
/* wn > 0: the rows of a window of the sort from row w0 (e3_win), act and act2
 * of its rows */
__global__ void k_qmoe_act(const gp_rec *r, const int64_t *e, int rot, int w0, int wn)
{
    PDL_START();
    int inner = DI(7);
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t rows = DP(const int, 18)[1];
    if (wn > 0) {
        rows = min(rows - w0, (int64_t)wn);
    }
    if (i >= rows * inner) {
        return;
    }
    int64_t p = i / inner, c = i % inner;
    const float *a = DP(const float, 19) + p * 2 * inner;
    float v = moe_act(a[c], a[inner + c], rot);
    if (rot & 1) {
        v = tq6_rot_warp(v, (int)(c % 32), false);
    }
    DP(float, 20)[i] = v;
}

__global__ void __launch_bounds__(256) k_qmoe_dn(const gp_rec *r, const int64_t *e, int w0, int wn)
{
    PDL_START();
    qmoe_w w = qmoe_work(r, e);
    int tile = blockIdx.y;
    if (tile >= DP(const int, 18)[0]) {
        return;
    }
    int x = w.tiles[3 * tile], p0 = w.tiles[3 * tile + 1], n = w.tiles[3 * tile + 2];
    if (wn > 0) {
        const int a = p0 > w0 ? p0 : w0, b = p0 + n < w0 + wn ? p0 + n : w0 + wn;
        if (a >= b) {
            return;
        }
        p0 = a;
        n = b - a;
    }
    int E = DI(5), hidden = DI(6), inner = DI(7);
    int type = x < E ? DI(12) : DI(16);
    const uint8_t *W = x < E ? (const uint8_t *)(intptr_t)DP(const int64_t, 10)[x]
                             : DP(const uint8_t, 15);
    kq_tile(type, W, kq_row_bytes(type, inner), hidden, blockIdx.x * KG_B, inner,
            DP(const float, 20) + (size_t)(p0 - w0) * inner, (size_t)inner, NULL, n,
            DP(float, 21) + (size_t)(p0 - w0) * hidden, (size_t)hidden);
}

/* wn > 0: the pairs of the window of the sort [w0, w0 + wn) (de of its rows),
 * added to the output of the windows before (the first writes it) */
__global__ void k_qmoe_sum(const gp_rec *r, const int64_t *e, int w0, int wn)
{
    PDL_START();
    qmoe_w w = qmoe_work(r, e);
    int c = blockIdx.x * blockDim.x + threadIdx.x, tok = blockIdx.y;
    int t = DI(3), k = DI(4), hidden = DI(6);
    if (c >= hidden) {
        return;
    }
    const float *val = DP(const float, 1), *de = DP(const float, 21);
    const unsigned win = wn > 0 ? (unsigned)wn : 0xffffffffu;
    float acc = 0.f;
    int ps = w.pof[t * k + tok];
    /* no shared expert (sgate null: the copied experts of a mixed group,
     * after its hot experts): only the routed pairs */
    const int noshared = DP(const void, 13) == NULL;
    if (ps >= 0 || noshared) {
        if (ps >= 0 && (unsigned)(ps - w0) < win) {
            acc = de[(size_t)(ps - w0) * hidden + c] / (1.f + expf(-DP(const float, 17)[tok]));
        }
        for (int s2 = 0; s2 < k; ++s2) {
            int p = w.pof[tok * k + s2];
            if (p >= 0 && (unsigned)(p - w0) < win) {       /* -1: an expert of the CPU (GP_MOE_PLAN) */
                acc += val[tok * k + s2] * de[(size_t)(p - w0) * hidden + c];
            }
        }
    }
    float *out = DP(float, 22) + (size_t)tok * hidden + c;
    *out = w0 > 0 ? *out + acc : acc;
}

/* After k_qmoe_sort_par, for the windows of the sort (e3_win): the pairs of
 * each routed expert x (block x) in the order of their index q, as
 * k_qmoe_sort places them (the atomics of k_qmoe_sort_par place them in any
 * order, and a window's edge in an expert then took other pairs from run to
 * run, its sum in another order). 1024 threads. */
__global__ void __launch_bounds__(1024) k_qmoe_place(const gp_rec *r, const int64_t *e)
{
    PDL_START();
    __shared__ int wsum[32];
    __shared__ int base;
    int t = DI(3), k = DI(4), x = blockIdx.x;
    int nr = DI(23);
    nr = nr > 0 && nr < t ? nr : t;
    const int *idx = DP(const int, 2);
    qmoe_w w = qmoe_work(r, e);
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    if (threadIdx.x == 0) {
        base = w.start[x];
    }
    __syncthreads();
    for (int q0 = 0; q0 < nr * k; q0 += 1024) {
        int q = q0 + threadIdx.x;
        int f = q < nr * k && idx[q] == x;
        unsigned m = __ballot_sync(0xffffffffu, f);
        if (lane == 0) {
            wsum[warp] = __popc(m);
        }
        __syncthreads();
        int before = 0, all = 0;
        for (int v = 0; v < 32; ++v) {
            before += v < warp ? wsum[v] : 0;
            all += wsum[v];
        }
        if (f) {
            int pos = base + before + __popc(m & ((1u << lane) - 1));
            w.ptok[pos] = q / k;
            w.pof[q] = pos;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            base += all;
        }
        __syncthreads();
    }
}


/* GP_KQ_GROUP_MOE on the tensor cores: the tiles of k_qmoe_sort (at most
 * KG_B pairs of one expert), 128 rows of w for each block. xq, xs, xsum:
 * the int8 rows of h (gate and up) or of act2 (down). The shared expert
 * (x == E) has the Q8_R rows of the GPU. */
template <int KFG, int A4>
/* (w0, wn: a window of the sort, qmoe_win: the pairs w0 .. w0 + wn - 1 of the tile, their rows of act at
 * p - w0; wn 0: all) */
__global__ void __launch_bounds__(256) k_qmoe_gu_tc(const gp_rec *r, const int64_t *e,
                                                    const int8_t *xq, const float *xs,
                                                    const float *xsum, int skip_shared, int w0, int wn)
{
    PDL_START();
    extern __shared__ __align__(16) uint8_t ktsm[];
    qmoe_w w = qmoe_work(r, e);
    int tile = blockIdx.y;
    if (tile >= DP(const int, 18)[0]) {
        return;
    }
    int x = w.tiles[3 * tile], p0 = w.tiles[3 * tile + 1], n = w.tiles[3 * tile + 2];
    int E = DI(5), hidden = DI(6), inner = DI(7);
    if (x == E && skip_shared) {
        return;         /* the shared expert in bfloat16 (gg_gemm_bf16) */
    }
    if (wn > 0) {
        const int a = p0 > w0 ? p0 : w0, b = p0 + n < w0 + wn ? p0 + n : w0 + wn;
        if (a >= b) {
            return;
        }
        p0 = a;
        n = b - a;
    }
    int row0 = blockIdx.x * KT_BN, up = row0 >= inner;
    float *out = DP(float, 19) + (size_t)(p0 - w0) * 2 * inner + (up ? inner : 0);
    if (x < E) {
        const uint8_t *W = (const uint8_t *)(intptr_t)DP(const int64_t, up ? 9 : 8)[x];
        kt_tile<KFG, 64, 3, 0, A4>(W, kq_row_bytes(DI(11), hidden), inner, row0 - (up ? inner : 0), hidden,
                                   xq, xs, xsum, w.ptok + p0, n, out, (size_t)2 * inner, ktsm);
    } else {
        kt_tile<KT_Q8R, 64, 3>(DP(const uint8_t, up ? 14 : 13), kq_row_bytes(KQ_Q8_R, hidden), inner,
                               row0 - (up ? inner : 0), hidden, xq, xs, xsum, w.ptok + p0, n, out,
                               (size_t)2 * inner, ktsm);
    }
}

template <int KFD, int A4>
__global__ void __launch_bounds__(256) k_qmoe_dn_tc(const gp_rec *r, const int64_t *e,
                                                    const int8_t *xq, const float *xs,
                                                    const float *xsum, int skip_shared, int w0, int wn)
{
    PDL_START();
    extern __shared__ __align__(16) uint8_t ktsm[];
    qmoe_w w = qmoe_work(r, e);
    int tile = blockIdx.y;
    if (tile >= DP(const int, 18)[0]) {
        return;
    }
    int x = w.tiles[3 * tile], p0 = w.tiles[3 * tile + 1], n = w.tiles[3 * tile + 2];
    int E = DI(5), hidden = DI(6), inner = DI(7);
    if (x == E && skip_shared) {
        return;
    }
    if (wn > 0) {
        const int a = p0 > w0 ? p0 : w0, b = p0 + n < w0 + wn ? p0 + n : w0 + wn;
        if (a >= b) {
            return;
        }
        p0 = a;
        n = b - a;
    }
    /* (the rows of the window: act2's int8 and de at p - w0) */
    const size_t pr = (size_t)(p0 - w0);
    float *out = DP(float, 21) + pr * hidden;
    const int8_t *xr = xq + pr * inner;
    const float *sr = xs + pr * (inner / 32), *ur = xsum + pr * (inner / 32);
    if (x < E) {
        const uint8_t *W = (const uint8_t *)(intptr_t)DP(const int64_t, 10)[x];
        kt_tile<KFD, 64, 3, 0, A4>(W, kq_row_bytes(DI(12), inner), hidden, blockIdx.x * KT_BN, inner, xr, sr,
                                   ur, NULL, n, out, (size_t)hidden, ktsm);
    } else {
        kt_tile<KT_Q8R, 64, 3>(DP(const uint8_t, 15), kq_row_bytes(KQ_Q8_R, inner), hidden,
                               blockIdx.x * KT_BN, inner, xr, sr, ur, NULL, n, out, (size_t)hidden,
                               ktsm);
    }
}

/* GP_MOE_GPU with KQ_Q4X experts (operand 5 = 1): a tile of k_moe_tiles (at
 * most GM = 64 pairs of one expert) and 128 rows of its matrix, on the
 * tensor cores with int8 x (xq, xs, xsum of kt_quant). gather: row q of x
 * is row pair_tok[q] of h (gate and up); else x is (pairs, cols) (down). */
/* X2: the int16 form of x (k_quant_x2), xl its lo plane; 2 buffers. */
template <int X2>
__global__ void __launch_bounds__(256) k_moe_gemm_q4x(const gp_rec *r, const int64_t *e,
                                                      const int8_t *xq, const float *xs,
                                                      const float *xsum, int gather,
                                                      const int64_t *wtab, int rows, int cols,
                                                      float *out, const int8_t *xl)
{
    constexpr int NS = X2 ? 2 : 3;
    PDL_START();
    extern __shared__ __align__(16) uint8_t ktsm[];
    const int *tiles = DP(const int, 16);
    const int *off = DP(const int, 12);
    int tile = blockIdx.y;
    if (tile >= tiles[0]) {
        return;
    }
    int ex = tiles[1 + 2 * tile], q0 = tiles[2 + 2 * tile];
    int q1 = min(off[ex + 1], q0 + GM);
    size_t rb = (size_t)(cols / 32) * 18, nbx = (size_t)(cols / 32);
    const uint8_t *W = (const uint8_t *)(intptr_t)wtab[ex];
    if (gather) {
        kt_tile<KT_Q4X, 64, NS, X2>(W, rb, rows, blockIdx.x * KT_BN, cols, xq, xs, xsum,
                                    DP(const int, 14) + q0, q1 - q0, out + (size_t)q0 * rows,
                                    (size_t)rows, ktsm, xl);
    } else {
        kt_tile<KT_Q4X, 64, NS, X2>(W, rb, rows, blockIdx.x * KT_BN, cols,
                                    xq + (size_t)q0 * cols, xs + (size_t)q0 * nbx,
                                    xsum + (size_t)q0 * nbx, NULL, q1 - q0,
                                    out + (size_t)q0 * rows, (size_t)rows, ktsm,
                                    X2 ? xl + (size_t)q0 * cols : NULL);
    }
}

/* The forms of k_kq_tc that only the runtime unit names (its attributes, runtime/launch.cu kt_attr): their
 * code in this unit (build.py: a template kernel's code is in the unit of its definition). */
template __global__ void k_kq_tc<KT_Q8R>(const gp_rec *, const int64_t *, const int8_t *, const float *,
                                         const float *);

/* The forms of this unit's template kernels that other units launch (build.py --instances). */
template __global__ void k_kq_tc<10>(gp_rec const*, long const*, signed char const*, float const*, float const*);
template __global__ void k_kq_tc<11>(gp_rec const*, long const*, signed char const*, float const*, float const*);
template __global__ void k_kq_tc<12>(gp_rec const*, long const*, signed char const*, float const*, float const*);
template __global__ void k_kq_tc<13>(gp_rec const*, long const*, signed char const*, float const*, float const*);
template __global__ void k_kq_tc<14>(gp_rec const*, long const*, signed char const*, float const*, float const*);
template __global__ void k_kq_tc<15>(gp_rec const*, long const*, signed char const*, float const*, float const*);
template __global__ void k_kq_tc<16>(gp_rec const*, long const*, signed char const*, float const*, float const*);
template __global__ void k_kq_tc<17>(gp_rec const*, long const*, signed char const*, float const*, float const*);
template __global__ void k_kq_tc<18>(gp_rec const*, long const*, signed char const*, float const*, float const*);
template __global__ void k_kq_tc<19>(gp_rec const*, long const*, signed char const*, float const*, float const*);
template __global__ void k_kq_tc<3>(gp_rec const*, long const*, signed char const*, float const*, float const*);
template __global__ void k_kq_tc<7>(gp_rec const*, long const*, signed char const*, float const*, float const*);
template __global__ void k_kq_tc<8>(gp_rec const*, long const*, signed char const*, float const*, float const*);
template __global__ void k_moe_gemm_q4x<0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, long const*, int, int, float*, signed char const*);
template __global__ void k_moe_gemm_q4x<1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, long const*, int, int, float*, signed char const*);
template __global__ void k_qmoe_dn_tc<0, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, int, int);
template __global__ void k_qmoe_dn_tc<1, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, int, int);
template __global__ void k_qmoe_dn_tc<2, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, int, int);
template __global__ void k_qmoe_dn_tc<3, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, int, int);
template __global__ void k_qmoe_dn_tc<4, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, int, int);
template __global__ void k_qmoe_dn_tc<5, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, int, int);
template __global__ void k_qmoe_dn_tc<5, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, int, int);
template __global__ void k_qmoe_dn_tc<7, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, int, int);
template __global__ void k_qmoe_dn_tc<9, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, int, int);
template __global__ void k_qmoe_gu_tc<0, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, int, int);
template __global__ void k_qmoe_gu_tc<1, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, int, int);
template __global__ void k_qmoe_gu_tc<2, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, int, int);
template __global__ void k_qmoe_gu_tc<3, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, int, int);
template __global__ void k_qmoe_gu_tc<4, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, int, int);
template __global__ void k_qmoe_gu_tc<5, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, int, int);
template __global__ void k_qmoe_gu_tc<5, 1>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, int, int);
template __global__ void k_qmoe_gu_tc<7, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, int, int);
template __global__ void k_qmoe_gu_tc<9, 0>(gp_rec const*, long const*, signed char const*, float const*, float const*, int, int, int);

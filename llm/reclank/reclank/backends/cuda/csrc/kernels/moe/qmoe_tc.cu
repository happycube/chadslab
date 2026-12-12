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

/* ---------- BF12 Tensor-Core MoE (GP_KQ_GROUP_MOE on sm_80+) ----------
 * Tile: 64 pairs (KG_B) x 128 output rows x 32 K-cols (1 BF12 group), double-buffered.
 * Activations are converted on-the-fly from float32 to two bfloat16 planes (X2=1, ~16-bit
 * precision matching k_gemm_bf16_tc<1,1>) or one plane (X2=0) in shared memory, while
 * BF12 weights stream via cp.async and decode in-register with bf12_frag.
 * Handles both routed experts (ex < E) and shared expert (ex == E), and arbitrary windows.
 * RECLANK_GPU_BF12_MOE_TC=0 falls back to scalar k_qmoe_gu / k_qmoe_dn. */
int bf12_moe_tc_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RECLANK_GPU_BF12_MOE_TC");
        on = v == NULL || atoi(v) != 0;
    }
    return gg_caps.tc ? on : 0;
}

template <int DN, int X2>
__global__ void __launch_bounds__(256) k_qmoe_bf12_tc(const gp_rec *r, const int64_t *e, int w0, int wn,
                                                      const uint16_t *xh, const uint16_t *xl)
{
    PDL_START();
    constexpr int QBM = 64, QBN = 128;
    constexpr size_t W12_B = (size_t)QBN * (BF12_LO + 16 + 4);
    extern __shared__ __align__(16) uint8_t qbsm[];
    uint16_t (*as_)[QBM][BHK + 8] = (uint16_t (*)[QBM][BHK + 8])qbsm;
    uint16_t (*al_)[QBM][BHK + 8] = (uint16_t (*)[QBM][BHK + 8])(qbsm + 2 * QBM * (BHK + 8) * 2);
    uint8_t *w12s = qbsm + (X2 ? 4 : 2) * QBM * (BHK + 8) * 2;
    qmoe_w w = qmoe_work(r, e);
    int tile = blockIdx.y;
    if (tile >= DP(const int, 18)[0]) {
        return;
    }
    int ex = w.tiles[3 * tile], p0 = w.tiles[3 * tile + 1], n = w.tiles[3 * tile + 2];
    if (wn > 0) {
        const int a = p0 > w0 ? p0 : w0, b = p0 + n < w0 + wn ? p0 + n : w0 + wn;
        if (a >= b) {
            return;
        }
        p0 = a;
        n = b - a;
    }
    int E = DI(5), hidden = DI(6), inner = DI(7);
    int rows, cols, n0;
    const uint8_t *w8;
    const float *xptr;
    float *out;
    size_t ldo;
    if (!DN) {
        int row0 = blockIdx.x * QBN, up = row0 >= inner;
        n0 = row0 - (up ? inner : 0);
        rows = inner;
        cols = hidden;
        w8 = ex < E ? (const uint8_t *)(intptr_t)DP(const int64_t, up ? 9 : 8)[ex]
                    : DP(const uint8_t, up ? 14 : 13);
        xptr = DP(const float, 0);
        out = DP(float, 19) + (size_t)(p0 - w0) * 2 * inner + (up ? inner : 0);
        ldo = (size_t)2 * inner;
    } else {
        n0 = blockIdx.x * QBN;
        rows = hidden;
        cols = inner;
        w8 = ex < E ? (const uint8_t *)(intptr_t)DP(const int64_t, 10)[ex]
                    : DP(const uint8_t, 15);
        xptr = DP(const float, 20) + (size_t)(p0 - w0) * inner;
        if (xh != NULL) {
            xh += (size_t)(p0 - w0) * inner;
            if (X2) {
                xl += (size_t)(p0 - w0) * inner;
            }
        }
        out = DP(float, 21) + (size_t)(p0 - w0) * hidden;
        ldo = (size_t)hidden;
    }
    const size_t rb12 = ((size_t)cols + cols / 2 + cols / 32 + 15) / 16 * 16;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int wm = (warp / 4) * 32, wn_ = (warp % 4) * 32;
    const int g = lane / 4, c = lane % 4;
    const int steps = cols / BHK;
    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
        }
    }
    auto load = [&](int st, int b) {
        int k0 = st * BHK;
        uint8_t *lo = w12s + b * W12_B, *hi = lo + QBN * BF12_LO, *exp_ = hi + QBN * 16;
        for (int q = threadIdx.x; q < QBN * 4; q += 256) {
            int nr = q / 4, part = q % 4;
            const uint8_t *wr = w8 + (size_t)min(n0 + nr, rows - 1) * rb12;
            if (part < 2) {
                cp_async16(lo + nr * BF12_LO + 16 * part, wr + k0 + 16 * part);
            } else if (part == 2) {
                cp_async16(hi + nr * 16, wr + cols + k0 / 2);
            } else {
                cp_async4(exp_ + nr * 4, wr + cols + cols / 2 + (st & ~3));
            }
        }
        if (xh != NULL) {
            int m = threadIdx.x / 4, kk = (threadIdx.x % 4) * 8;
            if (m < n) {
                int src = DN ? m : w.ptok[p0 + m];
                size_t o = (size_t)src * cols + k0 + kk;
                cp_async16(&as_[b][m][kk], xh + o);
                if (X2) {
                    cp_async16(&al_[b][m][kk], xl + o);
                }
            } else {
                *(uint4 *)&as_[b][m][kk] = make_uint4(0u, 0u, 0u, 0u);
                if (X2) {
                    *(uint4 *)&al_[b][m][kk] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            cp_async_commit();
            return;
        }
        cp_async_commit();
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int q = threadIdx.x + 256 * it;
            int m = q / 8, kk = (q % 8) * 4;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (m < n) {
                int src = DN ? m : w.ptok[p0 + m];
                v = *(const float4 *)(xptr + (size_t)src * cols + k0 + kk);
            }
            uint16_t h0 = f2bf_rn(v.x), h1 = f2bf_rn(v.y), h2 = f2bf_rn(v.z), h3 = f2bf_rn(v.w);
            *(uint2 *)&as_[b][m][kk] = make_uint2((uint32_t)h0 | ((uint32_t)h1 << 16),
                                                  (uint32_t)h2 | ((uint32_t)h3 << 16));
            if (X2) {
                uint16_t l0 = f2bf_rn(v.x - __uint_as_float((uint32_t)h0 << 16));
                uint16_t l1 = f2bf_rn(v.y - __uint_as_float((uint32_t)h1 << 16));
                uint16_t l2 = f2bf_rn(v.z - __uint_as_float((uint32_t)h2 << 16));
                uint16_t l3 = f2bf_rn(v.w - __uint_as_float((uint32_t)h3 << 16));
                *(uint2 *)&al_[b][m][kk] = make_uint2((uint32_t)l0 | ((uint32_t)l1 << 16),
                                                      (uint32_t)l2 | ((uint32_t)l3 << 16));
            }
        }
    };
    load(0, 0);
    for (int st = 0; st < steps; ++st) {
        int b = st & 1;
        if (st + 1 < steps) {
            load(st + 1, b ^ 1);
            cp_async_wait1();
        } else {
            cp_async_wait0();
        }
        __syncthreads();
        uint32_t bf12[2][4][2];
        {
            const uint8_t *lo = w12s + b * W12_B, *hi = lo + QBN * BF12_LO, *exp_ = hi + QBN * 16;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int nr = wn_ + j * 8 + g;
                const uint8_t *lr = lo + nr * BF12_LO + 2 * c, *hr = hi + nr * 16 + 2 * c;
                uint32_t E2 = (exp_[nr * 4 + (st & 3)] | 256u) * 0x00010001u;
                uint32_t h0 = *(const uint16_t *)hr, h1 = *(const uint16_t *)(hr + 8);
                bf12[0][j][0] = bf12_frag(*(const uint16_t *)lr, h0, 0, E2);
                bf12[0][j][1] = bf12_frag(*(const uint16_t *)(lr + 8), h1, 0, E2);
                bf12[1][j][0] = bf12_frag(*(const uint16_t *)(lr + 16), h0, 4, E2);
                bf12[1][j][1] = bf12_frag(*(const uint16_t *)(lr + 24), h1, 4, E2);
            }
        }
        #pragma unroll
        for (int ks = 0; ks < BHK / 16; ++ks) {
            int kk = ks * 16;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int r0 = wm + i * 16;
                if (r0 >= n) {
                    continue;
                }
                uint32_t a[4];
                ldsm_x4(a, &as_[b][r0 + (lane & 15)][kk + ((lane >> 4) << 3)]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    mma16816_bf16(acc[i][j], a, bf12[ks][j]);
                }
                if (X2) {
                    ldsm_x4(a, &al_[b][r0 + (lane & 15)][kk + ((lane >> 4) << 3)]);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        mma16816_bf16(acc[i][j], a, bf12[ks][j]);
                    }
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int col = n0 + wn_ + j * 8 + 2 * c;
            int m = wm + i * 16 + g;
            if (m < n) {
                if (col < rows) out[(size_t)m * ldo + col] = acc[i][j][0];
                if (col + 1 < rows) out[(size_t)m * ldo + col + 1] = acc[i][j][1];
            }
            if (m + 8 < n) {
                if (col < rows) out[(size_t)(m + 8) * ldo + col] = acc[i][j][2];
                if (col + 1 < rows) out[(size_t)(m + 8) * ldo + col + 1] = acc[i][j][3];
            }
        }
    }
}

/* Convert the active rows [w0, min(work[1], w0 + wn)) of act2 to bfloat16 plane(s),
 * skipping empty windows immediately. */
__global__ void k_qmoe_act_to_bf16(const gp_rec *r, const int64_t *e, int w0, int wn,
                                   uint16_t *y, uint16_t *ylo)
{
    PDL_START();
    int inner = DI(7);
    int64_t rows = DP(const int, 18)[1] - (int64_t)w0;
    if (rows <= 0) {
        return;
    }
    if (wn > 0 && rows > wn) {
        rows = wn;
    }
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * inner) {
        return;
    }
    float v = DP(const float, 20)[i];
    uint16_t h = f2bf_rn(v);
    y[i] = h;
    if (ylo != NULL) {
        ylo[i] = f2bf_rn(v - __uint_as_float((uint32_t)h << 16));
    }
}

void qmoe_bf12_tc_launch(int dn, const gp_rec *dr, const int64_t *denv, unsigned nblocks, unsigned tiles,
                         int w0, int wn, int x1, const uint16_t *xh, const uint16_t *xl, cudaStream_t s)
{
    constexpr size_t sm2 = 4u * 64u * (BHK + 8u) * 2u + 2u * 128u * (BF12_LO + 16u + 4u);
    constexpr size_t sm1 = 2u * 64u * (BHK + 8u) * 2u + 2u * 128u * (BF12_LO + 16u + 4u);
    static int attr = -1;
    if (attr != gg_epoch) {
        cudaFuncSetAttribute(k_qmoe_bf12_tc<0, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_qmoe_bf12_tc<1, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_qmoe_bf12_tc<0, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_qmoe_bf12_tc<1, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        attr = gg_epoch;
    }
    dim3 grid(nblocks, tiles);
    if (x1) {
        if (dn) {
            k_qmoe_bf12_tc<1, 0><<<grid, 256, sm1, s>>>(dr, denv, w0, wn, xh, xl);
        } else {
            k_qmoe_bf12_tc<0, 0><<<grid, 256, sm1, s>>>(dr, denv, w0, wn, xh, xl);
        }
    } else {
        if (dn) {
            k_qmoe_bf12_tc<1, 1><<<grid, 256, sm2, s>>>(dr, denv, w0, wn, xh, xl);
        } else {
            k_qmoe_bf12_tc<0, 1><<<grid, 256, sm2, s>>>(dr, denv, w0, wn, xh, xl);
        }
    }
}

void qmoe_act_to_bf16_launch(const gp_rec *dr, const int64_t *denv, int w0, int wn,
                             size_t na, uint16_t *y, uint16_t *ylo, cudaStream_t s)
{
    k_qmoe_act_to_bf16<<<(unsigned)cdiv(na, 256), 256, 0, s>>>(dr, denv, w0, wn, y, ylo);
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

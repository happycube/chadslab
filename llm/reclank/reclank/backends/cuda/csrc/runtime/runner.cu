/* The launch of kernel K<F> (k_qmoe_*_dp4a) for the format f of the tiles
 * of dp4a (kd_format), with the last argument a. */
#define KD_SWITCH(f, K, X2, grid, a, xl)                                                  \
    switch (f) {                                                                          \
    case KD_Q5K: K<KD_Q5K, X2><<<grid, 256, 0, s>>>(dr, denv, g->kqx, xs, xsum, a, xl); break; \
    case KT_Q8R: K<KT_Q8R, X2><<<grid, 256, 0, s>>>(dr, denv, g->kqx, xs, xsum, a, xl); break; \
    case KT_Q80: K<KT_Q80, X2><<<grid, 256, 0, s>>>(dr, denv, g->kqx, xs, xsum, a, xl); break; \
    case KT_Q51: K<KT_Q51, X2><<<grid, 256, 0, s>>>(dr, denv, g->kqx, xs, xsum, a, xl); break; \
    case KT_Q40: K<KT_Q40, X2><<<grid, 256, 0, s>>>(dr, denv, g->kqx, xs, xsum, a, xl); break; \
    case KT_NV4: K<KT_NV4, X2><<<grid, 256, 0, s>>>(dr, denv, g->kqx, xs, xsum, a, xl); break; \
    case KT_NVX: K<KT_NVX, X2><<<grid, 256, 0, s>>>(dr, denv, g->kqx, xs, xsum, a, xl); break; \
    case KT_Q6K: K<KT_Q6K, X2><<<grid, 256, 0, s>>>(dr, denv, g->kqx, xs, xsum, a, xl); break; \
    default: K<KT_Q4K, X2><<<grid, 256, 0, s>>>(dr, denv, g->kqx, xs, xsum, a, xl); break;     \
    }

/* KD_SWITCH, and the formats of the dense rows only (kd_dense_format: kernels/quant/iq.cuh) */
#define KD_SWITCH_DENSE(f, K, X2, grid, a, xl)                                                    \
    switch (f) {                                                                                  \
    case KT_IQ4XS: K<KT_IQ4XS, X2><<<grid, 256, 0, s>>>(dr, denv, g->kqx, xs, xsum, a, xl); break;    \
    case KT_IQ4NL: K<KT_IQ4NL, X2><<<grid, 256, 0, s>>>(dr, denv, g->kqx, xs, xsum, a, xl); break;    \
    case KT_Q3K: K<KT_Q3K, X2><<<grid, 256, 0, s>>>(dr, denv, g->kqx, xs, xsum, a, xl); break;        \
    case KT_IQ3S: K<KT_IQ3S, X2><<<grid, 256, 0, s>>>(dr, denv, g->kqx, xs, xsum, a, xl); break;      \
    case KT_IQ3XXS: K<KT_IQ3XXS, X2><<<grid, 256, 0, s>>>(dr, denv, g->kqx, xs, xsum, a, xl); break;  \
    case KT_IQ2XXS: K<KT_IQ2XXS, X2><<<grid, 256, 0, s>>>(dr, denv, g->kqx, xs, xsum, a, xl); break;  \
    case KT_IQ2XS: K<KT_IQ2XS, X2><<<grid, 256, 0, s>>>(dr, denv, g->kqx, xs, xsum, a, xl); break;    \
    case KT_IQ2S: K<KT_IQ2S, X2><<<grid, 256, 0, s>>>(dr, denv, g->kqx, xs, xsum, a, xl); break;      \
    case KT_IQ1S: K<KT_IQ1S, X2><<<grid, 256, 0, s>>>(dr, denv, g->kqx, xs, xsum, a, xl); break;      \
    case KT_IQ1M: K<KT_IQ1M, X2><<<grid, 256, 0, s>>>(dr, denv, g->kqx, xs, xsum, a, xl); break;      \
    default: KD_SWITCH(f, K, X2, grid, a, xl);                                                    \
    }

/* RECLANK_DS_ROUTE_FUSE=0: GP_DS_ROUTER, GP_HOT_SPLIT and GP_SIGNAL of a step as three kernels. */
static int ds_route_fuse_on(void)
{
    static int v = -1;
    if (v < 0) {
        const char *s = getenv("RECLANK_DS_ROUTE_FUSE");
        v = s ? atoi(s) != 0 : 1;
    }
    return v;
}

static int ds_attn_g2_on(void)
{
    static int v = -1;
    if (v < 0) {
        const char *s = getenv("RECLANK_DS_ATTN_G2");
        v = s ? atoi(s) != 0 : 1;
    }
    return v;
}

/* RECLANK_DS_HOT_TC6: the hot experts by ds_hot_tc6 (the lists, then the held experts' items) for the
 * groups of a prompt (bit 0), the steps (bit 1: t 1) and the verify groups (bit 2: t 2 .. 8; a pair of
 * lanes' steps too); default 5: a step's experts take a pair or two each, and k_ds_hot_gu reads their
 * weights as fast (34.2 ms a step either way); a verify group of 4 to 8 rows 1-4% faster */
static int ds_hot_tc6_on(int64_t t)
{
    static int v = -1;
    if (v < 0) {
        const char *s = getenv("RECLANK_DS_HOT_TC6");
        v = s ? atoi(s) : 5;
    }
    return (v >> (t > 8 ? 0 : t == 1 ? 1 : 2)) & 1;
}

static int ds_attn_tc_on(void)
{
    static int v = -1;
    if (v < 0) {
        const char *s = getenv("RECLANK_DS_ATTN_TC");
        v = s ? atoi(s) != 0 : 0;
    }
    return v;
}

/* an expert device's copy (expert_dev.cu, Nemotron) with RECLANK_EX_HG=0: its groups by the rows
 * kernels, not k_nm_hg_* (a test) */
static int gg_nm_hg_off;

/* GP_DS_STAGE_PULL beside the program's kernels: the stream's event after the pick, the pull on gg_side
 * after it, then the pull's event gg_side_ev[ev]; GP_DS_STAGE_JOIN makes the stream wait for that event
 * (in a graph: a branch, joined in the same segment: rc_gpu_load). Made by a thread when it loads or first runs
 * such a program. */
#define GG_SIDE_EV 4
static __thread cudaStream_t gg_side;            /* (each thread its own: the lanes, rc_gpu_lane) */
static __thread cudaEvent_t gg_side_fork, gg_side_ev[GG_SIDE_EV];
static __thread int gg_side_ep;

static int gg_side_init(void)
{
    if (gg_side != NULL && gg_side_ep == gg_epoch) {
        return 0;
    }
    CK(cudaStreamCreateWithFlags(&gg_side, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&gg_side_fork, cudaEventDisableTiming));
    for (int k = 0; k < GG_SIDE_EV; ++k) {
        CK(cudaEventCreateWithFlags(&gg_side_ev[k], cudaEventDisableTiming));
    }
    gg_side_ep = gg_epoch;
    return 0;
}

/* The branch of a program (GP_F_SIDE, GP_F_JOIN): from the first side record the stream's event, gg_br_s
 * waits for it, and the side records launch on gg_br_s (the thread's stream set to it for their launch;
 * their int8 x in kqx2, no int8 x of the launch before); a record with GP_F_JOIN, or the end of a segment
 * (gg_br_close), makes the stream wait for gg_br_s. In a graph: a branch of the capture. gg_br_s has the
 * highest priority (the graphs use the nodes' priorities): its blocks go first as the SMs free up, the
 * stream's fill the rest. Hy4-flash: the attention's chain of small kernels on the branch, attn_gate (65 us
 * of a step's layer on the 3090, all the SMs) beside it; at the same priority attn_gate's blocks, launched
 * first, held every SM until it was nearly done. RECLANK_GPU_BRANCH=0: the side records on the stream. */
static __thread int gg_br_open, gg_br_ep;
static __thread cudaEvent_t gg_br_fork, gg_br_join;
static __thread cudaStream_t gg_br_s;

static int gg_branch_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RECLANK_GPU_BRANCH");
        on = !(v && v[0] == '0');
    }
    return on;
}

static int gg_br_close(void)
{
    if (gg_br_open) {
        gg_br_open = 0;
        CK(cudaEventRecord(gg_br_join, gg_br_s));
        CK(cudaStreamWaitEvent(gg_stream, gg_br_join, 0));
    }
    return 0;
}

/* The rows of a window of the sort of a GP_KQ_GROUP_MOE of P pairs on the tensor cores (RECLANK_GPU_MOE_WIN,
 * rows; 0: P), or P: on a GPU with the tensor cores, the records with no shared expert, not KQ_NVX
 * (FP4-Local's A4) or MUL1 (their own windows, e3_win). Their act, act2 and de have these rows (gpu35 _pair_rows, rc_gpu_qmoe_win): a
 * mixed group of 4096 rows of Hy4-flash had 69632 pairs, 1.71 GB of them (the most of its 1.88 GB arena),
 * in windows of about 12288 rows 0.3 GB. */
static int64_t qmoe_win(int64_t P, int gtype, int dtype, int has_shared)
{
    static int64_t rows = -1;
    if (rows < 0) {
        const char *v = getenv("RECLANK_GPU_MOE_WIN");
        rows = v != NULL ? atoll(v) : 12288;
    }
    /* (a GPU with the tensor cores: such a record takes k_qmoe_*_tc or the float32 k_qmoe_gu, k_qmoe_dn,
     * both in windows; not the dp4a tiles of a GPU without them) */
    if (rows <= 0 || P <= rows || has_shared || !gg_caps.tc || gtype == KQ_NVX || dtype == KQ_NVX ||
        kq_e3_k(gtype) || kq_e3_k(dtype)) {
        return P;
    }
    int64_t nw = (P + rows - 1) / rows;
    return ((P + nw - 1) / nw + 63) / 64 * 64;
}

extern "C" int64_t rc_gpu_qmoe_win(int64_t P, int gtype, int dtype, int has_shared)
{
    return qmoe_win(P, gtype, dtype, has_shared);
}

static int gg_launch_rec(const gg_prog *g, const gp_rec *r, const gp_rec *dr, const int64_t *denv);

/* the most records a kernel runs for those after it (gg_skip) */
#define GG_SKIP_MAX 12

/* The batch of k_kq_gemm_f_n from record r: r and the records after it that take kq_gemm_f's KQ_BF12 path (a large
 * group without the tensor cores) with its tokens, each x apart from the outs before it and each out apart from
 * every x and out before (bf12_batch's rule: one launch gives each record's values). Returns their count (0: r
 * alone) with the batch in *bt. RECLANK_GPU_GEMMF_BATCH=0: none. */
static int gemmf_batch(const gg_prog *g, const gp_rec *r, kf_batch *bt)
{
    static int on = -1, maxrows = 0;
    if (on < 0) {
        const char *v = getenv("RECLANK_GPU_GEMMF_BATCH");
        on = !(v && v[0] == '0');
        v = getenv("RECLANK_GPU_GEMMF_BATCH_ROWS");
        maxrows = v ? atoi(v) : 1024;
    }
    if (!on || g == NULL || gg_caps.tc) {
        return 0;
    }
    int bad = 0;
    /* (products of more rows than maxrows stay alone: a batch of the P6000's q, rel, sink, gate, k, v took 10.0 ms
     * against 8.0 for their launches, those of up to 1024 rows gain) */
    auto ok = [&](const gp_rec *q) {
        return q->op == GP_KQ_LINEAR && !(q->flags & (GP_F_SIDE | GP_F_JOIN)) && hlit(q, 5, &bad) == KQ_BF12 &&
               hlit(q, 8, &bad) > MT_MAX && hlit(q, 7, &bad) % 32 == 0 && hlit(q, 6, &bad) <= maxrows;
    };
    if (!ok(r)) {
        return 0;
    }
    const int64_t t = hlit(r, 8, &bad);
    uintptr_t xs[KF_NB], xe[KF_NB], os[KF_NB], oe[KF_NB];
    int n = 0, nb = 0;
    for (const gp_rec *q = r; q < g->hcode + g->n_code && n < KF_NB; ++q) {
        if (!ok(q) || hlit(q, 8, &bad) != t) {
            break;
        }
        const int64_t rows = hlit(q, 6, &bad), cols = hlit(q, 7, &bad);
        const uintptr_t x0 = (uintptr_t)hi(q, g->henv, 3), x1 = x0 + (uintptr_t)(t * cols * 4);
        const uintptr_t o0 = (uintptr_t)hi(q, g->henv, 9), o1 = o0 + (uintptr_t)(t * rows * 4);
        int clash = 0;
        for (int k = 0; k < n; ++k) {
            clash |= (x0 < oe[k] && os[k] < x1) || (o0 < oe[k] && os[k] < o1) || (o0 < xe[k] && xs[k] < o1);
        }
        if (clash || bad) {
            break;
        }
        xs[n] = x0, xe[n] = x1, os[n] = o0, oe[n] = o1;
        bt->w[n] = (const uint8_t *)(intptr_t)hi(q, g->henv, 4);
        bt->x[n] = (const float *)x0;
        bt->o[n] = (float *)o0;
        bt->rb[n] = (long long)kq_row_bytes(KQ_BF12, (int)cols);
        bt->rows[n] = (int)rows;
        bt->cols[n] = (int)cols;
        bt->b0[n] = nb;
        nb += (int)cdiv(rows, KF_BM);
        ++n;
    }
    if (n < 2 || bad) {
        return 0;
    }
    bt->b0[n] = nb;
    bt->n = n;
    return n;
}

/* 1 when a KQ_BF12 product of t tokens goes to the CUDA cores on a GPU with the tensor cores, as a group's
 * (2 to 4 tokens: a verify group; 8 were slower) of a matrix of at most 4096 rows and 8192 columns: k_kq_linear_bf12_rn's
 * batches, the weights once for the tokens and a visit's products in one launch (the tensor cores took each
 * product alone; the 3090, Inkling's verify of 2 tokens 23.0 -> 21.2 ms, of 4 31.5 -> 30.4). Each token gets the
 * bits of a token alone. RECLANK_GPU_BF12_GRP_CC=1 turns it on (models/inkling2/gpu.py sets it; the other
 * families' groups keep the tensor cores, not measured with it). */
/* RECLANK_GPU_BF12_GRP_T: the most tokens (2 .. 8). Bolt's LiLiCorr rounds (verifies of 8) with 8: 36.1-37.6 ->
 * 36.7-38.8 ms a round on the 3090, so it keeps the tensor cores (the rule off there) */
static int bf12_grp_tmax = 4;
static int bf12_grp_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RECLANK_GPU_BF12_GRP_CC");
        on = v && v[0] == '1';
        v = getenv("RECLANK_GPU_BF12_GRP_T");
        if (v && atoi(v) >= 2 && atoi(v) <= 8) {
            bf12_grp_tmax = atoi(v);
        }
    }
    return on;
}
static int bf12_grp_cc(int64_t ty, int64_t t, int64_t rows, int64_t cols)
{
    return ty == KQ_BF12 && t >= 2 && rows <= 4096 && cols <= 8192 && bf12_grp_on() && t <= bf12_grp_tmax;
}

/* 1 when GP_KQ_LINEAR record r goes to k_kq_linear_bf12 (gg_launch_rec's choice for KQ_BF12 rows of a step or
 * a small group: not the tensor cores, not the split nor the head's kernels) */
static int bf12_cc(const gp_rec *r)
{
    int bad = 0;
    if (r->op != GP_KQ_LINEAR || (r->flags & (GP_F_SIDE | GP_F_JOIN))) {
        return 0;
    }
    const int64_t ty = hlit(r, 5, &bad), rows = hlit(r, 6, &bad), cols = hlit(r, 7, &bad), t = hlit(r, 8, &bad);
    if (bad || ty != KQ_BF12 || t < 1 || t > 8 || cols % 32 != 0 || !bf16_nt_on() ||
        (kq_split_on() && cols >= 8192) || (t >= 2 && rows >= 16384)) {
        return 0;
    }
    const int tc = bt_on() && bt_shape((int)ty, (int)rows, (int)cols) && !(t == 1 && rows <= 4096 && cols <= 4096) &&
                   !(cols >= 4096 && rows >= 16384) && !bf12_grp_cc(ty, t, rows, cols);
    return !tc;
}

/* 1 when a single-token KQ_BF12 matrix (rows >= 1024, cols >= 512) uses 2 rows a warp on a GPU without the
 * tensor cores (k_kq_linear_bf12_r<1, 2> / _rn<1>): RECLANK_GPU_BF12_R1=0 keeps a warp a row */
static int bf12_r1_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RECLANK_GPU_BF12_R1");
        on = v ? v[0] != '0' : !gg_caps.tc;
    }
    return on;
}

/* 1 when a batch of t tokens (bf12_batch) goes to k_kq_linear_bf12_rn: a group (or a step with bf12_r1_on) on a
 * GPU without the tensor cores */
static int bf12_rn_on(int64_t t)
{
    return (t >= 2 && (!gg_caps.tc || bf12_grp_on())) || (t == 1 && !gg_caps.tc && bf12_r1_on());
}

/* The batch of k_kq_linear_bf12_n (_rn: bf12_rn_on) from record r (bf12_cc): r and the records after it of
 * bf12_cc with its tokens, each x apart from the outs before it and each out apart from every x and out before
 * (so one launch gives each record's values). Returns their count (0: r alone, k_kq_linear_bf12) and their blocks in
 * *blocks. RECLANK_GPU_BF12_BATCH=0: none. */
static int bf12_batch(const gg_prog *g, const gp_rec *r, unsigned *blocks)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RECLANK_GPU_BF12_BATCH");
        on = !(v && v[0] == '0');
    }
    if (!on || g == NULL || !bf12_cc(r)) {
        return 0;
    }
    int bad = 0;
    const int64_t t = hlit(r, 8, &bad);
    uintptr_t xs[GG_SKIP_MAX + 1], xe[GG_SKIP_MAX + 1], os[GG_SKIP_MAX + 1], oe[GG_SKIP_MAX + 1];
    int n = 0;
    int64_t nb = 0;
    for (const gp_rec *q = r; q < g->hcode + g->n_code && n <= GG_SKIP_MAX; ++q) {
        if (!bf12_cc(q) || hlit(q, 8, &bad) != t) {
            break;
        }
        const uintptr_t x0 = (uintptr_t)hi(q, g->henv, 3), x1 = x0 + (uintptr_t)(t * hlit(q, 7, &bad) * 4);
        const uintptr_t o0 = (uintptr_t)hi(q, g->henv, 9), o1 = o0 + (uintptr_t)(t * hlit(q, 6, &bad) * 4);
        int clash = 0;
        for (int k = 0; k < n; ++k) {
            clash |= (x0 < oe[k] && os[k] < x1) || (o0 < oe[k] && os[k] < o1) || (o0 < xe[k] && xs[k] < o1);
        }
        if (clash || bad) {
            break;
        }
        xs[n] = x0, xe[n] = x1, os[n] = o0, oe[n] = o1;
        const int rows = (int)hlit(q, 6, &bad), cols = (int)hlit(q, 7, &bad);
        nb += cdiv(rows, bf12_rn_on(t) ? bf12_rn_rpb(rows, cols, (int)t) : bf12_rpb(cols));
        ++n;
    }
    if (n < 2 || bad) {
        return 0;
    }
    *blocks = (unsigned)nb;
    return n;
}

/* The most rows of a small group (a verify's) that Inkling's fused records take (k_ink_resn, k_ink_mixn, k_ink_router,
 * k_ink_chain's records apart): RECLANK_GPU_INK_RESN_T (1 .. INK_RN_MAXT; 1: steps only), default INK_RN_MAXT.
 * k_ink_resn and k_ink_mixn run all t rows across one grid of NP blocks (16 on Pascal, 32 on Ampere). */
static int ink_tmax(void)
{
    static int tmax = -1;
    if (tmax < 0) {
        const char *v = getenv("RECLANK_GPU_INK_RESN_T");
        tmax = v && atoi(v) >= 1 && atoi(v) <= INK_RN_MAXT ? atoi(v) : INK_RN_MAXT;
    }
    return tmax;
}

/* 1 when record r is one row that k_ink_chain runs (its own kernel's checks); start: an Inkling record (a
 * chain starts there) */
static int ink_chain_ok(const gp_rec *r, int start)
{
    int bad = 0;
    if (r->flags & (GP_F_SIDE | GP_F_JOIN | GP_F_LAYER_END)) {
        return 0;
    }
    int ok = 0;
    switch (r->op) {
    case GP_INK_CONV: {
        const int64_t C = hlit(r, 7, &bad), heads = hlit(r, 8, &bad);
        ok = hlit(r, 6, &bad) == 1 && C <= INK_CONV_MAXC && !(hlit(r, 11, &bad) != 0 && heads > 64) &&
             !(hlit(r, 10, &bad) == 1 && r->tag[1] == GP_T_NONE);
        break;
    }
    case GP_INK_ATTN_RES:
        ok = hlit(r, 6, &bad) == 1 && hlit(r, 2, &bad) + 1 <= INK_AR_MAXS && hlit(r, 5, &bad) <= INK_AR_MAXQ &&
             hlit(r, 5, &bad) >= 1;
        break;
    case GP_INK_RMSCAT:
        ok = hlit(r, 3, &bad) == 1;
        break;
    case GP_INK_QR:
        ok = hlit(r, 5, &bad) == 1 && hlit(r, 7, &bad) % 32 == 0 && hlit(r, 7, &bad) <= 128 && hlit(r, 8, &bad) <= 32;
        break;
    case GP_INK_GATE_MIX:
        ok = hlit(r, 5, &bad) <= 65536;
        break;
    case GP_RMS_NORM:
        ok = !start && hlit(r, 3, &bad) == 1;
        break;
    case GP_ADD:
    case GP_SIGMUL:
        ok = !start && hlit(r, 3, &bad) <= 65536;
        break;
    case GP_COPY:
        ok = !start && hlit(r, 2, &bad) <= 262144;
        break;
    default:
        break;
    }
    return ok && !bad;
}

/* The chain of k_ink_chain from record r: r (an Inkling record) and the records after it of ink_chain_ok (not a
 * layer's first: a chained layer's graph ends before it). Returns their count (below 2: none). RECLANK_GPU_INK_CHAIN
 * = 0: none. */
static int ink_chain_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RECLANK_GPU_INK_CHAIN");
        on = !(v && v[0] == '0');
    }
    return on;
}

static int ink_chain(const gg_prog *g, const gp_rec *r)
{
    if (!ink_chain_on() || g == NULL || !ink_chain_ok(r, 1)) {
        return 0;
    }
    int n = 1;
    for (const gp_rec *q = r + 1; q < g->hcode + g->n_code && n <= GG_SKIP_MAX; ++q, ++n) {
        if ((q->flags & GP_F_LAYER) || !ink_chain_ok(q, 0)) {
            break;
        }
    }
    return n >= 2 ? n : 0;
}

/* The records of k_ink_resn from r, a step's [GP_INK_CONV] [GP_ADD] [GP_COPY].. [GP_INK_ATTN_RES [norm]..]: the conv
 * static with no norm to rows; the add of its out (its out the partial P); the copies of P; the attention
 * residual of P (at most INK_AR_MAXQ queries); the norms of its queries' outputs (GP_RMS_NORM, or GP_INK_RMSCAT
 * with a message apart from them). A conv or an attention residual there; no conv nor add: P the first copy's
 * source, or the attention residual's partial. Every record of the same t rows: 1 (a step), or up to
 * INK_RN_MAXT (a small group: a verify's; RECLANK_GPU_INK_RESN_T the most, 1: steps only). The roles in m[5]
 * (cv, ad, nc, nn, t; nn -1: no attention residual). Returns the count (0: none). RECLANK_GPU_INK_RESN=0: none. */
static int ink_resn(const gg_prog *g, const gp_rec *r, int *m)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RECLANK_GPU_INK_RESN");
        on = !(v && v[0] == '0');
    }
    const int tmax = ink_tmax();
    if (!on || g == NULL) {
        return 0;
    }
    int bad = 0;
    const gp_rec *end = g->hcode + g->n_code, *q = r;
    const int64_t f = GP_F_SIDE | GP_F_JOIN | GP_F_LAYER_END;
#define RN_FL(q) (((q)->flags & f) || ((q) > r && ((q)->flags & GP_F_LAYER)))
    int cv = 0, ad = 0, nc = 0, nn = -1;
    /* t the rows (0: not yet known), H a row's channels, TH all the rows' (the add's and the copies' sizes) */
    int64_t P = 0, H = 0, t = 0, TH = 0, nq_ar = 0;
    if (q < end && q->op == GP_INK_CONV && !RN_FL(q) && hlit(q, 6, &bad) >= 1 && hlit(q, 6, &bad) <= tmax &&
        hlit(q, 10, &bad) == 0 && hlit(q, 11, &bad) == 0 && hlit(q, 14, &bad) == 0 &&
        (q->tag[1] == GP_T_NONE || hi(q, g->henv, 1) == 0) && hlit(q, 7, &bad) <= INK_RN_P * INK_RN_T) {
        cv = 1;
        t = hlit(q, 6, &bad);
        H = hlit(q, 7, &bad);
        TH = t * H;
        P = hi(q, g->henv, 4);
        ++q;
        if (q < end && q->op == GP_ADD && !RN_FL(q) && hlit(q, 3, &bad) == TH &&
            (hi(q, g->henv, 0) == P || hi(q, g->henv, 1) == P)) {
            ad = 1;
            P = hi(q, g->henv, 2);
            ++q;
        }
    }
    if (!cv && q < end && q->op == GP_COPY && !RN_FL(q)) {
        /* (copies first: P their source, an attention residual of P must follow) */
        TH = hlit(q, 2, &bad) / 4;
        P = hi(q, g->henv, 0);
    }
    while (q < end && q->op == GP_COPY && !RN_FL(q) && nc < 4 && (cv || nc > 0 || q == r) && TH > 0 &&
           hlit(q, 2, &bad) == TH * 4 && hi(q, g->henv, 0) == P) {
        ++nc;
        ++q;
    }
    if (q < end && q->op == GP_INK_ATTN_RES && !RN_FL(q) && hlit(q, 6, &bad) >= 1 && hlit(q, 6, &bad) <= tmax &&
        (t == 0 || hlit(q, 6, &bad) == t) && hlit(q, 2, &bad) + 1 <= INK_AR_MAXS && hlit(q, 5, &bad) >= 1 &&
        hlit(q, 5, &bad) <= INK_AR_MAXQ && hlit(q, 7, &bad) <= INK_RN_P * INK_RN_T &&
        ((cv || nc) ? hlit(q, 6, &bad) * hlit(q, 7, &bad) == TH && hi(q, g->henv, 3) == P : 1)) {
        t = hlit(q, 6, &bad);
        H = hlit(q, 7, &bad);
        const int64_t nq = hlit(q, 5, &bad), ao = hi(q, g->henv, 4), os = hlit(q, 9, &bad);
        nq_ar = nq;
        ++q;
        nn = 0;
        while (q < end && !RN_FL(q) && nn < INK_AR_MAXQ && !bad) {
            const int64_t x = hi(q, g->henv, 0);
            const int qi = os > 0 && x >= ao && (x - ao) % (os * 4) == 0 ? (int)((x - ao) / (os * 4)) : -1;
            if (qi < 0 || qi >= nq) {
                break;
            }
            if (q->op == GP_RMS_NORM && hlit(q, 3, &bad) == t && hlit(q, 4, &bad) == H) {
                ++nn;
                ++q;
            } else if (q->op == GP_INK_RMSCAT && hlit(q, 3, &bad) == t && hlit(q, 4, &bad) == H &&
                       !(hi(q, g->henv, 1) >= ao && hi(q, g->henv, 1) < ao + nq * os * 4)) {
                ++nn;
                ++q;
            } else {
                break;
            }
        }
    } else if (!cv) {
        return 0;
    }
#undef RN_FL
    const int n = (int)(q - r);
    if (bad || n > GG_SKIP_MAX + 1 || (n < 2 && nn < 0) || t < 1) {
        return 0;
    }
    m[0] = cv, m[1] = ad, m[2] = nc, m[3] = nn, m[4] = (int)t, m[5] = (nn <= 1 && nq_ar <= 1), m[6] = (int)H;
    return n;
}

/* 1 when GP_KQ_LINEAR q is a few long KQ_BF12 rows of one token that k_ink_down_n takes (Inkling's message gates'
 * downs: rows <= 256, 4096 < cols <= 512 INK_DN_W; the tensor cores' k_kq_bf12_tc took them, 7.6 us each) */
static int ink_down_ok(const gp_rec *q)
{
    int bad = 0;
    if (q->op != GP_KQ_LINEAR || (q->flags & (GP_F_SIDE | GP_F_JOIN))) {
        return 0;
    }
    const int64_t cols = hlit(q, 7, &bad), t = hlit(q, 8, &bad);
    return hlit(q, 5, &bad) == KQ_BF12 && t >= 1 && t <= 4 && hlit(q, 6, &bad) <= 256 && cols > 4096 &&
           cols <= 512 * INK_DN_W && cols % 32 == 0 && !bad;
}

/* The batch of k_ink_down_n from r (Inkling's: gg_moe_rot bit 16; RECLANK_GPU_INK_DOWN=0 none): r and the records
 * after it of ink_down_ok with its columns and tokens, apart (bf12_batch's rule). Returns their count (0: none);
 * *blocks, *warps, *t_out the launch's. */
static int ink_down_batch(const gg_prog *g, const gp_rec *r, unsigned *blocks, unsigned *warps, int *t_out)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RECLANK_GPU_INK_DOWN");
        on = !(v && v[0] == '0');
    }
    if (!on || g == NULL || !(gg_moe_rot & 16) || !ink_down_ok(r)) {
        return 0;
    }
    int bad = 0;
    const int64_t cols = hlit(r, 7, &bad), t = hlit(r, 8, &bad);
    uintptr_t xs[GG_SKIP_MAX + 1], xe[GG_SKIP_MAX + 1], os[GG_SKIP_MAX + 1], oe[GG_SKIP_MAX + 1];
    int n = 0;
    int64_t nb = 0;
    for (const gp_rec *q = r; q < g->hcode + g->n_code && n <= GG_SKIP_MAX; ++q) {
        if (!ink_down_ok(q) || hlit(q, 7, &bad) != cols || hlit(q, 8, &bad) != t ||
            (q > r && (q->flags & GP_F_LAYER))) {
            break;
        }
        const uintptr_t x0 = (uintptr_t)hi(q, g->henv, 3), x1 = x0 + (uintptr_t)(t * cols * 4);
        const uintptr_t o0 = (uintptr_t)hi(q, g->henv, 9), o1 = o0 + (uintptr_t)(t * hlit(q, 6, &bad) * 4);
        int clash = 0;
        for (int k = 0; k < n; ++k) {
            clash |= (x0 < oe[k] && os[k] < x1) || (o0 < oe[k] && os[k] < o1) || (o0 < xe[k] && xs[k] < o1);
        }
        if (clash || bad) {
            break;
        }
        xs[n] = x0, xe[n] = x1, os[n] = o0, oe[n] = o1;
        nb += cdiv(hlit(q, 6, &bad), INK_DN_R);
        ++n;
    }
    if (n < 1 || bad) {
        return 0;
    }
    *blocks = (unsigned)nb;
    *warps = (unsigned)cdiv(cols, 512);
    *t_out = (int)t;
    return n;
}

/* k_ink_attn_g's ranges of the keys for nkv key heads (2 .. INK_AT_NSG): the most that keep a step's blocks
 * within 2 an SM (its launch bounds), so one wave (the P6000's 30 SMs: 7, the step 32.2 -> 31.4 ms at 1000 tokens of
 * context, 32.9 -> 31.7 at 8000; the 3090's 82: INK_AT_NSG as before); RECLANK_GPU_INK_AT_NSG to choose */
static int ink_at_nsg(int nkv)
{
    static int env = -2;
    if (env == -2) {
        const char *v = getenv("RECLANK_GPU_INK_AT_NSG");
        env = v ? atoi(v) : -1;
    }
    int n = env > 0 ? env : (nkv > 0 && gg_caps.sm_count > 0 ? 2 * gg_caps.sm_count / nkv : INK_AT_NSG);
    return n < 2 ? 2 : (n > INK_AT_NSG ? INK_AT_NSG : n);
}

/* RECLANK_GPU_INK_QMOE=0: Inkling's prompt rows of KQ_NVX experts on the float32 products (not k_ink_qmoe_x2) */
static int ink_qmoe_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RECLANK_GPU_INK_QMOE");
        on = !(v && v[0] == '0');
    }
    return on;
}

/* RECLANK_GPU_INK_NVX=0: Inkling's KQ_NVX experts on k_kqh_nvx_q (not k_ink_nvx) */
static int ink_nvx_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RECLANK_GPU_INK_NVX");
        on = !(v && v[0] == '0');
    }
    return on;
}

/* The tokens (1, or a small group's up to ink_tmax()) when GP_KQ_LINEAR r is a step's float32 router (k_kq_linear's:
 * at most 4 x 32 rows) and the record after it the GP_ROUTER_SIG of its logits that k_router_sig takes (k_ink_router,
 * each token as a step's; a group's: Inkling's); else 0. RECLANK_GPU_INK_ROUTER=0: 0. */
static int ink_router_ok(const gg_prog *g, const gp_rec *r)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RECLANK_GPU_INK_ROUTER");
        on = !(v && v[0] == '0');
    }
    int bad = 0;
    const gp_rec *q = r + 1;
    if (!on || g == NULL || q >= g->hcode + g->n_code || q->op != GP_ROUTER_SIG ||
        ((r->flags | q->flags) & (GP_F_SIDE | GP_F_JOIN | GP_F_LAYER_END)) || (q->flags & GP_F_LAYER)) {
        return 0;
    }
    const int64_t rows = hlit(r, 6, &bad), t = hlit(r, 8, &bad);
    /* (more than one token: Inkling's only, gg_moe_rot bit 16) */
    const int ok = hlit(r, 5, &bad) == KQ_F32 && t >= 1 && (t == 1 || ((gg_moe_rot & 16) && t <= ink_tmax())) &&
                   rows <= 128 &&
                   hlit(r, 7, &bad) < 8192 && hlit(r, 7, &bad) % 4 == 0 && hi(q, g->henv, 0) == hi(r, g->henv, 9) &&
                   hlit(q, 1, &bad) == t &&
                   hlit(q, 2, &bad) == rows && hlit(q, 3, &bad) <= 32 && q->tag[9] == GP_T_NONE &&
                   q->tag[10] == GP_T_NONE && !bad;
    return ok ? (int)t : 0;
}

/* The records of k_ink_mixn from r: a step's GP_INK_GATE_MIX.. (one row each; at most INK_AR_MAXQ) then
 * GP_RMS_NORM.. each of a mix's out (at most INK_AR_MAXQ); or a small group's (t rows, up to ink_tmax(): the norms'
 * rows, the mixes of t of their rows). The counts and t in m[3]; returns their sum (0: none). */
static int ink_mixn(const gg_prog *g, const gp_rec *r, int *m)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("RECLANK_GPU_INK_RESN");
        on = !(v && v[0] == '0');
    }
    if (!on || g == NULL || r->op != GP_INK_GATE_MIX) {
        return 0;
    }
    int bad = 0;
    const gp_rec *end = g->hcode + g->n_code, *q = r;
    const int64_t f = GP_F_SIDE | GP_F_JOIN | GP_F_LAYER_END;
    const int64_t M = hlit(r, 5, &bad);
    int na = 0, nn = 0;
    int64_t outs[INK_AR_MAXQ];
    while (q < end && q->op == GP_INK_GATE_MIX && !(q->flags & f) && !(q > r && (q->flags & GP_F_LAYER)) &&
           na < INK_AR_MAXQ && hlit(q, 5, &bad) == M) {
        outs[na++] = hi(q, g->henv, 4);
        ++q;
    }
    /* (t and H: the first norm's rows and columns) */
    const int64_t t = q < end && q->op == GP_RMS_NORM ? hlit(q, 3, &bad) : 0, H = t > 0 ? M / t : 0;
    if (t < 1 || t > ink_tmax() || t * H != M) {
        return 0;
    }
    while (q < end && q->op == GP_RMS_NORM && !(q->flags & (f | GP_F_LAYER)) && nn < INK_AR_MAXQ &&
           hlit(q, 3, &bad) == t && hlit(q, 4, &bad) == H) {
        int hit = 0;
        for (int a = 0; a < na; ++a) {
            hit |= hi(q, g->henv, 0) == outs[a];
        }
        if (!hit) {
            break;
        }
        ++nn;
        ++q;
    }
    if (bad || nn == 0 || H > INK_RN_P * INK_RN_T) {
        return 0;
    }
    m[0] = na, m[1] = nn, m[2] = (int)t, m[3] = (int)H;
    return na + nn;
}

/* Match na pairs of BF12 [H, 64] forget+gain linears + na GP_INK_GATE_MIX + nn GP_RMS_NORM
 * (Inkling's message gate epilogue: 12 records for attn, 4 for ffn). Returns total records matched. */
static int ink_fgn_mixn(const gg_prog *g, const gp_rec *r, int *m)
{
    if (!ink_fgn_mixn_on() || g == NULL || r->op != GP_KQ_LINEAR) {
        return 0;
    }
    int bad = 0;
    const gp_rec *end = g->hcode + g->n_code, *q = r;
    const int64_t fl = GP_F_SIDE | GP_F_JOIN | GP_F_LAYER_END;
    if ((r->flags & fl) || hlit(r, 5, &bad) != KQ_BF12 || hlit(r, 7, &bad) != 64) {
        return 0;
    }
    const int64_t H = hlit(r, 6, &bad), t = hlit(r, 8, &bad);
    if (bad || t < 1 || t > ink_tmax() || t > INK_RN_MAXT || H <= 0 || H % 32 != 0 ||
        (H + 63) / 64 > 128 || (H + 63) / 64 > gg_caps.sm_count * 2) {
        return 0;
    }
    int na = 0;
    int64_t fp[INK_AR_MAXQ], gp[INK_AR_MAXQ];
    while (q + 1 < end && na < INK_AR_MAXQ &&
           q[0].op == GP_KQ_LINEAR && q[1].op == GP_KQ_LINEAR &&
           !(q[0].flags & fl) && !(q[1].flags & fl) &&
           !(q > r && (q[0].flags & GP_F_LAYER)) && !(q[1].flags & GP_F_LAYER) &&
           hlit(q, 5, &bad) == KQ_BF12 && hlit(q + 1, 5, &bad) == KQ_BF12 &&
           hlit(q, 6, &bad) == H && hlit(q + 1, 6, &bad) == H &&
           hlit(q, 7, &bad) == 64 && hlit(q + 1, 7, &bad) == 64 &&
           hlit(q, 8, &bad) == t && hlit(q + 1, 8, &bad) == t &&
           hi(q, g->henv, 3) == hi(q + 1, g->henv, 3)) {
        fp[na] = hi(q, g->henv, 9);
        gp[na] = hi(q + 1, g->henv, 9);
        ++na;
        q += 2;
    }
    if (bad || na == 0) {
        return 0;
    }
    int64_t outs[INK_AR_MAXQ];
    const int64_t M = t * H;
    for (int a = 0; a < na; ++a) {
        if (q >= end || q->op != GP_INK_GATE_MIX || (q->flags & (fl | GP_F_LAYER)) ||
            hlit(q, 5, &bad) != M || hi(q, g->henv, 2) != fp[a] || hi(q, g->henv, 3) != gp[a]) {
            return 0;
        }
        outs[a] = hi(q, g->henv, 4);
        ++q;
    }
    int nn = 0;
    while (q < end && q->op == GP_RMS_NORM && !(q->flags & (fl | GP_F_LAYER)) && nn < INK_AR_MAXQ &&
           hlit(q, 3, &bad) == t && hlit(q, 4, &bad) == H) {
        int hit = 0;
        for (int a = 0; a < na; ++a) {
            hit |= hi(q, g->henv, 0) == outs[a];
        }
        if (!hit) {
            break;
        }
        ++nn;
        ++q;
    }
    if (bad || nn == 0) {
        return 0;
    }
    m[0] = na, m[1] = nn, m[2] = (int)H, m[3] = (int)t;
    return 3 * na + nn;
}

static int ink_chain_apart(const gg_prog *g, const gp_rec *r, int n);

/* 1 when record q is a GP_INK_QR or a GP_INK_CONV of t rows that k_ink_chain takes row by row: ink_chain_ok's
 * checks of a row, a conv to the cache whose state the group's commit makes (operand 17 = 1: a verify's) */
static int ink_chain_rows_ok(const gp_rec *q, int64_t t)
{
    int bad = 0, ok = 0;
    if (q->flags & (GP_F_SIDE | GP_F_JOIN | GP_F_LAYER_END)) {
        return 0;
    }
    if (q->op == GP_INK_QR) {
        ok = hlit(q, 5, &bad) == t && hlit(q, 7, &bad) % 32 == 0 && hlit(q, 7, &bad) <= 128 && hlit(q, 8, &bad) <= 32;
    } else if (q->op == GP_INK_CONV) {
        const int64_t C = hlit(q, 7, &bad), heads = hlit(q, 8, &bad);
        ok = hlit(q, 6, &bad) == t && C <= INK_CONV_MAXC && !(hlit(q, 11, &bad) != 0 && heads > 64) &&
             !(hlit(q, 10, &bad) == 1 && q->tag[1] == GP_T_NONE) && hlit(q, 14, &bad) == 1 &&
             q->tag[17] != GP_T_NONE && hlit(q, 17, &bad) != 0;
    }
    return ok && !bad;
}

/* The records of k_ink_chain from r in a small group (a verify's QR and its convs): ink_chain_rows_ok of the same t
 * rows (2 .. ink_tmax()), apart from one another; a block a record and a row (each row the step's code). Returns
 * their count (below 2: none), *t the rows. */
static int ink_chain_t(const gg_prog *g, const gp_rec *r, int *t)
{
    if (!ink_chain_on() || g == NULL || (r->op != GP_INK_QR && r->op != GP_INK_CONV)) {
        return 0;
    }
    int bad = 0;
    const int64_t rows = r->op == GP_INK_QR ? hlit(r, 5, &bad) : hlit(r, 6, &bad);
    if (bad || rows < 2 || rows > ink_tmax() || !ink_chain_rows_ok(r, rows)) {
        return 0;
    }
    int n = 1;
    for (const gp_rec *q = r + 1; q < g->hcode + g->n_code && n < GG_SKIP_MAX; ++q, ++n) {
        if ((q->flags & GP_F_LAYER) || !ink_chain_rows_ok(q, rows)) {
            break;
        }
    }
    if (n < 2 || !ink_chain_apart(g, r, n)) {
        return 0;
    }
    *t = (int)rows;
    return n;
}

/* 1 when the records r .. r + n - 1 of k_ink_chain are apart (each one's arrays none of the others'): GP_INK_QR
 * and GP_INK_CONV to the cache only (their pointers: x, the state, the out; q and r) */
static int ink_chain_apart(const gg_prog *g, const gp_rec *r, int n)
{
    int64_t p[GG_SKIP_MAX + 1][3];
    for (int k = 0; k < n; ++k) {
        const gp_rec *q = r + k;
        int bad = 0;
        if (q->op == GP_INK_QR) {
            p[k][0] = hi(q, g->henv, 0), p[k][1] = hi(q, g->henv, 1), p[k][2] = -1;
        } else if (q->op == GP_INK_CONV && hlit(q, 14, &bad) == 1 && !bad) {
            p[k][0] = hi(q, g->henv, 0), p[k][1] = hi(q, g->henv, 3), p[k][2] = hi(q, g->henv, 4);
        } else {
            return 0;
        }
    }
    for (int a = 0; a < n; ++a) {
        for (int b = 0; b < n; ++b) {
            for (int i = 0; i < 3 && a != b; ++i) {
                for (int j = 0; j < 3; ++j) {
                    if (p[a][i] != -1 && p[a][i] == p[b][j]) {
                        return 0;
                    }
                }
            }
        }
    }
    return 1;
}

static int gg_launch(const gg_prog *g, const gp_rec *r, const gp_rec *dr, const int64_t *denv)
{
    if ((r->flags & GP_F_JOIN) && gg_br_close() != 0) {
        return -1;
    }
    if (!(r->flags & GP_F_SIDE) || g == NULL || g->kqx2 == NULL || !gg_branch_on()) {
        if (!gg_br_open) {
            return gg_launch_rec(g, r, dr, denv);
        }
        /* a record of the stream beside the branch: its products (k_kq_ft) in a grid of at most
         * RECLANK_GPU_BRANCH_BLOCKS blocks an SM (4: a third of an SM of the 3090), each block taking its
         * rows in turn, so the branch's kernels find room on every SM (with the full grid, the blocks of
         * attn_gate held every SM and each kernel of the branch waited for one to end) */
        static int per_sm = -1;
        if (per_sm < 0) {
            const char *v = getenv("RECLANK_GPU_BRANCH_BLOCKS");
            per_sm = v ? atoi(v) : 4;
        }
        kq_ft_grid_cap = per_sm > 0 ? (unsigned)(per_sm * (gg_caps.sm_count > 0 ? gg_caps.sm_count : 1)) : 0;
        const int rc = gg_launch_rec(g, r, dr, denv);
        kq_ft_grid_cap = 0;
        return rc;
    }
    if (gg_br_s == NULL || gg_br_ep != gg_epoch) {
        int lo = 0, hi_ = 0;
        CK(cudaDeviceGetStreamPriorityRange(&lo, &hi_));
        CK(cudaStreamCreateWithPriority(&gg_br_s, cudaStreamNonBlocking, hi_));
        CK(cudaEventCreateWithFlags(&gg_br_fork, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&gg_br_join, cudaEventDisableTiming));
        gg_br_ep = gg_epoch;
    }
    if (!gg_br_open) {
        CK(cudaEventRecord(gg_br_fork, gg_stream));
        CK(cudaStreamWaitEvent(gg_br_s, gg_br_fork, 0));
        gg_br_open = 1;
    }
    gg_prog gs = *g;
    gs.kqx = g->kqx2;
    if (g->xh2 != NULL) {
        gs.xh = g->xh2;
    }
    gg_qx_src = NULL;
    const cudaStream_t ts = gg_tstream;
    const int te = gg_tstream_ep;
    gg_tstream = gg_br_s;
    gg_tstream_ep = gg_epoch;
    const int rc = gg_launch_rec(&gs, r, dr, denv);
    gg_tstream = ts;
    gg_tstream_ep = te;
    return rc;
}

static int gg_launch_rec(const gg_prog *g, const gp_rec *r, const gp_rec *dr, const int64_t *denv)
{
    int bad = 0;
    cudaStream_t s = gg_stream;
    const int T = 256;
    const int W = 32 * ROWS_PER_BLOCK;
    if (r->op == GP_KQ_QUANT) {
        return 0;       /* nothing on the GPU; the int8 x of qx_fuse stays */
    }
    const float *qx_src = gg_qx_src;
    size_t qx_n = gg_qx_n;
    gg_qx_src = NULL;
    if (gg_skip != NULL && r <= gg_skip && r > gg_skip - (GG_SKIP_MAX + 1)) {
        /* (the records up to gg_skip, which a kernel before ran) */
        if (r == gg_skip) {
            gg_skip = NULL;
        }
        return 0;
    }
    gg_skip = NULL;
    {
        int m[7];
        if (int nr = ink_resn(g, r, m)) {
            /* a step's (or a small group's) conv, add, copies, attention residual and norms in one pass across NP
             * blocks (16x160 on Pascal, 32x96 on Volta+); all t rows share one barrier of NP blocks */
            const int p16 = !gg_caps.tc && m[6] <= INK_RN_PP * INK_RN_TP;
            if (p16) {
                if (m[5]) {
                    k_ink_resn<INK_RN_PP, INK_RN_TP, 1><<<INK_RN_PP, INK_RN_TP, 0, s>>>(
                        dr, denv, m[0], m[1], m[2], m[3]);
                } else {
                    k_ink_resn<INK_RN_PP, INK_RN_TP, INK_AR_MAXQ><<<INK_RN_PP, INK_RN_TP, 0, s>>>(
                        dr, denv, m[0], m[1], m[2], m[3]);
                }
            } else if (m[5]) {
                k_ink_resn<INK_RN_P, INK_RN_T, 1><<<INK_RN_P, INK_RN_T, 0, s>>>(
                    dr, denv, m[0], m[1], m[2], m[3]);
            } else {
                k_ink_resn<INK_RN_P, INK_RN_T, INK_AR_MAXQ><<<INK_RN_P, INK_RN_T, 0, s>>>(
                    dr, denv, m[0], m[1], m[2], m[3]);
            }
            /* (an attention residual alone is one record: no skip. r itself as gg_skip outlived the program when r
             * was its last, and the next program made at those addresses lost its first record: a program of one
             * GP_INK_ATTN_RES run again and again, each new, gave its output every second time) */
            gg_skip = nr > 1 ? r + nr - 1 : NULL;
            return 0;
        }
        unsigned db = 0, dw = 0;
        int dt = 1;
        if (int nd = ink_down_batch(g, r, &db, &dw, &dt)) {
            /* a step's or verify group's message-gate downs (few long BF12 rows) in one launch */
            ink_down_nt_launch(dr, denv, nd, dt, db, dw, s);
            gg_skip = nd > 1 ? r + nd - 1 : NULL;
            return 0;
        }
        if (int nf = ink_fgn_mixn(g, r, m)) {
            ink_fgn_mixn_launch(dr, denv, m[0], m[1], m[2], m[3], s);
            gg_skip = r + nf - 1;
            return 0;
        }
        if (int rt = r->op == GP_KQ_LINEAR ? ink_router_ok(g, r) : 0) {
            k_ink_router<<<dim3((unsigned)cdiv(hlit(r, 6, &bad), KQ_RPB), (unsigned)rt), 32 * KQ_RPB, 0, s>>>(
                dr, denv, dr + 1);
            gg_skip = r + 1;
            return 0;
        }
        if (int nr = ink_mixn(g, r, m)) {
            /* a step's (or a small group's) gate mixes and their norms in one pass across NP blocks (k_ink_mixn) */
            if (!gg_caps.tc && m[3] <= INK_RN_PP * INK_RN_TP) {
                k_ink_mixn<INK_RN_PP, INK_RN_TP><<<INK_RN_PP, INK_RN_TP, 0, s>>>(dr, denv, m[0], m[1]);
            } else {
                k_ink_mixn<INK_RN_P, INK_RN_T><<<INK_RN_P, INK_RN_T, 0, s>>>(dr, denv, m[0], m[1]);
            }
            gg_skip = r + nr - 1;
            return 0;
        }
        int ct = 0;
        if (int nc = ink_chain_t(g, r, &ct)) {
            /* a small group's QR and convs apart from one another: a block a record and a row (k_ink_chain) */
            k_ink_chain<<<dim3((unsigned)nc, (unsigned)ct), INK_AR_T, 0, s>>>(dr, denv, nc);
            gg_skip = r + nc - 1;
            return 0;
        }
    }
    if (int nc = ink_chain(g, r)) {
        /* a step's row records of Inkling in one block (k_ink_chain), or records apart from one another a
         * block each */
        const unsigned gb = ink_chain_apart(g, r, nc) ? (unsigned)nc : 1u;
        k_ink_chain<<<gb, INK_AR_T, 0, s>>>(dr, denv, nc);
        gg_skip = r + nc - 1;
        return 0;
    }
    switch (r->op) {
    /* ---- the media encoders: the operands of bf16_linear.c gp_step ---- */
    case GP_ENC_LINEAR: {
        int n = (int)hlit(r, 5, &bad), m = (int)hlit(r, 6, &bad), k = (int)hlit(r, 7, &bad);
        if (hlit(r, 2, &bad) == 5 && k % 32 == 0 && n >= 128 && hi(r, g->henv, 0) % 16 == 0) {
            /* F20 rows on the tensor cores (wbf 5): x and W in bfloat16, float32 sums (k_enc_gemm_f20tc) */
            k_enc_gemm_f20tc<<<dim3((unsigned)cdiv(m, 128), (unsigned)cdiv(n, 128)), 256, 0, s>>>(
                (const float *)(intptr_t)hi(r, g->henv, 0), (const uint8_t *)(intptr_t)hi(r, g->henv, 1),
                (const float *)(intptr_t)hi(r, g->henv, 3), (float *)(intptr_t)hi(r, g->henv, 4), n, m, k,
                hlitf(r, 8, &bad), hlitf(r, 9, &bad), hlitf(r, 10, &bad), hlitf(r, 11, &bad));
            break;
        }
        if (hlit(r, 2, &bad) == 8) {
            /* W16I rows (int16 with scales: encoders.runtime.to_w16 "i16") on the tensor cores: k a multiple of 64 */
            if (k % 64 != 0 || hi(r, g->henv, 0) % 16 != 0) {
                bad = 1;
                break;
            }
            enc_linear_w16i((const float *)(intptr_t)hi(r, g->henv, 0), (const uint8_t *)(intptr_t)hi(r, g->henv, 1),
                            (const float *)(intptr_t)hi(r, g->henv, 3), (float *)(intptr_t)hi(r, g->henv, 4), n, m, k,
                            hlitf(r, 8, &bad), hlitf(r, 9, &bad), hlitf(r, 10, &bad), hlitf(r, 11, &bad), s);
            break;
        }
        if (hlit(r, 2, &bad) == 7) {
            /* W16H rows (float16 W ws, ws a power of two of each row: encoders.runtime.to_w16) on the tensor cores:
             * the program gives them with k a multiple of 32 and x's rows 16-byte aligned */
            if (k % 32 != 0 || hi(r, g->henv, 0) % 16 != 0) {
                bad = 1;
                break;
            }
            enc_linear_w16h((const float *)(intptr_t)hi(r, g->henv, 0), (const uint16_t *)(intptr_t)hi(r, g->henv, 1),
                            (const float *)(intptr_t)hi(r, g->henv, 3), (float *)(intptr_t)hi(r, g->henv, 4), n, m, k,
                            hlitf(r, 8, &bad), hlitf(r, 9, &bad), hlitf(r, 10, &bad), hlitf(r, 11, &bad), s);
            break;
        }
        /* (wbf 5 that the tensor cores do not take: F20 rows, wbf 3, below) */
        const int wbf = hlit(r, 2, &bad) == 5 ? 3 : (int)hlit(r, 2, &bad);
        if (hlit(r, 2, &bad) == 2 && enc_tc_on() && gg_tc && g->tc && k % 8 == 0 && n > MT_MAX &&
            2 * (size_t)n * k + 2 * (size_t)n * ((k + 31) / 32) <= g->xh_n) {
            /* float16 W (wbf 2): each block of 32 columns of x scaled, as two float16 planes (gg_gemm_f16) */
            gg_gemm_f16((const float *)(intptr_t)hi(r, g->henv, 0), (const uint16_t *)(intptr_t)hi(r, g->henv, 1),
                        (const float *)(intptr_t)hi(r, g->henv, 3), (float *)(intptr_t)hi(r, g->henv, 4), n, m, k,
                        (uint16_t *)g->xh, hlitf(r, 8, &bad), hlitf(r, 9, &bad), hlitf(r, 10, &bad),
                        hlitf(r, 11, &bad), s);
            break;
        }
        if (enc_tc_on() && gg_tc && g->tc && hlit(r, 2, &bad) == 1 && k % 8 == 0 && n > MT_MAX &&
            (size_t)n * k <= g->xh_n) {
            /* bfloat16 W on the tensor cores: x to float16 (with the input
             * clamps), then k_enc_gemm_tc (the bias and the output clamps) */
            size_t nk = (size_t)n * k;
            k_enc_to_half<<<(unsigned)cdiv((int64_t)nk, T), T, 0, s>>>(
                (const float *)(intptr_t)hi(r, g->henv, 0), g->xh, nk, hlitf(r, 8, &bad),
                hlitf(r, 9, &bad));
            k_enc_gemm_tc<<<dim3((unsigned)cdiv(n, T2M), (unsigned)cdiv(m, T2N)), 256, 0, s>>>(
                g->xh, (const uint16_t *)(intptr_t)hi(r, g->henv, 1),
                (const float *)(intptr_t)hi(r, g->henv, 3), (float *)(intptr_t)hi(r, g->henv, 4),
                n, m, k, hlitf(r, 10, &bad), hlitf(r, 11, &bad));
            break;
        }
        if (hlit(r, 2, &bad) == 2 && n <= MT_MAX && k % 8 == 0 && hi(r, g->henv, 0) % 16 == 0 &&
            hi(r, g->henv, 1) % 16 == 0) {
            /* float16 W, few rows (a decoder's step): k_enc_gemv_f16 on 8, 4, 2 or 1 rows at a time */
            const float *x = (const float *)(intptr_t)hi(r, g->henv, 0);
            const __half *w = (const __half *)(intptr_t)hi(r, g->henv, 1);
            const float *b = (const float *)(intptr_t)hi(r, g->henv, 3);
            float *y = (float *)(intptr_t)hi(r, g->henv, 4);
            float i0 = hlitf(r, 8, &bad), i1 = hlitf(r, 9, &bad), o0 = hlitf(r, 10, &bad), o1 = hlitf(r, 11, &bad);
            unsigned nb = (unsigned)cdiv(m, 8);
            for (int r0 = 0; r0 < n;) {
                int rest = n - r0, nr = rest >= 8 ? 8 : rest >= 4 ? 4 : rest >= 2 ? 2 : 1;
                const float *xr = x + (size_t)r0 * k;
                float *yr = y + (size_t)r0 * m;
                if (nr == 8) {
                    k_enc_gemv_f16<8><<<nb, 256, 0, s>>>(xr, w, b, yr, m, k, i0, i1, o0, o1);
                } else if (nr == 4) {
                    k_enc_gemv_f16<4><<<nb, 256, 0, s>>>(xr, w, b, yr, m, k, i0, i1, o0, o1);
                } else if (nr == 2) {
                    k_enc_gemv_f16<2><<<nb, 256, 0, s>>>(xr, w, b, yr, m, k, i0, i1, o0, o1);
                } else {
                    k_enc_gemv_f16<1><<<nb, 256, 0, s>>>(xr, w, b, yr, m, k, i0, i1, o0, o1);
                }
                r0 += nr;
            }
            break;
        }
        if ((wbf == 0 || (wbf == 3 && k % 32 == 0)) && enc_sgemm_on() &&
            hi(r, g->henv, 0) % 16 == 0 && hi(r, g->henv, 1) % 16 == 0) {
            /* float32 W, or F20 rows (wbf 3): k_enc_sgemm (the same bits) */
            enc_sgemm((const float *)(intptr_t)hi(r, g->henv, 0), (const void *)(intptr_t)hi(r, g->henv, 1),
                      wbf == 3, (const float *)(intptr_t)hi(r, g->henv, 3),
                      (float *)(intptr_t)hi(r, g->henv, 4), n, m, k, hlitf(r, 8, &bad), hlitf(r, 9, &bad),
                      hlitf(r, 10, &bad), hlitf(r, 11, &bad), enc_sms(), s);
            break;
        }
        dim3 grid((unsigned)cdiv(m, 64), (unsigned)cdiv(n, 64));
        k_enc_gemm<<<grid, 256, 0, s>>>(
            (const float *)(intptr_t)hi(r, g->henv, 0), (const void *)(intptr_t)hi(r, g->henv, 1),
            wbf, (const float *)(intptr_t)hi(r, g->henv, 3),
            (float *)(intptr_t)hi(r, g->henv, 4), n, m, k, hlitf(r, 8, &bad), hlitf(r, 9, &bad),
            hlitf(r, 10, &bad), hlitf(r, 11, &bad));
        break;
    }
    case GP_ENC_RMS: {
        int rows = (int)hlit(r, 3, &bad);
        k_enc_rms<<<(unsigned)cdiv(rows, 8), 256, 0, s>>>(
            (const float *)(intptr_t)hi(r, g->henv, 0), (const float *)(intptr_t)hi(r, g->henv, 1),
            (float *)(intptr_t)hi(r, g->henv, 2), rows, (int)hlit(r, 4, &bad), hlitf(r, 5, &bad));
        break;
    }
    case GP_ENC_LNORM: {
        int rows = (int)hlit(r, 4, &bad);
        if (hlit(r, 7, &bad) == 1 && hlit(r, 5, &bad) <= 256 * ELN_V) {
            /* x, w, b, y, rows, cols, eps, a block a row (a decoder's step) */
            k_enc_lnorm_row<<<(unsigned)rows, 256, 0, s>>>(
                (const float *)(intptr_t)hi(r, g->henv, 0), (const float *)(intptr_t)hi(r, g->henv, 1),
                (const float *)(intptr_t)hi(r, g->henv, 2), (float *)(intptr_t)hi(r, g->henv, 3),
                (int)hlit(r, 5, &bad), hlitf(r, 6, &bad));
            break;
        }
        k_enc_lnorm<<<(unsigned)cdiv(rows, 8), 256, 0, s>>>(
            (const float *)(intptr_t)hi(r, g->henv, 0), (const float *)(intptr_t)hi(r, g->henv, 1),
            (const float *)(intptr_t)hi(r, g->henv, 2), (float *)(intptr_t)hi(r, g->henv, 3), rows,
            (int)hlit(r, 5, &bad), hlitf(r, 6, &bad));
        break;
    }
    case GP_ENC_GELU: {
        int64_t n = hlit(r, 2, &bad);
        k_enc_gelu<<<(unsigned)cdiv(n, T), T, 0, s>>>(
            (const float *)(intptr_t)hi(r, g->henv, 0), (float *)(intptr_t)hi(r, g->henv, 1), n,
            (int)hlit(r, 3, &bad));
        break;
    }
    case GP_ENC_GELU_MUL: {
        int64_t n = hlit(r, 3, &bad);
        k_enc_gelu_mul<<<(unsigned)cdiv(n, T), T, 0, s>>>(
            (const float *)(intptr_t)hi(r, g->henv, 0), (const float *)(intptr_t)hi(r, g->henv, 1),
            (float *)(intptr_t)hi(r, g->henv, 2), n, (int)hlit(r, 4, &bad));
        break;
    }
    case GP_ENC_SILU_MUL: {
        int64_t n = hlit(r, 3, &bad);
        k_enc_silu_mul<<<(unsigned)cdiv(n, T), T, 0, s>>>(
            (const float *)(intptr_t)hi(r, g->henv, 0), (const float *)(intptr_t)hi(r, g->henv, 1),
            (float *)(intptr_t)hi(r, g->henv, 2), n);
        break;
    }
    case GP_ENC_ADD: {
        int64_t n = hlit(r, 2, &bad);
        k_enc_add<<<(unsigned)cdiv(n, T), T, 0, s>>>(
            (float *)(intptr_t)hi(r, g->henv, 0), (const float *)(intptr_t)hi(r, g->henv, 1), n,
            hlitf(r, 3, &bad));
        break;
    }
    case GP_ENC_CLAMP: {
        int64_t n = hlit(r, 2, &bad);
        k_enc_clamp<<<(unsigned)cdiv(n, T), T, 0, s>>>(
            (const float *)(intptr_t)hi(r, g->henv, 0), (float *)(intptr_t)hi(r, g->henv, 1), n,
            hlitf(r, 3, &bad), hlitf(r, 4, &bad));
        break;
    }
    case GP_ENC_BIAS_CLAMP: {
        int rows = (int)hlit(r, 2, &bad), cols = (int)hlit(r, 3, &bad);
        k_enc_bias_clamp<<<(unsigned)cdiv((int64_t)rows * cols, T), T, 0, s>>>(
            (float *)(intptr_t)hi(r, g->henv, 0), (const float *)(intptr_t)hi(r, g->henv, 1),
            rows, cols, hlitf(r, 4, &bad), hlitf(r, 5, &bad));
        break;
    }
    case GP_ENC_SILU: {
        int64_t n = hlit(r, 2, &bad);
        k_enc_silu<<<(unsigned)cdiv(n, T), T, 0, s>>>(
            (const float *)(intptr_t)hi(r, g->henv, 0), (float *)(intptr_t)hi(r, g->henv, 1), n);
        break;
    }
    case GP_ENC_MUL_VEC: {
        int rows = (int)hlit(r, 3, &bad), cols = (int)hlit(r, 4, &bad);
        k_enc_mul_vec<<<(unsigned)cdiv((int64_t)rows * cols, T), T, 0, s>>>(
            (const float *)(intptr_t)hi(r, g->henv, 0), (const float *)(intptr_t)hi(r, g->henv, 1),
            (float *)(intptr_t)hi(r, g->henv, 2), rows, cols);
        break;
    }
    case GP_ENC_GLU: {
        int rows = (int)hlit(r, 2, &bad), cols = (int)hlit(r, 3, &bad);
        k_enc_glu<<<(unsigned)cdiv((int64_t)rows * cols, T), T, 0, s>>>(
            (const float *)(intptr_t)hi(r, g->henv, 0), (float *)(intptr_t)hi(r, g->henv, 1),
            rows, cols);
        break;
    }
    case GP_ENC_DWCONV: {
        int t = (int)hlit(r, 3, &bad), c = (int)hlit(r, 4, &bad);
        k_enc_dwconv<<<(unsigned)cdiv((int64_t)t * c, T), T, 0, s>>>(
            (const float *)(intptr_t)hi(r, g->henv, 0), (const float *)(intptr_t)hi(r, g->henv, 1),
            (float *)(intptr_t)hi(r, g->henv, 2), t, c, (int)hlit(r, 5, &bad));
        break;
    }
    case GP_ENC_LOCAL_ATTN: {
        int t = (int)hlit(r, 6, &bad), heads = (int)hlit(r, 7, &bad);
        int span = (int)hlit(r, 9, &bad);
        if (span > 32) {
            bad = 1;
            break;
        }
        /* a warp for each (query, head): lane j < span takes key j */
        k_enc_local_attn<<<(unsigned)cdiv((int64_t)t * heads, 4), 128, 0, s>>>(
            (const float *)(intptr_t)hi(r, g->henv, 0), (const float *)(intptr_t)hi(r, g->henv, 1),
            (const float *)(intptr_t)hi(r, g->henv, 2), (const float *)(intptr_t)hi(r, g->henv, 3),
            (const int *)(intptr_t)hi(r, g->henv, 4), (float *)(intptr_t)hi(r, g->henv, 5),
            t, heads, (int)hlit(r, 8, &bad), span, hlitf(r, 10, &bad));
        break;
    }
    case GP_ENC_ROPE2D: {
        int n = (int)hlit(r, 3, &bad), heads = (int)hlit(r, 4, &bad), hd = (int)hlit(r, 5, &bad);
        int64_t total = (int64_t)n * heads * 2 * (hd / 4);
        k_enc_rope2d<<<(unsigned)cdiv(total, T), T, 0, s>>>(
            (float *)(intptr_t)hi(r, g->henv, 0), (const int *)(intptr_t)hi(r, g->henv, 1),
            (const float *)(intptr_t)hi(r, g->henv, 2), n, heads, hd);
        break;
    }
    case GP_ENC_ATTN_BIAS: {
        /* q, k, v, o, bias, wtype, n, heads, hd, g, scale: a block of g threads for each
         * (window, head), K and V of the window in shared memory */
        int n = (int)hlit(r, 6, &bad), heads = (int)hlit(r, 7, &bad);
        int hd = (int)hlit(r, 8, &bad), gw = (int)hlit(r, 9, &bad);
        size_t smem = (size_t)2 * gw * hd * sizeof(float);
        if (gw <= 0 || gw > 64 || hd > 128 || n % gw != 0 || smem > 48 * 1024) {
            bad = 1;
            break;
        }
        k_enc_attn_bias<<<dim3((unsigned)(n / gw), (unsigned)heads), 64, smem, s>>>(
            (const float *)(intptr_t)hi(r, g->henv, 0), (const float *)(intptr_t)hi(r, g->henv, 1),
            (const float *)(intptr_t)hi(r, g->henv, 2), (float *)(intptr_t)hi(r, g->henv, 3),
            (const float *)(intptr_t)hi(r, g->henv, 4), (const int *)(intptr_t)hi(r, g->henv, 5),
            heads, hd, gw, hlitf(r, 10, &bad));
        break;
    }
    case GP_ENC_GATHER: {
        /* x, idx, y, n, blocks, cols: one block of 128 threads for each block of a row */
        int64_t nb = hlit(r, 3, &bad) * hlit(r, 4, &bad);
        k_enc_gather<<<(unsigned)nb, 128, 0, s>>>(
            (const float *)(intptr_t)hi(r, g->henv, 0), (const int *)(intptr_t)hi(r, g->henv, 1),
            (float *)(intptr_t)hi(r, g->henv, 2), nb, (int)hlit(r, 5, &bad));
        break;
    }
    case GP_ENC_GNORM: {
        /* x, w, b, y, rows, cols, groups, eps, silu: the parts and the stats in xh */
        int64_t rows = hlit(r, 4, &bad);
        int cols = (int)hlit(r, 5, &bad), groups = (int)hlit(r, 6, &bad), cg = cols / groups;
        int nch = (int)cdiv(rows, EGN_R);
        size_t need = (size_t)groups * nch * 8 + (size_t)groups * 4;     /* uint16 places */
        if (rows <= 0 || groups <= 0 || cols % groups != 0 || need > g->xh_n) {
            bad = 1;
            break;
        }
        double *part = (double *)g->xh;
        float *stats = (float *)(part + (size_t)groups * nch * 2);
        const float *x = (const float *)(intptr_t)hi(r, g->henv, 0);
        k_enc_gnorm_part<<<dim3((unsigned)groups, (unsigned)nch), EGN_R, 0, s>>>(x, rows, cols, cg, part);
        k_enc_gnorm_stats<<<(unsigned)groups, 256, 0, s>>>(part, nch, (double)rows * cg, hlitf(r, 7, &bad), stats);
        int64_t n = rows * cols;
        k_enc_gnorm_apply<<<(unsigned)cdiv(n, T), T, 0, s>>>(
            x, (const float *)(intptr_t)hi(r, g->henv, 1), (const float *)(intptr_t)hi(r, g->henv, 2),
            (float *)(intptr_t)hi(r, g->henv, 3), n, cols, cg, stats, (int)hlit(r, 8, &bad));
        break;
    }
    case GP_ENC_ROPE_TAB: {
        /* x, cos, sin, n, heads, hd: a thread a pair */
        int64_t np_ = hlit(r, 3, &bad) * hlit(r, 4, &bad) * (hlit(r, 5, &bad) / 2);
        if (np_ > 0) {
            k_enc_rope_tab<<<(unsigned)cdiv(np_, T), T, 0, s>>>(
                (float *)(intptr_t)hi(r, g->henv, 0), (const float *)(intptr_t)hi(r, g->henv, 1),
                (const float *)(intptr_t)hi(r, g->henv, 2), hlit(r, 3, &bad), (int)hlit(r, 4, &bad),
                (int)hlit(r, 5, &bad), (int)hlit(r, 6, &bad));
        }
        break;
    }
    case GP_ENC_SNAKE: {
        /* x, alpha, beta, y, rows, cols */
        int64_t n = hlit(r, 4, &bad) * hlit(r, 5, &bad);
        if (n > 0) {
            k_enc_snake<<<(unsigned)cdiv(n, T), T, 0, s>>>(
                (const float *)(intptr_t)hi(r, g->henv, 0), (const float *)(intptr_t)hi(r, g->henv, 1),
                (const float *)(intptr_t)hi(r, g->henv, 2), (float *)(intptr_t)hi(r, g->henv, 3), n,
                (int)hlit(r, 5, &bad));
        }
        break;
    }
    case GP_ENC_RESIZE: {
        /* x, y, n, h, w, H, W, C, mode [, xs, xo, ys, yo]: a thread a value */
        int64_t n = hlit(r, 2, &bad), h = hlit(r, 3, &bad), w = hlit(r, 4, &bad), H = hlit(r, 5, &bad);
        int64_t W = hlit(r, 6, &bad), C = hlit(r, 7, &bad);
        int mode = (int)hlit(r, 8, &bad);
        int strided = r->tag[9] != GP_T_NONE;
        int64_t xs = strided ? hlit(r, 9, &bad) : C, xo = strided ? hlit(r, 10, &bad) : 0;
        int64_t ys = strided ? hlit(r, 11, &bad) : C, yo = strided ? hlit(r, 12, &bad) : 0;
        int64_t tot = n * H * W * C;
        if (tot > 0 && h > 0 && w > 0) {
            k_enc_resize<<<(unsigned)cdiv(tot, T), T, 0, s>>>((const float *)(intptr_t)hi(r, g->henv, 0),
                                                              (float *)(intptr_t)hi(r, g->henv, 1), n, h, w, H, W,
                                                              C, mode, xs, xo, ys, yo);
        }
        break;
    }
    case GP_ENC_CONV_MM: {
        /* src, idx, w, b, res, slope, y, n, m, taps, cin, scat, blk, wbf (1: W bfloat16 on the tensor cores; 2: and
         * src's rows bfloat16; 3: W16H rows (float16); 4: and src's rows float16; 5: W16I rows; 6: and src's rows I16): the bits of ENC_GATHER + ENC_LINEAR
         * (+ ENC_ADD, ENC_PRELU; + the ENC_GATHER of its output rows: scat) without the im2col buffer */
        int n = (int)hlit(r, 7, &bad), m = (int)hlit(r, 8, &bad), taps = (int)hlit(r, 9, &bad);
        int cin = (int)hlit(r, 10, &bad), blk = (int)hlit(r, 12, &bad), wbf = (int)hlit(r, 13, &bad);
        if (n > 0 && m > 0) {
            enc_conv_mm((const float *)(intptr_t)hi(r, g->henv, 0), (const int *)(intptr_t)hi(r, g->henv, 1),
                        (const float *)(intptr_t)hi(r, g->henv, 2), (const float *)(intptr_t)hi(r, g->henv, 3),
                        (const float *)(intptr_t)hi(r, g->henv, 4), (const float *)(intptr_t)hi(r, g->henv, 5),
                        (float *)(intptr_t)hi(r, g->henv, 6), n, m, taps, cin,
                        (const int *)(intptr_t)hi(r, g->henv, 11), blk > 0 ? blk : 1, enc_sms(), s, wbf);
        }
        break;
    }
    case GP_ENC_CONV3: {
        /* x, groups, w, b, res, slope, y, H, W, cin, m, up, ng, rs: a 3 x 3 conv by direct tiles */
        int H = (int)hlit(r, 7, &bad), W = (int)hlit(r, 8, &bad), cin = (int)hlit(r, 9, &bad);
        int m = (int)hlit(r, 10, &bad), up = (int)hlit(r, 11, &bad), ng = (int)hlit(r, 12, &bad);
        if (H > 0 && W > 0) {
            enc_conv3((const float *)(intptr_t)hi(r, g->henv, 0), (const int *)(intptr_t)hi(r, g->henv, 1),
                      (const float *)(intptr_t)hi(r, g->henv, 2), (const float *)(intptr_t)hi(r, g->henv, 3),
                      (const float *)(intptr_t)hi(r, g->henv, 4), (const float *)(intptr_t)hi(r, g->henv, 5),
                      (float *)(intptr_t)hi(r, g->henv, 6), H, W, cin, m, up, ng, hlitf(r, 13, &bad), s);
        }
        break;
    }
    case GP_DG_KV_PUT: {
        /* k, v, K, V, row (device int), t, kcols, vcols */
        int t = (int)hlit(r, 5, &bad), kc = (int)hlit(r, 6, &bad), vc = (int)hlit(r, 7, &bad);
        if (t > 0) {
            k_dg_kv_put<<<(unsigned)t, 256, 0, s>>>(
                (const float *)(intptr_t)hi(r, g->henv, 0), (const float *)(intptr_t)hi(r, g->henv, 1),
                (float *)(intptr_t)hi(r, g->henv, 2), (float *)(intptr_t)hi(r, g->henv, 3),
                (const int *)(intptr_t)hi(r, g->henv, 4), t, kc, vc);
        }
        break;
    }
    case GP_DG_ATTN: {
        /* q, K, V, out, lo, hi, t, heads, kvh, hd, part (or null: the scratch of the tiled kernel,
         * dg_attn_part_floats) */
        int t = (int)hlit(r, 6, &bad), heads = (int)hlit(r, 7, &bad);
        int kvh = (int)hlit(r, 8, &bad), hd = (int)hlit(r, 9, &bad);
        float *part = r->tag[10] != GP_T_NONE ? (float *)(intptr_t)hi(r, g->henv, 10) : NULL;
        if (hd != 128 && hd != 256 && hd != 512) {
            bad = 1;
        } else if (t > 0 && part != NULL && dg_attn_tile_on()) {
            dg_attn_tiled((const float *)(intptr_t)hi(r, g->henv, 0), (const float *)(intptr_t)hi(r, g->henv, 1),
                          (const float *)(intptr_t)hi(r, g->henv, 2), (float *)(intptr_t)hi(r, g->henv, 3), part,
                          (const int *)(intptr_t)hi(r, g->henv, 4), (const int *)(intptr_t)hi(r, g->henv, 5),
                          t, heads, kvh, hd, s);
        } else if (t > 0) {
            dg_attn((const float *)(intptr_t)hi(r, g->henv, 0), (const float *)(intptr_t)hi(r, g->henv, 1),
                    (const float *)(intptr_t)hi(r, g->henv, 2), (float *)(intptr_t)hi(r, g->henv, 3),
                    (const int *)(intptr_t)hi(r, g->henv, 4), (const int *)(intptr_t)hi(r, g->henv, 5),
                    t, heads, kvh, hd, s);
        }
        break;
    }
    case GP_DG_MOE: {
        /* h, idx, val, gu, dn, out, start, ptok, ppos, act, de, t, k, E, hidden, inner, map, cidx
         * (E: the slots of the experts the GPU holds; map, or null: each expert's slot, -1 for the
         * CPU's; cidx, or null: the CPU's ids, -1 for the GPU's pairs) */
        int t = (int)hlit(r, 11, &bad), k = (int)hlit(r, 12, &bad), E = (int)hlit(r, 13, &bad);
        int hidden = (int)hlit(r, 14, &bad), inner = (int)hlit(r, 15, &bad);
        if (hidden % 128 != 0 || inner % 64 != 0 || E > DGM_MAXS) {
            bad = 1;
        } else if (t > 0) {
            dg_moe((const float *)(intptr_t)hi(r, g->henv, 0), (const int *)(intptr_t)hi(r, g->henv, 1),
                   (const float *)(intptr_t)hi(r, g->henv, 2), (const uint8_t *)(intptr_t)hi(r, g->henv, 3),
                   (const uint8_t *)(intptr_t)hi(r, g->henv, 4), (float *)(intptr_t)hi(r, g->henv, 5),
                   (int *)(intptr_t)hi(r, g->henv, 6), (int *)(intptr_t)hi(r, g->henv, 7),
                   (int *)(intptr_t)hi(r, g->henv, 8), (float *)(intptr_t)hi(r, g->henv, 9),
                   (float *)(intptr_t)hi(r, g->henv, 10), t, k, E, hidden, inner,
                   (const int *)(intptr_t)hi(r, g->henv, 16), (int *)(intptr_t)hi(r, g->henv, 17), s);
        }
        break;
    }
    case GP_DG_SPLIT: {
        /* idx, map, cidx, P */
        int P = (int)hlit(r, 3, &bad);
        if (P > 0) {
            k_dg_split<<<(unsigned)((P + 255) / 256), 256, 0, s>>>((const int *)(intptr_t)hi(r, g->henv, 0),
                                                                    (const int *)(intptr_t)hi(r, g->henv, 1),
                                                                    (int *)(intptr_t)hi(r, g->henv, 2), P);
        }
        break;
    }
    case GP_SG_MEAN: {
        /* p, E, out, part, t, vocab, ed */
        if (sg_mean((const float *)(intptr_t)hi(r, g->henv, 0), (const float *)(intptr_t)hi(r, g->henv, 1),
                    (float *)(intptr_t)hi(r, g->henv, 2), (float *)(intptr_t)hi(r, g->henv, 3),
                    (int)hlit(r, 4, &bad), (int)hlit(r, 5, &bad), (int)hlit(r, 6, &bad), s) != 0) {
            bad = 1;
        }
        break;
    }
    case GP_DG_SAMPLE: {
        /* z, probs, temp, ban, eos, u, ent, am, draw, t, vocab, neos, pmax (or null: the argmax's
         * probability of each row), praw (or null: the argmax's probability under the raw logits) */
        int t = (int)hlit(r, 9, &bad), vocab = (int)hlit(r, 10, &bad), neos = (int)hlit(r, 11, &bad);
        if (t > 0) {
            dg_sample((float *)(intptr_t)hi(r, g->henv, 0), (float *)(intptr_t)hi(r, g->henv, 1), t, vocab,
                      (const float *)(intptr_t)hi(r, g->henv, 2), (const int *)(intptr_t)hi(r, g->henv, 3),
                      (const int *)(intptr_t)hi(r, g->henv, 4), neos, (const float *)(intptr_t)hi(r, g->henv, 5),
                      (float *)(intptr_t)hi(r, g->henv, 6), (int *)(intptr_t)hi(r, g->henv, 7),
                      (int *)(intptr_t)hi(r, g->henv, 8),
                      r->tag[12] != GP_T_NONE ? (float *)(intptr_t)hi(r, g->henv, 12) : NULL,
                      r->tag[13] != GP_T_NONE ? (float *)(intptr_t)hi(r, g->henv, 13) : NULL, s);
        }
        break;
    }
    case GP_ENC_RIFE_IN:
        enc_rife_in(r, g->henv, &bad, s);
        break;
    case GP_ENC_RIFE_OUT:
        enc_rife_out(r, g->henv, &bad, s);
        break;
    case GP_ENC_UNPACK_U8P: {
        /* x, y, h, w, Hp, Wp, C, d */
        int64_t h = hlit(r, 2, &bad), w = hlit(r, 3, &bad), Hp = hlit(r, 4, &bad), Wp = hlit(r, 5, &bad);
        int64_t C = hlit(r, 6, &bad), n = Hp * Wp * C;
        if (n > 0) {
            k_enc_unpack_u8p<<<(unsigned)cdiv(n, T), T, 0, s>>>((const unsigned char *)(intptr_t)hi(r, g->henv, 0),
                                                                (float *)(intptr_t)hi(r, g->henv, 1), h, w, Hp, Wp, C,
                                                                hlitf(r, 7, &bad));
        }
        break;
    }
    case GP_ENC_PACK_U8C: {
        /* x, y, h, w, Wp, C, s */
        int64_t h = hlit(r, 2, &bad), w = hlit(r, 3, &bad), Wp = hlit(r, 4, &bad), C = hlit(r, 5, &bad);
        if (h * w * C > 0) {
            k_enc_pack_u8c<<<(unsigned)cdiv(h * w * C, T), T, 0, s>>>((const float *)(intptr_t)hi(r, g->henv, 0),
                                                                      (unsigned char *)(intptr_t)hi(r, g->henv, 1),
                                                                      h, w, Wp, C, hlitf(r, 6, &bad));
        }
        break;
    }
    case GP_ENC_RESAMPLE_U8: {
        /* x, y, bounds, k, outer, n, inner, sa, so, ks, off (the bytes of x before its first row) */
        int64_t outer = hlit(r, 4, &bad), n = hlit(r, 5, &bad), inner = hlit(r, 6, &bad);
        if (outer * n * inner > 0) {
            k_enc_resample_u8<<<(unsigned)cdiv(outer * n * inner, T), T, 0, s>>>(
                (const unsigned char *)(intptr_t)hi(r, g->henv, 0) + hlit(r, 10, &bad),
                (unsigned char *)(intptr_t)hi(r, g->henv, 1), (const int *)(intptr_t)hi(r, g->henv, 2),
                (const int *)(intptr_t)hi(r, g->henv, 3), outer, n, inner, hlit(r, 7, &bad), hlit(r, 8, &bad),
                hlit(r, 9, &bad));
        }
        break;
    }
    case GP_ENC_THUMB_U8: {
        /* x, taps, rows, cols, sums, ry0, ry1, rx0, rx1, nr, nc, ny, nx, w: the pixels of rows x cols (3
         * channels), the channels' sums of ny x nx blocks */
        const unsigned char *x = (const unsigned char *)(intptr_t)hi(r, g->henv, 0);
        int64_t nr = hlit(r, 9, &bad), nc = hlit(r, 10, &bad), ny = hlit(r, 11, &bad), nx = hlit(r, 12, &bad);
        int64_t w = hlit(r, 13, &bad);
        if (nr * nc > 0) {
            k_enc_take_u8<<<(unsigned)cdiv(nr * nc * 3, T), T, 0, s>>>(
                x, (unsigned char *)(intptr_t)hi(r, g->henv, 1), (const int *)(intptr_t)hi(r, g->henv, 2),
                (const int *)(intptr_t)hi(r, g->henv, 3), nr, nc, w, 3);
        }
        if (ny * nx > 0) {
            k_enc_block_sums_u8<<<(unsigned)(ny * nx), 256, 0, s>>>(
                x, (int *)(intptr_t)hi(r, g->henv, 4), (const int *)(intptr_t)hi(r, g->henv, 5),
                (const int *)(intptr_t)hi(r, g->henv, 6), (const int *)(intptr_t)hi(r, g->henv, 7),
                (const int *)(intptr_t)hi(r, g->henv, 8), nx, w);
        }
        break;
    }
    case GP_ENC_WARP: {
        /* x, flow, y, gx, gy, h, w, C, xs, xo, fs, fo, ys, yo, dx, dy, zeros: a thread a pixel */
        int64_t h = hlit(r, 5, &bad), w = hlit(r, 6, &bad), C = hlit(r, 7, &bad), xs = hlit(r, 8, &bad);
        int64_t xo = hlit(r, 9, &bad), fs = hlit(r, 10, &bad), fo = hlit(r, 11, &bad), ys = hlit(r, 12, &bad);
        int64_t yo = hlit(r, 13, &bad), zeros = hlit(r, 16, &bad);
        if (h > 0 && w > 0) {
            k_enc_warp<<<(unsigned)cdiv(h * w, T), T, 0, s>>>(
                (const float *)(intptr_t)hi(r, g->henv, 0), (const float *)(intptr_t)hi(r, g->henv, 1),
                (float *)(intptr_t)hi(r, g->henv, 2), (const float *)(intptr_t)hi(r, g->henv, 3),
                (const float *)(intptr_t)hi(r, g->henv, 4), h, w, C, xs, xo, fs, fo, ys, yo, hlitf(r, 14, &bad),
                hlitf(r, 15, &bad), (int)zeros);
        }
        break;
    }
    case GP_ENC_PRELU: {
        /* x, y, rows, cols, a: a thread a value */
        int64_t rows = hlit(r, 2, &bad), cols = hlit(r, 3, &bad);
        if (rows > 0 && cols > 0) {
            k_enc_prelu<<<(unsigned)cdiv(rows * cols, T), T, 0, s>>>(
                (const float *)(intptr_t)hi(r, g->henv, 0), (float *)(intptr_t)hi(r, g->henv, 1), rows, cols,
                (const float *)(intptr_t)hi(r, g->henv, 4));
        }
        break;
    }
    case GP_ENC_MIX: {
        /* x, y, n, xs, ao, bo, mo, C, ys, yo: a thread a pixel */
        int64_t n = hlit(r, 2, &bad);
        if (n > 0) {
            k_enc_mix<<<(unsigned)cdiv(n, T), T, 0, s>>>(
                (const float *)(intptr_t)hi(r, g->henv, 0), (float *)(intptr_t)hi(r, g->henv, 1), n,
                hlit(r, 3, &bad), hlit(r, 4, &bad), hlit(r, 5, &bad), hlit(r, 6, &bad), hlit(r, 7, &bad),
                hlit(r, 8, &bad), hlit(r, 9, &bad));
        }
        break;
    }
    case GP_ENC_DIBR: {
        /* img, s, keys, zb, tmp, out, H, W, off, stride, sign, gap, mode, iters, tol: interp.c's
         * steps, a kernel each (keys zeroed, splat, resolve, stretch, the copy to out, then the
         * fill: mode 0 once, mode 1 iters times with the copy back) */
        const float *img = (const float *)(intptr_t)hi(r, g->henv, 0), *sv = (const float *)(intptr_t)hi(r, g->henv, 1);
        unsigned long long *keys = (unsigned long long *)(intptr_t)hi(r, g->henv, 2);
        float *zb = (float *)(intptr_t)hi(r, g->henv, 3), *tmp = (float *)(intptr_t)hi(r, g->henv, 4);
        float *out = (float *)(intptr_t)hi(r, g->henv, 5);
        int64_t H = hlit(r, 6, &bad), W = hlit(r, 7, &bad), off = hlit(r, 8, &bad), stride = hlit(r, 9, &bad);
        float sign = (float)hlit(r, 10, &bad), gap = hlitf(r, 11, &bad), tol = hlitf(r, 14, &bad);
        int mode = (int)hlit(r, 12, &bad), iters = (int)hlit(r, 13, &bad);
        int64_t n = H * W;
        if (n <= 0) {
            break;
        }
        unsigned nb = (unsigned)cdiv(n, T);
        cudaMemsetAsync(keys, 0, (size_t)n * 8, s);
        k_dibr_splat<<<nb, T, 0, s>>>(sv, keys, H, W, sign, gap);
        k_dibr_resolve<<<nb, T, 0, s>>>(img, sv, keys, zb, tmp, H, W, sign);
        k_dibr_stretch<<<nb, T, 0, s>>>(keys, zb, tmp, H, W);
        k_dibr_copy<<<nb, T, 0, s>>>(keys, tmp, out, H, W, off, stride, 0);
        int steps = mode == 0 ? 1 : iters;
        for (int it = 0; it < steps; ++it) {
            k_dibr_fill<<<nb, T, 0, s>>>(keys, zb, tmp, out, H, W, off, stride, mode, tol);
            if (mode == 1) {
                k_dibr_copy<<<nb, T, 0, s>>>(keys, tmp, out, H, W, off, stride, 2);
            }
        }
        break;
    }
    case GP_ENC_RESIZE_TAPS: {
        /* x, y, n, h, w, H, W, C, ky, iy, wy, kx, ix, wx: a thread a value */
        int64_t n = hlit(r, 2, &bad), h = hlit(r, 3, &bad), w = hlit(r, 4, &bad), H = hlit(r, 5, &bad);
        int64_t W = hlit(r, 6, &bad), C = hlit(r, 7, &bad), ky = hlit(r, 8, &bad), kx = hlit(r, 11, &bad);
        int64_t tot = n * H * W * C;
        if (tot > 0) {
            k_enc_resize_taps<<<(unsigned)cdiv(tot, T), T, 0, s>>>(
                (const float *)(intptr_t)hi(r, g->henv, 0), (float *)(intptr_t)hi(r, g->henv, 1), n, h, w, H, W, C,
                ky, (const int *)(intptr_t)hi(r, g->henv, 9), (const float *)(intptr_t)hi(r, g->henv, 10), kx,
                (const int *)(intptr_t)hi(r, g->henv, 12), (const float *)(intptr_t)hi(r, g->henv, 13));
        }
        break;
    }
    case GP_ENC_UNPACK_U8: {
        int64_t n = hlit(r, 2, &bad);
        if (n > 0) {
            k_enc_unpack_u8<<<(unsigned)cdiv(n, T), T, 0, s>>>((const unsigned char *)(intptr_t)hi(r, g->henv, 0),
                                                               (float *)(intptr_t)hi(r, g->henv, 1), n,
                                                               hlitf(r, 3, &bad));
        }
        break;
    }
    case GP_ENC_PACK_U8: {
        int64_t n = hlit(r, 2, &bad);
        if (n > 0) {
            k_enc_pack_u8<<<(unsigned)cdiv(n, T), T, 0, s>>>((const float *)(intptr_t)hi(r, g->henv, 0),
                                                             (unsigned char *)(intptr_t)hi(r, g->henv, 1), n);
        }
        break;
    }
    case GP_ENC_I16_PACK: {
        /* x, y, rows, cols: two threads a group of 64 */
        int64_t rows = hlit(r, 2, &bad), cols = hlit(r, 3, &bad);
        if (rows > 0 && cols > 0 && cols % 64 == 0) {
            k_enc_i16_pack<<<(unsigned)cdiv(rows * (cols / 32), T), T, 0, s>>>(
                (const float *)(intptr_t)hi(r, g->henv, 0), (uint8_t *)(intptr_t)hi(r, g->henv, 1), rows, (int)cols);
        } else if (rows > 0) {
            bad = 1;
        }
        break;
    }
    case GP_ENC_BF16_PACK: {
        /* x, y, n, h (0 bfloat16, 1 float16): a thread 2 values */
        int64_t n = hlit(r, 2, &bad);
        if (n > 0) {
            k_enc_bf16_pack<<<(unsigned)cdiv((n + 1) / 2, T), T, 0, s>>>((const float *)(intptr_t)hi(r, g->henv, 0),
                                                                     (uint16_t *)(intptr_t)hi(r, g->henv, 1), n,
                                                                     (int)hlit(r, 3, &bad));
        }
        break;
    }
    case GP_ENC_ATTN_WIDE: {
        /* q, k, v, o, s (chunk x n), vt (hd x n), n, hd, chunk: one head of hd (any) over all n
         * keys, scale 1, in float32: v transposed into vt, then for each part of chunk queries
         * the scores into s (k_enc_gemm), their softmax, and o = s vt^T (k_enc_gemm) */
        int n = (int)hlit(r, 6, &bad), hd = (int)hlit(r, 7, &bad), ch = (int)hlit(r, 8, &bad);
        if (n <= 0 || hd <= 0 || ch <= 0) {
            bad = 1;
            break;
        }
        const float *q = (const float *)(intptr_t)hi(r, g->henv, 0), *k = (const float *)(intptr_t)hi(r, g->henv, 1);
        const float *v = (const float *)(intptr_t)hi(r, g->henv, 2);
        float *o = (float *)(intptr_t)hi(r, g->henv, 3), *sc = (float *)(intptr_t)hi(r, g->henv, 4);
        float *vt = (float *)(intptr_t)hi(r, g->henv, 5);
        k_transpose<<<dim3((unsigned)cdiv(hd, 32), (unsigned)cdiv(n, 32)), dim3(32, 8), 0, s>>>(v, vt, n, hd);
        for (int r0 = 0; r0 < n; r0 += ch) {
            int nr = n - r0 < ch ? n - r0 : ch;
            k_enc_gemm<<<dim3((unsigned)cdiv(n, 64), (unsigned)cdiv(nr, 64)), 256, 0, s>>>(
                q + (size_t)r0 * hd, k, 0, NULL, sc, nr, n, hd, -INFINITY, INFINITY, -INFINITY, INFINITY);
            k_softmax_rows<<<(unsigned)nr, 256, 0, s>>>(sc, n);
            k_enc_gemm<<<dim3((unsigned)cdiv(hd, 64), (unsigned)cdiv(nr, 64)), 256, 0, s>>>(
                sc, vt, 0, NULL, o + (size_t)r0 * hd, nr, hd, n, -INFINITY, INFINITY, -INFINITY, INFINITY);
        }
        break;
    }
    case GP_ENC_ELU: {
        /* x, y, n */
        int64_t n = hlit(r, 2, &bad);
        if (n > 0) {
            k_enc_elu<<<(unsigned)cdiv(n, T), T, 0, s>>>(
                (const float *)(intptr_t)hi(r, g->henv, 0), (float *)(intptr_t)hi(r, g->henv, 1), n);
        }
        break;
    }
    case GP_ENC_SCATTER: {
        /* x, idx, y, n, cols: a block of 128 threads a row */
        int n = (int)hlit(r, 3, &bad);
        if (n > 0) {
            k_enc_scatter<<<(unsigned)n, 128, 0, s>>>(
                (const float *)(intptr_t)hi(r, g->henv, 0), (const int *)(intptr_t)hi(r, g->henv, 1),
                (float *)(intptr_t)hi(r, g->henv, 2), n, (int)hlit(r, 4, &bad));
        }
        break;
    }
    case GP_ENC_ATTN_KV: {
        /* q, k, v, o, lo, hi, n, heads, hd, span, kv_heads: k_enc_attn_kv_part<hd / 32> on the S
         * parts of EKV_C keys of a span (the longest range), their sums in xh; then k_enc_attn_kv_join */
        int n = (int)hlit(r, 6, &bad), heads = (int)hlit(r, 7, &bad), hd = (int)hlit(r, 8, &bad);
        int kvh = (int)hlit(r, 10, &bad);
        kvh = kvh > 0 ? kvh : heads;
        int S = (int)cdiv(hlit(r, 9, &bad), EKV_C);
        size_t np = (size_t)n * heads * S * (hd + 2);
        if (n <= 0 || S <= 0) {
            break;
        }
        if (2 * np > g->xh_n || (hd != 32 && hd != 64 && hd != 128) || heads % kvh != 0) {
            bad = 1;
            break;
        }
        dim3 grid((unsigned)n, (unsigned)heads, (unsigned)S);
        const float *q = (const float *)(intptr_t)hi(r, g->henv, 0), *k = (const float *)(intptr_t)hi(r, g->henv, 1);
        const float *v = (const float *)(intptr_t)hi(r, g->henv, 2);
        float *o = (float *)(intptr_t)hi(r, g->henv, 3), *part = (float *)g->xh;
        const int *lo = (const int *)(intptr_t)hi(r, g->henv, 4), *hi_ = (const int *)(intptr_t)hi(r, g->henv, 5);
        if (hd == 32) {
            k_enc_attn_kv_part<1><<<grid, 128, 0, s>>>(q, k, v, lo, hi_, heads, part, kvh);
        } else if (hd == 64) {
            k_enc_attn_kv_part<2><<<grid, 128, 0, s>>>(q, k, v, lo, hi_, heads, part, kvh);
        } else {
            k_enc_attn_kv_part<4><<<grid, 128, 0, s>>>(q, k, v, lo, hi_, heads, part, kvh);
        }
        k_enc_attn_kv_join<<<dim3((unsigned)n, (unsigned)heads), (unsigned)hd, 0, s>>>(part, o, heads, hd, S);
        break;
    }
    case GP_ENC_GATHER_MM: {
        /* x, idx, out, w (KQ_BF12 rows), rows, cols, t, blocks, gc (cols / blocks), the rows of x,
         * xready (gg_gemm_bf12_gather) */
        int64_t rows = hlit(r, 4, &bad), cols = hlit(r, 5, &bad), t = hlit(r, 6, &bad);
        int64_t nb = hlit(r, 7, &bad), gc = hlit(r, 8, &bad), src = hlit(r, 9, &bad);
        if (!bf16_tc_on() || gc % 32 != 0 || nb * gc != cols ||
            (size_t)src * gc * (bf16_tc_on() != 8 ? 2 : 1) > g->xh_n) {
            bad = 1;
            break;
        }
        gg_gemm_bf12_gather((const float *)(intptr_t)hi(r, g->henv, 0), (int)src, (int)gc,
                            (const int *)(intptr_t)hi(r, g->henv, 1), (int)nb,
                            (const uint8_t *)(intptr_t)hi(r, g->henv, 3), (float *)(intptr_t)hi(r, g->henv, 2),
                            (int)t, (int)rows, (uint16_t *)g->xh, s, (int)hlit(r, 10, &bad));
        break;
    }
    case GP_ENC_ROPE1D: {
        /* x, pos, inv, n, heads, hd */
        int n = (int)hlit(r, 3, &bad), heads = (int)hlit(r, 4, &bad), hd = (int)hlit(r, 5, &bad);
        int64_t total = (int64_t)n * heads * (hd / 2);
        k_enc_rope1d<<<(unsigned)cdiv(total, T), T, 0, s>>>(
            (float *)(intptr_t)hi(r, g->henv, 0), (const int *)(intptr_t)hi(r, g->henv, 1),
            (const float *)(intptr_t)hi(r, g->henv, 2), n, heads, hd);
        break;
    }
    case GP_ENC_ATTN_X2: {
        /* q, k, v, o, lo, hi, n, heads, hd: k_enc_attn_x2 (q, k, v as two bfloat16 planes in xh) */
        int n = (int)hlit(r, 6, &bad), heads = (int)hlit(r, 7, &bad), hd = (int)hlit(r, 8, &bad);
        size_t nE = (size_t)n * heads * hd;
        const int *lo = (const int *)(intptr_t)hi(r, g->henv, 4), *hi_ = (const int *)(intptr_t)hi(r, g->henv, 5);
        if (!(enc_tc_on() && gg_tc && g->tc) && hd % 4 == 0 && hd <= 128 &&
            (hi(r, g->henv, 0) | hi(r, g->henv, 1) | hi(r, g->henv, 2) | hi(r, g->henv, 3)) % 16 == 0) {
            /* no tensor cores (Pascal, Maxwell): float32, k_enc_attn_tile */
            enc_attn_tile((const float *)(intptr_t)hi(r, g->henv, 0), (const float *)(intptr_t)hi(r, g->henv, 1),
                          (const float *)(intptr_t)hi(r, g->henv, 2), (float *)(intptr_t)hi(r, g->henv, 3), lo, hi_,
                          n, heads, hd, s);
            break;
        }
        if (!(enc_tc_on() && gg_tc && g->tc) || hd % 8 != 0 || hd > 128 || 6 * nE > g->xh_n) {
            bad = 1;
            break;
        }
        uint16_t *xh = (uint16_t *)g->xh;
        for (int a = 0; a < 3; ++a) {
            /* (the program's x1: the hi planes only) */
            k_to_bf16<<<(unsigned)((nE + 255) / 256), 256, 0, s>>>((const float *)(intptr_t)hi(r, g->henv, a), nE,
                                                                  NULL, xh + 2 * a * nE, 1, (int)nE,
                                                                  g->x1 ? NULL : xh + (2 * a + 1) * nE);
        }
        dim3 grid((unsigned)cdiv(n, EA_Q), (unsigned)heads);
        float *o = (float *)(intptr_t)hi(r, g->henv, 3);
        if (g->x1 && hd > 64) {
            /* one bfloat16 plane of q, k, v and p (k_enc_attn_x2 X1) */
            static int attr1 = 0;
            if (attr1 != gg_epoch) {
                cudaFuncSetAttribute(k_enc_attn_x2<128, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     (int)EAX_SMEM(128) / 2);
                attr1 = gg_epoch;
            }
            k_enc_attn_x2<128, 1><<<grid, 128, EAX_SMEM(128) / 2, s>>>(xh, xh + 2 * nE, xh + 4 * nE, nE, nE, o, lo,
                                                                         hi_, n, heads, hd);
        } else if (hd <= 64) {
            k_enc_attn_x2<64><<<grid, 128, EAX_SMEM(64), s>>>(xh, xh + 2 * nE, xh + 4 * nE, nE, nE, o, lo, hi_, n, heads,
                                                              hd);
        } else {
            static int attr = 0;
            if (attr != gg_epoch) {
                cudaFuncSetAttribute(k_enc_attn_x2<128>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     (int)EAX_SMEM(128));
                attr = gg_epoch;
            }
            k_enc_attn_x2<128><<<grid, 128, EAX_SMEM(128), s>>>(xh, xh + 2 * nE, xh + 4 * nE, nE, nE, o, lo, hi_, n,
                                                                  heads, hd);
        }
        break;
    }
    case GP_ENC_BLOCK_MASK: {
        /* qm, km, kr, local, ids, p, thr, bl, nq, nk, nb, heads, hd, topk, nsel: enc_block_mask (FlashVSR's mask) */
        int nq = (int)hlit(r, 8, &bad), nk = (int)hlit(r, 9, &bad), nb = (int)hlit(r, 10, &bad);
        int heads = (int)hlit(r, 11, &bad), hd = (int)hlit(r, 12, &bad), nsel = (int)hlit(r, 14, &bad);
        int64_t topk = hlit(r, 13, &bad);
        if (nq % nb != 0 || nk % nb != 0) {
            bad = 1;
            break;
        }
        if (nq > 0 && nk > 0) {
            enc_block_mask((const float *)(intptr_t)hi(r, g->henv, 0), (const float *)(intptr_t)hi(r, g->henv, 1),
                           (const int *)(intptr_t)hi(r, g->henv, 2), (const uint8_t *)(intptr_t)hi(r, g->henv, 3),
                           (const int *)(intptr_t)hi(r, g->henv, 4), (float *)(intptr_t)hi(r, g->henv, 5),
                           (float *)(intptr_t)hi(r, g->henv, 6), (int *)(intptr_t)hi(r, g->henv, 7), nq, nk, nb, heads,
                           hd, topk, 0, nq, nsel, s);
        }
        break;
    }
    case GP_ENC_ATTN_BLOCKS: {
        /* q, k, v, o, bl, nq, heads, hd, nsel, f16, qb0, nqb_all: k_enc_attn_blocks (float32; K and V float32 or
         * float16), f16 2: k_enc_attn_blocks_tc (the tensor cores) */
        int nq = (int)hlit(r, 5, &bad), heads = (int)hlit(r, 6, &bad), hd = (int)hlit(r, 7, &bad);
        int nsel = (int)hlit(r, 8, &bad), f16 = (int)hlit(r, 9, &bad);
        int qb0 = (int)hlit(r, 10, &bad), nqb_all = (int)hlit(r, 11, &bad);
        const float *q = (const float *)(intptr_t)hi(r, g->henv, 0);
        const void *k = (const void *)(intptr_t)hi(r, g->henv, 1), *v = (const void *)(intptr_t)hi(r, g->henv, 2);
        float *o = (float *)(intptr_t)hi(r, g->henv, 3);
        const int *bl = (const int *)(intptr_t)hi(r, g->henv, 4);
        if (hd % 4 != 0 || hd > 128 || nq % 128 != 0 || ((uintptr_t)q | (uintptr_t)o) % 16 != 0 ||
            ((uintptr_t)k | (uintptr_t)v) % (f16 == 1 ? 8 : 16) != 0) {
            bad = 1;
            break;
        }
        if (nq > 0) {
            enc_attn_blocks(q, k, v, o, bl, nq, heads, hd, nsel, f16, qb0, nqb_all, s, &bad);
        }
        break;
    }
    case GP_ENC_ATTN_TILE: {
        /* q, k, v, o, lo, hi, n, heads, hd: k_enc_attn_tile (float32; float4 rows) */
        int n = (int)hlit(r, 6, &bad), heads = (int)hlit(r, 7, &bad), hd = (int)hlit(r, 8, &bad);
        const float *q = (const float *)(intptr_t)hi(r, g->henv, 0), *k = (const float *)(intptr_t)hi(r, g->henv, 1);
        const float *v = (const float *)(intptr_t)hi(r, g->henv, 2);
        float *o = (float *)(intptr_t)hi(r, g->henv, 3);
        if (hd % 4 != 0 || hd > 128 || ((uintptr_t)q | (uintptr_t)k | (uintptr_t)v | (uintptr_t)o) % 16 != 0) {
            bad = 1;
            break;
        }
        const int *lo = (const int *)(intptr_t)hi(r, g->henv, 4), *hi_ = (const int *)(intptr_t)hi(r, g->henv, 5);
        enc_attn_tile(q, k, v, o, lo, hi_, n, heads, hd, s);
        break;
    }
    case GP_ENC_ATTN_RANGE: {
        /* q, k, v, o, lo, hi, n, heads, kv_heads, hd */
        int n = (int)hlit(r, 6, &bad), heads = (int)hlit(r, 7, &bad);
        int kvh = (int)hlit(r, 8, &bad), hd = (int)hlit(r, 9, &bad);
        if (hd > 512 || hd % 32 != 0 || kvh <= 0 || heads % kvh != 0) {
            bad = 1;
            break;
        }
        size_t smem = (size_t)(EAR_K * (hd + 1) + EAR_W * hd) * sizeof(float);
        dim3 grid((unsigned)cdiv(n, EAR_W), (unsigned)heads);
        const float *q = (const float *)(intptr_t)hi(r, g->henv, 0), *k = (const float *)(intptr_t)hi(r, g->henv, 1);
        const float *v = (const float *)(intptr_t)hi(r, g->henv, 2);
        float *o = (float *)(intptr_t)hi(r, g->henv, 3);
        const int *lo = (const int *)(intptr_t)hi(r, g->henv, 4), *hi_ = (const int *)(intptr_t)hi(r, g->henv, 5);
        /* one kernel for each hd / 32 (k_enc_attn_range_t); hd of 512 takes 82 KB */
#define EAR_CASE(NI)                                                                                    \
        case NI: {                                                                                      \
            static int set = 0;                                                                         \
            if (smem > 48 * 1024 && !set) {                                                             \
                cudaFuncSetAttribute(k_enc_attn_range_t<NI>, cudaFuncAttributeMaxDynamicSharedMemorySize, \
                                     (int)smem);                                                        \
                set = 1;                                                                                \
            }                                                                                           \
            k_enc_attn_range_t<NI><<<grid, 32 * EAR_W, smem, s>>>(q, k, v, o, lo, hi_, n, heads, kvh, hd); \
            break;                                                                                      \
        }
        switch (hd / 32) {
            EAR_CASE(1) EAR_CASE(2) EAR_CASE(3) EAR_CASE(4) EAR_CASE(5) EAR_CASE(6) EAR_CASE(7) EAR_CASE(8)
            EAR_CASE(9) EAR_CASE(10) EAR_CASE(11) EAR_CASE(12) EAR_CASE(13) EAR_CASE(14) EAR_CASE(15) EAR_CASE(16)
        }
#undef EAR_CASE
        break;
    }
    case GP_ENC_ATTN: {
        int n = (int)hlit(r, 4, &bad), heads = (int)hlit(r, 5, &bad), hd = (int)hlit(r, 6, &bad);
        if (hd > 128) {
            bad = 1;
            break;
        }
        size_t nq = (size_t)n * heads * hd;
        if (enc_tc_on() && gg_tc && g->tc && hd % 8 == 0 && 3 * nq <= g->xh_n) {
            /* on the tensor cores: q, k, v to float16 in xh, then k_enc_attn_tc */
            const float *src[3] = {(const float *)(intptr_t)hi(r, g->henv, 0),
                                   (const float *)(intptr_t)hi(r, g->henv, 1),
                                   (const float *)(intptr_t)hi(r, g->henv, 2)};
            for (int i = 0; i < 3; ++i) {
                k_enc_to_half<<<(unsigned)cdiv((int64_t)nq, T), T, 0, s>>>(
                    src[i], g->xh + i * nq, nq, -65504.f, 65504.f);
            }
            dim3 grid((unsigned)cdiv(n, EA_Q), (unsigned)heads);
            const __half *qh = g->xh, *kh = g->xh + nq, *vh = g->xh + 2 * nq;
            float *out = (float *)(intptr_t)hi(r, g->henv, 3);
            int hp = (hd + 15) / 16 * 16;
            if (hp <= 32) {
                k_enc_attn_tc<32><<<grid, 128, 0, s>>>(qh, kh, vh, out, n, heads, hd);
            } else if (hp <= 64) {
                k_enc_attn_tc<64><<<grid, 128, 0, s>>>(qh, kh, vh, out, n, heads, hd);
            } else if (hp <= 80) {
                k_enc_attn_tc<80><<<grid, 128, 0, s>>>(qh, kh, vh, out, n, heads, hd);
            } else if (hp <= 96) {
                k_enc_attn_tc<96><<<grid, 128, 0, s>>>(qh, kh, vh, out, n, heads, hd);
            } else {
                k_enc_attn_tc<128><<<grid, 128, 0, s>>>(qh, kh, vh, out, n, heads, hd);
            }
            break;
        }
        size_t smem = (size_t)(2 * 32 * (hd + 1) + 4 * hd) * sizeof(float);
        k_enc_attn<<<dim3((unsigned)cdiv(n, 4), (unsigned)heads), 128, smem, s>>>(
            (const float *)(intptr_t)hi(r, g->henv, 0), (const float *)(intptr_t)hi(r, g->henv, 1),
            (const float *)(intptr_t)hi(r, g->henv, 2), (float *)(intptr_t)hi(r, g->henv, 3),
            n, heads, hd);
        break;
    }
    case GP_S_MOV: case GP_S_ADD: case GP_S_SUB: case GP_S_MUL: case GP_S_MAX:
    case GP_S_MIN:
        return 0;
    case GP_RMS_NORM:
        k_rms_norm<<<(unsigned)hlit(r, 3, &bad), T, 0, s>>>(dr, denv, 0, 1, 2, 4, 5);
        break;
    case GP_MX8_ACT:
        k_mx8_act<<<(unsigned)cdiv(hlit(r, 1, &bad) / 32, 8), 256, 0, s>>>(dr, denv);
        break;
    case GP_B12X_GLU:
        k_b12x_glu<<<(unsigned)cdiv(hlit(r, 3, &bad), T), T, 0, s>>>(dr, denv);
        break;
    case GP_MOE_B12X_OUT:
        k_moe_b12x_out<<<dim3((unsigned)cdiv(hlit(r, 6, &bad), T), (unsigned)hlit(r, 5, &bad)), T, 0, s>>>(dr, denv);
        break;
    case GP_BF16_ROUND:
        k_bf16_round<<<(unsigned)cdiv(hlit(r, 1, &bad), T), T, 0, s>>>(dr, denv);
        break;
    case GP_ADD:
        k_add<<<(unsigned)cdiv(hlit(r, 3, &bad), T), T, 0, s>>>(dr, denv);
        break;
    case GP_MUL_S:
        k_mul_s<<<(unsigned)cdiv(hlit(r, 3, &bad), T), T, 0, s>>>(dr, denv);
        break;
    case GP_COPY:
        k_copy<<<(unsigned)cdiv(hlit(r, 2, &bad), T), T, 0, s>>>(dr, denv);
        break;
    case GP_GELU:
        k_gelu<<<(unsigned)cdiv(hlit(r, 2, &bad), T), T, 0, s>>>(dr, denv);
        break;
    case GP_MUL:
        k_mul<<<(unsigned)cdiv(hlit(r, 3, &bad) * hlit(r, 4, &bad), T), T, 0, s>>>(dr, denv);
        break;
    case GP_INT4_LINEAR:
        i4_launch(r, dr, denv, g->henv, 0, 1, 3, 4, 5, i4s_ok(r, g->henv, 5, 1, 0, 1, &bad), s, &bad);
        break;
    case GP_INT4_MULTI4:
        if (i4s_ok(r, g->henv, 1, 2, 4, 4, &bad) || i4_any_q4s(r, 2)) {
            /* (a launch for each matrix: kernels/gemv.cu) */
            const int st = i4s_ok(r, g->henv, 1, 2, 4, 4, &bad);
            for (int m = 0; m < 4; ++m) {
                if (r->v[2 + 4 * m] != 0) {
                    i4_launch(r, dr, denv, g->henv, 0, 2 + 4 * m, 4 + 4 * m, 5 + 4 * m, 1, st, s, &bad);
                }
            }
            break;
        }
        {
            const int64_t mr = multi4_rows(r, 2, &bad);
            if (!gg_caps.tc && i4_r2_on() && mr >= 512) {
                k_int4_multi4_r2<<<(unsigned)cdiv(mr, 2 * ROWS_PER_BLOCK), W, 0, s>>>(dr, denv, 0, 1, 2);
            } else {
                k_int4_multi4<<<(unsigned)cdiv(mr, ROWS_PER_BLOCK), W, 0, s>>>(dr, denv, 0, 1, 2);
            }
        }
        break;
    case GP_RMS_NORM_MULTI4:
        /* x, wn, scratch, cols, eps, then the matrices from operand 5. */
        k_rms_norm<<<1, T, 0, s>>>(dr, denv, 0, 1, 2, 3, 4);
        if (i4s_ok(r, g->henv, 3, 5, 4, 4, &bad) || i4_any_q4s(r, 5)) {
            const int st = i4s_ok(r, g->henv, 3, 5, 4, 4, &bad);
            for (int m = 0; m < 4; ++m) {
                if (r->v[5 + 4 * m] != 0) {
                    i4_launch(r, dr, denv, g->henv, 2, 5 + 4 * m, 7 + 4 * m, 8 + 4 * m, 3, st, s, &bad);
                }
            }
            break;
        }
        {
            const int64_t mr = multi4_rows(r, 5, &bad);
            if (!gg_caps.tc && i4_r2_on() && mr >= 512) {
                k_int4_multi4_r2<<<(unsigned)cdiv(mr, 2 * ROWS_PER_BLOCK), W, 0, s>>>(dr, denv, 2, 3, 5);
            } else {
                k_int4_multi4<<<(unsigned)cdiv(mr, ROWS_PER_BLOCK), W, 0, s>>>(dr, denv, 2, 3, 5);
            }
        }
        break;
    case GP_GELU_MUL_INT4:
        /* g, u, inner, scratch, w, s, out, rows, cols */
        k_gelu_mul<<<(unsigned)cdiv(hlit(r, 2, &bad), T), T, 0, s>>>(dr, denv);
        i4_launch(r, dr, denv, g->henv, 3, 4, 6, 7, 8, i4s_ok(r, g->henv, 8, 4, 0, 1, &bad), s, &bad);
        break;
    case GP_BF16_LINEAR: {
        /* x, w, out, rows, cols, tokens */
        int64_t t = hlit(r, 5, &bad), rows = hlit(r, 3, &bad), cols = hlit(r, 4, &bad);
        if (cols % 32 != 0) {
            bad = 1;
        }
        if (t == 1) {
            k_bf16_linear<<<(unsigned)cdiv(rows, ROWS_PER_BLOCK), W, 0, s>>>(dr, denv);
        } else if (t <= 8 && mt_bf16_r(t, rows) > 0) {
            const float *x = (const float *)(intptr_t)hlit(r, 0, &bad);
            const uint16_t *w = (const uint16_t *)(intptr_t)hlit(r, 1, &bad);
            float *o = (float *)(intptr_t)hlit(r, 2, &bad);
            int R = mt_bf16_r(t, rows);
            unsigned grid = (unsigned)cdiv(rows, ROWS_PER_BLOCK * R);
            switch (t * 4 + (R == 2) + 2 * (R == 4)) {
#define BF_RT(n) case 4 * n: k_mt_bf16_rows<n, 1><<<grid, W, 0, s>>>(x, w, o, (int)rows, (int)cols); break; \
                 case 4 * n + 1: k_mt_bf16_rows<n, 2><<<grid, W, 0, s>>>(x, w, o, (int)rows, (int)cols); break; \
                 case 4 * n + 2: k_mt_bf16_rows<n, 4><<<grid, W, 0, s>>>(x, w, o, (int)rows, (int)cols); break;
            BF_RT(2) BF_RT(3) BF_RT(4) BF_RT(5) BF_RT(6) BF_RT(7) BF_RT(8)
#undef BF_RT
            default: bad = 1;
            }
        } else if (t <= MT_MAX) {
            k_mt_gemv_bf16<<<(unsigned)cdiv(rows, ROWS_PER_BLOCK), W, 0, s>>>(
                (const float *)(intptr_t)hlit(r, 0, &bad), (const uint16_t *)(intptr_t)hlit(r, 1, &bad),
                (float *)(intptr_t)hlit(r, 2, &bad), (int)t, (int)rows, (int)cols);
        } else if (gg_tc && g->tc && cols % BHK == 0 && (size_t)t * cols <= g->xh_n) {
            const float *x = (const float *)(intptr_t)hlit(r, 0, &bad);
            size_t n = (size_t)t * cols;
            k_to_half<<<(unsigned)cdiv((int64_t)n / 4 + 1, 256), 256, 0, s>>>(x, g->xh, n);
            k_gemm_bh<<<dim3((unsigned)cdiv(t, T2M), (unsigned)cdiv(rows, T2N)), 256, 0, s>>>(
                g->xh, (const uint16_t *)(intptr_t)hlit(r, 1, &bad),
                (float *)(intptr_t)hlit(r, 2, &bad), (int)t, (int)rows, (int)cols);
        } else {
            k_gemm<2><<<dim3((unsigned)cdiv(rows, GN), (unsigned)cdiv(t, GM)), 256, 0, s>>>(
                (const float *)(intptr_t)hlit(r, 0, &bad), (const void *)(intptr_t)hlit(r, 1, &bad),
                (float *)(intptr_t)hlit(r, 2, &bad), (int)t, (int)rows, (int)cols);
        }
        break;
    }
    case GP_QKV_NORM: {
        qkv_ix ix = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
        k_qkv_norm<<<(unsigned)(hlit(r, 2, &bad) + hlit(r, 5, &bad) + hlit(r, 7, &bad)),
                     128, 0, s>>>(dr, denv, ix);
        break;
    }
    case GP_ROPE: {
        rope_ix ix = {0, 1, 2, 3, 4, 5, 6, 7, 8};
        k_rope<<<(unsigned)(hlit(r, 1, &bad) + hlit(r, 4, &bad)), 128, 0, s>>>(dr, denv, ix);
        break;
    }
    case GP_QKV_NORM_ROPE: {
        /* q, q_w, q_rows, k, k_w, k_rows, v, v_rows, cos, sin, q_heads,
         * k_heads, head_dim, eps */
        qkv_ix nx = {0, 1, 2, 3, 4, 5, 6, 7, 12, 13};
        rope_ix rx = {0, 2, 10, 3, 5, 11, 8, 9, 12};
        unsigned rows = (unsigned)(hlit(r, 2, &bad) + hlit(r, 5, &bad) + hlit(r, 7, &bad));
        int64_t hd = hlit(r, 12, &bad);
        static int fuse = -1;
        if (fuse < 0) {
            const char *v = getenv("RECLANK_GPU_QKV_FUSE");
            fuse = !(v && v[0] == '0');
        }
        if (fuse && hd == 256) {
            k_qkv_norm_rope<2><<<rows, 128, 0, s>>>(dr, denv, nx, rx);
        } else if (fuse && hd == 512) {
            k_qkv_norm_rope<4><<<rows, 128, 0, s>>>(dr, denv, nx, rx);
        } else {
            k_qkv_norm<<<rows, 128, 0, s>>>(dr, denv, nx);
            k_rope<<<(unsigned)(hlit(r, 2, &bad) + hlit(r, 5, &bad)), 128, 0, s>>>(dr, denv,
                                                                                  rx);
        }
        break;
    }
    case GP_KV_WRITE:
        k_kv_write<<<(unsigned)cdiv(hlit(r, 8, &bad) / 32, KVW_WARPS), 32 * KVW_WARPS, 0, s>>>(
            dr, denv);
        break;
    case GP_KV_WRITE8:
    case GP_KV_WRITEV8: {
        unsigned grid = (unsigned)cdiv(hlit(r, 8, &bad) / 32, KVW_WARPS);
        if (r->op == GP_KV_WRITE8) {
            k_kv_write8<true><<<grid, 32 * KVW_WARPS, 0, s>>>(dr, denv);
        } else {
            k_kv_write8<false><<<grid, 32 * KVW_WARPS, 0, s>>>(dr, denv);
        }
        break;
    }
    case GP_KV_WRITETQ:
        k_kv_write_tq<<<(unsigned)cdiv(hlit(r, 8, &bad) / 32, KVW_WARPS), 32 * KVW_WARPS, 0,
                        s>>>(dr, denv);
        break;
    case GP_TQ_ROT:
        k_tq_rot<<<(unsigned)cdiv(hlit(r, 1, &bad), KVW_WARPS), 32 * KVW_WARPS, 0, s>>>(dr, denv);
        break;
    case GP_ATTN_TQ_MT:
        /* a large group over the TQ6 cache (k_flash_qc_h with TQ; no tensor
         * cores, Pascal: the float32 tiles) */
        if (hlit(r, 10, &bad) <= MT_MAX) {
            bad = 1;
        } else if (!gg_caps.tc) {
            if (!f32t_on() || f32t_launch<false>(r, dr, denv, 0, 0, s, &bad, 1) != 0) {
                bad = 1;
            }
        } else if (flash_tq_launch(r, dr, denv, &bad) != 0) {
            bad = 1;
        }
        break;
    case GP_ATTN_Q8_MT:
    case GP_ATTN_V8_MT:
        /* a large group over the int8 values; a small one has GP_ATTN_Q8 or
         * GP_ATTN_V8 for each query (SplitCompiler.attn_rows_small) */
        if (hlit(r, 10, &bad) <= MT_MAX) {
            bad = 1;
        } else if (!gg_caps.tc) {
            /* no tensor cores (Pascal): the float32 tiles */
            if (!f32t_on() || f32t_launch<false>(r, dr, denv, r->op == GP_ATTN_Q8_MT, 1, s, &bad) != 0) {
                bad = 1;
            }
        } else if ((r->op == GP_ATTN_Q8_MT ? flash_q8_launch<true>(r, dr, denv, &bad)
                                           : flash_q8_launch<false>(r, dr, denv, &bad)) != 0) {
            bad = 1;
        }
        break;
    case GP_KV_WRITE_HEADS:
        k_kv_write_heads<<<(unsigned)(hlit(r, 6, &bad) * hlit(r, 7, &bad)), 128, 0, s>>>(
            dr, denv);
        break;
    case GP_ATTN_F32H:
        if (r->tag[14] != GP_T_NONE && hlit(r, 14, &bad) == 1) {
            /* F20 rows (operand 14): a step (k_attn_part), a group as steps, or a group on the tensor
             * cores (k_flash_f32h); no other kernel reads them */
            if (hlit(r, 7, &bad) != 256) {
                bad = 1;
            } else if (hlit(r, 8, &bad) == 1) {
                attn_launch(g, r, dr, denv, &bad);
            } else if (r->tag[13] != GP_T_NONE && hlit(r, 13, &bad) == 1) {
                attn_steps_launch(g, r, dr, denv, &bad);
            } else if (!(gg_tc && g->tc) || flash3_launch(r, dr, denv, &bad) != 0) {
                bad = 1;
            }
            break;
        }
        if (hlit(r, 8, &bad) == 1) {
            attn_launch(g, r, dr, denv, &bad);
        } else if (r->tag[13] != GP_T_NONE && hlit(r, 13, &bad) == 1) {
            /* a verify group as decode steps */
            attn_steps_launch(g, r, dr, denv, &bad);
        } else {
            /* A group: every query sees the keys of a window before it, as
             * the decode step does. */
            if (hlit(r, 7, &bad) % FD != 0 || hlit(r, 7, &bad) > 512) {
                bad = 1;
            }
            if (gg_tc && g->tc && (flash3_launch(r, dr, denv, &bad) == 0 ||
                                   flash_tc_launch(r, dr, denv, 1, &bad) == 0)) {
                /* the tensor cores */
            } else if (!gg_caps.tc && f32t_on() && hlit(r, 8, &bad) > MT_MAX &&
                       f32t_launch<true>(r, dr, denv, 0, 0, s, &bad) == 0) {
                /* no tensor cores (Pascal): the float32 tiles */
            } else {
                k_flash_qc_mt<1><<<dim3((unsigned)hlit(r, 5, &bad),
                                        (unsigned)cdiv(hlit(r, 8, &bad), FQ)), 256, 0, s>>>(
                    dr, denv);
            }
        }
        break;
    case GP_ATTN_QSA:
        if (hlit(r, 10, &bad) > 1) {
            int64_t nq = hlit(r, 7, &bad), nk = hlit(r, 8, &bad), rep = nk > 0 ? nq / nk : 0;
            int hg = rep == 12 ? 2 : (rep == 8 ? 1 : 0);
            int64_t form = hlit(r, 15, &bad);
            int tcq = qsa_tc_on();
            static int qsa_i16_tc = -1;
            if (qsa_i16_tc < 0) {
                const char *v = getenv("RECLANK_GPU_QSA_I16_TC");
                qsa_i16_tc = v == NULL || atoi(v) != 0;
            }
            const bool qsa_form_tc = form == 1 || form == 4 || (qsa_i16_tc && (form == 0 || form == 2));
            if (hlit(r, 9, &bad) != 256 || hg == 0 || nq % nk != 0) {
                bad = 1;
            } else if (tcq && qsa_form_tc && rep <= 16) {
                static int attr = 0, dattr = 0;
                const size_t qtsm = rep <= 8 ? ((size_t)(2 * 8 + 4 * 16) * QT_LD * 2) : QT_SMEM;
                if (attr != gg_epoch) {
                    cudaFuncSetAttribute(k_attn_qsa_tc<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)QT_SMEM);
                    cudaFuncSetAttribute(k_attn_qsa_tc<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)QT_SMEM);
                    cudaFuncSetAttribute(k_attn_qsa_tc<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)QT_SMEM);
                    cudaFuncSetAttribute(k_attn_qsa_tc<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)QT_SMEM);
                    cudaFuncSetAttribute(k_attn_qsa_tc<1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    cudaFuncSetAttribute(k_attn_qsa_tc<0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    cudaFuncSetAttribute(k_attn_qsa_tc<3>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    cudaFuncSetAttribute(k_attn_qsa_tc<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    attr = gg_epoch;
                }
                const int d_on = dense_tc_on();
                if (d_on) {
                    if (dattr != gg_epoch) {
                        cudaFuncSetAttribute(k_attn_dense_tc<1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             (int)QD_SMEM);
                        cudaFuncSetAttribute(k_attn_dense_tc<0>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             (int)QD_SMEM);
                        dattr = gg_epoch;
                    }
                    dim3 dgrid((unsigned)cdiv(hlit(r, 10, &bad), QD_W), (unsigned)nk);
                    if (tcq == 2) {
                        k_attn_dense_tc<0><<<dgrid, 32 * QD_W, QD_SMEM, s>>>(dr, denv);
                    } else {
                        k_attn_dense_tc<1><<<dgrid, 32 * QD_W, QD_SMEM, s>>>(dr, denv);
                    }
                }
                if (hlit(r, 14, &bad) > 0 || !d_on) {
                    dim3 grid((unsigned)hlit(r, 10, &bad), (unsigned)nk);
                    if (d_on) {
                        if (tcq == 2) {
                            k_attn_qsa_tc<2><<<grid, 128, qtsm, s>>>(dr, denv);
                        } else {
                            k_attn_qsa_tc<3><<<grid, 128, qtsm, s>>>(dr, denv);
                        }
                    } else if (tcq == 2) {
                        k_attn_qsa_tc<0><<<grid, 128, qtsm, s>>>(dr, denv);
                    } else {
                        k_attn_qsa_tc<1><<<grid, 128, qtsm, s>>>(dr, denv);
                    }
                }
            } else if (hg == 2) {
                k_attn_qsa_mt<6><<<dim3((unsigned)hlit(r, 10, &bad), (unsigned)(nk * hg)), 128, 0, s>>>(
                    dr, denv, hg);
            } else {
                k_attn_qsa_mt<8><<<dim3((unsigned)hlit(r, 10, &bad), (unsigned)(nk * hg)), 128, 0, s>>>(
                    dr, denv, hg);
            }
            break;
        }
        attn_launch(g, r, dr, denv, &bad);
        break;
    case GP_ATTN_F32:
    case GP_ATTN_QC:
    case GP_ATTN_Q8:
    case GP_ATTN_V8:
    case GP_ATTN_TQ:
        attn_launch(g, r, dr, denv, &bad);
        break;
    case GP_HOT_SPLIT:
        /* (a warp, hot_split_warp, for top_k <= 32; RECLANK_GPU_HOT_SPLIT1=1: the loop of one thread) */
        k_hot_split<<<1, hlit(r, 5, &bad) <= 32 && !getenv("RECLANK_GPU_HOT_SPLIT1") ? 32u : 1u, 0, s>>>(dr, denv);
        break;
    case GP_HOT_MOE: {
        unsigned t = (unsigned)hlit(r, 15, &bad);
        unsigned k = (unsigned)hlit(r, 10, &bad) * t;
        /* KQ_Q4X (operand 16): a block for each group of 16 rows */
        int per = hlit(r, 16, &bad) == 1 ? 16 : ROWS_PER_BLOCK;
        /* int4 rows: x in shared memory, HOT_XR rows a warp (k_hot_gu_xr); operand 16 is 2: the experts in
         * Q4S (a GPU without dp4a: int4_blk), HOT_XS rows a warp */
        const int xr = hlit(r, 16, &bad) != 1 && hot_xr_on(), q4 = hlit(r, 16, &bad) == 2;
        if (xr) {
            per = ROWS_PER_BLOCK * (q4 ? HOT_XS : HOT_XR);
        }
        const dim3 ggu((unsigned)cdiv(hlit(r, 11, &bad), per), k);
        const dim3 gdn((unsigned)cdiv(hlit(r, 13, &bad), per), k);
        const size_t sgu = (size_t)hlit(r, 12, &bad) * 4, sdn = (size_t)hlit(r, 14, &bad) * 4;
        if (xr && q4) {
            k_hot_gu_xr<true><<<ggu, W, sgu, s>>>(dr, denv);
        } else if (xr) {
            k_hot_gu_xr<false><<<ggu, W, sgu, s>>>(dr, denv);
        } else if (q4) {
            k_hot_gu<true><<<ggu, W, 0, s>>>(dr, denv);
        } else {
            k_hot_gu<false><<<ggu, W, 0, s>>>(dr, denv);
        }
        k_hot_gelu<<<k, T, 0, s>>>(dr, denv);
        if (xr && q4) {
            k_hot_dn_xr<true><<<gdn, W, sdn, s>>>(dr, denv);
        } else if (xr) {
            k_hot_dn_xr<false><<<gdn, W, sdn, s>>>(dr, denv);
        } else if (q4) {
            k_hot_dn<true><<<gdn, W, 0, s>>>(dr, denv);
        } else {
            k_hot_dn<false><<<gdn, W, 0, s>>>(dr, denv);
        }
        k_hot_sum<<<dim3((unsigned)cdiv(hlit(r, 13, &bad), T), t), T, 0, s>>>(dr, denv);
        break;
    }
    case GP_F32_LINEAR:
        k_f32_linear<<<(unsigned)cdiv(hlit(r, 3, &bad), ROWS_PER_BLOCK), W, 0, s>>>(dr, denv);
        break;
    case GP_DRAFT_HEAD: {
        /* The logits of the centroids come from a GP_F32_LINEAR before it. */
        if (hlit(r, 7, &bad) > 2048) {
            bad = 1;
        }
        k_draft_top<<<1, 1024, 0, s>>>(dr, denv);
        k_draft_sel<<<(unsigned)cdiv(hlit(r, 8, &bad) * hlit(r, 9, &bad), ROWS_PER_BLOCK), W, 0,
                      s>>>(dr, denv);
        k_draft_best<<<1, 1024, 0, s>>>(dr, denv);
        break;
    }
    case GP_ARGMAX:
        k_argmax<<<1, 1024, 0, s>>>(dr, denv);
        break;
    case GP_SOFTCAP:
        k_softcap<<<(unsigned)cdiv(hlit(r, 1, &bad), T), T, 0, s>>>(dr, denv);
        break;
    case GP_COUNT:
        k_count<<<4, T, 0, s>>>(dr, denv);
        break;
    case GP_ADD_NORM: {
        int64_t rows = hlit(r, 4, &bad), cols = hlit(r, 5, &bad);
        int64_t o2 = hi(r, g->henv, 9);
        int ok = cols % 4 == 0 && cols <= 4 * AN_V * T && an_v_on();
        for (int k = 0; k < 4 && ok; ++k) {
            ok = al16(hi(r, g->henv, k));
        }
        ok = ok && al16(o2) && al16(hi(r, g->henv, 8));
        if (ok) {
            float *xs = NULL, *xsum = NULL;
            int8_t *q = cols % 32 != 0 ? NULL :
                        qx_fuse(g, r, (const void *)(intptr_t)(o2 ? o2 : hi(r, g->henv, 3)),
                                (size_t)(rows * cols), &xs, &xsum);
            k_add_norm_v<<<(unsigned)rows, T, 0, s>>>(dr, denv, q, xs, xsum);
        } else {
            k_add_norm<<<(unsigned)rows, T, 0, s>>>(dr, denv);
        }
        break;
    }
    case GP_HOT_SPLIT_MT:
        k_hot_split_mt<<<(unsigned)cdiv(hlit(r, 5, &bad), T), T, 0, s>>>(dr, denv);
        break;
    case GP_INT4_LINEAR_MT: {
        /* x, w, s, out, rows, cols, t. The record before can have written
         * the int8 x already (qx_fuse). */
        size_t m = 0;
        const float *xq = q8_gemm_input(g, r, &m);
        gemm_launch(g, r, dr, denv, 0, 1, 3, 4, 5, 6, &bad,
                    !(xq != NULL && xq == qx_src && m == qx_n));
        break;
    }
    case GP_INT4_MULTI4_MT: {
        /* x, cols, t, then (w, s, out, rows) for up to four matrices */
        size_t m = 0;
        const float *xq = q8_gemm_input(g, r, &m);
        int first = !(xq != NULL && xq == qx_src && m == qx_n);
        for (int k = 0; k < 4; ++k) {
            if (r->v[3 + 4 * k] != 0) {
                gemm_launch(g, r, dr, denv, 0, 3 + 4 * k, 5 + 4 * k, 6 + 4 * k, 1, 2, &bad,
                            first);
                first = 0;
            }
        }
        break;
    }
    case GP_GELU_MUL_ROWS: {
        int64_t n = hlit(r, 3, &bad) * hlit(r, 4, &bad);
        if (n % 4 == 0 && an_v_on() && al16(hi(r, g->henv, 0)) && al16(hi(r, g->henv, 1)) &&
            al16(hi(r, g->henv, 2))) {
            float *xs = NULL, *xsum = NULL;
            int8_t *q = qx_fuse(g, r, (const void *)(intptr_t)hi(r, g->henv, 2), (size_t)n, &xs,
                                &xsum);
            k_gelu_mul_rows_v<<<(unsigned)cdiv(n / 4, T), T, 0, s>>>(dr, denv, q, xs, xsum);
        } else {
            k_gelu_mul_rows<<<(unsigned)cdiv(n, T), T, 0, s>>>(dr, denv);
        }
        break;
    }
    case GP_ATTN_QC_MT:
        if (hlit(r, 9, &bad) > 512 || hlit(r, 9, &bad) % 16 != 0) {
            bad = 1;
        }
        if (hlit(r, 10, &bad) > MT_MAX && gg_tc && (g->tc || g->atc) &&
            (flash_qc_launch(r, dr, denv, &bad) == 0 ||
             flash_tc_launch(r, dr, denv, 0, &bad) == 0)) {
            /* the tensor cores */
        } else if (hlit(r, 10, &bad) > MT_MAX && !gg_caps.tc && f32t_on() &&
                   f32t_launch<false>(r, dr, denv, 0, 0, s, &bad) == 0) {
            /* no tensor cores (Pascal): the float32 tiles */
        } else if (hlit(r, 10, &bad) > MT_MAX && hlit(r, 9, &bad) % FD == 0) {
            k_flash_qc_mt<0><<<dim3((unsigned)hlit(r, 7, &bad),
                                    (unsigned)cdiv(hlit(r, 10, &bad), FQ)), 256, 0, s>>>(dr, denv);
        } else {
            k_attn_qc_mt<<<dim3((unsigned)hlit(r, 7, &bad),
                                (unsigned)cdiv(hlit(r, 10, &bad), QT)), QT * 16, 0, s>>>(dr, denv);
        }
        break;
    case GP_ROUTER_MT: {
        int64_t t = hlit(r, 11, &bad), ex = hlit(r, 5, &bad);
        k_router_norm_mt<<<(unsigned)t, T, 0, s>>>(dr, denv);
        if (t <= MT_MAX) {
            k_router_logits_mt<<<dim3((unsigned)cdiv(ex, ROWS_PER_BLOCK), (unsigned)t), W, 0, s>>>(
                dr, denv);
        } else {
            k_gemm<1><<<dim3((unsigned)cdiv(ex, GN), (unsigned)cdiv(t, GM)), 256, 0, s>>>(
                (const float *)(intptr_t)r->v[12], (const void *)(intptr_t)r->v[2],
                (float *)(intptr_t)r->v[13], (int)t, (int)ex, (int)hlit(r, 4, &bad));
        }
        k_router_top_mt<<<(unsigned)t, 32, 0, s>>>(dr, denv);
        break;
    }
    case GP_MOE_GPU: {
        /* The pointers of the weights and of the scratch are literals. */
        int64_t t = hlit(r, 3, &bad), k = hlit(r, 4, &bad), pairs = t * k;
        int gu_rows = (int)hlit(r, 7, &bad), cols = (int)hlit(r, 8, &bad);
        int dn_rows = (int)hlit(r, 9, &bad), inner = (int)hlit(r, 10, &bad);
        unsigned max_tiles = (unsigned)(cdiv(pairs, GM) + 128);
        const int64_t *gu = (const int64_t *)(intptr_t)hlit(r, 21, &bad);
        const int64_t *dn = (const int64_t *)(intptr_t)hlit(r, 22, &bad);
        const float *h = (const float *)(intptr_t)hlit(r, 0, &bad);
        float *act = (float *)(intptr_t)hlit(r, 17, &bad);
        float *act2 = (float *)(intptr_t)hlit(r, 18, &bad);
        float *de = (float *)(intptr_t)hlit(r, 19, &bad);
        /* operand 23 (or none, 0): win, the pairs of a window (models/gemma4/gpu.py MOE_WIN, the KQ_Q4X
         * experts; group.cu k_moe_order): act, act2 and de hold one window's pairs (win + GM rows), and each
         * window's outputs go into the tokens' rows after it */
        const int64_t win = r->tag[23] != GP_T_NONE ? hlit(r, 23, &bad) : 0;
        const int nw = win > 0 && win < pairs ? (int)cdiv(pairs, win) : 1;
        if (nw > 1 && hlit(r, 5, &bad) != 1) {
            snprintf(gg_error, sizeof(gg_error), "GP_MOE_GPU: a window of the pairs needs the KQ_Q4X experts");
            return -1;
        }
        k_moe_sort<<<1, 1024, 0, s>>>(dr, denv);
        if (nw > 1) {
            k_moe_order<<<MOE_EXPERTS_MAX, 256, 0, s>>>(dr, denv);
        } else {
            k_moe_tiles<<<1, 1, 0, s>>>(dr, denv);
        }
        if (hlit(r, 5, &bad) == 1) {
            /* KQ_Q4X experts: int8 or int16 x (below) on the tensor cores (k_moe_gemm_q4x), or on dp4a
             * (the flag tc of the program is about the float16 products of the other layout) */
            int kd = !kt_on() && kt_dp4a_on();      /* Pascal: the tiles on dp4a */
            /* with windows the int8 rows of a window's act2 go after those of h (h is quantized once) */
            const size_t ho = nw > 1 ? (size_t)t * cols : 0;
            const size_t an = (size_t)(nw > 1 && win + GM < pairs ? win + GM : pairs) * inner;
            if (!((kt_on() || kd) && gu_rows % KT_BN == 0 && dn_rows % KT_BN == 0 &&
                  cols % 32 == 0 && inner % 32 == 0 && (size_t)t * cols <= g->kqx_n &&
                  ho + an <= g->kqx_n)) {
                snprintf(gg_error, sizeof(gg_error),
                         "GP_MOE_GPU with KQ_Q4X needs the tensor cores or dp4a (kt %d, rows %d %d, "
                         "x %zu %zu of %zu)", kt_on(), gu_rows, dn_rows, (size_t)(t * cols),
                         ho + an, g->kqx_n);
                return -1;
            }
            float *xs = (float *)(g->kqx + g->kqx_n), *xsum = xs + g->kqx_n / 32;
            /* x as int16 (two int8 planes, q = 128 hi + lo: k_quant_x2) unless the program asks for int8
             * (i8 1): KQ_Q4X has no float32 product, and a program of float32 products (i8 0, the 26B)
             * takes the nearest form (RECLANK_GPU_Q4X_X2=0: int8). The 26B's experts on int8 x (and the CPU's
             * pairs: gpu.py MIX_X16) gave the last token of a prompt of 1024 KL 0.049 to the float32 experts
             * on the Quadro P1000, int16 0.006; its prompt of 2048 151 -> 131 tok/s (AVX2, 4 threads). The
             * RTX 3060: 613 tok/s at 1024, against 510 for the float32 products of the Q4_0 experts */
            const int x2 = g->i8 == 2 || (g->i8 == 0 && q4x_x2_on());
            /* (the int16 form: the lo plane; kd: the tiles on dp4a, else the tensor cores) */
            int8_t *lo = x2 ? kt_lo(g) : NULL;
            const size_t sm = x2 ? KT_SMEM_X2(64, 2) : KT_SMEM(64, 3);
            const dim3 ggu((unsigned)(gu_rows / KT_BN), max_tiles), gdn((unsigned)(dn_rows / KT_BN), max_tiles);
            if (!kd) {
                kt_attr();
            }
            if (x2) {
                kt_quant_x2(g, h, (size_t)(t * cols));
            } else {
                kt_quant(g, h, (size_t)(t * cols));
            }
            for (int w = 0; w < nw; ++w) {
                const int64_t w0 = (int64_t)w * win, wn = nw > 1 ? (pairs - w0 < win ? pairs - w0 : win) : pairs;
                if (nw > 1) {
                    k_moe_tiles_w<<<1, 1, 0, s>>>(dr, denv, (int)w0, (int)(w0 + wn));
                }
                /* the products index act and de by the pairs' sorted places: a window's rows from w0 */
                float *aw = act - w0 * gu_rows, *dw = de - w0 * dn_rows;
                if (kd && x2) {
                    k_moe_gemm_q4x_dp4a<1><<<ggu, 256, 0, s>>>(dr, denv, g->kqx, xs, xsum, 1, gu, gu_rows, cols, aw,
                                                               lo);
                } else if (kd) {
                    k_moe_gemm_q4x_dp4a<0><<<ggu, 256, 0, s>>>(dr, denv, g->kqx, xs, xsum, 1, gu, gu_rows, cols, aw,
                                                               NULL);
                } else if (x2) {
                    k_moe_gemm_q4x<1><<<ggu, 256, sm, s>>>(dr, denv, g->kqx, xs, xsum, 1, gu, gu_rows, cols, aw, lo);
                } else {
                    k_moe_gemm_q4x<0><<<ggu, 256, sm, s>>>(dr, denv, g->kqx, xs, xsum, 1, gu, gu_rows, cols, aw,
                                                           NULL);
                }
                if (nw > 1) {
                    k_moe_gelu_w<<<(unsigned)cdiv(wn * inner, T), T, 0, s>>>(dr, denv, (int)w0, (int)wn);
                } else {
                    k_moe_gelu<<<(unsigned)cdiv(pairs * inner, T), T, 0, s>>>(dr, denv);
                }
                /* act2 (the window's rows) into the scratch at ho */
                int8_t *aq = g->kqx + ho, *al = x2 ? lo + ho : NULL;
                float *as = xs + ho / 32, *asum = xsum + ho / 32;
                const size_t n2 = (size_t)wn * inner;
                if (ho == 0 && x2) {
                    kt_quant_x2(g, act2, n2);
                } else if (ho == 0) {
                    kt_quant(g, act2, n2);
                } else if (x2) {
                    k_quant_x2<<<(unsigned)cdiv((int64_t)(n2 / 32) * 8, 256), 256, 0, s>>>(act2, aq, al, as, asum,
                                                                                         n2 / 32);
                } else {
                    k_kq_quant_x<<<(unsigned)cdiv((int64_t)(n2 / 32) * 8, 256), 256, 0, s>>>(act2, aq, as, asum,
                                                                                           n2 / 32);
                }
                const size_t ab = (size_t)w0 * inner;
                if (kd) {
                    if (x2) {
                        k_moe_gemm_q4x_dp4a<1><<<gdn, 256, 0, s>>>(dr, denv, aq - ab, as - ab / 32, asum - ab / 32, 0,
                                                                   dn, dn_rows, inner, dw, al - ab);
                    } else {
                        k_moe_gemm_q4x_dp4a<0><<<gdn, 256, 0, s>>>(dr, denv, aq - ab, as - ab / 32, asum - ab / 32, 0,
                                                                   dn, dn_rows, inner, dw, NULL);
                    }
                } else if (x2) {
                    k_moe_gemm_q4x<1><<<gdn, 256, sm, s>>>(dr, denv, aq - ab, as - ab / 32, asum - ab / 32, 0, dn,
                                                           dn_rows, inner, dw, al - ab);
                } else {
                    k_moe_gemm_q4x<0><<<gdn, 256, sm, s>>>(dr, denv, aq - ab, as - ab / 32, asum - ab / 32, 0, dn,
                                                           dn_rows, inner, dw, NULL);
                }
                if (nw > 1) {
                    k_moe_sum_w<<<(unsigned)cdiv(t * dn_rows / 4, T), T, 0, s>>>(dr, denv, (int)w0, (int)(w0 + wn),
                                                                           w == 0);
                }
            }
        } else if (gg_tc && g->tc && cols % TK == 0 && inner % TK == 0 &&
            (size_t)t * cols <= g->xh_n && (size_t)pairs * inner <= g->xh_n) {
            size_t n1 = (size_t)t * cols, n2 = (size_t)pairs * inner;
            k_to_half<<<(unsigned)cdiv((int64_t)n1 / 4 + 1, 256), 256, 0, s>>>(h, g->xh, n1);
            k_moe_gemm_tc<<<dim3((unsigned)cdiv(gu_rows, TN), max_tiles), 128, 0, s>>>(
                dr, denv, g->xh, 1, gu, gu_rows, cols, act);
            k_moe_gelu<<<(unsigned)cdiv(pairs * inner, T), T, 0, s>>>(dr, denv);
            k_to_half<<<(unsigned)cdiv((int64_t)n2 / 4 + 1, 256), 256, 0, s>>>(act2, g->xh, n2);
            k_moe_gemm_tc<<<dim3((unsigned)cdiv(dn_rows, TN), max_tiles), 128, 0, s>>>(
                dr, denv, g->xh, 0, dn, dn_rows, inner, de);
        } else if (!kt_on() && kt_dp4a_on() && moe_q40_mode() > 0 && cols % 32 == 0 && inner % 32 == 0 &&
                   (size_t)t * cols <= g->kqx_n && (size_t)pairs * inner <= g->kqx_n &&
                   (moe_q40_mode() == 1 || g->kqx_lo)) {
            /* Pascal: the int4 experts on dp4a (k_moe_gemm_q40_dp4a), x in the
             * int16 form (x2) or int8 */
            float *xs = (float *)(g->kqx + g->kqx_n), *xsum = xs + g->kqx_n / 32;
            const int x2 = moe_q40_mode() == 2;
            dim3 ggu((unsigned)cdiv(gu_rows, KT_BN), max_tiles), gdn((unsigned)cdiv(dn_rows, KT_BN), max_tiles);
            if (x2 && q40_tile_on()) {
                /* the tile of its own (k_moe_q40_x2): the bits of kt_tile_dp4a */
                kt_quant_x2(g, h, (size_t)(t * cols));
                k_moe_q40_x2<<<ggu, 256, 0, s>>>(dr, denv, g->kqx, xs, 1, gu, gu_rows, cols, act, kt_lo(g));
            } else if (x2) {
                kt_quant_x2(g, h, (size_t)(t * cols));
                k_moe_gemm_q40_dp4a<1><<<ggu, 256, 0, s>>>(dr, denv, g->kqx, xs, xsum, 1, gu, gu_rows, cols, act,
                                                           kt_lo(g));
            } else {
                kt_quant(g, h, (size_t)(t * cols));
                k_moe_gemm_q40_dp4a<0><<<ggu, 256, 0, s>>>(dr, denv, g->kqx, xs, xsum, 1, gu, gu_rows, cols, act,
                                                           NULL);
            }
            k_moe_gelu<<<(unsigned)cdiv(pairs * inner, T), T, 0, s>>>(dr, denv);
            if (x2 && q40_tile_on()) {
                kt_quant_x2(g, act2, (size_t)(pairs * inner));
                k_moe_q40_x2<<<gdn, 256, 0, s>>>(dr, denv, g->kqx, xs, 0, dn, dn_rows, inner, de, kt_lo(g));
            } else if (x2) {
                kt_quant_x2(g, act2, (size_t)(pairs * inner));
                k_moe_gemm_q40_dp4a<1><<<gdn, 256, 0, s>>>(dr, denv, g->kqx, xs, xsum, 0, dn, dn_rows, inner, de,
                                                           kt_lo(g));
            } else {
                kt_quant(g, act2, (size_t)(pairs * inner));
                k_moe_gemm_q40_dp4a<0><<<gdn, 256, 0, s>>>(dr, denv, g->kqx, xs, xsum, 0, dn, dn_rows, inner, de,
                                                           NULL);
            }
        } else if (gemm8_on() && cols % 32 == 0 && inner % 32 == 0) {
            /* no int8 products (Maxwell): the float tile of k_gemm8; an expert's last tile of at most 32 pairs
             * in the tile of 32 (k_moe_gemm8<32>; the same bits) */
            const dim3 ggu((unsigned)cdiv(gu_rows, G8_B), max_tiles), gdn((unsigned)cdiv(dn_rows, G8_B), max_tiles);
            k_moe_gemm8<GM, true><<<ggu, 256, 0, s>>>(dr, denv, h, 1, gu, gu_rows, cols, act);
            k_moe_gemm8<32><<<ggu, 256, 0, s>>>(dr, denv, h, 1, gu, gu_rows, cols, act);
            k_moe_gelu<<<(unsigned)cdiv(pairs * inner, T), T, 0, s>>>(dr, denv);
            k_moe_gemm8<GM, true><<<gdn, 256, 0, s>>>(dr, denv, act2, 0, dn, dn_rows, inner, de);
            k_moe_gemm8<32><<<gdn, 256, 0, s>>>(dr, denv, act2, 0, dn, dn_rows, inner, de);
        } else {
            k_moe_gemm<<<dim3((unsigned)cdiv(gu_rows, GN), max_tiles), 256, 0, s>>>(
                dr, denv, h, 1, gu, gu_rows, cols, act);
            k_moe_gelu<<<(unsigned)cdiv(pairs * inner, T), T, 0, s>>>(dr, denv);
            k_moe_gemm<<<dim3((unsigned)cdiv(dn_rows, GN), max_tiles), 256, 0, s>>>(
                dr, denv, act2, 0, dn, dn_rows, inner, de);
        }
        if (nw == 1) {
            k_moe_sum<<<(unsigned)cdiv(t * dn_rows, T), T, 0, s>>>(dr, denv);
        }
        break;
    }
    case GP_ROUTER:
        k_router_norm<<<1, T, 0, s>>>(dr, denv);
        k_router_logits<<<(unsigned)cdiv(hlit(r, 5, &bad), ROWS_PER_BLOCK), W, 0, s>>>(
            dr, denv);
        k_router_top<<<1, 32, 0, s>>>(dr, denv);
        break;
    case GP_KQ_QUANT:
        /* The GPU products read the float rows (operand 3 of GP_KQ_LINEAR). */
        return 0;
    case GP_KQ_LINEAR:
        if (hlit(r, 5, &bad) == KQ_F20) {
            /* F20 rows (the float32 dense matrices of an NVFP4 Qwen3.6: gpu35 QwenGPU.dense; kernels/enc) */
            if (bad || kq_f20_linear((const float *)(intptr_t)hi(r, g->henv, 3),
                                     (const uint8_t *)(intptr_t)hi(r, g->henv, 4), (int)hlit(r, 6, &bad),
                                     (int)hlit(r, 7, &bad), (int)hlit(r, 8, &bad),
                                     (float *)(intptr_t)hi(r, g->henv, 9), s) != 0) {
                bad = 1;
            }
            break;
        }
        if (hlit(r, 5, &bad) == KQ_MXF8) {
            /* an MXFP8 matrix of FP4-Local (kernels/quant/mxf8.cu): x in bfloat16, out rounded; operand 10 (or
             * none): a factor of every output (Super's FP8 tensor scale, the GP_MUL after it folded in) */
            const float sc = r->tag[10] != GP_T_NONE ? hlitf(r, 10, &bad) : 1.f;
            if (bad || mxf8_linear_launch((const float *)(intptr_t)hi(r, g->henv, 3),
                                          (const uint8_t *)(intptr_t)hi(r, g->henv, 4), (int)hlit(r, 6, &bad),
                                          (int)hlit(r, 7, &bad), (int)hlit(r, 8, &bad),
                                          (float *)(intptr_t)hi(r, g->henv, 9), sc, g->w16, g->w16_n,
                                          (uint16_t *)g->xh, g->xh_n, s, dr, denv) != 0) {
                bad = 1;
            }
            break;
        }
        if (hlit(r, 5, &bad) == KQ_NV4 && !bad &&
            nv4_linear_launch((const float *)(intptr_t)hi(r, g->henv, 3), (const uint8_t *)(intptr_t)hi(r, g->henv, 4),
                              (int)hlit(r, 6, &bad), (int)hlit(r, 7, &bad), (int)hlit(r, 8, &bad),
                              (float *)(intptr_t)hi(r, g->henv, 9), s, dr, denv) == 0) {
            /* NVFP4 rows of a step or a few tokens (kernels/quant/nv4.cu: FP4-Local's MTP head) */
            break;
        }
        if (hlit(r, 5, &bad) == KQ_Q8_R && !i8x_on() && !bad &&
            q8r_linear_launch((const float *)(intptr_t)hi(r, g->henv, 3), (const uint8_t *)(intptr_t)hi(r, g->henv, 4),
                              (int)hlit(r, 6, &bad), (int)hlit(r, 7, &bad), (int)hlit(r, 8, &bad),
                              (float *)(intptr_t)hi(r, g->henv, 9), s) == 0) {
            /* KQ_Q8_R rows of a step or a few tokens on float x (no dp4a: Nemotron's Q8_0 matrices on
             * Maxwell; kernels/quant/q8r_f32.cu) */
            break;
        }
        if (hlit(r, 8, &bad) > MT_MAX && hlit(r, 5, &bad) == KQ_BF12 && !gg_caps.tc && !bad) {
            /* the records after it of the same kind too, one launch (gemmf_batch: a visit's q, rel, sink, gate, k,
             * v; the message gates' downs, their forgets and gains) */
            kf_batch bt;
            const int nb = gemmf_batch(g, r, &bt);
            if (nb >= 2 && kq_gemm_f_batch(KQ_BF12, bt, (int)hlit(r, 8, &bad), s) == 0) {
                gg_skip = r + nb - 1;
                break;
            }
        }
        if (hlit(r, 8, &bad) > MT_MAX && (!gg_caps.dp4a || (hlit(r, 5, &bad) == KQ_BF12 && !gg_caps.tc)) &&
            !bad && kq_gemm_f_launch((int)hlit(r, 5, &bad), (const float *)(intptr_t)hi(r, g->henv, 3),
                             (const uint8_t *)(intptr_t)hi(r, g->henv, 4),
                             kq_row_bytes((int)hlit(r, 5, &bad), (int)hlit(r, 7, &bad)), (int)hlit(r, 6, &bad),
                             (int)hlit(r, 7, &bad), (int)hlit(r, 8, &bad), (float *)(intptr_t)hi(r, g->henv, 9), s) == 0) {
            /* a large group in float32 without dp4a (Maxwell: Nemotron's KQ_NV4, KQ_IQ2R, KQ_Q8_R rows;
             * kernels/quant/gemm_f32.cu), and KQ_BF12 rows without the tensor cores (Pascal: the Gemma 4
             * 12B's BF12 file); other types k_kq_gemm below */
            break;
        }
        if (hlit(r, 5, &bad) == KQ_IQ2R && hlit(r, 8, &bad) <= MT_MAX && hlit(r, 7, &bad) % 256 == 0) {
            /* KQ_IQ2R rows of a few tokens on float x (Nemotron's shared experts where NmEmit.linear does not
             * take them: no dp4a; kernels/nemotron/iq2_f32.cu), 8 tokens a pass at most */
            const int64_t t = hlit(r, 8, &bad);
            const unsigned gb = (unsigned)cdiv(hlit(r, 6, &bad), 16);
            if (t <= 1) {
                k_nm_q2_lin_f<1><<<gb, 256, 0, s>>>(dr, denv);
            } else if (t <= 2) {
                k_nm_q2_lin_f<2><<<gb, 256, 0, s>>>(dr, denv);
            } else if (t <= 4) {
                k_nm_q2_lin_f<4><<<gb, 256, 0, s>>>(dr, denv);
            } else {
                k_nm_q2_lin_f<8><<<gb, 256, 0, s>>>(dr, denv);
            }
            break;
        }
        if ((kq_pr_type((int)hlit(r, 5, &bad)) ||
             (pr_all_on() && kq_pr_mv_type((int)hlit(r, 5, &bad)) && hlit(r, 5, &bad) != KQ_F32)) &&
            hlit(r, 8, &bad) <= MT_MAX && i8x_on() && pr_mv_on() &&
            hlit(r, 7, &bad) % 256 == 0 && (size_t)(hlit(r, 8, &bad) * hlit(r, 7, &bad)) <= g->kqx_n && !bad) {
            /* pr_fmt.cuh's rows (the i-quants of a GPU without the tensor cores: Qwen3.8-27B on Pascal) of a step
             * or a small group: k_pr_mv */
            const size_t n = (size_t)(hlit(r, 8, &bad) * hlit(r, 7, &bad));
            const float *x = (const float *)(intptr_t)hi(r, g->henv, 3);
            if (x != qx_src || n != qx_n) {
                kt_quant(g, x, n, dr, denv, 3);
            }
            pr_mv_launch((const uint8_t *)(intptr_t)hi(r, g->henv, 4), (int)hlit(r, 5, &bad), (int)hlit(r, 6, &bad),
                         (int)hlit(r, 7, &bad), hlit(r, 8, &bad), x, g->kqx, g->kqx_n,
                         (float *)(intptr_t)hi(r, g->henv, 9), s);
            break;
        }
        if ((kq_pr_type((int)hlit(r, 5, &bad)) ||
             (pr_all_on() && kq_pr_mv_type((int)hlit(r, 5, &bad)) && hlit(r, 5, &bad) != KQ_F32)) &&
            hlit(r, 8, &bad) > MT_MAX && pr_gemm_on() && hlit(r, 7, &bad) % 256 == 0 && i8x_on() &&
            (size_t)(hlit(r, 8, &bad) * hlit(r, 7, &bad)) <= g->kqx_n && !bad) {
            /* a prompt's group on pr_fmt.cuh's rows (and with RECLANK_GPU_PR_ALL the model's Q4_K / Q5_K / Q6_K /
             * Q8_R): k_pr_gemm (kernels/quant/pr_mv.cuh; the dp4a tiles took the ggml blocks at 60 tok/s for
             * the 27B on a P6000) */
            const int64_t t = hlit(r, 8, &bad), cols = hlit(r, 7, &bad);
            kt_quant(g, (const float *)(intptr_t)hi(r, g->henv, 3), (size_t)(t * cols), dr, denv, 3);
            pr_gemm_launch((const uint8_t *)(intptr_t)hi(r, g->henv, 4), (int)hlit(r, 5, &bad), (int)hlit(r, 6, &bad),
                           (int)cols, t, g->kqx, g->kqx_n, (float *)(intptr_t)hi(r, g->henv, 9), s);
            break;
        }
        if (kq_e3_k((int)hlit(r, 5, &bad))) {
            /* an EXL3 MUL1 matrix (kernels/quant/exl3.cu): x is operand 3 */
            int64_t t = hlit(r, 8, &bad), cols = hlit(r, 7, &bad), rows = hlit(r, 6, &bad);
            if (bad || e3_linear_launch((const uint8_t *)(intptr_t)hi(r, g->henv, 4),
                                        kq_e3_k((int)hlit(r, 5, &bad)), (int)rows, (int)cols,
                                        (const float *)(intptr_t)hi(r, g->henv, 3), (size_t)cols, t,
                                        (float *)(intptr_t)hi(r, g->henv, 9), (size_t)rows, g->e3, g->e3_n,
                                        0.f, s, g->tc) != 0) {
                bad = 1;
            }
            break;
        }
        if (hlit(r, 8, &bad) > MT_MAX && kt_on() && g->tc &&
            kt_dense((int)hlit(r, 5, &bad)) >= 0 && hlit(r, 7, &bad) % KT_K == 0 &&
            (size_t)hlit(r, 8, &bad) * hlit(r, 7, &bad) <= g->kqx_n) {
            /* The operand x (3) is a device address in the record on the device;
             * the host copy of the record has it too. */
            int64_t t = hlit(r, 8, &bad), cols = hlit(r, 7, &bad), rows = hlit(r, 6, &bad);
            kt_attr();
            kt_quant(g, (const float *)(intptr_t)hi(r, g->henv, 3), (size_t)(t * cols), dr, denv, 3);
            float *xs = (float *)(g->kqx + g->kqx_n);
            dim3 gr((unsigned)cdiv(t, 128), (unsigned)cdiv(rows, KT_BN));
            int f = kt_dense((int)hlit(r, 5, &bad));
            if (f == KT_Q4K) {
                k_kq_tc<KT_Q4K><<<gr, 256, KT_SMEM(128, 2), s>>>(dr, denv, g->kqx, xs, xs + g->kqx_n / 32);
            } else if (f == KD_Q5K) {
                k_kq_tc<KD_Q5K><<<gr, 256, KT_SMEM(128, 2), s>>>(dr, denv, g->kqx, xs, xs + g->kqx_n / 32);
            } else if (f == KT_IQ4XS) {
                k_kq_tc<KT_IQ4XS><<<gr, 256, KT_SMEM(128, 2), s>>>(dr, denv, g->kqx, xs, xs + g->kqx_n / 32);
            } else if (f == KT_IQ4NL) {
                k_kq_tc<KT_IQ4NL><<<gr, 256, KT_SMEM(128, 2), s>>>(dr, denv, g->kqx, xs, xs + g->kqx_n / 32);
            } else if (f == KT_Q3K) {
                k_kq_tc<KT_Q3K><<<gr, 256, KT_SMEM(128, 2), s>>>(dr, denv, g->kqx, xs, xs + g->kqx_n / 32);
            } else if (f == KT_IQ3S) {
                k_kq_tc<KT_IQ3S><<<gr, 256, KT_SMEM(128, 2), s>>>(dr, denv, g->kqx, xs, xs + g->kqx_n / 32);
            } else if (f == KT_IQ3XXS) {
                k_kq_tc<KT_IQ3XXS><<<gr, 256, KT_SMEM(128, 2), s>>>(dr, denv, g->kqx, xs, xs + g->kqx_n / 32);
            } else if (f == KT_IQ2XXS) {
                k_kq_tc<KT_IQ2XXS><<<gr, 256, KT_SMEM(128, 2), s>>>(dr, denv, g->kqx, xs, xs + g->kqx_n / 32);
            } else if (f == KT_IQ2XS) {
                k_kq_tc<KT_IQ2XS><<<gr, 256, KT_SMEM(128, 2), s>>>(dr, denv, g->kqx, xs, xs + g->kqx_n / 32);
            } else if (f == KT_IQ2S) {
                k_kq_tc<KT_IQ2S><<<gr, 256, KT_SMEM(128, 2), s>>>(dr, denv, g->kqx, xs, xs + g->kqx_n / 32);
            } else if (f == KT_IQ1S) {
                k_kq_tc<KT_IQ1S><<<gr, 256, KT_SMEM(128, 2), s>>>(dr, denv, g->kqx, xs, xs + g->kqx_n / 32);
            } else if (f == KT_IQ1M) {
                k_kq_tc<KT_IQ1M><<<gr, 256, KT_SMEM(128, 2), s>>>(dr, denv, g->kqx, xs, xs + g->kqx_n / 32);
            } else if (f == KT_Q6K) {
                k_kq_tc<KT_Q6K><<<gr, 256, KT_SMEM(128, 2), s>>>(dr, denv, g->kqx, xs, xs + g->kqx_n / 32);
            } else {
                k_kq_tc<KT_Q8R><<<gr, 256, KT_SMEM(128, 2), s>>>(dr, denv, g->kqx, xs, xs + g->kqx_n / 32);
            }
        } else if (hlit(r, 8, &bad) > MT_MAX && hlit(r, 5, &bad) == KQ_BF12 && bf16_tc_on() &&
                   hlit(r, 7, &bad) % 32 == 0 &&
                   (bf12_fused_on() || (g->w16 != NULL && (size_t)hlit(r, 7, &bad) <= g->w16_n)) &&
                   (size_t)hlit(r, 8, &bad) * hlit(r, 7, &bad) * (bf16_tc_on() != 8 ? 2 : 1) <= g->xh_n) {
            /* BF12 rows on the tensor cores: chunks of bfloat16 rows (gg_gemm_bf12); few tokens of a
             * program that asks: the split products (gg_gemm_bf12_sk) */
            int64_t t = hlit(r, 8, &bad), cols = hlit(r, 7, &bad), rows = hlit(r, 6, &bad);
            const int S = g->sk && bf16_tc_on() == 1 && bf12_sk_ok((int)t, (int)cols)
                              ? bf16_sk_splits((int)t, (int)rows, (int)cols) : 0;
            if (S == 1 || (S > 1 && g->skp != NULL && (size_t)S * t * rows <= g->skp_n)) {
                gg_gemm_bf12_sk((const float *)(intptr_t)hi(r, g->henv, 3), (size_t)cols,
                                (const uint8_t *)(intptr_t)hi(r, g->henv, 4),
                                (float *)(intptr_t)hi(r, g->henv, 9), (size_t)rows, (int)t, (int)rows, (int)cols,
                                (uint16_t *)g->xh, g->skp, s, g->x1);
            } else {
                gg_gemm_bf12((const float *)(intptr_t)hi(r, g->henv, 3), (size_t)cols, NULL,
                             (const uint8_t *)(intptr_t)hi(r, g->henv, 4),
                             (float *)(intptr_t)hi(r, g->henv, 9), (size_t)rows, NULL, (int)t, (int)rows,
                             (int)cols, (uint16_t *)g->xh, g->w16, g->w16_n, s, g->x1);
            }
        } else if (hlit(r, 8, &bad) > MT_MAX && hlit(r, 5, &bad) == KQ_BF16 && bf16_tc_on() &&
                   hlit(r, 7, &bad) % 8 == 0 &&
                   (size_t)hlit(r, 8, &bad) * hlit(r, 7, &bad) * (bf16_tc_on() != 8 ? 2 : 1) <= g->xh_n) {
            /* bfloat16 rows on the tensor cores (k_gemm_bf16_tc), x to bfloat16 in
             * the scratch xh; few tokens of a program that asks: in parts of the columns */
            int64_t t = hlit(r, 8, &bad), cols = hlit(r, 7, &bad), rows = hlit(r, 6, &bad);
            const int S = g->sk && bf16_tc_on() == 1 ? bf16_sk_splits((int)t, (int)rows, (int)cols) : 1;
            /* (one part: k_bf16_skinny or the tiles write out directly) */
            const int skinny = g->sk && bf16_tc_on() == 1 && t <= BF_SK_TMAX && cols % 32 == 0;
            if ((S > 1 && g->skp != NULL && (size_t)S * t * rows <= g->skp_n) || (S == 1 && skinny)) {
                gg_gemm_bf16_sk((const float *)(intptr_t)hi(r, g->henv, 3), (size_t)cols, NULL,
                                (const uint16_t *)(intptr_t)hi(r, g->henv, 4),
                                (float *)(intptr_t)hi(r, g->henv, 9), (size_t)rows, NULL, (int)t, (int)rows,
                                (int)cols, (uint16_t *)g->xh, g->skp, S, s, g->x1);
            } else {
                gg_gemm_bf16((const float *)(intptr_t)hi(r, g->henv, 3), (size_t)cols, NULL,
                             (const uint16_t *)(intptr_t)hi(r, g->henv, 4),
                             (float *)(intptr_t)hi(r, g->henv, 9), (size_t)rows, NULL, (int)t, (int)rows,
                             (int)cols, (uint16_t *)g->xh, s);
            }
        } else if (hlit(r, 8, &bad) > MT_MAX && kt_dp4a_on() && g->tcreq &&
                   kd_dense_format((int)hlit(r, 5, &bad)) >= 0 && hlit(r, 7, &bad) % KT_K == 0 &&
                   (kd_dense_format((int)hlit(r, 5, &bad)) != KT_NVX || hlit(r, 6, &bad) % 16 == 0) &&
                   (size_t)hlit(r, 8, &bad) * hlit(r, 7, &bad) <= g->kqx_n) {
            /* no tensor cores (Pascal): the int8 tiles on dp4a */
            int64_t t = hlit(r, 8, &bad), cols = hlit(r, 7, &bad), rows = hlit(r, 6, &bad);
            const float *x = (const float *)(intptr_t)hi(r, g->henv, 3);
            float *xs = (float *)(g->kqx + g->kqx_n), *xsum = xs + g->kqx_n / 32;
            const int x2 = kq_x2_on();
            const int8_t *xl = x2 ? kt_lo(g) : NULL;
            if (x2) {
                kt_quant_x2(g, x, (size_t)(t * cols), dr, denv, 3);
            } else {
                kt_quant(g, x, (size_t)(t * cols), dr, denv, 3);
            }
            dim3 gr((unsigned)cdiv(t, KD_BM), (unsigned)cdiv(rows, KT_BN));
            int f = kd_dense_format((int)hlit(r, 5, &bad));
            if (x2) {
                KD_SWITCH_DENSE(f, k_kq_dp4a, 1, gr, 0, xl);
            } else {
                KD_SWITCH_DENSE(f, k_kq_dp4a, 0, gr, 0, xl);
            }
        } else if (hlit(r, 8, &bad) > MT_MAX) {
            /* (bfloat16 rows: cols a multiple of 8, a VAE's conv_in of 16 channels by 3 x 3 on Pascal) */
            if (hlit(r, 7, &bad) % KG_K != 0 && !(hlit(r, 5, &bad) == KQ_BF16 && hlit(r, 7, &bad) % 8 == 0)) {
                bad = 1;
            }
            k_kq_gemm<<<dim3((unsigned)cdiv(hlit(r, 6, &bad), KG_B),
                             (unsigned)cdiv(hlit(r, 8, &bad), KG_B)), 256, 0, s>>>(dr, denv);
        } else if (kq_i8_type((int)hlit(r, 5, &bad)) && i8x_on() && hlit(r, 7, &bad) % 32 == 0 &&
                   (size_t)(hlit(r, 8, &bad) * hlit(r, 7, &bad)) <= g->kqx_n) {
            size_t n = (size_t)(hlit(r, 8, &bad) * hlit(r, 7, &bad));
            const float *x = (const float *)(intptr_t)hi(r, g->henv, 3);
            if (x != qx_src || n != qx_n) {
                kt_quant(g, x, n, dr, denv, 3);
            }
            dim3 gr((unsigned)cdiv(hlit(r, 6, &bad), KQ_RPB));
            const float *xs = (const float *)(g->kqx + g->kqx_n);
            /* A step keeps the registers of one token (NT 1). For a group,
             * one kernel with the counts 1 to KQ_NT (NT 0) was faster on the
             * E4B than a kernel for each count: a down matrix of 3 tokens took
             * 0.066 ms, not 0.103 ms. The terms of a token are the same. */
            int q40 = hlit(r, 5, &bad) == KQ_Q4_0, q80 = hlit(r, 5, &bad) == KQ_Q8_0;
            int64_t tg = hlit(r, 8, &bad);
            if (tg <= KQ_G8 && kq_ft_type((int)hlit(r, 5, &bad))) {
                /* one type (k_kq_ft) */
                kq_ft_launch((int)hlit(r, 5, &bad), tg, hlit(r, 6, &bad), s, dr, denv, g->kqx, xs, -1);
            } else if (tg <= 1) {
                if (q40) {
                    k_kq_linear_i8<1, KQ_Q4_0><<<gr, 32 * KQ_RPB, 0, s>>>(dr, denv, g->kqx, xs);
                } else if (q80) {
                    /* (Q8_0 fixed too: the general form's 180 registers left 2 blocks an SM; Nemotron's latent
                     * projections, attention and head of a step) */
                    k_kq_linear_i8<1, KQ_Q8_0><<<gr, 32 * KQ_RPB, 0, s>>>(dr, denv, g->kqx, xs);
                } else {
                    k_kq_linear_i8<1><<<gr, 32 * KQ_RPB, 0, s>>>(dr, denv, g->kqx, xs);
                }
            } else if (q40 && kq_r2(tg, hlit(r, 6, &bad))) {
                /* two rows a warp (k_kq_linear_i8x2) */
                dim3 g2((unsigned)cdiv(hlit(r, 6, &bad), 2 * KQ_RPB));
                if (tg >= KQ_NT && tg <= KQ_G8) {
                    k_kq_linear_i8x2<KQ_G8><<<g2, 32 * KQ_RPB, 0, s>>>(dr, denv, g->kqx, xs);
                } else {
                    k_kq_linear_i8x2<0><<<g2, 32 * KQ_RPB, 0, s>>>(dr, denv, g->kqx, xs);
                }
            } else if (tg > KQ_NT && tg <= KQ_G8) {
                /* 5 to 8 tokens in one part (KQ_G8) */
                if (q40) {
                    k_kq_linear_i8<KQ_G8, KQ_Q4_0><<<gr, 32 * KQ_RPB, 0, s>>>(dr, denv, g->kqx, xs);
                } else {
                    k_kq_linear_i8<KQ_G8><<<gr, 32 * KQ_RPB, 0, s>>>(dr, denv, g->kqx, xs);
                }
            } else if (q40) {
                k_kq_linear_i8<0, KQ_Q4_0><<<gr, 32 * KQ_RPB, 0, s>>>(dr, denv, g->kqx, xs);
            } else {
                k_kq_linear_i8<0><<<gr, 32 * KQ_RPB, 0, s>>>(dr, denv, g->kqx, xs);
            }
        } else if (bt_on() && hlit(r, 8, &bad) <= 8 &&
                   bt_shape((int)hlit(r, 5, &bad), (int)hlit(r, 6, &bad), (int)hlit(r, 7, &bad)) &&
                   /* (one token on a matrix of at most 4096 x 4096: k_kq_linear_bf12 below, Super's latent
                    * projections 18.2 -> 13.6 us, its router 11.2 -> 9.3; 4 tokens 18.6 against 25.5 here) */
                   !(hlit(r, 8, &bad) == 1 && hlit(r, 6, &bad) <= 4096 && hlit(r, 7, &bad) <= 4096) &&
                   !bf12_grp_cc(hlit(r, 5, &bad), hlit(r, 8, &bad), hlit(r, 6, &bad), hlit(r, 7, &bad)) &&
                   !(hlit(r, 7, &bad) >= 4096 && hlit(r, 6, &bad) >= 16384 && hlit(r, 5, &bad) == KQ_BF12 &&
                     bf16_nt_on() && !(kq_split_on() && hlit(r, 7, &bad) >= 8192) && hlit(r, 7, &bad) % 32 == 0)) {
            /* (long rows, many of them, as DeepSeek V4.1's head of 129280 x 5120: the CUDA-core kernels
             * below for 1 to 8 tokens, 1.26 ms against 1.81 on the tensor cores for one, 1.39 against
             * 1.80 for two, 2.61 against 1.90 for eight; and a token in a verify group gets the bits
             * of a token alone, which the tensor cores' order does not give) */
            /* KQ_BF12 rows of a step or a small group on the tensor cores */
            int rows = (int)hlit(r, 6, &bad);
            bt_launch(dr, denv, 0, bt_cls(rows, (int)hlit(r, 7, &bad)), cdiv(rows, 16), g->btp, g->btc, s);
        } else if (hlit(r, 5, &bad) == KQ_BF12 && hlit(r, 8, &bad) <= 8 && bf16_nt_on() &&
                   !(kq_split_on() && hlit(r, 7, &bad) >= 8192 && gg_caps.tc) && hlit(r, 7, &bad) % 32 == 0) {
            /* KQ_BF12 rows of a step or a small group (k_kq_linear_bf12); long
             * rows keep the split kernels (k_kq_linear_split, _split_bf16) */
            int64_t t = hlit(r, 8, &bad), rows = hlit(r, 6, &bad);
            const int cols = (int)hlit(r, 7, &bad);
            unsigned gb = (unsigned)cdiv(rows, bf12_rpb(cols));
            int nb = 0;
            if (bf12_rn_on(t) && (nb = bf12_batch(g, r, &gb))) {
                /* a batch of a group (or a step on Pascal: bf12_r1_on) without the tensor cores: k_kq_linear_bf12_rn */
                if (t <= 1) {
                    k_kq_linear_bf12_rn<1><<<gb, 32 * KQ_RPB, 0, s>>>(dr, denv, nb);
                } else if (t <= 2) {
                    k_kq_linear_bf12_rn<2><<<gb, 32 * KQ_RPB, 0, s>>>(dr, denv, nb);
                } else if (t <= 4) {
                    k_kq_linear_bf12_rn<4><<<gb, 32 * KQ_RPB, 0, s>>>(dr, denv, nb);
                } else {
                    k_kq_linear_bf12_rn<8><<<gb, 32 * KQ_RPB, 0, s>>>(dr, denv, nb);
                }
                gg_skip = r + nb - 1;
            } else if (t == 1 && !gg_caps.tc && bf12_r1_on() && rows >= BF12_RW_ROWS && bf12_lanes(cols) == 32) {
                /* a step's large matrix on Pascal: 2 rows a warp, x loaded once for both (k_kq_linear_bf12_r<1, 2>) */
                unsigned gr = (unsigned)cdiv(rows, KQ_RPB * BF12_RW1);
                k_kq_linear_bf12_r<1, BF12_RW1><<<gr, 32 * KQ_RPB, 0, s>>>(dr, denv);
            } else if (t >= 2 && (rows >= 16384 || ((!gg_caps.tc || bf12_rn_on(t)) && rows >= 1024 &&
                                                    bf12_lanes(cols) == 32))) {
                /* many rows (a head): 4 rows a warp, x once for them (k_kq_linear_bf12_r; R = 2: 3.27
                 * ms for 8 tokens, 4: 2.61); without the tensor cores every matrix of a verify group (the
                 * 12B's BF12 file on the P6000: k_kq_linear_bf12<4> read x from L2 for each row, a group
                 * of 4 154 ms; this form and no split below 88 ms, a step 56.5) */
                /* (8 rows a warp: 132 ms for the 12B's group of 4 against 88, the registers spill) */
                /* (rows of fewer than 512 columns stay below: their lanes, bf12_lanes) */
                unsigned gr = (unsigned)cdiv(rows, KQ_RPB * 4);
#define BF12_R(NN) k_kq_linear_bf12_r<NN, 4><<<gr, 32 * KQ_RPB, 0, s>>>(dr, denv)
                if (t <= 2) {
                    BF12_R(2);
                } else if (t <= 4) {
                    BF12_R(4);
                } else {
                    BF12_R(8);
                }
#undef BF12_R
            } else if (!bf12_rn_on(t) && (nb = bf12_batch(g, r, &gb))) {
                /* the following records of this kernel too (independent: a visit's products), one launch */
                if (t <= 1) {
                    k_kq_linear_bf12_n<1><<<gb, 32 * KQ_RPB, 0, s>>>(dr, denv, nb);
                } else if (t <= 2) {
                    k_kq_linear_bf12_n<2><<<gb, 32 * KQ_RPB, 0, s>>>(dr, denv, nb);
                } else if (t <= 4) {
                    k_kq_linear_bf12_n<4><<<gb, 32 * KQ_RPB, 0, s>>>(dr, denv, nb);
                } else {
                    k_kq_linear_bf12_n<8><<<gb, 32 * KQ_RPB, 0, s>>>(dr, denv, nb);
                }
                gg_skip = r + nb - 1;
            } else if (t <= 1) {
                k_kq_linear_bf12<1><<<gb, 32 * KQ_RPB, 0, s>>>(dr, denv);
            } else if (t <= 2) {
                k_kq_linear_bf12<2><<<gb, 32 * KQ_RPB, 0, s>>>(dr, denv);
            } else if (t <= 4) {
                k_kq_linear_bf12<4><<<gb, 32 * KQ_RPB, 0, s>>>(dr, denv);
            } else {
                k_kq_linear_bf12<8><<<gb, 32 * KQ_RPB, 0, s>>>(dr, denv);
            }
        } else if ((kq_bf_type((int)hlit(r, 5, &bad)) || hlit(r, 5, &bad) == KQ_F32) && hlit(r, 8, &bad) >= 2 &&
                   hlit(r, 8, &bad) <= 8 && bf16_nt_on() && hlit(r, 7, &bad) % 16 == 0) {
            /* bfloat16 (or float32) rows of a small group: the weights once for all
             * the tokens (k_kq_linear_bf16), as the split of a step */
            int64_t t = hlit(r, 8, &bad), rows = hlit(r, 6, &bad);
            int split = kq_split_on() && hlit(r, 7, &bad) >= 8192;
            if (split && t <= 4) {
                k_kq_linear_split_bf16<4><<<(unsigned)rows, 32 * KQ_SPLIT, 0, s>>>(dr, denv);
            } else if (split) {
                k_kq_linear_split_bf16<8><<<(unsigned)rows, 32 * KQ_SPLIT, 0, s>>>(dr, denv);
            } else if (t <= 2) {
                k_kq_linear_bf16<2><<<(unsigned)cdiv(rows, KQ_RPB), 32 * KQ_RPB, 0, s>>>(dr, denv);
            } else if (t <= 4) {
                k_kq_linear_bf16<4><<<(unsigned)cdiv(rows, KQ_RPB), 32 * KQ_RPB, 0, s>>>(dr, denv);
            } else {
                k_kq_linear_bf16<8><<<(unsigned)cdiv(rows, KQ_RPB), 32 * KQ_RPB, 0, s>>>(dr, denv);
            }
        } else if (kq_split_on() && hlit(r, 8, &bad) <= MT_MAX && hlit(r, 7, &bad) >= 8192) {
            k_kq_linear_split<<<(unsigned)hlit(r, 6, &bad), 32 * KQ_SPLIT, 0, s>>>(dr, denv);
        } else {
            k_kq_linear<<<(unsigned)cdiv(hlit(r, 6, &bad), KQ_RPB), 32 * KQ_RPB, 0, s>>>(dr, denv);
        }
        break;
    case GP_KQ_MULTI: {
        int64_t rows = 0, q8r = 0, t = hlit(r, 2, &bad), cols = hlit(r, 1, &bad);
        int q40 = 1;        /* all the matrices are Q4_0 (the kernels with FT) */
        int pr = 0, mv = 1;     /* a matrix of pr_fmt.cuh's rows; all of k_pr_mv's types */
        for (int m = 0; m < hlit(r, 3, &bad); ++m) {
            rows += hlit(r, 6 + 4 * m, &bad);
            q8r |= kq_i8_type((int)hlit(r, 5 + 4 * m, &bad));
            q40 &= hlit(r, 5 + 4 * m, &bad) == KQ_Q4_0;
            pr |= kq_pr_type((int)hlit(r, 5 + 4 * m, &bad));
            mv &= kq_pr_mv_type((int)hlit(r, 5 + 4 * m, &bad));
        }
        if ((pr || pr_all_on()) && mv && i8x_on() && pr_mv_on() && cols % 256 == 0 && t <= MT_MAX &&
            (size_t)(t * cols) <= g->kqx_n && !bad) {
            /* pr_fmt.cuh's rows (Qwen3.8-27B on Pascal) with the other types of the record: k_pr_mv, a launch
             * for each matrix */
            const float *x = (const float *)(intptr_t)hi(r, g->henv, 0);
            if (x != qx_src || (size_t)(t * cols) != qx_n) {
                kt_quant(g, x, (size_t)(t * cols));
            }
            for (int m = 0; m < hlit(r, 3, &bad); ++m) {
                pr_mv_launch((const uint8_t *)(intptr_t)hi(r, g->henv, 4 + 4 * m), (int)hlit(r, 5 + 4 * m, &bad),
                             (int)hlit(r, 6 + 4 * m, &bad), (int)cols, t, x, g->kqx, g->kqx_n,
                             (float *)(intptr_t)hi(r, g->henv, 7 + 4 * m), s);
            }
            break;
        }
        if (q8r && i8x_on() && cols % 32 == 0 && (size_t)(t * cols) <= g->kqx_n) {
            const float *x = (const float *)(intptr_t)hi(r, g->henv, 0);
            if (x != qx_src || (size_t)(t * cols) != qx_n) {
                kt_quant(g, x, (size_t)(t * cols));
            }
            dim3 gr((unsigned)cdiv(rows, KQ_RPB));
            const float *xs = (const float *)(g->kqx + g->kqx_n);
            /* the gate and the up matrix, then GELU_MUL_ROWS of their
             * outputs: one kernel (k_kq_glu_i8) */
            const gp_rec *nx = r + 1;
            if (glu_on() && hlit(r, 3, &bad) == 2 && nx < g->hcode + g->n_code &&
                nx->op == GP_GELU_MUL_ROWS && hlit(r, 6, &bad) == hlit(r, 10, &bad) &&
                kq_i8_type((int)hlit(r, 5, &bad)) && kq_i8_type((int)hlit(r, 9, &bad)) &&
                hi(nx, g->henv, 0) == hi(r, g->henv, 7) && hi(nx, g->henv, 1) == hi(r, g->henv, 11) &&
                hlit(nx, 3, &bad) == t && hlit(nx, 4, &bad) == hlit(r, 6, &bad)) {
                dim3 gg1((unsigned)cdiv(hlit(r, 6, &bad), KQ_RPB));
                float *out = (float *)(intptr_t)hi(nx, g->henv, 2);
                if (t <= 1 && q40) {
                    k_kq_glu_i8<1, KQ_Q4_0><<<gg1, 32 * KQ_RPB, 0, s>>>(dr, denv, g->kqx, xs, out);
                } else if (t <= 1) {
                    k_kq_glu_i8<1><<<gg1, 32 * KQ_RPB, 0, s>>>(dr, denv, g->kqx, xs, out);
                } else if (q40 && kq_r2(t, hlit(r, 6, &bad))) {
                    dim3 g2((unsigned)cdiv(hlit(r, 6, &bad), 2 * KQ_RPB));
                    if (t >= KQ_NT && t <= KQ_G8) {
                        k_kq_glu_i8x2<KQ_G8><<<g2, 32 * KQ_RPB, 0, s>>>(dr, denv, g->kqx, xs, out);
                    } else {
                        k_kq_glu_i8x2<0><<<g2, 32 * KQ_RPB, 0, s>>>(dr, denv, g->kqx, xs, out);
                    }
                } else if (t > KQ_NT && t <= KQ_G8 && q40) {
                    k_kq_glu_i8<KQ_G8, KQ_Q4_0><<<gg1, 32 * KQ_RPB, 0, s>>>(dr, denv, g->kqx, xs, out);
                } else if (t > KQ_NT && t <= KQ_G8) {
                    k_kq_glu_i8<KQ_G8><<<gg1, 32 * KQ_RPB, 0, s>>>(dr, denv, g->kqx, xs, out);
                } else if (q40) {
                    k_kq_glu_i8<0, KQ_Q4_0><<<gg1, 32 * KQ_RPB, 0, s>>>(dr, denv, g->kqx, xs, out);
                } else {
                    k_kq_glu_i8<0><<<gg1, 32 * KQ_RPB, 0, s>>>(dr, denv, g->kqx, xs, out);
                }
                gg_skip = nx;
                break;
            }
            int ft = t <= KQ_G8, all_q8r = 1;
            for (int m = 0; m < hlit(r, 3, &bad); ++m) {
                int ty = (int)hlit(r, 5 + 4 * m, &bad);
                ft &= kq_ft_type(ty);
                all_q8r &= (ty == KQ_Q8_R);
            }
            if (ft) {
                if (all_q8r && hlit(r, 3, &bad) > 1 && kq_multi_q8r_on()) {
                    kq_multi_q8r_launch(t, rows, s, dr, denv, g->kqx, xs);
                } else {
                    /* each matrix of its own type (k_kq_ft): a launch for each */
                    for (int m = 0; m < hlit(r, 3, &bad); ++m) {
                        kq_ft_launch((int)hlit(r, 5 + 4 * m, &bad), t, hlit(r, 6 + 4 * m, &bad), s, dr, denv, g->kqx, xs, m);
                    }
                }
                break;
            }
            if (t <= 1 && q40) {
                k_kq_multi_i8<1, KQ_Q4_0><<<gr, 32 * KQ_RPB, 0, s>>>(dr, denv, g->kqx, xs);
            } else if (t <= 1) {
                k_kq_multi_i8<1><<<gr, 32 * KQ_RPB, 0, s>>>(dr, denv, g->kqx, xs);
            } else if (q40 && kq_r2(t, rows)) {
                dim3 g2((unsigned)cdiv(rows, 2 * KQ_RPB));
                if (t >= KQ_NT && t <= KQ_G8) {
                    k_kq_multi_i8x2<KQ_G8><<<g2, 32 * KQ_RPB, 0, s>>>(dr, denv, g->kqx, xs);
                } else {
                    k_kq_multi_i8x2<0><<<g2, 32 * KQ_RPB, 0, s>>>(dr, denv, g->kqx, xs);
                }
            } else if (t > KQ_NT && t <= KQ_G8 && q40) {
                k_kq_multi_i8<KQ_G8, KQ_Q4_0><<<gr, 32 * KQ_RPB, 0, s>>>(dr, denv, g->kqx, xs);
            } else if (t > KQ_NT && t <= KQ_G8) {
                k_kq_multi_i8<KQ_G8><<<gr, 32 * KQ_RPB, 0, s>>>(dr, denv, g->kqx, xs);
            } else if (q40) {
                k_kq_multi_i8<0, KQ_Q4_0><<<gr, 32 * KQ_RPB, 0, s>>>(dr, denv, g->kqx, xs);
            } else {
                k_kq_multi_i8<0><<<gr, 32 * KQ_RPB, 0, s>>>(dr, denv, g->kqx, xs);
            }
        } else {
            int anybf = 0, rest = 0, all_f32 = 1;
            int64_t btb[3] = {0, 0, 0};     /* the blocks of k_kq_bf12_tc of each class */
            for (int m = 0; m < hlit(r, 3, &bad); ++m) {
                int ty = (int)hlit(r, 5 + 4 * m, &bad), rm = (int)hlit(r, 6 + 4 * m, &bad);
                all_f32 &= (ty == KQ_F32);
                if (bt_on() && t <= 8 && bt_shape(ty, rm, (int)cols)) {
                    btb[bt_cls(rm, (int)cols)] += cdiv(rm, 16);
                } else {
                    rest = 1;
                    anybf |= kq_bf_type(ty);
                }
            }
            if (all_f32 && t <= 4 && cols % 16 == 0 && kq_multi_f32_on()) {
                kq_multi_f32_launch(t, rows, s, dr, denv);
                break;
            }
            int skip = btb[0] + btb[1] + btb[2] > 0;
            /* the KQ_BF12 matrices of bt_shape on the tensor cores */
            for (int k = 0; k < 3; ++k) {
                if (btb[k] > 0) {
                    bt_launch(dr, denv, 1, k, btb[k], g->btp, g->btc, s);
                }
            }
            if (!rest) {
                /* all of them there */
            } else if (anybf && t >= 2 && t <= 8 && bf16_nt_on() && cols % 16 == 0) {
                /* bfloat16 rows of a small group (k_kq_multi_bf16) */
                unsigned gm = (unsigned)cdiv(rows, KQ_RPB);
                if (t <= 2) {
                    k_kq_multi_bf16<2><<<gm, 32 * KQ_RPB, 0, s>>>(dr, denv, skip);
                } else if (t <= 4) {
                    k_kq_multi_bf16<4><<<gm, 32 * KQ_RPB, 0, s>>>(dr, denv, skip);
                } else {
                    k_kq_multi_bf16<8><<<gm, 32 * KQ_RPB, 0, s>>>(dr, denv, skip);
                }
            } else {
                k_kq_multi<<<(unsigned)cdiv(rows, KQ_RPB), 32 * KQ_RPB, 0, s>>>(dr, denv, skip);
            }
        }
        break;
    }
    case GP_ADD_RMS:
        k_add_rms<<<(unsigned)hlit(r, 4, &bad), T, 0, s>>>(dr, denv);
        break;
    case GP_KQ_GROUP_MOE: {
        int64_t t = hlit(r, 3, &bad), k = hlit(r, 4, &bad), E = hlit(r, 5, &bad);
        int64_t hidden = hlit(r, 6, &bad), inner = hlit(r, 7, &bad);
        unsigned tiles = (unsigned)(cdiv(t * k + t, KG_B) + E + 1);
        if (hidden % KG_B != 0 || inner % KG_B != 0) {
            bad = 1;
        }
        int fg = kt_format((int)hlit(r, 11, &bad)), fd = kt_format((int)hlit(r, 12, &bad));
        int64_t P = t * k + t;
        if (qmoe_sort_par_on() && (E + 2) * 8 <= 48 * 1024) {
            k_qmoe_sort_par<<<1, 1024, (size_t)(E + 2) * 8, s>>>(dr, denv);
        } else {
            k_qmoe_sort<<<1, 32, 0, s>>>(dr, denv);
        }
        if (kq_e3_k((int)hlit(r, 11, &bad)) && kq_e3_k((int)hlit(r, 12, &bad))) {
            /* MUL1 experts (kernels/quant/exl3.cu): the batches of products on
             * the rows of the sort, k_qmoe_act between, k_qmoe_sum after */
            const int has_sh = hi(r, g->henv, 13) != 0;
            const int Kr = kq_e3_k((int)hlit(r, 11, &bad)), Kd = kq_e3_k((int)hlit(r, 12, &bad));
            const int Ks = has_sh ? kq_e3_k((int)hlit(r, 16, &bad)) : Kr;
            const float *hx = (const float *)(intptr_t)hi(r, g->henv, 0);
            float *act = (float *)(intptr_t)hi(r, g->henv, 19), *de = (float *)(intptr_t)hi(r, g->henv, 21);
            const float *act2 = (const float *)(intptr_t)hi(r, g->henv, 20);
            /* the sort in windows of W rows (e3_win: act, act2, de and the
             * workspace of W rows), each window's pairs added to the tokens'
             * rows after it; the empty windows past the pairs of the group exit */
            const int64_t W = e3_win(P);
            if (W < P && qmoe_sort_par_on() && (E + 2) * 8 <= 48 * 1024) {
                k_qmoe_place<<<(unsigned)E, 1024, 0, s>>>(dr, denv);
            }
            for (int64_t w0 = 0; w0 < P && !bad; w0 += W) {
                const int win = W < P ? (int)W : 0;
                if (!Ks ||
                    e3_group_moe_launch(0, dr, denv, (int)W, (int)hidden, (int)inner, Kr, Kd, Ks, hx, act, act2, de,
                                        g->e3, g->e3_n, s, tiles, g->tc, (int)w0) != 0) {
                    bad = 1;
                    break;
                }
                k_qmoe_act<<<(unsigned)cdiv(W * inner, T), T, 0, s>>>(dr, denv, gg_moe_rot & ~4, (int)w0, win);
                if (e3_group_moe_launch(1, dr, denv, (int)W, (int)hidden, (int)inner, Kr, Kd, Ks, hx, act, act2, de,
                                        g->e3, g->e3_n, s, tiles, g->tc, (int)w0) != 0) {
                    bad = 1;
                    break;
                }
                k_qmoe_sum<<<dim3((unsigned)cdiv(hidden, T), (unsigned)t), T, 0, s>>>(dr, denv, (int)w0, win);
            }
            break;
        }
        /* the shared expert in bfloat16 (RECLANK_DENSE=bf16): the routed
         * experts on the int8 tensor cores, the shared expert in gg_gemm_bf16
         * (its pairs are the rows start[E] .. start[E] + t of act, act2, de) */
        int stype = (int)hlit(r, 16, &bad);
        int sbf = (stype == KQ_BF16 ||
                   (stype == KQ_BF12 && hidden % 32 == 0 && inner % 32 == 0 &&
                    (bf12_fused_on() || (g->w16 != NULL &&
                                         (size_t)(hidden > inner ? hidden : inner) <= g->w16_n)))) &&
                  bf16_tc_on() && hidden % 16 == 0 && inner % 16 == 0 &&
                  2 * (size_t)(t * (hidden > inner ? hidden : inner)) <= g->xh_n;
        const int has_shared = hi(r, g->henv, 13) != 0;
        if ((gg_moe_rot & 8) && fg == KT_NVX && fd == KT_NVX && !has_shared &&
            ((g->tc && kt_on()) || (!g->tc && kt_dp4a_on())) &&
            hidden % KT_K == 0 && inner % KT_K == 0 && (size_t)(t * hidden) <= g->kqx_n &&
            (size_t)(P * inner) <= g->kqx_n) {
            /* FP4-Local's prompt rows (kernels/moe/b12x.cu): b12x's A4 (tensor cores on Volta+, dp4a on Pascal) */
            float *xs = (float *)(g->kqx + g->kqx_n), *xsum = xs + g->kqx_n / 32;
            dim3 ggu((unsigned)(2 * inner / KT_BN), tiles), gdn((unsigned)(hidden / KT_BN), tiles);
            k_a4_quant_h<<<(unsigned)cdiv(t * (hidden / 16), 256), 256, 0, s>>>(dr, denv, g->kqx, xs, xsum);
            if (g->tc && kt_on()) {
                size_t sm = KT_SMEM(64, 3);
                kt_attr();
                k_qmoe_gu_tc<KT_NVX, 1><<<ggu, 256, sm, s>>>(dr, denv, g->kqx, xs, xsum, 0);
                k_qmoe_act_a4<<<(unsigned)cdiv(P * inner, T), T, 0, s>>>(dr, denv);
                k_a4_quant_pairs<<<(unsigned)cdiv(P * (inner / 16), 256), 256, 0, s>>>(dr, denv, g->kqx, xs, xsum);
                k_qmoe_dn_tc<KT_NVX, 1><<<gdn, 256, sm, s>>>(dr, denv, g->kqx, xs, xsum, 0);
            } else {
                k_qmoe_gu_dp4a<KT_NVX, 0, 1><<<ggu, 256, 0, s>>>(dr, denv, g->kqx, xs, xsum, 0, NULL);
                k_qmoe_act_a4<<<(unsigned)cdiv(P * inner, T), T, 0, s>>>(dr, denv);
                k_a4_quant_pairs<<<(unsigned)cdiv(P * (inner / 16), 256), 256, 0, s>>>(dr, denv, g->kqx, xs, xsum);
                k_qmoe_dn_dp4a<KT_NVX, 0, 1><<<gdn, 256, 0, s>>>(dr, denv, g->kqx, xs, xsum, 0, NULL);
            }
            k_qmoe_y_a4<<<(unsigned)cdiv(P * hidden, T), T, 0, s>>>(dr, denv);
            k_qmoe_sum<<<dim3((unsigned)cdiv(hidden, T), (unsigned)t), T, 0, s>>>(dr, denv);
            break;
        }
        if ((gg_moe_rot & 16) && fg == KT_NVX && fd == KT_NVX && !has_shared && g->tc && kt_on() && g->kqx_lo &&
            ink_qmoe_on() && hidden % KT_K == 0 && inner % KT_K == 0 && (size_t)(t * hidden) <= g->kqx_n &&
            (size_t)(P * inner) <= g->kqx_n) {
            /* Inkling's NVFP4 prompt rows: the tensor cores on x in its int16 form (k_ink_qmoe_x2; the float32
             * products of RECLANK_GPU_MOE_F32 took 1.8 s of a 2000-token prompt's 3.2, int8 x lost KL 2e-3) */
            static int attr = -1;
            const size_t sm = KT_SMEM_X2(64, 2);
            if (attr != gg_epoch) {
                cudaFuncSetAttribute(k_ink_qmoe_x2<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
                cudaFuncSetAttribute(k_ink_qmoe_x2<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
                attr = gg_epoch;
            }
            float *xs = (float *)(g->kqx + g->kqx_n), *xsum = xs + g->kqx_n / 32;
            dim3 ggu((unsigned)(2 * inner / KT_BN), tiles), gdn((unsigned)(hidden / KT_BN), tiles);
            kt_quant_x2(g, (const float *)(intptr_t)hi(r, g->henv, 0), (size_t)(t * hidden));
            k_ink_qmoe_x2<0><<<ggu, 256, sm, s>>>(dr, denv, g->kqx, kt_lo(g), xs, xsum);
            k_qmoe_act<<<(unsigned)cdiv(P * inner, T), T, 0, s>>>(dr, denv, gg_moe_rot & ~4);
            kt_quant_x2(g, (const float *)(intptr_t)hi(r, g->henv, 20), (size_t)(P * inner));
            k_ink_qmoe_x2<1><<<gdn, 256, sm, s>>>(dr, denv, g->kqx, kt_lo(g), xs, xsum);
            k_qmoe_sum<<<dim3((unsigned)cdiv(hidden, T), (unsigned)t), T, 0, s>>>(dr, denv);
            break;
        }
        /* The tensor cores in windows of the sort (qmoe_win: the records whose act, act2 and de have
         * the rows of a window, gpu35 _pair_rows): each window's gate and up, act, down, and its pairs
         * added to the tokens' rows (k_qmoe_sum w0), as the MUL1 experts above. */
        const int64_t Wn = qmoe_win(P, (int)hlit(r, 11, &bad), (int)hlit(r, 12, &bad), has_shared);
        extern int bf12_moe_tc_on(void);
        extern void qmoe_bf12_tc_launch(int dn, const gp_rec *dr, const int64_t *denv, unsigned nblocks,
                                        unsigned tiles, int w0, int wn, int x1,
                                        const uint16_t *xh, const uint16_t *xl, cudaStream_t s);
        extern void qmoe_act_to_bf16_launch(const gp_rec *dr, const int64_t *denv, int w0, int wn,
                                            size_t na, uint16_t *y, uint16_t *ylo, cudaStream_t s);
        const int gtype_m = (int)hlit(r, 11, &bad), dtype_m = (int)hlit(r, 12, &bad);
        if (bf12_moe_tc_on() && g->tc && gtype_m == KQ_BF12 && dtype_m == KQ_BF12 &&
            (!has_shared || stype == KQ_BF12) && hidden % 128 == 0 && inner % 128 == 0) {
            const int x1 = g->x1 || bf16_tc_on() == 8;
            const int64_t Wstep = Wn < P ? Wn : P;
            const int win = Wn < P ? (int)Wn : 0;
            const size_t nh = (size_t)t * hidden, na = (size_t)Wstep * inner;
            const size_t mult = x1 ? 1u : 2u;
            const int split_xh = g->xh != NULL && mult * (nh + na) <= g->xh_n;
            const int pre_x = g->xh != NULL && mult * (nh > na ? nh : na) <= g->xh_n;
            const float *hx = (const float *)(intptr_t)hi(r, g->henv, 0);
            if (Wn < P && qmoe_sort_par_on() && (E + 2) * 8 <= 48 * 1024) {
                k_qmoe_place<<<(unsigned)E, 1024, 0, s>>>(dr, denv);
            }
            uint16_t *xh16 = (uint16_t *)g->xh;
            const uint16_t *gh = NULL, *gl = NULL;
            if (split_xh) {
                uint16_t *lo_h = x1 ? NULL : xh16 + nh;
                k_to_bf16<<<(unsigned)cdiv(nh, 256), 256, 0, s>>>(hx, (size_t)hidden, NULL, xh16,
                                                                  (int)t, (int)hidden, lo_h);
                gh = xh16;
                gl = lo_h;
            }
            uint16_t *ah16 = split_xh ? xh16 + mult * nh : xh16;
            for (int64_t w0 = 0; w0 < P; w0 += Wstep) {
                const int o = (int)w0;
                const uint16_t *dh = NULL, *dl = NULL;
                if (pre_x && !split_xh) {
                    uint16_t *lo_h = x1 ? NULL : xh16 + nh;
                    k_to_bf16<<<(unsigned)cdiv(nh, 256), 256, 0, s>>>(hx, (size_t)hidden, NULL, xh16,
                                                                      (int)t, (int)hidden, lo_h);
                    gh = xh16;
                    gl = lo_h;
                }
                qmoe_bf12_tc_launch(0, dr, denv, (unsigned)(2 * inner / 128), tiles, o, win, x1, gh, gl, s);
                k_qmoe_act<<<(unsigned)cdiv(Wstep * inner, T), T, 0, s>>>(dr, denv, gg_moe_rot & ~4, o, win);
                if (pre_x) {
                    uint16_t *lo_a = x1 ? NULL : ah16 + na;
                    qmoe_act_to_bf16_launch(dr, denv, o, win, na, ah16, lo_a, s);
                    dh = ah16;
                    dl = lo_a;
                }
                qmoe_bf12_tc_launch(1, dr, denv, (unsigned)(hidden / 128), tiles, o, win, x1, dh, dl, s);
                k_qmoe_sum<<<dim3((unsigned)cdiv(hidden, T), (unsigned)t), T, 0, s>>>(dr, denv, o, win);
            }
            break;
        }
        if (Wn < P && !(kt_on() && !moe_f32_on() && g->tc && fg >= 0 && fd >= 0 && hidden % KT_K == 0 &&
                        inner % KT_K == 0 && (size_t)(t * hidden) <= g->kqx_n &&
                        (size_t)(Wn * inner) <= g->kqx_n)) {
            /* the float32 products (RECLANK_GPU_MOE_F32: Hy4-flash's, RECLANK_MOE_X16) in the windows */
            if (qmoe_sort_par_on() && (E + 2) * 8 <= 48 * 1024) {
                k_qmoe_place<<<(unsigned)E, 1024, 0, s>>>(dr, denv);
            }
            const int win = (int)Wn;
            /* (Inkling's MXFP8 layers: k_ink_qmoe_mx on tensor cores, k_ink_qmoe_mx_f on Pascal) */
            const int mx = (gg_moe_rot & 16) && ink_qmoe_on() && !has_shared &&
                           hlit(r, 11, &bad) == KQ_MXF8 && hlit(r, 12, &bad) == KQ_MXF8 && hidden % 128 == 0 &&
                           inner % 128 == 0;
            for (int64_t w0 = 0; w0 < P; w0 += Wn) {
                const int o = (int)w0;
                if (mx && g->tc) {
                    k_ink_qmoe_mx<0><<<dim3((unsigned)(2 * inner / 128), tiles), 256, 0, s>>>(dr, denv, o, win);
                } else if (mx) {
                    k_ink_qmoe_mx_f<0><<<dim3((unsigned)(2 * inner / 128), tiles), 256, 0, s>>>(dr, denv, o, win);
                } else {
                    k_qmoe_gu<<<dim3((unsigned)(2 * inner / KG_B), tiles), 256, 0, s>>>(dr, denv, o, win);
                }
                k_qmoe_act<<<(unsigned)cdiv(Wn * inner, T), T, 0, s>>>(dr, denv, gg_moe_rot & ~4, o, win);
                if (mx && g->tc) {
                    k_ink_qmoe_mx<1><<<dim3((unsigned)(hidden / 128), tiles), 256, 0, s>>>(dr, denv, o, win);
                } else if (mx) {
                    k_ink_qmoe_mx_f<1><<<dim3((unsigned)(hidden / 128), tiles), 256, 0, s>>>(dr, denv, o, win);
                } else {
                    k_qmoe_dn<<<dim3((unsigned)(hidden / KG_B), tiles), 256, 0, s>>>(dr, denv, o, win);
                }
                k_qmoe_sum<<<dim3((unsigned)cdiv(hidden, T), (unsigned)t), T, 0, s>>>(dr, denv, o, win);
            }
            break;
        }
        if (Wn < P) {
            kt_attr();
            float *xs = (float *)(g->kqx + g->kqx_n), *xsum = xs + g->kqx_n / 32;
            size_t sm = KT_SMEM(64, 3);
            dim3 ggu((unsigned)(2 * inner / KT_BN), tiles), gdn((unsigned)(hidden / KT_BN), tiles);
            if (qmoe_sort_par_on() && (E + 2) * 8 <= 48 * 1024) {
                k_qmoe_place<<<(unsigned)E, 1024, 0, s>>>(dr, denv);     /* (the order of each expert's pairs) */
            }
            const int win = (int)Wn;
            for (int64_t w0 = 0; w0 < P; w0 += Wn) {
                const int o = (int)w0;
                /* (the int8 x of the tokens again: the window before put its act's there) */
                kt_quant(g, (const float *)(intptr_t)hi(r, g->henv, 0), (size_t)(t * hidden));
                switch (fg) {
                case KT_Q8R: k_qmoe_gu_tc<KT_Q8R><<<ggu, 256, sm, s>>>(dr, denv, g->kqx, xs, xsum, 0, o, win); break;
                case KT_Q80: k_qmoe_gu_tc<KT_Q80><<<ggu, 256, sm, s>>>(dr, denv, g->kqx, xs, xsum, 0, o, win); break;
                case KT_Q51: k_qmoe_gu_tc<KT_Q51><<<ggu, 256, sm, s>>>(dr, denv, g->kqx, xs, xsum, 0, o, win); break;
                case KT_Q40: k_qmoe_gu_tc<KT_Q40><<<ggu, 256, sm, s>>>(dr, denv, g->kqx, xs, xsum, 0, o, win); break;
                case KT_NV4: k_qmoe_gu_tc<KT_NV4><<<ggu, 256, sm, s>>>(dr, denv, g->kqx, xs, xsum, 0, o, win); break;
                case KT_Q6K: k_qmoe_gu_tc<KT_Q6K><<<ggu, 256, sm, s>>>(dr, denv, g->kqx, xs, xsum, 0, o, win); break;
                default: k_qmoe_gu_tc<KT_Q4K><<<ggu, 256, sm, s>>>(dr, denv, g->kqx, xs, xsum, 0, o, win); break;
                }
                k_qmoe_act<<<(unsigned)cdiv(Wn * inner, T), T, 0, s>>>(dr, denv, gg_moe_rot & ~4, o, win);
                kt_quant(g, (const float *)(intptr_t)hi(r, g->henv, 20), (size_t)(Wn * inner));
                switch (fd) {
                case KT_Q8R: k_qmoe_dn_tc<KT_Q8R><<<gdn, 256, sm, s>>>(dr, denv, g->kqx, xs, xsum, 0, o, win); break;
                case KT_Q80: k_qmoe_dn_tc<KT_Q80><<<gdn, 256, sm, s>>>(dr, denv, g->kqx, xs, xsum, 0, o, win); break;
                case KT_Q51: k_qmoe_dn_tc<KT_Q51><<<gdn, 256, sm, s>>>(dr, denv, g->kqx, xs, xsum, 0, o, win); break;
                case KT_Q40: k_qmoe_dn_tc<KT_Q40><<<gdn, 256, sm, s>>>(dr, denv, g->kqx, xs, xsum, 0, o, win); break;
                case KT_NV4: k_qmoe_dn_tc<KT_NV4><<<gdn, 256, sm, s>>>(dr, denv, g->kqx, xs, xsum, 0, o, win); break;
                case KT_Q6K: k_qmoe_dn_tc<KT_Q6K><<<gdn, 256, sm, s>>>(dr, denv, g->kqx, xs, xsum, 0, o, win); break;
                default: k_qmoe_dn_tc<KT_Q4K><<<gdn, 256, sm, s>>>(dr, denv, g->kqx, xs, xsum, 0, o, win); break;
                }
                k_qmoe_sum<<<dim3((unsigned)cdiv(hidden, T), (unsigned)t), T, 0, s>>>(dr, denv, o, win);
            }
            break;
        }
        /* (no shared expert, LFM2: the routed experts alone on the tensor cores) */
        if (kt_on() && !moe_f32_on() && g->tc && fg >= 0 && fd >= 0 &&
            (kt_format((int)hlit(r, 16, &bad)) == KT_Q8R || sbf || !has_shared) &&
            hidden % KT_K == 0 && inner % KT_K == 0 && (size_t)(t * hidden) <= g->kqx_n &&
            (size_t)(P * inner) <= g->kqx_n) {
            const int *sstart = (const int *)(intptr_t)hi(r, g->henv, 18) + 8 + (E + 2) + E;
            float *act = (float *)(intptr_t)hi(r, g->henv, 19);
            kt_attr();
            float *xs = (float *)(g->kqx + g->kqx_n), *xsum = xs + g->kqx_n / 32;
            size_t sm = KT_SMEM(64, 3);
            kt_quant(g, (const float *)(intptr_t)hi(r, g->henv, 0), (size_t)(t * hidden));
            dim3 ggu((unsigned)(2 * inner / KT_BN), tiles), gdn((unsigned)(hidden / KT_BN), tiles);
            switch (fg) {
            case KT_Q8R: k_qmoe_gu_tc<KT_Q8R><<<ggu, 256, sm, s>>>(dr, denv, g->kqx, xs, xsum, sbf); break;
            case KT_Q80: k_qmoe_gu_tc<KT_Q80><<<ggu, 256, sm, s>>>(dr, denv, g->kqx, xs, xsum, sbf); break;
            case KT_Q51: k_qmoe_gu_tc<KT_Q51><<<ggu, 256, sm, s>>>(dr, denv, g->kqx, xs, xsum, sbf); break;
            case KT_Q40: k_qmoe_gu_tc<KT_Q40><<<ggu, 256, sm, s>>>(dr, denv, g->kqx, xs, xsum, sbf); break;
            case KT_NV4: k_qmoe_gu_tc<KT_NV4><<<ggu, 256, sm, s>>>(dr, denv, g->kqx, xs, xsum, sbf); break;
            case KT_NVX: k_qmoe_gu_tc<KT_NVX><<<ggu, 256, sm, s>>>(dr, denv, g->kqx, xs, xsum, sbf); break;
            case KT_Q6K: k_qmoe_gu_tc<KT_Q6K><<<ggu, 256, sm, s>>>(dr, denv, g->kqx, xs, xsum, sbf); break;
            default: k_qmoe_gu_tc<KT_Q4K><<<ggu, 256, sm, s>>>(dr, denv, g->kqx, xs, xsum, sbf); break;
            }
            if (sbf && has_shared) {
                /* the gate and the up rows of the shared expert for the t rows of h */
                const float *h = (const float *)(intptr_t)hi(r, g->henv, 0);
                for (int u = 0; u < 2; ++u) {
                    const void *sw = (const void *)(intptr_t)hi(r, g->henv, 13 + u);
                    if (stype == KQ_BF12) {
                        gg_gemm_bf12(h, (size_t)hidden, NULL, (const uint8_t *)sw, act + u * inner,
                                     (size_t)(2 * inner), sstart, (int)t, (int)inner, (int)hidden,
                                     (uint16_t *)g->xh, g->w16, g->w16_n, s);
                    } else {
                        gg_gemm_bf16(h, (size_t)hidden, NULL, (const uint16_t *)sw, act + u * inner,
                                     (size_t)(2 * inner), sstart, (int)t, (int)inner, (int)hidden,
                                     (uint16_t *)g->xh, s);
                    }
                }
            }
            k_qmoe_act<<<(unsigned)cdiv(P * inner, T), T, 0, s>>>(dr, denv, gg_moe_rot & ~4);
            kt_quant(g, (const float *)(intptr_t)hi(r, g->henv, 20), (size_t)(P * inner));
            switch (fd) {
            case KT_Q8R: k_qmoe_dn_tc<KT_Q8R><<<gdn, 256, sm, s>>>(dr, denv, g->kqx, xs, xsum, sbf); break;
            case KT_Q80: k_qmoe_dn_tc<KT_Q80><<<gdn, 256, sm, s>>>(dr, denv, g->kqx, xs, xsum, sbf); break;
            case KT_Q51: k_qmoe_dn_tc<KT_Q51><<<gdn, 256, sm, s>>>(dr, denv, g->kqx, xs, xsum, sbf); break;
            case KT_Q40: k_qmoe_dn_tc<KT_Q40><<<gdn, 256, sm, s>>>(dr, denv, g->kqx, xs, xsum, sbf); break;
            case KT_NV4: k_qmoe_dn_tc<KT_NV4><<<gdn, 256, sm, s>>>(dr, denv, g->kqx, xs, xsum, sbf); break;
            case KT_NVX: k_qmoe_dn_tc<KT_NVX><<<gdn, 256, sm, s>>>(dr, denv, g->kqx, xs, xsum, sbf); break;
            case KT_Q6K: k_qmoe_dn_tc<KT_Q6K><<<gdn, 256, sm, s>>>(dr, denv, g->kqx, xs, xsum, sbf); break;
            default: k_qmoe_dn_tc<KT_Q4K><<<gdn, 256, sm, s>>>(dr, denv, g->kqx, xs, xsum, sbf); break;
            }
            if (sbf && has_shared) {
                /* the down rows of the shared expert: rows start[E] .. of act2 into de */
                if (stype == KQ_BF12) {
                    gg_gemm_bf12((const float *)(intptr_t)hi(r, g->henv, 20), (size_t)inner, sstart,
                                 (const uint8_t *)(intptr_t)hi(r, g->henv, 15),
                                 (float *)(intptr_t)hi(r, g->henv, 21), (size_t)hidden, sstart, (int)t,
                                 (int)hidden, (int)inner, (uint16_t *)g->xh, g->w16, g->w16_n, s);
                } else {
                    gg_gemm_bf16((const float *)(intptr_t)hi(r, g->henv, 20), (size_t)inner, sstart,
                                 (const uint16_t *)(intptr_t)hi(r, g->henv, 15),
                                 (float *)(intptr_t)hi(r, g->henv, 21), (size_t)hidden, sstart, (int)t,
                                 (int)hidden, (int)inner, (uint16_t *)g->xh, s);
                }
            }
        } else if (kt_dp4a_on() && g->tcreq &&
                   kd_format((int)hlit(r, 11, &bad)) >= 0 && kd_format((int)hlit(r, 12, &bad)) >= 0 &&
                   (kd_format(stype) >= 0 || !has_shared) && hidden % KT_K == 0 &&
                   inner % KT_K == 0 && (size_t)(t * hidden) <= g->kqx_n &&
                   (size_t)(P * inner) <= g->kqx_n) {
            /* no tensor cores (Pascal): the int8 tiles of k_qmoe_*_tc on dp4a;
             * the shared expert in a launch of its own format. With
             * RECLANK_GPU_MOE_F32 (the float32 x of k_qmoe_gu: RECLANK_MOE_X16
             * of Qwen) x in the int16 form (two int8 planes). */
            float *xs = (float *)(g->kqx + g->kqx_n), *xsum = xs + g->kqx_n / 32;
            const int x2 = moe_f32_on();
            const int8_t *xl = x2 ? kt_lo(g) : NULL;
            if (x2) {
                kt_quant_x2(g, (const float *)(intptr_t)hi(r, g->henv, 0), (size_t)(t * hidden));
            } else {
                kt_quant(g, (const float *)(intptr_t)hi(r, g->henv, 0), (size_t)(t * hidden));
            }
            dim3 ggu((unsigned)(2 * inner / KT_BN), tiles), gdn((unsigned)(hidden / KT_BN), tiles);
            int fs = has_shared ? kd_format(stype) : -1;
            for (int sh = 0; sh < 2; ++sh) {
                int f = sh ? fs : kd_format((int)hlit(r, 11, &bad));
                if (f < 0) {
                    continue;
                }
                if (x2) {
                    KD_SWITCH(f, k_qmoe_gu_dp4a, 1, ggu, sh, xl);
                } else {
                    KD_SWITCH(f, k_qmoe_gu_dp4a, 0, ggu, sh, xl);
                }
            }
            k_qmoe_act<<<(unsigned)cdiv(P * inner, T), T, 0, s>>>(dr, denv, gg_moe_rot & ~4);
            if (x2) {
                kt_quant_x2(g, (const float *)(intptr_t)hi(r, g->henv, 20), (size_t)(P * inner));
            } else {
                kt_quant(g, (const float *)(intptr_t)hi(r, g->henv, 20), (size_t)(P * inner));
            }
            for (int sh = 0; sh < 2; ++sh) {
                int f = sh ? fs : kd_format((int)hlit(r, 12, &bad));
                if (f < 0) {
                    continue;
                }
                if (x2) {
                    KD_SWITCH(f, k_qmoe_dn_dp4a, 1, gdn, sh, xl);
                } else {
                    KD_SWITCH(f, k_qmoe_dn_dp4a, 0, gdn, sh, xl);
                }
            }
        } else if ((gg_moe_rot & 16) && ink_qmoe_on() && !has_shared && hlit(r, 11, &bad) == KQ_MXF8 &&
                   hlit(r, 12, &bad) == KQ_MXF8 && hidden % 128 == 0 && inner % 128 == 0) {
            /* Inkling's MXFP8 layers: k_ink_qmoe_mx on tensor cores, k_ink_qmoe_mx_f on Pascal */
            if (g->tc) {
                k_ink_qmoe_mx<0><<<dim3((unsigned)(2 * inner / 128), tiles), 256, 0, s>>>(dr, denv, 0, 0);
                k_qmoe_act<<<(unsigned)cdiv((t * k + t) * inner, T), T, 0, s>>>(dr, denv, gg_moe_rot & ~4);
                k_ink_qmoe_mx<1><<<dim3((unsigned)(hidden / 128), tiles), 256, 0, s>>>(dr, denv, 0, 0);
            } else {
                k_ink_qmoe_mx_f<0><<<dim3((unsigned)(2 * inner / 128), tiles), 256, 0, s>>>(dr, denv, 0, 0);
                k_qmoe_act<<<(unsigned)cdiv((t * k + t) * inner, T), T, 0, s>>>(dr, denv, gg_moe_rot & ~4);
                k_ink_qmoe_mx_f<1><<<dim3((unsigned)(hidden / 128), tiles), 256, 0, s>>>(dr, denv, 0, 0);
            }
        } else {
            k_qmoe_gu<<<dim3((unsigned)(2 * inner / KG_B), tiles), 256, 0, s>>>(dr, denv);
            k_qmoe_act<<<(unsigned)cdiv((t * k + t) * inner, T), T, 0, s>>>(dr, denv, gg_moe_rot & ~4);
            k_qmoe_dn<<<dim3((unsigned)(hidden / KG_B), tiles), 256, 0, s>>>(dr, denv);
        }
        k_qmoe_sum<<<dim3((unsigned)cdiv(hidden, T), (unsigned)t), T, 0, s>>>(dr, denv);
        break;
    }
    case GP_QSA_SELECT: {
        int64_t t = hlit(r, 9, &bad), d = hlit(r, 11, &bad), ratio = hlit(r, 12, &bad);
        if (d > 256 || hlit(r, 10, &bad) * d > 8 * 256 || ratio < 1) {
            bad = 1;
        }
        k_qsa_copy<<<(unsigned)cdiv(t * d, T), T, 0, s>>>(dr, denv);
        k_qsa_blocks<<<(unsigned)(t / (ratio > 0 ? ratio : 1) + 1), 128, 0, s>>>(dr, denv);
        int stc = qsa_score_tc_on() && hlit(r, 10, &bad) == 4 && d == 128;
        for (int64_t j0 = 0; j0 < t; j0 += QSA_ROWS) {
            unsigned rows = (unsigned)(t - j0 < QSA_ROWS ? t - j0 : QSA_ROWS);
            if (stc) {
                /* few queries (a step, an MTP verify group): more blocks on
                 * the keys, so the scan of all the blocks takes all the SMs */
                unsigned gy = (unsigned)cdiv(rows, 16);
                unsigned gx = gy >= 10 ? QS_GX : (gy >= 2 ? 64 : 128);
                k_qsa_qprep<<<rows, 128, 0, s>>>(dr, denv, (int)j0);
                k_qsa_score_tc<<<dim3(gx, gy), 128, 0, s>>>(dr, denv, (int)j0, (int)rows);
                k_qsa_query<1><<<rows, QSA_T, 0, s>>>(dr, denv, (int)j0);
            } else {
                k_qsa_query<0><<<rows, QSA_T, 0, s>>>(dr, denv, (int)j0);
            }
        }
        break;
    }
    case GP_HC_NORM: {
        int64_t rows = hlit(r, 3, &bad) * hlit(r, 4, &bad), hid = hlit(r, 5, &bad);
        float *qs = NULL, *qsum = NULL;
        int8_t *q = hc_fuse_on() && hid % 32 == 0 && al16(hi(r, g->henv, 2))
                        ? qx_fuse(g, r, (const void *)(intptr_t)hi(r, g->henv, 2),
                                  (size_t)(rows * hid), &qs, &qsum) : NULL;
        k_hc_norm<<<(unsigned)rows, 256, 0, s>>>(dr, denv, q, qs, qsum);
        break;
    }
    case GP_HC_PRE: {
        /* the input of a block from the normed streams (k_hc_pre_down, k_hc_pre_up) */
        int64_t t = hlit(r, 7, &bad), hc = hlit(r, 8, &bad), hid = hlit(r, 9, &bad), lr = hlit(r, 10, &bad);
        int64_t rows = lr + (hi(r, g->henv, 3) != 0 ? hc : 0);
        int wf = r->tag[12] != GP_T_NONE ? (int)hlit(r, 12, &bad) : 0;
        if (bad || t > HC_PRE_T || hid % 512 != 0 || lr % 32 != 0 || t * hid * 4 > 48 * 1024) {
            bad = 1;
            break;
        }
        if (wf & 1) {
            hc_pre_q8_launch(dr, denv, t, hc, hid, lr, rows, (wf & 2) != 0, s);
        } else {
            k_hc_pre_down<<<dim3((unsigned)cdiv(rows, 8), (unsigned)hc), 256, (size_t)(t * hid * 4), s>>>(dr, denv);
            k_hc_pre_up<<<(unsigned)cdiv(hid, lr <= 256 ? 16 : 8), 256, (size_t)(t * lr * 4), s>>>(dr, denv);
        }
        break;
    }
    case GP_HC_ACT: {
        int64_t n = hlit(r, 2, &bad);
        float *qs = NULL, *qsum = NULL;
        int8_t *q = hc_fuse_on() && n % 32 == 0 && al16(hi(r, g->henv, 0)) && al16(hi(r, g->henv, 1))
                        ? qx_fuse(g, r, (const void *)(intptr_t)hi(r, g->henv, 1), (size_t)n, &qs,
                                  &qsum) : NULL;
        if (q != NULL) {
            k_hc_act_q<<<(unsigned)cdiv(n / 4, T), T, 0, s>>>(dr, denv, q, qs, qsum);
        } else {
            k_hc_act<<<(unsigned)cdiv(n, T), T, 0, s>>>(dr, denv);
        }
        break;
    }
    case GP_HC_MIX: {
        int64_t n = hlit(r, 3, &bad) * hlit(r, 5, &bad);
        float *qs = NULL, *qsum = NULL;
        int8_t *q = hc_fuse_on() && n % 32 == 0 && hlit(r, 5, &bad) % 4 == 0 && al16(hi(r, g->henv, 2))
                        ? qx_fuse(g, r, (const void *)(intptr_t)hi(r, g->henv, 2), (size_t)n, &qs,
                                  &qsum) : NULL;
        if (q != NULL) {
            k_hc_mix_q<<<(unsigned)cdiv(n / 4, T), T, 0, s>>>(dr, denv, q, qs, qsum);
        } else {
            k_hc_mix<<<(unsigned)cdiv(n, T), T, 0, s>>>(dr, denv);
        }
        break;
    }
    case GP_HC_ADD: {
        const gp_rec *nx = r + 1;
        if (hc_fuse_on() && nx < g->hcode + g->n_code && nx->op == GP_HC_NORM &&
            hi(nx, g->henv, 0) == hi(r, g->henv, 0) && hlit(nx, 3, &bad) == hlit(r, 3, &bad) &&
            hlit(nx, 4, &bad) == hlit(r, 4, &bad) && hlit(nx, 5, &bad) == hlit(r, 5, &bad)) {
            /* the add and the norm of the next record (k_hc_add_norm) */
            int64_t rows = hlit(r, 3, &bad) * hlit(r, 4, &bad), hid = hlit(r, 5, &bad);
            float *qs = NULL, *qsum = NULL;
            int8_t *q = hid % 32 == 0 && al16(hi(nx, g->henv, 2))
                            ? qx_fuse(g, nx, (const void *)(intptr_t)hi(nx, g->henv, 2),
                                      (size_t)(rows * hid), &qs, &qsum) : NULL;
            k_hc_add_norm<<<(unsigned)rows, 256, 0, s>>>(dr, denv, dr + 1, q, qs, qsum);
            gg_skip = nx;
            break;
        }
        k_hc_add<<<(unsigned)cdiv(hlit(r, 3, &bad) * hlit(r, 4, &bad) * hlit(r, 5, &bad), T), T,
                   0, s>>>(dr, denv);
        break;
    }
    case GP_PLE_GATE:
        k_ple_gate<<<(unsigned)(hlit(r, 4, &bad) * hlit(r, 5, &bad)), 256, 0, s>>>(dr, denv);
        break;
    case GP_PLE_CONV:
        k_ple_conv<<<(unsigned)cdiv(hlit(r, 6, &bad), T), T, 0, s>>>(dr, denv);
        break;
    case GP_HC_CAT:
        k_hc_cat<<<(unsigned)cdiv(hlit(r, 3, &bad) * hlit(r, 4, &bad) * 2 * hlit(r, 5, &bad), T),
                   T, 0, s>>>(dr, denv);
        break;
    case GP_SIGMUL:
        k_sigmul<<<(unsigned)cdiv(hlit(r, 3, &bad), T), T, 0, s>>>(dr, denv);
        break;
    case GP_Q16:
    case GP_DQ16:
        if (hlit(r, 2, &bad) % 128 != 0) {
            bad = 1;
            break;
        }
        if (r->op == GP_Q16) {
            k_q16<<<(unsigned)cdiv(hlit(r, 2, &bad) / 128, 8), 256, 0, s>>>(dr, denv);
        } else {
            k_dq16<<<(unsigned)cdiv(hlit(r, 2, &bad) / 128, 8), 256, 0, s>>>(dr, denv);
        }
        break;
    case GP_ROUTER_TOPK:
        if (hlit(r, 2, &bad) > 1024 || hlit(r, 3, &bad) > 256) {
            bad = 1;
        }
        {
            const gp_rec *nx = r + 1;
            if (topk_split_on() && hlit(r, 1, &bad) == 1 && nx < g->hcode + g->n_code &&
                nx->op == GP_HOT_SPLIT && hi(nx, g->henv, 0) == hi(r, g->henv, 5) &&
                hi(nx, g->henv, 1) == hi(r, g->henv, 4)) {
                /* the hot split of the token in the same kernel */
                k_router_topk<<<1, 256, 0, s>>>(dr, denv, dr + 1);
                gg_skip = nx;
                break;
            }
        }
        k_router_topk<<<(unsigned)hlit(r, 1, &bad), 256, 0, s>>>(dr, denv);
        break;
    case GP_SHORT_CONV:
        if (hlit(r, 6, &bad) > 8) {
            bad = 1;
        }
        if (hlit(r, 4, &bad) == 1) {
            k_short_conv<<<(unsigned)cdiv(hlit(r, 5, &bad), 128), 128, 0, s>>>(dr, denv);
        } else {
            /* a group: every row at once, then the state */
            k_short_conv_rows<<<dim3((unsigned)cdiv(hlit(r, 5, &bad), 128), (unsigned)hlit(r, 4, &bad)),
                                128, 0, s>>>(dr, denv);
            k_short_conv_state<<<(unsigned)cdiv(hlit(r, 5, &bad), 128), 128, 0, s>>>(dr, denv);
        }
        break;
    case GP_NM_MAMBA: {
        /* (kernels/nemotron/nm.cu) the state rows of 128 values: 4 a lane */
        int64_t t = hlit(r, 11, &bad), heads = hlit(r, 12, &bad), hdim = hlit(r, 13, &bad);
        int64_t groups = hlit(r, 14, &bad), nstate = hlit(r, 15, &bad), kern = hlit(r, 16, &bad);
        if (nstate != 128 || kern > 9 || groups <= 0 || heads % groups != 0) {
            bad = 1;
            break;
        }
        int64_t conv = heads * hdim + 2 * groups * nstate;
        if (t == 1 && hdim <= 64 && hdim % 8 == 0 && kern >= 2 && r->tag[23] == GP_T_NONE) {
            /* a step (nreal 1): the conv and the scan in one kernel, the conv's state rows with the norm */
            k_nm_mamba1<<<(unsigned)heads, 256, 0, s>>>(dr, denv);
            k_nm_gnorm<true><<<(unsigned)groups, 256, 0, s>>>(dr, denv);
            break;
        }
        k_nm_conv<<<(unsigned)cdiv(conv, 256), 256, 0, s>>>(dr, denv);
        if (nm_scan2_on() && hdim % (SCM_W * SCM_DPW) == 0) {
            k_nm_scanm<SCM_W, SCM_DPW, 16, 2><<<(unsigned)(heads * hdim / (SCM_W * SCM_DPW)), 32 * SCM_W, 0, s>>>(dr, denv);
        } else {
            k_nm_scan<<<(unsigned)cdiv(heads * hdim, 4), 128, 0, s>>>(dr, denv);
        }
        k_nm_gnorm<false><<<(unsigned)(t * groups), 256, 0, s>>>(dr, denv);
        break;
    }
    case GP_RELU2:
        k_nm_relu2<<<(unsigned)cdiv(hlit(r, 2, &bad), 256), 256, 0, s>>>(dr, denv);
        break;
    case GP_NM_ATTN: {
        int64_t hd = hlit(r, 6, &bad);
        if (hd % 32 != 0 || hd > 256) {
            bad = 1;
            break;
        }
        k_nm_attn<<<(unsigned)cdiv(hlit(r, 7, &bad) * hlit(r, 4, &bad), 4), 128, 0, s>>>(dr, denv);
        break;
    }
    case GP_NM_SPLIT:
        k_nm_split<<<1, 256, 0, s>>>(dr, denv);
        break;
    case GP_NM_TAKE:
        if (hlit(r, 6, &bad) > NM_TAKE_E || hlit(r, 5, &bad) > 65535) {
            bad = 1;
            break;
        }
        if (hlit(r, 13, &bad) % 16 != 0 || hlit(r, 14, &bad) % 16 != 0) {
            bad = 1;
            break;
        }
        k_nm_take<<<1, 1024, 0, s>>>(dr, denv);
        break;
    case GP_NM_STAGED:
        if (hlit(r, 5, &bad) > NM_TAKE_E || hlit(r, 4, &bad) > 65535 || hlit(r, 17, &bad) <= 0 ||
            hlit(r, 17, &bad) > 64 ||
            hlit(r, 15, &bad) % 16 != 0 || hlit(r, 16, &bad) % 16 != 0) {
            bad = 1;
            break;
        }
        k_nm_staged<<<1, 1024, 0, s>>>(dr, denv);
        break;
    case GP_NM_PULL:
        if (hlit(r, 13, &bad) % 16 != 0 || hlit(r, 14, &bad) % 16 != 0) {
            bad = 1;
            break;
        }
        k_nm_pull<<<(unsigned)(gg_caps.sm_count > 0 ? gg_caps.sm_count : 16), 256, 0, s>>>(dr, denv);
        break;
    case GP_NM_PLAN:
        if (hlit(r, 8, &bad) > NM_PLAN_E || hlit(r, 5, &bad) / hlit(r, 6, &bad) > NM_PLAN_T) {
            bad = 1;
            break;
        }
        k_nm_plan<<<1, 1024, 0, s>>>(dr, denv);
        break;
    case GP_NM_HOT_MOE: {
        int64_t k = hlit(r, 9, &bad), L = hlit(r, 10, &bad), inner = hlit(r, 11, &bad), t = hlit(r, 12, &bad);
        if (L % 256 != 0 || inner % 256 != 0) {
            bad = 1;
            break;
        }
        /* the int8 form: operand 13, qx (a null one, the float form's padding before operand 22, is none) */
        const int i8 = r->tag[13] == GP_T_SLOT || (r->tag[13] == GP_T_INT && r->v[13] != 0);
        if (i8 && t >= 2 && t <= NM_HG && t * k <= 128 && nm_hg_on() && !gg_nm_hg_off) {
            /* a small group by expert (k_nm_hg_*: each expert's rows decoded once for its pairs) */
            k_nm_hot_qx<<<(unsigned)cdiv(t * L / 32, 128), 128, 0, s>>>(dr, denv);
            /* (two planes: operands 17 and 18) */
            const bool hx2 = r->tag[17] == GP_T_SLOT || (r->tag[17] == GP_T_INT && r->v[17] != 0);
            switch (nm_hg_form()) {
            case 22: nm_hg_launch<2, 2>(t, k, L, inner, s, dr, denv, hx2); break;
            case 24: nm_hg_launch<2, 4>(t, k, L, inner, s, dr, denv, hx2); break;
            case 44: nm_hg_launch<4, 4>(t, k, L, inner, s, dr, denv, hx2); break;
            case 82: nm_hg_launch<8, 2>(t, k, L, inner, s, dr, denv, hx2); break;
            case 81: nm_hg_launch<8, 1>(t, k, L, inner, s, dr, denv, hx2); break;
            default: nm_hg_launch<4, 2>(t, k, L, inner, s, dr, denv, hx2); break;
            }
            k_nm_hg_sum<<<dim3((unsigned)cdiv(L, 256), (unsigned)t), 256, 0, s>>>(dr, denv);
            break;
        } else if (i8) {
            /* int8 x and act (dp4a) */
            k_nm_hot_qx<<<(unsigned)cdiv(t * L / 32, 128), 128, 0, s>>>(dr, denv);
            k_nm_hot_up8<<<dim3((unsigned)cdiv(inner, 4 * NM_HR), (unsigned)(t * k)), 128, 0, s>>>(dr, denv);
            k_nm_hot_qa<<<(unsigned)cdiv(t * k * inner / 32, 128), 128, 0, s>>>(dr, denv);
            /* (the sum of the slots in it) */
            if (k > NM_KMAX || L % NM_HR != 0 || inner % NM_HR != 0) {
                bad = 1;
                break;
            }
            k_nm_hot_down8<<<dim3((unsigned)(L / NM_HR), (unsigned)t), (unsigned)(32 * k), 0, s>>>(dr, denv);
        } else {
            /* the float form (no dp4a, or RECLANK_NM_I8=0): 2 rows a warp, the grid in shared memory
             * (kernels/nemotron/iq2_f32.cu) */
            k_nm_hot_up_f<<<dim3((unsigned)cdiv(inner, 16 * NMF_HR), (unsigned)(t * k)), 256, 0, s>>>(dr, denv);
            k_nm_hot_down_f<<<dim3((unsigned)cdiv(L, 16 * NMF_HR), (unsigned)(t * k)), 256, 0, s>>>(dr, denv);
            k_nm_hot_sum<<<dim3((unsigned)cdiv(L, 256), (unsigned)t), 256, 0, s>>>(dr, denv);
        }
        if (r->tag[19] == GP_T_SLOT || (r->tag[19] == GP_T_INT && r->v[19] != 0)) {
            /* (the sums as NM_QX's x too: here a kernel of its own) */
            k_nm_hot_oq<<<(unsigned)cdiv(t * L / 32, 128), 128, 0, s>>>(dr, denv);
        }
        break;
    }
    case GP_NM_HOT_NV4: {
        /* x, idx, val, slots, up, down, act, de, out, k, L, inner, t (GP_NM_HOT_MOE's); 13, 14 or none:
         * the device address of each expert's up and down rows (the slots mark the hot ones) */
        int64_t k = hlit(r, 9, &bad), L = hlit(r, 10, &bad), inner = hlit(r, 11, &bad), t = hlit(r, 12, &bad);
        if (L % 32 != 0 || inner % 32 != 0) {
            bad = 1;
            break;
        }
        if (nm_hot_b_on() && L <= 1024 && inner <= 3072 && !gg_caps.tc) {
            /* (up: x of L <= 1024 columns, one block a lane; down: the act of inner <= 3072, three. Pascal: blocks of
             * 16 rows, the registers capped, the next rows' loads beside the sums; nm.cu k_nm_hot_nv4b) */
            k_nm_hot_nv4b<false, 2, 1, 1, 8><<<dim3((unsigned)cdiv(inner, 16), (unsigned)(t * k)), 256,
                                               (size_t)L * 4, s>>>(dr, denv);
            k_nm_hot_nv4b<true, 1, 3, 2, 4><<<dim3((unsigned)cdiv(L, 16), (unsigned)(t * k)), 256,
                                              (size_t)inner * 4, s>>>(dr, denv);
        } else if (nm_hot_b_on() && L <= 1024 && inner <= 3072) {
            /* (the tensor-core GPUs: the shapes measured there) */
            k_nm_hot_nv4b<false, 8, 1><<<dim3((unsigned)cdiv(inner, 64), (unsigned)(t * k)), 256,
                                         (size_t)L * 4, s>>>(dr, denv);
            k_nm_hot_nv4b<true, 4, 3><<<dim3((unsigned)cdiv(L, 32), (unsigned)(t * k)), 256,
                                        (size_t)inner * 4, s>>>(dr, denv);
        } else {
            k_nm_hot_up_nv4<<<dim3((unsigned)cdiv(inner, 8), (unsigned)(t * k)), 256, 0, s>>>(dr, denv);
            k_nm_hot_down_nv4<<<dim3((unsigned)cdiv(L, 8), (unsigned)(t * k)), 256, 0, s>>>(dr, denv);
        }
        k_nm_hot_sum<<<dim3((unsigned)cdiv(L, 256), (unsigned)t), 256, 0, s>>>(dr, denv);
        break;
    }
    case GP_NM_KV:
        k_nm_kv<<<(unsigned)cdiv(hlit(r, 5, &bad) * hlit(r, 4, &bad), 256), 256, 0, s>>>(dr, denv);
        break;
    case GP_NM_ATTN2: {
        int64_t nq = hlit(r, 4, &bad), nk = hlit(r, 5, &bad), t = hlit(r, 7, &bad);
        if (hlit(r, 6, &bad) != NM_HD || nq != NM_QH * nk || (t * nm_nch((int)t) > NM_PARTS && t < NM_PARTS)) {
            bad = 1;
            break;
        }
        if (t >= NM_FA_MIN && nm_fa_on()) {
            /* a group: the tensor cores (k_nm_fattn: 8 tokens a block, no chunks to merge) */
            k_nm_fattn<<<dim3((unsigned)cdiv(t, 8), (unsigned)nk), 256, 0, s>>>(dr, denv);
            break;
        }
        k_nm_attn2<<<dim3((unsigned)nm_nch((int)t), (unsigned)nk, (unsigned)t), 256, 0, s>>>(dr, denv);
        k_nm_attn_merge<<<dim3((unsigned)nq, (unsigned)t), NM_HD, 0, s>>>(dr, denv);
        break;
    }
    case GP_NM_GROUP_MOE: {
        int64_t k = hlit(r, 13, &bad), L = hlit(r, 14, &bad), inner = hlit(r, 15, &bad);
        int64_t t = hlit(r, 16, &bad), E = hlit(r, 17, &bad);
        /* operand 21: the type of the experts (none: KQ_IQ2R; KQ_NV4: Super's, k_nm_gtile_nv4) */
        const int64_t xtype = r->tag[21] != GP_T_NONE ? hlit(r, 21, &bad) : KQ_IQ2R;
        if (xtype == KQ_NV4) {
            const int x2 = r->tag[19] != GP_T_NONE && hlit(r, 19, &bad) != 0;
            if (nm_nv4p_on() && (r->tag[22] == GP_T_NONE || hlit(r, 22, &bad) == 0 || hlit(r, 22, &bad) == 3)) {
                /* no tensor cores (Pascal; RECLANK_NM_NV4P=1: a check): k_nm_gtile_nv4p on the rows where they are (the
                 * slots, the mapped host memory; the stage is the tensor cores'); operand 23 (or none): a chunk of the
                 * experts and a window of its pairs (x0 | nx << 16 | pass << 32 | cap << 40: the pairs' scratch a
                 * window's; x's planes and the sort with the first chunk's first window, the sums of each window or of
                 * the last chunk) */
                int x0 = 0, nx = (int)E, pass = 0, cap = 0;
                if (r->tag[23] != GP_T_NONE) {
                    const int64_t c = hlit(r, 23, &bad);
                    x0 = (int)(c & 0xffff);
                    nx = (int)((c >> 16) & 0xffff);
                    pass = (int)((c >> 32) & 0xff);
                    cap = (int)(c >> 40);
                    if (nx <= 0 || x0 + nx > E) {
                        bad = 1;
                        break;
                    }
                }
                if (L % NV4P_KS != 0 || inner % NV4P_KS != 0 || L % 16 != 0 || inner % 32 != 0 || L > 1024 || E > 4096 ||
                    nm_gtile_nv4p_smem((int)inner, true) + 20 * 1024 > (size_t)48 * 1024 ||
                    nm_gtile_nv4p_smem((int)L, false) + 24 * 1024 > (size_t)48 * 1024) {
                    bad = 1;
                    break;
                }
                if (x0 == 0 && pass == 0) {
                    k_nm_gqx<<<(unsigned)cdiv(t * L / 32, 128), 128, 0, s>>>(dr, denv);
                    k_nm_gsort<<<1, 1024, 0, s>>>(dr, denv);
                }
                const size_t pu = nm_gtile_nv4p_smem((int)L, false), pd = nm_gtile_nv4p_smem((int)inner, true);
                dim3 gu((unsigned)(inner / 32), (unsigned)nx), gd((unsigned)(L / 16), (unsigned)nx);   /* (x rows, y experts) */
                /* (operand 22 = 3: the experts of a slot in operand 7's table, in the GPU's memory, by k_nm_gtile_nv4pc, the
                 * others by k_nm_gtile_nv4p: up 2 batches of pairs a pass, down 1) */
                const bool res = r->tag[22] != GP_T_NONE && hlit(r, 22, &bad) == 3;
                if (x2) {
                    k_nm_gtile_nv4p<false, true><<<gu, 128, pu, s>>>(dr, denv);
                    if (res) {
                        k_nm_gtile_nv4pc<false, true, 2><<<gu, 128, 0, s>>>(dr, denv);
                    }
                    k_nm_gtile_nv4p<true, true><<<gd, 128, pd, s>>>(dr, denv);
                    if (res) {
                        k_nm_gtile_nv4pc<true, true, 1><<<gd, 128, 0, s>>>(dr, denv);
                    }
                } else {
                    k_nm_gtile_nv4p<false, false><<<gu, 128, pu, s>>>(dr, denv);
                    if (res) {
                        k_nm_gtile_nv4pc<false, false, 2><<<gu, 128, 0, s>>>(dr, denv);
                    }
                    k_nm_gtile_nv4p<true, false><<<gd, 128, pd, s>>>(dr, denv);
                    if (res) {
                        k_nm_gtile_nv4pc<true, false, 1><<<gd, 128, 0, s>>>(dr, denv);
                    }
                }
                if (cap > 0) {
                    k_nm_gsumw<<<dim3((unsigned)cdiv(L, 256), (unsigned)t), 256, 0, s>>>(dr, denv);
                } else if (x0 + nx == E) {
                    k_nm_gsum<<<dim3((unsigned)cdiv(L, 256), (unsigned)t), 256, 0, s>>>(dr, denv);
                }
                break;
            }
            if (L % 32 != 0 || L > 1024 || inner % 32 != 0 || E > 4096 || !nm_tc_on()) {
                bad = 1;
                break;
            }
            const size_t su = nm_gtile_nv4_smem((int)L), sd = nm_gtile_nv4_smem((int)inner);
            static size_t set_u = 0, set_d = 0;      /* (the opt-in of the dynamic shared memory, once a size) */
            if (su > 48 * 1024 && su > set_u) {
                cudaFuncSetAttribute(k_nm_gtile_nv4<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)su);
                cudaFuncSetAttribute(k_nm_gtile_nv4<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)su);
                set_u = su;
            }
            if (sd > 48 * 1024 && sd > set_d) {
                cudaFuncSetAttribute(k_nm_gtile_nv4<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sd);
                cudaFuncSetAttribute(k_nm_gtile_nv4<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sd);
                set_d = sd;
            }
            /* operand 23 (or none): a chunk of the experts and a window of its pairs, x0 | nx << 16 | pass << 32 |
             * cap << 40 (nm.cu nm_window; the stage of a layer in chunks on a GPU of 12 GB, NemotronGPU.stage_c): the
             * tiles of its experts; x's planes and the sort with the first chunk's first window; the sums with the last
             * chunk, or (cap) of each window (k_nm_gsumw). The staged tiles only (operand 22); a window NV4T's */
            int x0 = 0, nx = (int)E, pass = 0, cap = 0;
            if (r->tag[23] != GP_T_NONE) {
                const int64_t c = hlit(r, 23, &bad);
                x0 = (int)(c & 0xffff);
                nx = (int)((c >> 16) & 0xffff);
                pass = (int)((c >> 32) & 0xff);
                cap = (int)(c >> 40);
                if (nx <= 0 || x0 + nx > E || r->tag[22] == GP_T_NONE || hlit(r, 22, &bad) == 0 ||
                    (cap > 0 && hlit(r, 22, &bad) != 2)) {
                    bad = 1;
                    break;
                }
            }
            if (x0 == 0 && pass == 0) {
                k_nm_gqx<<<(unsigned)cdiv(t * L / 32, 128), 128, 0, s>>>(dr, denv);
                k_nm_gsort<<<1, 1024, 0, s>>>(dr, denv);
            }
            dim3 gu((unsigned)E, (unsigned)cdiv(inner, GM_BM)), gd((unsigned)E, (unsigned)cdiv(L, GM_BM));
            /* (the up tiles quantize the act themselves: operand 7 unused). Operand 22 (or none): the experts in
             * the GPU's memory (the stage buffers: k_nm_gtile_nv4c, 64 x 64 tiles) */
            if (r->tag[22] != GP_T_NONE && hlit(r, 22, &bad) == 2 && L % 64 == 0 && inner % 64 == 0) {
                /* the experts in NV4T (the stage buffers by k_nm_tile_pull): k_nm_gtile_nv4t */
                dim3 cu((unsigned)(inner / 64), (unsigned)nx), cd((unsigned)(L / 64), (unsigned)nx);
                if (x2) {
                    k_nm_gtile_nv4t<false, true><<<cu, 256, 0, s>>>(dr, denv);
                    k_nm_gtile_nv4t<true, true><<<cd, 256, 0, s>>>(dr, denv);
                } else {
                    k_nm_gtile_nv4t<false, false><<<cu, 256, 0, s>>>(dr, denv);
                    k_nm_gtile_nv4t<true, false><<<cd, 256, 0, s>>>(dr, denv);
                }
            } else if (r->tag[22] != GP_T_NONE && hlit(r, 22, &bad) != 0 && L % 64 == 0 && inner % 64 == 0 && nm_gc_on()) {
                dim3 cu((unsigned)(inner / 64), (unsigned)nx), cd((unsigned)(L / 64), (unsigned)nx);
                if (x2) {
                    k_nm_gtile_nv4c<false, true><<<cu, 256, 0, s>>>(dr, denv);
                    k_nm_gtile_nv4c<true, true><<<cd, 256, 0, s>>>(dr, denv);
                } else {
                    k_nm_gtile_nv4c<false, false><<<cu, 256, 0, s>>>(dr, denv);
                    k_nm_gtile_nv4c<true, false><<<cd, 256, 0, s>>>(dr, denv);
                }
            } else if (nx != E) {
                bad = 1;            /* (a chunk: the staged tiles only) */
                break;
            } else if (x2) {
                k_nm_gtile_nv4<false, true><<<gu, 256, su, s>>>(dr, denv);
                k_nm_gtile_nv4<true, true><<<gd, 256, sd, s>>>(dr, denv);
            } else {
                k_nm_gtile_nv4<false, false><<<gu, 256, su, s>>>(dr, denv);
                k_nm_gtile_nv4<true, false><<<gd, 256, sd, s>>>(dr, denv);
            }
            if (cap > 0) {
                k_nm_gsumw<<<dim3((unsigned)cdiv(L, 256), (unsigned)t), 256, 0, s>>>(dr, denv);
            } else if (x0 + nx == E) {
                k_nm_gsum<<<dim3((unsigned)cdiv(L, 256), (unsigned)t), 256, 0, s>>>(dr, denv);
            }
            break;
        }
        if (L % 256 != 0 || L > 1024 || inner % 256 != 0 || inner > 256 * NM_GMAXB || E > 4096) {
            bad = 1;
            break;
        }
        /* operand 22 (or none): 1, the experts in the GPU's memory (Bolt's staged groups: a hot expert's slot, a cold
         * one's place in a stage buffer; NemotronGPU.bstage); operand 23 (or none): a chunk of them, x0 | nx << 16 (the
         * tiles of its experts; x's planes and the sort with the first chunk, the sums with the last) */
        int qx0 = 0, qnx = (int)E;
        if (r->tag[23] != GP_T_NONE) {
            const int64_t c = hlit(r, 23, &bad);
            qx0 = (int)(c & 0xffff);
            qnx = (int)((c >> 16) & 0xffff);
            if (qnx <= 0 || qx0 + qnx > E || (c >> 32) != 0 || !(nm_tc_on() || gg_caps.dp4a)) {
                bad = 1;
                break;
            }
        }
        if (r->tag[22] != GP_T_NONE && hlit(r, 22, &bad) != 0 && !nm_tc_on() && gg_caps.dp4a) {
            /* no tensor cores (Pascal): k_nm_gtile_q2p on the rows where they are (k_nm_gtile with
             * RECLANK_NM_Q2V=0), the float act quantized between the up and the down tiles (k_nm_gqa) */
            const int x2 = r->tag[19] != GP_T_NONE && hlit(r, 19, &bad) != 0;
            if (L % Q2P_BM != 0 || inner % Q2P_BM != 0) {
                bad = 1;
                break;
            }
            if (qx0 == 0) {
                k_nm_gqx<<<(unsigned)cdiv(t * L / 32, 128), 128, 0, s>>>(dr, denv);
                k_nm_gsort<<<1, 1024, 0, s>>>(dr, denv);
            }
            const unsigned gqa = (unsigned)cdiv(t * k * inner / 32, 128);
            if (nm_q2v_on()) {
                nm_q2p_launch(x2, L, inner, t * k * inner, qnx, s, dr, denv);
            } else {
                const size_t su = nm_gtile_smem((int)L), sd = nm_gtile_smem((int)inner);
                dim3 gu((unsigned)qnx, (unsigned)cdiv(inner, GM_BM)), gd((unsigned)qnx, (unsigned)cdiv(L, GM_BM));
                if (x2) {
                    k_nm_gtile<false, true><<<gu, 256, su, s>>>(dr, denv);
                    k_nm_gqa<<<gqa, 128, 0, s>>>(dr, denv);
                    k_nm_gtile<true, true><<<gd, 256, sd, s>>>(dr, denv);
                } else {
                    k_nm_gtile<false, false><<<gu, 256, su, s>>>(dr, denv);
                    k_nm_gqa<<<gqa, 128, 0, s>>>(dr, denv);
                    k_nm_gtile<true, false><<<gd, 256, sd, s>>>(dr, denv);
                }
            }
            if (qx0 + qnx == E) {
                k_nm_gsum<<<dim3((unsigned)cdiv(L, 256), (unsigned)t), 256, 0, s>>>(dr, denv);
            }
            break;
        }
        if (r->tag[22] != GP_T_NONE && hlit(r, 22, &bad) != 0 && nm_tc_on()) {
            const int x2 = r->tag[19] != GP_T_NONE && hlit(r, 19, &bad) != 0;
            if (qx0 == 0) {
                k_nm_gqx<<<(unsigned)cdiv(t * L / 32, 128), 128, 0, s>>>(dr, denv);
                k_nm_gsort<<<1, 1024, 0, s>>>(dr, denv);
            }
            if (nm_q2v_on()) {
                /* (k_nm_gtile_q2v: the rows where they are, 64 x 32 tiles; the row tiles of an expert fastest) */
                dim3 cu((unsigned)(inner / Q2V_BM), (unsigned)qnx), cd((unsigned)(L / Q2V_BM), (unsigned)qnx);
                if (x2) {
                    k_nm_gtile_q2v<false, true><<<cu, 128, 0, s>>>(dr, denv);
                    k_nm_gtile_q2v<true, true><<<cd, 128, 0, s>>>(dr, denv);
                } else {
                    k_nm_gtile_q2v<false, false><<<cu, 128, 0, s>>>(dr, denv);
                    k_nm_gtile_q2v<true, false><<<cd, 128, 0, s>>>(dr, denv);
                }
            } else {
                const size_t su = nm_gtile_smem((int)L), sd = nm_gtile_smem((int)inner);
                dim3 gu((unsigned)qnx, (unsigned)cdiv(inner, GM_BM)), gd((unsigned)qnx, (unsigned)cdiv(L, GM_BM));
                if (x2) {
                    k_nm_gtile_tc<false, true><<<gu, 256, su, s>>>(dr, denv);
                    k_nm_gtile_tc<true, true><<<gd, 256, sd, s>>>(dr, denv);
                } else {
                    k_nm_gtile_tc<false, false><<<gu, 256, su, s>>>(dr, denv);
                    k_nm_gtile_tc<true, false><<<gd, 256, sd, s>>>(dr, denv);
                }
            }
            if (qx0 + qnx == E) {
                k_nm_gsum<<<dim3((unsigned)cdiv(L, 256), (unsigned)t), 256, 0, s>>>(dr, denv);
            }
            break;
        }
        if (qnx != E) {
            bad = 1;                /* (a chunk: the experts in the GPU's memory only) */
            break;
        }
        if (!nm_tc_on() && !gg_caps.dp4a) {
            /* no tensor cores and no dp4a (Maxwell): the float tiles on float x and act (k_nm_gtile_f,
             * kernels/nemotron/iq2_f32.cu; no int8 x or act) */
            k_nm_gsort<<<1, 1024, 0, s>>>(dr, denv);
            k_nm_gtile_f<false><<<dim3((unsigned)E, (unsigned)cdiv(inner, NMF_BM)), 256, nmf_gtile_smem((int)L), s>>>(dr, denv);
            k_nm_gtile_f<true><<<dim3((unsigned)E, (unsigned)cdiv(L, NMF_BM)), 256, nmf_gtile_smem((int)inner), s>>>(dr, denv);
            k_nm_gsum<<<dim3((unsigned)cdiv(L, 256), (unsigned)t), 256, 0, s>>>(dr, denv);
            break;
        }
        k_nm_gqx<<<(unsigned)cdiv(t * L / 32, 128), 128, 0, s>>>(dr, denv);
        k_nm_gsort<<<1, 1024, 0, s>>>(dr, denv);
        {
            /* the tiles (k_nm_gtile): the raw rows of 32 of an expert in shared memory once */
            const int x2 = r->tag[19] != GP_T_NONE && hlit(r, 19, &bad) != 0;
            const size_t su = nm_gtile_smem((int)L), sd = nm_gtile_smem((int)inner);
            dim3 gu((unsigned)E, (unsigned)cdiv(inner, GM_BM)), gd((unsigned)E, (unsigned)cdiv(L, GM_BM));
            if (nm_tc_on()) {
                /* (the up tiles quantize the act themselves, operands 8, 9, 20: no k_nm_gqa, which would
                 * quantize operand 7 over them, the float act these tiles no longer write) */
                if (x2) {
                    k_nm_gtile_tc<false, true><<<gu, 256, su, s>>>(dr, denv);
                    k_nm_gtile_tc<true, true><<<gd, 256, sd, s>>>(dr, denv);
                } else {
                    k_nm_gtile_tc<false, false><<<gu, 256, su, s>>>(dr, denv);
                    k_nm_gtile_tc<true, false><<<gd, 256, sd, s>>>(dr, denv);
                }
            } else if (x2) {
                k_nm_gtile<false, true><<<gu, 256, su, s>>>(dr, denv);
                k_nm_gqa<<<(unsigned)cdiv(t * k * inner / 32, 128), 128, 0, s>>>(dr, denv);
                k_nm_gtile<true, true><<<gd, 256, sd, s>>>(dr, denv);
            } else {
                k_nm_gtile<false, false><<<gu, 256, su, s>>>(dr, denv);
                k_nm_gqa<<<(unsigned)cdiv(t * k * inner / 32, 128), 128, 0, s>>>(dr, denv);
                k_nm_gtile<true, false><<<gd, 256, sd, s>>>(dr, denv);
            }
        }
        k_nm_gsum<<<dim3((unsigned)cdiv(L, 256), (unsigned)t), 256, 0, s>>>(dr, denv);
        break;
    }
    case GP_NM_GEMM8: {
        /* (RECLANK_NM_KS: the column shares of k_nm_gemm8_tc8, a test) */
        /* q, s, w, type, rows, cols, t, out (kernels/nemotron/nm.cu) */
        int64_t type = hlit(r, 3, &bad), rows = hlit(r, 4, &bad), cols = hlit(r, 5, &bad), t = hlit(r, 6, &bad);
        dim3 gr((unsigned)cdiv(rows, G8_BM), (unsigned)cdiv(t, G8_BN));
        const int x2 = r->tag[8] != GP_T_NONE && hlit(r, 8, &bad) != 0;
        if (cols % (type == KQ_IQ2R ? 256 : 32) != 0) {
            bad = 1;
        } else if (nm_tc_on() && t <= 8 && cols % 128 == 0 && (type == KQ_NV4 || type == KQ_IQ2R || type == KQ_Q8_0)) {
            /* rows on at most 8 tokens: k_nm_t8v (the weights streamed; the column shares of
             * nm_t8_ks), else k_nm_t8 */
            bool done = false;
            if (nm_t8v_on()) {
                if (type == KQ_NV4) {
                    done = x2 ? nm_t8v_launch<KQ_NV4, true>(rows, cols, t, s, dr, denv, g->nv8, g->nv8_n)
                              : nm_t8v_launch<KQ_NV4, false>(rows, cols, t, s, dr, denv, g->nv8, g->nv8_n);
                } else if (type == KQ_IQ2R) {
                    done = x2 ? nm_t8v_launch<KQ_IQ2R, true>(rows, cols, t, s, dr, denv, g->nv8, g->nv8_n)
                              : nm_t8v_launch<KQ_IQ2R, false>(rows, cols, t, s, dr, denv, g->nv8, g->nv8_n);
                } else {
                    done = x2 ? nm_t8v_launch<KQ_Q8_0, true>(rows, cols, t, s, dr, denv, g->nv8, g->nv8_n)
                              : nm_t8v_launch<KQ_Q8_0, false>(rows, cols, t, s, dr, denv, g->nv8, g->nv8_n);
                }
            }
            if (done) {
                break;
            }
            const int64_t blocks = cdiv(rows, NV8_BM);
            int ks = blocks >= 120 ? 1 : blocks >= 60 ? 2 : 4;
            float *part = g->nv8;
            if ((size_t)ks * t * rows > g->nv8_n) {
                ks = 1;
            }
            dim3 gv((unsigned)blocks, (unsigned)ks);
            if (type == KQ_NV4) {
                if (x2) k_nm_t8<KQ_NV4, true><<<gv, 256, 0, s>>>(dr, denv, part);
                else k_nm_t8<KQ_NV4, false><<<gv, 256, 0, s>>>(dr, denv, part);
            } else if (type == KQ_IQ2R) {
                if (x2) k_nm_t8<KQ_IQ2R, true><<<gv, 256, 0, s>>>(dr, denv, part);
                else k_nm_t8<KQ_IQ2R, false><<<gv, 256, 0, s>>>(dr, denv, part);
            } else {
                if (x2) k_nm_t8<KQ_Q8_0, true><<<gv, 256, 0, s>>>(dr, denv, part);
                else k_nm_t8<KQ_Q8_0, false><<<gv, 256, 0, s>>>(dr, denv, part);
            }
            if (ks > 1) {
                k_nm_t8_sum<<<(unsigned)cdiv(t * rows, 256), 256, 0, s>>>(dr, denv, part, ks);
            }
        } else if (!nm_tc_on() && t <= 8 && nm_t8d_on() && (type != KQ_IQ2R || cols % 256 == 0)) {
            /* no tensor cores (Pascal): a group of at most 8 tokens with dp4a, the blocks of a lane
             * decoded once for all the tokens (k_nm_t8d; RECLANK_NM_T8D: the rows of a warp) */
            const int R8 = nm_t8d_on();
            const unsigned nbk = (unsigned)cdiv(rows, 8 * R8), cap = (unsigned)(nv4_sms() * 8);
            const unsigned nb8 = nbk < cap ? nbk : cap;
            /* (k_nm_t8s: x in shared memory, the magic number's floats; the same bits, RECLANK_NM_T8S=0 the old) */
            if (R8 == 2 && (type == KQ_NV4 ? nm_t8s_launch<KQ_NV4>(rows, cols, t, x2, s, dr, denv)
                            : type == KQ_IQ2R ? nm_t8s_launch<KQ_IQ2R>(rows, cols, t, x2, s, dr, denv)
                                              : nm_t8s_launch<KQ_Q8_0>(rows, cols, t, x2, s, dr, denv)) == 0) {
                break;
            }
            if (type == KQ_NV4) {
                if (R8 == 1) k_nm_t8d<KQ_NV4, 1><<<nb8, 256, 0, s>>>(dr, denv);
                else if (R8 == 4) k_nm_t8d<KQ_NV4, 4><<<nb8, 256, 0, s>>>(dr, denv);
                else k_nm_t8d<KQ_NV4, 2><<<nb8, 256, 0, s>>>(dr, denv);
            } else if (type == KQ_IQ2R) {
                if (R8 == 1) k_nm_t8d<KQ_IQ2R, 1><<<nb8, 256, 0, s>>>(dr, denv);
                else if (R8 == 4) k_nm_t8d<KQ_IQ2R, 4><<<nb8, 256, 0, s>>>(dr, denv);
                else k_nm_t8d<KQ_IQ2R, 2><<<nb8, 256, 0, s>>>(dr, denv);
            } else {
                if (R8 == 1) k_nm_t8d<KQ_Q8_0, 1><<<nb8, 256, 0, s>>>(dr, denv);
                else if (R8 == 4) k_nm_t8d<KQ_Q8_0, 4><<<nb8, 256, 0, s>>>(dr, denv);
                else k_nm_t8d<KQ_Q8_0, 2><<<nb8, 256, 0, s>>>(dr, denv);
            }
        } else if (nm_tc_on() && t <= 8) {
            /* a group of at most 8 tokens: one n8 tile */
            /* the column shares of a row group: 4 warps a group for the narrow matrices */
            const int64_t groups = cdiv(rows, 16);
            const int ks = nm_ks_env() > 0 ? nm_ks_env() : groups >= 1024 ? 1 : groups >= 512 ? 2 : 4;
            dim3 g8((unsigned)cdiv(rows, G8S_BM / ks), (unsigned)ks);
            if (type == KQ_IQ2R) {
                if (x2) k_nm_gemm8_tc8<KQ_IQ2R, true><<<g8, 128, 0, s>>>(dr, denv);
                else k_nm_gemm8_tc8<KQ_IQ2R, false><<<g8, 128, 0, s>>>(dr, denv);
            } else if (type == KQ_NV4) {
                if (x2) k_nm_gemm8_tc8<KQ_NV4, true><<<g8, 128, 0, s>>>(dr, denv);
                else k_nm_gemm8_tc8<KQ_NV4, false><<<g8, 128, 0, s>>>(dr, denv);
            } else if (type == KQ_Q8_0) {
                if (x2) k_nm_gemm8_tc8<KQ_Q8_0, true><<<g8, 128, 0, s>>>(dr, denv);
                else k_nm_gemm8_tc8<KQ_Q8_0, false><<<g8, 128, 0, s>>>(dr, denv);
            } else {
                bad = 1;
            }
        } else if (nm_tc_on() && type == KQ_NV4 && rows % 64 == 0 && cols % 64 == 0 && nm_gc_on()) {
            /* KQ_NV4 rows of a group: 64 x 64 tiles (k_nm_gemm8_nv4c) */
            dim3 gc((unsigned)(rows / 64), (unsigned)cdiv(t, 64));
            if (x2) k_nm_gemm8_nv4c<true><<<gc, 256, 0, s>>>(dr, denv);
            else k_nm_gemm8_nv4c<false><<<gc, 256, 0, s>>>(dr, denv);
        } else if (nm_tc_on()) {
            /* the tensor cores (sm_80 up) */
            if (type == KQ_IQ2R) {
                if (x2) k_nm_gemm8_tc<KQ_IQ2R, true><<<gr, 256, 0, s>>>(dr, denv);
                else k_nm_gemm8_tc<KQ_IQ2R, false><<<gr, 256, 0, s>>>(dr, denv);
            } else if (type == KQ_NV4) {
                if (x2) k_nm_gemm8_tc<KQ_NV4, true><<<gr, 256, 0, s>>>(dr, denv);
                else k_nm_gemm8_tc<KQ_NV4, false><<<gr, 256, 0, s>>>(dr, denv);
            } else if (type == KQ_Q8_0) {
                if (x2) k_nm_gemm8_tc<KQ_Q8_0, true><<<gr, 256, 0, s>>>(dr, denv);
                else k_nm_gemm8_tc<KQ_Q8_0, false><<<gr, 256, 0, s>>>(dr, denv);
            } else {
                bad = 1;
            }
        } else if (r->tag[8] != GP_T_NONE && hlit(r, 8, &bad) != 0) {
            /* x as two int8 planes (operand 8: the low one) */
            if (type == KQ_IQ2R) {
                k_nm_gemm8k<KQ_IQ2R, true><<<gr, 256, 0, s>>>(dr, denv);
            } else if (type == KQ_NV4) {
                k_nm_gemm8k<KQ_NV4, true><<<gr, 256, 0, s>>>(dr, denv);
            } else if (type == KQ_Q8_0) {
                k_nm_gemm8k<KQ_Q8_0, true><<<gr, 256, 0, s>>>(dr, denv);
            } else {
                bad = 1;
            }
        } else if (nm_g8d_on() && (type == KQ_IQ2R || type == KQ_NV4 || type == KQ_Q8_0)) {
            /* one plane: the next step's words loaded while the step at hand is summed (nm.cu k_nm_gemm8d, the same
             * bits as k_nm_gemm8k) */
            if (type == KQ_IQ2R) {
                nm_g8d_launch<KQ_IQ2R>(rows, t, s, dr, denv);
            } else if (type == KQ_NV4) {
                nm_g8d_launch<KQ_NV4>(rows, t, s, dr, denv);
            } else {
                nm_g8d_launch<KQ_Q8_0>(rows, t, s, dr, denv);
            }
        } else if (type == KQ_IQ2R) {
            k_nm_gemm8k<KQ_IQ2R, false><<<gr, 256, 0, s>>>(dr, denv);
        } else if (type == KQ_NV4) {
            k_nm_gemm8k<KQ_NV4, false><<<gr, 256, 0, s>>>(dr, denv);
        } else if (type == KQ_Q8_0) {
            k_nm_gemm8k<KQ_Q8_0, false><<<gr, 256, 0, s>>>(dr, denv);
        } else {
            bad = 1;
        }
        break;
    }
    case GP_NM_QX:
        k_nm_qx<<<(unsigned)cdiv(hlit(r, 1, &bad) * hlit(r, 2, &bad) / 32, 128), 128, 0, s>>>(dr, denv);
        break;
    case GP_NM_DPREP: {
        /* (no q: a null address) */
        const int64_t nh = (r->tag[0] == GP_T_NONE || hlit(r, 0, &bad) == 0 ? 0 : hlit(r, 9, &bad)) + hlit(r, 10, &bad);
        const int64_t hd = hlit(r, 11, &bad);
        if (hd > 512 || hd % 32 != 0) {
            bad = 1;
            break;
        }
        k_nm_dprep<<<(unsigned)(hlit(r, 8, &bad) * nh), (unsigned)hd, 0, s>>>(dr, denv);
        break;
    }
    case GP_NM_DATTN:
        if (hlit(r, 11, &bad) + hlit(r, 5, &bad) > NM_DWIN) {
            bad = 1;
            break;
        }
        if (r->tag[13] != GP_T_NONE && hlit(r, 13, &bad) == 1) {
            /* (DFlash 2, head dim 128; DSpark of Qwen3.8-27B, 256 in groups of 5: a block a token and key head,
             * its query heads together) */
            const int64_t rep = hlit(r, 6, &bad) / hlit(r, 7, &bad), hd = hlit(r, 8, &bad);
            const unsigned gx = (unsigned)(hlit(r, 5, &bad) * hlit(r, 7, &bad));
            if (hlit(r, 6, &bad) % hlit(r, 7, &bad) != 0) {
                bad = 1;
            } else if (hd == 128 && rep == 4) {
                k_nm_dattn_g<4, 128><<<gx, 256, 4 * NM_DWIN * sizeof(float), s>>>(dr, denv);
            } else if (hd == 128 && rep == 2) {
                k_nm_dattn_g<2, 128><<<gx, 256, 2 * NM_DWIN * sizeof(float), s>>>(dr, denv);
            } else if (hd == 256 && rep == 5) {
                /* (the scores, 5 x NM_DWIN, hold the warps' sums, 8 x 5 x 256) */
                k_nm_dattn_g<5, 256><<<gx, 256, 5 * NM_DWIN * sizeof(float), s>>>(dr, denv);
            } else {
                bad = 1;
            }
            break;
        }
        if (hlit(r, 8, &bad) != 128) {
            bad = 1;
            break;
        }
        k_nm_dattn<<<(unsigned)(hlit(r, 5, &bad) * hlit(r, 6, &bad)), 128, 0, s>>>(dr, denv);
        break;
    case GP_NM_DCONV:
        k_nm_dconv<<<(unsigned)cdiv(hlit(r, 4, &bad) * hlit(r, 5, &bad), 256), 256, 0, s>>>(dr, denv);
        break;
    case GP_NM_LTOPK:
        /* (LiLiCorr's 8 candidates a slot, DFlash 2's 16) */
        if (hlit(r, 3, &bad) > 16) {
            bad = 1;
            break;
        }
        if (hlit(r, 3, &bad) <= NM_LK) {
            k_nm_ltopk<NM_LK><<<(unsigned)hlit(r, 1, &bad), 1024, 0, s>>>(dr, denv);
        } else {
            k_nm_ltopk<16><<<(unsigned)hlit(r, 1, &bad), 1024, 0, s>>>(dr, denv);
        }
        break;
    case GP_NM_LATT:
        if (hlit(r, 3, &bad) > NM_LN || hlit(r, 5, &bad) > 128) {
            bad = 1;
            break;
        }
        k_nm_latt<<<dim3((unsigned)hlit(r, 3, &bad), (unsigned)hlit(r, 4, &bad)), 128, 0, s>>>(dr, denv);
        break;
    case GP_NM_LROWS:
        k_nm_lrows<<<(unsigned)cdiv(hlit(r, 4, &bad) * hlit(r, 5, &bad), 256), 256, 0, s>>>(dr, denv);
        break;
    case GP_NM_LCAT:
        k_nm_lcat<<<(unsigned)cdiv(hlit(r, 3, &bad) * hlit(r, 4, &bad), 256), 256, 0, s>>>(dr, denv);
        break;
    case GP_NM_LSCORE:
        if (hlit(r, 5, &bad) > NM_LK) {
            bad = 1;
            break;
        }
        k_nm_lscore<<<(unsigned)hlit(r, 4, &bad), 256, 0, s>>>(dr, denv);
        break;
    case GP_NM_ADDNORM:
        k_nm_addnorm<<<(unsigned)hlit(r, 5, &bad), 1024, 0, s>>>(dr, denv);
        break;
    case GP_NM_IQ2_LIN:
        if (hlit(r, 4, &bad) % 256 != 0) {
            bad = 1;
            break;
        }
        if (hlit(r, 5, &bad) > MT_MAX && hlit(r, 4, &bad) <= 256 * NM_LMAXB) {
            k_nm_iq2_gemm<<<(unsigned)cdiv(hlit(r, 3, &bad), NM_GROWS), 256, 0, s>>>(dr, denv);
        } else if (nm_q2_form() == 0) {
            k_nm_iq2_lin<<<(unsigned)cdiv(hlit(r, 3, &bad), 4 * NM_LR), 128, 0, s>>>(dr, denv);
        } else {
            /* (RECLANK_NM_Q2 = R U B: the rows of a warp, the chunks in flight, the blocks an SM; a test) */
            const int f = nm_q2_form() % 1000, R = f / 100, U = (f / 10) % 10, B = f % 10;
            const bool x2 = r->tag[7] == GP_T_SLOT || (r->tag[7] == GP_T_INT && r->v[7] != 0);    /* (none: T_INT 0) */
            unsigned nb = (unsigned)cdiv(hlit(r, 3, &bad), 8 * R), cap = (unsigned)(nv4_sms() * B);
            nb = nb < cap || B == 0 ? nb : cap;
#define Q2L(RR, UU) else if (R == RR && U == UU) nm_q2_lin_launch<RR, UU>(x2, nb, s, dr, denv)
            if (0) {}
            Q2L(1, 1); Q2L(1, 2); Q2L(1, 4); Q2L(2, 1); Q2L(2, 2); Q2L(2, 4); Q2L(4, 1); Q2L(4, 2); Q2L(8, 1);
            else bad = 1;
#undef Q2L
        }
        break;
    case GP_ROUTER_SIG:
        if (hlit(r, 2, &bad) > 1024 || hlit(r, 3, &bad) > 32) {
            bad = 1;
        }
        if (hlit(r, 2, &bad) > 128 && router_rank_on()) {
            /* (operand 10, the split: one block for all the rows) */
            int n = 64;
            while (n < hlit(r, 2, &bad)) {
                n *= 2;
            }
            if (r->tag[10] != GP_T_NONE && hlit(r, 1, &bad) > 32) {
                bad = 1;
                break;
            }
            const gp_rec *n1 = r + 1;
            if (r->tag[10] != GP_T_NONE && n1 < g->hcode + g->n_code && n1->op == GP_SIGNAL && ds_route_fuse_on()) {
                /* (a step's router and its split, and the signal after: k_nm_route_signal, one kernel) */
                k_nm_route_signal<<<1, (unsigned)(n / 2), 0, s>>>(dr, denv, dr + 1);
                gg_skip = n1;
                break;
            }
            k_router_sig_r<<<r->tag[10] != GP_T_NONE ? 1u : (unsigned)hlit(r, 1, &bad), (unsigned)(n / 2), 0, s>>>(dr, denv);
        } else if (r->tag[9] != GP_T_NONE || r->tag[10] != GP_T_NONE) {
            bad = 1;            /* (the fused count and split: k_router_sig_r only) */
        } else if (hlit(r, 2, &bad) > 128) {
            k_router_sig_b<<<(unsigned)hlit(r, 1, &bad), 256, 0, s>>>(dr, denv);
        } else {
            k_router_sig<<<(unsigned)hlit(r, 1, &bad), 32, 0, s>>>(dr, denv);
        }
        break;
    case GP_ATTN_PREP: {
        int64_t hd = hlit(r, 14, &bad);
        if (hd > 1024 || hd % 32 != 0) {
            bad = 1;
        }
        k_attn_prep<<<(unsigned)(hlit(r, 11, &bad) * (hlit(r, 12, &bad) + hlit(r, 13, &bad))),
                      (unsigned)hd, 0, s>>>(dr, denv);
        break;
    }
    case GP_GDN: {
        /* k_dim = v_dim = 128 */
        if (hlit(r, 16, &bad) != 128 || hlit(r, 17, &bad) != 128 ||
            hlit(r, 3, &bad) > 9) {
            bad = 1;
        }
        int64_t cd = 2 * hlit(r, 14, &bad) * 128 + hlit(r, 15, &bad) * 128;
        int64_t t = hlit(r, 13, &bad), kh = hlit(r, 14, &bad), vh = hlit(r, 15, &bad);
        int gs = gdn_par_on();
        int nolog = r->tag[19] == GP_T_NONE || (r->tag[19] == GP_T_INT && r->v[19] == 0);
        if (nolog && t >= GDN_PAR_MIN && (gs == 4 || gs == 8)) {
            /* a large group with no log: the parallel forms */
            k_gdn_conv_par<<<dim3((unsigned)cdiv(cd, T), (unsigned)t), T, 0, s>>>(dr, denv);
            k_gdn_prep<128><<<dim3((unsigned)t, (unsigned)(kh + 2)), 128, 0, s>>>(dr, denv);
            if (hlit(r, 20, &bad) & 4) {
                /* KDA: the decay of each channel */
                if (gs == 4) {
                    k_gdn_scan<128, 4, true, 16><<<dim3((unsigned)vh, 4), 128, 0, s>>>(dr, denv);
                } else {
                    k_gdn_scan<128, 8, true, 16><<<dim3((unsigned)vh, 8), 128, 0, s>>>(dr, denv);
                }
            } else if (gs == 4) {
                k_gdn_scan<128, 4><<<dim3((unsigned)vh, 4), 128, 0, s>>>(dr, denv);
            } else {
                k_gdn_scan<128, 8><<<dim3((unsigned)vh, 8), 128, 0, s>>>(dr, denv);
            }
            k_gdn_out<128><<<dim3((unsigned)t, (unsigned)vh), 128, 0, s>>>(dr, denv);
            break;
        }
        k_gdn_conv<<<(unsigned)cdiv(cd, T), T, 0, s>>>(dr, denv);
        k_gdn_heads<128><<<(unsigned)vh, 128, 0, s>>>(dr, denv);
        break;
    }
    case GP_FFN_OUT:
        if (hlit(r, 8, &bad) > FFN_COLS) {
            bad = 1;
        }
        k_ffn_out<<<(unsigned)hlit(r, 7, &bad), 256, 0, s>>>(dr, denv);
        break;
    case GP_SIGNAL:
        k_signal<<<1, 256, 0, s>>>(dr, denv);
        break;
    case GP_AWAIT:
        k_await<<<1, 1024, 0, s>>>(dr, denv);
        break;
    case GP_D2H:
        CK(cudaMemcpyAsync((void *)(intptr_t)hlit(r, 1, &bad),
                           (const void *)(intptr_t)hlit(r, 0, &bad), (size_t)hlit(r, 2, &bad),
                           cudaMemcpyDeviceToHost, s));
        break;
    case GP_H2D:
        CK(cudaMemcpyAsync((void *)(intptr_t)hlit(r, 1, &bad),
                           (const void *)(intptr_t)hlit(r, 0, &bad), (size_t)hlit(r, 2, &bad),
                           cudaMemcpyHostToDevice, s));
        break;
    case GP_CPU_TASK:
        /* no kernel: the runner runs it (gg_exec) */
        break;
    case GP_MOE_COMBINE: {
        /* the routed experts of the GPU (its de) and the rows of the CPU */
        /* (the contract's combine unless operand 12 says the experts are not its: FP4-Local's MTP
         * layer from the BF12 file) */
        int64_t t = hlit(r, 9, &bad), hidden = hlit(r, 8, &bad);
        const int plain = r->tag[12] != GP_T_NONE && hlit(r, 12, &bad) != 0;
        k_moe_combine<<<dim3((unsigned)cdiv(hidden, T), (unsigned)t), T, 0, s>>>(dr, denv,
                                                                            plain ? 0 : (gg_moe_rot >> 2) & 1);
        break;
    }
    case GP_DS_MXX_LINEAR: {
        /* x (t x cols float32), w (KQ_MXX), out (t x rows), rows, cols, t, the
         * planes hi, lo and xs of x (kernels/dsv41/types.cu) */
        int64_t rows = hlit(r, 3, &bad), cols = hlit(r, 4, &bad), t = hlit(r, 5, &bad);
        if (bad || rows % 16 != 0 || cols % 32 != 0 || cols / 32 > MXX_NB) {
            bad = 1;
            break;
        }
        size_t blocks = (size_t)t * (cols / 32);
        int8_t *qh = (int8_t *)(intptr_t)hi(r, g->henv, 6), *ql = (int8_t *)(intptr_t)hi(r, g->henv, 7);
        float *xs = (float *)(intptr_t)hi(r, g->henv, 8);
        k_quant_x2<<<(unsigned)cdiv(blocks * 8, 256), 256, 0, s>>>(
            (const float *)(intptr_t)hi(r, g->henv, 0), qh, ql, xs, NULL, blocks);
        k_mxx_rows_x2<8><<<dim3((unsigned)(rows / 16), (unsigned)t), 32 * 8, 0, s>>>(
            (const uint8_t *)(intptr_t)hi(r, g->henv, 1), (int)cols, qh, ql, xs,
            (float *)(intptr_t)hi(r, g->henv, 2), (int)rows);
        break;
    }
    case GP_F16_GLINEAR: {
        /* x (t x groups cols), w (float16), out (t x rows), rows, cols, t, groups */
        int64_t rows = hlit(r, 3, &bad), cols = hlit(r, 4, &bad), t = hlit(r, 5, &bad);
        int64_t groups = hlit(r, 6, &bad) > 1 ? hlit(r, 6, &bad) : 1;
        if (bad || cols % F16G_BK != 0 || cols % 8 != 0 || rows % groups != 0 ||
            (groups > 1 && (rows / groups) % F16G_BM != 0)) {
            bad = 1;
            break;
        }
        if (t > 8) {
            k_f16g_tile<<<dim3((unsigned)cdiv(rows, F16G_BM), (unsigned)cdiv(t, F16G_BN)), 256, 0, s>>>(dr, denv);
        } else if (t > 4) {
            k_f16g_gemv<8><<<(unsigned)cdiv(rows, 8), 256, 0, s>>>(dr, denv);
        } else if (t > 1) {
            k_f16g_gemv<4><<<(unsigned)cdiv(rows, 8), 256, 0, s>>>(dr, denv);
        } else {
            k_f16g_gemv<1><<<(unsigned)cdiv(rows, 8), 256, 0, s>>>(dr, denv);
        }
        break;
    }
    case GP_GLM_POOL: {
        /* (operand indices of GP_DS_COMPRESS for k_ds_compress_state) */
        int64_t t = hlit(r, 10, &bad), hd = hlit(r, 8, &bad), ratio = hlit(r, 7, &bad);
        bad |= hd > 512 || hd % 32 != 0 || ratio > 8 || ratio < 1;
        if (bad) {
            break;
        }
        k_glm_ln<<<(unsigned)t, (unsigned)hd, 0, s>>>(dr, denv);
        k_glm_pool<<<(unsigned)(t / ratio + 1), (unsigned)hd, 0, s>>>(dr, denv);
        k_ds_compress_state<<<1, (unsigned)hd, 0, s>>>(dr, denv);
        break;
    }
    case GP_GLM_HC_MIX:
        bad |= hlit(r, 8, &bad) % GLM_HC_NCH != 0;
        k_glm_hc_part<<<dim3(GLM_HC_NCH, (unsigned)hlit(r, 7, &bad)), 256, 0, s>>>(dr, denv);
        k_glm_hc_coef<<<(unsigned)hlit(r, 7, &bad), 32, 0, s>>>(dr, denv);
        break;
    case GP_GLM_HC_POST:
        k_glm_hc_post<<<dim3((unsigned)cdiv(hlit(r, 5, &bad), 256), (unsigned)hlit(r, 4, &bad)), 256, 0, s>>>(dr, denv);
        break;
    case GP_GLM_ROPE:
        k_glm_rope<<<(unsigned)hlit(r, 2, &bad), 128, 0, s>>>(dr, denv);
        break;
    case GP_GLM_RING_PUT:
        k_glm_ring_put<<<dim3((unsigned)cdiv(hlit(r, 5, &bad), 1024), (unsigned)hlit(r, 3, &bad)), 256, 0, s>>>(dr, denv);
        break;
    case GP_GLM_DSP_ATTN:
        bad |= hlit(r, 9, &bad) != 64 || hlit(r, 7, &bad) + hlit(r, 10, &bad) > GLM_DSP_MAXK;
        k_glm_dsp_attn<<<dim3((unsigned)hlit(r, 8, &bad), (unsigned)cdiv(hlit(r, 10, &bad), GLM_DSP_QB)), 256, 0, s>>>(
            dr, denv);
        break;
    case GP_GLM_ATTN:
        /* q, lat (bfloat16), sel, cnt, out, H, hd, scale, maxk, t */
        bad |= hlit(r, 5, &bad) != 64 || hlit(r, 6, &bad) != 512 || !gg_caps.tc;
        if (bad) {
            break;
        }
        cudaFuncSetAttribute(k_glm_attn_tc, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)GA_SMEM);
        k_glm_attn_tc<<<(unsigned)hlit(r, 9, &bad), 256, GA_SMEM, s>>>(dr, denv);
        break;
    case GP_HY_HC_PRE: {
        bad |= hlit(r, 10, &bad) > HY_MIX || hlit(r, 10, &bad) < hlit(r, 9, &bad);
        const int64_t t = hlit(r, 7, &bad);
        if (bad) {
            break;
        }
        if (t <= HY_HCP_T) {
            /* (a step or a small group: the sums of a token in HY_HCP_B blocks) */
            k_hy_hc_part<<<dim3(HY_HCP_B, (unsigned)t), 256, 0, s>>>(dr, denv);
            k_hy_hc_pre<<<(unsigned)t, 1024, 0, s>>>(dr, denv, HY_HCP_B);
        } else {
            k_hy_hc_pre<<<(unsigned)t, 1024, 0, s>>>(dr, denv, 0);
        }
        break;
    }
    case GP_INK_ATTN_RES:
        /* query, blocks, nb, partial, out, nq, t, H, bstride, ostride, eps */
        bad |= hlit(r, 2, &bad) + 1 > INK_AR_MAXS || hlit(r, 5, &bad) < 1;
        if (bad) {
            break;
        }
        if (hlit(r, 5, &bad) > INK_AR_MAXQ) {
            /* (many queries: a pass's messages) */
            k_ink_attn_res_q<<<dim3((unsigned)hlit(r, 5, &bad), (unsigned)hlit(r, 6, &bad)), 256, 0, s>>>(dr, denv);
            break;
        }
        {
            /* a prompt's group: a warp a row (k_ink_attn_res_w; RECLANK_GPU_INK_ARW=0 or 1, by default without the
             * tensor cores) */
            static int arw = -1;
            if (arw < 0) {
                const char *v = getenv("RECLANK_GPU_INK_ARW");
                arw = v ? v[0] != '0' : !gg_caps.tc;
            }
            if (arw && hlit(r, 6, &bad) >= INK_ARW_T) {
                k_ink_attn_res_w<<<(unsigned)cdiv(hlit(r, 6, &bad), 4), 128, 0, s>>>(dr, denv);
                break;
            }
        }
        k_ink_attn_res<<<(unsigned)hlit(r, 6, &bad), INK_AR_T, 0, s>>>(dr, denv);
        break;
    case GP_INK_RMSCAT:
        k_ink_rmscat<<<(unsigned)hlit(r, 3, &bad), INK_AR_T, 0, s>>>(dr, denv);
        break;
    case GP_INK_GATE_MIX:
        k_ink_gate_mix<<<(unsigned)cdiv(hlit(r, 5, &bad), T), T, 0, s>>>(dr, denv);
        break;
    case GP_INK_QR:
        /* q, r, qs, rs, pos, t, nh, hd, dr, qclip, rclip, logs, alpha, floor */
        bad |= hlit(r, 7, &bad) % 32 != 0 || hlit(r, 7, &bad) > 128 || hlit(r, 8, &bad) > 32;
        if (bad) {
            break;
        }
        k_ink_qr<<<(unsigned)hlit(r, 5, &bad), 256, 0, s>>>(dr, denv);
        break;
    case GP_INK_CONV: {
        /* x, dyn, w, state, out, pos, t, C, heads, hd, mode, norm, thr, eps, cache, nreal */
        const int64_t C = hlit(r, 7, &bad), heads = hlit(r, 8, &bad);
        bad |= C > INK_CONV_MAXC || (hlit(r, 11, &bad) != 0 && heads > 64) || (hlit(r, 10, &bad) == 1 &&
               r->tag[1] == GP_T_NONE);
        if (bad) {
            break;
        }
        k_ink_conv<<<(unsigned)hlit(r, 6, &bad), 256, 0, s>>>(dr, denv);
        /* (operand 17 = 1: a verify group, the state by its commit, GP_INK_CONV_STATE) */
        if (hlit(r, 6, &bad) > 1 && !(r->tag[17] != GP_T_NONE && hlit(r, 17, &bad) != 0)) {
            /* (one row: k_ink_conv makes the state) */
            k_ink_conv_state<<<(unsigned)cdiv(C, 256), 256, 0, s>>>(dr, denv);
        }
        break;
    }
    case GP_INK_MIXNORM:
        k_ink_mixnorm<<<(unsigned)hlit(r, 4, &bad), 256, 0, s>>>(dr, denv);
        break;
    case GP_INK_DPREP:
        bad |= hlit(r, 6, &bad) > 512 || hlit(r, 6, &bad) % 32 != 0;
        if (bad) {
            break;
        }
        k_ink_dprep<<<(unsigned)(hlit(r, 4, &bad) * hlit(r, 5, &bad)), (unsigned)hlit(r, 6, &bad), 0, s>>>(dr, denv);
        break;
    case GP_INK_RNN:
        k_ink_rnn<<<1, 256, 0, s>>>(dr, denv);
        break;
    case GP_INK_CONV_STATE: {
        /* the GP_INK_CONV_STATE records after it too (a commit program's: each its own conv's state and x, apart
         * from the others'), a row of blocks a record (RECLANK_GPU_INK_CSB=0: one a launch) */
        static int csb = -1;
        if (csb < 0) {
            const char *v = getenv("RECLANK_GPU_INK_CSB");
            csb = !(v && v[0] == '0');
        }
        int64_t cmax = hlit(r, 2, &bad);
        int n = 1;
        for (const gp_rec *q = r + 1; csb && g != NULL && q < g->hcode + g->n_code && n <= GG_SKIP_MAX &&
                                      q->op == GP_INK_CONV_STATE && !(q->flags & (GP_F_SIDE | GP_F_JOIN | GP_F_LAYER));
             ++q, ++n) {
            cmax = hlit(q, 2, &bad) > cmax ? hlit(q, 2, &bad) : cmax;
        }
        k_ink_conv_state_n<<<dim3((unsigned)cdiv(cmax, 256), (unsigned)n), 256, 0, s>>>(dr, denv);
        gg_skip = n > 1 ? r + n - 1 : NULL;
        break;
    }
    case GP_INK_ATTN:
        /* q, rs, K, V, proj, sink, pos, out, t, nh, nkv, hd, dr, ext, win, scale */
        bad |= hlit(r, 11, &bad) != 128 || hlit(r, 12, &bad) > 32 || hlit(r, 13, &bad) > INK_AT_EXT ||
               hlit(r, 9, &bad) % hlit(r, 10, &bad) != 0;
        if (bad) {
            break;
        }
    {
        /* a small group: each (head, query)'s keys in INK_AT_NS ranges (the kernel cuts them by the run's pos:
         * a graph keeps the launch of its capture), then the join */
        const int64_t t = hlit(r, 8, &bad), nh = hlit(r, 9, &bad);
        const int ns = t <= INK_AT_TMAX && nh <= 32 ? INK_AT_NS : 1;
        static int ag = -1;
        if (ag < 0) {
            const char *v = getenv("RECLANK_GPU_INK_ATTN_G");
            ag = !(v && v[0] == '0');
        }
        const int64_t nkv = hlit(r, 10, &bad);
        /* (the GP_SIGMUL of the out after it, the gate: in the join) */
        const gp_rec *nx = r + 1;
        const int sg = nx < g->hcode + g->n_code && nx->op == GP_SIGMUL &&
                       !(nx->flags & (GP_F_SIDE | GP_F_JOIN | GP_F_LAYER | GP_F_LAYER_END)) &&
                       hi(nx, g->henv, 0) == hi(r, g->henv, 7) && hi(nx, g->henv, 2) == hi(r, g->henv, 7) &&
                       hlit(nx, 3, &bad) == t * nh * hlit(r, 11, &bad);
        static int atc = -1;
        if (atc < 0) {
            const char *v = getenv("RECLANK_GPU_INK_ATTN_TC");
            atc = !(v && v[0] == '0') && gg_caps.tc;
        }
        static int aff = -1;
        if (aff < 0) {
            const char *v = getenv("RECLANK_GPU_INK_ATTN_F");
            aff = v ? v[0] != '0' : !gg_caps.tc;
        }
        const int64_t ring = r->tag[16] == GP_T_NONE ? 0 : hlit(r, 16, &bad);
        const int rpow2 = !bad && (ring == 0 || (ring > 0 && (ring & (ring - 1)) == 0));
        if (aff && !atc && t > INK_AT_TMAX && hlit(r, 11, &bad) == 128 && hlit(r, 12, &bad) == 16 && nh == 3 * nkv &&
            !(r->tag[17] != GP_T_NONE && hlit(r, 17, &bad) != 0) && !(r->tag[18] != GP_T_NONE && hlit(r, 18, &bad) != 0)) {
            /* a prompt's group without the tensor cores: FlashAttention on the CUDA cores (k_ink_attn_f;
             * RECLANK_GPU_INK_ATTN_F=0: k_ink_attn) */
            if (rpow2) {
                k_ink_attn_f<3, true><<<dim3((unsigned)nkv, (unsigned)cdiv(t, INK_AF_Q)), 128, 0, s>>>(dr, denv);
            } else {
                k_ink_attn_f<3, false><<<dim3((unsigned)nkv, (unsigned)cdiv(t, INK_AF_Q)), 128, 0, s>>>(dr, denv);
            }
            break;
        }
        if (atc && t > INK_AT_TMAX && hlit(r, 11, &bad) == 128 && hlit(r, 12, &bad) == 16 &&
            !(r->tag[17] != GP_T_NONE && hlit(r, 17, &bad) != 0) && !(r->tag[18] != GP_T_NONE && hlit(r, 18, &bad) != 0)) {
            /* a prompt's group on the tensor cores (k_ink_attn_tc) */
            k_ink_attn_tc<<<dim3((unsigned)nh, (unsigned)cdiv(t, INK_TC_Q)), 128, 0, s>>>(dr, denv);
            break;
        }
        if (ag && t <= INK_AT_TMAX && nh == 3 * nkv && nkv <= 64) {
            /* (the 3 query heads of a key head in a block, its last range the join: k_ink_attn_g) */
            const dim3 gd((unsigned)nkv, (unsigned)t, (unsigned)(ns > 1 ? ink_at_nsg((int)nkv) : 1));
            if (rpow2) {
                k_ink_attn_g<3, true><<<gd, 32 * INK_AT_W, 0, s>>>(dr, denv, sg ? dr + 1 : NULL);
            } else {
                k_ink_attn_g<3, false><<<gd, 32 * INK_AT_W, 0, s>>>(dr, denv, sg ? dr + 1 : NULL);
            }
            if (sg) {
                gg_skip = nx;
            }
            break;
        } else {
            k_ink_attn<<<dim3((unsigned)nh, (unsigned)t, (unsigned)ns), 32 * INK_AT_W, 0, s>>>(dr, denv);
        }
        if (ns > 1) {
            k_ink_attn_join<<<dim3((unsigned)nh, (unsigned)t), 128, 0, s>>>(dr, denv, ns, sg ? dr + 1 : NULL);
            if (sg) {
                gg_skip = nx;
            }
        }
        break;
    }
    case GP_HY_HC_POST:
        k_hy_hc_post<<<dim3((unsigned)cdiv(hlit(r, 4, &bad), 256), (unsigned)hlit(r, 3, &bad)), 256, 0, s>>>(dr, denv);
        break;
    case GP_HY_KV:
        bad |= hlit(r, 7, &bad) + hlit(r, 8, &bad) > 1024;
        k_hy_kv<<<(unsigned)hlit(r, 5, &bad), (unsigned)(hlit(r, 7, &bad) + hlit(r, 8, &bad)), 0, s>>>(dr, denv);
        break;
    case GP_HY_ATTN: {
        /* qa, q, cache, cs, sink, out, pos, t, H, win, scale, part, nope */
        const int64_t t = hlit(r, 7, &bad), H = hlit(r, 8, &bad);
        const int part = r->tag[11] != GP_T_NONE && r->v[11] != 0;
        bad |= H % HY_HB != 0 || (64 % H != 0 && part == 0 && t > 8);
        if (bad) {
            break;
        }
        if (part) {
            k_hy_attn<<<dim3((unsigned)(H / HY_HB), (unsigned)t, HY_NS), 256, 0, s>>>(dr, denv);
            k_hy_attn_join<<<dim3((unsigned)H, (unsigned)t), 512, 0, s>>>(dr, denv);
        } else if (gg_caps.tc && 64 % H == 0) {
            /* (the indexer's keys, operand 13: one query a block) */
            const int sel = r->tag[13] != GP_T_NONE && r->v[13] != 0;
            cudaFuncSetAttribute(k_hy_attn_tc, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)HA_SMEM);
            k_hy_attn_tc<<<(unsigned)(sel ? t : cdiv(t, 64 / H)), 256, HA_SMEM, s>>>(dr, denv);
        } else {
            k_hy_attn<<<dim3((unsigned)(H / HY_HB), (unsigned)t, 1), 256, 0, s>>>(dr, denv);
        }
        break;
    }
    case GP_Q8_GLINEAR: {
        /* x, w (Q8_0), out, rows, cols, t, groups, xr, xg */
        const int64_t rows = hlit(r, 3, &bad), cols = hlit(r, 4, &bad), t = hlit(r, 5, &bad);
        const int64_t groups = hlit(r, 6, &bad) > 1 ? hlit(r, 6, &bad) : 1;
        if (bad || cols % 32 != 0 || rows % groups != 0 || (t > 8 && (rows / groups) % Q8G_BM != 0)) {
            bad = 1;
            break;
        }
        /* k_q8g_gemv4: 4 values a lane (x, xr and xg 16-byte aligned); 16 lanes a row for short rows */
        static int q8g4 = -1;
        if (q8g4 < 0) {
            const char *v = getenv("RECLANK_GPU_Q8G4");
            q8g4 = !(v && v[0] == '0');
        }
        const bool v4 = t <= 8 && q8g4 && hi(r, g->henv, 0) % 16 == 0 && hi(r, g->henv, 7) % 4 == 0 &&
                        hi(r, g->henv, 8) % 4 == 0;
        if (v4) {
            const bool sh = cols <= 256;
            const unsigned g = (unsigned)cdiv(rows, sh ? 16 : 8);
            if (t > 4) {
                sh ? k_q8g_gemv4<8, 16><<<g, 256, 0, s>>>(dr, denv) : k_q8g_gemv4<8, 32><<<g, 256, 0, s>>>(dr, denv);
            } else if (t > 1) {
                sh ? k_q8g_gemv4<4, 16><<<g, 256, 0, s>>>(dr, denv) : k_q8g_gemv4<4, 32><<<g, 256, 0, s>>>(dr, denv);
            } else {
                sh ? k_q8g_gemv4<1, 16><<<g, 256, 0, s>>>(dr, denv) : k_q8g_gemv4<1, 32><<<g, 256, 0, s>>>(dr, denv);
            }
        } else if (t > 8) {
            k_q8g_tile<<<dim3((unsigned)cdiv(rows, Q8G_BM), (unsigned)cdiv(t, Q8G_BN)), 256, 0, s>>>(dr, denv);
        } else if (t > 4) {
            k_q8g_gemv<8><<<(unsigned)cdiv(rows, 8), 256, 0, s>>>(dr, denv);
        } else if (t > 1) {
            k_q8g_gemv<4><<<(unsigned)cdiv(rows, 8), 256, 0, s>>>(dr, denv);
        } else {
            k_q8g_gemv<1><<<(unsigned)cdiv(rows, 8), 256, 0, s>>>(dr, denv);
        }
        break;
    }
    case GP_HY_ENGRAM_ROWS:
        bad |= hlit(r, 4, &bad) > 128;
        k_hy_engram_rows<<<(unsigned)cdiv(hlit(r, 3, &bad), 8), 256, 0, s>>>(dr, denv);
        break;
    case GP_HY_IDX_POOL:
        /* vg, ivg, pooled, ape, pnorm, cs, pos, t, d, kp, rd, eps */
        bad |= hlit(r, 8, &bad) > 512 || hlit(r, 9, &bad) > 8 || hlit(r, 9, &bad) < 1;
        if (bad) {
            break;
        }
        k_hy_idx_put<<<(unsigned)hlit(r, 7, &bad), 256, 0, s>>>(dr, denv);
        k_hy_idx_pool<<<(unsigned)(hlit(r, 7, &bad) / hlit(r, 9, &bad) + 2), (unsigned)hlit(r, 8, &bad), 0, s>>>(
            dr, denv);
        break;
    case GP_HY_IDX_SCORE:
        /* iq, wts, pooled, cs, pos, t, IH, d, kp, scale, scores, stride, rd */
        bad |= hlit(r, 6, &bad) * hlit(r, 7, &bad) > HS_QMAX || hlit(r, 6, &bad) > 32;
        k_hy_idx_score<<<dim3((unsigned)cdiv(hlit(r, 11, &bad), HS_PB), (unsigned)hlit(r, 5, &bad)), 256, 0, s>>>(
            dr, denv);
        break;
    case GP_HY_EXPAND:
        k_hy_expand<<<(unsigned)hlit(r, 5, &bad), 256, 0, s>>>(dr, denv);
        break;
    case GP_HY_ENGRAM:
        k_hy_engram<<<dim3((unsigned)hlit(r, 8, &bad), (unsigned)hlit(r, 6, &bad)), 1024, 0, s>>>(dr, denv);
        break;
    case GP_GLM_EXPAND:
        bad |= hlit(r, 6, &bad) * hlit(r, 5, &bad) + hlit(r, 5, &bad) - 1 > hlit(r, 7, &bad);
        k_glm_expand<<<(unsigned)hlit(r, 8, &bad), 256, 0, s>>>(dr, denv);
        break;
    case GP_DS_FP8_LINEAR: {
        /* x (t x groups cols float32), codes, scales, out (t x rows), rows, cols, t,
         * groups (0 or 1: one) */
        int64_t rows = hlit(r, 4, &bad), cols = hlit(r, 5, &bad), t = hlit(r, 6, &bad);
        int64_t groups = hlit(r, 7, &bad) > 1 ? hlit(r, 7, &bad) : 1;
        if (bad || cols % 128 != 0 || rows % groups != 0 || (rows / groups) % 32 != 0) {
            bad = 1;
            break;
        }
        if (t > 8 && gg_caps.tc && (rows / groups) % F8T_BM == 0) {
            k_fp8b32_tc<<<dim3((unsigned)(rows / F8T_BM), (unsigned)cdiv(t, F8T_BN)), 128, 0, s>>>(
                (const uint8_t *)(intptr_t)hi(r, g->henv, 1), (const uint8_t *)(intptr_t)hi(r, g->henv, 2),
                (int)rows, (int)cols, (const float *)(intptr_t)hi(r, g->henv, 0), (int)t,
                (float *)(intptr_t)hi(r, g->henv, 3), (int)groups);
            break;
        }
        {
            /* a step: a warp a row; a few tokens (a verify group): each weight
             * read once for them */
            const uint8_t *fw = (const uint8_t *)(intptr_t)hi(r, g->henv, 1);
            const uint8_t *fs = (const uint8_t *)(intptr_t)hi(r, g->henv, 2);
            const float *fx = (const float *)(intptr_t)hi(r, g->henv, 0);
            float *fo = (float *)(intptr_t)hi(r, g->henv, 3);
            /* R rows a warp while that leaves 128 blocks or more (the loads in
             * flight); the tokens 2, 4 or 8 at a time */
            int R = rows >= 32 * 128 ? 4 : rows >= 16 * 128 ? 2 : 1;
            unsigned nblk = (unsigned)cdiv(rows, 8 * R);
#define FP8_GEMV(RR, NN) k_fp8b32_gemv<RR, NN><<<nblk, 256, 0, s>>>(fw, fs, (int)rows, (int)cols, fx, (int)t, fo, (int)groups)
#define FP8_GEMV_T(NN) \
    do { \
        if (R == 4) { \
            FP8_GEMV(4, NN); \
        } else if (R == 2) { \
            FP8_GEMV(2, NN); \
        } else { \
            FP8_GEMV(1, NN); \
        } \
    } while (0)
            if (t == 1) {
                nblk = (unsigned)cdiv(rows, 8);
                FP8_GEMV(1, 1);
            } else if (t == 2) {
                FP8_GEMV_T(2);
            } else if (t <= 4) {
                FP8_GEMV_T(4);
            } else {
                FP8_GEMV_T(8);
            }
#undef FP8_GEMV_T
#undef FP8_GEMV
        }
        break;
    }
    /* the records of a step (kernels/dsv41/step.cu): the kernels read their
     * operands from the record (the position is a slot) */
    case GP_DS_HC_MIX:
        k_ds_hc_mix<<<dim3(DS_NMIX, (unsigned)hlit(r, 3, &bad)), 256, 0, s>>>(dr, denv);
        bad |= hlit(r, 4, &bad) % 4 != 0;
        break;
    case GP_DS_HC_PRE:
        /* (with operand 14, coef: t blocks more for the post's coefficients) */
        k_ds_hc_pre<<<(unsigned)hlit(r, 6, &bad) * (r->tag[14] != GP_T_NONE && r->v[14] != 0 ? 2 : 1), 1024, 0,
                      s>>>(dr, denv);
        break;
    case GP_DS_HC_POST:
        k_ds_hc_post<<<dim3((unsigned)cdiv(hlit(r, 8, &bad), 256), (unsigned)hlit(r, 7, &bad)), 256, 0, s>>>(dr,
                                                                                                           denv);
        break;
    case GP_DS_HC_STEP: {
        int64_t dim = hlit(r, 19, &bad);
        bad |= dim % DS_HCS_C != 0 || dim / DS_HCS_C > DS_HCS_NB;
        k_ds_hc_step<<<dim3((unsigned)(dim / DS_HCS_C), (unsigned)hlit(r, 18, &bad)), DS_HCS_T, 0, s>>>(dr, denv);
        break;
    }
    case GP_DS_ROPE:
        k_ds_rope<<<dim3((unsigned)hlit(r, 5, &bad), (unsigned)hlit(r, 4, &bad)), (unsigned)hlit(r, 7, &bad) / 2, 0,
                    s>>>(dr, denv);
        break;
    case GP_DS_FP4:
        bad |= hlit(r, 1, &bad) % hlit(r, 2, &bad) != 0;
        k_ds_fp4<<<(unsigned)cdiv(hlit(r, 1, &bad), 256), 256, 0, s>>>(dr, denv);
        break;
    case GP_DS_WIN_WRITE:
        bad |= hlit(r, 7, &bad) > 512 || hlit(r, 7, &bad) % 32 != 0;
        k_ds_win_write<<<(unsigned)hlit(r, 5, &bad), (unsigned)hlit(r, 7, &bad), 0, s>>>(dr, denv);
        break;
    case GP_DS_RING_PUT:
        bad |= hlit(r, 5, &bad) > 512;
        k_ds_ring_put<<<(unsigned)hlit(r, 3, &bad), (unsigned)hlit(r, 5, &bad), 0, s>>>(dr, denv);
        break;
    case GP_DS_COMPRESS:
        bad |= hlit(r, 8, &bad) > 512 || hlit(r, 8, &bad) % 32 != 0 || hlit(r, 7, &bad) > 8;
        k_ds_compress<<<(unsigned)hlit(r, 11, &bad), (unsigned)hlit(r, 8, &bad), 0, s>>>(dr, denv);
        if (hlit(r, 7, &bad) > 1) {
            k_ds_compress_state<<<1, (unsigned)hlit(r, 8, &bad), 0, s>>>(dr, denv);
        }
        break;
    case GP_DS_CMP_WRITE:
        bad |= hlit(r, 9, &bad) > 512 || hlit(r, 9, &bad) % 32 != 0 || hlit(r, 10, &bad) % 32 != 0 ||
               hlit(r, 10, &bad) > hlit(r, 9, &bad);
        k_ds_cmp_write<<<(unsigned)hlit(r, 14, &bad), (unsigned)hlit(r, 9, &bad), 0, s>>>(dr, denv);
        break;
    case GP_DS_IDX_SCORE: {
        bad |= hlit(r, 9, &bad) != 32 || hlit(r, 10, &bad) > 128 || hlit(r, 10, &bad) % 4 != 0;
        int64_t nbk = cdiv(hlit(r, 11, &bad), 8);
        int64_t lim = hlit(r, 12, &bad) > 1 ? 256 : 1024;
        k_ds_idx_score<<<dim3((unsigned)(nbk < lim ? nbk : lim), (unsigned)hlit(r, 12, &bad)), 256, 0, s>>>(dr,
                                                                                                             denv);
        break;
    }
    case GP_DS_CAND: {
        int64_t nbk = cdiv(hlit(r, 5, &bad), 256);
        k_ds_cand<<<dim3((unsigned)(nbk < 64 ? nbk : 64), (unsigned)hlit(r, 6, &bad)), 256, 0, s>>>(dr, denv);
        break;
    }
    case GP_DS_TOPK:
        k_ds_topk<<<(unsigned)hlit(r, 9, &bad), 1024, 0, s>>>(dr, denv);
        break;
    case GP_DS_TOPK_MERGE:
        bad |= hlit(r, 4, &bad) > DS_TOPK_MAXK || hlit(r, 3, &bad) < 1;
        k_ds_topk_merge<<<(unsigned)hlit(r, 9, &bad), 1024, 0, s>>>(dr, denv);
        break;
    case GP_DS_ATTN:
        bad |= hlit(r, 9, &bad) % DS_AHB != 0 || hlit(r, 10, &bad) > 512 || hlit(r, 10, &bad) % 128 != 0 ||
               hlit(r, 3, &bad) + hlit(r, 12, &bad) > DS_AMAX;
        if (r->tag[15] != GP_T_NONE && r->v[15] != 0) {
            /* a step: the keys in DS_ASPLIT ranges, then the join; with a keys
             * buffer (operand 19) the keys of each query decoded once first */
            if (r->tag[19] != GP_T_NONE && r->v[19] != 0) {
                bad |= hlit(r, 9, &bad) % DS_SHB != 0;
                int64_t nkq = (hlit(r, 3, &bad) + hlit(r, 12, &bad)) * (hlit(r, 10, &bad) / 4);
                k_ds_attn_keys<<<dim3((unsigned)cdiv(nkq, 256), (unsigned)hlit(r, 14, &bad)), 256, 0, s>>>(dr, denv);
                k_ds_attn_s<<<dim3((unsigned)(hlit(r, 9, &bad) / DS_SHB), (unsigned)hlit(r, 14, &bad), DS_ASPLIT), 256,
                              0, s>>>(dr, denv);
            } else {
                k_ds_attn<<<dim3((unsigned)(hlit(r, 9, &bad) / DS_AHB), (unsigned)hlit(r, 14, &bad), DS_ASPLIT), 256, 0,
                            s>>>(dr, denv);
            }
            k_ds_attn_join<<<dim3((unsigned)hlit(r, 9, &bad), (unsigned)hlit(r, 14, &bad)), 512, 0, s>>>(dr, denv);
            break;
        }
        if (hlit(r, 14, &bad) > 8 && hlit(r, 9, &bad) % DS_GHB == 0) {
            /* a group of a prompt: one pass, the keys decoded once for 16 heads (hd 512: in rounds of
             * DS_G2KC keys, k_ds_attn_g2; RECLANK_DS_ATTN_G2=0: k_ds_attn_g) */
            if (hlit(r, 10, &bad) == 512 && hlit(r, 9, &bad) % 64 == 0 && ds_attn_tc_on()) {
                cudaFuncSetAttribute(k_ds_attn_tc, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)DS_TSMEM);
                k_ds_attn_tc<<<dim3((unsigned)(hlit(r, 9, &bad) / 64), (unsigned)hlit(r, 14, &bad)), 256, DS_TSMEM,
                               s>>>(dr, denv);
            } else if (hlit(r, 10, &bad) == 512 && ds_attn_g2_on()) {
                k_ds_attn_g2<<<dim3((unsigned)(hlit(r, 9, &bad) / DS_GHB), (unsigned)hlit(r, 14, &bad)), 256, 0, s>>>(
                    dr, denv);
            } else {
                k_ds_attn_g<<<dim3((unsigned)(hlit(r, 9, &bad) / DS_GHB), (unsigned)hlit(r, 14, &bad)), 256, 0, s>>>(
                    dr, denv);
            }
            if (!bad && ds_dump_attn(g, r) != 0) {
                return -1;
            }
            break;
        }
        k_ds_attn<<<dim3((unsigned)(hlit(r, 9, &bad) / DS_AHB), (unsigned)hlit(r, 14, &bad)), 256, 0, s>>>(dr,
                                                                                                          denv);
        break;
    case GP_DS_ROUTER: {
        bad |= hlit(r, 5, &bad) > 512 || hlit(r, 6, &bad) > 16;
        const gp_rec *n1 = r + 1, *n2 = r + 2;
        if (hlit(r, 4, &bad) == 1 && n2 < g->hcode + g->n_code && n1->op == GP_HOT_SPLIT &&
            n2->op == GP_SIGNAL && hi(n1, g->henv, 0) == hi(r, g->henv, 2) && ds_route_fuse_on()) {
            /* a step: the router, the hot split and the signal in one kernel */
            k_ds_route_signal<<<1, 256, 0, s>>>(dr, denv, dr + 1, dr + 2);
            gg_skip = n2;
            break;
        }
        k_ds_router<<<(unsigned)hlit(r, 4, &bad), 256, 0, s>>>(dr, denv);
        break;
    }
    case GP_DS_SWIGLU:
        k_ds_swiglu<<<(unsigned)cdiv(hlit(r, 3, &bad), 256), 256, 0, s>>>(dr, denv);
        break;
    case GP_DS_HOT_MOE: {
        int64_t t = hlit(r, 8, &bad), k = hlit(r, 9, &bad), H = hlit(r, 10, &bad), I = hlit(r, 11, &bad);
        if (bad || H % 32 != 0 || I % 32 != 0 || H / 32 > MXX_NB || I / 32 > MXX_NB) {
            bad = 1;
            break;
        }
        size_t xb = (size_t)t * (H / 32), ab = (size_t)t * k * (I / 32);
        /* operand 22: 8-bit activations (the measure; the CPU parts' flag 256) */
        int x8 = r->tag[22] != GP_T_NONE && r->v[22] != 0;
        if (x8) {
            k_quant_x2r<<<(unsigned)cdiv(xb * 8, 256), 256, 0, s>>>(
                (const float *)(intptr_t)hi(r, g->henv, 0), (int8_t *)(intptr_t)hi(r, g->henv, 12),
                (int8_t *)(intptr_t)hi(r, g->henv, 13), (float *)(intptr_t)hi(r, g->henv, 14), xb);
        } else {
            k_quant_x2<<<(unsigned)cdiv(xb * 8, 256), 256, 0, s>>>(
                (const float *)(intptr_t)hi(r, g->henv, 0), (int8_t *)(intptr_t)hi(r, g->henv, 12),
                (int8_t *)(intptr_t)hi(r, g->henv, 13), (float *)(intptr_t)hi(r, g->henv, 14), NULL, xb);
        }
        /* a group of a prompt: a block for each expert's rows, its pairs in turn
         * (the rows once; the pairs in chunks of DS_HOT_MAXP tokens); a step and
         * a verify group: a block for each pair */
        int grouped = t > 8;
        int64_t E = grouped ? hlit(r, 21, &bad) : 0;
        int tc6 = gg_caps.tc && ds_hot_tc6_on(t) && r->tag[21] == GP_T_INT &&
                  ds_hot_tc6_fits(H, I, r->v[21]) && ds_hot_hl_ints((size_t)(t * k), (size_t)r->v[21]) <= g->hl_n;
        if (tc6) {
            ds_hot_tc6(0, dr, denv, (const int *)(intptr_t)hi(r, g->henv, 1), (const int *)(intptr_t)hi(r, g->henv, 3),
                       g->hl, t * k, r->v[21], H, I, s);
        } else if (grouped && gg_caps.tc) {
            k_ds_hot_tc<false><<<dim3((unsigned)(I / 16), 2, (unsigned)E), 128, 0, s>>>(dr, denv);
        } else if (grouped) {
            k_ds_hot_gu_g<<<dim3((unsigned)(I / 16), 2, (unsigned)E), 256, 0, s>>>(dr, denv);
        } else {
            k_ds_hot_gu<<<dim3((unsigned)(I / 16), 2, (unsigned)(t * k)), 256, 0, s>>>(dr, denv);
        }
        k_ds_hot_act<<<dim3((unsigned)cdiv(I, 256), (unsigned)(t * k)), 256, 0, s>>>(dr, denv);
        if (x8) {
            k_quant_x2r<<<(unsigned)cdiv(ab * 8, 256), 256, 0, s>>>(
                (const float *)(intptr_t)hi(r, g->henv, 16), (int8_t *)(intptr_t)hi(r, g->henv, 17),
                (int8_t *)(intptr_t)hi(r, g->henv, 18), (float *)(intptr_t)hi(r, g->henv, 19), ab);
        } else {
            k_quant_x2<<<(unsigned)cdiv(ab * 8, 256), 256, 0, s>>>(
                (const float *)(intptr_t)hi(r, g->henv, 16), (int8_t *)(intptr_t)hi(r, g->henv, 17),
                (int8_t *)(intptr_t)hi(r, g->henv, 18), (float *)(intptr_t)hi(r, g->henv, 19), NULL, ab);
        }
        if (tc6) {
            ds_hot_tc6(1, dr, denv, NULL, NULL, g->hl, t * k, r->v[21], H, I, s);
        } else if (grouped && gg_caps.tc) {
            k_ds_hot_tc<true><<<dim3((unsigned)(H / 16), (unsigned)E), 128, 0, s>>>(dr, denv);
        } else if (grouped) {
            k_ds_hot_dn_g<<<dim3((unsigned)(H / 16), (unsigned)E), 256, 0, s>>>(dr, denv);
        } else {
            k_ds_hot_dn<<<dim3((unsigned)(H / 16), (unsigned)(t * k)), 256, 0, s>>>(dr, denv);
        }
        if (ds_dump_hot(g, r) != 0) {
            return -1;
        }
        break;
    }
    case GP_DS_STAGE_PICK:
        if (hlit(r, 5, &bad) > DS_STAGE_E || hlit(r, 6, &bad) > DS_STAGE_N) {
            bad = 1;
            break;
        }
        k_ds_stage_pick<<<1, 1024, 0, s>>>(dr, denv);
        break;
    case GP_DS_STAGE_PULL: {
        int ev = (int)hlit(r, 8, &bad);
        if (bad || ev < 0 || ev >= GG_SIDE_EV || gg_side_init() != 0) {
            bad = 1;
            break;
        }
        CK(cudaEventRecord(gg_side_fork, s));
        CK(cudaStreamWaitEvent(gg_side, gg_side_fork, 0));
        k_ds_stage_pull<<<(unsigned)hlit(r, 7, &bad), 256, 0, gg_side>>>(dr, denv);
        CK(cudaGetLastError());
        CK(cudaEventRecord(gg_side_ev[ev], gg_side));
        break;
    }
    case GP_DS_STAGE_JOIN: {
        int ev = (int)hlit(r, 0, &bad);
        if (bad || ev < 0 || ev >= GG_SIDE_EV || gg_side == NULL) {
            bad = 1;
            break;
        }
        CK(cudaStreamWaitEvent(s, gg_side_ev[ev], 0));
        break;
    }
    case GP_DS_COMBINE:
        k_ds_combine<<<dim3((unsigned)cdiv(hlit(r, 6, &bad), 256), (unsigned)hlit(r, 7, &bad)), 256, 0, s>>>(dr,
                                                                                                           denv);
        break;
    case GP_DS_RING_RESTORE:
        bad |= hlit(r, 6, &bad) > 512;
        k_ds_ring_restore<<<(unsigned)hlit(r, 3, &bad), (unsigned)hlit(r, 6, &bad), 0, s>>>(dr, denv);
        break;
    case GP_DS_STREAM_MEAN:
        k_ds_stream_mean<<<dim3((unsigned)cdiv(hlit(r, 3, &bad), 256), (unsigned)hlit(r, 2, &bad)), 256, 0, s>>>(
            dr, denv);
        break;
    case GP_DS_COMPRESS_FIX:
        bad |= hlit(r, 9, &bad) > 512;
        k_ds_compress_fix<<<1, (unsigned)hlit(r, 9, &bad), 0, s>>>(dr, denv);
        break;
    case GP_DS_GATHER:
        k_ds_gather<<<1, 256, 0, s>>>(dr, denv);
        break;
    case GP_DS_MARKOV:
        if (r->tag[5] != GP_T_NONE) {
            k_ds_markov_mb<<<DS_MK_NB, 256, 0, s>>>(dr, denv);
        } else {
            k_ds_markov<<<1, 1024, 0, s>>>(dr, denv);
        }
        break;
    case GP_DS_CONF:
        k_ds_conf<<<(unsigned)hlit(r, 4, &bad), 256, 0, s>>>(dr, denv);
        break;
    case GP_DS_EMBED:
        k_ds_embed<<<(unsigned)hlit(r, 3, &bad), 256, 0, s>>>(dr, denv);
        break;
    case GP_DS_EMBED_ROWS:
        k_ds_embed_rows<<<(unsigned)hlit(r, 3, &bad), 256, 0, s>>>(dr, denv);
        break;
    case GP_DS_ENGRAM_ROWS:
        k_ds_engram_rows<<<(unsigned)cdiv(hlit(r, 3, &bad) * hlit(r, 4, &bad), 256), 256, 0, s>>>(dr, denv);
        break;
    case GP_DS_ROWS_AT:
        k_ds_rows_at<<<(unsigned)cdiv(hlit(r, 4, &bad) * hlit(r, 6, &bad), 256), 256, 0, s>>>(dr, denv);
        break;
    case GP_DS_ENGRAM:
        bad |= hlit(r, 5, &bad) != DS_HC;
        k_ds_engram<<<dim3((unsigned)hlit(r, 5, &bad), (unsigned)hlit(r, 3, &bad)), 1024, 0, s>>>(dr, denv);
        break;
    case GP_KQ_HOT_MOE: {
        unsigned t = (unsigned)hlit(r, 16, &bad);
        unsigned pairs = (unsigned)hlit(r, 11, &bad) * t + t;
        int64_t inner = hlit(r, 12, &bad), hidden = hlit(r, 13, &bad);
        unsigned tk = (unsigned)hlit(r, 11, &bad) * t;
        if (kq_e3_k((int)hlit(r, 14, &bad)) && kq_e3_k((int)hlit(r, 15, &bad))) {
            /* MUL1 experts (kernels/quant/exl3.cu): batches of products */
            const int shared = hi(r, g->henv, 17) != 0;
            const int Ks = shared ? kq_e3_k((int)hlit(r, 20, &bad)) : 1;
            if (bad || !Ks || r->tag[22] != GP_T_NONE ||
                e3_hot_moe_launch(dr, denv, (int)t, (int)hlit(r, 11, &bad), (int)hidden, (int)inner,
                                  kq_e3_k((int)hlit(r, 14, &bad)), kq_e3_k((int)hlit(r, 15, &bad)), Ks, shared,
                                  (const float *)(intptr_t)hi(r, g->henv, 0), (float *)(intptr_t)hi(r, g->henv, 7),
                                  (const float *)(intptr_t)hi(r, g->henv, 8), (float *)(intptr_t)hi(r, g->henv, 9),
                                  hi(r, g->henv, 10) != 0, gg_moe_rot, g->e3, g->e3_n, s) != 0) {
                bad = 1;
            }
            break;
        }
        if (kqh_nvx_on() && hlit(r, 14, &bad) == KQ_NVX && hlit(r, 15, &bad) == KQ_NVX &&
            inner % 16 == 0 && hidden % 16 == 0) {
            /* the KQ_NVX experts with a block for each group (k_kqh_nvx),
             * the shared expert (pairs tk on) with k_kqh_gu and k_kqh_dn;
             * on int8 or int16 x, the operations of the CPU (k_kqh_nvx_q) */
            /* the contract of FP4-Local (gg_moe_rot 4): float32 x, k_kqh_nvx */
            const int ct = (gg_moe_rot >> 2) & 1;
            const int nx = ct ? 0 : kqh_x_mode();
            if (nx > 0 && hidden % 32 == 0 && inner % 32 == 0 && hidden / 32 <= KQH_NVX_NB &&
                inner / 32 <= KQH_NVX_NB && (size_t)t * hidden <= g->kqx_n &&
                (size_t)pairs * inner <= g->kqx_n && (nx == 1 || g->kqx_lo)) {
                const float *xs = (const float *)(g->kqx + g->kqx_n);
                const int8_t *xl = kt_lo(g);
                const float *hx = (const float *)(intptr_t)hi(r, g->henv, 0);
                const float *ax = (const float *)(intptr_t)hi(r, g->henv, 8);
                /* (Inkling's act: k_ink_nvx, its bits; no shared expert: no k_kqh_gu nor k_kqh_dn, whose
                 * blocks of the shared pairs only returned) */
                const int ink = (gg_moe_rot & 16) && ink_nvx_on();
                const int has_sh = hi(r, g->henv, 17) != 0;
                if (nx == 2) {
                    kt_quant_x2(g, hx, (size_t)t * hidden);
                } else {
                    kt_quant(g, hx, (size_t)t * hidden);
                }
                static int mf = -1;
                if (mf < 0) {
                    const char *v = getenv("RECLANK_GPU_INK_MOEF");
                    mf = v ? atoi(v) : 3;
                }
                const int fuse = (mf & 1) && ink && nx == 2 && !has_sh && !(gg_moe_rot & 1);
                const int dsum = (mf & 2) && ink && nx == 2 && !has_sh && hi(r, g->henv, 10) != 0 &&
                                 t <= INK_NVX_TMAX && hidden / 16 <= 2 * KQH_NVX_NB;
                const size_t act_off = (size_t)t * hidden;
                if (fuse && ink_nvx_fuse_on() && act_off + (size_t)pairs * inner <= g->kqx_n) {
                    ink_nvx_fuse_launch(dr, denv, gg_moe_rot, dsum, tk, inner, hidden,
                                        g->kqx, kt_lo(g), (float *)(g->kqx + g->kqx_n), act_off, s);
                    if (hi(r, g->henv, 10) != 0 && !dsum) {
                        k_kqh_sum<<<dim3((unsigned)cdiv(hidden, T), t), T, 0, s>>>(dr, denv);
                    }
                    break;
                }
                if (ink && nx == 2) {
                    k_ink_nvx<6, true><<<dim3((unsigned)(inner / 16), tk, 2), 32 * 6,
                                                (size_t)(hidden / 32) * 132, s>>>(
                        dr, denv, 0, g->kqx, xl, xs);
                } else if (ink) {
                    k_ink_nvx<6, false><<<dim3((unsigned)(inner / 16), tk, 2), 32 * 6,
                                                (size_t)(hidden / 32) * 132, s>>>(
                        dr, denv, 0, g->kqx, xl, xs);
                } else if (nx == 2) {
                    k_kqh_nvx_q<8, true><<<dim3((unsigned)(inner / 16), tk, 2), 32 * 8, 0, s>>>(
                        dr, denv, 0, g->kqx, xl, xs);
                } else {
                    k_kqh_nvx_q<8, false><<<dim3((unsigned)(inner / 16), tk, 2), 32 * 8, 0, s>>>(
                        dr, denv, 0, g->kqx, xl, xs);
                }
                if (has_sh) {
                    k_kqh_gu<<<dim3((unsigned)cdiv(inner, ROWS_PER_BLOCK), t, 2), W, 0, s>>>(dr, denv,
                                                                                         (int)tk);
                }
                if (fuse) {
                    float *xs2 = (float *)(g->kqx + g->kqx_n);
                    k_ink_actq<<<(unsigned)cdiv((int64_t)pairs * inner / 32 * 8, 256), 256, 0, s>>>(
                        dr, denv, gg_moe_rot, g->kqx, kt_lo(g), xs2, xs2 + g->kqx_n / 32, (int)(pairs * inner));
                } else {
                    k_kqh_act<<<pairs, T, 0, s>>>(dr, denv, gg_moe_rot);
                    if (nx == 2) {
                        kt_quant_x2(g, ax, (size_t)pairs * inner);
                    } else {
                        kt_quant(g, ax, (size_t)pairs * inner);
                    }
                }
                if (ink && nx == 2) {
                    k_ink_nvx<3, true><<<dim3((unsigned)(hidden / 16), tk, 1), 32 * 3,
                                                (size_t)(inner / 32) * 132, s>>>(
                        dr, denv, dsum ? 2 : 1, g->kqx, xl, xs);
                } else if (ink) {
                    k_ink_nvx<3, false><<<dim3((unsigned)(hidden / 16), tk, 1), 32 * 3,
                                                (size_t)(inner / 32) * 132, s>>>(
                        dr, denv, 1, g->kqx, xl, xs);
                } else if (nx == 2) {
                    k_kqh_nvx_q<4, true><<<dim3((unsigned)(hidden / 16), tk, 1), 32 * 4, 0, s>>>(
                        dr, denv, 1, g->kqx, xl, xs);
                } else {
                    k_kqh_nvx_q<4, false><<<dim3((unsigned)(hidden / 16), tk, 1), 32 * 4, 0, s>>>(
                        dr, denv, 1, g->kqx, xl, xs);
                }
                if (has_sh) {
                    k_kqh_dn<<<dim3((unsigned)cdiv(hidden, ROWS_PER_BLOCK), t), W, 0, s>>>(dr, denv,
                                                                                       (int)tk);
                }
                if (hi(r, g->henv, 10) != 0 && !dsum) {      /* (none: GP_MOE_COMBINE sums) */
                    k_kqh_sum<<<dim3((unsigned)cdiv(hidden, T), t), T, 0, s>>>(dr, denv);
                }
                break;
            }
            if (ct && hidden / 16 <= KQH_CT_NH && inner / 16 <= KQH_CT_NH) {
                /* the contract with the operations of the CPU (k_kqh_nvx_ct) */
                k_kqh_nvx_ct<<<dim3((unsigned)(inner / 16), tk, 2), KQH_CT_T, 0, s>>>(dr, denv, 0);
            } else {
                k_kqh_nvx<8><<<dim3((unsigned)(inner / 16), tk, 2), 32 * 8, 0, s>>>(dr, denv, 0, ct);
            }
            k_kqh_gu<<<dim3((unsigned)cdiv(inner, ROWS_PER_BLOCK), t, 2), W, 0, s>>>(dr, denv,
                                                                                 (int)tk);
            k_kqh_act<<<pairs, T, 0, s>>>(dr, denv, gg_moe_rot);
            if (ct && hidden / 16 <= KQH_CT_NH && inner / 16 <= KQH_CT_NH) {
                k_kqh_nvx_ct<<<dim3((unsigned)(hidden / 16), tk, 1), KQH_CT_T, 0, s>>>(dr, denv, 1);
            } else {
                k_kqh_nvx<4><<<dim3((unsigned)(hidden / 16), tk, 1), 32 * 4, 0, s>>>(dr, denv, 1, ct);
            }
            k_kqh_dn<<<dim3((unsigned)cdiv(hidden, ROWS_PER_BLOCK), t), W, 0, s>>>(dr, denv,
                                                                               (int)tk);
            if (hi(r, g->henv, 10) != 0) {      /* (none: GP_MOE_COMBINE sums) */
                k_kqh_sum<<<dim3((unsigned)cdiv(hidden, T), t), T, 0, s>>>(dr, denv, ct);
            }
            break;
        }
        const int kx = kqh_x_mode(), gt = (int)hlit(r, 14, &bad), dt = (int)hlit(r, 15, &bad);
        const int st = (int)hlit(r, 20, &bad);
        const int has_sh_q6 = hi(r, g->henv, 17) != 0;
        if (kqh_q6k_on() && r->tag[22] == GP_T_NONE && t <= 4 && gt == KQ_Q6_K && dt == KQ_Q6_K &&
            (!has_sh_q6 || st == KQ_Q8_R || st == KQ_Q6_K) && hidden % 256 == 0 && inner % 256 == 0 &&
            !(gg_moe_rot & 1)) {
            if (kqh_q6k_i8_on() && i8x_on() && gg_caps.dp4a &&
                (size_t)t * hidden <= g->kqx_n && (size_t)pairs * inner <= g->kqx_n) {
                const float *xs = (const float *)(g->kqx + g->kqx_n);
                const float *hx = (const float *)(intptr_t)hi(r, g->henv, 0);
                const float *ax = (const float *)(intptr_t)hi(r, g->henv, 8);
                kt_quant(g, hx, (size_t)t * hidden);
                kqh_q6k_i8_gu_launch(dr, denv, g->kqx, xs, t, tk, inner, has_sh_q6, gg_moe_rot & ~4, s);
                kt_quant(g, ax, (size_t)pairs * inner);
                kqh_q6k_i8_dn_launch(dr, denv, g->kqx, xs, t, tk, hidden, has_sh_q6, s);
            } else {
                kqh_q6k_launch(dr, denv, t, tk, inner, hidden, has_sh_q6, gg_moe_rot & ~4, s);
            }
            if (hi(r, g->henv, 10) != 0) {
                k_kqh_sum<<<dim3((unsigned)cdiv(hidden, T), t), T, 0, s>>>(dr, denv);
            }
            break;
        }
        if (kx > 0 && r->tag[22] == GP_T_NONE && hidden % 32 == 0 && inner % 32 == 0 &&
            (size_t)t * hidden <= g->kqx_n && (size_t)pairs * inner <= g->kqx_n &&
            (kx == 2 ? g->kqx_lo && kq_x2_type(gt) && kq_x2_type(dt)    /* (a shared expert of another type: kq_row on float32 x) */
                     : i8x_on() && kq_i8_type(gt) && kq_i8_type(dt) &&
                       (kq_i8_type(st) || hi(r, g->henv, 17) == 0))) {     /* (no shared expert: LFM2) */
            /* int16 x and act as two int8 planes (kq_row_x2), or int8 (kq_rows_i8) */
            const float *xs = (const float *)(g->kqx + g->kqx_n);
            const int8_t *xl = kx == 2 ? kt_lo(g) : NULL;
            const float *hx = (const float *)(intptr_t)hi(r, g->henv, 0);
            const float *ax = (const float *)(intptr_t)hi(r, g->henv, 8);
            /* int16: the routed experts of Q8_0 and Q6_K with the operations of
             * the CPU (k_kqh_x2c), the shared expert with kq_row_x2 */
            const int cx = kx == 2 && kq_x2c_type(gt, (int)hidden) && kq_x2c_type(dt, (int)inner);
            if (kx == 2) {
                kt_quant_x2(g, hx, (size_t)t * hidden);
            } else {
                kt_quant(g, hx, (size_t)t * hidden);
            }
            if (cx) {
                k_kqh_x2c<0><<<dim3((unsigned)cdiv(inner, 2 * ROWS_PER_BLOCK), tk, 2), W, 0, s>>>(
                    dr, denv, g->kqx, xl, xs);
                k_kqh_gu_i8<<<dim3((unsigned)cdiv(inner, ROWS_PER_BLOCK), t, 2), W, 0, s>>>(
                    dr, denv, g->kqx, xl, xs, (int)tk);
            } else {
                k_kqh_gu_i8<<<dim3((unsigned)cdiv(inner, ROWS_PER_BLOCK), pairs, 2), W, 0, s>>>(
                    dr, denv, g->kqx, xl, xs);
            }
            k_kqh_act<<<pairs, T, 0, s>>>(dr, denv, gg_moe_rot & ~4);     /* (the contract: KQ_NVX only) */
            if (kx == 2) {
                kt_quant_x2(g, ax, (size_t)pairs * inner);
            } else {
                kt_quant(g, ax, (size_t)pairs * inner);
            }
            if (cx) {
                k_kqh_x2c<1><<<dim3((unsigned)cdiv(hidden, 2 * ROWS_PER_BLOCK), tk, 1), W, 0, s>>>(
                    dr, denv, g->kqx, xl, xs);
                k_kqh_dn_i8<<<dim3((unsigned)cdiv(hidden, ROWS_PER_BLOCK), t), W, 0, s>>>(
                    dr, denv, g->kqx, xl, xs, (int)tk);
            } else {
                k_kqh_dn_i8<<<dim3((unsigned)cdiv(hidden, ROWS_PER_BLOCK), pairs), W, 0, s>>>(
                    dr, denv, g->kqx, xl, xs);
            }
            if (hi(r, g->henv, 10) != 0) {      /* (none: GP_MOE_COMBINE sums) */
                k_kqh_sum<<<dim3((unsigned)cdiv(hidden, T), t), T, 0, s>>>(dr, denv);
            }
            break;
        }
        /* the routed pairs of Q4_K and Q5_K experts: k_kqh_k (x in registers, rows a warp), for gate
         * and up and for down each when its type has it (Qwen3.6's three layers of Q6_K down: their
         * gate and up too; k_kqh_k has the operations of kq_row, the same bits); the shared expert
         * (the pairs from tk) with k_kqh_gu and k_kqh_dn, when there is one (none: an expert device's
         * job, LFM2; their blocks only returned, 28 us of a job on the M4000) */
        const int kkg = r->tag[22] == GP_T_NONE && kqh_k_ok(gt, (int)hidden);
        const int kkd = r->tag[22] == GP_T_NONE && kqh_k_ok(dt, (int)inner);
        const int has_sh = hi(r, g->henv, 17) != 0;
        extern int kqh_bf12_on(void);
        extern void kqh_bf12_launch(const gp_rec *dr, const int64_t *denv, unsigned t, unsigned tk,
                                    int64_t inner, int64_t hidden, int has_sh, int rot, cudaStream_t s);
        if (kqh_bf12_on() && r->tag[22] == GP_T_NONE && gt == KQ_BF12 && dt == KQ_BF12 &&
            (!has_sh || st == KQ_BF12) && hidden % 32 == 0 && inner % 32 == 0 && !(gg_moe_rot & 1)) {
            kqh_bf12_launch(dr, denv, t, tk, inner, hidden, has_sh, gg_moe_rot & ~4, s);
            if (hi(r, g->henv, 10) != 0) {
                k_kqh_sum<<<dim3((unsigned)cdiv(hidden, T), t), T, 0, s>>>(dr, denv);
            }
            break;
        }
        if ((gg_moe_rot & 16) && ink_nvx_on() && gt == KQ_MXF8 && dt == KQ_MXF8 && !has_sh && r->tag[22] == GP_T_NONE &&
            hidden % 32 == 0 && inner % 32 == 0 && !(gg_moe_rot & 1)) {
            /* Inkling's MXFP8 experts (k_ink_mxf8: 4 rows a warp, x in bfloat16 once): no shared expert */
            const int dsum = hi(r, g->henv, 10) != 0 && t <= INK_NVX_TMAX && hidden % 16 == 0 &&
                             hidden / 16 <= 2 * KQH_NVX_NB;
            if (ink_mxf8_fuse_on()) {
                ink_mxf8_fuse_launch(dr, denv, gg_moe_rot & ~4, dsum, tk, inner, hidden, s);
                if (hi(r, g->henv, 10) != 0 && !dsum) {
                    k_kqh_sum<<<dim3((unsigned)cdiv(hidden, T), t), T, 0, s>>>(dr, denv);
                }
                break;
            }
            k_ink_mxf8<4><<<dim3((unsigned)cdiv(inner, 16), tk, 2), 128, (size_t)hidden * 4, s>>>(dr, denv, 0);
            k_kqh_act<<<pairs, T, 0, s>>>(dr, denv, gg_moe_rot & ~4);
            k_ink_mxf8<4><<<dim3((unsigned)cdiv(hidden, 16), tk, 1), 128, (size_t)inner * 4, s>>>(dr, denv, 1);
            if (hi(r, g->henv, 10) != 0) {
                k_kqh_sum<<<dim3((unsigned)cdiv(hidden, T), t), T, 0, s>>>(dr, denv);
            }
            break;
        }
        if (kkg) {
            kqh_k_launch(dr, denv, gt, (int)hidden, 0, tk, inner, s);
            if (has_sh) {
                k_kqh_gu<<<dim3((unsigned)cdiv(inner, ROWS_PER_BLOCK), t, 2), W, 0, s>>>(dr, denv, (int)tk);
            }
        } else {
            k_kqh_gu<<<dim3((unsigned)cdiv(inner, ROWS_PER_BLOCK), pairs, 2), W, 0, s>>>(dr, denv);
        }
        k_kqh_act<<<pairs, T, 0, s>>>(dr, denv, gg_moe_rot & ~4);
        if (kkd) {
            kqh_k_launch(dr, denv, dt, (int)inner, 1, tk, hidden, s);
            if (has_sh) {
                k_kqh_dn<<<dim3((unsigned)cdiv(hidden, ROWS_PER_BLOCK), t), W, 0, s>>>(dr, denv, (int)tk);
            }
        } else {
            k_kqh_dn<<<dim3((unsigned)cdiv(hidden, ROWS_PER_BLOCK), pairs), W, 0, s>>>(dr, denv);
        }
        if (hi(r, g->henv, 10) != 0) {      /* (none: GP_MOE_COMBINE sums) */
            k_kqh_sum<<<dim3((unsigned)cdiv(hidden, T), t), T, 0, s>>>(dr, denv);
        }
        break;
    }
    default:
        snprintf(gg_error, sizeof(gg_error), gp_op_known(r->op) ? "no GPU kernel for operation %d"
                 : "operation %d is not in the table (reclank/ir/opcodes.py)", r->op);
        return -1;
    }
    if (bad) {
        snprintf(gg_error, sizeof(gg_error),
                 "operation %d: a size is not a literal, or the form is not supported", r->op);
        return -1;
    }
    return 0;
}

/* The interface of inkling.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once
/* ---------- Inkling 2 Mini (docs/INKLING2_PLAN.md, models/inkling2/program.py) ----------
 *
 * The parts of Inkling's layers that no other family has: the block attention residuals (a softmax
 * over the RMS-normalized block states with learned queries, in place of a residual), the message
 * gates of the loop's passes, the L2 clips and log scaling of the queries and relative states, the
 * short convolutions (static, or with per-token taps in the full layers) of k, v and the outputs, and
 * the attention with a relative bias of each token (its relative states times a bank of profiles by
 * distance) and a sink logit of each token and head. The reference is models/inkling2/model.py
 * (Inkling2Model); every record is float32. */

/* GP_INK_ATTN_RES: query [nq, H], blocks [nb, ..] (block b at b bstride), nb, partial [t, H], out
 * [nq, ..] (query q at q ostride), nq, t, H, bstride, ostride, eps. For each token: the stack s of
 * the nb block rows and the partial row, each RMS-normalized (no weight); for each query the softmax
 * over s of q . s / sqrt(H), and out = the sum of p s. A block of INK_AR_T threads a token (a row of 2304 in
 * 3 loads a thread: a step's one block is bound by the latency); nb + 1 <= 6,
 * nq <= 4 (Inkling2Model._attn_res). */
#define INK_AR_T 1024
#define INK_AR_MAXS 6
#define INK_AR_MAXQ 4
/* The bound of k_ink_attn_res and k_ink_chain: on Pascal at most 64 registers by __maxnreg__ (ptxas gave
 * __launch_bounds__(1024) 32, for two blocks an SM, and spilled 424 bytes: the P6000, a verify group of 3 rows
 * 45 -> 17 us; an explicit (1024, 1) still 32); elsewhere the bound of INK_AR_T threads. */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600 && __CUDA_ARCH__ < 700
#define INK_AR_BOUNDS __maxnreg__(64)
#else
#define INK_AR_BOUNDS __launch_bounds__(INK_AR_T)
#endif
__global__ void INK_AR_BOUNDS k_ink_attn_res(const gp_rec *r, const int64_t *e);
/* GP_INK_ATTN_RES of more than INK_AR_MAXQ queries (a pass's messages): a block of 256 a (query, row) */
__global__ void __launch_bounds__(256) k_ink_attn_res_q(const gp_rec *r, const int64_t *e);
/* GP_INK_ATTN_RES of a prompt's group (t >= INK_ARW_T rows, nq <= INK_AR_MAXQ): a warp a row, 4 a block of 128 */
#define INK_ARW_T 64
__global__ void __launch_bounds__(128) k_ink_attn_res_w(const gp_rec *r, const int64_t *e);

/* GP_INK_RMSCAT: h [t, H], m [t, H], out [t, 2 H], t, H, eps: out = [rms(h), rms(m)] (no weight), the
 * input of a message gate's down projection (Inkling2Model._gate). A block of INK_AR_T a token. */
__global__ void __launch_bounds__(INK_AR_T) k_ink_rmscat(const gp_rec *r, const int64_t *e);

/* GP_INK_GATE_MIX: h, m, f, g [n], out [n], n: out = (1 - tanh f) h + tanh(g) m (f, g: the forget and
 * gain projections of the gate's down output). */
__global__ void k_ink_gate_mix(const gp_rec *r, const int64_t *e);

/* GP_INK_QR: q [t, nh hd], r [t, nh dr] (in place), qs [nh hd], rs [nh dr] (the learned scales), pos,
 * t, nh, hd, dr, qclip, rclip, logs (1: the full layers' log scaling), alpha, floor. Each head vector
 * times its scale, L2-clipped (x min(thr / (|x| + 1e-6), 1)), then with logs times tau = 1 + alpha
 * ln(max((pos + j + 1) / floor, 1)). A block a token, a warp a head (hd <= 128, dr <= 32). */
__global__ void __launch_bounds__(256) k_ink_qr(const gp_rec *r, const int64_t *e);

/* GP_INK_CONV: x [t, C], dyn [t, heads K] (or null), w, state [K - 1, C] (the last inputs; updated), out,
 * pos, t, C, heads, hd, mode, norm, thr, eps, cache. The causal depthwise conv of kernel K = 4 over the
 * state rows and x:
 * - mode 0 (static): w [C, K] (tap K - 1 the current token), y = (conv + x) / sqrt(K + 1);
 * - mode 1 (dynamic): w [K, C] (lag 0 the current token), the taps w[lag][c] + dyn[j][head(c) K + lag],
 *   y = (sum + x) / sqrt(2 K + 1).
 * Then each head of hd values: norm 1, the L2 clip to thr; 2, the RMS norm (no weight, eps); 0 none.
 * cache 1: y as float16 to row pos + j of out [*, C] (a visit's K or V; with ring > 0, operand 16, row
 * (pos + j) % ring: the sliding visits' ring), else float32 to row j. A block of 256 a token
 * (k_ink_conv), then k_ink_conv_state (one thread a channel) the new state; a run of one row (one block)
 * makes its new state at the end of k_ink_conv. C <= INK_CONV_MAXC. */
#define INK_CONV_K 4
#define INK_CONV_MAXC 2304
__global__ void __launch_bounds__(256) k_ink_conv(const gp_rec *r, const int64_t *e);
__global__ void k_ink_conv_state(const gp_rec *r, const int64_t *e);

/* GP_INK_ATTN: q [t, nh hd], rs [t, nh dr] (both after GP_INK_QR), K, V [*, nkv hd] (the visit's float16
 * cache; key k at row k, or k % ring with ring > 0, operand 16), proj [dr, ext], sink [t, nh], pos, out
 * [t, nh hd], t, nh, nkv, hd, dr, ext, win, scale, ring, bidir, anchor. With bidir (operand 17) each query sees
 * the keys up to pos + t - 1 (the drafter's block, not causal); with anchor (18) the window from the group's
 * start, pos - win + 1, for all its queries (the drafter's local layers). Query j of
 * head h at p = pos + j over the keys k from lo (p - win + 1 with a window, else 0) to p: the score q .
 * K[k] scale + rel[d] (d = p - k < ext; rel = rs_h proj, a table in shared memory), the softmax with
 * the sink logit (a zero value), out = the sum of p V (GQA: kv head h / (nh / nkv)). A block of
 * INK_AT_W warps a (head, query): each warp an online softmax over its keys (a lane 4 of the 128
 * values), then the warps' parts joined. hd = 128, dr <= 32, ext <= INK_AT_EXT. */
#define INK_AT_W 8
#define INK_AT_EXT 1024
/* A group of at most INK_AT_TMAX rows (a step, a verify group) splits each (head, query)'s keys into
 * INK_AT_NS ranges (gridDim.z; cut by the run's position, so a graph's launch fits any): their parts (the max, the sum, 128 values:
 * INK_AT_PART floats) in a scratch of the unit, then k_ink_attn_join (a block a (head, query)) adds them and
 * the sink (a step at 1000 keys: 24 blocks of 109 us each). At most 32 heads. */
#define INK_AT_TMAX 16
#define INK_AT_NS 32
#define INK_AT_PART 130
__global__ void __launch_bounds__(32 * INK_AT_W) k_ink_attn(const gp_rec *r, const int64_t *e);
/* GP_INK_ATTN of a small group, G query heads a key head in a block (a block a (key head, query, range): INK_AT_NSG
 * ranges), the last range of each joining (rg: the GP_SIGMUL of the gate after it, or null) */
#define INK_AT_NSG 16
template <int G, bool RPOW2 = false>
__global__ void __launch_bounds__(32 * INK_AT_W, 2) k_ink_attn_g(const gp_rec *r, const int64_t *e, const gp_rec *rg);
/* rg: the GP_SIGMUL after the record on its out (its gate, operand 1), or null */
__global__ void __launch_bounds__(128) k_ink_attn_join(const gp_rec *r, const int64_t *e, int ns, const gp_rec *rg);

/* ---------- the drafter (models/inkling2/dspark.py) ---------- */

/* GP_INK_MIXNORM: taps [4, ...] (tap k at k ts; row j at j H), alpha [4], w [H], out, t, H, eps, ts, ring, pos:
 * out = rmsnorm(sum_k alpha_k taps[k][j]) w, to row j of out, or with ring > 0 to row (pos + j) % ring. A block
 * of 256 a row. */
__global__ void __launch_bounds__(256) k_ink_mixnorm(const gp_rec *r, const int64_t *e);

/* GP_INK_DPREP: x [t, nh hd], w [hd] (or null: no norm), out, pos, t, nh, hd, theta, eps, rope, cache, ring: each
 * head row's RMS norm (times w), then with rope the NEOX rope of position pos + j (the angle in double); to rows
 * of out (float32), or with cache 1 as float16 to row pos + j of out [*, nh hd] (ring > 0: (pos + j) % ring).
 * A block of hd threads a (row, head). */
__global__ void k_ink_dprep(const gp_rec *r, const int64_t *e);

/* GP_INK_RNN: proj [3 R] (the gate, candidate and output parts), state [R] (in place), latent [R], R: g =
 * sigmoid(gate); state = g state + (1 - g) tanh(candidate); latent = tanh(output). One block. */
__global__ void k_ink_rnn(const gp_rec *r, const int64_t *e);

/* GP_INK_CONV_STATE: x [*, C] (a verify group's conv input rows), state [3, C], C, n: the state after the first
 * n rows (n: operand 3, a slot; the commit of a verify group whose INK_CONV left the state, operand 17). */
__global__ void k_ink_conv_state_n(const gp_rec *r, const int64_t *e);

/* The runner's chain of a step's records (runner.cu ink_chain: GP_INK_CONV, _ATTN_RES, _RMSCAT, _QR, _GATE_MIX,
 * GP_RMS_NORM, GP_ADD, GP_SIGMUL, GP_COPY of one row): r0 .. r0 + n - 1 in one block of INK_AR_T, each as its
 * own kernel computes it (the same bits; GP_RMS_NORM's sum in the block's order, not k_rms_norm's of 256), the
 * threads synced between them. */
__global__ void INK_AR_BOUNDS k_ink_chain(const gp_rec *r0, const int64_t *e, int n);

/* The runner's fused records of a step (runner.cu ink_resn): [GP_INK_CONV] [GP_ADD] [GP_COPY]... GP_INK_ATTN_RES
 * [GP_RMS_NORM]... of one row: INK_RN_P blocks of INK_RN_T (a power of 2: the barrier's count wraps), a thread
 * a channel (H <= INK_RN_P INK_RN_T), two barriers of the grid. */
#define INK_RN_T 96
#define INK_RN_P 32
/* Pascal (30 SMs): 16 blocks of 160 threads fit 1 block/SM (vs 32-on-30 2x tail) and cover H <= 2560 */
#define INK_RN_TP 160
#define INK_RN_PP 16
/* the most rows of k_ink_resn's small groups (gridDim.y: a verify group of up to 3 drafts) */
#define INK_RN_MAXT 4
template <int NP, int NT_TH, int MQ>
__global__ void __launch_bounds__(NT_TH) k_ink_resn(const gp_rec *r0, const int64_t *e, int cv, int ad, int nc,
                                                    int nn);
template <int NP, int NT_TH>
__global__ void __launch_bounds__(NT_TH) k_ink_mixn(const gp_rec *r0, const int64_t *e, int na, int nn);

/* The runner's router of a step (runner.cu ink_router): GP_KQ_LINEAR r of float32 rows (one token, E <= 128 of
 * them) and GP_ROUTER_SIG rs of its logits in one launch (k_kq_linear's blocks; the last's warp the choices). */
__global__ void __launch_bounds__(32 * KQ_RPB) k_ink_router(const gp_rec *r, const int64_t *e, const gp_rec *rs);
int ink_fgn_mixn_on(void);
void ink_fgn_mixn_launch(const gp_rec *dr, const int64_t *denv, int na, int nn, int H, int t, cudaStream_t s);

/* GP_KQ_HOT_MOE's KQ_NVX experts of a step (Inkling's act: the runner's choice) as k_kqh_nvx_q (its grid and bits),
 * a lane a row pair of a block of 32 columns (no shuffles), x in shared memory; KS warps a group of 16 rows, each
 * INK_NVX_NQ quads of blocks at once (the 72 blocks of 2304 columns: 6 warps; 36 of 1152: 3). */
#define INK_NVX_NQ 3
#define INK_NVX_TMAX 16     /* the tokens of a group at most (dn 2: the sum of the pairs in the down kernel) */
template <int KS, bool X2>
__global__ void __launch_bounds__(32 * KS) k_ink_nvx(const gp_rec *r, const int64_t *e, int dn, const int8_t *xq,
                                                    const int8_t *xl, const float *xs);
int ink_nvx_fuse_on(void);
void ink_nvx_fuse_launch(const gp_rec *dr, const int64_t *denv, int rot, int dsum, unsigned tk,
                         int64_t inner, int64_t hidden, int8_t *kqx, int8_t *kqx_lo, float *xs,
                         size_t act_off, cudaStream_t s);
/* GP_KQ_HOT_MOE's act (k_kqh_act's) and its int16 form in two planes (k_quant_x2's) in one kernel: n values */
__global__ void __launch_bounds__(256) k_ink_actq(const gp_rec *r, const int64_t *e, int rot, int8_t *qh, int8_t *ql,
                                                  float *xs, float *xsum, int n);
/* GP_KQ_HOT_MOE's KQ_MXF8 products of a step's routed pairs (Inkling's act: the runner's choice): x rounded to
 * bfloat16 once in shared memory (cols floats, dynamic), R rows a warp, 4 warps; dn 0 gate and up, 1 down. */
template <int R>
__global__ void __launch_bounds__(128) k_ink_mxf8(const gp_rec *r, const int64_t *e, int dn);
int ink_mxf8_fuse_on(void);
void ink_mxf8_fuse_launch(const gp_rec *dr, const int64_t *denv, int rot, int dsum, unsigned tk,
                          int64_t inner, int64_t hidden, cudaStream_t s);

/* The runner's batch of a step's few long KQ_BF12 rows (runner.cu ink_down_batch: the message gates' downs): a block
 * INK_DN_R rows of a record, a warp each 512 columns (at most INK_DN_W warps: 8192 columns). */
#define INK_DN_R 4
#define INK_DN_W 16
__global__ void __launch_bounds__(32 * INK_DN_W) k_ink_down_n(const gp_rec *r0, const int64_t *e, int n);
void ink_down_nt_launch(const gp_rec *dr, const int64_t *denv, int n, int t, unsigned db, unsigned dw, cudaStream_t s);

/* GP_KQ_GROUP_MOE's KQ_NVX experts of a prompt's group with x in its int16 form on the tensor cores (the runner's
 * choice for Inkling's act: DN 0 gate and up, 1 down; KT_SMEM_X2(64, 2) bytes of shared memory) */
template <int DN>
__global__ void __launch_bounds__(256) k_ink_qmoe_x2(const gp_rec *r, const int64_t *e, const int8_t *xq,
                                                     const int8_t *xl, const float *xs, const float *xsum);

/* GP_INK_ATTN of a prompt's group (t > INK_AT_TMAX, hd 128, dr 16, no bidir nor anchor) on the tensor cores:
 * FlashAttention-2 (fp16 mma, float32 sums), a block a (head, INK_TC_Q queries), key tiles of INK_TC_K, the
 * relative bias on the tensor cores (hi and lo fp16 parts) */
#define INK_TC_Q 64
#define INK_TC_K 32
__global__ void __launch_bounds__(128, 2) k_ink_attn_tc(const gp_rec *r, const int64_t *e);
/* GP_INK_ATTN of a prompt's group without the tensor cores (k_ink_attn_f; t > INK_AT_TMAX, no bidir nor anchor,
 * hd 128, dr 16, G query heads a key head): FlashAttention on the CUDA cores in float32, a block a (key head,
 * INK_AF_Q queries) with the G heads' rows of its queries, the keys in tiles of INK_AF_K staged as float32 */
#define INK_AF_Q 8
#define INK_AF_K 32
template <int G, bool RPOW2 = false>
__global__ void __launch_bounds__(128) k_ink_attn_f(const gp_rec *r, const int64_t *e);
/* GP_KQ_GROUP_MOE's KQ_MXF8 experts of a prompt's group on the tensor cores in bfloat16 (x two planes; the
 * runner's choice for Inkling: DN 0 gate and up, 1 down; the window w0, wn of the sort) */
template <int DN>
__global__ void __launch_bounds__(256) k_ink_qmoe_mx(const gp_rec *r, const int64_t *e, int w0, int wn);
/* GP_KQ_GROUP_MOE's KQ_MXF8 experts without the tensor cores (Pascal: float32 tiled GEMM, ink_e4m3x4 decode) */
template <int DN>
__global__ void __launch_bounds__(256) k_ink_qmoe_mx_f(const gp_rec *r, const int64_t *e, int w0, int wn);

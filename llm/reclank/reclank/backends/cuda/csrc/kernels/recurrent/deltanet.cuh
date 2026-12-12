/* The interface of deltanet.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once

__global__ void k_gdn_conv_par(const gp_rec *r, const int64_t *e);
template <int KD>
__global__ void __launch_bounds__(KD) k_gdn_prep(const gp_rec *r, const int64_t *e);

#define GDN_TC 32
template <int KD, int GS, bool CH = false, int TC = GDN_TC>
__global__ void __launch_bounds__(128) k_gdn_scan(const gp_rec *r, const int64_t *e);
template <int KD>
__global__ void __launch_bounds__(KD) k_gdn_out(const gp_rec *r, const int64_t *e);

/* RECLANK_GPU_GDN_PAR: the threads of a column of the state in k_gdn_scan
 * for a group of at least GDN_PAR_MIN tokens with no log (4 or 8; 0 keeps
 * k_gdn_heads). */
#define GDN_PAR_MIN 64
int gdn_par_on(void);
__global__ void k_gdn_commit_conv(float *conv, const float *log, int n, int kernel, int cd,
                                  size_t lrow);
template <int KD>
__global__ void __launch_bounds__(KD) k_gdn_commit_heads(float *S, const float *log, int n,
                                                         int cd, size_t lrow, int ch);
extern const uint8_t **gg_pool_tab;
extern int gg_pool_cap;
extern "C" int rc_gpu_set_pool(const int64_t *tab);

/* Fences (gpumm.GpuMem): rc_gpu_fence records an event on the stream of the
 * programs after the work queued so far (a run returns before the GPU is
 * done) and returns its number; rc_gpu_fence_done(n, wait) gives 1 when that
 * work is done (wait: wait for it), 0 if not yet, -1 on an error. The events
 * are a ring: a fence older than the ring is done. */
#define GG_FENCES 4096
extern cudaEvent_t gg_fev[GG_FENCES];
extern int64_t gg_fseq;
extern int gg_fev_ep;
extern int64_t gg_fev_base;
extern "C" int64_t rc_gpu_fence(void);
extern "C" int rc_gpu_fence_done(int64_t n, int wait);
extern "C" int rc_gpu_pool_dims(int *k);

/* The bytes of slot of part (0 gate, 1 up, 2 down; per: the bytes of one
 * expert of that part): the store of the layer (operands 4, 5, 6), or a
 * block of the pool. */
__device__ __forceinline__ const uint8_t *kqh_wslot(const gp_rec *r, const int64_t *e, int slot,
                                                    int part, size_t per)
{
    if (slot >= KQH_WARM) {
        return pool_block(slot, part);
    }
    return DP(const uint8_t, 4 + part) + (size_t)slot * per;
}

__device__ __forceinline__ int kqh_slot(const gp_rec *r, const int64_t *e, int j)
{
    int tk = DI(16) * DI(11);
    /* the shared expert: none when its gate matrix (operand 17) is null (LFM2) */
    return j >= tk ? (DP(const uint8_t, 17) != NULL ? 0 : -1) : DP(const int, 3)[DP(const int, 2)[j]];
}

/* Operands 22 and 23 (or none): zc (the flags of the pairs that read the
 * pinned copy of the experts in host memory, GP_HOT_SPLIT), and a table of
 * the device addresses of the gate, up, and down experts of the copy
 * (mapped: the GPU reads them over PCIe). */
__device__ __forceinline__ int kqh_zc(const gp_rec *r, const int64_t *e, int j)
{
    return r->tag[22] != GP_T_NONE && j < DI(16) * DI(11) && DP(const int, 22)[j] != 0;
}

/* A pair that the GPU computes: a hot expert, the shared expert, or a cold
 * expert of the copy (kqh_zc). */
__device__ __forceinline__ int kqh_on(const gp_rec *r, const int64_t *e, int j)
{
    return kqh_slot(r, e, j) >= 0 || kqh_zc(r, e, j);
}
__global__ void k_kqh_gu(const gp_rec *r, const int64_t *e, int jofs = 0);
extern int gg_moe_rot;
extern "C" void rc_gpu_set_moe_rot(int on);
extern "C" void rc_gpu_set_moe_clamp(int on);
extern "C" void rc_gpu_set_moe_inkling(int on);
extern "C" void rc_gpu_set_moe_contract(int on);

__device__ __forceinline__ float rc_bf16r(float v)
{
    unsigned u = __float_as_uint(v);
    return __uint_as_float((u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u);
}

__device__ __forceinline__ float moe_b12x_act(float g, float u)
{
    g = rc_bf16r(g);
    u = rc_bf16r(u);
    /* the operations of kq_b12x_act of the CPU (rc_dexp, IEEE products): the same bits */
    return rc_bf16r(__fmul_rn(rc_bf16r(__fmul_rn(g, __frcp_rn(__fadd_rn(1.f, rc_dexp(-g))))), u));
}

/* the contract's MoE output from the routed sum acc (of the y rows) and the shared expert's down
 * row s with its gate logit sl (has: there is one) */
__device__ __forceinline__ float moe_b12x_out(float acc, int has, float sl, float s)
{
    float routed = rc_bf16r(acc);
    if (!has) {
        return routed;
    }
    float sg = rc_bf16r(__frcp_rn(1.f + expf(-rc_bf16r(sl))));
    return rc_bf16r(routed + rc_bf16r(sg * rc_bf16r(s)));
}

__device__ __forceinline__ float moe_act(float g, float u, int act)
{
    if (act & 4) {
        return moe_b12x_act(g, u);
    }
    if (act & 16) {
        /* Inkling 2 (Inkling2LoopSoftcappedSwiGLU): softcap(g, 4) sigmoid(g) softcap(u, 25) */
        return 4.f * tanhf(g * 0.25f) * (1.f / (1.f + expf(-g))) * (25.f * tanhf(u * 0.04f));
    }
    if (act & 2) {
        g = fminf(g, 10.f);
        u = fminf(fmaxf(u, -10.f), 10.f);
    }
    return qw_silu(g) * u;
}
__global__ void k_kqh_act(const gp_rec *r, const int64_t *e, int rot);
__global__ void k_kqh_dn(const gp_rec *r, const int64_t *e, int jofs = 0);

/* The routed pairs (j < t top_k) of GP_KQ_HOT_MOE with Q4_K or Q5_K experts
 * of NB blocks a row (gate and up: blockIdx.z; DN: down): a warp does
 * KQH_K_R rows of the expert with x of each lane in registers (the 8 values
 * of each block it reads in kq_row_part, and their sums), loaded once, in
 * place of a warp a row that reads all of x for each row (8 KB of x for the
 * 1.15 KB of a Q4_K row of 2048). STAGE: the rows of the warp first go to
 * shared memory with 16-byte loads (when they are 16-byte aligned). Each
 * row has the operations of kq_row (the same bits). Qwen3.6 on the GTX 1070,
 * 12 pairs a layer: gate or up 125 -> 86 us, down (STAGE) 158 -> 64 us. */
#define KQH_K_R 4
template <int FIVE, int NB, int DN, int STAGE>
__global__ void __launch_bounds__(32 * ROWS_PER_BLOCK) k_kqh_k(const gp_rec *r, const int64_t *e);

/* The float of byte K of v (each byte an integer < 2^23: exact) without an I2F (a quarter rate on Maxwell,
 * and a wait on its result): 0x4B0000vv less 2^23 */
template <int K>
__device__ __forceinline__ float kq_fbyte(uint32_t v)
{
    return __uint_as_float(__byte_perm(v, 0x4B000000u, 0x7440 | K)) - 8388608.f;
}

__device__ __forceinline__ float kq_dot4f(uint32_t q, float4 x)
{
    return kq_fbyte<0>(q) * x.x + kq_fbyte<1>(q) * x.y + kq_fbyte<2>(q) * x.z + kq_fbyte<3>(q) * x.w;
}
template <int FIVE, int NB, int DN, int R, int XREG>
__global__ void __launch_bounds__(32 * ROWS_PER_BLOCK, 4) k_kqh_kf(const gp_rec *r, const int64_t *e);
int kqh_k_ok(int type, int cols);
void kqh_k_launch(const gp_rec *dr, const int64_t *denv, int type, int cols, int dn, unsigned tk,
                         int64_t rows, cudaStream_t s);
template <int KS>
__global__ void __launch_bounds__(32 * KS) k_kqh_nvx(const gp_rec *r, const int64_t *e, int dn, int ct = 0);

/* The KQ_NVX experts of GP_KQ_HOT_MOE with FP4-Local's A16 contract (gg_moe_rot 4), with the operations
 * of the CPU's kq_nvx_rows_f in their order, so a hot and a cold expert give the same bits: for each
 * row and half block of 16 columns four float32 sums a_u (fma over the 4 steps, w = the E2M1 value),
 * t = (a0 + a1) + (a2 + a3) (the threads, into shared memory), then a thread for each row f = fma(t,
 * s 2^-8, f) over the halves in order, f 256 g (gate, up) or the pair's y = bf16(bf16(f 256) bf16(w g))
 * (down). x: the float rows (bfloat16 values). */
#define KQH_CT_NH 320       /* the most halves of a row (5120 columns) */
#define KQH_CT_T 256        /* (the threads of a block: the loads of more tasks in flight) */
__global__ void __launch_bounds__(KQH_CT_T) k_kqh_nvx_ct(const gp_rec *r, const int64_t *e, int dn);

/* The KQ_NVX experts of GP_KQ_HOT_MOE on int8 x (xq, xs of kt_quant), or
 * int16 x as two int8 planes (X2: xq the high plane, xl the low one, xs of
 * kt_quant_x2), with the operations of the CPU (kq_nvx_rows): for each block
 * of 32 columns the exact sums a0, a1 of each half (the codes as twice
 * their values, int8, by dp4a; X2: 128 hi + lo), p = a1 s1 + a0 s0 (one
 * fma), then for each row f = fma(p, xs, f) over the blocks in their order,
 * and f 128 g. The warps take the blocks as k_kqh_nvx; each p goes to
 * shared memory, and one thread for each row adds them in order. The bits
 * of the CPU, for a token alone and in a group (scripts/check_nvx_hot.py).
 * RECLANK_GPU_KQH_X chooses (x2, the default, as RECLANK_MOE_X16 of the CPU;
 * i8; f32: k_kqh_nvx, float32 x, not the bits of the CPU). */
#define KQH_NVX_NB 128      /* the most blocks of 32 columns (4096 columns) */
template <int KS, bool X2>
__global__ void __launch_bounds__(32 * KS) k_kqh_nvx_q(const gp_rec *r, const int64_t *e, int dn,
                                                       const int8_t *xq, const int8_t *xl, const float *xs);
int kqh_nvx_on(void);
int kqh_q6k_on(void);
int kqh_q6k_i8_on(void);
void kqh_q6k_launch(const gp_rec *dr, const int64_t *denv, unsigned t, unsigned tk,
                    int64_t inner, int64_t hidden, int has_sh, int rot, cudaStream_t s);
void kqh_q6k_i8_gu_launch(const gp_rec *dr, const int64_t *denv, const int8_t *xq, const float *xs,
                          unsigned t, unsigned tk, int64_t inner, int has_sh, int rot, cudaStream_t s);
void kqh_q6k_i8_dn_launch(const gp_rec *dr, const int64_t *denv, const int8_t *axq, const float *axs,
                          unsigned t, unsigned tk, int64_t hidden, int has_sh, cudaStream_t s);
__global__ void k_kqh_sum(const gp_rec *r, const int64_t *e, int ct = 0);

#define KQH_TOPK_MAX 16      /* the most experts of a token (k_moe_combine) */
__global__ void k_moe_combine(const gp_rec *r, const int64_t *e, int ct);
__global__ void k_add_rms(const gp_rec *r, const int64_t *e);

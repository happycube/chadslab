/* The interface of glm53.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once

template <int NT>
__global__ void __launch_bounds__(256) k_f16g_gemv(const gp_rec *r, const int64_t *e);

#define F16G_BM 64
#define F16G_BN 64
#define F16G_BK 16
__global__ void __launch_bounds__(256) k_f16g_tile(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(512) k_glm_ln(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(512) k_glm_pool(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(256) k_glm_expand(const gp_rec *r, const int64_t *e);

/* ---------- mHC of a step: the mixes over many blocks, the coefficients once ----------
 *
 * GP_GLM_HC_MIX: h [t, n] (the streams side by side), fn [24, n], base [24],
 * scale [3], raw [t, 24], coef [t, 20] (post 4, then comb 16), part [t,
 * GLM_HC_NCH, 25] (scratch), t, n, eps, hc_eps, iters. raw = (h . fn_m) /
 * sqrt(mean h^2 + eps), as GP_DS_HC_MIX (its sums over GLM_HC_NCH chunks of
 * the columns, then in their order); coef: the post and comb of ds_hc_coef
 * (the Sinkhorn of comb, once for the token: GP_DS_HC_POST made them in each
 * of its blocks, thread 0 alone, 92 us of a step). k_glm_hc_part: a block for
 * each (chunk, token); k_glm_hc_coef: a warp for each token.
 *
 * GP_GLM_HC_POST: y [t, dim], res [t, 4, dim], coef [t, 20], out [t, 4,
 * dim] (may be res), t, dim: out_k = post_k y + sum_j comb_jk res_j. */
#define GLM_HC_NCH 32
__global__ void __launch_bounds__(256) k_glm_hc_part(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(32) k_glm_hc_coef(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(256) k_glm_hc_post(const gp_rec *r, const int64_t *e);
__global__ void k_glm_rope(const gp_rec *r, const int64_t *e);
__global__ void k_glm_ring_put(const gp_rec *r, const int64_t *e);

#define GLM_DSP_QB 4
#define GLM_DSP_MAXK (2048 + 16)
__global__ void __launch_bounds__(256) k_glm_dsp_attn(const gp_rec *r, const int64_t *e);

/* ---------- the MLA of a prompt group on the tensor cores ----------
 *
 * GP_GLM_ATTN: q [t, 64, 512] (the latent queries), lat [*, 512] (the
 * bfloat16 latents), sel [t, maxk], cnt [t], out [t, 64, 512], H (64), hd
 * (512), scale, maxk, t: each query's 64 heads over its selected latents
 * (the keys and the values), softmax(scale q k) k, no sink. k_ds_attn_g ran
 * it on the CUDA cores (510 ms a layer for 4096 queries at 8K). A block for
 * each query, 8 warps; the query's 64 heads (times scale) in shared memory as
 * float16, the latents 16 at a time from the cache (bfloat16 to float16:
 * exact at their sizes); a pass with a running softmax: warp w the scores of
 * heads 16 (w % 4) .. + 15 and keys 8 (w / 4) .. + 7 of the chunk (mma.sync
 * m16n8k16, float32 sums), the max and the sum of each head (one thread a
 * row), P float16, then warp w the output of its 16 heads and dims 256 (w /
 * 4) .. + 255 (V by ldmatrix.trans). */
#define GA_KC 16
#define GA_LD 520
#define GA_SMEM ((size_t)(64 + GA_KC) * GA_LD * 2 + 64 * (GA_KC + 1) * 4 + 64 * (GA_KC + 8) * 2)
__global__ void __launch_bounds__(256, 1) k_glm_attn_tc(const gp_rec *r, const int64_t *e);

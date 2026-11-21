/* The interface of hot.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once
/* DeepSeek V4.1: the products of the hot experts (GP_DS_HOT_MOE; step.cu
 * gives the operands, the act and the combine), in a module of their own:
 * reclank_cuda.cu includes it after step.cu, and bench/ds_prefill.cu builds
 * it alone on operands dumped from a real run (RECLANK_DS_DUMP). A step and a
 * verify group: a block for each pair (k_ds_hot_gu, k_ds_hot_dn). A group of
 * a prompt: a block for each expert's rows (k_ds_hot_gu_g, k_ds_hot_dn_g; on
 * the tensor cores k_ds_hot_tc; k_ds_hot_tc6 on the items of k_ds_hot_lists).
 * The same bits in all of them: those of the CPU parts. */
#pragma once
#include "../frag.cuh"
#include "common.cuh"
__global__ void __launch_bounds__(256) k_ds_hot_gu(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(256) k_ds_hot_dn(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(256) k_ds_hot_gu_g(const gp_rec *r, const int64_t *e);
__global__ void __launch_bounds__(256) k_ds_hot_dn_g(const gp_rec *r, const int64_t *e);
template <bool DN>
__global__ void __launch_bounds__(128) k_ds_hot_tc(const gp_rec *r, const int64_t *e);

/* The pairs of each expert that map holds, once for the kernels of a record (k_ds_hot_tc rescanned
 * all the pairs of the group in each of its blocks), in items of up to ch pairs of one expert (one
 * expert can take most of the pairs of a group: 327 of 430 on a real one, and its blocks ran its
 * pairs in turn while the others had finished): ex [nx] the expert of each item (in id order), off
 * [nx] its first pair in pl, cn [nx] its count of pairs, pl the pairs of each expert in turn (in any
 * order: each pair's sums are its own), nx (one int). One block of DS_HL_E threads, E <= DS_HL_E. */
#define DS_HL_E 1024
__global__ void __launch_bounds__(1024) k_ds_hot_lists(const int *idx, const int *map, int np, int E, int ch,
                                                       int *ex, int *off, int *cn, int *pl, int *nx);

/* k_ds_hot_tc's sums (the same bits) on the items of k_ds_hot_lists (no scan of the pairs; the
 * items z, z + Z, ...: blockIdx.z, or y for the down rows, of Z in the grid), so the pairs of one
 * busy expert run in parallel. A warp for RG groups of 16 rows (a block of 4 warps for 64 RG rows),
 * the item's pairs PT tiles of 8 at a time: the A fragments of a block of 32 columns decoded once
 * for the tiles (k_ds_hot_tc decoded them again for each tile of 8, in each of its warps). The
 * block copies the weights of its rows and the x of the pairs for KB blocks of 32 columns at a time
 * (a stage) to shared memory, S stages in flight (cp.async): the warps no longer wait on each
 * block's loads (7.7 of 11.4 cycles an instruction without). The items of up to 8 PT pairs; KB
 * divides the blocks of a row and is a multiple of 4. Dynamic shared memory: ds_tc6::smem. */
template <int PT, int RG, int KB, int S>
struct ds_tc6 {
    static constexpr int NP = 8 * PT;
    static constexpr int WB = 4 * RG * KB * MXX_BB;     /* the weights of a stage */
    static constexpr int XR = KB * 32 + 16;              /* a pair's x of a stage, one plane (padded) */
    static constexpr int SB = WB + 2 * NP * XR + NP * KB * 4;
    static constexpr size_t smem = (size_t)S * SB;
};
template <bool DN, int PT, int RG, int KB, int S>
__global__ void __launch_bounds__(128) k_ds_hot_tc6(const gp_rec *r, const int64_t *e, const int *exl,
                                                   const int *offl, const int *cnl, const int *pll,
                                                   const int *nxp);

/* The form of k_ds_hot_tc6 that the runner takes (the fastest on the real groups of bench/ds_prefill.cu):
 * items of 24 pairs, 3 tiles of 8, 2 groups of 16 rows a warp, 4 blocks of columns a stage, 2 stages;
 * DS_TC6_Z items at a time in the grid. hl: the lists' scratch, ds_hot_hl_ints(tk, E) ints. The lists,
 * then the gate and up rows (dn 0) or the down rows (dn 1). */
#define DS_TC6_CH 24
#define DS_TC6_Z 128
typedef ds_tc6<3, 2, 4, 2> ds_tc6_run;
size_t ds_hot_hl_ints(size_t tk, size_t E);
int ds_hot_tc6_fits(int64_t H, int64_t I, int64_t E);
void ds_hot_tc6(int dn, const gp_rec *dr, const int64_t *denv, const int *idx, const int *map, int *hl,
                       int64_t tk, int64_t E, int64_t H, int64_t I, cudaStream_t s);

/* The interface of drafter.cu (build.py: each .cu a unit; rc_all.cuh has every interface). */
#pragma once

__global__ void k_f32_linear(const gp_rec *r, const int64_t *e);
__global__ void k_draft_top(const gp_rec *r, const int64_t *e);
__global__ void k_draft_sel(const gp_rec *r, const int64_t *e);
__global__ void k_draft_best(const gp_rec *r, const int64_t *e);
__global__ void k_softcap(const gp_rec *r, const int64_t *e);
__global__ void k_argmax(const gp_rec *r, const int64_t *e);
__global__ void k_embed_q4(const uint8_t *table, const int *tok, float *out, int cols, float scale);
__global__ void k_embed_q4_rows(const uint8_t *table, const int *tok, float *out, int cols,
                                float scale);
__global__ void k_argmax_rows(const float *x, int vocab, int *out);
__global__ void k_sample_row(const float *x, int n, float cap, float t, double u, int *out);
/* rejection sampling of a speculative round (drafter.cu: the stats of the rows, then the accept and the token) */
__global__ void __launch_bounds__(1024) k_spec_stats(const float *P, const float *Q, int k, int V, float cap,
                                                     float t, double *st);
__global__ void __launch_bounds__(1024) k_spec_accept(const float *P, const float *Q, int k, int V, float cap,
                                                      float t, const int *d, const double *u, const double *st,
                                                      int *out);
__global__ void k_embed_bf12_rows(const uint8_t *table, const int *tok, float *out, int cols, float scale);
template <int NT, int R>
__global__ void k_bf12_head(const uint8_t *w, const float *x, float *out, int rows, int cols, float cap, int nx);

/* The program interpreter of reclank on a CUDA GPU.
 *
 * SPLIT_PLAN.md, phase 3. The CPU interpreter (gemma_run in bf16_linear.c)
 * runs the records of a program in one OpenMP region. This file runs the
 * same records on the GPU. The Python side (reclank/backends/cuda/runtime.py) copies the
 * weights and the buffers of the program to the GPU. It changes each host
 * address of the records to the device address of the same data.
 *
 * Each kernel gets the address of its record and of the environment in
 * device memory. The kernel reads its operands from the record, as gp_step
 * does on the CPU. Thus the arguments of each launch stay the same from one
 * step to the next. Only the environment changes: the position, and the
 * addresses of buffers that can move, such as the cache. The first run
 * records the launches in a CUDA graph. Each later run writes the
 * environment and starts the graph with one call.
 *
 * The scalar operations (codes 1 to 15) run on the host before the launches.
 * Each of them writes a new slot of the environment, so their order does not
 * depend on the kernels.
 *
 * The kernels do not give the bits of the CPU kernels, because they add the
 * values in a different order. scripts/check_gpu.py compares the two.
 *
 * The file covers the operations of a decode step of one token of the E4B
 * model, and of the 26B model without the experts. The output head is
 * rc_gpu_q6k_head, or rc_gpu_q4_head for a file that keeps the head in Q4_0. The
 * launch of any other operation gives an error.
 *
 * A step of the 26B keeps its experts on the CPU (SPLIT_PLAN.md, phase 4).
 * Three records of the program move the work to the CPU and back:
 *
 * - GP_TO_HOST copies the input of the experts to pinned host memory and
 *   records an event.
 * - GP_CPU_JOIN waits for that event and runs a CPU program (gemma_run of
 *   the CPU library) that computes the experts.
 * - GP_TO_DEV copies the output of the experts back to the GPU.
 *
 * The runner launches the kernels after a GP_TO_HOST before it runs the
 * GP_CPU_JOIN. Thus the GPU computes the dense feed-forward part while the
 * CPU computes the experts. The kernels between two such records are one
 * segment, and each segment has its own CUDA graph.
 */
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

/* The host clock, in s. */
static inline double gg_clock(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* GP_NARG, GP_MAGIC, gp_rec, and the codes GP_*: the table of
 * reclank/ir/opcodes.py. */
#include "opcodes.h"

/* The units of the build (build.py: each .cu of kernels/ and runtime/rt.cu its own translation unit,
 * no relocatable device code) each have their own copy of a __device__ variable. The variables the
 * host sets (RC_SYM after their definition in an interface) register the host shadow of each copy at
 * the load, and RC_TO_SYMBOL writes every copy of the name (rc_sym_set, runtime/head.cu). */
int rc_sym_add(const char *name, const void *sym);
cudaError_t rc_sym_set(const char *name, const void *src, size_t n, size_t off, int async, cudaStream_t s);
#define RC_SYM(name) \
    static const int rc_sym_reg_##name __attribute__((unused)) = rc_sym_add(#name, (const void *)&name)
#define RC_TO_SYMBOL(name, src, n) rc_sym_set(#name, (src), (n), 0, 0, 0)
#define RC_TO_SYMBOL_ASYNC(name, src, n, s) rc_sym_set(#name, (src), (n), 0, 1, (s))

#include "port.cuh"

/* The operands of a record on the host (the runner, the launches; the encoders' entry points): a
 * literal (hlit, hlitf), a ceiling (cdiv), an operand through the environment (hi). */
/* A value that sets the size of a launch. It must be a literal, because the
 * graph keeps the size of each launch. */
static inline int64_t hlit(const gp_rec *r, int k, int *bad)
{
    if (r->tag[k] == GP_T_SLOT) {
        *bad = 1;
    }
    return r->v[k];
}

static inline int64_t cdiv(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

/* The float32 of a literal operand. */
static inline float hlitf(const gp_rec *r, int k, int *bad)
{
    uint32_t u = (uint32_t)hlit(r, k, bad);
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline int64_t hi(const gp_rec *r, const int64_t *e, int k)
{
    return r->tag[k] == GP_T_SLOT ? e[r->v[k]] : r->v[k];
}

/* The stream of the programs: the calling thread's (gg_tstream: lane B of
 * docs/LANES_PLAN.md, rc_gpu_lane), else the model's. */
extern cudaStream_t gg_main_stream;
/* The device of this copy of the library (rc_gpu_init): the threads it starts
 * select it first, as CUDA gives a new thread device 0 (the 3060 and the 1070
 * of a box both visible, the steps on the 3060: a copy worker on the 1070). */
extern int gg_device;
/* The context's epoch (docs/GPU_SWAP_PLAN.md 3.6): rc_gpu_shutdown releases the context
 * (cudaDeviceReset) and adds 1. What a context holds (the streams, the events, the kernels'
 * attributes, the C side's buffers) is made again, lazily, where the epoch it was made in is not
 * this one; nothing of an old epoch is freed (the reset freed it). */
extern int gg_epoch;
/* lane B's stream (rc_gpu_lane, runtime/host_cpu.cu), and the epoch it was made in */
extern cudaStream_t gg_lane_stream;
extern int gg_lane_ep;
extern __thread cudaStream_t gg_tstream;
extern __thread int gg_tstream_ep;
extern char gg_error[256];

/* The stream of the calling thread's programs: lane B's (made again in a new epoch) or the
 * model's (made again after rc_gpu_shutdown). */
static inline cudaStream_t gg_stream_now(void)
{
    if (gg_tstream != NULL) {
        if (gg_tstream_ep != gg_epoch) {
            if (gg_lane_ep != gg_epoch) {
                cudaStreamCreateWithFlags(&gg_lane_stream, cudaStreamNonBlocking);
                gg_lane_ep = gg_epoch;
            }
            gg_tstream = gg_lane_stream;
            gg_tstream_ep = gg_epoch;
        }
        return gg_tstream;
    }
    if (gg_main_stream == NULL) {
        cudaSetDevice(gg_device);
        cudaStreamCreateWithFlags(&gg_main_stream, cudaStreamNonBlocking);
    }
    return gg_main_stream;
}
#define gg_stream gg_stream_now()

#define CK(x)                                                                   \
    do {                                                                        \
        cudaError_t err_ = (x);                                                 \
        if (err_ != cudaSuccess) {                                              \
            snprintf(gg_error, sizeof(gg_error), "%s: %s", #x,                  \
                     cudaGetErrorString(err_));                                 \
            return -1;                                                          \
        }                                                                       \
    } while (0)

/* Where a run is (rc_gpu_where): the program, and the record (and its
 * operation) that the host queued last, in the segment [s0, s1) of its
 * launches. The kernels run after the host queues them, so a kernel that
 * fails shows its error at a later record: the record at fault is at or
 * before this one (since the last wait). RECLANK_GPU_SYNC_CHECK=1: no
 * graphs, and a wait after each record, so that an error names the record
 * that made it (slow: for a replay of a crash). */
extern const void *gg_where_prog;
extern int gg_where_pc, gg_where_op, gg_where_s0, gg_where_s1;
extern int gg_sync_chk;

static inline int gg_sync_check(void)
{
    if (gg_sync_chk < 0) {
        const char *v = getenv("RECLANK_GPU_SYNC_CHECK");
        gg_sync_chk = v != NULL && *v != 0 && strcmp(v, "0") != 0;
    }
    return gg_sync_chk;
}

static inline void gg_at(const void *prog, int pc, int op, int s0, int s1)
{
    gg_where_prog = prog;
    gg_where_pc = pc;
    gg_where_op = op;
    gg_where_s0 = s0;
    gg_where_s1 = s1;
}

/* RECLANK_GPU_SYNC_CHECK: wait for the record pc; its error names it. */
#define GG_SYNC_AT(pc, op)                                                      \
    do {                                                                        \
        if (gg_sync_check()) {                                                  \
            cudaError_t err_ = cudaStreamSynchronize(gg_stream);                \
            if (err_ == cudaSuccess) {                                          \
                err_ = cudaGetLastError();                                      \
            }                                                                   \
            if (err_ != cudaSuccess) {                                          \
                snprintf(gg_error, sizeof(gg_error),                            \
                         "record %d (operation %d), RECLANK_GPU_SYNC_CHECK: %s", \
                         (pc), (op), cudaGetErrorString(err_));                 \
                return -1;                                                      \
            }                                                                   \
        }                                                                       \
    } while (0)

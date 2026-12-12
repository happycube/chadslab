extern "C" {

const char *rc_gpu_last_error(void)
{
    return gg_error;
}

/* rc_gpu_where: the program (its handle), the record queued last and its
 * operation, the segment [s0, s1) of it (out: 4 ints), and whether the
 * runs wait after each record (RECLANK_GPU_SYNC_CHECK). */
const void *rc_gpu_where(int *out)
{
    out[0] = gg_where_pc;
    out[1] = gg_where_op;
    out[2] = gg_where_s0;
    out[3] = gg_where_s1;
    out[4] = gg_sync_check();
    return gg_where_prog;
}

/* The programs loaded and not unloaded yet (rc_gpu_shutdown: none). */
static int gg_nprog;
/* The values of the device's symbols that the host set (a new context has their first values):
 * g_reuse (rc_gpu_set_reuse); gg_kv_e4m3_d is kernels/small.cu's (gg_kv_e4m3_v). */
static int gg_reuse_v;
static int gg_ctx_ep = 1;          /* the epoch gg_context_up last saw */

/* In a context made after rc_gpu_shutdown (any CUDA call makes one): its device, the capabilities'
 * symbol, the host's symbols again, the registrations of host memory again. The entry points that
 * build on the GPU call it (rc_gpu_load, rc_gpu_host_alloc); rc_gpu_context_up from the host. */
static int gg_context_up(void)
{
    if (gg_ctx_ep == gg_epoch) {
        return 0;
    }
    CK(cudaSetDevice(gg_device));
    gg_caps_init(gg_device);
    if (gg_reuse_v) {
        CK(RC_TO_SYMBOL(g_reuse, &gg_reuse_v, sizeof(int)));
    }
    if (gg_kv_e4m3_v) {
        CK(RC_TO_SYMBOL(gg_kv_e4m3_d, &gg_kv_e4m3_v, sizeof(int)));
    }
    if (gg_reg_again() != 0) {
        return -1;
    }
    gg_ctx_ep = gg_epoch;
    return 0;
}

int rc_gpu_context_up(void)
{
    return gg_context_up();
}

int rc_gpu_init(int device)
{
    CK(cudaSetDevice(device));
    gg_device = device;
    gg_caps_init(device);
    if (!gg_caps.tc) {
        gg_tc = 0;     /* the float32 products of a group: no tensor cores */
    }
    if (gg_main_stream == NULL) {
        CK(cudaStreamCreateWithFlags(&gg_main_stream, cudaStreamNonBlocking));
    }
    return 0;
}

/* The capabilities (rc_caps, runtime/caps.cu) as ints in their order: n of
 * them to out. Return the count of fields. */
int rc_gpu_caps_get(int *out, int n)
{
    const int *c = (const int *)&gg_caps;
    int all = (int)(sizeof(gg_caps) / sizeof(int));
    for (int i = 0; i < n && i < all; ++i) {
        out[i] = c[i];
    }
    return all;
}

void rc_gpu_set_cpu_runner(void *fn)
{
    gg_cpu_run = (gg_cpu_runner)fn;
}

/* (the CPU library's work after a GP_CPU_TASK's flag out: what a task left for after it, off the GPU's wait) */
void rc_gpu_set_cpu_after(void *fn)
{
    gg_cpu_after = (gg_cpu_after_fn)fn;
}

void rc_gpu_set_gemv_max(int t)
{
    gg_gemv_max = t < MT_MAX ? t : MT_MAX;
}

void rc_gpu_set_tc(int on)
{
    gg_tc = on;    /* 0: float32, 1: k_gemm_tc2, 2: k_gemm_tc (for a test), 8: k_gemm_q8 */
}

/* The int4 matrix (Q4_0 rows of cols values) at the device address p, n bytes, in Q4S in place (k_q4s_pack;
 * int4_blk), and known as such to the launches (q4s_is): the dense matrices of a GPU without dp4a
 * (reclank/backends/cuda/runtime.py, Mirror). Whole rows of an even count of blocks at a multiple of 4. */
int rc_gpu_q4s_pack(void *p, size_t n, int cols)
{
    const size_t rb = (size_t)(cols / 32) * 18;
    if (cols % 64 != 0 || n % rb != 0 || ((uintptr_t)p & 3) != 0 || q4s_n >= Q4S_MAX) {
        snprintf(gg_error, sizeof(gg_error), "q4s_pack: %zu bytes of rows of %d at %p", n, cols, p);
        return -1;
    }
    const uintptr_t lo = (uintptr_t)p, hi = lo + n;
    int k = 0;
    while (k < q4s_n && q4s_lo[k] < lo) {
        ++k;
    }
    if ((k > 0 && q4s_hi[k - 1] > lo) || (k < q4s_n && q4s_lo[k] < hi)) {
        snprintf(gg_error, sizeof(gg_error), "q4s_pack: %p overlaps a matrix in Q4S", p);
        return -1;
    }
    CK(q4s_pack_launch((uint8_t *)p, n, cols, gg_stream));
    CK(cudaStreamSynchronize(gg_stream));
    for (int j = q4s_n; j > k; --j) {
        q4s_lo[j] = q4s_lo[j - 1];
        q4s_hi[j] = q4s_hi[j - 1];
    }
    q4s_lo[k] = lo;
    q4s_hi[k] = hi;
    ++q4s_n;
    return 0;
}

/* n bytes of int4 rows of cols values at the device address p into Q4S in place, with no entry in the list
 * of q4s_is (the hot experts of a GPU without dp4a: their records say so, operand 16 of GP_HOT_MOE and the
 * tables of GP_MOE_GPU). After the work queued before it. */
int rc_gpu_q4s_rows(void *p, size_t n, int cols)
{
    const size_t rb = (size_t)(cols / 32) * 18;
    if (cols % 64 != 0 || n % rb != 0 || ((uintptr_t)p & 3) != 0) {
        snprintf(gg_error, sizeof(gg_error), "q4s_rows: %zu bytes of rows of %d at %p", n, cols, p);
        return -1;
    }
    CK(q4s_pack_launch((uint8_t *)p, n, cols, gg_stream));
    return 0;
}

/* The range of rc_gpu_q4s_pack at p forgotten (its buffer freed) */
void rc_gpu_q4s_drop(void *p)
{
    for (int k = 0; k < q4s_n; ++k) {
        if (q4s_lo[k] == (uintptr_t)p) {
            for (int j = k; j + 1 < q4s_n; ++j) {
                q4s_lo[j] = q4s_lo[j + 1];
                q4s_hi[j] = q4s_hi[j + 1];
            }
            --q4s_n;
            return;
        }
    }
}

int rc_gpu_mem_info(size_t *free_b, size_t *total_b)
{
    CK(cudaMemGetInfo(free_b, total_b));
    return 0;
}

/* Clear the last error of the CUDA runtime in this thread. A failed call
 * that the caller handles (a cudaMalloc when the memory runs out) leaves its
 * error there, and the next run would report it (cudaGetLastError at the
 * end of gg_exec). Return the error it cleared. */
int rc_gpu_clear_error(void)
{
    return (int)cudaGetLastError();
}

/* The blocks of rc_gpu_malloc not freed yet (rc_gpu_shutdown: none, or a block of the old context
 * would be freed in the new one, where its address may be another's). */
static int64_t gg_nmalloc;

void *rc_gpu_malloc(size_t n)
{
    void *p = NULL;
    if (cudaMalloc(&p, n) != cudaSuccess) {
        snprintf(gg_error, sizeof(gg_error), "cudaMalloc of %zu bytes failed", n);
        return NULL;
    }
    __atomic_add_fetch(&gg_nmalloc, 1, __ATOMIC_RELAXED);
    return p;
}

int rc_gpu_free(void *p)
{
    CK(cudaFree(p));
    if (p != NULL) {
        __atomic_sub_fetch(&gg_nmalloc, 1, __ATOMIC_RELAXED);
    }
    return 0;
}

/* Pinned host memory, for the copies of the handoff to the CPU: an anonymous map registered with
 * CUDA (mapped, portable), which outlives a context (rc_gpu_shutdown: registered again in the next,
 * gg_reg_again). A device that cannot read registered memory at its host address (no
 * cudaDevAttrCanUseHostPointerForRegisteredMem: the kernels take these addresses as they are) gets
 * cudaMallocHost's memory, and its context can then not be released (gg_nmallochost). */
static int64_t gg_nmallochost;

void *rc_gpu_host_alloc(size_t n)
{
    int same = 0;
    cudaDeviceGetAttribute(&same, cudaDevAttrCanUseHostPointerForRegisteredMem, gg_device);
    if (!same) {
        void *p = NULL;
        if (cudaMallocHost(&p, n) != cudaSuccess) {
            snprintf(gg_error, sizeof(gg_error), "cudaMallocHost of %zu bytes failed", n);
            return NULL;
        }
        memset(p, 0, n);
        __atomic_add_fetch(&gg_nmallochost, 1, __ATOMIC_RELAXED);
        return p;
    }
    if (gg_context_up() != 0) {
        return NULL;
    }
    const size_t pg = 4096, len = (n + pg - 1) / pg * pg;
    void *p = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
        snprintf(gg_error, sizeof(gg_error), "mmap of %zu bytes failed", len);
        return NULL;
    }
    const unsigned fl = cudaHostRegisterMapped | cudaHostRegisterPortable;
    cudaError_t err = cudaHostRegister(p, len, fl);
    if (err != cudaSuccess) {
        munmap(p, len);
        snprintf(gg_error, sizeof(gg_error), "cudaHostRegister of %zu bytes: %s", len, cudaGetErrorString(err));
        cudaGetLastError();
        return NULL;
    }
    gg_reg_add(p, len, fl, 1);
    return p;
}

int rc_gpu_host_free(void *p)
{
    size_t len = 0;
    gg_reg_del(p, &len);
    if (len == 0) {
        CK(cudaFreeHost(p));        /* (cudaMallocHost's: a device without host pointers) */
        __atomic_sub_fetch(&gg_nmallochost, 1, __ATOMIC_RELAXED);
        return 0;
    }
    cudaHostUnregister(p);
    cudaGetLastError();
    munmap(p, len);
    return 0;
}

/* Copies on the stream of the programs. A copy to the host waits for the
 * stream. */
int rc_gpu_h2d(void *d, const void *h, size_t n)
{
    CK(cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice, gg_stream));
    return 0;
}

/* Row i of the rows after the n addresses at buf (padded to 16 bytes; nbytes
 * each) to address i: by 16 bytes when both are aligned to it, else by 4, else
 * by bytes. */
__global__ void k_scatter_rows(const char *buf, int n, size_t nbytes)
{
    char *dst = ((char *const *)buf)[blockIdx.x];
    size_t head = ((size_t)n * sizeof(char *) + 15) & ~(size_t)15;
    const char *src = buf + head + (size_t)blockIdx.x * nbytes;
    uintptr_t al = (uintptr_t)dst | (uintptr_t)src | (uintptr_t)nbytes;
    if (al % 16 == 0) {
        for (size_t o = 16 * threadIdx.x; o < nbytes; o += 16 * blockDim.x) {
            *(int4 *)(dst + o) = *(const int4 *)(src + o);
        }
    } else if (al % 4 == 0) {
        for (size_t o = 4 * threadIdx.x; o < nbytes; o += 4 * blockDim.x) {
            *(int *)(dst + o) = *(const int *)(src + o);
        }
    } else {
        for (size_t o = threadIdx.x; o < nbytes; o += blockDim.x) {
            dst[o] = src[o];
        }
    }
}

/* n copies of nbytes each, srcs[i] (host) to dsts[i] (device), on the stream
 * of the programs, done when it returns (as a copy from pageable memory: the
 * stream's work before it done too; HotCache then starts the copies into the
 * slots that went cold). The addresses and the rows go to a pinned buffer,
 * in one copy to the GPU, and k_scatter_rows puts each in its place: one call
 * and one wait for the slot tables HotCache changes at once (a copy each from
 * pageable memory, about 43 a round of MTP decode, took 0.36 ms). */
int rc_gpu_h2d_rows(int n, void *const *dsts, const void *const *srcs, size_t nbytes)
{
    static char *stage = NULL, *dstage = NULL;
    static size_t cap = 0;
    static int ep = 0;
    if (ep != gg_epoch) {
        stage = dstage = NULL;      /* (a new context: the old stages went with the old one) */
        cap = 0;
        ep = gg_epoch;
    }
    if (n <= 0) {
        return 0;
    }
    size_t head = ((size_t)n * sizeof(char *) + 15) & ~(size_t)15, need = head + (size_t)n * nbytes;
    if (need > cap) {
        if (stage != NULL) {
            CK(cudaFreeHost(stage));
            CK(cudaFree(dstage));
        }
        cap = need > 2 * cap ? need : 2 * cap;
        if (cudaMallocHost((void **)&stage, cap) != cudaSuccess ||
            cudaMalloc((void **)&dstage, cap) != cudaSuccess) {
            stage = dstage = NULL;
            cap = 0;
            snprintf(gg_error, sizeof(gg_error), "h2d_rows: no memory for %zu bytes", need);
            return -1;
        }
    }
    memcpy(stage, dsts, (size_t)n * sizeof(char *));
    for (int i = 0; i < n; ++i) {
        memcpy(stage + head + (size_t)i * nbytes, srcs[i], nbytes);
    }
    CK(cudaMemcpyAsync(dstage, stage, need, cudaMemcpyHostToDevice, gg_stream));
    k_scatter_rows<<<n, 128, 0, gg_stream>>>(dstage, n, nbytes);
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(gg_stream));
    return 0;
}

int rc_gpu_d2h(void *h, const void *d, size_t n)
{
    CK(cudaMemcpyAsync(h, d, n, cudaMemcpyDeviceToHost, gg_stream));
    CK(cudaStreamSynchronize(gg_stream));
    return 0;
}

/* A copy on the GPU. The areas can overlap. */
/* n zero bytes at d, on the stream of the programs (a fresh cache:
 * _DevCache.attach). */
int rc_gpu_zero(void *d, size_t n)
{
    CK(cudaMemsetAsync(d, 0, n, gg_stream));
    CK(cudaStreamSynchronize(gg_stream));
    return 0;
}

int rc_gpu_d2d(void *d, const void *src, size_t n)
{
    if ((const char *)d < (const char *)src + n && (const char *)src < (const char *)d + n) {
        void *tmp = NULL;
        CK(cudaMallocAsync(&tmp, n, gg_stream));
        CK(cudaMemcpyAsync(tmp, src, n, cudaMemcpyDeviceToDevice, gg_stream));
        CK(cudaMemcpyAsync(d, tmp, n, cudaMemcpyDeviceToDevice, gg_stream));
        CK(cudaFreeAsync(tmp, gg_stream));
        return 0;
    }
    CK(cudaMemcpyAsync(d, src, n, cudaMemcpyDeviceToDevice, gg_stream));
    return 0;
}

int rc_gpu_sync(void)
{
    CK(cudaStreamSynchronize(gg_stream));
    return 0;
}

/* The scratch of the programs (xh, w16, btp, btc, kqx, e3 of gg_prog) is
 * shared: the programs run one at a time on gg_stream, and no record reads
 * what a run before (of any program) left there. A program takes the newest
 * scratch of a kind when it is large enough, else a new one of its size,
 * which the programs after it take; each scratch is freed with the last
 * program that holds it (a group of a prompt of each size held its own: tens
 * of MB each). Each program keeps its own sizes (xh_n, kqx_n: the places in
 * it), so a larger scratch is the same to it. */
enum { GG_SH_XH, GG_SH_W16, GG_SH_BTP, GG_SH_BTC, GG_SH_KQX, GG_SH_E3, GG_SH_NV8, GG_SH_HL, GG_SH_SKP, GG_SH_KQX2, GG_SH_XH2, GG_SH_KINDS };
typedef struct gg_shared {
    void *p;
    size_t n;
    int refs, kind;
    struct gg_shared *next;
} gg_shared;
static gg_shared *gg_sh;        /* the newest first */

/* The bytes of the scratches of the programs by kind (GG_SH_*: xh w16 btp btc kqx e3 nv8 hl skp kqx2 xh2; their
 * owned and big classes summed in), into out (n of them); the count of kinds. A measure. */
extern "C" int rc_gpu_scratch_bytes(int64_t *out, int n)
{
    for (int k = 0; k < n; ++k) {
        out[k] = 0;
    }
    for (gg_shared *e = gg_sh; e != NULL; e = e->next) {
        const int k = e->kind & 0xff;
        if (k < n) {
            out[k] += (int64_t)e->n;
        }
    }
    return GG_SH_KINDS;
}

/* The rows of a window of the sort of a GP_KQ_GROUP_MOE of P pairs of MUL1
 * experts (e3_win): its act, act2 and de have these rows. */
extern "C" int64_t rc_gpu_e3_win(int64_t P)
{
    return e3_win(P);
}

/* rc_gpu_scratch_own(1): the programs loaded from now on get scratches of
 * their own, which no other program takes (lane B of docs/LANES_PLAN.md runs
 * at the same time as the model's programs: with lane B's step on the e3
 * scratch of the model's step, a hot MoE read the other lane's tables).
 * rc_gpu_scratch_own(2): scratches of a class of their own, shared by the
 * programs loaded so (the large programs of a prompt: a step loaded after
 * one kept its scratch, of GBs, when it was freed). */
static int gg_scratch_own;
#define GG_SH_OWN 0x100
#define GG_SH_BIG 0x200

extern "C" int rc_gpu_scratch_own(int on)
{
    gg_scratch_own = on;
    return 0;
}

/* A scratch of kind of at least n bytes (zeroed when new and zero is 1), or
 * NULL (no memory). */
static void *gg_scratch_get(int kind, size_t n, int zero)
{
    if (gg_scratch_own == 1) {
        kind |= GG_SH_OWN;      /* (no other program finds it) */
    } else if (gg_scratch_own == 2) {
        kind |= GG_SH_BIG;
    }
    for (gg_shared *e = gg_sh; e != NULL && gg_scratch_own != 1; e = e->next) {
        if (e->kind == kind) {
            if (e->n >= n) {
                ++e->refs;
                return e->p;
            }
            break;              /* (the newest of its kind is too small) */
        }
    }
    void *p = NULL;
    if (cudaMalloc(&p, n) != cudaSuccess || (zero && cudaMemset(p, 0, n) != cudaSuccess)) {
        cudaFree(p);
        return NULL;
    }
    gg_shared *e = (gg_shared *)calloc(1, sizeof(gg_shared));
    e->p = p;
    e->n = n;
    e->refs = 1;
    e->kind = kind;
    e->next = gg_sh;
    gg_sh = e;
    return p;
}

/* A program lets go of its scratch p (NULL: none). */
static void gg_scratch_put(void *p)
{
    if (p == NULL) {
        return;
    }
    for (gg_shared **at = &gg_sh; *at != NULL; at = &(*at)->next) {
        gg_shared *e = *at;
        if (e->p == p) {
            if (--e->refs == 0) {
                cudaFree(e->p);
                *at = e->next;
                free(e);
            }
            return;
        }
    }
}

/* The version of the opcode table this library was built from (GP_TABLE_VERSION): runtime.lib checks it
 * at the load (opcodes.check_lib). */
extern "C" int64_t rc_gpu_table_version(void)
{
    return (int64_t)GP_TABLE_VERSION;
}

/* rc_gpu_load; *made: the program as far as it got (freed by rc_gpu_load when this fails). */
static void *gg_load(const int64_t *prog, int use_graph, gg_prog **made)
{
    if (prog[0] != GP_MAGIC) {
        snprintf(gg_error, sizeof(gg_error), "not a program");
        return NULL;
    }
    gg_prog *g = (gg_prog *)calloc(1, sizeof(gg_prog));
    *made = g;
    g->n_env = (int)prog[1];
    g->n_code = (int)prog[2];
    /* Bit 0 of the flags: the CUDA graph. Bit 1: no tensor cores for this
     * program (the 26B keeps float32 products; see gpu.py). Bit 2: the int8
     * products of the int4 matrices (k_gemm_q8) all the same; with bit 4,
     * the int16 form of x (k_quant_x2: two int8 planes) for them and for
     * the KQ_Q4X experts of a prompt (k_moe_gemm_q4x). */
    g->use_graph = use_graph & 1;
    g->tcreq = (use_graph & 2) ? 0 : 1;
    g->tc = g->tcreq && gg_caps.tc;
    /* (without the tensor cores, i8 takes k_gemm_dp4a; the tensor-core
     * kernels of i8 test gg_tc and kt_on) */
    g->i8 = (use_graph & 4) ? ((use_graph & 16) ? 2 : 1) : 0;
    g->atc = (use_graph & 8) && gg_caps.tc ? 1 : 0;
    g->x1 = (use_graph & 32) && gg_caps.tc ? 1 : 0;
    g->sk = (use_graph & 64) && gg_caps.tc ? 1 : 0;
    size_t env_b = (size_t)(g->n_env > 0 ? g->n_env : 1) * sizeof(int64_t);
    size_t code_b = (size_t)g->n_code * sizeof(gp_rec);
    g->hcode = (gp_rec *)malloc(code_b);
    memcpy(g->hcode, prog + 4 + g->n_env, code_b);
    /* the parts of the attention of attn_launch (16.8 MB): only for a program with its records (a program
     * of DeepSeek or Nemotron has none: 1.4 GB over the ~110 programs of DeepSeek's server) */
    int parts = 0;
    for (int pc = 0; pc < g->n_code; ++pc) {
        int op = g->hcode[pc].op;
        parts |= op == GP_ATTN_F32 || op == GP_ATTN_F32H || op == GP_ATTN_QC || op == GP_ATTN_Q8 ||
                 op == GP_ATTN_V8 || op == GP_ATTN_TQ || op == GP_ATTN_QSA;
    }
    if (cudaMallocHost(&g->henv, env_b) != cudaSuccess ||
        cudaMalloc(&g->denv, env_b) != cudaSuccess ||
        cudaMalloc(&g->dcode, code_b) != cudaSuccess ||
        cudaMemcpy(g->dcode, g->hcode, code_b, cudaMemcpyHostToDevice) != cudaSuccess ||
        (parts && cudaMalloc(&g->part, GG_PART_FLOATS * sizeof(float)) != cudaSuccess)) {
        snprintf(gg_error, sizeof(gg_error), "rc_gpu_load: no memory");
        return NULL;
    }
    memcpy(g->henv, prog + 4, (size_t)g->n_env * sizeof(int64_t));
    /* The segments, and one event for each GP_TO_HOST. */
    g->seg = (gg_seg *)calloc((size_t)g->n_code + 1, sizeof(gg_seg));
    /* A long run of records becomes several graphs: the first has
     * GG_SEG_FIRST records, the next ones GG_SEG_MAX. The GPU starts a graph
     * only when cudaGraphLaunch returns, about 1.5 us for each kernel. With a
     * small first graph, the GPU starts early, and the launches of the next
     * graphs run while it works. A GP_DS_STAGE_PULL's branch joins in its
     * segment: no new one while a pull is open (open_pulls: a bit for each
     * event with a pull and no GP_DS_STAGE_JOIN yet). */
    int in_seg = 0, run = 0, open_pulls = 0;
    /* The chains (graphs.cu): each run of layers that can run on the graphs of their kinds, a segment. */
    int *crun = NULL;
    if (g->use_graph && gg_tail_on()) {
        crun = (int *)calloc(4 * ((size_t)g->n_code + 1), sizeof(int));
        if (gg_find_links(g, crun, crun + g->n_code + 1, crun + 2 * (g->n_code + 1), crun + 3 * (g->n_code + 1)) == 0) {
            free(crun);
            crun = NULL;
        } else if (gg_chain_alloc(g) != 0) {
            free(crun);
            snprintf(gg_error, sizeof(gg_error), "rc_gpu_load: no memory for the chains");
            return NULL;
        }
    }
    for (int pc = 0; pc < g->n_code; ++pc) {
        const gp_rec *r = g->hcode + pc;
        if (crun != NULL && crun[pc] && open_pulls == 0) {
            gg_seg *sg = g->seg + g->n_seg++;
            sg->start = pc;
            sg->end = crun[g->n_code + 1 + pc];
            sg->chain = crun[pc];
            sg->link0 = crun[2 * (g->n_code + 1) + pc];
            sg->link1 = crun[3 * (g->n_code + 1) + pc];
            in_seg = 0;
            run = 1;
            pc = sg->end - 1;
            continue;
        }
        if (r->op == GP_DS_STAGE_PULL && gg_side_init() != 0) {
            free(crun);
            return NULL;
        }
        if (is_boundary(r->op) && open_pulls > 0) {
            snprintf(gg_error, sizeof(gg_error), "rc_gpu_load: a boundary record before a GP_DS_STAGE_JOIN");
            free(crun);
            return NULL;
        }
        if (is_boundary(r->op)) {
            in_seg = 0;
            run = 0;
            if (r->op == GP_TO_HOST && r->v[9] + 1 > g->n_ev) {
                g->n_ev = (int)r->v[9] + 1;
            }
            continue;
        }
        if (in_seg && open_pulls == 0 && pc - g->seg[g->n_seg - 1].start >= (run == 1 ? GG_SEG_FIRST : GG_SEG_MAX)) {
            in_seg = 0;
        }
        if (r->op == GP_DS_STAGE_PULL || r->op == GP_DS_STAGE_JOIN) {
            int bad = 0;
            const int64_t ev = hlit(r, r->op == GP_DS_STAGE_PULL ? 8 : 0, &bad);
            if (bad || ev < 0 || ev >= GG_SIDE_EV) {
                snprintf(gg_error, sizeof(gg_error), "rc_gpu_load: a GP_DS_STAGE event out of range");
                free(crun);
                return NULL;
            }
            open_pulls = r->op == GP_DS_STAGE_PULL ? open_pulls | 1 << ev : open_pulls & ~(1 << ev);
        }
        if (!in_seg) {
            g->seg[g->n_seg].start = pc;
            ++g->n_seg;
            ++run;
            in_seg = 1;
        }
        g->seg[g->n_seg - 1].end = pc + 1;
    }
    free(crun);
    /* The float16 scratch of the products of large groups. */
    size_t need = 0;
    for (int pc = 0; pc < g->n_code; ++pc) {
        const gp_rec *r = g->hcode + pc;
        size_t n = 0;
        if (r->op == GP_INT4_LINEAR_MT && r->v[6] > MT_MAX) {
            n = (size_t)r->v[6] * (size_t)r->v[5];
        } else if (r->op == GP_INT4_MULTI4_MT && r->v[2] > MT_MAX) {
            n = (size_t)r->v[2] * (size_t)r->v[1];
        } else if (r->op == GP_BF16_LINEAR && r->v[5] > MT_MAX) {
            n = (size_t)r->v[5] * (size_t)r->v[4];
        } else if (r->op == GP_ENC_LINEAR && r->v[2] && r->v[5] > MT_MAX) {
            /* the rows x cols of x (float16 W, wbf 2: its two float16 planes and the scales of its blocks of 32) */
            n = r->v[2] == 2 ? 2 * (size_t)r->v[5] * ((size_t)r->v[7] + ((size_t)r->v[7] + 31) / 32)
                             : (size_t)r->v[5] * (size_t)r->v[7];
        } else if (r->op == GP_ENC_GATHER_MM) {
            n = 2 * (size_t)r->v[9] * (size_t)r->v[8];  /* the two bfloat16 planes of the rows of x */
        } else if (r->op == GP_ENC_GNORM) {
            /* the parts (double) and the stats (float) of k_enc_gnorm_part / _stats */
            n = (size_t)r->v[6] * (size_t)((r->v[4] + 255) / 256) * 8 + (size_t)r->v[6] * 4;
        } else if (r->op == GP_ENC_ATTN_KV) {
            /* the parts of k_enc_attn_kv_part: n heads S (hd + 2) floats */
            n = 2 * (size_t)r->v[6] * (size_t)r->v[7] * (size_t)((r->v[9] + EKV_C - 1) / EKV_C) * ((size_t)r->v[8] + 2);
        } else if (r->op == GP_ENC_ATTN_X2) {
            n = 6 * (size_t)r->v[6] * (size_t)r->v[7] * (size_t)r->v[8];   /* q, k, v: two bfloat16 planes each */
        } else if (r->op == GP_ENC_ATTN && r->v[6] % 8 == 0) {
            n = 3 * (size_t)r->v[4] * (size_t)r->v[5] * (size_t)r->v[6];   /* q, k, v (k_enc_attn_tc) */
        } else if (r->op == GP_KQ_GROUP_MOE && (r->v[16] == KQ_BF16 || r->v[16] == KQ_BF12) && gg_caps.tc) {
            /* the two bfloat16 planes of h (or act2) for the shared expert */
            n = 2 * (size_t)r->v[3] * (size_t)(r->v[6] > r->v[7] ? r->v[6] : r->v[7]);
        } else if (r->op == GP_KQ_LINEAR && r->tag[8] != GP_T_SLOT && r->v[8] > MT_MAX &&
                   (r->v[5] == KQ_BF16 || r->v[5] == KQ_BF12 || r->v[5] == KQ_MXF8) && gg_caps.tc) {
            /* the two bfloat16 planes of x (k_gemm_bf16_tc; no tensor cores: the float forms, bf16_tc_on 0) */
            n = 2 * (size_t)r->v[8] * (size_t)r->v[7];
        } else if (r->op == GP_MOE_GPU) {
            size_t a = (size_t)r->v[3] * (size_t)r->v[8];
            size_t b = (size_t)r->v[3] * (size_t)r->v[4] * (size_t)r->v[10];
            n = a > b ? a : b;
        }
        need = n > need ? n : need;
    }
    /* the int16 form: 2 bytes for each value, then the scales */
    size_t xh_b = need * sizeof(__half) + (g->i8 == 2 ? need / 8 + 512 : 0);
    if (need > 0 && (g->xh = (__half *)gg_scratch_get(GG_SH_XH, xh_b, 0)) == NULL) {
        snprintf(gg_error, sizeof(gg_error), "rc_gpu_load: no memory for the float16 scratch");
        return NULL;
    }
    {
        /* (a branch's records, GP_F_SIDE: an xh of their own, as kqx2) */
        int side = 0;
        for (int pc = 0; pc < g->n_code; ++pc) {
            side |= (g->hcode[pc].flags & GP_F_SIDE) != 0;
        }
        if (need > 0 && side && (g->xh2 = (__half *)gg_scratch_get(GG_SH_XH2, xh_b, 0)) == NULL) {
            snprintf(gg_error, sizeof(gg_error), "rc_gpu_load: no memory for the float16 scratch of a branch");
            return NULL;
        }
    }
    g->xh_n = need;
    /* the parts of the split products (gg_gemm_bf16_sk) */
    size_t sneed = 0;
    for (int pc = 0; g->sk && bf16_tc_on() == 1 && pc < g->n_code; ++pc) {
        const gp_rec *r = g->hcode + pc;
        if (r->op == GP_KQ_LINEAR && r->tag[8] != GP_T_SLOT && r->v[8] > MT_MAX &&
            (r->v[5] == KQ_BF16 || (r->v[5] == KQ_BF12 && bf12_sk_ok((int)r->v[8], (int)r->v[7])))) {
            int S = bf16_sk_splits((int)r->v[8], (int)r->v[6], (int)r->v[7]);
            size_t n = S > 1 ? (size_t)S * (size_t)r->v[8] * (size_t)r->v[6] : 0;
            sneed = n > sneed ? n : sneed;
        }
    }
    if (sneed > 0 && (g->skp = (float *)gg_scratch_get(GG_SH_SKP, sneed * sizeof(float), 0)) == NULL) {
        snprintf(gg_error, sizeof(gg_error), "rc_gpu_load: no memory for the parts of the split products");
        return NULL;
    }
    g->skp_n = sneed;
    /* The bfloat16 rows of the KQ_BF12 matrices of large groups (gg_gemm_bf12),
     * in chunks of at most 16M values (32 MB). */
    size_t wneed = 0, mneed = 0;
    for (int pc = 0; pc < g->n_code; ++pc) {
        const gp_rec *r = g->hcode + pc;
        size_t n = 0;
        if (r->op == GP_KQ_LINEAR && r->tag[8] != GP_T_SLOT && r->v[8] > MT_MAX && r->v[5] == KQ_BF12) {
            /* (fused: only an X1 program's products of BF12_CHUNK_T tokens or more decode in chunks) */
            n = !bf12_fused_on() || (g->x1 && r->v[8] >= BF12_CHUNK_T) ? (size_t)r->v[6] * (size_t)r->v[7] : 0;
        } else if (r->op == GP_KQ_GROUP_MOE && r->v[16] == KQ_BF12) {
            n = bf12_fused_on() ? 0 : (size_t)r->v[6] * (size_t)r->v[7];
        } else if (r->op == GP_KQ_LINEAR && r->tag[8] != GP_T_SLOT && r->v[8] > MT_MAX && r->v[5] == KQ_MXF8) {
            /* (the MXFP8 matrices of FP4-Local: their bfloat16 rows, mxf8_linear_launch) */
            size_t m = (size_t)r->v[6] * (size_t)r->v[7];
            mneed = m > mneed ? m : mneed;
        }
        wneed = n > wneed ? n : wneed;
    }
    wneed = mneed > wneed ? mneed : wneed;
    if (!gg_caps.tc) {
        wneed = 0;      /* (the bfloat16 rows are the tensor cores' only: bf16_tc_on 0; Super's prompt programs on
                         * the GTX 1070 took 32 MB of them) */
    }
    wneed = wneed < ((size_t)16 << 20) ? wneed : ((size_t)16 << 20);
    if (wneed > 0 && (g->w16 = (uint16_t *)gg_scratch_get(GG_SH_W16, wneed * 2, 0)) == NULL) {
        snprintf(gg_error, sizeof(gg_error), "rc_gpu_load: no memory for the bfloat16 rows of BF12");
        return NULL;
    }
    g->w16_n = wneed;
    /* The parts of k_kq_bf12_tc of class 1 (the tiles of its matrices). */
    size_t bneed = 0;
    for (int pc = 0; pc < g->n_code; ++pc) {
        const gp_rec *r = g->hcode + pc;
        size_t n = 0;
        if (r->op == GP_KQ_LINEAR && bt_shape((int)r->v[5], (int)r->v[6], (int)r->v[7]) &&
            bt_cls((int)r->v[6], (int)r->v[7]) == 1) {
            n = (size_t)(r->v[6] + 15) / 16;
        } else if (r->op == GP_KQ_MULTI) {
            for (int m = 0; m < r->v[3]; ++m) {
                if (bt_shape((int)r->v[5 + 4 * m], (int)r->v[6 + 4 * m], (int)r->v[1]) &&
                    bt_cls((int)r->v[6 + 4 * m], (int)r->v[1]) == 1) {
                    n += (size_t)(r->v[6 + 4 * m] + 15) / 16;
                }
            }
        }
        bneed = n > bneed ? n : bneed;
    }
    /* (btc: counters that the kernels leave at 0) */
    if (bneed > 0 && ((g->btp = (float *)gg_scratch_get(GG_SH_BTP, bneed * BT_KP * 128 * sizeof(float), 0)) == NULL ||
                      (g->btc = (int *)gg_scratch_get(GG_SH_BTC, bneed * sizeof(int), 1)) == NULL)) {
        snprintf(gg_error, sizeof(gg_error), "rc_gpu_load: no memory for the parts of k_kq_bf12_tc");
        return NULL;
    }
    /* The int8 scratch of the products of large groups on the tensor cores. */
    size_t kneed = 0;
    int q4x_moe = 0;
    for (int pc = 0; pc < g->n_code; ++pc) {
        const gp_rec *r = g->hcode + pc;
        size_t n = 0;
        q4x_moe |= r->op == GP_MOE_GPU && r->v[5] == 1;
        if (r->op == GP_KQ_LINEAR) {
            n = (size_t)r->v[8] * (size_t)r->v[7];
        } else if (r->op == GP_KQ_MULTI) {
            n = (size_t)r->v[2] * (size_t)r->v[1];
        } else if (r->op == GP_KQ_GROUP_MOE) {
            /* (the int8 act of a window of the pairs, qmoe_win, or of them all) */
            size_t t = (size_t)r->v[3], P = t * (size_t)r->v[4] + t;
            size_t W = (size_t)qmoe_win((int64_t)P, (int)r->v[11], (int)r->v[12], r->v[13] != 0);
            n = t * (size_t)r->v[6];
            n = W * (size_t)r->v[7] > n ? W * (size_t)r->v[7] : n;
        } else if (r->op == GP_KQ_HOT_MOE) {
            /* the int8 x of the t tokens, then the int8 act of the pairs */
            size_t t = (size_t)r->v[16], P = t * (size_t)r->v[11] + t;
            n = t * (size_t)r->v[13];
            size_t pn = P * (size_t)r->v[12];
            if (r->v[14] == KQ_NVX && t <= INK_NVX_TMAX) {
                /* keep x and act side-by-side in kqx for fused NVFP4 gu+actq */
                n = n + pn;
            } else {
                n = pn > n ? pn : n;
            }
        } else if (r->op == GP_MOE_GPU && (r->v[5] == 1 || (!gg_caps.tc && gg_caps.dp4a && moe_q40_mode() > 0))) {
            /* (KQ_Q4X experts, or int4 ones on dp4a: k_moe_gemm_q40_dp4a; with a window of the pairs,
             * operand 23, the int8 rows of h and then those of a window's act2) */
            size_t t = (size_t)r->v[3], P = t * (size_t)r->v[4];
            size_t win = r->tag[23] != GP_T_NONE && r->v[23] > 0 ? (size_t)r->v[23] : P;
            n = t * (size_t)r->v[8];
            if (win < P) {
                n += (win + GM < P ? win + GM : P) * (size_t)r->v[10];
            } else {
                n = P * (size_t)r->v[10] > n ? P * (size_t)r->v[10] : n;
            }
        }
        kneed = n > kneed ? n : kneed;
    }
    if (kneed > 0) {
        kneed = (kneed + 255) & ~(size_t)255;
        /* the int16 form: its lo plane after xs and xsum (kt_lo); without
         * the tensor cores the tiles of dp4a take it for RECLANK_MOE_X16 */
        /* the hot experts take the int16 form too (kq_row_x2) */
        int hot = 0;
        for (int pc = 0; pc < g->n_code; ++pc) {
            hot |= g->hcode[pc].op == GP_KQ_HOT_MOE;
        }
        /* (and the KQ_Q4X experts of GP_MOE_GPU: int16 unless the program asks for int8) */
        /* (and Inkling's prompt rows of KQ_NVX experts: their int16 form on the tensor cores, k_ink_qmoe_x2) */
        int grp = 0;
        for (int pc = 0; pc < g->n_code && (gg_moe_rot & 16); ++pc) {
            grp |= g->hcode[pc].op == GP_KQ_GROUP_MOE;
        }
        g->kqx_lo = g->i8 == 2 || !gg_caps.tc || hot || grp || (q4x_moe && g->i8 == 0 && q4x_x2_on());
        if ((g->kqx = (int8_t *)gg_scratch_get(GG_SH_KQX, kneed + kneed / 32 * 8 + (g->kqx_lo ? kneed : 0), 0)) ==
            NULL) {
            snprintf(gg_error, sizeof(gg_error), "rc_gpu_load: no memory for the int8 scratch");
            return NULL;
        }
        /* the records of a branch (GP_F_SIDE) quantize their x into a scratch of their own: the stream's
         * records beside them use kqx at the same time */
        int side = 0;
        for (int pc = 0; pc < g->n_code; ++pc) {
            side |= (g->hcode[pc].flags & GP_F_SIDE) != 0;
        }
        if (side && (g->kqx2 = (int8_t *)gg_scratch_get(GG_SH_KQX2, kneed + kneed / 32 * 8 + (g->kqx_lo ? kneed : 0),
                                                        0)) == NULL) {
            snprintf(gg_error, sizeof(gg_error), "rc_gpu_load: no memory for the int8 scratch of a branch");
            return NULL;
        }
    }
    g->kqx_n = kneed;
    /* The scratch of the KQ_E3 products (kernels/quant/exl3.cu). */
    size_t eneed = 0;
    for (int pc = 0; pc < g->n_code; ++pc) {
        const gp_rec *r = g->hcode + pc;
        if (r->op == GP_KQ_LINEAR && kq_e3_k((int)r->v[5]) && r->tag[8] != GP_T_SLOT) {
            size_t n = e3_ws_bytes(r->v[8], (int)r->v[7], (int)r->v[6]);
            eneed = n > eneed ? n : eneed;
        }
        if (r->op == GP_KQ_GROUP_MOE && kq_e3_k((int)r->v[11]) && r->tag[3] != GP_T_SLOT) {
            /* MUL1 experts of a group: P = t k + t rows of the sort, a window of them (e3_win; int16 x:
             * e3_x16_on) */
            size_t n = e3h_ws_bytes(e3_win(r->v[3] * r->v[4] + r->v[3]), (int)r->v[6], (int)r->v[7], e3_x16_on());
            eneed = n > eneed ? n : eneed;
        }
        if (r->op == GP_KQ_HOT_MOE && kq_e3_k((int)r->v[14]) && r->tag[16] != GP_T_SLOT) {
            /* MUL1 experts: P = t k + t pairs */
            size_t n = e3h_ws_bytes(r->v[16] * r->v[11] + r->v[16], (int)r->v[13], (int)r->v[12]);
            eneed = n > eneed ? n : eneed;
        }
    }
    if (eneed > 0 && (g->e3 = (uint8_t *)gg_scratch_get(GG_SH_E3, eneed, 0)) == NULL) {
        snprintf(gg_error, sizeof(gg_error), "rc_gpu_load: no memory for the scratch of the EXL3 products");
        return NULL;
    }
    g->e3_n = eneed;
    /* The column shares of k_nm_t8 / k_nm_t8v (rows of at most 8 tokens): ks x t x rows floats. */
    size_t nneed = 0;
    for (int pc = 0; pc < g->n_code; ++pc) {
        const gp_rec *r = g->hcode + pc;
        if (r->op == GP_NM_GEMM8 && r->tag[6] == GP_T_INT && r->v[6] <= 8) {
            int spb = 0, ks = r->tag[5] == GP_T_INT ? nm_t8_ks(r->v[4], r->v[5], &spb) : 4;
            size_t n = (size_t)(ks > 4 ? ks : 4) * r->v[6] * r->v[4] * sizeof(float);
            nneed = n > nneed ? n : nneed;
        }
    }
    if (nneed > 0 && (g->nv8 = (float *)gg_scratch_get(GG_SH_NV8, nneed, 0)) == NULL) {
        snprintf(gg_error, sizeof(gg_error), "rc_gpu_load: no memory for the scratch of the NVFP4 shares");
        return NULL;
    }
    g->nv8_n = nneed / sizeof(float);
    /* The lists of the DeepSeek hot experts (ds_hot_tc6): the pairs of each held expert. */
    size_t hneed = 0;
    for (int pc = 0; pc < g->n_code; ++pc) {
        const gp_rec *r = g->hcode + pc;
        if (r->op == GP_DS_HOT_MOE && r->tag[8] == GP_T_INT && r->tag[9] == GP_T_INT && r->tag[21] == GP_T_INT) {
            size_t n = ds_hot_hl_ints((size_t)(r->v[8] * r->v[9]), (size_t)r->v[21]);
            hneed = n > hneed ? n : hneed;
        }
    }
    if (hneed > 0 && (g->hl = (int *)gg_scratch_get(GG_SH_HL, hneed * sizeof(int), 0)) == NULL) {
        snprintf(gg_error, sizeof(gg_error), "rc_gpu_load: no memory for the lists of the hot experts");
        return NULL;
    }
    g->hl_n = hneed;
    g->ev = (cudaEvent_t *)calloc((size_t)g->n_ev + 1, sizeof(cudaEvent_t));
    for (int k = 0; k < g->n_ev; ++k) {
        if (cudaEventCreateWithFlags(&g->ev[k], cudaEventDisableTiming) != cudaSuccess) {
            snprintf(gg_error, sizeof(gg_error), "rc_gpu_load: no event");
            return NULL;
        }
    }
    return g;
}

int rc_gpu_unload(void *handle);

/* Load a program whose addresses are device addresses. Return a handle, or
 * NULL. use_graph 0 launches the kernels one at a time in each run. A load
 * that fails frees what it made (its buffers, its graphs, its references to
 * the shared scratch): a GPU short of memory makes room and loads again. */
void *rc_gpu_load(const int64_t *prog, int use_graph)
{
    if (gg_context_up() != 0) {
        return NULL;
    }
    gg_prog *made = NULL;
    void *h = gg_load(prog, use_graph, &made);
    if (h == NULL && made != NULL) {
        rc_gpu_unload(made);
    }
    if (h != NULL) {
        ((gg_prog *)h)->live = 1;
        ++gg_nprog;
    }
    return h;
}

/* Run a program. env holds the values of the slots after the bind; the run
 * computes the scalar slots itself. The run does not wait for the GPU. */
/* The tables of the caches with keys only (ko_tab, kernels/operands.cu):
 * hi (nhi rows) and lo (256 rows) of rd (cos, sin) pairs, device addresses;
 * hi null turns them off. */
int rc_gpu_ko_table(const void *hi, const void *lo, int rd, int half, int nhi)
{
    ko_tab t = {(const float2 *)hi, (const float2 *)lo, rd, half, nhi};
    CK(cudaStreamSynchronize(gg_stream));
    CK(RC_TO_SYMBOL(g_ko, &t, sizeof(t)));
    return 0;
}

/* The test of the reuse of experts in an MTP group (k_router_top_mt). */
int rc_gpu_set_reuse(int on)
{
    /* In the order of the stream, so the steps before keep their setting. */
    gg_reuse_v = on;
    CK(RC_TO_SYMBOL_ASYNC(g_reuse, &gg_reuse_v, sizeof(int), gg_stream));
    CK(cudaStreamSynchronize(gg_stream));
    return 0;
}

/* Record the graphs of a program now and upload them to the device (the
 * first run does it otherwise). A graph does not depend on the values of
 * the environment (one graph serves every position), so the program can do
 * it when it is made: its memory is then taken before a caller gives the
 * rest of the memory to other buffers. */
int rc_gpu_prepare(void *handle)
{
    gg_prog *g = (gg_prog *)handle;
    if (!g->use_graph || gg_sync_check()) {
        return 0;
    }
    for (int s = 0; s < g->n_seg; ++s) {
        if (g->seg[s].exec == NULL && gg_capture(g, g->seg + s) != 0) {
            return -1;
        }
        CK(cudaGraphUpload(g->seg[s].exec, gg_stream));
    }
    CK(cudaStreamSynchronize(gg_stream));
    return 0;
}

/* henv may be written: the copy of the run before has read it (gg_prog env_ev) */
static int gg_env_free(gg_prog *g)
{
    if (g->env_ev != NULL) {
        CK(cudaEventSynchronize(g->env_ev));
    }
    return 0;
}

/* the copy of henv to denv on the stream, and the event after it */
static int gg_env_copy(gg_prog *g)
{
    CK(cudaMemcpyAsync(g->denv, g->henv, (size_t)g->n_env * sizeof(int64_t), cudaMemcpyHostToDevice, gg_stream));
    if (g->env_ev == NULL) {
        CK(cudaEventCreateWithFlags(&g->env_ev, cudaEventDisableTiming));
    }
    CK(cudaEventRecord(g->env_ev, gg_stream));
    return 0;
}

int rc_gpu_run(void *handle, const int64_t *env)
{
    gg_prog *g = (gg_prog *)handle;
    if (gg_env_free(g) != 0) {
        return -1;
    }
    memcpy(g->henv, env, (size_t)g->n_env * sizeof(int64_t));
    gg_scalars(g);
    if (gg_env_copy(g) != 0) {
        return -1;
    }
    return gg_exec(g);
}

/* Run a program without the graph and measure each record. The array ms
 * gets the time of each record on the GPU, in milliseconds. A boundary
 * record gets the time of its copies and of its CPU program. This is for a
 * profile: the events add time between the kernels. */
int rc_gpu_profile(void *handle, const int64_t *env, float *ms)
{
    gg_prog *g = (gg_prog *)handle;
    if (gg_env_free(g) != 0) {
        return -1;
    }
    memcpy(g->henv, env, (size_t)g->n_env * sizeof(int64_t));
    gg_scalars(g);
    if (gg_env_copy(g) != 0) {
        return -1;
    }
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    int rc = 0;
    for (int pc = 0; pc < g->n_code && rc == 0; ++pc) {
        const gp_rec *r = g->hcode + pc;
        CK(cudaEventRecord(a, gg_stream));
        if (is_boundary(r->op)) {
            rc = gg_boundary(g, r);
        } else if (r->op == GP_CPU_TASK) {
            rc = gg_cpu_task(r, g->henv);
        } else {
            rc = gg_launch(g, r, g->dcode + pc, g->denv);
        }
        CK(cudaEventRecord(b, gg_stream));
        cudaError_t err = cudaEventSynchronize(b);
        if (err != cudaSuccess) {
            snprintf(gg_error, sizeof(gg_error), "record %d (operation %d): %s", pc, r->op,
                     cudaGetErrorString(err));
            return -1;
        }
        CK(cudaEventElapsedTime(&ms[pc], a, b));
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return rc;
}

/* The output head: out = the Q6_K matrix w times the nx rows of x, with the
 * soft cap cap (0 for none). nx is at most HEAD_MAX. out has nx rows of rows
 * values. The kernel reads the head one time for all the rows. All pointers
 * are device addresses. The call does not wait for the GPU. */
int rc_gpu_q6k_head(const void *w, const float *x, float *out, int rows, int cols, float cap,
                int nx)
{
    if (nx < 1 || nx > HEAD_MAX) {
        snprintf(gg_error, sizeof(gg_error), "rc_gpu_q6k_head: 1 to %d rows of x", HEAD_MAX);
        return -1;
    }
    dim3 grid((unsigned)cdiv(rows, ROWS_PER_BLOCK));
    /* rows of 8, 11, or 16 blocks: staged in shared memory (k_q6k_head_s; w is 16-byte
     * aligned, a cudaMalloc) */
    int nb = cols / 256;
    if (!gg_caps.dp4a && (nb == 8 || nb == 11 || nb == 16) && ((uintptr_t)w & 15) == 0 && ((uintptr_t)x & 15) == 0) {
        /* a GPU without dp4a (Maxwell): k_q6k_head_m (kernels/head/head.cu), one token warps that loop over the
         * rows with x in registers (k_q6k_head_m1, 4 blocks an SM: the 26B's head 8.2 -> 6.3 ms on the M4000) */
        const uint8_t *wb = (const uint8_t *)w;
        const unsigned g1 = (unsigned)min((int64_t)(gg_caps.sm_count > 0 ? gg_caps.sm_count : 16) * 4,
                                          cdiv(rows, ROWS_PER_BLOCK));
#define Q6K_M(NX, NB) k_q6k_head_m<NX, NB><<<grid, 32 * ROWS_PER_BLOCK, 0, gg_stream>>>(wb, x, out, rows, cols, cap, nx)
#define Q6K_M1(NB) k_q6k_head_m1<NB><<<g1, 32 * ROWS_PER_BLOCK, 0, gg_stream>>>(wb, x, out, rows, cap)
        /* (5 to 8 rows of x: a verify group of up to 7 drafts, unrolled as 2 to 4) */
#define Q6K_M8(NB) do { if (nx == 5) Q6K_M(5, NB); else if (nx == 6) Q6K_M(6, NB); else if (nx == 7) Q6K_M(7, NB); \
                        else Q6K_M(8, NB); } while (0)
        if (nb == 8) {
            if (nx == 1) Q6K_M1(8); else if (nx == 2) Q6K_M(2, 8); else if (nx == 3) Q6K_M(3, 8);
            else if (nx == 4) Q6K_M(4, 8); else if (nx <= 8) Q6K_M8(8); else Q6K_M(0, 8);
        } else if (nb == 11) {
            if (nx == 1) Q6K_M1(11); else if (nx == 2) Q6K_M(2, 11); else if (nx == 3) Q6K_M(3, 11);
            else if (nx == 4) Q6K_M(4, 11); else if (nx <= 8) Q6K_M8(11); else Q6K_M(0, 11);
        } else {
            if (nx == 1) Q6K_M1(16); else if (nx == 2) Q6K_M(2, 16); else if (nx == 3) Q6K_M(3, 16);
            else if (nx == 4) Q6K_M(4, 16); else if (nx <= 8) Q6K_M8(16); else Q6K_M(0, 16);
        }
#undef Q6K_M
#undef Q6K_M1
#undef Q6K_M8
        CK(cudaGetLastError());
        return 0;
    }
    if ((nb == 8 || nb == 11 || nb == 16 || nb == 21) && ((uintptr_t)w & 15) == 0) {
        /* 1 to 8 rows of x (a step, a verify group of MTP) with their own forms: the
         * form of any count kept 16 sums and took 14.1 ms for the 2 rows of a verify
         * group of Qwen3.6 on the GTX 1070, against 2.9 for one. (21 blocks: the 31B's
         * head, 5376 columns; k_q6k_head took it at 106 GB/s on the P6000, 10.9 ms a step) */
        const uint8_t *wb = (const uint8_t *)w;
#define Q6K_S(NX, NB) k_q6k_head_s<NX, NB><<<grid, 32 * ROWS_PER_BLOCK, 0, gg_stream>>>(wb, x, out, rows, cols, cap, nx)
        /* (5 to 8 rows of x, a verify group of up to 7 drafts: forms of their own too) */
#define Q6K_S8(NB) do { if (nx == 5) Q6K_S(5, NB); else if (nx == 6) Q6K_S(6, NB); else if (nx == 7) Q6K_S(7, NB); \
                        else Q6K_S(8, NB); } while (0)
        if (nb == 8) {
            if (nx == 1) Q6K_S(1, 8); else if (nx == 2) Q6K_S(2, 8); else if (nx == 3) Q6K_S(3, 8);
            else if (nx == 4) Q6K_S(4, 8); else if (nx <= 8) Q6K_S8(8); else Q6K_S(0, 8);
        } else if (nb == 11) {
            /* (the tied head of the Gemma 4 26B: cols 2816) */
            if (nx == 1) Q6K_S(1, 11); else if (nx == 2) Q6K_S(2, 11); else if (nx == 3) Q6K_S(3, 11);
            else if (nx == 4) Q6K_S(4, 11); else if (nx <= 8) Q6K_S8(11); else Q6K_S(0, 11);
        } else if (nb == 21) {
            /* (the tied head of the Gemma 4 31B: cols 5376) */
            if (nx == 1) Q6K_S(1, 21); else if (nx == 2) Q6K_S(2, 21); else if (nx == 3) Q6K_S(3, 21);
            else if (nx == 4) Q6K_S(4, 21); else if (nx <= 8) Q6K_S8(21); else Q6K_S(0, 21);
        } else {
            if (nx == 1) Q6K_S(1, 16); else if (nx == 2) Q6K_S(2, 16); else if (nx == 3) Q6K_S(3, 16);
            else if (nx == 4) Q6K_S(4, 16); else if (nx <= 8) Q6K_S8(16); else Q6K_S(0, 16);
        }
#undef Q6K_S
#undef Q6K_S8
        CK(cudaGetLastError());
        return 0;
    }
    if (nx == 1) {
        k_q6k_head<1><<<grid, 32 * ROWS_PER_BLOCK, 0, gg_stream>>>(
            (const uint8_t *)w, x, out, rows, cols, cap, nx);
    } else {
        k_q6k_head<0><<<grid, 32 * ROWS_PER_BLOCK, 0, gg_stream>>>(
            (const uint8_t *)w, x, out, rows, cols, cap, nx);
    }
    CK(cudaGetLastError());
    return 0;
}

/* The output head of a Q6_K matrix in Q6R rows (k_q6r_head: q6r_rows of reclank/models/qwen/gpu35.py), as
 * rc_gpu_q6k_head: nx rows of x (any count: at most 8 a launch), each row's sums in one order for every nx (a verify
 * group's rows get the bits of the steps). cols a multiple of 256, w and x 16-byte aligned. */
int rc_gpu_q6r_head(const void *w, const float *x, float *out, int rows, int cols, float cap, int nx)
{
    if (nx < 1 || cols % 256 != 0) {
        snprintf(gg_error, sizeof(gg_error), "rc_gpu_q6r_head: %d rows of x, %d columns", nx, cols);
        return -1;
    }
    const uint8_t *wb = (const uint8_t *)w;
    for (int c0 = 0; c0 < nx; c0 += 8) {
        const int n = nx - c0 < 8 ? nx - c0 : 8;
        const float *xc = x + (size_t)c0 * cols;
        float *oc = out + (size_t)c0 * rows;
        const dim3 g1((unsigned)cdiv(rows, 8)), g4((unsigned)cdiv(rows, 32));
        if (n == 1) {
            k_q6r_head<1, 1><<<g1, 256, 0, gg_stream>>>(wb, xc, oc, rows, cols, cap, n);
        } else {
            k_q6r_head<4, 0><<<g4, 256, 0, gg_stream>>>(wb, xc, oc, rows, cols, cap, n);
        }
        CK(cudaGetLastError());
    }
    return 0;
}

/* A drafter's head (k_q6r_head_x8: x as int8, its logits close to rc_gpu_q6r_head's, not its bits) on nx rows of x
 * (at most 8 a launch). A GPU without dp4a: rc_gpu_q6r_head. The int8 rows in a buffer of the context's epoch. */
static int8_t *q6r_xq;
static float *q6r_xs;
static size_t q6r_xn;
static int q6r_ep;

int rc_gpu_q6r_head_x8(const void *w, const float *x, float *out, int rows, int cols, int nx)
{
    if (!gg_caps.dp4a) {
        return rc_gpu_q6r_head(w, x, out, rows, cols, 0.f, nx);
    }
    if (nx < 1 || cols % 256 != 0) {
        snprintf(gg_error, sizeof(gg_error), "rc_gpu_q6r_head_x8: %d rows of x, %d columns", nx, cols);
        return -1;
    }
    const size_t n = (size_t)8 * cols;
    if (q6r_ep != gg_epoch || q6r_xn < n) {
        if (q6r_ep == gg_epoch) {
            cudaFree(q6r_xq);
            cudaFree(q6r_xs);
        }
        q6r_xq = NULL;
        q6r_xs = NULL;
        q6r_xn = 0;
        CK(cudaMalloc(&q6r_xq, n));
        CK(cudaMalloc(&q6r_xs, n / 32 * sizeof(float)));
        q6r_xn = n;
        q6r_ep = gg_epoch;
    }
    for (int c0 = 0; c0 < nx; c0 += 8) {
        const int k = nx - c0 < 8 ? nx - c0 : 8;
        const int g = k * cols / 32;
        k_q6r_qx<<<(unsigned)cdiv(g, 8), 256, 0, gg_stream>>>(x + (size_t)c0 * cols, q6r_xq, q6r_xs, k * cols);
        k_q6r_head_x8<8><<<(unsigned)cdiv(rows, 64), 256, 0, gg_stream>>>((const uint8_t *)w, q6r_xq, q6r_xs,
                                                                         out + (size_t)c0 * rows, rows, cols, k);
        CK(cudaGetLastError());
    }
    return 0;
}

/* The output head of a Q4_0 matrix w (k_q4_head), as rc_gpu_q6k_head. cols is a
 * multiple of 32 and x is 8-byte aligned. */
int rc_gpu_q4_head(const void *w, const float *x, float *out, int rows, int cols, float cap,
               int nx)
{
    if (nx < 1 || nx > HEAD_MAX) {
        snprintf(gg_error, sizeof(gg_error), "rc_gpu_q4_head: 1 to %d rows of x", HEAD_MAX);
        return -1;
    }
    if ((uintptr_t)x % 8 != 0 || cols % 32 != 0) {
        snprintf(gg_error, sizeof(gg_error), "rc_gpu_q4_head: x not 8-byte aligned or cols %d", cols);
        return -1;
    }
    const uint8_t *wb = (const uint8_t *)w;
#define Q4H(NXV, RV, UV) k_q4_head<NXV, RV, UV><<<dim3((unsigned)cdiv(rows, ROWS_PER_BLOCK * RV)), \
        32 * ROWS_PER_BLOCK, 0, gg_stream>>>(wb, x, out, rows, cols, cap, nx)
    /* The rows of a decode step and of an MTP verify group (1 to 8) have
     * their own kernels: the compiler then unrolls the loop over x (the loop
     * of the generic form keeps its sums in local memory: 8 rows of the 12B
     * head 9.2 ms on the 3090, unrolled 3.5). A warp
     * of a group does R rows of w, so that a load of x serves R rows. For the
     * 12B head (262144 x 3840) on an RTX 5060 Ti: 1.43, 1.58, 1.70, and
     * 1.89 ms for 1 to 4 rows of x, against 1.45, 1.93, 2.77, and 3.27 ms
     * with one row of w for each warp. */
    switch (nx) {
    case 1: Q4H(1, 1, 2); break;
    case 2: Q4H(2, 2, 4); break;
    case 3: Q4H(3, 4, 1); break;
    case 4: Q4H(4, 4, 1); break;
    case 5: Q4H(5, 4, 1); break;
    case 6: Q4H(6, 4, 1); break;
    case 7: Q4H(7, 4, 1); break;
    case 8: Q4H(8, 4, 1); break;
    default: Q4H(0, 1, 1);
    }
#undef Q4H
    CK(cudaGetLastError());
    return 0;
}

/* k_embed_q4: the row tok[0] (a device int) of the Q4_0 table, times scale,
 * into out. Device addresses; the call does not wait for the GPU. */
int rc_gpu_embed_q4(const void *table, const int *tok, float *out, int cols, float scale)
{
    k_embed_q4<<<1, 256, 0, gg_stream>>>((const uint8_t *)table, tok, out, cols, scale);
    CK(cudaGetLastError());
    return 0;
}

/* k_embed_q4_rows: rows rows of the Q4_0 table (tok: rows device ints, -1
 * for zeros) into out. Device addresses; the call does not wait. */
int rc_gpu_embed_q4_rows(const void *table, const int *tok, float *out, int rows, int cols,
                     float scale)
{
    k_embed_q4_rows<<<rows, 256, 0, gg_stream>>>((const uint8_t *)table, tok, out, cols, scale);
    CK(cudaGetLastError());
    return 0;
}

/* k_embed_bf12_rows: rows rows of a KQ_BF12 token table (tok: rows device ints, -1 for zeros) times
 * scale into out. Device addresses; the call does not wait. */
int rc_gpu_embed_bf12_rows(const void *table, const int *tok, float *out, int rows, int cols, float scale)
{
    if (cols % 32 != 0) {
        snprintf(gg_error, sizeof(gg_error), "rc_gpu_embed_bf12_rows: cols %d not a multiple of 32", cols);
        return -1;
    }
    k_embed_bf12_rows<<<rows, 128, 0, gg_stream>>>((const uint8_t *)table, tok, out, cols, scale);
    CK(cudaGetLastError());
    return 0;
}

/* The output head of a KQ_BF12 matrix w (k_bf12_head), as rc_gpu_q4_head: x (nx rows, 16-byte aligned),
 * out (nx x rows), the soft cap cap. cols a multiple of 32. */
int rc_gpu_bf12_head(const void *w, const float *x, float *out, int rows, int cols, float cap, int nx)
{
    if (nx < 1 || nx > HEAD_MAX) {
        snprintf(gg_error, sizeof(gg_error), "rc_gpu_bf12_head: 1 to %d rows of x", HEAD_MAX);
        return -1;
    }
    if ((uintptr_t)x % 16 != 0 || cols % 32 != 0) {
        snprintf(gg_error, sizeof(gg_error), "rc_gpu_bf12_head: x not 16-byte aligned or cols %d", cols);
        return -1;
    }
    const uint8_t *wb = (const uint8_t *)w;
#define BH(NT, R) k_bf12_head<NT, R><<<(unsigned)cdiv(rows, KQ_RPB * R), 32 * KQ_RPB, 0, gg_stream>>>( \
        wb, x, out, rows, cols, cap, nx)
    if (nx <= 1) {
        BH(1, 4);
    } else if (nx <= 2) {
        BH(2, 4);
    } else if (nx <= 4) {
        BH(4, 4);
    } else if (nx <= 8) {
        BH(8, 4);
    } else {
        BH(16, 2);
    }
#undef BH
    CK(cudaGetLastError());
    return 0;
}

/* The best token of each of the rows of x (k_argmax_rows) into out (rows
 * ints). Device addresses; the call does not wait for the GPU. */
int rc_gpu_argmax_rows(const float *x, int rows, int vocab, int *out)
{
    k_argmax_rows<<<rows, 1024, 0, gg_stream>>>(x, vocab, out);
    CK(cudaGetLastError());
    return 0;
}

/* One token of the row x (n logits, cap > 0: its softcap first) at the temperature t from the uniform u
 * (k_sample_row: t <= 0 the best) into out (a device int). Device addresses; the call does not wait. */
int rc_gpu_sample_row(const float *x, int n, float cap, float t, double u, int *out)
{
    if (n < 1) {
        snprintf(gg_error, sizeof(gg_error), "rc_gpu_sample_row: n %d", n);
        return -1;
    }
    k_sample_row<<<1, 1024, 0, gg_stream>>>(x, n, cap, t, u, out);
    CK(cudaGetLastError());
    return 0;
}

/* Rejection sampling of a speculative round (k_spec_stats, k_spec_accept): P the target's k + 1 rows of V logits, Q
 * the drafter's k (before the softcap cap), in: the drafts (int32 [8]) then the uniforms (float64 [9], at byte 32),
 * st float64 [2 (2 k + 1)], out int32 [2]: the drafts kept and the token after them. t > 0, 1 <= k <= 8. Device
 * addresses; the call does not wait. */
int rc_gpu_spec_accept(const float *P, const float *Q, int k, int V, float cap, float t, const void *in, double *st,
                       int *out)
{
    if (k < 1 || k > 8 || !(t > 0.f) || V < 1) {
        snprintf(gg_error, sizeof(gg_error), "rc_gpu_spec_accept: k %d, t %g, V %d", k, (double)t, V);
        return -1;
    }
    k_spec_stats<<<2 * k + 1, 1024, 0, gg_stream>>>(P, Q, k, V, cap, t, st);
    k_spec_accept<<<1, 1024, 0, gg_stream>>>(P, Q, k, V, cap, t, (const int *)in,
                                             (const double *)((const char *)in + 32), st, out);
    CK(cudaGetLastError());
    return 0;
}

/* The K largest values of each of the rows of x (vocab values each), the row
 * max, and the sum of exp((x - max) inv_t) (k_topk_rows). ids and vals have
 * rows K entries, stat 2 rows. All are device addresses. The call does not
 * wait for the GPU. */
int rc_gpu_topk(const float *x, int rows, int vocab, int K, float inv_t, int *ids, float *vals,
            float *stat)
{
    if (rows < 1 || K < 1 || K > vocab) {
        snprintf(gg_error, sizeof(gg_error), "rc_gpu_topk: rows %d, K %d, vocab %d", rows, K, vocab);
        return -1;
    }
    k_topk_rows<<<rows, TOPK_T, 0, gg_stream>>>(x, vocab, K, inv_t, ids, vals, stat);
    CK(cudaGetLastError());
    return 0;
}

/* Apply the first n tokens of the log of a verify group to conv and S (the
 * device arrays of one linear layer), as gdn_commit of the CPU. flags 4: the
 * log of a KDA layer (a decay for each channel: 3 k_dim values a head). */
int rc_gpu_gdn_commit(float *conv, float *S, const float *log, int n, int kernel, int k_heads,
                  int v_heads, int k_dim, int v_dim, int flags)
{
    if (k_dim != 128 || v_dim != 128 || kernel > 9) {
        snprintf(gg_error, sizeof(gg_error), "rc_gpu_gdn_commit: k_dim = v_dim = 128");
        return -1;
    }
    int cd = 2 * k_heads * k_dim + v_heads * v_dim;
    int ch = (flags & 4) != 0;
    size_t lrow = (size_t)cd + (size_t)v_heads * (ch ? 3 * k_dim : k_dim + v_dim + 1);
    k_gdn_commit_conv<<<(unsigned)cdiv(cd, 256), 256, 0, gg_stream>>>(conv, log, n, kernel, cd,
                                                                    lrow);
    k_gdn_commit_heads<128><<<(unsigned)v_heads, 128, 0, gg_stream>>>(S, log, n, cd, lrow, ch);
    CK(cudaGetLastError());
    return 0;
}

int rc_gpu_unload(void *handle)
{
    gg_prog *g = (gg_prog *)handle;
    if (g->live) {
        --gg_nprog;
    }
    for (int k = 0; k < g->n_seg; ++k) {
        if (g->seg[k].exec != NULL && !g->seg[k].chain) {
            cudaGraphExecDestroy(g->seg[k].exec);   /* (a chain's is a body's: gg_chain_free) */
        }
    }
    gg_chain_free(g);
    for (int k = 0; g->ev != NULL && k < g->n_ev; ++k) {
        if (g->ev[k] != NULL) {
            cudaEventDestroy(g->ev[k]);
        }
    }
    free(g->seg);
    free(g->ev);
    cudaFree(g->denv);
    cudaFree(g->dcode);
    cudaFree(g->part);
    gg_scratch_put(g->xh);
    gg_scratch_put(g->w16);
    gg_scratch_put(g->btp);
    gg_scratch_put(g->btc);
    gg_scratch_put(g->kqx);
    gg_scratch_put(g->kqx2);
    gg_scratch_put(g->xh2);
    gg_scratch_put(g->e3);
    gg_scratch_put(g->nv8);
    gg_scratch_put(g->hl);
    gg_scratch_put(g->skp);
    if (g->env_ev != NULL) {
        cudaEventDestroy(g->env_ev);
    }
    cudaFreeHost(g->henv);
    free(g->hcode);
    free(g);
    return 0;
}

}  /* extern "C" */

/* The state of runtime/head.cuh (its comments), and the registry of the device variables the host sets
 * (RC_SYM, RC_TO_SYMBOL). In the runtime unit (runtime/rt.cu). */
cudaStream_t gg_main_stream;
int gg_device;
int gg_epoch = 1;
cudaStream_t gg_lane_stream;
int gg_lane_ep;
__thread cudaStream_t gg_tstream;
__thread int gg_tstream_ep;
char gg_error[256];
const void *gg_where_prog;
int gg_where_pc = -1, gg_where_op = -1, gg_where_s0 = -1, gg_where_s1 = -1;
int gg_sync_chk = -1;

/* The copies of the device variables the host sets: a name and the host shadow of one unit's copy each
 * (zeros before any static constructor: RC_SYM runs in the constructors of every unit). */
#define RC_SYM_MAX 1024
static const char *rc_sym_names[RC_SYM_MAX];
static const void *rc_sym_ptrs[RC_SYM_MAX];
static int rc_sym_n;

int rc_sym_add(const char *name, const void *sym)
{
    if (rc_sym_n < RC_SYM_MAX) {
        rc_sym_names[rc_sym_n] = name;
        rc_sym_ptrs[rc_sym_n] = sym;
        rc_sym_n++;
    }
    return rc_sym_n;
}

/* n bytes of src into every copy of the device variable name at off; the error of the last copy that
 * failed, cudaErrorInvalidSymbol when no unit registered the name. */
cudaError_t rc_sym_set(const char *name, const void *src, size_t n, size_t off, int async, cudaStream_t s)
{
    cudaError_t err = cudaErrorInvalidSymbol;
    int seen = 0;
    for (int i = 0; i < rc_sym_n; ++i) {
        if (strcmp(rc_sym_names[i], name) != 0) {
            continue;
        }
        if (!seen) {
            err = cudaSuccess;
            seen = 1;
        }
        cudaError_t e = async ? cudaMemcpyToSymbolAsync(rc_sym_ptrs[i], src, n, off, cudaMemcpyHostToDevice, s)
                              : cudaMemcpyToSymbol(rc_sym_ptrs[i], src, n, off, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            err = e;
        }
    }
    return err;
}

#include "rc_all.cuh"
template <int ED>
__global__ void __launch_bounds__(SGM_T) k_sg_mean_part(const float *p, const float *E, int vocab, float *part)
{
    PDL_START();
    const int i = blockIdx.x, c = blockIdx.y, tid = threadIdx.x;
    const int per = (vocab + SGM_C - 1) / SGM_C, v0 = c * per, v1 = min(vocab, v0 + per);
    const float *pr = p + (size_t)i * vocab;
    float acc[ED];
    #pragma unroll
    for (int d = 0; d < ED; ++d) {
        acc[d] = 0.f;
    }
    for (int v = v0 + tid; v < v1; v += SGM_T) {
        const float w = pr[v];
        const float4 *e = (const float4 *)(E + (size_t)v * ED);
        #pragma unroll
        for (int d = 0; d < ED / 4; ++d) {
            const float4 q = e[d];
            acc[4 * d] = fmaf(w, q.x, acc[4 * d]);
            acc[4 * d + 1] = fmaf(w, q.y, acc[4 * d + 1]);
            acc[4 * d + 2] = fmaf(w, q.z, acc[4 * d + 2]);
            acc[4 * d + 3] = fmaf(w, q.w, acc[4 * d + 3]);
        }
    }
    __shared__ float red[SGM_T / 32][ED];
    #pragma unroll
    for (int d = 0; d < ED; ++d) {
        float a = acc[d];
        for (int w = 16; w > 0; w >>= 1) {
            a += __shfl_xor_sync(0xffffffffu, a, w);
        }
        if ((tid & 31) == 0) {
            red[tid >> 5][d] = a;
        }
    }
    __syncthreads();
    if (tid < ED) {
        float a = 0.f;
        for (int k = 0; k < SGM_T / 32; ++k) {
            a += red[k][tid];
        }
        part[((size_t)i * SGM_C + c) * ED + tid] = a;
    }
}

__global__ void k_sg_mean_sum(const float *part, float *out, int t, int ed)
{
    PDL_START();
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= t * ed) {
        return;
    }
    const int i = idx / ed, d = idx % ed;
    float a = 0.f;
    for (int c = 0; c < SGM_C; ++c) {
        a += part[((size_t)i * SGM_C + c) * ed + d];
    }
    out[idx] = a;
}

/* (part: t SGM_C ed floats; ed 16) */
int sg_mean(const float *p, const float *E, float *out, float *part, int t, int vocab, int ed, cudaStream_t s)
{
    if (ed != 16 || t <= 0) {
        return t <= 0 ? 0 : 1;
    }
    k_sg_mean_part<16><<<dim3((unsigned)t, SGM_C), SGM_T, 0, s>>>(p, E, vocab, part);
    k_sg_mean_sum<<<(unsigned)((t * ed + 255) / 256), 256, 0, s>>>(part, out, t, ed);
    return 0;
}

/* The capabilities of the GPU (runtime/caps.cuh): their state and their fill. */
rc_caps gg_caps = {0, 1, 0, 0, 1, 1, 48 << 10, 32, 0, 0, 1};

static void gg_caps_init(int device)
{
    int major = 0, minor = 0, smem = 0, sms = 0, integrated = 0, warp = 32;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
    cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device);
    cudaDeviceGetAttribute(&warp, cudaDevAttrWarpSize, device);
    int cc = major * 10 + minor;
    const char *v = getenv("RECLANK_GPU_CC");
    if (v && atoi(v) > 0 && atoi(v) < cc) {
        cc = atoi(v);
    }
#if defined(RC_GPU_CC)
    if (RC_GPU_CC < cc) {
        cc = RC_GPU_CC;
    }
#endif
    gg_caps.cc = cc;
    gg_caps.tc = cc >= 80;
    gg_caps.fp8_mma = cc >= 89;
#if defined(RC_FP4_MMA)
    gg_caps.fp4_mma = cc >= 120;
#else
    gg_caps.fp4_mma = 0;
#endif
    gg_caps.pdl = cc >= 90;
    gg_caps.nanosleep = cc >= 70;
    gg_caps.smem_block_max = cc < 70 ? (48 << 10) : smem;
    gg_caps.warp = warp;
    gg_caps.sm_count = sms;
    gg_caps.unified = integrated;
    gg_caps.dp4a = cc >= 61;
    const char *emu = getenv("RECLANK_GPU_DP4A_EMU");
    int on = emu && emu[0] == '1';
    RC_TO_SYMBOL(rc_dp4a_emu_d, &on, sizeof(on));
}

# Handoff: Testing & Tuning on the Big Machine (2-Socket AVX-512 VNNI + RTX 3090 `sm_86`)

This note summarizes what was changed on the single-socket Xeon W-2133 (AVX-512 without VNNI) + Quadro P6000 (Pascal `sm_61`) box, which changes directly benefit the 2-socket VNNI + RTX 3090 (`sm_86`) machine, how to verify zero regressions there, and the highest-leverage follow-ups to try on `sm_86` + VNNI.

Current branch: `pascal-avx512-opts` (single linear commit on top of `origin/master` `3554d72`, ready for a clean merge into `master`).

---

## 1. Changes That Already Benefit the Big Machine

All Pascal-only CUDA paths are guarded behind `#if KQ_PASCAL_LD` (`__CUDA_ARCH__ >= 600 && __CUDA_ARCH__ < 700`) or `!gg_caps.tc` / `!g->tc`. All non-VNNI AVX-512 paths live in `dot2/avx512.c` (never compiled into `avx512_vnni`) or in the `#else` of `#if defined(__AVX512VNNI__)`.

The following changes **do** run on 2-socket VNNI + RTX 3090 and should give immediate wins:

1. **FP4-Local CPU cold experts (`kq_nvx_rows_f` / `kq_nvx_rows_f1` in `reclank/backends/cpu/csrc/kernels/kq/nvx.c`):**
   - Eliminated a 2.1 KB stack frame that was spilling `a[4][4]` and `f[4]` ZMM registers on every half-block, removed `sh[4]`/`w[4]` register pressure, and added a specialized `n == 1` fast path (`kq_nvx_rows_f1`) with software prefetch.
   - Bit-exact (`0.0` max diff vs `scalar` for `t=1..5`). On Xeon W-2133, 92 MB DRAM throughput jumped **30.7 → 49.2 GB/s** (`t=1`, +60%) and **22.0 → 29.8 GB/s** (`t=4`, +36%).
   - **Worth measuring immediately on `Qwen3.8-Flash-Next-FP4-Local`** (where `docs/FP4LOCAL_PLAN.md` noted cold experts in plain decode and MTP verify were CPU-bound).
2. **Gemma 4 26B GPU offload (`convert.c`, `cops.py`, `reclank/models/gemma4/gpu.py`):**
   - OpenMP `rc_gather_bytes` + `rc_q40_check_scales` + zero-copy fast path when all experts fit in VRAM (`moe_hot` dropped **35.1 s → 4.8 s** on the W-2133).
3. **Inkling 2 Mini CPU load & shared GPU fixes (`convert.c`, `inkling2_st.py`, `inkling.cu`):**
   - `rc_kq_nvx_pack_strided` + AVX-512 `rc_kq_bf16_to_bf12` + vectorized MXFP8 pack (`inkling2_st.py` keeps `numa.empty_on(..., 0)`): cut full+MTP load 2× and vision load 5×.
   - `k_ink_resn` / `k_ink_mixn` multi-row barrier & aliasing fixes + `MQ = 1` specialization; power-of-2 ring mask in `k_ink_attn_g`/`k_ink_attn_f`; direct `float4` dot in `k_ink_router`.
4. **Qwen4 FP4-Local loader (`fp4local_st.py`, `convert.c`):**
   - Batched OpenMP `rc_csf_decode_batch`, per-layer `input_scales(layer)` cache, and `madvise` + `posix_fadvise(POSIX_FADV_DONTNEED)` after packing each expert matrix.
5. **Bug fixes:**
   - `moe_part.c`: fixed upstream `am` variable shadowing (`am` → `amode`) in `KQ_DN_UNIT` that broke compilation / passed an integer as `const float *am` into `kq_rows_n2`.
   - `gpu35.py`: fixed `dense()` GGUF-name lookup when `F20_DENSE` is off.
   - `attn/decode.cuh`: fixed `attn_kv8` to call `rc_kv8_val(...)` instead of `(float)(int8_t)` (fixes E4M3 KV cache if `RECLANK_GPU_QSA_TC=0`).

---

## 2. Verification & Non-Regression Checklist on the Big Machine

First rebuild native libraries (`avx512_vnni` + `sm_86`):

```bash
source ~/.config/reclank/env
python -m reclank.backends.cpu.build --build avx512_vnni
python -m reclank.backends.cuda.build --build 86
python -m pytest tests/unit/test_opcodes.py tests/unit/test_adaptive_drafts.py tests/unit/test_gemma4_bf12.py
```

Then verify each model (accuracy + speed vs `docs/INKLING2_PLAN.md`, `docs/FP4LOCAL_PLAN.md`, `docs/QWEN4_PLAN.md`):

- **Inkling 2 Mini:**
  - `python scripts/check_inkling2_gpu.py`
  - `python scripts/check_inkling2_dspark.py` (confirm plain ~78 tok/s, 2–3 drafts ~83–85 tok/s, 160/160 exact, no regression from `k_ink_resn`/`k_ink_attn`/`k_ink_router`).
- **Qwen3.8-Flash-Next-FP4-Local:**
  - Re-benchmark plain decode and MTP (`draft=3, RECLANK_MTP_STOP=0.9`) vs the prior 42.3 / 62–63 tok/s baseline in `docs/FP4LOCAL_PLAN.md` to measure the `kq_nvx_rows_f` gain on 2-socket VNNI.
  - Run `scripts/check_nv4.py` and `scripts/check_mxf8.py`.
- **Qwen4-35B-A3B (BF12 weightkeeper & `UD-Q6_K_XL`):**
  - Confirm 2-socket `ExpertParts` still splits cleanly across both NUMA nodes (our `allow_single` change only activates on 1-socket hosts with `cfg.b12x`).
  - Verify `Qwen4-35B-A3B` decode & MTP speed matches or beats the 65–70 tok/s baseline in `docs/QWEN4_PLAN.md`.
- **Gemma 4 26B:**
  - `python scripts/check_gpu_prompt.py --gguf <path-to-26b.gguf>`
  - Check new `gpu_offload` time and confirm decode/MTP/prefill are unchanged or faster.

---

## 3. High-Leverage Experiments to Try Next on VNNI + RTX 3090

### A. Audit VNNI CPU Kernels for ZMM Stack Spills & Stack Probes
On `avx512`, `objdump` exposed a **2.1 KB spill frame** in `kq_nvx_rows_f` (+60% gain once fixed) and a **19.4 KB stack-probe frame** in `kq2_rows4_q6k` (+38–145% gain once fixed). Run the same audit on `libreclank_cpu_avx512_vnni_*.so`:

```bash
objdump -d ~/.cache/reclank/libs/x86_64/libreclank_cpu_avx512_vnni_*.so \
  | awk '/<kq_.*>:/ {fn=$0} /sub.*%rsp/ {print fn "  -->  " $0}' \
  | sort -k5 -h
```

Look closely at:
- `kq_rows4_t2`, `kq_rows4_q6_x16_t1`, `kq_rows4_q8_x16_t1`, `kq_tile4` (`tiles.c`) — used by `Qwen4-35B-A3B-UD-Q6_K_XL` and `Q8_0` cold experts.
- `kq_nvx_rows_f` (`n == 2..4` verify path) — test adding `_mm_prefetch((const char *)(blk + 2 * KQ_NVX_BB), _MM_HINT_T0)` inside the `n > 1` loop as well, and check whether specializing `nt == 2` / `nt == 4` (no `if (nt > 2)` / `if (nt > 3)` branches inside the inner `k` loop) cuts MTP verify time on FP4-Local.
- `kq_rows_bf12_f` (`mxx.c` / `convert.c`) — used by `Qwen4-35B-A3B` BF12 weightkeeper cold experts on 2-socket VNNI; check register spills and whether a specialized `n == 1` path + software prefetch lifts DRAM utilization toward 2-socket STREAM peak (~120 GB/s/node).

### B. A/B Test Existing Toggleable Kernels on RTX 3090 (`sm_86`)
Several kernels we added for Pascal are defaulted off on `gg_caps.tc` (`sm_86`), so they are zero-risk to A/B test with env vars:
- **Inkling 2 Mini:** `RECLANK_GPU_BF12_R1=1` (`k_kq_linear_bf12_r<1, 2>`, 2 rows/warp for `rows >= 1024` at `t=1`). On P6000 (30 SMs) it cut BF12 step time 10.81 → 9.46 ms; on 3090 (82 SMs), test whether `r2` helps or lowers SM wave balance.
- **Gemma 4 26B:** `RECLANK_GPU_I4_R2=1` (`k_int4_multi4_r2`, 2 rows/warp for `mr >= 512`). Test on 3090 (`step` and `tg128`).
- **Inkling 2 Mini `k_ink_resn`:** Verify `32x96` grid vs `16x160` on 82-SM 3090 and confirm `RECLANK_GPU_INK_RESN_T=4` matches plain 160/160.

### C. Qwen4-35B-A3B (`UD-Q6_K_XL` & BF12) GPU & MTP Follow-Ups
1. **Check `k_kqh_q6k_gu_i8` / `k_kqh_q6k_dn_i8` on `sm_86` (`deltanet.cu`):**
   - Inspect `cuobjdump -res-usage` on `sm_86` for `k_kqh_q6k_gu_i8<1,2,4>` (`__launch_bounds__(128, 8)` caps at 32 regs/thread). Check if `sm_86` spills local memory at `NT=4` (MTP verify); if so, relaxing to `__launch_bounds__(128, 4)` (64 regs) on `sm_86` may speed up MTP verify significantly.
2. **Investigate MTP greedy token-match drift on `Qwen4-35B-A3B-UD-Q6_K_XL`:**
   - On P6000 with `RECLANK_GPU_HOT_INS=0` (fixed hot experts), `MTP K=1/2/3` still drifted from plain decode around token 6–18 (`match=6/64..46/64`), even though acceptance was healthy (80% at K=1, 66% at K=2).
   - Check on 3090 whether `k_kq_multi_q8r<1>` vs `<2>`/`<3>`, `k_hc_pre_{down,up}_q8_t<1>` vs `<2>`/`<4>`, or `k_gdn_heads` verify log commit is introducing a tiny float order difference between `t=1` and `t=2..4` that flips a near-tie logit.
3. **Check `docs/QWEN4_PLAN.md` open item (long-prompt GPU KL `1.5e-5` at layer 2):**
   - Run `check_qwen4_gpu.py` / layer-by-layer hidden state diff on the document prompt to isolate whether `1.5e-5` comes from `k_gdn_scan`, `k_kq_tc`, or `k_qmoe_*_tc`.
4. **Check `k_hc_pre_down_q8_t` / `k_hc_pre_up_q8_t` & `k_kq_multi_q8r` on 3090:**
   - Profile `Qwen4-35B-A3B-UD-Q6_K_XL` decode step with `nsys --cuda-graph-trace=node` on 3090. On P6000, `Q8_R` dense (`k_kq_multi_q8r` + `k_kq_ft` + `k_hc_pre_{up,down}_q8_t`) was 33.7% of the step; check if 3090 is similarly `Q8_R`-heavy and whether 2-rows/warp `Q8_R` GEMV or `half2` scale loads improve bandwidth on GDDR6X.

### D. Commit Hygiene
- Check `git status -s` before committing (do not touch `notebooks/`).
- Consider splitting the current working tree into 3 logical commits after verifying on 3090 + VNNI:
  1. Inkling 2 Mini CPU load + Pascal GPU optimizations (`inkling.cu`, `inkling.cuh`, `frag.cuh`, `bf16_small.*`, `drafter.cu`, `inkling2_st.py`, `convert.c`, `cops.py`, `docs/INKLING2_PLAN.md`).
  2. Gemma 4 26B offload + Pascal GEMV/prefill/attention (`gemma4/gpu.py`, `gemv.*`, `hot.cuh`, `int4_q8.cu`, `head.cu`, `decode_qc.cu`, `qmoe_dp4a.*`, `operands.cuh`, `launch.cu`, `runner.cu`).
  3. Qwen4 (FP4-Local + `35B-A3B-UD-Q6_K_XL`) non-VNNI AVX-512 + Pascal (`nvx.c`, `dot2/avx512.c`, `tiles.c`, `x16f.c`, `moe_part.c`, `decode.cuh`, `i8x.cu`, `hyperconn.cu`, `deltanet.cu`, `mxf8.*`, `nv4.cu`, `kquants.cuh`, `fp4local_st.py`, `gpu35.py`, `moe_parts.py`, `docs/FP4LOCAL_PLAN.md`, `docs/QWEN4_PLAN.md`).

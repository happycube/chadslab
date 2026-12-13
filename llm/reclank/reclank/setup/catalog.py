"""The models of the setup report: one Model a checkpoint, with what it needs.

Each entry gives the Hub repo and files, the download size, the license, the
memory of each mode (Need: the GPU's and the host's GiB, or the host's
alone), the server that loads it and its flags. A Need gives its source (a
plan, a commit, the file) and est=True when the number is an estimate (the
file's size plus the cache and the buffers) and not a measure.

The download sizes are the Hub's (python -m reclank.setup --check-hub
compares them, and the licenses, with the Hub). To add a model, add a Model
to MODELS; nothing else lists them.

status:
    ready      the server runs it
    manual     the server runs it after a step that is not a download
               (a conversion); the guide names the step
    not-yet    reclank has no path for it yet; why says what is missing
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Need:
    ram: float                # host GiB
    vram: float = 0.0         # GPU GiB (0: the CPU mode)
    src: str = ""
    est: bool = False
    note: str = ""


@dataclass
class Model:
    id: str
    name: str
    kind: str                 # chat, embed, image, speech, music, video, asr, upscale, stereo, interpolate
    repo: str
    dir: str                  # the folder under the models folder
    gb: float                 # the download (1e9 bytes)
    license: str
    files: list | None = None  # names or patterns in the repo (None: all of it)
    revision: str | None = None  # a branch of the repo (EXL3 sizes)
    status: str = "ready"
    why: str = ""
    gpu: Need | None = None
    cpu: Need | None = None
    min_cc: float = 6.1       # Pascal; RECLANK_GPU_CC emulates the lower ones
    server: str = "llm"       # llm (python -m server), embed, generate
    args: str = ""            # the server's flags; {d} is the model's folder
    gpu_args: str = ""
    cpu_args: str = ""
    model_id: str = ""        # the "model" of a request to a server of several
    commercial: bool = True   # False: the license is research or non-commercial
    first: int = 0            # the order of a first model (1 first; 0 never)
    keeper: bool = False      # its experts come from scripts/weightkeeper.py, started first
    notes: list = field(default_factory=list)


KINDS = ("chat", "embed", "speech", "music", "asr", "upscale", "stereo", "interpolate")

MODELS = [
    # ---- chat (python -m server, port 8080)
    Model("gemma4-26b", "Gemma 4 26B-A4B (QAT Q4_K_XL, MTP drafter)", "chat",
          "unsloth/gemma-4-26B-A4B-it-qat-GGUF", "gemma-4-26B-unsloth-UD-Q4_K_XL", 15.70, "Apache-2.0 (Gemma 4)",
          files=["gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf", "mmproj-BF16.gguf", "mtp-gemma-4-26B-A4B-it.gguf"],
          gpu=Need(16, 7, "docs/MAXWELL_PLAN.md 3.5 (an 8 GB card: dense, cache and hot experts; "
                   "the cold 9 GB of experts on the CPU); models/gemma4/engine.py SMALL_CARD", est=True),
          cpu=Need(17, 0, "the file (14.2 GB) and the cache", est=True),
          args="--model {d}/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf --mmproj {d}/mmproj-BF16.gguf",
          gpu_args="--backend cuda --drafter {d}/mtp-gemma-4-26B-A4B-it.gguf", cpu_args="--backend cpu", first=1,
          notes=["README Quick start: a good first model",
                 "MTP on the GPU when the drafter is in the folder (--mtp 0: off): unsloth's, -55 dB from Google's "
                 "bf16 assistant (its q4_0 GGUF -26 dB), the bf16's acceptance; the P6000's server 55 -> 66 tok/s "
                 "(plain decode's text)"]),
    Model("gemma4-12b", "Gemma 4 12B (QAT Q4_K_XL, MTP drafter)", "chat",
          "unsloth/gemma-4-12B-it-qat-GGUF", "gemma-4-12B-unsloth-UD-Q4_K_XL", 7.15, "Apache-2.0 (Gemma 4)",
          files=["gemma-4-12B-it-qat-UD-Q4_K_XL.gguf", "mmproj-BF16.gguf", "mtp-gemma-4-12B-it.gguf"],
          gpu=Need(9, 9, "the file (6.7 GB), the cache and the buffers", est=True),
          cpu=Need(9, 0, "the file (6.7 GB) and the cache", est=True),
          args="--model {d}/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf --mmproj {d}/mmproj-BF16.gguf",
          gpu_args="--backend cuda", cpu_args="--backend cpu", first=3,
          notes=["MTP: add --drafter {d}/mtp-gemma-4-12B-it.gguf"]),
    Model("gemma4-e4b", "Gemma 4 E4B (QAT Q4_0, MTP drafter)", "chat",
          "unsloth/gemma-4-E4B-it-qat-GGUF", "gemma-4-E4B-unsloth-UD-Q4_K_XL", 4.28, "Apache-2.0 (Gemma 4)",
          files=["gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf", "mtp-gemma-4-E4B-it.gguf"],
          gpu=Need(6, 6, "docs/SPLIT_PLAN.md (the 5 GB file fits an 8 GB card alone)", est=True),
          cpu=Need(6, 0, "models/gemma4/e4b.py (int4 mode: 2.2 GB packed; the per-layer table read from the "
                   "file's map)", est=True),
          args="--model {d}/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf",
          gpu_args="--backend cuda --drafter {d}/mtp-gemma-4-E4B-it.gguf", cpu_args="--backend cpu", first=4,
          notes=["on the GPU the drafter (MTP) is faster (docs/SPLIT_PLAN.md, phase 5)"]),
    Model("gemma4-e2b", "Gemma 4 E2B (QAT Q4_0, MTP drafter)", "chat",
          "unsloth/gemma-4-E2B-it-qat-GGUF", "gemma-4-E2B-unsloth-UD-Q4_K_XL", 2.68, "Apache-2.0 (Gemma 4)",
          files=["gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf", "mtp-gemma-4-E2B-it.gguf"],
          gpu=Need(4, 4, "the E4B's path (models/gemma4/e4b.py) with a 2.6 GB file", est=True),
          cpu=Need(4, 0, "the E4B's path with a 2.6 GB file", est=True),
          args="--model {d}/gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf",
          gpu_args="--backend cuda --drafter {d}/mtp-gemma-4-E2B-it.gguf", cpu_args="--backend cpu", first=5,
          notes=["no local check of the E2B file is recorded in docs/"]),
    Model("qwen36-35b", "Qwen3.6-35B-A3B (UD-Q4_K_M)", "chat",
          "unsloth/Qwen3.6-35B-A3B-GGUF", "Qwen3.6-35B-A3B-GGUF", 23.04, "Apache-2.0",
          files=["Qwen3.6-35B-A3B-UD-Q4_K_M.gguf", "mmproj-BF16.gguf"],
          gpu=Need(26, 7, "docs/QWEN_PLAN.md (dense 2.0 GB, experts 19.6 GB: the hot ones on the GPU, "
                   "the rest on the CPU)", est=True),
          cpu=Need(26, 0, "the file (22.1 GB) and the cache", est=True),
          args="--model {d}/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --mmproj {d}/mmproj-BF16.gguf",
          gpu_args="--backend cuda", cpu_args="--backend cpu"),
    Model("qwen36-35b-nvfp4", "Qwen3.6-35B-A3B (NVIDIA's NVFP4)", "chat",
          "nvidia/Qwen3.6-35B-A3B-NVFP4", "Qwen3.6-35B-A3B-NVFP4", 23.46, "Apache-2.0",
          gpu=Need(56, 22, "measured: the weightkeeper 45 GB (the experts on both nodes), the server 10 GB; on "
                   "the card the dense matrices and the head, then hot experts"),
          args="--model {d} --mmproj {d}", gpu_args="--backend cuda",
          keeper=True,
          notes=["start the weightkeeper first: python scripts/weightkeeper.py {d}"]),
    Model("lfm25-24b", "LFM2.5-24B-A2B (QAD Q4_0)", "chat",
          "LiquidAI/LFM2.5-24B-A2B-GGUF", "LFM2.5-24B-A2B-GGUF", 13.58, "LFM Open License v1.0",
          files=["LFM2.5-24B-A2B-QAD-Q4_0.gguf"],
          gpu=Need(16, 7, "the file (13.6 GB): on a 24 GB card all 64 experts are on the GPU (186 tok/s); a "
                   "smaller card keeps the cold ones on the CPU", est=True),
          cpu=Need(16, 0, "the file and the cache; 63 ms a token on 24 threads of the Xeon", est=True),
          args="--model {d}/LFM2.5-24B-A2B-QAD-Q4_0.gguf --ctx 131072",
          gpu_args="--backend cuda", cpu_args="--backend cpu", first=2,
          notes=["README Quick start: a good first model",
                 "the license limits commercial use above a revenue threshold: read it"]),
    Model("nemotron-bolt-74b", "Nemotron 3.5 Bolt 74B-A9B (24 GB form)", "chat",
          "nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB", "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB", 24.12,
          "OpenMDW-1.1",
          gpu=Need(26, 6, "docs/NEMOTRON_BOLT_PLAN.md 3 (5.4 GB at 32K with every expert on the CPU; a 24 GB "
                   "card holds all 17 GB of experts; the RAM an estimate)", est=True,
                   note="--ctx 32768 on a small card"),
          cpu=Need(26, 0, "docs/NEMOTRON_BOLT_PLAN.md (the 24 GB of weights; AVX2 on 8 cores 274 ms a token)",
                   est=True),
          args="--model {d}", gpu_args="--backend cuda", cpu_args="--backend cpu",
          notes=["the LiLiCorr drafter (nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr, 1 GB) speeds "
                 "up the GPU: --drafter DIR"]),
    Model("nemotron-super", "Nemotron 3.5 Super VL 120B-A12B (NVFP4)", "chat",
          "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4", "NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4",
          75.06, "OpenMDW-1.1",
          gpu=Need(72, 22, "docs/NEMOTRON_SUPER_PLAN.md 5 (7.2 GB dense, 12-13 GB hot experts on 24 GB; "
                   "the host a copy of the 66 GB of experts a NUMA node)", est=True),
          args="--model {d} --ctx 131072 --mtp 3", gpu_args="--backend cuda",
          notes=["a weightkeeper (scripts/weightkeeper.py) keeps the experts between restarts"]),
    Model("qwen38-27b", "Qwen3.8-27B (EXL3 5.0 bpw)", "chat",
          "turboderp/Qwen3.8-27B-exl3", "Qwen3.8-27B-exl3-SC_5.00bpw_H6_V6", 19.58, "Apache-2.0",
          revision="SC_5.00bpw_H6_V6",
          gpu=Need(24, 22, "every matrix on the GPU (19.6 GB) and the cache", est=True),
          args="--model {d}", gpu_args="--backend cuda"),
    Model("qwen38-fn-exl3", "Qwen3.8-Flash-Next 125B (EXL3 5.05 bpw)", "chat",
          "turboderp/Qwen3.8-Flash-Next-exl3", "Qwen3.8-Flash-Next-exl3-5.05bpw_h6_ng6", 123.25,
          "Qwen Community 1.0", revision="5.05bpw_h6_ng6",
          gpu=Need(130, 22, "the experts in RAM (a copy a NUMA node when they fit), the dense part and the hot "
                   "experts on a 24 GB card", est=True),
          args="--model {d} --ctx 163840", gpu_args="--backend cuda",
          notes=["images need --mmproj with the original Qwen/Qwen3.8-Flash-Next folder"]),
    Model("qwen38-fn-fp4l", "Qwen3.8-Flash-Next-FP4-Local", "chat",
          "nvidia/Qwen3.8-Flash-Next-FP4-Local", "Qwen3.8-Flash-Next-FP4-Local", 102.26,
          "NVIDIA Open Model License",
          gpu=Need(110, 22, "docs/FP4LOCAL_PLAN.md 4 (a node's 68 GB of experts, the 30.7 GB n-gram table, "
                   "9 GB; 176 GB with a copy on each of two nodes)", est=True),
          args="--model {d} --ctx 262144 --mmproj {d} --mmproj-gpu lend", gpu_args="--backend cuda",
          keeper=True,
          notes=["start the weightkeeper first: python scripts/weightkeeper.py {d}"]),
    Model("qwen4-35b", "Qwen4-35B-A3B (UD-Q6_K_XL)", "chat",
          "unsloth/Qwen4-35B-A3B-GGUF", "Qwen4-35B-A3B-GGUF", 53.11, "Apache-2.0",
          files=["UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf",
                 "UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf",
                 "mmproj-BF16.gguf"],
          gpu=Need(56, 22, "measured on a 24 GB card: 52.2 GB split GGUF (Q8_0 dense/shared/head/MTP, "
                   "26.4 GB Q6_K routed experts, 21.8 GB Q8_0 PLE table read in place); on 24 GB VRAM "
                   "holds dense, int16 cache, and hot experts (71/256 at 262K ctx, 167/256 at 4K)"),
          cpu=Need(58, 0, "the 52.2 GB split GGUF and the cache", est=True),
          args="--model {d}/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf --ctx 262144 "
               "--mmproj {d}/mmproj-BF16.gguf",
          gpu_args="--backend cuda --mtp 1", cpu_args="--backend cpu",
          notes=["default Qwen4-35B-A3B: near-lossless vs BF12 (KL 0.012-0.039, top-5 99.6-100%) and "
                 "1.4-1.6x faster without a weightkeeper (111 tok/s plain, 122-137 tok/s MTP on a 3090)",
                 "the chat through the model's Python encoder (models/qwen/encoding4.py); "
                 "reasoning_effort xhigh, high (the default), low, off",
                 "BF12 checkpoint variant: ./start.sh qwen4-35b-bf12"]),
    Model("qwen4-35b-bf12", "Qwen4-35B-A3B (BF16 checkpoint, run in BF12)", "chat",
          "Qwen/Qwen4-35B-A3B", "Qwen4-35B-A3B", 113.65, "Apache-2.0",
          gpu=Need(150, 22, "docs/QWEN4_PLAN.md (the weightkeeper holds the checkpoint in BF12: 70 GB on "
                   "each of two nodes, all the experts on each; on a 24 GB card the dense part, the int16 "
                   "cache of 262144 tokens (7.9 GB) and 30 hot experts a layer beside the image encoder, 38 without)",
                   est=True),
          args="--model {d} --ctx 262144 --mmproj {d}", gpu_args="--backend cuda --mtp 1",
          keeper=True,
          notes=["start the weightkeeper first: python scripts/weightkeeper.py {d} (BF12 by default)",
                 "the chat through the model's Python encoder (models/qwen/encoding4.py); "
                 "reasoning_effort xhigh, high (the default), low, off",
                 "--mtp 1 on the GPU: 1 draft a step, 91% accepted, 70.9 tok/s (plain 64.8, 2 drafts 67.6 on a 3090)",
                 "images: the vision tower of the checkpoint (--mmproj {d}), on the GPU between the experts "
                 "(--mmproj-gpu lend: 0.6 s an image, decode about 65 tok/s)"]),
    Model("deepseek41", "DeepSeek V4.1 Flash", "chat",
          "deepseek-ai/DeepSeek-V4.1-Flash-1017", "DeepSeek-V4.1-Flash-1017", 510.31, "MIT",
          gpu=Need(300, 22, "docs/DEEPSEEK_V41_PLAN.md 4.1 (experts 288.8 GB in RAM; the 203 GB engram "
                   "tables read in place from the disk; dense 7.5 + head 2.6 + hot experts on 24 GB)", est=True),
          args="--model {d} --mmproj {d}", gpu_args="--backend cuda",
          keeper=True,
          notes=["start the weightkeeper first: python scripts/weightkeeper.py {d}",
                 "keep the checkpoint on an NVMe disk: the engram rows are read from it each token"]),
    Model("hy4-flash", "Hy4-flash (Q4_K_M GGUF)", "chat",
          "AngelSlim/Hy4-flash-GGUF", "Hy4-flash-GGUF", 168.35, "Tencent Hy License 1.0 (Apache-2.0 with MaaS terms)",
          files=["Hy4-flash-Q4_K_M-00001-of-00002.gguf", "Hy4-flash-Q4_K_M-00002-of-00002.gguf", "README.md",
                 "LICENSE"],
          gpu=Need(170, 22, "measured on a 24 GB card: 23.4 GB (dense 7.3 GB, the cache, the hot experts in the "
                   "rest), the server 98 GB resident; the 59 GB Engram table and the cold experts read from the "
                   "file's pages: keep the file in RAM (docs/HY4_PLAN.md)", est=True),
          args="--model {d}/Hy4-flash-Q4_K_M-00001-of-00002.gguf --ctx 32768", gpu_args="--backend cuda",
          model_id="hy4-flash",
          notes=["thinking: reasoning_effort no_think, high (the default) or max; tools (its XML form)",
                 "the GPU only; no MTP drafts and no images yet",
                 "keep the file on an NVMe disk: the Engram rows are read in place each token"]),
    Model("inkling2-mini", "Inkling 2 Mini (NVFP4 and MXFP8 experts, DSpark drafter)", "chat",
          "thinkingmachines/Inkling-2-Mini", "Inkling-2-Mini", 20.19, "Apache-2.0",
          gpu=Need(36, 22, "measured on a 24 GB card: 22.9 GB at --ctx 131072 (every expert on the card); the "
                   "server in use 33 GB anonymous (about 6 GB of it 4 held conversations) beside the "
                   "checkpoint's pages (docs/INKLING2.md)", est=True),
          args="--model {d}", gpu_args="--backend cuda", model_id="inkling-2-mini",
          notes=["the longest context on a 24 GB card: add --ctx 131072 (the default 32768)",
                 "images (the tower is in the checkpoint: no --mmproj), tools, reasoning_effort none to max",
                 "the GPU only, tested on Ampere (an RTX 3090) and Pascal (a Quadro P6000); needs the regex and "
                 "jinja2 modules",
                 "the drafter: --mtp N (off: slower than plain decode now)"]),
    Model("glm53-flash", "GLM-5.3-Flash (EXL3 4.05 bpw)", "chat",
          "turboderp/GLM-5.3-Flash-exl3", "GLM-5.3-Flash-exl3-4.05bpw", 165.15, "MIT", revision="4.05bpw",
          status="not-yet",
          why="check scripts only: no server engine (README Models)"),
    Model("minicpm-v47", "MiniCPM-V 4.7 35B-A3B", "chat",
          "openbmb/MiniCPM-V-4.7-35B-A3B", "MiniCPM-V-4.7-35B-A3B", 70.56, "Apache-2.0", status="not-yet",
          why="a plan (docs/MINICPM_V47_PLAN.md): no engine yet"),
    Model("nemotron-bolt-e4b", "Nemotron 3.5 Bolt E4B (BF16)", "chat",
          "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16", "NVIDIA-Nemotron-3.5-Bolt-E4B-BF16", 16.03, "OpenMDW-1.1",
          files=["*.json", "*.safetensors", "*.jinja", "*.md"],
          gpu=Need(19, 10, "measured: 18.4 GB of host memory, 9.3 GB of the card (the bfloat16 weights read in "
                   "place from the folder; prompt groups of 1024 rows)"),
          cpu=Need(19, 0, "measured: 18.4 GB (the bfloat16 weights in place)"),
          args="--model {d} --model-id nemotron-3.5-bolt-e4b", gpu_args="--backend cuda", cpu_args="--backend cpu",
          notes=["a Gemma 4 E4B fine-tune: the gemma4 family reads its bfloat16 folder in place, with NVIDIA's "
                 "chat template (thinking, conversational_mode in chat_template_kwargs)",
                 "images and audio: write its towers' mmproj once (PYTHONPATH=llama.cpp/gguf-py python "
                 "scripts/gemma4_mmproj.py {d} {d}/nemotron-3.5-bolt-e4b-mmproj.gguf), then --mmproj that file",
                 "drafts: NVIDIA's DFlash drafter (nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16-DFlash-NVFP4, 0.58 GB) "
                 "by --drafter DIR, 3 drafts a round: code 2.65x, a long summary 1.80x, short chat 1.71x (the same tokens; "
                 "the 3090)"]),
    Model("nemotron-bolt-e4b-4gb", "Nemotron 3.5 Bolt E4B (4 GB, Q4_K_M)", "chat",
          "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB", "NVIDIA-Nemotron-3.5-Bolt-E4B-4GB", 6.21, "OpenMDW-1.1",
          files=["Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf"],
          gpu=Need(9, 7, "the 6.2 GB file", est=True), cpu=Need(9, 0, "the 6.2 GB file", est=True),
          args="--model {d}/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf", gpu_args="--backend cuda", cpu_args="--backend cpu",
          notes=["NVIDIA's Q4_K_M of the BF16 folder through the Gemma E4B path: against transformers' float32 of "
                 "the BF16 weights a continuation's KL 0.002-0.09, top-1 0.88-1.0 (the BF16 folder 0.00000)"]),
    Model("nemotron-sigma-8b", "Nemotron-Labs-Sigma-8B (continuous diffusion, base)", "chat",
          "nvidia/Nemotron-Labs-Sigma-8B", "Nemotron-Labs-Sigma-8B", 17.01,
          "nvidia-nemotron-open-model-license",
          files=["*.json", "*.safetensors", "*.md", "*.py"],
          gpu=Need(16, 18, "measured: 17.3 GB of the card (the bfloat16 weights, a cache of 4096 positions, the "
                   "programs), 15.4 GB of host memory (the folder's pages read in place)"),
          cpu=Need(34, 0, "measured with the instruct: 32.8 GB (the bfloat16 rows packed for the CPU, 16 GB, and "
                   "the folder's pages); about 0.4 s a denoise pass on a 2-socket Xeon (DDIM-32: 1.4 tok/s)"),
          args="--model {d}", gpu_args="--backend cuda", cpu_args="--backend cpu",
          notes=["a base model (not an assistant): best with few-shot or completion prompts; for chat take "
                 "nemotron-sigma-8b-instruct",
                 "the diffusion sampler stands in for temperature, top_k and top_p: a request may set "
                 "diffusion_steps (32; 16, 8, 4 are faster), guidance_scale, score_temp, seed",
                 "a context of 4096 tokens (the trained length)"]),
    Model("nemotron-sigma-8b-instruct", "Nemotron-Labs-Sigma-8B Instruct (continuous diffusion)", "chat",
          "nvidia/Nemotron-Labs-Sigma-8B-instruct", "Nemotron-Labs-Sigma-8B-instruct", 17.01,
          "nvidia-nemotron-open-model-license",
          files=["*.json", "*.safetensors", "*.md", "*.py", "*.jinja"],
          gpu=Need(16, 19, "measured: 18.8 GB of the card (the base's, with a cache of 8192 positions)"),
          cpu=Need(34, 0, "measured: 32.8 GB (the bfloat16 rows packed for the CPU, 16 GB, and the folder's "
                   "pages); about 0.4 s a denoise pass on a 2-socket Xeon (DDIM-32: 1.4 tok/s, DDIM-8: 5 tok/s)"),
          args="--model {d}", gpu_args="--backend cuda", cpu_args="--backend cpu",
          notes=["ChatML; thinking off by default (the card's example). With thinking on the checkpoint writes "
                 "its answer in the open thought without </think>: the server gives it as content",
                 "the diffusion sampler stands in for temperature, top_k and top_p: a request may set "
                 "diffusion_steps (32; 16, 8, 4 are faster), guidance_scale, score_temp, seed",
                 "a context of 8192 tokens (the trained length); no tools",
                 "--sigma-block N: blocks of N tokens (32 trained; from 64 long answers fall into one word "
                 "repeated, in transformers too)"]),

    # ---- embeddings (python -m server.embed, port 8082)
    Model("embeddinggemma2", "EmbeddingGemma 2 (text, image, audio)", "embed",
          "google/embeddinggemma-2", "embeddinggemma-2", 1.53, "Apache-2.0",
          gpu=Need(4, 3, "the 1.5 GB of weights in BF12 and the towers", est=True),
          cpu=Need(4, 0, "the 1.5 GB of weights", est=True),
          server="embed", args="--model {d}", gpu_args="--gpu"),

    # ---- speech, music, speech to text, upscaling (python -m server.generate, port 8084)
    Model("higgs-tts-3", "Higgs TTS 3 4B", "speech",
          "bosonai/higgs-tts-3-4b", "higgs-tts-3-4b", 9.32, "Boson Higgs research license", commercial=False,
          gpu=Need(12, 10, "docs/GENERATION_PLAN.md 1.1 (about 9 GB in bfloat16)", est=True),
          cpu=Need(20, 0, "the 9 GB of bfloat16 weights in float32 (--cpu)", est=True),
          server="generate", args="--higgs {d}", cpu_args="--cpu", model_id="higgs-tts-3",
          notes=["cloning a voice needs its speaker's consent"]),
    Model("ace-step-1.5", "ACE-Step 1.5 turbo + 5 Hz planner LM", "music",
          "ACE-Step/Ace-Step1.5", "ace-step-1.5", 10.10, "MIT",
          gpu=Need(14, 12, "the 10 GB of weights (DiT, planner LM 1.7B, Qwen3-Embedding 0.6B, VAE)", est=True),
          cpu=Need(24, 0, "the weights in float32 (--cpu)", est=True),
          server="generate", args="--acestep {d}", cpu_args="--cpu", model_id="ace-step-1.5"),
    Model("whisper-large-v3", "Whisper large-v3 (speech to text)", "asr",
          "openai/whisper-large-v3", "whisper-large-v3", 3.09, "Apache-2.0",
          files=["*.json", "*.txt", "model.safetensors"],
          gpu=Need(9, 5, "measured: the server after 5 min of speech, 4980 MiB of the card (nvidia-smi), "
                   "8.5 GiB of host at the peak (VmHWM)"),
          cpu=Need(16, 0, "measured: the --cpu server after 5 min of speech, 15.6 GiB at the peak (VmHWM)"),
          server="generate", args="--whisper {d}", cpu_args="--cpu", model_id="whisper-large-v3",
          notes=["POST /v1/audio/transcriptions and /v1/audio/translations (OpenAI's, multipart); "
                 "audio of any length (transformers' long-form)",
                 "5 min of Slovak talk: 13 s on a 3090, about 4.5 min on 12 CPU threads"]),

    # ---- 2D to stereo 3D (python -m server.generate, docs/STEREO_PLAN.md)
    Model("da3mono", "Depth Anything 3 Mono Large (photo to stereo)", "stereo",
          "depth-anything/DA3MONO-LARGE", "DA3MONO-LARGE", 1.34, "Apache-2.0",
          files=["*.json", "*.md", "model.safetensors"],
          gpu=Need(3, 3, "measured: the server, 2.16 GB of the card (RESIDENCY's load) and the warp's 0.1-0.4 GB; "
                   "host: the 1.34 GB of weights and 0.56 GiB of a 504 program's buffers", est=True),
          cpu=Need(3, 0, "the 1.34 GB of weights and 0.56 GiB of a 504 program's buffers", est=True),
          server="generate", args="--stereo-da3 {d}", cpu_args="--cpu", model_id="da3mono",
          notes=["POST /v1/images/stereo: a photo to side-by-side (_LR), half SBS, over-under or anaglyph",
                 "depth 0.12 s at 504 on a 3090; a photo to a stereo JPEG in about 1-3 s"]),
    Model("moge-2", "MoGe-2 ViT-L normal (photo to stereo, metric depth)", "stereo",
          "Ruicheng/moge-2-vitl-normal", "moge-2-vitl-normal", 1.32, "MIT",
          status="manual", why="model.pt is converted once with torch: scripts/pt_to_safetensors.py "
                               "DIR/model.pt (model.safetensors and model.json beside it)",
          gpu=Need(4, 4, "measured: the server, 2.95 GB of the card (RESIDENCY's load) and the warp's 0.1-0.4 GB; "
                   "host: the 1.32 GB of weights and 1.34 GiB of a 3600-token program's buffers", est=True),
          cpu=Need(4, 0, "the 1.32 GB of weights and 1.34 GiB of a 3600-token program's buffers", est=True),
          server="generate", args="--stereo-moge {d}", cpu_args="--cpu", model_id="moge-2",
          notes=["POST /v1/images/stereo (the default model); \"mode\": \"metric\" sets the parallax from the "
                 "depth in metres and the focal (a baseline in mm)",
                 "depth 0.94 s on a 3090 (about 70 s on 10 CPU threads)"]),
    Model("vda-small", "Video Depth Anything Small (video to stereo)", "stereo",
          "depth-anything/Video-Depth-Anything-Small", "Video-Depth-Anything-Small", 0.12, "Apache-2.0",
          status="manual", why="the .pth is converted once with torch: scripts/pt_to_safetensors.py "
                               "DIR/video_depth_anything_vits.pth (its .safetensors beside it)",
          gpu=Need(4, 4, "measured: the server, 3.41 GB of the card for a 32-frame window of 518 x 686 (RESIDENCY's "
                   "load), the preprocessing's 0.06 GB, the warp's 0.13 GB; host: 2.82 GiB of the window's "
                   "buffers", est=True),
          cpu=Need(4, 0, "2.82 GiB of a 32-frame window's buffers", est=True),
          server="generate", args="--stereo-vda {d}", cpu_args="--cpu", model_id="vda-small",
          notes=["POST /v1/videos/stereo (multipart): a video file to a stereo MP4 (HEVC by NVENC, the st3d box, "
                 "the audio kept), a job of /v1/videos",
                 "1440 x 1080 at about 4-5 frames a second on a 3090",
                 "VDA's Base and Large are CC-BY-NC-4.0: not supported"]),
    # ---- video frame interpolation (python -m server.generate, docs/VFI_PLAN.md)
    Model("rife-4.25", "Practical-RIFE 4.25 (video frame interpolation: 2x, 4x, any rate)", "interpolate",
          "hzwer/Practical-RIFE", "Practical-RIFE", 0.025, "MIT",
          status="manual", why="the weights are a zip on Google Drive (the README's v4.25 link), not a Hugging "
                               "Face download: unzip it into DIR, then convert its pickle once with torch "
                               "(weights_only): python scripts/pt_to_safetensors.py DIR/4.25/flownet.pkl",
          gpu=Need(6, 4, "measured: RESIDENCY's loads of the Head and IFNet programs (two Head programs and one IFNet a "
                   "size) 0.7 GB at 832 x 480, 1.7 GB at 1440 x 1080, 3.9 GB at 3328 x 1920 (scale 0.5); the card's peak "
                   "2.8 GiB for a server doing 1440 x 1080; host: the programs' buffers, 1.9 GB at 1080p, 4.4 GB at 4K"),
          cpu=Need(4, 0, "the programs' buffers: 0.9 GB at 720p, 1.9 GB at 1080p", est=True),
          server="generate", args="--rife {d}", cpu_args="--cpu", model_id="rife-4.25",
          notes=["POST /v1/videos/interpolate (multipart: a video file, or video_id of a completed job): x2 (default), "
                 "x4, or a target rate (fps); scene cuts not interpolated across; the audio copied",
                 "on a 3090: an output frame 40 ms at 720p, 81 ms at 1080p, 191 ms at 4K (scale 0.5) and each input frame's "
                 "Head 3-22 ms; a 1440 x 1080 clip at 29.97 doubled at about 15 frames a second end to end (NVENC)"]),
    # ---- the models that are not a plain download
    Model("seedvr2-3b", "SeedVR2-3B (one-step restoration and upscaling of images and video)", "upscale",
          "ByteDance-Seed/SeedVR2-3B", "SeedVR2-3B", 14.6, "Apache-2.0",
          files=["seedvr2_ema_3b.pth", "ema_vae.pth", "pos_emb.pt", "neg_emb.pt", "README.md"],
          status="manual", why="the .pth checkpoints are converted once to safetensors with torch "
                               "(weights_only): python scripts/pt_to_safetensors.py DIR/seedvr2_ema_3b.pth DIR/ema_vae.pth DIR/pos_emb.pt (DIR: the download)",
          gpu=Need(40, 22, "measured (nvidia-smi, the card's peak): an image 1280 x 800 9.3 GiB, 2352 x 1760 "
                   "12.1 GiB; a video 832 x 480 x 17 14.8 GiB (the server), 1280 x 704 x 21 21.7 GiB; the host "
                   "keeps the DiT's F20 (8.5 GB) and the video VAE's causal caches (23 GB at 720p)", est=True),
          cpu=Need(60, 0, "the DiT in float32 (13.6 GB, mapped, and its packed copy) and the video VAE's caches",
                   est=True),
          server="generate", args="--seedvr2 {d}", cpu_args="--cpu", model_id="seedvr2-3b",
          notes=["POST /v1/images/upscale (x2 by default, at most 2048 x 2048 of output) and POST "
                 "/v1/videos/upscale jobs (at most 1280 x 720 and 121 frames on a 24 GB GPU)",
                 "on a 3090: a 1280 x 800 image about 14 s, 2352 x 1760 about 40 s, 832 x 480 x 17 about 58 s, "
                 "1280 x 704 x 21 about 2 min"]),
    Model("seedvr2-7b", "SeedVR2-7B (one-step restoration and upscaling, the larger)", "upscale",
          "ByteDance-Seed/SeedVR2-7B", "SeedVR2-7B", 33.97, "Apache-2.0",
          files=["seedvr2_ema_7b.pth", "ema_vae.pth", "README.md"],
          status="manual", why="the .pth checkpoints are converted once to safetensors with torch (weights_only), "
                               "with the 3B's text embedding (the 7B's repository has none): python "
                               "scripts/pt_to_safetensors.py DIR/seedvr2_ema_7b.pth DIR/ema_vae.pth "
                               "3B_DIR/pos_emb.pt --out DIR",
          gpu=Need(24, 22, "measured: the DiT's blocks streamed (F20, 20.6 GB of host); the card's peak 4.1 GiB "
                   "at 1184 x 880, 12.1 GiB at 2352 x 1760 (the VAE), 21.7 GiB at 1280 x 704 x 21 (the VAE's "
                   "caches); 20.6-23.1 GiB of host at the peak (VmHWM)"),
          cpu=Need(72, 0, "the DiT in float32 (33 GB, mapped, and its packed copy)", est=True),
          server="generate", args="--seedvr2-7b {d}", cpu_args="--cpu", model_id="seedvr2-7b",
          notes=["the same routes as seedvr2-3b; one SeedVR2 model loaded at a time (a request of the other "
                 "loads it: the 7B about 4 min from an HDD)",
                 "on a 3090: a 1184 x 880 image about 10 s, 2352 x 1760 about 42 s, 1280 x 704 x 21 about 2 min"]),
    Model("music-embed", "MuQ-MuLan + CLAP (music embeddings)", "embed",
          "OpenMuQ/MuQ-MuLan-large", "music", 2.65, "CC-BY-NC-4.0 (MuQ-MuLan)", commercial=False,
          status="manual", why="the weights are converted with torch: scripts/convert_music.py "
                               "(docs/MUSIC_EMBED_PLAN.md), from MuQ-MuLan and the original LAION CLAP checkpoint",
          gpu=Need(8, 4, "the 3.4 GB of converted weights", est=True),
          cpu=Need(8, 0, "the 3.4 GB of converted weights", est=True),
          server="embed", args="--music {d}", cpu_args="--music-device cpu", model_id="music"),
]


def by_id(mid):
    for m in MODELS:
        if m.id == mid:
            return m
    return None

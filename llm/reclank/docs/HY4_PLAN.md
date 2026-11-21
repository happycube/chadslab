# Hy4-flash in reclank

tencent/Hy4-flash (model_type hy_v4_flash), from AngelSlim's GGUF build
`Hy4-flash-Q4_K_M` (AngelSlim/Hy4-flash-GGUF at ecd803c, two parts, 156.8
GiB, in ~/models/Hy4-flash-GGUF on the NVMe; the first download in
/space/models/Hy4-flash-GGUF, on the HDD). The source of truth is the graph the
files were made for: llama.cpp PR 32517 (`src/models/hy-v4-flash.cpp`, the
branch in /home/cpage/src/llama.cpp-hy4, built for the CPU in build-cpu). The
base repo's config.json, chat template and tokenizer.json (d88c9df) are in
~/models/Hy4-flash-ref.

## 1. The model

Every fact here is from the GGUF header or the PR's graph.

- 42 layers (block 42 is the MTP block, BF16), hidden 3072, vocab 120832,
  context to 1M. RMS eps 1e-5.
- **Two kinds of layer** over one MLA geometry (q rank 1024, kv rank 512,
  heads of 192 nope + 64 rope keys, 256 values; the latent 512 + the rope 64
  is the only cache, 576 floats a token a layer):
  - sparse (layers 0, 1, 5, 9, ..., 41: 11 + layer 0): 32 heads, rope base
    1e7, an indexer (16 heads of 128; keys pooled by 4, a gate and an ape
    softmax over the 4; the top 511 pools + the open tail: 2048 keys);
  - window (the other 30): 64 heads, rope base 1e4, a window of 512 (a key
    is seen while q - k < 512).
  - The rope is ggml NORM (pairs 2i, 2i + 1) over the last 64 of q and k.
  - q: rmsnorm(q_a x) then q_b; kv: kv_a_mqa x = latent 512 | k_pe 64; the
    latent rmsnormed; q_nope through each head's k_b (192 -> 512); scores
    (q_abs . latent + q_pe . k_pe) / 16; one learned sink logit a head in the
    softmax; the output latent through each head's v_b (512 -> 256), times
    sigmoid(attn_gate x) (each value), then attn_output, then an RMSNorm
    (post_attention_norm, a sandwich norm).
- **Hyper-connections**, 4 streams (no Sinkhorn, no comb: each stream keeps
  its own residual). A sublayer: flat = rmsnorm(the 4 streams, 12288);
  mixes = hc_fn flat (8); pre = sigmoid(mixes[:4] scale[0] + base[:4]) +
  1e-6; post = 2 sigmoid(mixes[4:] scale[1] + base[4:]) + 1e-6; the input is
  sum pre_i x_i; then x_i += post_i y. The head: pre from its own fn (4),
  the sum, output_norm, then the BF16 head (untied; the embedding is Q8_0).
- **MoE** (layers 1-41; layer 0 a dense SwiGLU of 13824): router f32 over
  512 experts, sigmoid, top 16 by sigmoid + exp_probs_b, the weights the
  sigmoids normalized, x 3.998. The routed experts run in a latent of 1536:
  ffn_routed_down (3072 -> 1536) before, ffn_routed_up after (on the sum).
  An expert: gate, up 1536 -> 1536, SwiGLU clamped at 10
  (silu(min(g, 10)) clamp(u, -10, 10)), down 1536 -> 1536. One shared
  expert at full width (3072 -> 1536 -> 3072), not clamped. Then an RMSNorm
  (post_ffw_norm).
- **Engram** at layers 1, 11, 21, 31, into the streams before the attention:
  2- and 3-grams of the token map's ids (engram.token_map; pad 120002 before
  the start), 8 heads each: rolling XOR of id x multiplier (uint64), mod the
  head's prime, plus its offset, a row of 96 in one table (part 2 of the
  file). Each row rmsnormed (eps 1.19e-7) x lookup_norm; engram_kv (1536 ->
  5 x 3072, with a bias): 4 keys and a value; gate_i = sigmoid(sign(d)
  sqrt(max(|d|, 1e-6))), d = sum(rms(x_i) rms(key_i) engram_gate_i) /
  sqrt(3072); x_i += rms(value) pre_gamma (gate_i + hc_scale_i).

## 2. The file

| part | form | |
|---|---|---|
| routed experts, 41 layers x 512 | gate, up Q4_K; down Q6_K (19 layers) or Q4_K (22) | the most of part 1 |
| Engram table | one tensor, part 2 | 59.0 GiB |
| attention, shared expert, latent down/up, indexer, engram_kv | Q8_0 | |
| embedding | Q8_0 | |
| head | BF16 | 0.74 GB |
| router, hc fn, indexer proj, norms, sinks, biases | F32 | |
| MTP block (42) | BF16 | --mtp N (its k_b, v_b to Q8_0) |

## 3. Phases

- **H0** (done): the download; the PR built for the CPU (llama-simple,
  llama-tokenize, llama-eval-callback); a reference tool over libllama
  (all logits of a prompt and greedy tokens); the header facts above.
- **H1** (done): the tokenizer (formats/gguf `_BPE_PRE["hy_v4"]`: three isolated
  splits in turn; models/qwen/tokenizer splitter of a tuple of patterns) and
  the chat template (the file's: `<｜hy_start:6124c78e｜>role<｜hy_middle…｜>`
  … `<｜hy_end…｜>`, reasoning_effort, `<think:6124c78e>`). Done: the ids of
  tokenizers on 8 texts.
- **H2** (done): the reference forward on the CPU (models/hy4/model.py: the
  file's rows through cops.kq_linear, NumPy for the rest), full attention
  below 2048 tokens; against llama.cpp's logits.
- **H3** (first form done): the GPU: dense, attention and hot experts on the
  3090, the rest of the experts and the Engram table on the host; programs as
  GLM-5.3's.
- **H4** (done): the indexer (contexts past 2048).
- **H5** (done): the engine and the server (chat, thinking, tools, the catalog).
- **H6** (done): the MTP block (speculative decoding; opt-in, --mtp N).
- **H7** (first pass done): the decode speed (the weightkeeper, the serial path of a step).
- Later: the vision tower (mmproj).

## 4. Status

**The Engram table** is ggml's new F8_E4M3 (type 43: an OCP E4M3 code a
value, no scale; 96 x 660006416, the whole of part 2). formats/gguf reads it
(F8_E4M3); the rows decode through E4M3_VALUES.

**H2, the reference forward** (models/hy4/model.py) against llama.cpp's CPU
(the reference tool: scripts/hy4_ref.cpp over libllama of the PR; n_ctx
4096, ubatch 512, 48 threads), a chat prompt of 38 tokens (no_think, "What
is 17 * 23?"):

| | KL mean | KL max | top-1 |
|---|---|---|---|
| llama.cpp batch vs llama.cpp one token at a time | 0.052 | 0.57 | 37/38 |
| ours batch vs llama.cpp batch | 0.040 | 0.32 | 36/38 |
| ours one at a time vs llama.cpp batch | 0.030 | 0.46 | 35/38 |
| ours batch vs ours one at a time | 0.027 | 0.24 | |

Greedy: the same 8 tokens ("391", the end of the turn, ...). The model is
that sensitive to the rounding of the activations (int8 x in the Q8_0 and
K-quant products, the router's top 16 of 512 by near ties): llama.cpp's own
two paths differ more than ours does from either. The worst position (26) is
the same in each pair.

A prompt of 457 tokens (the start of README.md, "Summarize this in two
sentences"): llama.cpp against itself (batch, one at a time) KL mean 0.183,
max 18.8, top-1 402/457; ours against its batch 0.207, max 20, 402/457;
against its one at a time 0.174, 402/457. The worst positions are in the
user's text, where both are sure of a wrong next token and differ (430:
llama.cpp " models" 0.95, ours " experimental" 1.00, the text " bench"):
near ties that the rounding flips, not a fault of either. Greedy: the same
11 tokens ("reclank is an experimental, non-product LLM runtime built
with"), then a near tie.

scripts/hy4_ref.cpp is the reference tool, scripts/check_hy4.py the check.

The reference forward: 21 s for the 38-token prompt, 5.4 s a token (NumPy
attention, an expert at a time).

**H3, the GPU** (models/hy4/program.py compile_hy4_step, models/hy4/gpu.py Hy4GPU on the machinery
of Qwen3.8 and GLM-5.3: the hot experts and HotCache, the cold experts on the CPU, the mixed groups,
the head). The experts run on the latent of 1536 (cfg.moe_hidden, gpu35.moe_hidden); the shared
expert, routed_down and routed_up are the program's. New records (kernels/hy4/hy4.cu): HY_HC_PRE and
HY_HC_POST (the 4 streams), HY_KV (the latent and the rope key into a float16 cache of 576 a token
and layer), HY_ATTN (the absorbed MLA: keys of 576, values the 512 latent, the sink, the window; a
step split over its keys and joined, a prompt group on the tensor cores, 64 rows of heads a block:
two queries of the 32-head layers), Q8_GLINEAR (each head's k_b and v_b in Q8_0 as stored),
HY_ENGRAM_ROWS and HY_ENGRAM (Engram's rows gathered on the host, 6 KB a token). The cold experts of
the CPU take the clamped SwiGLU (kq_moe_body act bit 512, new for the K-quant bodies).

Each record against the reference on real rows (scripts/check_hy4_ops.py): the streams -128 to -155
dB, the cache -74 dB (float16), the attention -71 to -84 dB (prompt) and -133 to -141 dB (steps),
Engram -141 dB; k_b and v_b -49 to -52 dB (the reference's int8 x of its Q8_0 products: the GPU's x
is float32).

The whole model (scripts/check_hy4_gpu.py, 61 hot experts a layer, OMP_NUM_THREADS=1,
RECLANK_GPU_CPU_THREADS=40):

| | prompt rows: KL mean against llama.cpp batch | greedy | KL of the steps |
|---|---|---|---|
| 38 tokens | 0.028 (llama.cpp's two paths: 0.052) | 8/8 | 0.012 |
| 457 tokens | 0.197 (llama.cpp's two paths: 0.183) | 24/24 | 0.004 |

The reference forward matched llama.cpp's greedy tokens for 11 of the 457-token prompt's; the GPU
for all 24. A first form: a step 58 to 68 ms (15 to 17 tok/s), the prompt of 457 tokens 8.2 s
(no parts, no profile of the experts, the default team).

Two faults on the way: the rope tables in the cache's state (a fresh cache is zeroed on the GPU,
not copied: they are constants of the programs now), and a shared logit for the machinery without
its shared expert (GP_MOE_COMBINE added a row of de no record wrote: the steps' rows form).

**H4, the indexer** (llama.cpp's build_kpool_select and llama-memory-idx-iswa's pools). A sparse
layer's token: its key (indexer.attn_k, RMSNorm) gives a value and a gate (the compressor's value
and gate, square at 128); a group of 4 positions [4g, 4g + 3], once complete, pools to the sum of its
values weighted by the softmax over the 4 of gate + ape (each column apart), RMS-normed, the last 64
turned at position 4g. A token at p scores the groups before its own (g < p / 4): the sum over 16
heads of relu(q . pooled) weight (q: indexer.attn_q_b of the q latent, turned at p; the weight
indexer.proj x / sqrt(2048)), keeps the best 511 and its own group up to p: 2048 keys at most. Below
512 groups every key (full causal attention, as before).

- The reference (Hy4Model.index_keep) and the GPU: HY_IDX_POOL (the value and gate rows into a cache,
  the pools of the run), HY_IDX_SCORE, DS_TOPK of GLM-5.3 (its count of pools from pos - 1: Hy4's
  pools end before the token's group), HY_EXPAND (the chosen pools' positions and the tail,
  ascending), and HY_ATTN over the chosen keys (operands 13 to 15; on the tensor cores one query a
  block). RECLANK_HY4_INDEXER=0: every key.
- Below 2048 tokens the same bits as without it (12 layers, the hot experts fixed: 96 of 96 arrays the
  same; with the hot experts planned from the free memory, 50 MB less of it moved them: another
  order of the sums).
- A prompt of 3000 tokens (the docs, scripts/bench_hy4.py text_ids) against llama.cpp, the last 1000
  rows (the indexer at work): KL mean 0.097 (full attention: 0.167), top-1 901/1000; greedy 7/16
  (full attention 3/16). The reference forward with its indexer, all 3000 rows: KL mean 0.142, top-1
  2719/3000, greedy 3/8 (6754 s on the CPU).

**H5, the server** (models/hy4/engine.py, models/hy4/chat.py): the Qwen engine (contexts, the decode
loop, the think guard) on Hy4GPU with the file's template: reasoning_effort no_think, high (default)
or max; the tool calls of its XML form (<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value>),
the arguments typed by the tools' schemas; Engram's last tokens kept with each context (ple_ids).
Checked: thinking and no_think, a tool call and the answer to its result (272 of 306 prompt tokens
from the cache), streaming. The catalog: hy4-flash. Defaults of generation_config.json (temperature
0.9). The server takes 23.4 GB of a 24 GB card (hot experts in the rest) and 98 GB resident on the
host, the file's pages besides.

**H6, the MTP block** (blk.42, llama.cpp's graph_mtp; scripts/check_hy4_mtp.py). Row j: the token at
j and h, the head's input (output_norm's) of the model at j - 1; eh_proj of [enorm(embedding),
hnorm(h)] (here two halves: two products and an add), then a sparse layer on a plain residual (no
hyper-connections): attn_norm, the attention with its indexer and its own cache (Hy4MTPCache: lat,
ivg, pooled of layer 42), + residual; ffn_norm, the latent MoE (BF16 experts, clamped), post_ffw_norm,
+ residual; shared_head_norm: the head's input, and the h of a chained draft. Its draft predicts the
token at j + 1. Its k_b and v_b go to Q8_0 (Q8_GLINEAR), the rest stays BF16; its experts have a store
of their own on the GPU (0.5 GB, the rest on the CPU). Hy4GPU: mtp, mtp_rows, streams (the head's
inputs), verify groups (groups that do not move cache.n) and commit (cache.n, Engram's history,
HotCache's scores): QwenEngine's MTP decode as is.

- The GPU block against the reference's (Hy4Model.mtp), the 38 rows of p1: KL mean 0.044, top-1 38/38.
- Greedy: the drafts kept 81% (1 draft a round), 70% (2), 52% (3). The tokens are those of the plain
  decode up to the first near tie: a group's rows and a step's differ by the rounding of the kernels
  (about 1% in a layer's MoE output by layer 5), and a row whose 16th and 17th experts are near
  (sigmoid scores plus the bias over 512) may take the other; that happens to groups of any size, and
  the plain decode itself changes there with the hot experts (two runs differed at a margin of 0.149).
- No faster yet: a verify group of 2 took 80 ms against a step's 49 (the cold experts are each token's
  own: 55 to 60 hot of 512 a layer), so the server ran 21.7 to 22.5 tok/s with --mtp 1 (58 to 88% kept)
  against 22.5 to 23.0 without, 400 tokens each of three prompts. Off by default; it pays when a token
  costs less on the CPU (more hot experts, a cheaper cold path).

**H7, the decode speed** (a prompt of 1000 tokens, 2 x Xeon 8268, the RTX 3090, 61 hot experts a layer,
RECLANK_GPU_CPU_THREADS=40; scratch hy4_cold.py: the ms of a step after 128 warm steps).

- The weightkeeper (scripts/weightkeeper.py MODEL --copies both): the experts whole on each node (128 GB
  a node with the Engram table's rows, which it splits), page-locked for the copies of HotCache;
  Hy4Prog opens keep.KeptGGUF when one holds the file, and each thread of the cold experts reads its
  node's copy. A step 49.2 -> 39.7 ms, the prompt 105 -> 167 tok/s.
- A step is serial: for each MoE layer the GPU's part (the attention, the dense products, the router:
  about 410 us), then the CPU's cold experts (about 430) while the GPU runs the hot ones (80) and waits
  (k_await). The task log of the runner (rc_gpu_task_log) gives both sides.
- The GPU's part: HY_HC_PRE in parts (k_hy_hc_part, 48 blocks, then the sums: 4.6 -> 0.8 ms a step);
  the shared expert while the CPU runs the cold experts (_moe_split's side: -1.2 ms); Q8_GLINEAR (k_b,
  v_b) four values a lane (k_q8g_gemv4: -0.75 ms); HOT_SPLIT with a warp (-0.25 ms). The serial part of
  a layer 414 -> 361 us (median). The large Q8 products ran at 770 to 820 GB/s already. k_q8g_gemv4 and
  the parts of HY_HC_PRE sum in a new order: check_hy4_ops gives the same dB for k_b and v_b; the steps'
  KL on p1 0.004 -> 0.039 (8 steps; a near tie, as the reference's own 0.486 / 0.477 at p2's step 12).
- The CPU's part: this tier (AVX-512 VNNI) reads Q4_K a row at a time (kq_dot_q45k) and had no
  prefetch; RECLANK_KQ_PF_Q4K (2048 bytes ahead): one thread 4.7 -> 5.7 GB/s, a layer's cold experts
  417 -> about 330 us.
- A step 35.1 -> 31 ms (32 tok/s).
- Groups (MTP's verify groups): kq_moe_small_body's dynamic split took a task at a time (every thread of
  both sockets on the counter of the same expert) in scattered ranges; a group of 2 took 140 to 230 ms.
  Ranges of 8 tasks, and the static split of a step for groups of up to 4 (RECLANK_MOE_STATIC_T): a
  group of 2 55 ms, of 4 the same order. --mtp 1: p1 38.5 tok/s against 30.5 plain (96% kept); p2 26.8
  against 28.5 (84%; its time has the MTP block over the prompt, 0.65 s, at the first draft). The split
  is every model's for groups of up to 4 tokens on the CPU (the same bits); the others' MTP not timed
  again.

- The router's top 16 of 512 by warps (14.2 -> 7.6 us a layer), k_hy_attn's loops unrolled (24.2 ->
  21.7): the same bits.
- The MTP block over a prompt: the rows before the last into its cache alone (Hy4GPU.mtp_cache: its
  attention, no MoE; the BF16 experts of the block are mostly on the CPU, and no draft reads those rows'
  outputs), the last row whole. p2's MTP decode 26.8 -> 32.0 tok/s (plain 29.5), p1's 38.5 -> 40.1
  (plain 32.2). The server, 400 tokens of each of three prompts: --mtp 1 33.8 to 35.4 tok/s (71 to 83%
  kept), without 30.9 to 31.5.
- Tried, no gain: rms_norm's loops unrolled (7 us a row of 3072 on one block: the order of its sums
  keeps it there), the combine's loads of the CPU's rows issued together (19 us: PCIe), the static split
  with stealing between the threads of a node (each call's last thread was late mid-chunk, a different
  thread each time). The GPU's free memory in a step: 0.83 GB (the programs of the prompt keep 4.5 GB),
  so no more hot experts.

- A branch in a GPU program's graph (record flags F_SIDE, F_JOIN; runtime/runner.cu gg_launch): the
  attention's chain of small kernels (q_a .. v_b) on a branch of the highest priority, attn_gate beside
  it on the stream in a grid of 4 blocks an SM (so the branch finds room on the SMs). The attention of a
  layer (hc_pre to SIGMUL) 173.6 -> 150.6 us; the same bits. Not the MTP block (its BF16 products use
  scratches the branch does not have of its own).
- The CPU's cold experts of a step (one token): every pair reads the token's int8 x (no copy each), the
  down tasks write the rows straight into out (no moe_rows and its barriers): a layer's CPU task 343 ->
  305 us. The same kernel standalone (kq_calib_nodes, 9 cold experts, 40 threads) runs 4.6 GB/s a
  thread, in the step 4.3: the rest of a call is the threads' waits (the last of an expert's 4 or so
  threads, late by tens of us, a different one each call). Tried, worse: each thread's share of every
  expert (an expert then waits for the last of 20 threads).
- The CPUs: CPU 0 is the system's (RECLANK_OS_CPU: reserved), the runner (the GPU's communication: its
  signals, the tasks' flags) on the next CPU of the GPU's node and team thread 0 there
  (RECLANK_TEAM_MAIN0), the copy worker on the node's last; the GPU's interrupts go to CPU 11. On CPU 0
  the runner took 23-32 preemptions a second (a step 31 -> 37 ms), on CPU 1 about 2.
- The machine: automatic NUMA balancing is on (kernel.numa_balancing=1: about 155 hinting faults a
  second in a decode, a few migrations) and the free memory is 8-10 GB a node (the page cache of the
  model's files beside the weightkeeper's 245 GB); some runs then had CPU tasks of 1-3 ms (p99 1-2 ms
  against 0.55 earlier) and steps of 37-40 ms. The placements of the model's memory are explicit, so
  numa_balancing=0 should cost nothing (root; not tried).

Open: the decode's spread between runs (above); the GPU's part of a layer (about 330 us); the prefill
of 4000 tokens at 77-79 tok/s (1000: 167); the vision tower.


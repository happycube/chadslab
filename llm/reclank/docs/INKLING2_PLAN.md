# Inkling 2 Mini in reclank

thinkingmachines/Inkling-2-Mini (model_type inkling2_loop; HF repo at ed40e7d, released
2026-11-20), in ~/models/Inkling-2-Mini on the NVMe (19.5 GB + the drafter 0.64 GB; SHA-256
of the safetensors, tokenizer.json and the tiktoken file checked against the repo's LFS
oids; the download log in /space/models/Inkling-2-Mini.download.log).

The sources of truth, copied to ~/models/Inkling-2-Mini-ref:

| Source | Commit | What it gives |
|---|---|---|
| transformers PR 51050 "Add Inkling2 Mini" (open), transformers-pr51050/ | 6173a2f6 | the model (modeling_inkling2_loop.py, the generated file: everything expanded), the checkpoint names (conversion_mapping.py) and the dequantization of the experts (core_model_loading.py Inkling2LoopDequantizeExperts) |
| SGLang main, sglang/ | 8171e9a4 | the drafter (inkling2_mtp.py on dspark.py and dflash.py; ops_inkling2_mtp.py: rnn_inputs, rnn_gates, mix_rmsnorm) and the serving arithmetic of the experts (inkling_common/inkling2_moe.py: NVFP4 x NVFP4, the static L2 activation scale) |

HF has no drafter. SGLang main has Inkling 2 Small (48 layers, no loop) and the drafter,
but not the loop of Mini. The model below is the HF file's.

## 1. The model

- **24 layers of weights, 48 layer visits.** Layers 6-17 (the core) run 3 times with shared
  weights: 0-5, then 6-17 three times, then 18-23. Hidden 2304, vocab 201024 (the unembed's
  first 200058 rows are real; the rest are padding), RMS eps 1e-6, context to 1M. The
  embedding is followed by an RMSNorm (embed_norm). Logits get a softcap of 30.
- **Attention.** Layers 5, 11, 17 and 23 are full; the other 20 use a sliding window of 1024
  (a key is seen while q - k < 1024). 24 query heads and 8 KV heads of 128 (GQA 3), no
  biases, **no RoPE**. Positions enter through four things:
  - *A relative bias*: r = wr x (24 heads x 16), scaled by a learned [24, 16] and L2-clipped
    to 8. For key distance d = q - k in [0, 1024), bias = r · proj[:, d] (proj is [16, 1024]);
    beyond 1024 the bias is 0. Full layers therefore have no position signal past 1024.
  - *Log scaling* (full layers only) of q and of r:
    tau = 1 + 0.1 ln(max((pos + 1) / 8192, 1)).
  - *Short convolutions* on k and v (below).
  - *A sink*: one logit per head per token (sink_proj x, [24]) with a zero value, added to
    the softmax.

  The rest of the attention:
  - q = wq x, times a learned [24, 128], L2-clipped to 22.627 (sqrt 512).
  - k = wk x, then the conv, then an L2 clip to 22.627 (no scale).
  - v = wv x, then the conv, then an RMSNorm of each head without weights.
  - Scores are scaled by 1/sqrt(128). The output is times sigmoid(gate_attn x) (each value),
    then wo.
- **Short convolutions**, kernel 4, causal and depthwise, out = (conv + x) / sqrt(5):
  - on k and on v of the sliding layers (1024 channels);
  - after the attention and after the MoE of every layer (2304 channels).

  The full layers' k and v convolution is *dynamic*: the taps are static_w [4, 1024] plus
  weight_proj x (8 heads x 4 taps, one per KV head), out = (sum + x) / sqrt(9).
- **Block attention residuals** in place of a plain residual. A block is 6 layers.
  - The block states are: the embedding, then the summed outputs of each finished block.
    The *partial* is the running sum of the current block; at a block's first layer the
    partial restarts at that layer's output.
  - The input of the attention is a softmax-weighted mix over the RMS-normalized block
    states and partial, with a learned query, dot / sqrt(2304). The mix is over the
    normalized values; 1 query, or 3 (q, k, v) in the full layers, each with its own
    q/k/v_input_norm. The MoE's input is the same with its own query.
  - The output is the same over all the blocks (final_input), then norm, then the unembed.
- **The loop's messages.** Passes 2 and 3 restart from the states entering layer 6. Each core
  layer gets 4 messages (q, k, v, MLP) by attention residual over the previous pass's last
  two block states (learned queries [12, 4, 2304]). A message gate (rank 64) mixes each one
  in: g = down(cat(rms(h), rms(m))), out = (1 - tanh(F g)) h + tanh(G g) m. F and G are
  float32 compute. In the sliding core layers the gate goes before input_layernorm; in the
  full core layers, on each of q/k/v's mixes; the MLP message goes after the MoE's mix.
- **The cache** has one slot per visit: 48 sets of K/V and 4 conv states each (k, v, post-attn,
  post-MoE). Only the 8 full visits (5, 11 x3, 17 x3, 23) grow with the context: 32 KB a
  token in BF16. The 40 sliding visits hold 1024 tokens each (160 MB).
- **MoE** (all 24 layers, no shared expert): 128 experts of inner 1152, top 8.
  - The router runs in float32: sigmoid scores; the top 8 by score + bias; the weights are
    the scores normalized to sum 1, times 8.
  - The activation is softcap(g, 4) · sigmoid(g) · softcap(u, 25). This is not SiLU: the
    linear factor of the gate is 4 tanh(g / 4).
  - The experts' sum is float32.
  - In the file, w13's rows interleave gate and up (even = gate).
- **Positions:** they enter only through log scaling and the relative distances.
- **Tokenizer:** byte-level BPE (an o200k-style split regex; 60 added tokens; tokenizer.json),
  so QwenTokenizer should take it.
- **Chat template:** roles are `<|message_user|>` etc. and parts are `<|content_text|>`,
  `<|content_thinking|>`, `<|content_invoke_tool_json|>`, closed by `<|end_message|>`. The
  answer ends with `<|content_model_end_sampling|>` (eos 200006). A system part
  "Thinking effort level: x" (none 0 ... max 0.99, default 0.9) goes before the first
  non-system message. Tool calls are JSON with sorted keys; images are
  `<|content_image|><|unused_200054|>`.
- **Vision:** a 23-layer ViT of 1024 (Inkling 2 Small's: patch 20, temporal 2, axial RoPE,
  a merger of 2 x 2 to 4096 then 2304); 0.9 GB BF16.
- **The drafter** (mtp.safetensors, BF16, DSpark/DFlash style; SGLang inkling2_mtp.py):
  - 3 dense layers of 2304 (24 x 128 heads, 8 KV heads, RoPE 1e6; layers 0 and 2 have a
    window of 1024; SwiGLU 9216), block 8 (7 drafts).
  - The input is the anchor token's embedding and then mask_embed.
  - Context K/V come from k/v_proj_ctx of a mix of 4 target features. The features are the
    stream entering visits 5, 23, 41, plus the final normed state (48). Each layer mixes
    them with its own softmax(fuse_weight) row, then dflare_norm.
  - A Markov RNN head of rank 256: rnn_proj over [state, prev embedding (markov_w1), hidden,
    f_rnn], then hidden_out, folded into the unembed: fold = unembed @ hidden_out, computed in
    float64 once.

## 2. The file

| Part | Stored | Size |
|---|---|---|
| Experts, layers 0-19 | NVFP4: U8 codes (2 a byte, low nibble = even column), F8_E4M3 scale for each 16, F32 amax [128] and outer_scale_denominator [1] (the expert factor amax / denominator) | 11.5 GB |
| Experts, layers 20-23 | MXFP8: F8_E4M3 values, U8 E8M0 scale for each 32 (w = v · 2^(s - 127)) | 4.2 GB |
| Attention wq, gate_attn [3072, 2304], wo [2304, 3072], wk, wv [1024, 2304], wr [384, 2304], sink [24, 2304]; router [128, 2304] | BF16 | 1.3 GB |
| embed, unembed [201024, 2304] | BF16, untied | 2 x 0.93 GB |
| Message gates (12 layers x 4: down [64, 4608], forget and gain [2304, 64]); the conv weights; norms; clip scales; rel proj | BF16 | 0.1 GB |
| attn_res queries (attn_queries.i is layer i + 1's; [3, 2304] for the full layers), mlp queries, output query, the two message query tensors [24, 2304] | F32 | |
| Vision | BF16 | 0.9 GB |

hf_quant_config.json says the checkpoint was trained quantization-aware:
- NVFP4 experts with NVFP4 activations (per-token amax, E4M3 scales, scale rule
  "fouroversix_mae");
- MXFP8 experts with MXFP8 activations.

The HF reference dequantizes the weights only (A16). SGLang runs NVFP4 x NVFP4 (A4), with a
static per-expert L2 activation scale of 6 · 448 / (4 · 25 · 8).

## 3. On the 3090

Everything fits on the GPU. No experts are needed on the CPU.

| On the GPU | GB |
|---|---|
| Experts (as stored: KQ_NVX and KQ_MXF8) | 15.7 |
| Attention, router, gates in BF12 | 1.0 |
| Unembed in BF12 (200058 rows) | 0.71 |
| Drafter in BF12, plus its fold | 0.5 |
| Programs, scratch, context | ~2 |
| K/V at 32 KB a token (BF16) | ~3.5: about 100K tokens |

The embedding stays on the host (rows copied per token). Vision loads only for a prompt
with an image.

Bytes read per decode token:
- experts: 44 NVFP4 visits x 8 x 4.48 MB, plus 4 MXFP8 visits x 8 x 8.2 MB = 1.84 GB;
- attention, 48 visits: 2.61 GB in BF16 or 2.0 in BF12;
- gates: 0.11 or 0.09 GB;
- unembed: 0.92 or 0.71 GB.

That is 5.5 GB in BF16 against 4.6 in BF12, a ceiling of about 155 against 185 tokens/s. The
48 visits also mean about 1000 records per token, so the step is a CUDA graph from the start,
with the small ops fused (the attention-residual mixes, gates, convs and clips).

**BF12 for every BF16 matrix that is read per token:**
- the attention matrices, router, message gates (all of them have cols % 32 == 0);
- the unembed (the long-head path) and the drafter's matrices and fold;
- vision too, if VRAM is short (it is compute-bound, so for memory only).

BF12 holds a BF16 matrix exactly except the values counted by kq_bf16_to_bf12's rep;
phase 2 reports those per matrix. The embedding and markov_w1 are only gathered, so they
stay BF16 on the host.

**BF12 and verify groups.** BF12's choice for 1 to 8 tokens gives a token in a verify group
other bits than a token alone on matrices of up to 4096 x 4096 (66a014f: one token on the CUDA
cores, the groups on the tensor cores). The owner kept it (2026-11-20). check_bf12_gpu now holds
the groups to the same bits among themselves (any length, any place). For the drafter, a verify
token can then differ from plain decode in a near tie: the answers of MTP on and off are not the
same bit for bit, on Inkling's matrices (3072 x 2304 etc.) too.

## 4. What reclank has, and what is new

**It has:**
- NVFP4 experts on the GPU, W4A16 (FP4-Local: KQ_NVX, k_kqh_nvx_a16), and the A4 prompt path;
- MXFP8 rows (KQ_MXF8, mxf8.cu) for linears;
- BF12 and bt;
- sliding-window plus full attention with sinks;
- logit softcap (Gemma);
- causal convs (LFM2's short conv, the GDN conv1d);
- the DSpark loop: DS V4.1's dspark.py and GLM's drafter program (block 8, taps, Markov
  head, verify/accept/restore);
- QwenTokenizer, programs with shared weights, mixed prompt groups.

**New:**
1. **Attention with a per-token relative bias.** At a step, a [24, 1024] table r @ proj per
   token, added by distance. In a prompt tile, the same table per query row, gathered by
   q - k. Also the sink logit per token, log scaling, and the L2 clips of q and k (fused into
   the q/k write).
2. **Dynamic conv** of the full layers' k and v (taps from weight_proj x), and conv states
   per visit.
3. **Block attention residuals:** a softmax over up to 6 normalized states per row, 1 or 3
   queries; the block states of a prompt group as [rows, blocks, 2304].
4. **Message gates and the message attention residual** (passes 2, 3).
5. **The MoE activation** softcap(g, 4) sigmoid(g) softcap(u, 25), in the NVFP4 and MXFP8
   expert kernels. Also an MXFP8 expert kernel: FP4-Local's MXFP8 was linears only.
6. **The program of 48 visits:** cache slots by visit, weights by layer.
7. **The drafter's differences from GLM's DSpark:**
   - context K/V from a separate projection, with k_norm_ctx and RoPE;
   - a per-layer softmax mix of 4 features;
   - f_rnn (a fifth mix with dflare_norm) staged per request;
   - the RNN head's inputs and gates (ops_inkling2_mtp.py).

## 5. Phases

0. **References.**
   - Install transformers at PR 51050's head (6173a2f6) in a venv of the scratchpad with this
     torch 2.11.
   - Dump logits and the 48 visits' hidden states for short prompts (the chat template,
     plain text, a 2000-token document so the window and the relative extent are crossed).
     Run on the CPU in float32 from the dequantized weights (about 53 GB in BF16 → 105 GB
     in float32: in float32 only layer by layer, or in BF16 with float32 accumulation; the
     PR's dtype is bfloat16).
   - Check the tokenizer and the template against tokenizer.json and chat_template.jinja.
1. **A NumPy reference** (scripts/inkling2_reference.py, as Hy4's) from the HF file, equal to
   the dump on the short prompts. It is the checker for long contexts (HF's eager attention is
   O(n²) in memory).
2. **The loader:**
   - names: model.llm.*; attn_queries.i goes to layer i + 1; the message queries are merged
     as in Inkling2LoopMergeMessageQueries;
   - the BF12 conversion with its rep counts;
   - NVFP4 to KQ_NVX with the expert factor;
   - MXFP8 to KQ_MXF8, with w13's interleave kept or split;
   - the unembed unpadded to 200058 rows.
3. **The step on the GPU** (t = 1): new kernels 1-6, a graph; KL against the reference over a
   chat answer. Decode in A16, as HF.
4. **Prompt groups:** the relative bias in the attention tiles, the convs over a group, the
   attention residuals per row, the expert groups (FP4-Local's, with the new activation).
   Then prefill speed.
5. **The server:**
   - the template with reasoning_effort;
   - thinking and text parts, tool calls `<|content_invoke_tool_json|>`, the stop token;
   - a start script (serve_lib.sh).
6. **The drafter:**
   - first check which visits target_layer_ids [5, 23, 41, 48] tap in Mini (SGLang's are
     layer inputs of the 48-layer Small, plus the final state); by acceptance, if no Mini
     serving code appears;
   - verify groups of 8 (§3: their bits among themselves).
7. **Vision:** the ViT, the merger, the image token; check against HF on the cat image of the
   docs.
8. **A4 for the NVFP4 experts** (the trained format, SGLang's): as an option, measured by KL
   against the A16 reference and by speed. The prompt rows first, as FP4-Local's A4 prefill.

## 6. Open questions

- **BF12's 1-8-token kernel choice** (§3): decided, kept as it is. Measured on the 3090,
  µs for 1 / 2 / 4 / 8 tokens:

  | Shape | Kept | All on CUDA cores | All on tensor cores |
  |---|---|---|---|
  | 4096 x 4096 | 43 / 54 / 54 / 56 | 44 / 54 / 95 / 184 | 51 / 52 / 52 / 55 |
  | 2048 x 2560 | 18 / 21 / 21 / 22 | 18 / 27 / 42 / 61 | 21 / 21 / 21 / 22 |
  | 1024 x 4096 | 15 / 22 / 22 / 23 | 15 / 19 / 30 / 49 | 21 / 22 / 22 / 23 |
- **Whether target_layer_ids count visits** (phase 6).
- **A4 or A16 for decode.** SGLang serves A4; it is the trained format, but on sm_86 it is
  emulated.
- **The varloop research checkpoint** (TML-d24-varloop-research: any number of passes) is the
  same architecture. Not planned.

## 7. Status

**Phase 0 (2026-11-20): done.**
- **The dumps:** scripts/inkling2_hf_dump.py (transformers 5.24.0.dev0 at PR 51050's head
  6173a2f6, torch 2.11 CPU, Python 3.13 venv; BF16, the CPU, 90 s to load, 74 GB peak), in
  ~/models/Inkling-2-Mini-ref/dumps:
  - chat: 26 tokens, then 48 greedy tokens of a thinking answer ("The user asks for one
    sentence explanation why the sky is usually blue. ... Rayleigh scattering ...");
  - text: 30 tokens;
  - doc: 2000 tokens of docs/*.md, 87 s.

  Each file has every position's logits (the doc's in float16), the embedding and 48 visits
  at the hpos positions (the doc: 0-15, 1016-1031 and the last 64), and the chat's gen,
  gen_logits and full_logits.
- **HF's own noise.** The cache path (generate) against one forward of ids + gen gives KL mean
  2.3e-3 and max 0.033, with the argmax agreeing on 46 of 48 tokens: that is BF16. HF also
  rounds each NVFP4 expert weight to BF16 after the float32 factor amax / denominator. So the
  HF dumps are the model's own forward to within BF16; the float32 NumPy reference of phase 1
  is the golden for the GPU.
- **The doc** (a check that the dump is sane): nll 1.536 over positions 0-1000 and 1.429 over
  1000-1999 (ppl 4.4, top-1 0.646): no loss past the window of 1024.
- **The tokenizer:** reclank's QwenTokenizer on tokenizer.json gives HF's ids on 16 texts
  (108,523 tokens: the docs, CJK, emoji, code, contractions, digits, and the special tokens
  written in text). The chat dump's ids are the golden of the template (phase 5).

**Phase 1 (2026-11-20): done.**
- **The reference:** reclank/models/inkling2/model.py (Inkling2Model), the HF file in float32
  NumPy. It holds the dense matrices (2.7 GB). The experts are decoded per visit from the
  file's bytes by one gather of a table of (scale byte, code byte), exact in float32, about
  45 ms an expert, and the last 16 GB of them are kept (RECLANK_INK_REF_CACHE_GB). The cache
  has a slot per visit, with K/V and conv states.
- **scripts/check_inkling2.py, against the HF dumps** (KL; HF is BF16):

  | Prompt | KL median | KL mean | KL max | Top-1 |
  |---|---|---|---|---|
  | text, 30 tokens, whole | 1.3e-3 | 2.2e-3 | 8.4e-3 | 30/30 |
  | chat, 26 tokens, whole | 7.5e-4 | 2.6e-2 | 0.45 | 25/26 |
  | chat, 48 steps one at a time through the cache | 5.2e-5 | 1.3e-3 | 0.031 | 44/48 |
  | doc, 2000 tokens, whole | 2.0e-3 | 5.5e-3 | 0.28 | 1942/2000 |
  | doc in 2 parts (1000 + 1000) | as whole | | | |

  - The hidden entries are within 2% (median) of HF's. HF's last entry is the final normed
    state, not layer 23's output.
  - The steps' 4 misses are near ties of HF's own top 2 (0.502/0.475, 0.512/0.488, ...).
  - The doc in 2 parts against the reference's own whole: KL mean 6.7e-8, top-1 2000/2000.
- **The far positions are HF's BF16 flipping expert choices at near ties.** HF's internals
  were hooked on the chat prompt. At position 19 (KL 0.45), layer 1 takes expert 112 where the
  reference takes 81 (scores 0.12203 and 0.12230); the other flips are at margins of 1e-5 to
  1.5e-3. Every other part (attention out, MoE in and out) is within BF16.
- **Ruled out:** rounding the experts to BF16 as HF does (RECLANK_INK_REF_EXPERT_BF16=1), and
  rounding the MoE input to BF16 (RECLANK_INK_REF_MOE_IN_BF16=1). Neither moves position 19.
- **The check's bound:** KL median below 5e-3, mean below 5e-2, top-1 90% or more against HF;
  the reference against itself (2 parts against whole) KL mean below 1e-4.
- **The golden of the GPU** (in the dumps): ref_text, ref_chat (with its 48 steps' logits) and
  ref_doc, the reference's float32 logits.

**Phase 2 (2026-11-20): done.**
- **The loader:** reclank/formats/inkling2_st.py (Inkling2Source), the checkpoint as a GGUF view
  (tensors, raw, dequant) for the machinery of the GPU:
  - each layer's w13 split by rows into ffn_gate_exps (even) and ffn_up_exps (odd), with
    ffn_down_exps: KQ_NVX for layers 0-19 (the expert's amax / denominator as the matrix's
    float32 scale), KQ_MXF8 for layers 20-23;
  - the attention's 7 matrices, the 48 message-gate matrices and the unembed (200058 rows):
    BF12 (RECLANK_INK_BF12=0: BF16);
  - the rest float32, with the message queries merged.
- **scripts/check_inkling2_st.py**, every tensor decoded from the view against the reference's
  float32:
  - all 3072 experts the same bits (NVFP4 and MXFP8);
  - 331 float32 tensors the same bits;
  - 313 BF12 matrices equal but for 47,301 values zeroed in all (the largest 1.5e-5; a few
    hundred a matrix, against maxima of 0.1-0.8; the unembed 18,356). These are values more
    than 15 binades under the largest of their group of 32.

**Phase 3 (2026-11-20): done.**
- **The records** (kernels/inkling/inkling.cu, all float32): INK_ATTN_RES, INK_RMSCAT,
  INK_GATE_MIX, INK_QR, INK_CONV (static and dynamic taps, the head's clip or norm, rows or the
  cache, the state with nreal) and INK_ATTN (the relative bias as a table of 1024 in shared memory,
  the sink, the window, GQA; an online softmax per warp). Also the MoE act bit 16 in moe_act
  (rc_gpu_set_moe_inkling). scripts/check_inkling2_ops.py, each record on the reference's own
  inputs: -128 to -148 dB at layers 0, 5, and 6 and 11 in pass 2.
- **The program:** reclank/models/inkling2/program.py (Inkling2Prog, Inkling2Cache,
  compile_inkling2_step) and gpu.py (Inkling2GPU on Qwen4GPU, resident). The machinery takes
  _expert_per (gpu35: a hook, the max as before), and Inkling's is an NVFP4 expert: with the max,
  every slot was an MXFP8 one (25 GB) and 94 of 128 fit. The 4 MXFP8 layers keep stores of their
  own (counted with the dense bytes), and RECLANK_GPU_PROGRAM_GB defaults to 2: 128 of 128 a layer.
- **scripts/check_inkling2_gpu.py** against the float32 reference:

  | Run | KL median | KL mean | Top-1 |
  |---|---|---|---|
  | text, 30 steps | 7.5e-7 | 7.9e-7 | 30/30 |
  | chat prompt as a group of 64 (its last) | 2.2e-12 | | 1/1 |
  | then 47 steps | 3.4e-5 | 3.7e-4 | 47/48 |

  The steps after the group carry one near tie of the router that the group's sum order flips
  (layer 4, row 12: experts 67 and 91 at 0.0433773 and 0.0433747; HF took 67 there too), through
  the post-MoE conv to rows 12-15.
- **A step with its logits: 19.2 ms** (the ceiling of its bytes is about 5.4 ms).
- **Not yet:**
  - the caches are float32 with every position on all 48 visits (393 KB a token; phase 4: the
    sliding visits' ring, 16-bit rows);
  - prompts of 256 tokens and more go to the mixed groups, whose MoE (GP_KQ_GROUP_MOE) with the
    new act and the MXFP8 experts is phase 4's;
  - RECLANK_INK_DEBUG=s keeps visit s's temporaries for a check (dbg.*).

**Phase 4, the prompts and the caches (2026-11-20).**
- **The caches are float16** (INK_CONV writes, INK_ATTN reads). The full visits keep a row a
  position, [max_len, 1024]; the 40 sliding visits keep a ring of RING = 1024 + 1024 rows (the
  window and a group; position p at p % RING), [1, RING, 1024] so that _DevCache does not take them
  for position-major arrays and lend their rows. That is 32 KB a token (the 8 full visits) plus
  336 MB, against 393 KB a token before. The attention on float16 rows against float32 ones:
  -72 to -78 dB (check_inkling2_ops.py, information).
- **No mixed groups** (mix_size 0). A prompt runs as prefill's groups: 1024 rows on
  GP_KQ_GROUP_MOE (Inkling2GPU._moe_group: gpu35._moe_fetch without the copies, the tables
  pointing at the slots; the loop's second and third visits of a layer broke the copies' order, and
  without the FETCH records of layers 0 and 1 the first FETCH_WAIT waited forever), and the rest as
  the small groups' GP_KQ_HOT_MOE.
- **check_inkling2_gpu.py:**

  | Run | KL median | KL mean | Top-1 |
  |---|---|---|---|
  | text, 30 steps | 7.8e-5 | 2.4e-4 | 30/30 |
  | chat prompt as a group (its last) | 8.7e-14 | | 1/1 |
  | then 47 steps | 1.1e-7 | 2.2e-5 | 48/48 |
  | doc, 2000 tokens as 1024 + 976, every row | 3.6e-4 | 1.7e-3 | 1972/2000 |

  (HF against the reference on the doc: KL median 2.0e-3.)
- **Speed:** the doc in 3.8 s with the first compiles (528 tok/s); a step with its logits 19.6 ms.

**Phase 5, the server (2026-11-20): done (text).**
- **reclank/models/inkling2/chat.py:**
  - InklingTok renders chat_template.jinja (jinja2 with transformers' tojson: sort_keys,
    separators). Its ids equal HF's apply_chat_template on 3 conversations (plain; tools with an
    earlier answer's reasoning_content; a tool call and its result).
  - effort_of maps a request to the template's levels: none (effort 0) to max.
  - inkling_parse_output reads the answer's messages: thinking to reasoning, text to content, a
    complete invoke_tool_json to a tool call, an incomplete one held.
- **engine.py, InklingEngine on QwenEngine:**
  - The answer starts at the prompt's end: no head, so the next turn's point is the prompt's end.
  - The sliding visits' rings go into each context point's state (about 335 MB a point: they are
    not rows by position).
  - server/__main__.py detects config.json's model_type inkling2_loop.
- **scripts/serve_inkling2.sh** (serve_lib.sh; PY needs the regex module).
- **Live, on the 3090, ctx 8192 and 32768** (19.5 GB with 32768):
  - an answer with its reasoning, 50.5 tok/s decode;
  - a tool call (get_weather, {"days": 3, "location": "Paris"}, finish tool_calls);
  - the turn after with the tool's result, whole and streamed the same (cache hits 85%, then 100%).
- **Not yet:** a think budget (the template opens no think part; the model writes its own, which
  ThinkGuard does not watch), images (phase 7), the drafter (phase 6).

**The step's profile (2026-11-20, nsys at 1000 tokens of context).**
- **Changed:**
  - INK_ATTN of a small group (16 rows at most) runs as 32 ranges of the keys (cut by the run's
    position: a graph's launch fits any) and a join with the sink. Each range builds the relative
    bias of its own distances only (each block had read all 64 KB of proj).
  - INK_ATTN_RES does one reduction of its 30 sums.
  - INK_CONV of one row makes its state in the same kernel.
  - Attention 5.2 to 1.3 ms a step with the join; GPU time 22.4 to 18.4 ms.
- **Where the 18.4 ms go:**

  | Part | ms | Notes |
  |---|---|---|
  | BF12 products on the CUDA cores | 4.9 | 528 calls; q and gate at 510 GB/s, k and v 390; the message gates' 2304 x 64 at 3 us each |
  | NVFP4 experts (k_kqh_nvx_q) | 3.4 | 425-485 GB/s |
  | the head (BF12 on the tensor cores) | 0.83 | 850 GB/s |
  | the message gates' down (64 x 4608) on the tensor cores | 0.7 | |
  | INK_ATTN_RES | 1.5 | one block a row, 12.9 us each |
  | INK_CONV | 1.5 | 8.4 us each |
  | RMS norms | 0.86 | |
  | the rest | | 2053 kernels a step |

- **What remains:** fusion of the small records (the attention residuals into their norms, the 4
  products on the query input into one stacked BF12 matrix, k with v where their inputs are one,
  forget with gain), and the experts' bandwidth. The drafter (phase 6) shares a step's cost among
  its accepted tokens, so it comes first.

**Phase 6, the drafter (2026-11-20): done; an option (--mtp N), off by default.**
- **The reference:** reclank/models/inkling2/dspark.py (InklingDSpark, SGLang's semantics; the
  module text has them).
  - The taps count visits: the streams entering visits 5, 23 and 41 (SGLang's state.partial
    before layer i of Small's 48 layers is Mini's visit i), and the final normed state.
  - scripts/inkling2_dspark_reference.py measures the acceptance on the chat prompt and HF's 48
    greedy tokens (47 anchors, 7 drafts each), as accepted drafts in a row per anchor:

    | Variant | Mean | Counts 0..7 |
    |---|---|---|
    | taps entering visits, embed_norm, the local layers not causal (kept) | 1.64 | [16, 12, 10, 3, 1, 1, 1, 3] |
    | the local layers causal over 1023 positions (kept until 2026-11-21) | 1.60 | [16, 11, 12, 2, 1, 2, 1, 2] |
    | taps = the visits' outputs | 1.49 | |
    | the embedding without embed_norm | 1.21 | |
    | the Markov cell on the hidden before the final norm | 1.51 | |
    | no Markov head | 0.64 | |

  - vLLM's Inkling2 DSpark (vllm/models/inkling2/nvidia/dspark.py, loop.py and speculator.py; its recipe
    names Thinking Machines) and llama.cpp's (ggml-org PR 32218, in unsloth's build b12588-mix-c0c3de8)
    agree with this reference on the taps (the partial block entering visits 5, 23 and 41, and the final
    normed state), the per-layer mixes and their context K/V, the anchor through embed_norm, f_rnn of the
    last committed row, the Markov head and the fold. They differ from what was read from SGLang's
    defaults on one point: the local layers see the whole block (not causal) and the 1024 positions
    before its start. That is the default since 2026-11-21 (RECLANK_INK_DS_BIDIR=0 restores the old
    form): on the P6000, 4 chats of 160 tokens, thinking on and off, 7 drafts 1.57 / 1.61 -> 1.73 / 1.77
    accepted a round, 3 drafts 1.33 / 1.34 -> 1.37 / 1.43 (46-48% of the drafts; a llama.cpp tester
    reported 51% with 3 drafts on an RTX 5070 Ti).

- **On the GPU:**
  - **The target's programs** (cfg.dspark) tap visits 5, 23, 41 and xn, and write the drafter's
    context for every row: per layer INK_MIXNORM, ctx_k and ctx_v, and INK_DPREP into its float16
    cache (the full layer a row a position, the local ones a ring of 2048); also f_rnn into a ring.
  - **Verify groups:** INK_CONV leaves the state (operand 17), its inputs kept; commit(n) runs
    INK_CONV_STATE.
  - **InklingDraftGPU, one program (a graph):**
    - the block [anchor, mask x 7] through the 3 layers: INK_DPREP writes the block's keys into the
      caches at pos..pos+7;
    - INK_ATTN with bidir for the full layer, and anchor (the window from the block's start) for
      the local layers;
    - the head on rows 1-7, then 7 Markov steps (DS_GATHER, rnn_proj, INK_RNN, fold, DS_MARKOV).
  - **Weights:** markov_w1 float32 (206 MB), the fold BF12 (80 MB), made in float64 as SGLang's.
- **scripts/check_inkling2_dspark.py** (speculative.stream on the chat prompt, 96 greedy tokens):
  the same tokens as plain steps for K = 1, 2, 7; the GPU's acceptance at K = 7 is 1.61 on 48
  tokens, as the reference's 1.60. The speeds:

  | Drafts a round | tok/s | Accepted a round | Verify |
  |---|---|---|---|
  | plain | 51.3 | | |
  | 1 | 55.6 | 0.58 | 25 ms |
  | 2 | 55.6 | 0.86 | 30 ms |
  | 7 | 37.4 | 1.21 | 56 ms |

  A draft is 4 ms. The server with --mtp 2: 53.3 tok/s, 45% of the drafts kept.
- **Why it gains little:** 8 tokens of 8 experts each over 128 rarely share one. A verify group of
  8 reads about 6 times a step's expert bytes (NVFP4 26 ms against 3.4), so the verify's cost
  climbs with the drafts.
  - Tried, a block per expert over all its pairs (k_kqh_plan, k_kqh_nvx_qg: the same bits): gate
    and up the same 17 ms, down slower (12.4 against 8.8 ms). Not kept.
  - RECLANK_INK_GROUP_MOE=1 (the small groups on GP_KQ_GROUP_MOE): a verify 133 ms. Not the default.
  - The gain waits on the experts' bandwidth (425-485 GB/s) and the attention of a group (8
    queries each read the keys: a block per key head and its queries).

**Phase 7, images (2026-11-20): done, the tower on the CPU.**
- **reclank/models/inkling2/vision.py** (InklingVision), ported from the PR's Inkling2ImageProcessor and
  Inkling2VisionModel and vision_utils (the interpolation, the positions):
  - the processor: no resize; pad to 40 with -1, tiles of 40 x 40, one token each;
  - the tower: patches of 20, the 32 x 32 position table bilinear (align_corners off), a class token, the axial
    rope (theta 1e4: column then row frequencies, interleaved pairs, 1-indexed), layer scales, GELU erf;
  - the 2 x 2 merger to 2304.
- **The golden:** scripts/inkling2_hf_vision_dump.py (HF on the docs' cat, 960 x 686: grid 18 x 24, 432
  tokens; the prompt's logits; 32 greedy tokens). The tower against HF's in float32 on the same pixels: rel
  err median 1.2e-6, max 4.2e-5, cosine min 0.9999998 (against HF's BF16: cosine min 0.981). The pixels the
  same to 1.2e-7. 19 s on the CPU (NumPy).
- **On the GPU:**
  - The features replace the image tokens' embeddings after embed_norm (as HF's masked_scatter), as spans
    (Inkling2GPU._inputs: media_inputs).
  - The rows after the image against HF's logits: KL median 8.8e-3 (HF's BF16 features).
  - The greedy answer is HF's 32 tokens and on: "...The image shows a stocky, cat-like animal with thick fur,
    a flat".
- **The server** (InklingEngine.prompt_ids: each placeholder <|unused_200054|> becomes a token a tile, the
  span of its rows; InklingEmbedder: PIL, the processor's RGBA rule, an image over the budget of tiles scaled
  down first, the processor itself does not resize): the cat as a data URI gives "A Pallas's cat (manul)
  walking across snow in a snowy enclosure." The tower took 24.8 s of that request.
- **Next:** the tower on the GPU (the encoder records of Qwen's ViT, ENC_*: its rope pairs, the class token,
  the layer scales).

**Phase 8, A4 (2026-11-21): measured; A16 stays (no GPU path).**
- **The reference's option** (RECLANK_INK_REF_ACTQ=1, models/inkling2/model.py), as SGLang serves the experts
  (sglang/kernels/jit/csrc/inkling2/routed_quant.cuh at 8171e9a4, in the ref's sglang/kops):
  - NVFP4 layers: by rows, the row's amax / 1536 the outer scale, each 16 the E4M3 scale of max / 6 or of
    max / 4 by the smaller sum of absolute errors (hf_quant_config's "fouroversix_mae");
  - MXFP8 layers: each 32 a power of two of max / 448 (up);
  - the input, the gate and up products, and the act times the routing weight (before the down product) all
    BF16, then quantized.
- **scripts/inkling2_actq_eval.py,** the doc (2000 tokens), the next token's nll:

  | Run | nll | ppl | Top-1 |
  |---|---|---|---|
  | A16 (the reference; HF's arithmetic) | 1.4838 | 4.410 | 0.645 |
  | A4/A8 (SGLang's) | 1.4838 | 4.410 | 0.645 |
  | HF BF16 | 1.4824 | 4.404 | 0.646 |

  | KL | Median | Mean | Top-1 agree |
  |---|---|---|---|
  | A16 against A4 | 6.1e-3 | 1.6e-2 | 0.955 |
  | HF against A4 | 5.8e-3 | 1.5e-2 | 0.954 |
  | HF against A16 | 2.0e-3 | 5.5e-3 | 0.971 |

- **So:** the trained format gives the same likelihood. It moves the distribution 3x as far as HF's BF16
  does, with no gain. On sm_86 A4 is emulated (no FP4 tensor cores), so it gives no speed either. The GPU keeps
  A16 (int16 x of k_kqh_nvx_q); an A4 path waits for a card with FP4 (the FP4-Local kernels, b12x).

**The step fused, the experts' kernels (2026-11-21).** GPU time of a step at 1000 tokens 18.4 to 13.0 ms,
2053 to 800 kernels; decode (check_inkling2_dspark's plain) 51.3 to 70.6 tok/s.
- **What a step's small kernels cost:** a kernel of one block is bound by one SM's reads of DRAM (~10 GB/s:
  its misses in flight), not by its launch: a chain of a step's row records in one block (k_ink_chain) took
  longer than the records' own kernels (5.8 against 5.0 ms). So the fused kernels spread the rows' channels
  over the SMs.
- **The runner's batches and fusions** (runtime/runner.cu; each with a setting to turn it off):
  - bf12_batch (RECLANK_GPU_BF12_BATCH): consecutive independent GP_KQ_LINEAR records that would each take
    k_kq_linear_bf12, one launch (k_kq_linear_bf12_n, the same rows: the same bits; any family). A visit's
    q, rel, sink, gate, k and v: 4.9 to 3.6 ms a step (q at 510, the batch at 675 GB/s).
  - ink_resn (RECLANK_GPU_INK_RESN): [INK_CONV] [ADD] [COPY].. [INK_ATTN_RES [RMS_NORM or INK_RMSCAT]..] of a
    step in k_ink_resn: 32 blocks of 96 threads, a thread a channel through all the records, one barrier of the
    grid (a spin on a count that only grows; the blocks all on the SMs: the stream's only kernel); the norms'
    sums from the states' Gram matrix and the coefficients (no second barrier). 9-11 us against 24-26 of the
    four kernels.
  - ink_mixn: the message gates' INK_GATE_MIX.. and their norms (k_ink_mixn, one barrier).
  - ink_chain (RECLANK_GPU_INK_CHAIN): the other row records of a step in one block (k_ink_chain), or, when they
    are apart (INK_QR and the two INK_CONV to the cache), a block each: 16 to 7 us.
  - ink_router (RECLANK_GPU_INK_ROUTER): the float32 router and ROUTER_SIG in one launch (k_ink_router: the
    last block's warp chooses; the same bits).
  - The SIGMUL of the gate in k_ink_attn_join.
- **The program** (program.py): the message gates of q, k and v interleaved (their rmscats in one fused
  record, their forget and gain products in one batch); a small group's messages of a pass in one
  INK_ATTN_RES of 48 queries at its start (k_ink_attn_res_q; Mb copied with B[2] at layer 12, the copy at
  the pass's start gone); the full layers' conv products next to the others (one batch).
- **The experts** (GP_KQ_HOT_MOE with Inkling's act, RECLANK_GPU_INK_NVX): k_ink_nvx, k_kqh_nvx_q's grid and
  bits with a lane a row pair of a block of 32 columns (k_kqh_nvx_q's LSU pipe was 79% busy with its 12
  shuffles each 8 bytes), x in shared memory, three quads of blocks loaded at once. Gate and up 52 to 40 us
  a layer (600 GB/s), down 30 to 25. Its act and int16 form in one kernel (k_ink_actq); the down with the sum of
  the pairs (the last of a group's 8 blocks, k_kqh_sum's order and roundings); no k_kqh_gu nor k_kqh_dn for a
  shared expert there is none of. The same logits as before (bits) on 51 rows.
- **Checks:** check_inkling2_gpu PASS (text KL median 8.6e-5, chat 1.1e-7, doc 4.2e-4); check_inkling2_ops
  PASS; check_inkling2_dspark the same tokens as plain; tests/unit/test_checks 22 passed. bf12_batch,
  ink_router and the experts' kernels give the same bits on and off.
- **The 13.0 ms now:**

  | Part | ms | Notes |
  |---|---|---|
  | BF12 batches (q .. v of each visit) | 2.62 | 675 GB/s |
  | NVFP4 experts (k_ink_nvx) | 3.03 | 600 GB/s gate and up, 500 down |
  | the head and the message gates' down on the tensor cores | 1.58 | 0.85 + 96 x 7.6 us |
  | INK_ATTN + join | 1.41 | |
  | k_ink_resn | 1.04 | 98 |
  | the output products | 0.95 | 590 GB/s |
  | MXFP8 experts (k_kqh_gu, _dn) | 0.68 | 4 visits, 310-410 GB/s |
  | the router, chain, mixn, actq, quant | 1.48 | |

- **Then the MXFP8 layers** (20-23): k_ink_mxf8 (x rounded to bfloat16 once in shared memory, not for each row
  in kq_row; the E4M3 codes to halves by their bits, 2^-8 of the value, exact; 4 rows a warp): gate and up
  107 to 69 us a layer (630 GB/s), down 70 to 38. Not kq_row's bits (its order): check_inkling2_gpu text KL
  median 8.5e-5, chat 1.1e-7, doc 4.2e-4 (as before), the drafter's tokens the same as plain. GPU time 12.7 ms
  a step; plain decode 72.0 tok/s.

- **The drafter:** a verify of 2 drafts 27 ms against a step's 14: --mtp 2 61.6 tok/s against plain 70.6 (it
  stays off by default).

**The attention and the message gates' downs (2026-11-21).** GPU time 12.7 to 11.8 ms a step at 1000 tokens;
plain decode 76.0 tok/s (check_inkling2_dspark); a step at 8000 tokens 13.5 ms (14.3 with the old attention).
- **k_ink_attn_g** (small groups, RECLANK_GPU_INK_ATTN_G): a block a (key head, query, range): the 3 query heads
  of a key head from one load of each K and V row (k_ink_attn read them 3 times, 768 blocks: 1.2 waves); 4 keys
  a warp at once (their 12 dot products' shuffles interleaved); the first keys' loads before the relative bias;
  16 ranges, the last of a key head joining its parts with the sink and the gate (no k_ink_attn_join nor
  SIGMUL launch). Attention with its join 30 to 19 us a visit (1.42 to 0.93 ms a step). Tried: 32 ranges and 3
  blocks an SM (80 registers, spills; the join of 32 parts): 33 us. What is left is latency (two DRAM loads in a
  row, the join's fence and its loads from L2; the unrolled kernel's 2800 instructions cold).
- **k_ink_down_n** (RECLANK_GPU_INK_DOWN; Inkling's act only): the message gates' downs (64 x 4608 BF12, 96 a
  step on the tensor cores at 7.6 us each, 442 KB) as the q, k, v downs' one batch and the MLP gate's: a block 4
  rows, a warp each 512 columns, the rows' loads first: 0.73 to 0.26 ms a step.
- **Checks:** check_inkling2_gpu PASS (text KL median 7.7e-5, chat 6.3e-8, doc 4.2e-4); check_inkling2_dspark
  the same tokens and acceptance (0.58, 0.86, 1.21 a round); check_inkling2_ops PASS; tests/unit/test_checks 22
  passed.

**The vision tower on the GPU (2026-11-21).** InklingVisionGPU (models/inkling2/vision.py): the tower as a
program of the encoder records (reclank/encoders/runtime.py, as RADIO's): ENC_LINEAR of the matrices in BF12
(to_bf12_dev; 140 of 141, the patch embedding's 1200 columns no multiple of 32: bfloat16) on the tensor cores,
ENC_LNORM, ENC_ROPE_TAB (the interleaved pairs at each row's angles: the host's tables, the column frequencies
then the row's), ENC_ATTN, ENC_GELU (erf), ENC_MUL_VEC (the layer scales); the merger a second program. 318M
parameters, 0.48 GB.
- scripts/check_inkling2_vision_gpu.py (the docs' cat, HF's pixels): against HF's float32 tower cosine median
  0.9999994, min 0.99978, rel err median 1.1e-3 (HF's own BF16: min 0.981, 2.1e-2). 0.12 s an image of 432
  tokens (the CPU's 19-25 s); the first of a size builds its program (0.5-1.5 s).
- The server (InklingEmbedder; RECLANK_INK_VISION_GPU=0: the CPU tower): the cat 0.54 s in the tower, 1536 x
  1097 (999 tokens) 0.80 s with its build; the answers as before.

**Prefill (2026-11-21).** 2000 tokens 615 to 1407 tok/s (GPU time 3.2 to 1.38 s), 13000 tokens 477 to 1334.
- **The NVFP4 experts of a prompt** (GP_KQ_GROUP_MOE, RECLANK_GPU_INK_QMOE): the float32 products (gpu35's
  RECLANK_GPU_MOE_F32 default, Qwen's choice: int8 activations hurt it) took 1.8 s of 3.2. int8 x on the tensor
  cores: 979 tok/s but the doc's KL median 2.0e-3 (the bound 1e-3). k_ink_qmoe_x2: x in its int16 form (two int8
  planes, as the steps) on the tensor cores (kt_tile's X2 for the split formats: 128 hi + lo in int32, two stages:
  76 KB); the lo plane's scratch for Inkling's prompt programs (api.cu). Doc KL median 5.1e-4.
- **The attention of a prompt** (k_ink_attn_tc, RECLANK_GPU_INK_ATTN_TC): FlashAttention-2 on mma.sync (q, p,
  the cache float16; float32 sums), a block a (head, 64 queries), tiles of 32 keys; the relative bias on the
  tensor cores too (rs . proj with each as float16 hi and lo parts). 0.67 to 0.08 s; doc KL median 3.8e-4.
  check_inkling2_ops gives the record a bound of its own (-70 dB; it gives -76 to -84, the float16 cache -71 to
  -77).
- **The MXFP8 experts of a prompt** (k_ink_qmoe_mx): bfloat16 mma (each code times its scale exact in bfloat16,
  x as two bfloat16 planes): 163 to 75 ms.
- **Not taken:** x as one bfloat16 plane in the BF12 products (GPUProgram x1): 1650 tok/s but the doc's KL median
  1.35e-3.
- **The 1.38 s now:** BF12 products 0.49 s (x two planes, 21 TFLOPS), the NVFP4 experts 0.52 (int8 tiles of 64
  pairs: an expert's 72 pairs make 2 tiles), attention 0.08, MXFP8 0.075, the rest 0.2.

**The longest context (2026-11-21): 131072.** The slots' budget (gpu35) counted all 24 layers' experts in the
pool and a ring of the mixed groups' copies; Inkling's MXFP8 layers keep stores of their own (in _dense_bytes) and
it has no mixed groups (QwenGPU.no_mix, _pool_layer_count: their defaults as before). Every expert on the GPU with
a context of 57344 before, 131072 now (163840: 123 of 128 a layer). At 131072, filled: a prefill of 128000 tokens
134 s (952 tok/s), decode at 128000 51 tok/s, then the vision tower (432 and 1024 tiles) with 0.93 GB free.

**The sampler on the GPU (2026-11-21).** The server's default (temperature 1.0, no top_k or top_p) sampled
on the host: the whole row (200058 logits) to the host, its softcap, a float64 softmax and rng.choice, 5.5 ms
a token beside a step of 11-13 ms (dsh saw ~55 tok/s). Now a step's logits stay on the GPU
(Inkling2GPU.logits_dev, DevLogits; InklingEngine._step): with the temperature alone or greedy, Sampler takes
the token there (k_sample_row: one block, the softcap, the max, the parts' sums and their scan, the inverse CDF
at the host's uniform, the one draw of rng.choice: the generator's stream as before); other settings take
np.asarray of the row. scripts/check_inkling2_sample.py: on 24 steps of the chat, greedy as np.argmax each
time, 0 of 72000 draws at T = 1.0 and 0.6 differ from the host's; a pick 0.28 ms against 3.5. The server
(700 new tokens, measured twice): T = 1.0 59.4 -> 75.7 tok/s at 725 tokens, 56.4 -> 70.1 at 16K; greedy
73.4 -> 76.5, 68.5 -> 70.5 (no row to the host). RECLANK_INK_GPU_SAMPLE=0: as before.

**Other counts of the loop's passes (2026-11-21).** `--loops N` (Config passes, Inkling2Prog passes; HF's
loop_num_passes: the same weights each pass, no weight of a pass); the drafter refuses another count (its taps,
5, 23, 41, 48, are visits of 3 passes). scripts/check_inkling2_loops.py on the chat's prompt and its greedy
steps against Inkling2Model(n_passes): 3 passes KL median 5.4e-12, max 5.0e-6 (13 rows); 6 passes 3.4e-7, max
2.5e-2 (25 rows: the error does not grow with the steps, spikes at a few rows between 1e-8 and 1e-10, the
rounding through 36 more visits), top-1 25/25. 6 passes: 84 visits, a step 22.6 ms against 13.5; 56 KB of
cache a token (14 full visits); every expert on the 3090 up to --ctx 81920 (86016: 127 of 128); an 80K
prompt in 136 s (584 tok/s), decode 33 tok/s there, 44 at a short context; then the cat image (0.6 GB free).

**The drafter's rounds on the 3090 (2026-11-22, after the merge of inkling-pascal).**
- **Acceptance:** a line-by-line comparison with vLLM's Inkling2 DSpark (origin/HEAD b976fff86a: inkling2/nvidia/
  dspark.py, loop.py, v1/worker/gpu/spec_decode/dspark) found no difference in the taps, the mixes, the context
  K/V, the anchor, the rope, the masks (after ba161db), the Markov head, or the conditioning after a rejection.
  Greedy on the chat: 0.69 / 1.06 / 1.34 / 1.69 accepted for 1 / 2 / 3 / 7 drafts, what the drafter does on this
  text. vLLM's tests have no Inkling figure (its recipe: 7 drafts). The one difference is sampled requests: vLLM
  samples the drafts from the draft's distribution and accepts by rejection sampling; reclank drafts the argmax and
  keeps a draft equal to the target's sample (exact). On the reference at T = 1.0: 0.64 / 1.19 / 1.62 (exact)
  against 0.64 / 1.25 / 1.69 (rejection) for 1 / 3 / 7; the same at T = 0.6.
- **Where a round went** (runtime per-record profile; a step 12.9 ms): a verify of 2 tokens 23.0 ms, of 4 31.5.
  From 1 token to 2: the experts +2.4 ms (each token its own 8 of 128 a visit), the small records the step
  fuses (k_ink_resn, k_ink_chain: attention residuals, norms, adds, the router) launched alone +3.8, the BF12
  products of at most 4096 rows on the tensor cores one launch each +3. The draft of 7 3.8 ms: the head of 7
  rows 0.92, 7 folds of 200058 x 256 0.75, 7 argmaxes by one block 0.6.
- **Changed:**
  - runner.cu bf12_grp_cc (RECLANK_GPU_BF12_GRP_CC=1, set by models/inkling2/gpu.py): those products of 2 to 4
    tokens on the CUDA cores in k_kq_linear_bf12_rn's batches (the Pascal branch's): a verify of 2 23.0 -> 21.2
    ms, of 4 31.5 -> 30.4 (8 tokens were slower: 58.0 -> 60.2, so they keep the tensor cores);
  - k_ds_markov_mb: the argmax by 128 blocks, the fold's bias in it; a draft program for each count n (the head
    and the Markov steps of n rows): a draft of 7 3.35 ms, of 3 2.70, of 1 2.41.
  - check_inkling2_dspark N = 160 (plain 77.2 tok/s): 1 draft 66.2 -> 76.1, 2 71.3 -> 77.9, 3 72.6 -> 77.2,
    7 57.6 -> 57.8; the tokens of plain decode.
- **Then (the same day):**
  - k_ink_resn over the rows of a small group (a row of 32 blocks a row, each row the step's code): a verify of
    2 21.3 -> 19.5 ms, of 3 25.9 -> 24.3, of 4 30.5 -> 28.9;
  - rejection sampling of sampled drafts (core/speculative reject_temp; the drafts by the Gumbel-max in
    k_ds_markov_mb, rc_gpu_spec_accept on the GPU; check_inkling2_reject.py): the exact rule had sampled each
    verify row on the host;
  - check_inkling2_dspark (greedy, N = 160): 1 / 2 / 3 drafts 82.9 / 83.6 / 81.9 tok/s, plain 77.7;
    check_inkling2_reject (T = 1.0, N = 192): 76.3 / 83.3 / 85.1, plain 79.1 (the exact rule 56.9 at 2,
    53.6 at 3);
  - Bolt with bf12_grp_cc at 8 tokens: no gain (its rounds 36.1-37.6 -> 36.7-38.8 ms), so off there.
- **Through the server** (--ctx 114688, the most with the drafter and every expert; 700 tokens at T = 1.0,
  thinking high, twice): plain 74.4 / 74.8 / 73.9 tok/s; --mtp 3 81.1 / 74.3 / 60.1 (54% / 47% / 32% of the
  drafts kept); --mtp 2 78.3 / 76.1 / 63.4. The drafter gains on code and loses on prose with thinking: off by
  default.
- **Then (2026-11-23):**
  - k_ink_chain, k_ink_mixn and k_ink_router over the rows of a small group (a row of blocks a token, each row
    the step's code): the QR and its convs, the gate mixes and their norms, the router and its choices of a
    verify in one launch each (the router's rows of more than one token: Inkling's only, gg_moe_rot bit 16);
  - the commit (GP_INK_CONV_STATE of the 192 convs): a CUDA graph, the records by 13 a launch
    (k_ink_conv_state_n, gridDim.y; RECLANK_GPU_INK_CSB=0 one a launch), the bind only when the states'
    buffers change (else nreal): 0.93 -> 0.17 ms a round;
  - a verify round (the verify, the argmax of its rows, the commit; vtime): 2 tokens 18.57 -> 17.33 ms, 3
    22.85 -> 21.57, 4 27.03 -> 25.73; a step 12.85 the same. The profile (per record, synced) of a verify of 2
    against a step now differs only in the experts (+2.3 ms), attention (+0.2) and the message gates'
    downs (+0.2);
  - AdaptiveDrafts with 0 as a choice (a round of a plain step; its row sampled on the GPU, RowPicker's
    dev_row); rounds of no drafts keep the acceptance (the old rounds weigh less, down to one round), a probe
    of drafts after 16 of them, the wait doubling up to 64. The server's --mtp N: 0 .. N each round
    (RECLANK_MTP_ADAPT=0: N);
  - check_inkling2_dspark (greedy, N = 160; plain 77.0): 1 / 2 / 3 drafts 87.7 / 87.9 / 85.4 tok/s, 0 .. 3
    87.3; the tokens of plain decode. check_inkling2_reject PASS, check_inkling2_gpu PASS;
  - through the server (--ctx 114688, 700 tokens at T = 1.0, thinking high, twice): plain 74.2 / 74.5 / 73.6,
    --mtp 3 85.7 / 79.4 / 71.2 and 74.0 / 82.8 / 71.0 (the prose -4%, was -19%): still off by default.

## 8. Where it stands (2026-11-21)

Phases 0-8 done.
- **The server:** text, images (the tower on the GPU), tools, reasoning, the drafter as an option (--mtp N).
  Every expert on the 3090; the longest context 131072 (scripts/serve_inkling2.sh --ctx 131072).
- **Speed:**
  - decode ~76 tok/s at 1000 tokens of context (11.8 ms of GPU a step; the drafter about the same: 2 drafts
    77.9 against 77.2, greedy, section 7, 2026-11-22), the
    server's sampling too (on the GPU); 70 at 16K;
  - a prompt 1400 tok/s (2000 tokens; 1330 at 13000);
  - an image's tower 0.1-0.8 s on the GPU.
- **Next, by gain:**
  1. the experts' bandwidth (NVFP4 500-600 GB/s, MXFP8 575-630; the head's tensor cores reach 850);
  2. the BF12 products at 590-675 GB/s (the head's tensor cores reach 850);
  3. the attention's latency (19 us a visit at 1000 keys for 4 MB);
  4. the think budget (ThinkGuard does not see a think part the model opens itself).

## 9. On the Quadro P6000 (Pascal, sm_61, 2026-11-21)

The port runs on the P6000 as it is: every tensor-core path is behind `gg_caps.tc`. check_inkling2_gpu,
check_inkling2_ops, check_inkling2_dspark and check_inkling2_vision_gpu all PASS. The server (text, tools,
images) works through `scripts/serve_inkling2.sh`. All 128 experts of each layer stay on the card.

The work for Pascal (all at a 175 W limit; the kernels take these paths only without the tensor cores, so the
3090 keeps its own):

| Part | Change | Before | After |
|---|---|---|---|
| prompt attention | `k_ink_attn_f`: FlashAttention on the CUDA cores in float32, a block per (key head, 8 queries) with the 3 heads' rows, key tiles of 32 staged as float32, the bias from the tile's own distances (RECLANK_GPU_INK_ATTN_F) | 1.70 s | 0.58 s |
| prompt attention residuals | `k_ink_attn_res_w`: a warp a row (RECLANK_GPU_INK_ARW) | 0.74 s | 0.10 s |
| prompt NVFP4 experts | `kt_tile_dp4a_nu`: only the 16-row slices a tile has (Inkling's tiles are ~60% full); the weights' words read once for both int8 planes of x. The same bits | 2.42 s | 1.73 s |
| prompt BF12 products | `k_kq_gemm_f_n`: a visit's small independent products in one launch (up to 1024 rows: rel+sink, k+v, the message downs, forget and gain); 64-token tiles when a launch has fewer blocks than SMs. The same bits | 1.21 s | 0.99 s |
| step BF12 rows of 64 columns | several rows a warp (`bf12_lanes`): the message gates' forget and gain. The same bits | 1.8 ms | 0.6 ms |
| step BF12 rows | the rows' words by `ld.global.cg` (`kq_ldw16`, see the loads below). The same bits | head 2.31 ms | 2.01 ms |
| drafter and verify BF12 products (2 to 8 tokens) | `k_kq_linear_bf12_r` (4 rows a warp) with x by `ld.global.ca` and the rows by `ld.global.cg`, 4 blocks an SM; `k_kq_linear_bf12_rn` batches a visit's q, rel, sink, gate, k and v in one launch. The bits of a token alone | draft 17 ms, a verify of 3 tokens 58 ms | 10 ms, 51 ms |
| attention residuals of a step or a small group | `k_ink_attn_res` and `k_ink_chain` at 64 registers (`INK_AR_BOUNDS`: `__maxnreg__`; ptxas gave their 1024-thread bound 32 and spilled 400 bytes). The same bits | 43 us | 17-19 us |

(The prompt figures are for 2000 tokens.)

- **Prompts:** 2000 tokens 295 -> 463 tok/s, 8000 tokens 229 -> 425 tok/s. The KL against the float32 reference is
  as good as before or better (doc median 6.3e-4 -> 5.1e-4).
- **Decode:** ~31 -> 34.1 tok/s at 1000 tokens of context (check_inkling2_dspark's plain decode).
- **The drafter** still loses here: 24.5 -> 30.6 tok/s with 2 drafts, 29.2 with 3, against 34.1 plain (the same
  tokens). On the chats it accepts about 46% of 3 drafts and 1.75 of 7 (vLLM's masks, phase 6), and each draft
  verified costs about a third of a step: a token's 8 of 128 experts are seldom another's, so a verify
  of 3 tokens reads about 3 times a step's expert bytes (the experts 21 ms of its 51). Only better acceptance
  would make it pay. The Gemma 4 12B's BF12 file gains from the same kernels: plain +4%, with its drafter +6%
  (31-33 tok/s on the 4 chats of a test, the same texts).
- **Loads on Pascal:** build.py builds sm_6x with `-Xptxas -dlcm=ca` (global loads cached in L1). A record's
  pointers (`DP`, from `di`'s select of a slot or a value) are generic to nvcc, so a plain load of one is an
  `LD`, which `-dlcm=ca` does not reach, and every row read x from L2 (`__builtin_assume(__isGlobal(p))` does
  not change that). The kernels above say what they want by `__ldca` (x, read again) and `__ldcg` (the rows,
  read once), on Pascal alone. `di` itself stays: Pascal's L1 is not coherent across SMs, and a last block's
  reduction (`ink_nvx_sum`) would read stale lines. A standalone benchmark needs the library's flags
  (`-Xptxas -dlcm=ca -DRC_GPU_CC=61 -DRC_NO_SM80`), or it measures other code.
- **What a step spends (31 ms):** BF12 products 11.5 ms at 210-300 GB/s; NVFP4 experts (`k_ink_nvx`) 8.9 ms at
  146-198 GB/s; attention 3.5; `k_ink_resn` 2.6; the small fused kernels 3.2.
- **Tried on `k_ink_nvx` without gain:**
  - loading the weights first;
  - more blocks an SM under 64 registers;
  - `__ldg`;
  - staging the weights in shared memory by 16-byte loads (3 blocks an SM).

  Retested with the library's flags and the kernel itself on a synthetic pool of experts (the earlier probe, 297
  GB/s for 16-byte loads against 228, was built without `-dlcm=ca`): a warp to 2 blocks by 16-byte loads is
  slower (99-101 us against 93), so are `__ldg` and `__ldcg` for the weights and a cap of 56 registers. The
  prologue's chain of loads (the record, the pair's expert, its slot, the pool's segment, then x a word at a
  time) costs about 10% there, but reading it all at once gained 1-2% in the model; it is as it was.
- **Profiling on this box:** ncu does not support Pascal, and nvprof fails on driver 580. `nsys
  --cuda-graph-trace=node` faults in prefill groups, so trace prompts with graphs off.
- **Failing on master already, not from this work:** check_mxf8 (MXFP8 linears of 64+ tokens) and check_nvx_hot
  (a GPU group against the CPU's).

### Second pass on Xeon W-2133 (AVX-512, no VNNI) + Quadro P6000

Further CPU-load and Pascal GPU work (all Pascal paths stay behind `__CUDA_ARCH__ < 700` / `KQ_PASCAL_LD` or
`!gg_caps.tc` / `!g->tc`; `sm_86` cross-compiles cleanly with Ampere paths unchanged or improved):

| Part | Change | Before | After |
|---|---|---|---|
| model load (CPU) | `rc_kq_nvx_pack_strided` (SSE2 nibble-pack, zero-copy strided mmap slices, no full-buffer `memset`), AVX-512F/BW/VL fast path in `rc_kq_bf16_to_bf12`, vectorized MXFP8 copy (`inkling2_st.py`). Bit-exact (`check_inkling2_st`: 0.00e+00) | 36.5 s (full+MTP), vision 5 s | 18.1 s (full+MTP; 13 s without MTP), vision 1 s |
| Pascal unpacks | `kt_e2m1x4` (two `__byte_perm` lookups + sign-mask select) and `bf12_pair` / `kq_bf12_dec16` (shift+or) avoid `* 0xffu` / `* 0x00010001u` (`XMAD`) and `__vsub4` on `sm_61` | — | feeds all NVFP4 and BF12 kernels |
| step BF12 products | `k_kq_linear_bf12_r<1, 2>` and `_rn<1>` (`BF12_RW1 = 2` rows/warp on `rows >= 1024`, `RECLANK_GPU_BF12_R1`, default on `!gg_caps.tc`); `k_bf12_head` uses `kq_ldw16`/`kq_ldw1`/`kq_ldx4` and `BF12_R_MINB` | 10.81 ms | 9.46 ms (head 365 GB/s, 92% of peak) |
| step NVFP4 experts | `k_ink_nvx`: hoist `128 *` out of 4-step loops in `ink_nvx_blk` (exact int32), `NQ = 1` on `sm_61` (56 regs, 0 spill vs 96 regs), explicit `kq_ldca`/`kq_ldcg` on generic record pointers | GU 121 us, DN 82 us | GU 101 us, DN 69 us |
| step router | `k_ink_router`: direct `float4` F32 dot with `kq_ldcg`/`kq_ldx4` (60 regs, 0 spill vs 80 regs, 64 B stack; `cols % 4 == 0` guard) | 0.81 ms | 0.74 ms |
| step + prompt attention | `k_ink_attn_g<G, RPOW2>` and `k_ink_attn_f<G, RPOW2>`: power-of-2 ring mask (`kp & (ring - 1)` eliminates `XMAD` modulo), 64-bit `uint2` `kq_ldcg` K/V loads in `k_ink_attn_g` and `kq_ldcg`/`kq_ldca` in `k_ink_attn_f` | step 2.55 ms; prompt 600 ms | step 2.30 ms; prompt 513 ms |
| fused residual/mix norms & verify `t = 4` fix | `k_ink_resn<NP, NT_TH, MQ>` and `k_ink_mixn<NP, NT_TH>`: `16x160` grid on Pascal (`32x96` on Volta+), `MQ = 1` specialization (77 regs, 0 spill vs 103 regs, 48 B stack), fixed `NP`-block 2-phase barrier across all `t` rows (fixes cross-row packed-buffer aliasing race and `ink_rn_barrier` fence ordering, and adds an unconditional `__syncthreads()` after `if (own)` to work around a `ptxas` `sm_61` warp-reconvergence bug on half-divergent `H = 2304`). Re-enables `RECLANK_GPU_INK_RESN_T = 4` default on Pascal | step `resn` 2.97 ms, `mixn` 0.60 ms; verify `t = 4` broken with fused kernels | step `resn` 2.55 ms, `mixn` 0.53 ms; verify `t = 4` exact (160/160) |
| prompt MXFP8 experts (layers 20-23) | `k_ink_qmoe_mx_f<DN>` on `!g->tc`: double-buffered float32 tiled GEMM (128 rows x `BN = 16/32/64` tail-specialized, 16 cols/step, 25.6 KB shared -> 2 blocks/SM, `ink_e4m3x4` decode) | 516 ms | 286 ms (1.80x) |

- **Load:** full model + MTP 36.5 s -> 18.1 s (2.0x; `make[nvx]` 17.7 s -> 2.0 s, `make[mat]` 2.0 s -> 0.38 s); vision tower 5 s -> 1 s.
- **Prompts (2000 tokens, warm, graph on):** 4.37 s (458 tok/s) -> 4.02 s (498 tok/s); `check_inkling2_gpu` doc KL median 5.09e-04, top-1 1964/2000.
- **Decode (1000 tokens):** GPU step 30.0 ms -> 26.3 ms (wall median 27.05 ms with GPU sampling; `check_inkling2_gpu` step median 26.5 ms); `check_inkling2_dspark` plain 33.1 -> 37.6-37.9 tok/s (+14%).
- **Drafter (verify `t = 4` re-enabled):** `check_inkling2_dspark` (`N = 160`, 160/160 exact against plain on all `K`): `K = 1` 39.7 tok/s, `K = a3` 39.1 tok/s, `K = 2` 38.5 tok/s, `K = 3` 36.7 tok/s against 37.6 tok/s plain (`K = 1`, `K = 2`, and `K = a3` now beat plain decode; `check_inkling2_reject` at `T = 1.0`: `K = 3` 38.2 and `K = 1` 37.9 against 37.8 plain).
- **Verification:** `check_inkling2_st`, `check_inkling2_ops` (worst -101.6 dB), `check_inkling2_gpu` (text 30/30, chat 48/48, doc 1964/2000), `check_inkling2_dspark` (160/160), `check_inkling2_sample` (0/2400 draws differ), `check_inkling2_reject`, `check_inkling2_vision_gpu` (cosine min 1.000000), and unit tests (`test_opcodes`, `test_adaptive_drafts`, `test_gemma4_bf12`, 25/25) all PASS; CPU `avx512`/`avx2`/`scalar` and CUDA `sm_61`/`sm_86` all build cleanly.

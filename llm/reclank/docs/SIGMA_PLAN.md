# Nemotron-Labs-Sigma-8B (base and instruct)

nvidia/Nemotron-Labs-Sigma-8B (NVIDIA Open Model License; base model, not an
assistant) and nvidia/Nemotron-Labs-Sigma-8B-instruct (its SFT, ChatML): a
continuous diffusion language model. The source of truth is
the checkpoint's own code, `modeling_nemotron_labs_sigma.py` and
`configuration_nemotron_labs_sigma.py` (trust_remote_code). The port is
`reclank/models/sigma/`.

## 1. The model

- The backbone is a Ministral-style decoder: 34 layers, hidden 4096, 32
  query heads and 8 KV heads of 128, SwiGLU 14336, RMS norms (eps 1e-5), no
  biases. It has no q or k norms. The scale of the softmax is hd^-1/2.
- The rope is YaRN, theta 1e6. The factor is max_position_embeddings /
  original_max_position_embeddings = 4096 / 16384 = 0.25, not the config's
  nominal 16. The mscale ratio is 1. The query scale of long contexts
  (1 + 0.1 log(1 + floor(pos / 16384))) is 1 below 16384. The trained
  context is 4096 tokens (prompt and answer).
- The backbone runs two ways:
  - **encode**: the committed tokens (the prompt, a finished block) from
    `embed_tokens`, causal. Their keys and values go into the cache.
  - **denoise**: a block of B = 32 noisy rows at the positions after the
    cache. The rows see the whole cache and each other (no mask). The cache
    is not written.
- A denoise row's input is not a token's embedding. It is the sum of:
  - the block latent z (16 values a row) over its standard deviation
    sqrt(alpha^2 / 16 + sigma^2), through `replaid_input_linear`;
  - the self-conditioning estimate (the last step's conditional mean
    times 4), through `replaid_selfcond_linear` (conditional rows only);
  - the embedding of the step's gamma (sin and cos of gamma times 32
    frequencies), through `replaid_gamma_linear`.
- The head is `diffusion_head` (131072 x 4096; not tied) plus the output
  prior (alpha / sigma^2) z E^T. E is the unit-row token table of 16
  values (`replaid_embedding_matrix`, float32). The softmax of the logits
  times E is the estimate of the clean latent.
- Sizes: 8.49 G parameters in bfloat16 (16.99 GB): the layers 14.8 GB, the
  head 1.07 GB, the token table 1.07 GB. E and the gamma bounds are
  float32.

## 2. Sampling

`reclank/models/sigma/sampler.py` holds the checkpoint's `generate` over an
engine. Each block of B tokens:

1. z ~ N(0, 1), B x 16, float64.
2. steps + 1 evaluations at the gammas of the grid, from gamma1 (noisy)
   to gamma0 (clean). The log-SNR grid is linear in gamma.
3. Each evaluation runs the conditional pass. With guidance w != 1 it also
   runs the unconditional pass: the block alone, no cache, no
   self-conditioning. The estimate is mean_u + w (mean - mean_u). The next
   evaluation's self-conditioning is the conditional mean alone.
4. DDIM: eps = (z - alpha x) / sigma, divided by the score temperature, x
   again from eps, then z = alpha_s x + sigma_s eps.
5. The last evaluation's conditional argmax is the block's tokens. It needs
   no unconditional pass (the reference runs one and does not use it).
6. The block goes into the cache (encode), and the next block starts.

The model card's settings (both sizes, base and instruct): DDIM on the
log-SNR grid, blocks of 32. Guidance and score temperature by steps:

| steps | guidance | score temperature |
|---|---|---|
| 32 | 3 | 0.3 |
| 16 | 3 | 0.4 |
| 8 | 3 | 0.6 |
| 4 | 2 | 0.8 |

So a block of 32 tokens at DDIM-32 is 32 passes of 64 rows (conditional and
unconditional) and one of 32 rows.

**The noise range.** The checkpoint holds `gamma_bounds.endpoint_values`
(-5.056531, 4.907006) and `noise_schedule.increment_values` (32 Bernstein
increments): the "projected_bernstein" form. Its config.json does not name
that form (`schedule_parameterization` is absent). The released code then
builds the legacy modules (`gamma_0`, `gamma_1`, an MLP schedule), whose
keys the checkpoint does not have. The port takes the checkpoint's
endpoints. `scripts/sigma_reference.py` sets the config's
`schedule_parameterization` to projected_bernstein, so transformers loads
them too (the load report: no missing and no unexpected keys).
`--as-released` keeps the released behavior. The schedule itself is not
used by `generate`.

**The end of an answer.** The checkpoint's `generate` has no end token: it
fills `max_new_tokens`. The engine ends an answer at the block that holds
`</s>`, or `<SPECIAL_11>` in a chat (the next turn's marker), cut after it.

**The tokenizer.** reclank's `QwenTokenizer` reads the checkpoint's
tokenizer.json (byte-level BPE, Tekken's split pattern). It gives the same
ids as the tokenizers library (56K tokens of 7 texts). transformers warns
that this pattern is Mistral's known wrong one (`fix_mistral_regex`). The
port keeps the file as it is, as transformers does by default. A prompt
starts with `<s>`, as the tokenizer's post-processor adds it.

## 3. Phases

- S1: the NumPy float32 reference (`model.py`, SigmaRef) and the sampler.
  Check them against transformers (CPU float32) on two real prompts:
  denoise passes of a fixed latent at three gammas, without and with
  self-conditioning, and a full generate with transformers' noise.
- S2: the GPU (`gpu.py`, SigmaGPU): the checkpoint's bfloat16 rows on the
  tensor cores, the cache on the device, a denoise pass as one program.
- S3: the server (`engine.py`; family `sigma`, detected by config.json's
  `model_type`), the setup catalog, start.sh.
- S4: the instruct checkpoint (ChatML, thinking) and the CPU (`cpu.py`,
  SigmaCPU: the programs of S2 on the CPU's runner).

## 4. The GPU

- Weights: the bfloat16 rows as they are (KQ_BF16, `lin16` of
  models/qwen3/dense.py), 15.9 GB with the head. The token table stays on
  the host: the encoder's rows are gathered there.
- The cache: float32 rows of 8 x 128 a layer, max_len + B rows. The
  conditional rows of a denoise pass write their keys and values at the
  cache's rows n..n + B - 1 (scratch: the encode of the finished block
  writes the block's own there). The unconditional rows write rows
  max_len..max_len + B - 1 and read only those. So one program of 2B rows
  runs both passes of a guided step, and the weights are read once.
- Attention: DG_ATTN (DiffusionGemma's tiled kernel, now also at head
  dim 128: tiles of 128 rows of (query, head) that share each tile of
  keys; each row its own [lo, hi) of keys). The softmax scale hd^-1/2 rides
  on q's rope table (the attention records have scale 1).
  RECLANK_SIGMA_ATTN=kv takes ENC_ATTN_KV, where each (query, head) reads
  its keys alone.
- After the final norm: `diffusion_head` (KQ_BF16), the prior's logits
  (ENC_LINEAR, float32 E), DG_SAMPLE at temperature 1 with no ban (the
  softmax and the first argmax of each row), and SG_MEAN (new, code 381:
  the probabilities times E, by 64 parts of the vocabulary added in order).
  As a float32 ENC_LINEAR of 16 rows, the last product was one block for
  k = 131072: 13 ms a pass. SG_MEAN takes 0.17 ms.
- The host builds the rows of a pass (`Diffusion.inputs`: a few MFLOP) and
  reads back 16 values and the argmax a row.
- The products of a pass (32 or 64 rows). The 128 x 128 tiles of
  k_gemm_bf16_tc gave few blocks (8 for k and v, 32 for q, o and down on
  82 SMs), and each step of a block waits on 8 KB of w: about 155 GB/s.
  The program's `sk` (load bit 64; RECLANK_SIGMA_SPLIT_K=0 turns it off)
  takes gg_gemm_bf16_sk:
  - up to 64 tokens, k_bf16_skinny: no shared memory. A warp takes 8 rows
    of w and every token. In a step of 32 columns a thread loads 16 bytes
    of its row, and those 8 values feed two mma m16n8k16 products: the
    columns of a step are taken in the order 8c..8c + 3, then 8c + 4..8c +
    7, for w and x alike. x is two bfloat16 planes from the read-only cache.
    Four steps' loads of w go out before their products;
  - 65 to 128 tokens: k_gemm_bf16_tc in parts of the columns (SK), the
    parts s that give the least (waves of tiles x s blocks) x (steps of a
    part + 4) (see Block length below);
  - the parts: at least 4 blocks an SM (2 for the tiles); k_sk_sum adds
    them in order. The diffusion head (131072 rows) is one part, written
    directly.

  These are other orders of the sums, so only programs that ask take
  them.
- k_gemm_bf16_tc no longer does the products of a warp's 16-row slabs at or
  past the tokens. Their sums were never written. Every model keeps the
  same bits: over 17, 40 and 100 tokens, q_proj and down_proj give the
  bits of the first rows of the same product over 128 tokens (real rows,
  `skipbits.py` in the work directory).
- x as one bfloat16 plane (RECLANK_SIGMA_X1=1, the program's x1) halves the
  products. It is not the default: see the Status.

## 4b. The CPU

`cpu.py`, SigmaCPU, subclasses SigmaGPU and builds the same two programs
("enc" and "dec") for the CPU's runner (backends/cpu/csrc/common/interp.c).
The device hooks of SigmaGPU (`_lin`, `_compiler`, `_attn`, `_wrap`,
`_set`, `_down`) are all that differ:

- Weights: the checkpoint's bfloat16 rows in groups of 16
  (KQ_BF16X16, `rc_kq_pack_x16f` at load: 16 GB of host memory beside the
  folder's pages). ENC_LINEAR's `kq_x16f_body` takes x and the sums in
  float32. These are the GPU's two-plane products without the rounding of
  x to 16 bits.
- Attention: ENC_ATTN_KV with simd. A KV head's tiles of keys serve its 4
  query heads and 4 queries that share a lo. DG_ATTN is the GPU's only.
- The cache: the host arrays themselves (no mirror), with the same layout
  (the unconditional rows past max_len).
- The sampler's tail: DG_SAMPLE and SG_MEAN now have CPU cases (the table
  in ir/opcodes.py says both runners). Each row is a task. DG_SAMPLE does
  the GPU's work (the temperature, the ban, the first argmax, the softmax,
  the entropy, the inverse-CDF draw, pmax, praw) with its sums in double.
  SG_MEAN sums in order. A check against NumPy on 5 rows of 50000 values:
  probabilities within 1.2e-7, the same argmax and draws, the mean within
  2.3e-6.

The server takes `--backend cpu` (`auto`: the GPU when there is one).

## 5. Status

All numbers are on one RTX 3090 (PCIe gen3 x16) and a 2-socket Xeon.

**S1, the reference.** `scripts/check_sigma.py --engine ref` against
`scripts/sigma_reference.py` (transformers 4.57.6, torch 2.10, CPU float32;
transformers 5.19 cannot build the checkpoint's config: its rope handling
wants `max_position_embeddings` before the custom `__init__` sets it). Two
real prompts: a word problem of 57 tokens, and the start of this tree's
README (1914 tokens).

- The rope's angles: 6e-8 from transformers' (one float32 ulp).
- The encoder's last row: 1.1e-6 and 8.2e-7 relative.
- Denoise passes at gammas 0, 16 and 31 of the 32-step grid, without and
  with self-conditioning: KL 2e-12 to 5e-11, top-1 1.000. The conditional
  mean is within 1.4e-5, x_guided within 4.1e-5.
- The full generate (DDIM-32, guidance 3, score temperature 0.3, 64
  tokens) with transformers' noise: 64 of 64 tokens the same on both
  prompts.
- `tests/unit/test_sigma_sampler.py`: the sampler with a stand-in engine
  (the blocks, the end token, the cut at max_tokens, the DDIM step, the
  inputs).

**S2, the GPU.** `scripts/check_sigma.py --engine gpu`, the same dumps:

| | KL of a pass | top-1 | generate (64 tokens) |
|---|---|---|---|
| x as two planes (default) | 6e-11 to 4e-9 | 1.000 | 64/64 and 64/64 |
| x as one plane (X1) | 7e-7 to 9e-5 | 0.969 to 1.000 | 64/64 and 30/64 |

With one plane, the answer to the long prompt leaves that of transformers
at token 18. The sampler is chaotic: a small change of the estimate of a
block changes its tokens. So two planes stay the default.

A pass, in ms (the graph run, with the host's work):

| | 64 rows (a guided step) | 32 rows (the last step) |
|---|---|---|
| first form (128 x 128 tiles, ENC_ATTN_KV, the float32 mean product) | 180 | 181 |
| split K of the tiles, SG_MEAN | 101 | 93 |
| k_bf16_skinny, DG_ATTN | 60 | 39 |
| the same at 2000 tokens of context | 69 | 49 |

At 64 rows the products are 54 ms of the 60 (280 to 320 GB/s). The bound
of the tensor cores for two planes at 64 rows is about 31 ms. DG_ATTN is
1.7 ms at 100 tokens of context and 11.5 ms at 2000. A prompt of 2000
tokens encodes in 1.6 s.

**S3, the server.** `./start.sh nemotron-sigma-8b` (or the folder) runs
it. Completions, chat, streams and the cache between requests work (a second request
on the same prompt read 0 of 46 tokens). The card holds 17.3 GB; the
process 15.4 GB of host memory, almost all the folder's mapped pages.

A word problem (46 tokens of prompt), the answer ended at `</s>` after 100
tokens (4 blocks):

| steps | guidance, score temp | tok/s |
|---|---|---|
| 32 | 3, 0.3 | 12.3 |
| 16 | 3, 0.4 | 24.0 |
| 8 | 3, 0.6 | 45.1 |
| 4 | 2, 0.8 | 79.4 |

All four answers were the right working (180 + 80). A prompt of 2109
tokens and 64 tokens at DDIM-32: 6.8 s.

What the base model does (transformers does the same with the same noise):

- In a chat, it writes the template's turn markers as plain tokens
  (" bipolarBodyUser"), not `<SPECIAL_11>`, so a chat answer does not end
  at the turn. Use the instruct checkpoint for chat (S4).
- After an answer is complete, a later block can repeat one word ("same
  same same").

**S4, the instruct checkpoint and the CPU.** The instruct's code files are
the base's. Its config differs in `max_position_embeddings` (8192: the
YaRN factor 0.5, read from the config as before), and its tokenizer has
ChatML control tokens at ids 10-17, no `<s>`, and `<|im_end|>` (11) as its
end. reclank's tokenizer and template give transformers' text and ids on
four chats (system or not, a second turn, thinking on and off, non-ASCII).
The engine reads `add_bos_token` and `generation_config.json`'s end, and
the context defaults to the config's length.

`scripts/sigma_reference.py` on two ChatML prompts (a question of 28
tokens with thinking off; this README's start and a summary request, 877
tokens, thinking on), then `check_sigma.py`:

| | KL of a pass | top-1 | generate (64 tokens) |
|---|---|---|---|
| CPU | 2e-11 to 4e-10 | 1.000 | 64/64 and 64/64 |
| GPU | 1e-10 to 7e-9 | 1.000 | 64/64 and 21/64 |

The GPU's answer to the long prompt leaves transformers' at token 20, and
both are sound summaries (the sampler's chaos, as with X1 above). The CPU
takes x in float32, so it tracks transformers more closely. On the base's
dumps the CPU also gives 64/64 on both prompts (KL up to 1.1e-10).

The CPU, 2-socket Xeon Platinum 8268 (48 threads, AVX-512 VNNI, no
bfloat16 instructions): a denoise pass takes about 0.35 to 0.4 s (64 or
32 rows), and 1914 tokens encode in 28 s. The process holds 32.8 GB. In
the server, with the instruct:

| steps | tok/s, CPU | tok/s, GPU (3090) |
|---|---|---|
| 32 | 1.4 | 14.7 |
| 16 | 2.2 to 2.7 | 28.2 |
| 8 | 5.0 | |

With thinking on (`thinking`, or `chat_template_kwargs.enable_thinking`,
and max_tokens at least `--no-think-below`), the checkpoint writes its
answer in the open thought and ends at `<|im_end|>` without `</think>`,
in transformers too. So the engine has no `open_channel`: the text is
content, and a `</think>`, if one comes, splits off the reasoning.

**Block length.** The checkpoint's `generate` takes any `block_length`
(its default is 64 when none is given; the card's recipe is 32, the
config's `block_size`, and its H100 throughput is at 64). Nothing in the
model is tied to 32: a block is any number of rows at positions after the
cache, bidirectional among themselves. The bound is the context (the cache
needs B scratch rows past max_len); the limits in practice are quality (the
checkpoint was trained on blocks of 32; each position's last argmax is its
own, so a larger block has more room for positions that disagree) and
compute. The server takes `--sigma-block N` (default the config's 32; a
distilled checkpoint keeps its own), and says so at load when N is past 32.

With x as two bfloat16 planes a row of a pass is about 32 GFLOP of tensor
work (7.95 G weights x 2 planes x 2), and reading the weights takes about
17 ms a pass on the 3090: past about 40 rows a pass is bound by the tensor
cores, not the weights. A guided step has two rows a token, so a token costs
about (steps + 1) x 64 GFLOP whatever the block: at about 70 TFLOPS, a
ceiling of about 33 tok/s at DDIM-32, 64 at 16, 120 at 8. A larger block
helps only as far as its products run nearer the tensor cores' bound.

A guided pass of 64-token blocks has 128 rows. Its products by matrix (ms
a pass, two planes):

| | q, o | k, v | gate, up | down | head | all |
|---|---|---|---|---|---|---|
| 2 blocks an SM, parts of at least 8 steps | 7.7 | 3.0 | 20.4 | 23.4 | 4.7 | 90.3 |
| the parts of the least waves x steps | 6.5 | 2.25 | 20.7 | 19.3 | 4.9 | 83.1 |

The old rule gave q 192 blocks on 82 SMs (a last wave a third full) and k
and v parts of 8 steps. The tiles reach about 50 to 56 TFLOPS (the head's
1024 tiles: 56, about 70% of the card's peak at its clock), so the products
cannot go much under 70 ms without a faster tile. A tile kernel of three
cp.async stages (one tile of tokens by 64 or 128 rows of w) was slower in
every shape (87.4 ms at its best plan) and is not kept. The 128-row pass
against the CPU engine's on a prompt of 726 tokens: KL 1e-10 to 5e-9, top-1
1.000.

Three chat prompts of 256 tokens, instruct, 3090 (tok/s):

| steps | blocks of 32 | blocks of 64 |
|---|---|---|
| 32 | 12.6 to 15.6 | 15.2 to 20.0 |
| 16 | 28 to 30 | 34 to 38.5 |
| 8 | 52 to 56 | 65 to 71.5 |

On those three short answers 64-token blocks read as well as 32 at 32 and
16 steps (at 8 steps one fell into "if if if when if"; at 32-token blocks
two had glitches: "reasoning reasoning"). A fourth prompt, a story of about
400 words, settles it: with 64-token blocks it falls into "long long long
..." at 32 and at 16 steps; with 32-token blocks it is a story.

Larger blocks (four prompts, 512 tokens, 32 and 16 steps; `--sigma-block`):

| block | rows of a guided pass | tok/s (32, 16 steps) | the answers |
|---|---|---|---|
| 32 | 64 | 12.6 to 15, 28 to 29 | all sound |
| 64 | 128 | 15 to 19, 31 to 37 | the story: one word repeated |
| 128 | 256 | 17 to 19, 36 | 2 of 4 a word repeated ("as as as", "when when") |
| 256 | 512 | 20, 38 | the end token after about 30 tokens, or a word repeated |
| 512 | 1024 | 21, 41 | all a word repeated ("of of of"), or the end token at once |

The GPU's pass of 512-token blocks against the CPU engine's: KL under
1.4e-7, top-1 1.000. Transformers' own generate with `block_length=512`
(16 steps, guidance 3, score temp 0.4, float32) gives the same: " of of of
of ..." and " [{ of in in in ...". So it is the checkpoint: trained on blocks
of 32, a block's positions read their last argmax each on its own, and in
a longer block they settle on one frequent word. The speed is there (512:
21 tok/s at 32 steps, two thirds of the ceiling) but not the text. 32 stays
the default.

A program of 1024 rows did not fit the card at first: ir/alloc.py had no
WRITES of ENC_SCATTER, ENC_SILU_MUL, ENC_ATTN_KV, SG_MEAN and ENC_LINEAR, so
each layer's k, v, gate, up and product (and the output prior's logits)
stayed apart from the arena: 0.5 GB of the card a program at 64 rows, about
7 GB at 1024. With them a program's temporaries share its arena (30 to 190
MB); blocks of 512 with a context of 8192 hold 21.3 GB of the card.

**BF12 weights** (`RECLANK_SIGMA_BF12=1`): each matrix in BF12 rows (12.25
bits; every matrix passes the rule), the products of 32 and 64 rows in
`k_bf12_skinny` (a lane decodes one group of 32 columns of its row with three
16-byte loads; x is permuted to match). The instruct check passes as with
bfloat16 (KL at most 1.9e-8, top-1 1.000, 64/64 and 21/64). The card holds
15.4 GB in place of 18.9 (context 8192), but a pass is about 10% slower:

| steps | bfloat16 tok/s | BF12 tok/s |
|---|---|---|
| 32 | 14.5 | 13.3 |
| 16 | 29.1 | 26.3 |
| 8 | 54.6 | 49.4 |

The products of so few rows do not wait on DRAM (bfloat16 gate/up at 32 rows
reads 470 GB/s of the 3090's 936), so fewer bytes do not pay for the decode.
BF12 is for a card of 16 GB (a shorter context), not for speed.

**Open:**

- The block length past 32 needs a checkpoint trained for it (or a sampler
  that keeps a long block coherent); the distilled checkpoints keep 32.

- The products at 64 rows run at about half the bound of the tensor cores.
  Each warp reads x through the read-only cache. A tile of x in shared
  memory, one a block, can cut that traffic.
- The distilled (Phased DMD, `fresh_x0`) variants: the sampler has
  `fresh_x0`, and the engine takes a config's native step count. Not
  tested.
- The instruct template's tools (`<tool_call>`): the engine refuses tools.
- Pascal and Maxwell are not tested (KQ_BF16 takes the float products
  there).

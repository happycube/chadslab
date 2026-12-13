# Plan: Qwen4-35B-A3B in this runtime

This file gives the plan to run Qwen4-35B-A3B (Qwen/Qwen4-35B-A3B) from
its original bfloat16 checkpoint, in BF12. QWEN38_PLAN.md has the work on
Qwen3.8-Flash-Next (a preview of Qwen4). This model has the same
architecture at a smaller size, so it uses that code.

## The files

    file                                     size      where
    33 safetensors shards, bfloat16          113.6 GB  models/Qwen4-35B-A3B
    tokenizer-compat/tokenizer.json          13 MB     the same folder
    encoding_qwen4.py (the chat encoding)    -         the same folder

## The model

The checkpoint has model_type qwen4_moe (Qwen3.8-Flash-Next: qwen4_exp).
The tensor names are the same. Only the sizes change:

    value                     Qwen3.8-Flash-Next   Qwen4-35B-A3B
    hidden size               2560                 2048
    layers                    48                   40
    DeltaNet value heads      48                   32
    attention query heads     24                   16
    experts                   512, 10 a token      256, 8 a token
    expert inner size         640                  512
    hyper connection rank     320                  256
    n-gram table rows         320M of 160          160M of 128
    context                   262144               1048576

The n-gram table is at layer index 1 (ple_layer_ids 2), as before. The
checkpoint holds its multipliers, offsets and sizes. The MTP layer is
blk.40. The vision tower is the same, with an output of 2048 values.

## The weights in BF12

The weightkeeper (scripts/weightkeeper.py CKPT) converts the checkpoint
into the GGUF tensors of the runtime in memory. BF12 is its default for
the dense matrices, the experts and the n-gram table (keep.py).
An estimate from the shapes: experts 49 GB, the n-gram table 31 GB, the
rest 5 GB.
The command scripts/weightkeeper.py --gguf OUT CKPT writes the same tensors as one
GGUF file. That file has the metadata reclank.chat = qwen4.

The changes to the code of Qwen3.8-Flash-Next:

- keep.detect and engine.detect take model_type qwen4_moe.
- The tokenizer and the Jinja template are in tokenizer-compat/. The engine
  and the GGUF export read them there.
- general.name of the metadata is the name of the checkpoint folder.

## The cache

Only 10 of the 40 layers are full attention, with 2 key-value heads of
256 values. The cache of Qwen4 is int16 by default (config_from_gguf;
RECLANK_QWEN_KV sets another form). The indexer keeps float32 keys. The
cache of a token:

    part                                                     bytes
    9 full attention layers, int16 (keys and values, scales) 19584
    the first full attention layer, float32                  4096
    the keys of the indexer, float32 (10 layers)             6400
    total                                                    30080

The MTP layer adds 2176 bytes a token. The state of the 30 DeltaNet
layers is 66 MB at all lengths. With the int8 cache and float16 keys of
Qwen3.8-Flash-Next, the total was 17664 bytes.

The default context of the server is 262144 tokens (7.9 GB). The model
takes 1048576 tokens (31.5 GB) with --ctx.

## The chat encoder

Qwen4 has a Python encoder (encoding_qwen4.py). The Jinja template of
tokenizer-compat/ is for compatibility only. reclank/models/qwen/encoding4.py
is a port of the encoder:

- The encoder makes segments. A protocol segment (a turn marker, <think>,
  <tool_call>, a media pad) is tokenized with its special tokens. A data
  segment (the text of a message, a tool schema, the body of a tool call)
  is tokenized as plain text (QwenTokenizer.encode_plain). Text in a message
  cannot become a control token.
- Each segment is tokenized alone. The text of the template as one string can
  give other ids at a segment boundary (a message that starts with a newline).
- The think levels are xhigh, high (the default), low and off. The level is
  a system line, "Reasoning effort is set to <level>.". The prompt ends with
  "<think>". With off, it ends with "<think></think>".
- The engine uses the encoder for model_type qwen4_moe or a GGUF file with
  reclank.chat = qwen4 (engine.qwen4_chat). RECLANK_QWEN_CHAT=jinja keeps
  the template. RECLANK_QWEN_CHAT=qwen4 sets the encoder for another file.
- The levels of a request: medium, on and auto give high; max gives xhigh;
  none and off give off.
- The defaults of the server: temperature 1.0, top_p 0.95, top_k 20 (the
  think mode of the model card).

scripts/check_qwen4_chat.py compares the ids with those of encoding_qwen4.py on
tiktoken (tiktoken is necessary for the check only).

## Status

- The chat encoder: check_qwen4_chat.py PASS. Plain text 4476 of 4476
  pieces the same as tiktoken (15 files, Chinese included). Chats 50 of 50
  the same ids as encoding_qwen4.py (10 chats, each at 5 think settings). The
  text of the template tokenized as one string gives other ids in 1 of the 10
  chats (whitespace at the edge of a message).
- The weightkeeper: the checkpoint in BF12 in 117 s from the NVMe (107 GB
  read at 2 GB/s). No BF12 matrix is over the rule of the runtime (the
  largest zeroed value 1.99e-3 of the RMS of its matrix). With --copies both
  (now also for an original checkpoint), each node holds all the experts:
  70.1 GB a node.
- A bug of the layer count, also in Qwen3.8-Flash-Next. The metadata of
  reclank (qwen38_orig.metadata) gives block_count without the MTP layer.
  The loader subtracted nextn_predict_layers (the rule of llama.cpp).
  The model ran 39 of its 40 layers: KL 3.03 to the reference, and broken
  tool calls. QwenConfig.from_gguf now subtracts only when
  blk.<block_count> is not the MTP layer.
- The same fix: the BF12 GGUF of Qwen3.8-Flash-Next of the weightkeeper
  now loads 48 layers, not 47.
- The reference: scripts/qwen38_flash_reference.py takes qwen4_moe
  (transformers 5.27, the new code of the attention), float32 on the CPU.
  Two runs of it (22 and 16 threads) agree to KL 1e-4 on all rows.
- The CPU program against the reference (int16 cache, teacher-forced):

      prompt                      rows          KL mean   top-1
      tool call, 213 rows         all           0.0000    213/213
      document, 3819 rows         0-2047        0.0010    2038/2048
                                  2048-3553     0.0267    1436/1506
                                  3554-3818     0.0007    261/265

- The int8 cache (the default of Qwen3.6 and Qwen3.8) is much worse here:
  0.021 on the tool call, and 0.064 (top-1 1874/2048) on the first 2048
  rows of the document. The cause is the values: int16 keys with int8
  values give the same 0.021. The quantizer is correct (the first int8
  layer has an error of 1/254 of the maximum). The router of the MoE amplifies
  the error.
- QSA past 2048 tokens: with the selection of the reference, the attention
  output of each layer is the same to 1e-5. With the same input and float32
  keys, the selection is the same (0 of 1507 queries differ). The float16
  keys of the indexer changed the selection of about 4% of the queries (near
  ties).
- The indexer keys are now float32 (qsa.c, qsa.cu, Qwen4Cache; also for
  Qwen3.8-Flash-Next). The KL of rows 2048-3553 of the CPU program goes from
  0.0267 to 0.0190. The rest comes from small differences of the input: many
  block scores are near the cut of the budget.
- The tensor cores score the blocks in tiles of 64 keys. Each float32 key
  goes to two float16 planes. A score is q_hi k_hi + q_lo k_hi + q_hi k_lo.
  check_qsa_score.py: PASS.
- The time of a QSA select, before and after:
  60K positions, 4096 rows 8.32 -> 10.02 ms, 1 row 0.12 -> 0.13 ms; 200K
  positions, 4096 rows 29.84 -> 33.12 ms, 1 row 0.26 -> 0.27 ms. That is
  less than 1% of a step or of a prompt part.
- The server (RTX 3090, 2 Xeon 8268, --ctx 262144): ready 15-24 s after the
  weightkeeper. Tool calls are correct. Decode, greedy, 2 prompts: int8
  cache 56 hot experts a layer, 18.7 and 24.1 tok/s; int16 cache 42 hot
  experts, 15.4 and 27.8 tok/s. The defaults now (int16, float32 keys,
  --mtp 0): 38 hot experts, 17.1 and 26.7 tok/s. These rates are not
  correct: the CPU team of the cold experts had 1 thread (see below).
- The CPU team of a GPU server (fixed). start.sh and the gateway set
  OMP_NUM_THREADS=1 for a GPU server. The runtime made the team from
  OMP_NUM_THREADS // 2, which is 0. Thus the cold experts ran on the
  thread of the GPU runner. perf showed kq_rows_bf12_f at 71% of that thread. The
  team now comes from the CPUs of the process (threads.task_threads: 24
  here). Decode, greedy, 600 tokens of prose, warm hot experts:
  - 1 thread: 20.6-24.2 tok/s.
  - 24 threads (the new default): 59.1 tok/s.
  - 22 threads and RECLANK_GPU_PARTS=1 (a team for each node, each reads
    its own copy): 65.5 tok/s.
  - The same and --mtp 1: 70.9 tok/s, 91% of drafts accepted.
  - The same and --mtp 2: 67.6 tok/s, 68% accepted.
  The first request after a start is about 15% slower (the hot experts
  fill).
- The parts are now the default when the weightkeeper holds every expert
  whole on each of two nodes (moe_parts.default_on). RECLANK_GPU_PARTS=0
  gives one team. The teams take CPUs 0-21 and 24-45. Decode 64.8 tok/s
  (one team 59.1). A prompt of 13669 tokens, 3 runs on each of 2 servers:
  about 1030 tok/s with the parts, 1058 with one team (2.6% slower).
- The GPU against the reference (int16, float32 keys): the tool call
  213/213 top-1, KL 0.0000. The document: rows 0-2047 KL 0.034, rows
  2048-3553 0.061, the answer 0.0011. The CPU program gives 0.001 and 0.019.
  The GPU and the CPU program agree to 1.5e-5 a row for the first layers.
  At layer 2, row 222 takes other experts (a near tie of the router). The
  error of that row then reaches the later rows, and they take other experts
  too.
- These settings of the GPU path do not change the KL much: no tensor cores
  (RECLANK_GPU_CC=61: 0.028), no mixed groups, no hot experts. Also a
  float32 cache, and steps in place of groups.
- MTP (the drafter of blk.40), with the team of 1 thread: 1 draft 80%
  accepted, 19.4 and 21.5 tok/s; 3 drafts 42%, 12.6 and 15.6 tok/s; plain
  18.4 and 23.6 tok/s. With the team of 22 threads, 1 draft is faster
  (above). The catalog now starts the GPU server with --mtp 1. The CPU
  server has no drafter (not measured).
- Images. The checkpoint has the vision tower of Qwen3.6 (27 blocks of
  1152, no deepstack). The catalog starts the server with --mmproj on the
  checkpoint folder. QwenEmbedder reads model.visual.* there. The
  mmproj-BF16.gguf of unsloth also loads (its deepstack list is a NumPy
  array: fixed).
- The image encoder of Qwen4 now runs on the GPU by default (--mmproj-gpu
  lend). Its 1.56 GB goes to the experts between images.
  - GPU (lend): an image of 768 tokens in 0.6 s. 30 hot experts a layer
    (38 without the encoder). Decode 65.5 tok/s (70.2 without).
  - CPU (--mmproj-gpu off): 6.6-7.5 s an image. The program of the encoder
    now has its own team (team_threads). Before, it had 1 thread
    (OMP_NUM_THREADS=1 beside the GPU): 83-94 s.
  - 3 questions on 2 screenshots: the text of a dialog, the files in a
    window, and the data of a web page. The answers are correct with each
    encoder and with each weights file.
- Open: the KL of the GPU on long prompts (find the source of the 1.5e-5).
  The golden runs of Qwen3.8-Flash-Next must be made again: the float32 keys
  and the count of layers change its bits. Open also: a KL check of the image
  rows against the reference.

## Single-socket AVX-512 (no VNNI) + Pascal (Quadro P6000)

Tested on `Qwen4-35B-A3B-UD-Q6_K_XL` (40 layers of `Q6_K` routed experts, `Q8_0` dense and MTP
layer, 175/256 hot experts per layer on GPU, 5.85 s load) on Xeon W-2133 (6c/12t, AVX-512BW
without VNNI, 52.8 GB/s STREAM) + Quadro P6000 (`sm_61`, 24 GB):

- **CPU (`dot2/avx512.c`, `tiles.c`, `x16f.c`, `moe_part.c`):**
  - Added single-pass 4-rows-at-a-time AVX-512BW `kq2_rows4_q6k` (with `n == 1` fast path
    `kq2_rows4_q6k_1`, no 16 KB stack array/probe, software prefetch) and wired `KQ2_ROWS4` in
    `x16f.c`; 55 MB `Q6_K` DRAM bandwidth rose from 29.6 -> 40.9 GB/s (`t=1`), 17.1 -> 38.2 GB/s
    (`t=3`), 13.2 -> 32.4 GB/s (`t=4`), `rel_rms <= 3e-6` vs `kq2_q6k`. `k_await` on a decode step
    dropped 2.22x (40.1 -> 18.1 ms over 5 steps; median 117.8 -> 6.2 us). Zero change to VNNI.
  - Fixed `am` variable shadowing in `moe_part.c` (`am` -> `amode`) that broke compilation on
    `KQ_DN_UNIT` (`kq_rows_n2`).
- **Pascal GPU (`sm_61`, guarded by `KQ_PASCAL_LD` / `!g->tc`):**
  - Dedicated 2-blocks/SM `kt_tile_dp4a_q8r_nu` (`K_STEP=64`, 16.9 KB smem, no `bs -> dw` copy)
    for `k_kq_dp4a<KT_Q8R, 0>` in `qmoe_dp4a.cuh`/`qmoe_dp4a.cu`: `k_kq_dp4a<0, 0>` on 512-token
    prefill dropped 1.50x (405.5 -> 270.3 ms).
  - Pascal cache-hint loads (`kq_ldcg`/`kq_ldca`/`kq_ldx4`) in `i8x.cu` (`kq_rows_q8r_fast`),
    `hyperconn.cu` (`k_hc_pre_{down,up}_q8_t`), and `deltanet.cu` (`kqh_q6k_row1_i8_half`,
    `kqh_q8r_row_i8_nt`; `kqh_q6k_row2_i8` kept plain loads to stay within its 32-reg bound).
- **Results (`Qwen4-35B-A3B-UD-Q6_K_XL`, baseline -> tuned):**
  - Warm prefill 512 / 2000: `402.4 -> 497.3 tok/s` (+23.6%) / `583.5 -> 661.2 tok/s` (+13.3%).
  - Plain decode (`tg64`): `40.12 -> 45.55 tok/s` (median `24.93 -> 21.95 ms`, +13.5%).
  - MTP `K=1 / K=2 / K=3`: `52.83 -> 55.38` / `52.37 -> 54.43` / `41.78 -> 46.61 tok/s` (+11.6% at K=3).

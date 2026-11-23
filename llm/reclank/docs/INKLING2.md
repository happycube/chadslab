# Using Inkling 2 Mini

This note tells how to run Inkling 2 Mini (`thinkingmachines/Inkling-2-Mini`)
in reclank. `INKLING2_PLAN.md` gives the port: the model, the kernels, and
every measurement.

## The model

- A looped mixture of experts: 24 layers of weights, and layers 6-17 run
  three times, so 48 layer visits a token.
- Experts in NVFP4 (layers 0-19) and MXFP8 (layers 20-23), as the checkpoint
  stores them. The other matrices are BF12 on the GPU (the bfloat16 values,
  12.25 bits each).
- A vision tower in the checkpoint, tools, reasoning, and a DSpark drafter
  (`mtp.safetensors`).
- The download is 19.5 GB, plus 0.64 GB for the drafter.

## What you need

- An NVIDIA GPU with 24 GB. Every expert stays on the card. The tests ran on
  an RTX 3090. Other cards are not tested. The model has no CPU path (the
  CPU code in `reclank/models/inkling2/model.py` is the reference only).
- Python with NumPy, Jinja2 (the chat template), regex (the tokenizer), and
  Pillow (images). SciPy is optional: it makes the GELU of the CPU reference faster.

## Get the model

```sh
hf download thinkingmachines/Inkling-2-Mini --local-dir ~/models/Inkling-2-Mini
```

`python -m reclank.setup --model inkling2-mini --download` does the same.

## Start the server

```sh
scripts/serve_inkling2.sh -d --ctx 131072      # in the background; the log is in ~/.cache/reclank/
./start.sh ~/models/Inkling-2-Mini --ctx 131072  # the same, through start.sh
```

- The server is at `http://127.0.0.1:8080/v1`. The model name is
  `inkling-2-mini`. The key is `change-me` unless you set `KEY`.
- The default context is 32768 tokens. 131072 is the most that fits on a
  24 GB card with every expert on the GPU, and it leaves about 0.9 GB free.
- The start takes about 25 s.
- `scripts/serve_inkling2.sh` stops a reclank server on the port first, so it
  also restarts one. It reads `INKLING` (the checkpoint folder, default
  `~/models/Inkling-2-Mini`), `HOST`, `PORT`, `LOG`, `KEY`, and `PY`.
- Set `PY=` to a Python that has the regex module, if the default `python3`
  does not have it. Without it, the script stops with a message.

## More passes of the loop

`--loops N` sets the passes of layers 6-17. The checkpoint uses 3 (48 layer
visits a token). Each pass uses the same weights. The model was trained
with 3 passes, so another count is an experiment.

```sh
scripts/serve_inkling2.sh -d --loops 6 --ctx 81920
```

| | 3 passes | 6 passes |
|---|---|---|
| Layer visits a token | 48 | 84 |
| Cache a token | 32 KB | 56 KB |
| Longest context, every expert on a 24 GB card | 131072 | 81920 |
| Decode, short context | 76 tok/s | 44 tok/s |
| Decode, a full context | 51 tok/s at 128K | 33 tok/s at 80K |
| Prompt, a full context | 952 tok/s at 128K | 584 tok/s at 80K |

The drafter (`--mtp`) works only with 3 passes. The server stops with a
message if you use both. `scripts/check_inkling2_loops.py` compares the GPU
with the CPU reference at the same count of passes.

## Requests

- **Chat:** any OpenAI compatible client. The roles are `system` (or
  `developer`), `user`, `assistant`, and `tool`.
- **Images:** send `image_url` parts as a data URL or an http(s) URL. Do not
  use `--mmproj`: the tower comes from the checkpoint. The tower takes 0.1 to
  0.8 s an image. `RECLANK_INK_VISION_GPU=0` runs the tower on the CPU (20 s
  or more an image).
- **Reasoning:** the server puts the thought in `reasoning_content`. The
  default level is high. Set `reasoning_effort` to none, minimal, low, medium,
  high, xhigh, or max. `--thinking` sets the default of the server.
- **Room to answer:** the model often thinks at effort none too. Give
  `max_tokens` some room (the default is 8192). A small limit can end the
  turn before the answer starts.
- **Sampling:** the defaults of the checkpoint, temperature 1.0 and top_p 1.0.
  With the temperature alone (or greedy), the GPU picks the token
  (`rc_gpu_sample_row`), from the same random draw as the host sampler.
  `top_k`, `top_p`, `min_p`, and the penalties use the host sampler.
  `RECLANK_INK_GPU_SAMPLE=0` uses the host sampler for every request.
- **Tools:** send the OpenAI `tools` field. The answer has `tool_calls`.

## Speed on an RTX 3090

| What | Speed |
|---|---|
| Decode, 700 tokens of context | 76 tok/s |
| Decode, 16K tokens of context | 70 tok/s |
| Decode, 128K tokens of context | 51 tok/s |
| Prompt, 2000 tokens | 1400 tok/s |
| Prompt, 13000 tokens | 1330 tok/s |
| Prompt, 128000 tokens | 950 tok/s (134 s) |
| Image tower | 0.1-0.8 s an image |

The drafter (`--mtp N`) is off by default. Each round, the server uses 0 to
N drafts: the count that gives the most tokens a second on the recent
rounds. With 0 drafts, a round is a plain step. Its gain depends on the
text:

| Text (700 tokens, temperature 1.0, thinking high) | Plain | `--mtp 3` (two runs) |
|---|---|---|
| A hash table with Python code | 74.2 tok/s | 85.7, 74.0 tok/s |
| Three haiku | 74.5 tok/s | 79.4, 82.8 tok/s |
| The French Revolution in 200 words | 73.6 tok/s | 71.2, 71.0 tok/s |

- A check of 3 tokens costs about 1.7 steps, because each token reads its
  own experts.
- `RECLANK_MTP_ADAPT=0` uses N drafts in each round. On the French
  Revolution text, that gave 60 tok/s.
- At a temperature above 0, the server samples the drafts and keeps each
  one by the rejection rule of vLLM. The text has the distribution of
  plain decode, but not the same tokens for a seed.
  `RECLANK_MTP_REJECT=0` uses the old rule (a draft must equal the sample).
- With the drafter, the longest context with every expert on a 24 GB card
  is 114688 tokens.

## Accuracy

Against the float32 reference of the HF model code, the KL of a decode step
has a median of about 8e-5. A 2000-token document has a median of 3.8e-4.
The vision tower has a cosine median of 0.9999994 against the HF float32
tower.

## Checks

These need the GPU free (stop the server first):

```sh
python scripts/check_inkling2_gpu.py         # steps, a chat, a 2000-token document
python scripts/check_inkling2_ops.py         # each GPU record against the CPU
python scripts/check_inkling2_vision_gpu.py  # the vision tower
python scripts/check_inkling2_dspark.py      # the drafter gives plain decode's tokens
python scripts/check_inkling2_sample.py      # the GPU sampler against the host sampler
python scripts/check_inkling2_reject.py      # rejection sampling of the drafts (distributions, speed)
PASSES=6 python scripts/check_inkling2_loops.py  # another count of passes against the CPU reference
```

## Limits

- The GPU only, with 24 GB.
- One request at a time, as for every family. The server keeps other
  conversations in host memory (`--contexts`).

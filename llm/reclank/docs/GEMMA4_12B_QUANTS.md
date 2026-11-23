# Gemma 4 12B: use unsloth's Q4_0, not Google's

**Use `unsloth/gemma-4-12B-it-qat-GGUF` (`gemma-4-12B-it-qat-UD-Q4_K_XL.gguf`) for the 12B in 4 bits. Do not use
Google's `google/gemma-4-12B-it-qat-q4_0-gguf` (`gemma-4-12b-it-qat-q4_0.gguf`).** Both are 4-bit files of the same
quantization-aware-trained (QAT) model. unsloth's file reproduces the trained weights. Google's file re-rounds 43% of
them onto the wrong grid and decodes measurably worse: its answers leave the original model's within about 20
tokens.

Measured on 2026-11-21 against Google's own unquantized QAT checkpoint
(`google/gemma-4-12B-it-qat-q4_0-unquantized`, bf16 safetensors).

## The numbers

Weight error against the unquantized checkpoint (all 329 matrices; 10 log10 of the error's energy over the weights'):

| File | Matrices | Token table (tied head) | Error |
|---|---|---|---|
| unsloth `gemma-4-12B-it-qat-UD-Q4_K_XL.gguf` (6.72 GB) | Q4_0 | Q4_0 | **-55.0 dB** (bf16 rounding: lossless) |
| Google `gemma-4-12b-it-qat-q4_0.gguf` (6.98 GB) | Q4_0 | Q6_K | **-26.4 dB** (token table -37.4) |
| reclank `ops.quantize_int4` of the checkpoint (9 of the matrices) | int4 | | -54.7 dB |
| BF12 (`scripts/convert_gemma4_bf12.py`) | BF12 | BF12 | exact |

The name of unsloth's file says Q4_K_XL, but all 329 of its 2-D tensors are Q4_0.

Decoding, 24 chats x 256 greedy tokens. The reference is the BF12 file on the GPU, which matches the CPU float32
original to KL 7e-10, with 8 of 8 answers identical. Each file is fed the reference's answers, and the table compares
its next-token distributions:

| File | KL mean | KL median | Top-1 agreement | Loss vs reference (nats/token) | Answers identical to the end |
|---|---|---|---|---|---|
| unsloth Q4_0 | 6.7e-4 | 9e-6 | 99.26% | +0.0005 ± 0.0003 | 7 / 24 |
| Google q4_0 | 2.5e-2 | 3.6e-4 | 95.8% | +0.024 ± 0.002 | 0 / 24 (they part within ~20 tokens) |

The weights alone, on the CPU with float32 activations (8 chats x 128 tokens, against the float32 original):

| File | KL mean | Top-1 agreement | Loss vs original | Answers identical to the end |
|---|---|---|---|---|
| unsloth Q4_0 | 2.5e-5 | 99.89% | -0.0001 ± 0.0001 | 7 / 8 |
| Google q4_0 | 2.4e-2 | 95.65% | +0.023 ± 0.005 | 0 / 8 |

unsloth's small remaining gap on the GPU (6.7e-4 against 2.5e-5) comes from the GPU's int8 activations in its Q4_0
products, not from the file.

## Why Google's file is off

QAT trained every block of 32 weights onto a 4-bit grid: a step s per block, times codes -8 .. 7. A Q4_0 file is
lossless only if each block's stored scale d equals that step. Then each weight is d times its own code.

Google's file behaves as llama.cpp's reference Q4_0 rule does: d = the block's value of largest magnitude, divided
by -8. That rule recovers the trained step only when the block contains the code -8. Where the block's extreme is the code
+7, the rule gives d = 7s/8. Every other weight in the block then lands on a grid 7/8 as fine and is rounded again.
One such block of `layers.20.self_attn.q_proj`, in units of the trained step:

```
checkpoint  -1.00 -3.00  3.00 -3.00  0.00  0.00 -3.00  7.00 -1.00 -3.00  2.00 -1.00  5.00 -1.00  5.00  0.00
google      -0.88 -2.62  2.62 -2.62  0.00  0.00 -2.62  7.00 -0.88 -2.62  1.75 -0.88  5.25 -0.88  5.25  0.00
unsloth     -1.00 -3.00  3.00 -3.00  0.00  0.00 -3.00  7.00 -1.00 -3.00  2.00 -1.00  5.00 -1.00  5.00  0.00
```

(The first 16 of its 32 weights. Google's values are multiples of 0.875: the code +7 is kept and the rest move.)

Over four matrices (layers 0, 10, 20, 41; 4.67 M blocks), taking unsloth's codes as the trained grid:

| Blocks | Share | Google's blocks exact | unsloth's blocks exact |
|---|---|---|---|
| without the code -8 | 39.7% | 0% | 99.5% |
| with the code -8 | 60.3% | 94% | 99.5% |
| all | | 56.7% (43.3% re-rounded) | 99.5% |

unsloth's export keeps the trained step in every block. Google's file also stores the token table as Q6_K, which is
not on the grid either (-37.4 dB).

## In reclank

- `scripts/serve_gemma12b.sh` serves the BF12 file by default: the exact original, at 16.5 tok/s on the P6000 (24-33
  with the MTP drafter; prompts ~170 tok/s).
- For 4 bits, give it unsloth's file. It is 1.6x faster at the same quality: 26.5 tok/s, 41-54 with the drafter,
  prompts 340-420 tok/s (the P6000 at 250 W).

  ```
  GEMMA=~/models/gemma-4-12B-unsloth-UD-Q4_K_XL/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf scripts/serve_gemma12b.sh
  ```

  The mmproj beside it (`mmproj-BF16.gguf`) is picked up for images.
- Google's q4_0 GGUFs of the other Gemma 4 QAT sizes have not been checked and may have the same problem. To check a
  file, compare it matrix by matrix with the unquantized checkpoint (`formats/gguf.GGUF.get` against
  `formats/safetensors.SafeTensors.get`). A file on the grid gives about -55 dB; a re-rounded one, -26 dB.

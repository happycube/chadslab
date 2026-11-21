#!/usr/bin/env python3
"""The golden dumps of Inkling 2 Mini (docs/INKLING2_PLAN.md phase 0): transformers PR 51050
(head 6173a2f6, the HF model's own forward: weights dequantized to BF16, A16), on the CPU.

Needs Python >= 3.11 with torch and that transformers, e.g. a venv:

    python3.13 -m venv V && V/bin/pip install torch==2.11.0 --index-url \\
        https://download.pytorch.org/whl/cpu
    V/bin/pip install numpy safetensors "transformers @ https://github.com/huggingface/\\
        transformers/archive/6173a2f679ff4ed393afc499aefc569da7e68bc1.tar.gz"
    V/bin/python scripts/inkling2_hf_dump.py [--model DIR] [--out DIR] [--only NAME,...]

For each prompt, OUT/NAME.npz holds:
- ids: the prompt (int32);
- logits: every position's, after the softcap (float32; float16 for "doc");
- hidden: each of the 48 visits' outputs (output_hidden_states) at the positions in hpos
  (float32);
- gen: a greedy continuation (the cache path of generate; "chat" only), and gen_logits: the
  logits of its steps;
- full_logits: one forward of ids + gen without a cache, at the positions of gen (the
  cache path against the whole forward).

The prompts:
- chat: the chat template with one user message (effort 0.9);
- text: a sentence of plain text;
- doc: the first 2000 tokens of this repository's docs/*.md (the window of 1024 and the
  relative extent are crossed).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHA = "6173a2f679ff4ed393afc499aefc569da7e68bc1"


def prompts(tok):
    chat = tok.apply_chat_template(
        [{"role": "user", "content": "Explain in one sentence why the sky is usually blue."}],
        add_generation_prompt=True, tokenize=True)
    chat = list(chat["input_ids"] if hasattr(chat, "keys") else chat)
    text = tok.encode("The quick brown fox jumps over the lazy dog. Then it ran into the forest, "
                      "where the trees were tall and the light was green.", add_special_tokens=False)
    doc = "".join(open(f).read() for f in sorted(glob.glob(os.path.join(ROOT, "docs", "*.md"))))
    doc = tok.encode(doc, add_special_tokens=False)[:2000]
    return {"chat": (chat, 48), "text": (text, 0), "doc": (doc, 0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("~/models/Inkling-2-Mini"))
    ap.add_argument("--out", default=os.path.expanduser("~/models/Inkling-2-Mini-ref/dumps"))
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    import transformers
    from transformers import AutoTokenizer, Inkling2LoopForConditionalGeneration

    os.makedirs(a.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    todo = prompts(tok)
    if a.only:
        todo = {k: v for k, v in todo.items() if k in a.only.split(",")}
    t0 = time.time()
    model = Inkling2LoopForConditionalGeneration.from_pretrained(a.model, dtype=torch.bfloat16)
    model.eval()
    print("loaded in %.0f s (transformers %s)" % (time.time() - t0, transformers.__version__), flush=True)
    meta = {"transformers": transformers.__version__, "pr_head": SHA, "torch": torch.__version__,
            "dtype": "bfloat16", "device": "cpu"}
    with torch.inference_mode():
        for name, (ids, ngen) in todo.items():
            t0 = time.time()
            x = torch.tensor([ids])
            out = model(input_ids=x, output_hidden_states=True, use_cache=False)
            n = len(ids)
            hpos = np.arange(n) if n <= 64 else np.unique(np.r_[np.arange(16), np.arange(n - 64, n),
                                                                np.arange(1016, 1032)])
            hs = out.hidden_states
            res = {"ids": np.array(ids, np.int32), "hpos": hpos.astype(np.int32),
                   "hidden": np.stack([h[0, hpos].float().numpy() for h in hs]),
                   "logits": out.logits[0].float().numpy().astype(np.float16 if name == "doc" else np.float32)}
            print("%s: %d tokens, %d hidden entries, forward %.0f s" % (name, n, len(hs), time.time() - t0),
                  flush=True)
            if ngen:
                t0 = time.time()
                g = model.generate(input_ids=x, max_new_tokens=ngen, do_sample=False,
                                   output_logits=True, return_dict_in_generate=True)
                gen = g.sequences[0, n:].numpy()
                res["gen"] = gen.astype(np.int32)
                res["gen_logits"] = torch.stack(g.logits)[:, 0].float().numpy()
                full = model(input_ids=g.sequences, use_cache=False).logits[0].float().numpy()
                res["full_logits"] = full[n - 1:n - 1 + len(gen)]
                print("%s: generated %d tokens in %.0f s: %r" % (name, len(gen), time.time() - t0,
                                                                 tok.decode(gen)), flush=True)
            np.savez(os.path.join(a.out, name + ".npz"), **res)
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())

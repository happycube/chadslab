#!/usr/bin/env python3
"""The speed of Hy4-flash on the GPU (Hy4GPU): prefill of real text (the files of docs/ as a user
message of the chat template, no thinking) at each --sizes, then --steps greedy decode steps at that
depth (the last half timed).

    OMP_NUM_THREADS=1 RECLANK_GPU_CPU_THREADS=40 python scripts/bench_hy4.py \\
        ~/models/Hy4-flash-GGUF/Hy4-flash-Q4_K_M-00001-of-00002.gguf --sizes 1000
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# the tokens of the chat template (the file's: hy_start, user, hy_middle ... hy_end, the assistant's
# turn and an empty think part: no_think)
USER = [120000, 3717, 120001]
ASSISTANT = [120025, 120000, 611, 10372, 120001, 120029, 120030]


def text_ids(path, n):
    """A prompt of n tokens: the docs of this repository (real text) as a user message (the tokenizer
    of the first part's header)."""
    from reclank.formats.gguf import GGUF, bpe_tokenizer_data
    from reclank.models.qwen.tokenizer import QwenTokenizer
    tok = QwenTokenizer(bpe_tokenizer_data(GGUF(path, stage=False)))
    doc = "".join(open(f).read() for f in sorted(glob.glob(os.path.join(ROOT, "docs", "*.md"))))
    body = tok.encode(doc)[:max(1, n - len(USER) - len(ASSISTANT))]
    return USER + body + ASSISTANT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--sizes", default="1000")
    ap.add_argument("--steps", type=int, default=64)
    a = ap.parse_args()
    from reclank.models.hy4.gpu import Hy4GPU
    from reclank.models.hy4.program import Hy4Prog
    sizes = [int(x) for x in a.sizes.split(",")]
    # (room for a prompt's mixed group of a power of two rows, as a server's cache has: a cache of just the
    # prompt and the steps sent the rest of the prompt to small groups)
    ctx = -(-max(sizes) // 1024) * 1024 + a.steps + 16
    t0 = time.time()
    m = Hy4Prog(a.model)
    dev = Hy4GPU(m, ctx=ctx)
    print("the GPU model in %.0f s (%d hot experts a layer)" % (time.time() - t0, dev.n_slots), flush=True)
    for n in sizes:
        ids = text_ids(a.model, n)
        cache = m.cache(ctx)
        dev.attach(cache)
        t0 = time.time()
        dev.prefill(ids)
        tok = int(dev.argmax(1)[0])
        dt = time.time() - t0
        print("PREFILL %d tokens: %.2f s (%.0f tok/s)" % (len(ids), dt, len(ids) / dt), flush=True)
        pos, half, t1 = len(ids), a.steps // 2, None
        for j in range(a.steps):
            if j == half:
                t1 = time.time()
            dev.step(tok, pos)
            tok = int(dev.argmax(1)[0])
            pos += 1
        dt = time.time() - t1
        print("DECODE at %d: %.1f ms a step (%.2f tok/s)" % (n, 1000 * dt / (a.steps - half),
                                                            (a.steps - half) / dt), flush=True)


if __name__ == "__main__":
    main()

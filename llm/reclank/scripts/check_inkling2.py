#!/usr/bin/env python3
"""Check the CPU reference of Inkling 2 Mini (reclank/models/inkling2/model.py) against the
golden dumps of transformers PR 51050 (scripts/inkling2_hf_dump.py), and write its own float32
logits (DUMPS/ref_NAME.npz: the golden of the GPU, docs/INKLING2_PLAN.md phase 1).

    python scripts/check_inkling2.py [--dumps DIR] [--only text,chat,doc]

- text: the prompt whole: the logits (KL, top-1) and the 49 hidden entries.
- chat: the prompt whole, then HF's 48 greedy tokens one at a time through the cache, against
  HF's generate logits; the greedy token of each step.
- doc: 2000 tokens whole, then in two parts (1000 + 1000: the window of 1024 and the relative
  extent crossed inside the cache), against HF and against the whole.

HF runs in BF16 (its own cache against its whole forward: KL mean 2.3e-3), and its BF16 flips some
expert choices at near ties, so the bound is on the median (report); the reference's parts against
its own whole are held tight.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from reclank.models.inkling2.model import Inkling2Model  # noqa: E402


def lsm(x):
    x = np.asarray(x, np.float64)
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def kl(ref, ours):
    a, b = lsm(ref), lsm(ours)
    k = (np.exp(a) * (a - b)).sum(-1)
    return k, a.argmax(-1) == b.argmax(-1)


def report(name, ref, ours, tight=False):
    """HF (BF16) against the float32 reference: KL median below 5e-3, mean below 5e-2, top-1 90% or more.
    A few positions go far: an expert choice at a near tie (a margin of 1e-5 to 1e-3 between the 8th and
    9th scores) that HF's BF16 activations flip, after which that position's error grows (the chat
    prompt's position 19: experts 112 and 81 at 0.12203 and 0.12230 in layer 1, KL 0.45 at the logits).
    tight (the reference against itself, a cache path against the whole): KL mean below 1e-4."""
    k, same = kl(ref, ours)
    print("  %-34s KL median %.2e mean %.2e max %.2e, top-1 %d/%d" % (
        name, np.median(k), k.mean(), k.max(), same.sum(), len(same)), flush=True)
    if tight:
        return k.mean() < 1e-4 and same.all()
    return np.median(k) < 5e-3 and k.mean() < 5e-2 and same.mean() >= 0.9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("~/models/Inkling-2-Mini"))
    ap.add_argument("--dumps", default=os.path.expanduser("~/models/Inkling-2-Mini-ref/dumps"))
    ap.add_argument("--only", default="text,chat,doc")
    a = ap.parse_args()
    m = Inkling2Model(a.model)
    ok = True
    for name in a.only.split(","):
        z = np.load(os.path.join(a.dumps, name + ".npz"))
        ids = z["ids"]
        print("%s: %d tokens" % (name, len(ids)), flush=True)
        m.reset()
        t0 = time.time()
        lg, hs = m.forward(ids, hidden=True)
        print("  whole: %.0f s" % (time.time() - t0), flush=True)
        ok &= report("logits (HF)", z["logits"], lg)
        out = {"ids": ids, "logits": lg.astype(np.float32)}
        if name == "text":
            err = [float(np.abs(hs[v][z["hpos"]] - z["hidden"][v]).max() / np.abs(z["hidden"][v]).max())
                   for v in range(len(hs))]
            print("  hidden entries: rel err max %.2e (entry %d), median %.2e" % (
                max(err), int(np.argmax(err)), float(np.median(err))), flush=True)
            ok &= max(err) < 0.1
        if name == "chat":
            gen = z["gen"]
            t0 = time.time()
            steps = [m.forward(gen[j:j + 1])[0] for j in range(len(gen) - 1)]
            steps = np.stack([lg[-1]] + steps)
            print("  %d steps: %.0f s" % (len(gen) - 1, time.time() - t0), flush=True)
            ok &= report("steps through the cache (HF)", z["gen_logits"], steps)
            greedy = (steps.argmax(-1) == gen).sum()
            print("  greedy = HF's tokens: %d/%d" % (greedy, len(gen)), flush=True)
            out["gen"], out["gen_logits"] = gen, steps.astype(np.float32)
        if name == "doc":
            m.reset()
            t0 = time.time()
            part = np.concatenate([m.forward(ids[:1000]), m.forward(ids[1000:])])
            print("  in 2 parts: %.0f s" % (time.time() - t0), flush=True)
            ok &= report("2 parts (HF)", z["logits"], part)
            d = np.abs(part - lg).max()
            # (information: a near tie of the router between float32 product shapes moves a position's
            # unlikely logits; the KL below is the check)
            print("  2 parts against whole: max |logit diff| %.2e" % d, flush=True)
            ok &= report("2 parts (whole)", lg, part, tight=True)
        np.savez(os.path.join(a.dumps, "ref_%s.npz" % name), **out)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

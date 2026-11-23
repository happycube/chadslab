#!/usr/bin/env python3
"""Inkling 2 Mini with another count of the loop's passes (--loops; Config passes, Inkling2Model n_passes):
the GPU's program against the float32 CPU reference at the same count, on the reference chat's prompt: the
prompt's last row and STEPS greedy steps (the reference: one forward of the prompt and the steps' tokens),
their KL and top-1. The checkpoint's 3 passes as the baseline, then PASSES (the bound: the median KL within
4x the baseline's or 2e-4).

    PASSES=6 python scripts/check_inkling2_loops.py
"""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reclank.models.inkling2.model import Inkling2Model
from reclank.models.inkling2.program import Inkling2Prog
from reclank.models.inkling2.gpu import Inkling2GPU

PATH = os.path.expanduser("~/models/Inkling-2-Mini")
ids = list(np.load(os.path.expanduser("~/models/Inkling-2-Mini-ref/dumps/ref_chat.npz"))["ids"])
STEPS, PASSES = int(os.environ.get("STEPS", "12")), int(os.environ.get("PASSES", "6"))


def kl(p_logits, q_logits):
    a, b = p_logits.astype(np.float64), q_logits.astype(np.float64)
    pa = np.exp(a - a.max()); pa /= pa.sum()
    lb = b - b.max(); lb -= np.log(np.exp(lb).sum())
    la = np.log(np.maximum(pa, 1e-300))
    return float((pa * (la - lb)).sum())


def run(passes):
    m = Inkling2Prog(PATH, passes=passes)
    g = Inkling2GPU(m, ctx=2048)
    g.attach(m.cache(2048)); g.prefill(ids)
    rows = [g.logits()]
    toks = [int(np.argmax(rows[0]))]
    t0 = time.time()
    for j in range(STEPS):
        g.step(toks[-1], len(ids) + j)
        rows.append(g.logits()); toks.append(int(np.argmax(rows[-1])))
    dt = (time.time() - t0) / STEPS
    g.close()
    del g, m
    ref = Inkling2Model(PATH, n_passes=passes).forward(ids + toks[:-1])[len(ids) - 1:]
    kls = [kl(r, o) for r, o in zip(ref, rows)]
    top = sum(int(np.argmax(r)) == int(np.argmax(o)) for r, o in zip(ref, rows))
    print("%d passes: KL median %.2e max %.2e, top-1 %d/%d; a step %.1f ms; %s" % (
        passes, np.median(kls), max(kls), top, len(rows), 1e3 * dt, toks[:8]), flush=True)
    if os.environ.get("ROWS"):
        print("  each row: " + " ".join("%.0e" % v for v in kls), flush=True)
    return float(np.median(kls)), top == len(rows)


base = run(3)[0] if os.environ.get("BASE", "1") != "0" else 1e-4
med, same = run(PASSES)
ok = med <= max(4 * base, 2e-4)
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)

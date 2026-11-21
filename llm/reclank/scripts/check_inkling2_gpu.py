#!/usr/bin/env python3
"""Inkling 2 Mini on the GPU (reclank/models/inkling2/gpu.py, docs/INKLING2_PLAN.md phase 3) against the
float32 CPU reference's logits (the dumps of scripts/check_inkling2.py: ref_text, ref_chat).

- text: 30 tokens as steps from position 0;
- chat: the prompt (26 tokens) as one group (prefill), its last logits; then HF's 47 greedy tokens
  as steps, against the reference's steps through its cache;
- doc: 2000 tokens through prefill's large groups (GP_KQ_GROUP_MOE; 1024 + 976 rows), every row's
  logits by the reference's float32 head on the host (KL median below 1e-3, mean 5e-3, top-1 95%).

The GPU's float32 sums are in other orders than the reference's: a near tie of the router (a margin
of 1e-6) can flip an expert (the chat prompt's layer 4, row 12: experts 67 and 91 at 0.0433773 and
0.0433747; HF took 67 there too), so the bound is on the median: KL median below 1e-4, mean below
5e-3, top-1 90% or more.

    python scripts/check_inkling2_gpu.py
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from reclank.models.inkling2.gpu import Inkling2GPU  # noqa: E402
from reclank.models.inkling2.program import Inkling2Prog  # noqa: E402

DUMPS = os.path.expanduser("~/models/Inkling-2-Mini-ref/dumps")


def lsm(x):
    x = np.asarray(x, np.float64)
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def report(name, ref, got):
    a, b = lsm(ref), lsm(got)
    k = (np.exp(a) * (a - b)).sum(-1)
    same = a.argmax(-1) == b.argmax(-1)
    print("  %-36s KL median %.2e mean %.2e max %.2e, top-1 %d/%d" % (
        name, np.median(k), k.mean(), k.max(), same.sum(), len(same)), flush=True)
    return np.median(k) < 1e-4 and k.mean() < 5e-3 and same.mean() >= 0.9


def main():
    m = Inkling2Prog(os.path.expanduser("~/models/Inkling-2-Mini"))
    t0 = time.time()
    g = Inkling2GPU(m, ctx=2048)
    print("loaded in %.0f s: resident %s (%d of %d experts a layer)" % (time.time() - t0, g.resident, g.n_slots,
                                                                         g.E), flush=True)
    ok = g.resident
    z = np.load(os.path.join(DUMPS, "ref_text.npz"))
    g.attach(m.cache(2048))
    out = []
    for p, tok in enumerate(z["ids"]):
        g.step(int(tok), p)
        out.append(g.logits())
    print("text:")
    ok &= report("30 steps", z["logits"], np.stack(out))
    z = np.load(os.path.join(DUMPS, "ref_chat.npz"))
    ids, gen = list(z["ids"]), z["gen"]
    g.attach(m.cache(2048))
    g.prefill(ids)
    out, times = [g.logits()], []
    print("chat:")
    ok &= report("the prompt as a group (its last)", z["logits"][-1:], out[0][None])
    for j in range(len(gen) - 1):
        t1 = time.time()
        g.step(int(gen[j]), len(ids) + j)
        out.append(g.logits())
        times.append(time.time() - t1)
    ok &= report("then 47 steps", z["gen_logits"], np.stack(out))
    print("a step with its logits (the host's softcap): median %.1f ms" % (1e3 * np.median(times[3:])))
    # the doc: 2000 tokens through prefill's large groups (1024 + 976: the window and the sliding visits'
    # ring crossed), every row's logits by the reference's float32 head on the host
    from reclank.models.inkling2.model import Inkling2Model
    z = np.load(os.path.join(DUMPS, "ref_doc.npz"))
    ids = list(z["ids"])
    g.attach(m.cache(4096))
    rows, og = [], g.group

    def keep(tokens, pos, size=None, **kw):
        xn = og(tokens, pos, size, **kw)
        rows.append(xn)
        return xn
    g.group = keep
    t1 = time.time()
    g.prefill(ids)
    dt = time.time() - t1
    g.group = og
    xn = np.concatenate(rows)
    u = Inkling2Model(os.path.expanduser("~/models/Inkling-2-Mini")).unembed()
    lg = np.concatenate([np.tanh((xn[a:a + 250] @ u.T) / 30.0) * 30.0 for a in range(0, len(ids), 250)])
    print("doc (%d tokens, prefill %.1f s: %.0f tok/s with the first compiles):" % (len(ids), dt, len(ids) / dt))
    a, b = lsm(z["logits"]), lsm(lg)
    k = (np.exp(a) * (a - b)).sum(-1)
    same = a.argmax(-1) == b.argmax(-1)
    print("  %-36s KL median %.2e mean %.2e max %.2e, top-1 %d/%d" % (
        "all rows", np.median(k), k.mean(), k.max(), same.sum(), len(same)), flush=True)
    ok &= np.median(k) < 1e-3 and k.mean() < 5e-3 and same.mean() >= 0.95
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

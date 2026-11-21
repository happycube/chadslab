#!/usr/bin/env python3
"""The acceptance of Inkling 2 Mini's drafter (reclank/models/inkling2/dspark.py, the NumPy reference) on a greedy
continuation of the target (the chat dump: its prompt and HF's 48 greedy tokens): for each anchor in the answer,
the drafts that match the continuation in a row (0-7), for the variants of what the drafter code leaves open:

    taps   "visits": the stream entering visits 5, 23, 41 and the final normed state (TAPS);
           "out": the outputs of those visits (entering 6, 24, 42) and the final state
    embed  "norm": the anchor's embedding after the target's embed_norm; "raw": before it

    python scripts/inkling2_dspark_reference.py [--dump chat]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from reclank.models.inkling2.dspark import InklingDSpark  # noqa: E402
from reclank.models.inkling2.model import Inkling2Model  # noqa: E402

DUMPS = os.path.expanduser("~/models/Inkling-2-Mini-ref/dumps")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("~/models/Inkling-2-Mini"))
    ap.add_argument("--dump", default="chat")
    a = ap.parse_args()
    z = np.load(os.path.join(DUMPS, a.dump + ".npz"))
    seq = np.concatenate([z["ids"], z["gen"]]) if "gen" in z else z["ids"]
    n0 = len(z["ids"]) if "gen" in z else len(seq) // 2
    ref = Inkling2Model(a.model)
    cache = os.path.join(DUMPS, "ref_%s_seq_hidden.npy" % a.dump)
    if os.path.exists(cache):
        hs = np.load(cache)
    else:
        _lg, hs = ref.forward(seq, hidden=True)
        np.save(cache, hs)
    u = ref.unembed()

    def raw_embed(ids):
        return np.stack([ref.st.get_row("model.llm.embed.weight", int(t)) for t in ids])
    variants = [("visits", (5, 23, 41, 48), "norm", {}), ("visits", (5, 23, 41, 48), "norm", {"markov_hidden": "x"}),
                ("visits", (5, 23, 41, 48), "norm", {"local_causal": False}),
                ("visits", (5, 23, 41, 48), "norm", {"markov": False})]
    if os.environ.get("ALL"):
        variants += [("visits", (5, 23, 41, 48), "raw", {}), ("out", (6, 24, 42, 48), "norm", {})]
    for taps_name, idx, emb_name, kw in variants:
        emb = ref.embed if emb_name == "norm" else raw_embed
        d = InklingDSpark(a.model, emb, u, **kw)
        taps = np.stack([hs[k] for k in idx], axis=1)          # [n, 4, H]
        d.inject(taps[:n0], np.arange(n0))
        acc = []
        for p in range(n0, len(seq) - 1):
            toks, _lg = d.draft(int(seq[p]), p)
            want = seq[p + 1:p + 8]
            k = 0
            while k < min(len(toks), len(want)) and toks[k] == want[k]:
                k += 1
            acc.append(k)
            d.inject(taps[p:p + 1], np.arange(p, p + 1))
        acc = np.asarray(acc)
        print("taps %-6s embed %-4s %-26s: %d anchors, accepted mean %.2f of 7, %s" % (
            taps_name, emb_name, kw or "", len(acc), acc.mean(), np.bincount(acc, minlength=8).tolist()), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

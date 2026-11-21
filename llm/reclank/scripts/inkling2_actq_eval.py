#!/usr/bin/env python3
"""Phase 8 of docs/INKLING2_PLAN.md: the experts' activations quantized as SGLang serves them (NVFP4 by rows with the
four-over-six scale rule, MXFP8; RECLANK_INK_REF_ACTQ=1 of reclank/models/inkling2/model.py) against the reference's
A16 (the HF model's), on the doc dump (2000 tokens of docs/*.md): each one's negative log-likelihood of the next
token, and the KL between them and against HF's BF16.

    python scripts/inkling2_actq_eval.py [--n 2000]
"""
from __future__ import annotations

import argparse
import os
import sys
import time

os.environ["RECLANK_INK_REF_ACTQ"] = "1"
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from reclank.models.inkling2.model import Inkling2Model  # noqa: E402

DUMPS = os.path.expanduser("~/models/Inkling-2-Mini-ref/dumps")


def lsm(x):
    x = np.asarray(x, np.float64)
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args()
    z, r = np.load(os.path.join(DUMPS, "doc.npz")), np.load(os.path.join(DUMPS, "ref_doc.npz"))
    ids = z["ids"][:a.n]
    m = Inkling2Model(os.path.expanduser("~/models/Inkling-2-Mini"))
    t0 = time.time()
    lg = m.forward(ids)
    print("A4 forward: %d tokens %.0f s" % (len(ids), time.time() - t0), flush=True)
    np.savez(os.path.join(DUMPS, "ref_doc_actq.npz"), ids=ids, logits=lg.astype(np.float16))
    n = len(ids)
    for name, L in (("A16 (the reference)", r["logits"][:n]), ("A4/A8 (SGLang's)", lg), ("HF BF16", z["logits"][:n])):
        lp = lsm(L)
        nll = -lp[np.arange(n - 1), ids[1:]]
        print("%-22s nll %.4f (ppl %.3f), top-1 of the next token %.3f" % (
            name, nll.mean(), np.exp(nll.mean()), (lp[:-1].argmax(-1) == ids[1:]).mean()), flush=True)
    A, B, H = lsm(r["logits"][:n]), lsm(lg), lsm(z["logits"][:n])
    for name, P, Q in (("A16 against A4", A, B), ("HF against A4", H, B), ("HF against A16", H, A)):
        k = (np.exp(P) * (P - Q)).sum(-1)
        print("KL %-16s median %.2e mean %.2e, top-1 agree %.3f" % (name, np.median(k), k.mean(),
                                                                    (P.argmax(-1) == Q.argmax(-1)).mean()))
    return 0


if __name__ == "__main__":
    sys.exit(main())

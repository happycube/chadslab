#!/usr/bin/env python3
"""Inkling 2 Mini's drafter on the GPU (models/inkling2/gpu.py InklingDraftGPU; docs/INKLING2_PLAN.md phase 6):
the speculative greedy decode of the chat prompt (core/speculative.stream: verify groups, their commits of the
conv states) must give the plain steps' tokens; the acceptance and the speed of each count of drafts.

    python scripts/check_inkling2_dspark.py      # N=96 tokens, K=1,2,7 drafts a round (the second run timed)
    K=a3 ...                                     # AdaptiveDrafts of 0 .. 3 drafts a round (the server's --mtp 3)
"""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reclank.models.inkling2.program import Inkling2Prog
from reclank.models.inkling2.gpu import Inkling2GPU, InklingDraftGPU
from reclank.core.speculative import AdaptiveDrafts, QwenTarget, stream, greedy_pick
from reclank.models.qwen.dflash2 import DFlash2Drafter
z = np.load(os.path.expanduser("~/models/Inkling-2-Mini-ref/dumps/ref_chat.npz"))
ids, gen = list(z["ids"]), z["gen"]
N = int(os.environ.get("N", "96"))
m = Inkling2Prog("~/models/Inkling-2-Mini", drafter=True)
g = Inkling2GPU(m, ctx=2048)
print("resident", g.resident, flush=True)
d = InklingDraftGPU(g)
# plain steps
g.attach(m.cache(2048)); g.prefill(ids)
tok = int(np.argmax(g.logits())); plain = [tok]; t0 = time.time()
for j in range(N - 1):
    g.step(tok, len(ids) + j); tok = int(np.argmax(g.logits())); plain.append(tok)
tp = time.time() - t0
# speculative (the second run of each K timed: the first compiles the draft program and the verify groups)
ok = True
for K in os.environ.get("K", "1,2,7").split(","):
    for rep in range(2):
        g.attach(m.cache(2048)); g.prefill(ids)
        tok0 = int(np.argmax(g.logits()))
        st = {}
        nd = AdaptiveDrafts(range(0, int(K[1:]) + 1), start=int(K[1:])) if K.startswith("a") else int(K)
        t0 = time.time()
        out = list(stream(QwenTarget(g), DFlash2Drafter(d), tok0, None, len(ids), nd, greedy_pick, (), N, st))
        ts = time.time() - t0
    same = sum(1 for a, b in zip(out, plain) if a == b)
    if st.get("by_k"):
        print("  rounds by drafts: %s" % dict(sorted(st["by_k"].items())))
    print("K=%s: %d tokens %.2f s (%.1f tok/s), the same as plain: %d; rounds %d, accepted %.2f a round; drafts %.0f ms, "
          "verifies %.0f ms a round" % (K, len(out), ts, len(out) / ts, same, st["steps"], st["accepted"] / max(1, st["steps"]),
                                       1e3 * st["draft_s"] / st["steps"], 1e3 * st["verify_s"] / st["steps"]), flush=True)
    ok &= same == len(plain) == len(out)
print("plain: %d tokens %.2f s (%.1f tok/s)" % (len(plain), tp, len(plain) / tp))
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)

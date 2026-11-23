#!/usr/bin/env python3
"""Inkling 2 Mini's sampler on the GPU (models/inkling2/gpu.py DevLogits, rc_gpu_sample_row): on the steps of
the reference chat's answer, the GPU's token against the host's Sampler on the same row (np.asarray of it: the
row and its softcap on the host) from the same seed: greedy the same token always; at a temperature alone the
same draws of the generator, and the same token but at a near tie of the rounding (a few in 10^5 at most).
The time of a pick both ways.

    python scripts/check_inkling2_sample.py      # 24 steps, 2000 draws a row at T = 1.0 and 0.6
"""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reclank.core.sampling import Sampler
from reclank.models.inkling2.program import Inkling2Prog
from reclank.models.inkling2.gpu import Inkling2GPU

z = np.load(os.path.expanduser("~/models/Inkling-2-Mini-ref/dumps/ref_chat.npz"))
ids = list(z["ids"])
STEPS, DRAWS = int(os.environ.get("STEPS", "24")), int(os.environ.get("DRAWS", "2000"))
m = Inkling2Prog("~/models/Inkling-2-Mini")
g = Inkling2GPU(m, ctx=2048)
g.attach(m.cache(2048)); g.prefill(ids)
tok = int(np.argmax(g.logits()))
ok, diff, total, tg, tc = True, {1.0: 0, 0.6: 0}, 0, [], []
for j in range(STEPS):
    g.step(tok, len(ids) + j)
    dl = g.logits_dev()
    host = np.asarray(dl)
    a, b = dl.sample_dev(0.0, None), int(np.argmax(host))
    if a != b:
        print("step %d: greedy %d against np.argmax %d" % (j, a, b)); ok = False
    for t in diff:
        sg, sc = Sampler(temperature=t, seed=j), Sampler(temperature=t, seed=j)
        for _ in range(DRAWS // 2 if t != 1.0 else DRAWS):
            t0 = time.perf_counter(); x = sg(dl); t1 = time.perf_counter(); y = sc(host); t2 = time.perf_counter()
            tg.append(t1 - t0); tc.append(t2 - t1)
            diff[t] += x != y; total += t == 1.0
        if sg.rng.random() != sc.rng.random():
            print("step %d T=%.1f: the generators are not at the same draw" % (j, t)); ok = False
    tok = b
for t, d in diff.items():
    n = STEPS * (DRAWS if t == 1.0 else DRAWS // 2)
    print("T=%.1f: %d of %d draws differ (%.1e)" % (t, d, n, d / n))
    ok &= d / n < 1e-3
print("a pick: the GPU %.3f ms, the host %.3f ms (median)" % (1e3 * np.median(tg), 1e3 * np.median(tc)))
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)

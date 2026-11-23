#!/usr/bin/env python3
"""Rejection sampling of Inkling 2 Mini's drafter on the GPU (core/speculative.stream with reject_temp;
models/inkling2/gpu.py InklingDraftGPU sampled drafts, Inkling2GPU.spec_accept, rc_gpu_spec_accept), on the chat
prompt of the reference dumps at the temperature T:

- the drafts: the first draft of DRAWS rounds (seeds 0 ..) against q = softmax(softcap(the drafter's row) / T);
- the accept: with the target's verify rows of [token, d0, .., d{k-1}] and the drafter's rows fixed, d0 drawn from
  q_0 on the host (d1.. as drafted), the first token of DRAWS calls against p_0 = softmax(softcap(row 0) / T)
  (what rejection sampling must give: the plain decode's distribution), k = 1 and 3;
- the speed: N tokens of stream at T for K = 1, 2, 3 drafts against plain sampled steps (the GPU's sampler).

Each distribution: the total variation distance between the histogram and the distribution, against the TV of
as many draws from the distribution itself (numpy; the noise floor). PASS: within 1.5 times the floor + 0.01.

    python scripts/check_inkling2_reject.py      # T=1.0 DRAWS=20000 N=192 K=1,2,3
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reclank.backends.cuda.runtime import _check, lib  # noqa: E402
from reclank.core.sampling import Sampler  # noqa: E402
from reclank.core.speculative import QwenTarget, stream  # noqa: E402
from reclank.models.inkling2.gpu import Inkling2GPU, InklingDraftGPU  # noqa: E402
from reclank.models.inkling2.program import Inkling2Prog  # noqa: E402
from reclank.models.qwen.dflash2 import DFlash2Drafter  # noqa: E402

T = float(os.environ.get("T", "1.0"))
DRAWS = int(os.environ.get("DRAWS", "20000"))
N = int(os.environ.get("N", "192"))
KS = [int(v) for v in os.environ.get("K", "1,2,3").split(",")]

z = np.load(os.path.expanduser("~/models/Inkling-2-Mini-ref/dumps/ref_chat.npz"))
ids = list(z["ids"])
m = Inkling2Prog("~/models/Inkling-2-Mini", drafter=True)
g = Inkling2GPU(m, ctx=2048)
d = InklingDraftGPU(g)
cap = g.cfg.logit_cap


def dist(row):
    s = np.tanh(row.astype(np.float64) / cap) * cap / T
    e = np.exp(s - s.max())
    return e / e.sum()


def tv(counts, p):
    return 0.5 * np.abs(counts / counts.sum() - p).sum()


def floor(p, n, rng):
    return tv(np.bincount(rng.choice(p.size, n, p=p), minlength=p.size).astype(np.float64), p)


ok = True
rng = np.random.default_rng(7)
g.attach(m.cache(2048))
g.prefill(ids)
sm = Sampler(temperature=T, seed=3)
tok = sm(g.logits_dev())
p0 = len(ids)
# (sampled steps to a position where neither the drafter nor the target at the step before is nearly sure: the
# best of each below 0.8; at most 400)
for j in range(400):
    g.step(tok, p0)
    p0 += 1
    lg = np.asarray(g.logits())
    tok = sm(lg)
    d.draft(g.cache, tok, p0, 3, temp=T, seed=1)
    prog, gp = d.progs[3]
    gp.download("base")
    if dist(prog.names["base"][0]).max() < 0.8 and (lambda e: (e / e.sum()).max())(
            np.exp((lg.astype(np.float64) - lg.max()) / T)) < 0.8:
        break
print("position %d (%d sampled steps)" % (p0, j + 1), flush=True)

# 1. the drafts: draft 0 of each seed against q_0
k = 3
cnt = np.zeros(g.cfg.vocab)
t0 = time.time()
for s in range(DRAWS // 4):
    out = d.draft(g.cache, tok, p0, k, temp=T, seed=s * 0x9E3779B97F4A7C15 % (1 << 63))
    cnt[out[0]] += 1
prog, gp = d.progs[k]
gp.download("base")
q0 = dist(prog.names["base"][0])
a, f = tv(cnt, q0), floor(q0, int(cnt.sum()), rng)
good = a <= 1.5 * f + 0.01
ok &= good
print("drafts: %d rounds (%.1f s): TV %.4f against q_0, the floor %.4f (q_0's best %.3f) %s"
      % (cnt.sum(), time.time() - t0, a, f, q0.max(), "ok" if good else "FAIL"), flush=True)

# 2. the accept: the first token against p_0
for k in (1, 3):
    drafts = d.draft(g.cache, tok, p0, k, temp=T, seed=12345)
    prog, gp = d.progs[k]
    gp.download("base")
    Q = prog.names["base"][:k].copy()
    g.verify([tok] + drafts, p0)
    P = np.asarray(g.logits(k + 1)).reshape(k + 1, -1)    # (the softcap; the head's out stays on the device)
    e = np.exp((P[0].astype(np.float64) - P[0].max()) / T)
    pd = e / e.sum()
    qd = dist(Q[0])
    qptr, _n = d.qrows()
    cnt = np.zeros(g.cfg.vocab)
    kept = 0
    t0 = time.time()
    d0s = rng.choice(qd.size, DRAWS, p=qd)
    for it in range(DRAWS):
        dd = list(drafts)
        dd[0] = int(d0s[it])
        na, last = g.spec_accept(qptr, dd, T, rng.random(k + 1))
        cnt[dd[0] if na >= 1 else last] += 1
        kept += na >= 1
    g.commit(1)
    top = np.argsort(-pd)[:6]
    print("  top tokens: p_0 %s, the share %s, z %s" % (np.round(pd[top], 4), np.round(cnt[top] / DRAWS, 4),
          np.round((cnt[top] - DRAWS * pd[top]) / np.sqrt(DRAWS * pd[top] * (1 - pd[top])), 2)))
    a, f = tv(cnt, pd), floor(pd, DRAWS, rng)
    good = a <= 1.5 * f + 0.01
    ok &= good
    print("accept k=%d: %d calls (%.2f ms each): TV %.4f against p_0, the floor %.4f; draft 0 kept %.1f%% "
          "(sum min(p, q) %.1f%%; p_0's best %.3f) %s" % (k, DRAWS, 1e3 * (time.time() - t0) / DRAWS, a, f,
                                                       100.0 * kept / DRAWS, 100.0 * np.minimum(pd, qd).sum(),
                                                       pd.max(), "ok" if good else "FAIL"), flush=True)

# 3. the speed at T: plain sampled steps, then stream for each K (the second run of each timed)
g.attach(m.cache(2048))
g.prefill(ids)
sm = Sampler(temperature=T, seed=1)
t = sm(g.logits_dev())
t0 = time.time()
for j in range(N - 1):
    g.step(t, len(ids) + j)
    t = sm(g.logits_dev())
tp = time.time() - t0
print("plain at T=%.1f: %d tokens %.2f s (%.1f tok/s)" % (T, N, tp, N / tp), flush=True)
for K in KS:
    for rep in range(2):
        g.attach(m.cache(2048))
        g.prefill(ids)
        sm = Sampler(temperature=T, seed=2 + rep)
        tok0 = sm(g.logits_dev())
        st = {}
        t0 = time.time()
        out = list(stream(QwenTarget(g), DFlash2Drafter(d), tok0, None, len(ids), K, sm, (), N, st))
        ts = time.time() - t0
    print("K=%d at T=%.1f: %d tokens %.2f s (%.1f tok/s); rounds %d, accepted %.2f a round; drafts %.1f ms, "
          "verifies %.1f ms a round" % (K, T, len(out), ts, len(out) / ts, st["steps"],
                                        st["accepted"] / max(1, st["steps"]), 1e3 * st["draft_s"] / st["steps"],
                                        1e3 * st["verify_s"] / st["steps"]), flush=True)
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)

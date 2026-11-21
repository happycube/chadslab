#!/usr/bin/env python3
"""Nemotron-Labs-Sigma against the transformers dumps (scripts/sigma_reference.py).

    python scripts/check_sigma.py --write-prompts WORK/sigma/prompts.json
    (torch venv) python scripts/sigma_reference.py --model M --prompts WORK/sigma/prompts.json --out WORK/sigma/ref.npz
    python scripts/check_sigma.py --model M --ref WORK/sigma/ref.npz --engine ref|gpu|cpu

For each prompt: the encoder's last row; the denoise passes of the dump's fixed latent at three
gammas, without self-conditioning (l1) and with transformers' l1 conditional mean (l2): the KL of
the conditional logits (transformers' softmax against ours, the mean over the rows), the top-1
agreement, and the largest difference of the conditional mean and of x_guided; then the full
generate (DDIM-32, guidance 3, score temperature 0.3) with transformers' noise: the tokens that
agree. A result line a prompt, then PASS or FAIL (KL under --kl, every top-1 the same).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def prompts():
    """Two real prompts: a short question in the few-shot form of a base model's benchmarks, and the
    start of this tree's README (about 1.6K tokens) with a continuation cue."""
    readme = open(os.path.join(HERE, "README.md"), encoding="utf-8").read()
    return [
        "Question: A baker makes 24 muffins in the morning and 18 more in the afternoon. She sells 30 of "
        "them and gives 5 to a neighbor. How many muffins does she have left?\nAnswer: Let's think step by step.",
        readme[:6500] + "\n\nTo summarize the section above in one paragraph:",
    ]


def log_softmax(x):
    x = np.asarray(x, np.float64)
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def kl(ref, ours):
    a, b = log_softmax(ref), log_softmax(ours)
    return float(np.mean(np.sum(np.exp(a) * (a - b), -1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-prompts")
    ap.add_argument("--model")
    ap.add_argument("--ref")
    ap.add_argument("--engine", default="ref", choices=("ref", "gpu", "cpu"))
    ap.add_argument("--kl", type=float, default=1e-3)
    ap.add_argument("--only", type=int, default=None, help="one prompt")
    a = ap.parse_args()
    if a.write_prompts:
        json.dump(prompts(), open(a.write_prompts, "w"))
        print("wrote", a.write_prompts)
        return 0
    from reclank.models.sigma import sampler as S
    d = np.load(a.ref)
    t0 = time.time()
    if a.engine == "ref":
        from reclank.models.sigma.model import SigmaRef
        eng = SigmaRef(a.model, max_len=4096)
    elif a.engine == "cpu":
        from reclank.models.sigma.cpu import SigmaCPU
        eng = SigmaCPU(a.model, max_len=4096)
    else:
        from reclank.models.sigma.gpu import SigmaGPU
        eng = SigmaGPU(a.model, max_len=4096)
    print("load %.0f s; gamma bounds %.6f %.6f (transformers' %.6f %.6f)" % (
        time.time() - t0, eng.diff.gamma0, eng.diff.gamma1, *d["gamma"]), flush=True)
    if a.engine == "ref":
        dinv = float(np.abs(eng.inv - d["inv_freq"]).max())
        print("rope inv_freq: max diff %.3g" % dinv)
    ok = True
    s = S.Settings(steps=32, block=32, sampler="ddim", schedule="log_snr", guidance=3.0, score_temp=0.3, eos=())
    grid = eng.diff.grid(32)
    n_p = sum(1 for k in d.files if k.endswith("_ids"))
    for pi in range(n_p):
        if a.only is not None and pi != a.only:
            continue
        ids = [int(v) for v in d["p%d_ids" % pi]]
        eng.reset()
        t0 = time.time()
        last = eng.encode(ids, want_hidden=True)
        te = time.time() - t0
        if last is not None:
            er = float(np.abs(last[-1] - d["p%d_enc_last" % pi]).max() / np.abs(d["p%d_enc_last" % pi]).max())
            print("p%d: %d tokens, encode %.1f s, last row rel %.2e" % (pi, len(ids), te, er), flush=True)
        else:
            print("p%d: %d tokens, encode %.1f s" % (pi, len(ids), te), flush=True)
        z = d["p%d_z" % pi]
        for gi in (0, 16, 31):
            g = float(grid[gi])
            for lv in ("l1", "l2"):
                sc = None if lv == "l1" else d["p%d_g%d_l1_cm" % (pi, gi)]
                h, h_u = eng.diff.inputs(z, g, sc)
                r = eng.denoise(h, h_u, eng.diff.prior(z, g), want_logits=True)
                ref = d["p%d_g%d_%s_logits" % (pi, gi, lv)]
                k = kl(ref, r["logits"])
                top = float(np.mean(ref.argmax(-1) == r["am"]))
                xg = r["mean_u"] + np.float32(3.0) * (r["mean"] - r["mean_u"])
                dcm = float(np.abs(r["mean"] - d["p%d_g%d_%s_cm" % (pi, gi, lv)]).max())
                dxg = float(np.abs(xg - d["p%d_g%d_%s_xg" % (pi, gi, lv)]).max())
                ok &= k < a.kl and top == 1.0
                print("  gamma %2d %s: KL %.2e top-1 %.3f  mean %.2e  x_guided %.2e" % (gi, lv, k, top, dcm, dxg),
                      flush=True)
        # the full generate with transformers' noise
        noise = list(d["p%d_noise" % pi])
        q = {"i": 0}

        def take(shape):
            v = noise[q["i"]]
            q["i"] += 1
            return v.reshape(shape)
        eng.reset()
        want = [int(v) for v in d["p%d_gen" % pi]]
        st = S.Stats()
        t0 = time.time()
        got = S.generate(eng, ids, len(want), s, noise=take, stats=st)
        same = sum(1 for x, y in zip(got, want) if x == y)
        print("  generate: %d of %d tokens the same (%.1f s, %d passes)" % (same, len(want), time.time() - t0,
                                                                             st.passes), flush=True)
        if same != len(want):
            print("    ours:  ", got)
            print("    theirs:", want)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

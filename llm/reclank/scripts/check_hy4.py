"""Hy4Model (models/hy4/model.py) against llama.cpp's logits (scripts/hy4_ref.cpp).

    python scripts/check_hy4.py MODEL.gguf DIR NAME NGEN

DIR/hy4_NAME.ids: the prompt's ids; DIR/ref_NAME.logits and DIR/ref_NAME.gen: hy4_ref's output for
them. Prints the KL and top-1 of every prompt position, then NGEN greedy tokens against the
reference's; saves DIR/ours_NAME.npy (the prompt's logits)."""
import sys, time
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from reclank.models.hy4.model import Hy4Model
path, D, name, ngen = sys.argv[1], sys.argv[2].rstrip("/") + "/", sys.argv[3], int(sys.argv[4])
ids = [int(v) for v in open(D + "hy4_%s.ids" % name).read().split()]
m = Hy4Model(path)
V = m.cfg.vocab
ref = np.fromfile(D + "ref_%s.logits" % name, np.float32).reshape(-1, V)
gen_ref = [int(v) for v in open(D + "ref_%s.gen" % name).read().split()]
t0 = time.time()
ours = m.forward(ids, logits_all=True); np.save(D + "ours_%s.npy" % name, ours)
print("prompt %d tokens: %.1f s" % (len(ids), time.time() - t0), flush=True)

def kl(a, b):
    a = a.astype(np.float64); b = b.astype(np.float64)
    pa = np.exp(a - a.max(-1, keepdims=True)); pa /= pa.sum(-1, keepdims=True)
    lb = b - b.max(-1, keepdims=True); lb -= np.log(np.exp(lb).sum(-1, keepdims=True))
    la = np.log(pa + 1e-300)
    return (pa * (la - lb)).sum(-1)

k = kl(ref[:len(ids)], ours)
top = (ref[:len(ids)].argmax(-1) == ours.argmax(-1))
print("prompt: KL mean %.3g max %.3g, top-1 %d/%d" % (k.mean(), k.max(), top.sum(), len(ids)))
print("  worst positions:", np.argsort(-k)[:5], k[np.argsort(-k)[:5]])
gen = []
last = ours[-1]
for g in range(ngen):
    tk = int(last.argmax()); gen.append(tk)
    last = m.forward([tk])[0]
    kk = kl(ref[len(ids) + g][None], last[None])[0]
    print("gen %d: ours %d ref %d, KL of the next %.3g" % (g, tk, gen_ref[g], kk), flush=True)
print("greedy same: %d/%d" % (sum(a == b for a, b in zip(gen, gen_ref)), ngen))

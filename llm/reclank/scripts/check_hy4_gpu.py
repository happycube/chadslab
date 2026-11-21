"""Hy4GPU (models/hy4/gpu.py) against llama.cpp's logits (scripts/hy4_ref.cpp) and the reference
forward's (scripts/check_hy4.py: DIR/ours_NAME.npy, when it is there).

    OMP_NUM_THREADS=1 RECLANK_GPU_CPU_THREADS=40 python scripts/check_hy4_gpu.py MODEL.gguf DIR NAME NGEN [ROWS]

DIR/hy4_NAME.ids: the prompt's ids; DIR/ref_NAME.logits, DIR/ref_NAME.gen: hy4_ref's batch run;
DIR/ref1_NAME.logits: its run one token at a time (optional). The prompt runs as one group (the logits
of every row), then NGEN greedy steps. Prints the KL and top-1 of the prompt rows (the last ROWS of
them: a long prompt) against each reference, and the greedy tokens; saves DIR/gpu_NAME.npy."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from reclank.models.hy4.gpu import Hy4GPU  # noqa: E402
from reclank.models.hy4.program import Hy4Prog  # noqa: E402


def kl(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    la = a - a.max(-1, keepdims=True)
    la -= np.log(np.exp(la).sum(-1, keepdims=True))
    lb = b - b.max(-1, keepdims=True)
    lb -= np.log(np.exp(lb).sum(-1, keepdims=True))
    return (np.exp(la) * (la - lb)).sum(-1)


def main():
    path, D, name, ngen = sys.argv[1], sys.argv[2].rstrip("/") + "/", sys.argv[3], int(sys.argv[4])
    nrows = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    ids = [int(v) for v in open(D + "hy4_%s.ids" % name).read().split()]
    t0 = time.time()
    m = Hy4Prog(path)
    V = m.cfg.vocab
    ctx = max(4096, len(ids) + ngen + 16)
    dev = Hy4GPU(m, ctx=ctx)
    cache = m.cache(ctx)
    dev.attach(cache)
    print("load %.1f s, %d hot experts a layer" % (time.time() - t0, dev.n_slots), flush=True)
    t0 = time.time()
    n = len(ids)
    rows = min(n, nrows) if nrows else n
    dev.group(ids, 0)
    ours = dev.logits(rows=rows)
    if rows == 1:
        ours = ours[None]
    print("prompt %d tokens: %.2f s" % (n, time.time() - t0), flush=True)
    np.save(D + "gpu_%s.npy" % name, ours)
    refs = [("llama.cpp batch", D + "ref_%s.logits" % name), ("llama.cpp 1-by-1", D + "ref1_%s.logits" % name)]
    ref = None
    for label, f in refs:
        if os.path.exists(f):
            r = np.fromfile(f, np.float32).reshape(-1, V)
            ref = r if ref is None else ref
            k = kl(r[n - rows:n], ours)
            top = (r[n - rows:n].argmax(-1) == ours.argmax(-1)).sum()
            print("vs %s: KL mean %.3g max %.3g, top-1 %d/%d (the last %d rows)" % (label, k.mean(), k.max(), top,
                                                                                  rows, rows))
    if os.path.exists(D + "ours_%s.npy" % name):
        r = np.load(D + "ours_%s.npy" % name)[n - rows:n]
        k = kl(r, ours)
        print("vs the reference forward: KL mean %.3g max %.3g, top-1 %d/%d" % (
            k.mean(), k.max(), (r.argmax(-1) == ours.argmax(-1)).sum(), rows))
    gen_ref = [int(v) for v in open(D + "ref_%s.gen" % name).read().split()]
    gen, last, ks = [], ours[-1], []
    t0 = time.time()
    for s in range(ngen):
        tk = int(last.argmax())
        gen.append(tk)
        dev.step(tk, n + s)
        last = dev.logits()
        if ref is not None and n + s < ref.shape[0]:
            ks.append(kl(ref[n + s][None], last[None])[0])
    dt = time.time() - t0
    print("greedy: %s" % gen)
    print("greedy same as llama.cpp: %d/%d; steps %.1f ms each; KL of the steps mean %.3g" % (
        next((i for i, (a, b) in enumerate(zip(gen, gen_ref)) if a != b), min(len(gen), len(gen_ref))),
        ngen, 1000 * dt / max(ngen, 1), float(np.mean(ks)) if ks else float("nan")))


if __name__ == "__main__":
    main()

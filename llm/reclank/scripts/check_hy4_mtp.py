"""Hy4-flash's MTP block (blk.42: models/hy4/model.py Hy4Model.mtp, the GPU's Hy4GPU.mtp) and the MTP
decode on the GPU (speculative.stream: verify groups, commit).

    python scripts/check_hy4_mtp.py ref MODEL.gguf DIR NAME          # the CPU reference: DIR/mtp_ref_NAME.npy
    OMP_NUM_THREADS=1 RECLANK_GPU_CPU_THREADS=40 python scripts/check_hy4_mtp.py gpu MODEL.gguf DIR NAME NGEN [DRAFTS]

DIR/hy4_NAME.ids: the prompt's ids. The rows of the MTP block are those of the prompt: row j the token
at j and the head's input of the model at j - 1 (zeros at 0); its logits predict the token at j + 1.
ref: the reference forward's rows, saved. gpu: the GPU block's rows against them (KL, top-1), the
drafts' top-1 against the prompt's tokens two ahead, then NGEN greedy tokens of the MTP decode
(for each of DRAFTS, e.g. 1,2,3: the drafts a round; default 3) against the plain greedy decode: the same tokens, the drafts
accepted, the time."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402


def kl(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    la = a - a.max(-1, keepdims=True)
    la -= np.log(np.exp(la).sum(-1, keepdims=True))
    lb = b - b.max(-1, keepdims=True)
    lb -= np.log(np.exp(lb).sum(-1, keepdims=True))
    return (np.exp(la) * (la - lb)).sum(-1)


def ref(path, D, name):
    from reclank.models.hy4.model import Hy4Model
    ids = [int(v) for v in open(D + "hy4_%s.ids" % name).read().split()]
    m = Hy4Model(path)
    t0 = time.time()
    m.forward(ids, logits_all=True)
    h = m.last_h
    hp = np.concatenate([np.zeros((1, h.shape[1]), np.float32), h[:-1]])
    lg, _hm = m.mtp(hp, ids)
    np.save(D + "mtp_ref_%s.npy" % name, lg)
    print("reference: %d rows, %.1f s; drafts' top-1 = the next token: %d/%d" % (
        len(ids), time.time() - t0, (lg[:-1].argmax(-1) == np.asarray(ids[1:])).sum(), len(ids) - 1))


def gpu(path, D, name, ngen, drafts):
    from reclank.core.speculative import QwenMTPDrafter, QwenTarget, RowPicker, greedy_pick, stream
    from reclank.models.hy4.gpu import Hy4GPU
    from reclank.models.hy4.program import Hy4Prog
    ids = [int(v) for v in open(D + "hy4_%s.ids" % name).read().split()]
    n = len(ids)
    t0 = time.time()
    m = Hy4Prog(path)
    ctx = max(4096, n + ngen + 64)
    dev = Hy4GPU(m, ctx=ctx, mtp=True)
    dev.attach(m.cache(ctx))
    print("load %.1f s, %d hot experts a layer, MTP %s (%d slots)" % (
        time.time() - t0, dev.n_slots, dev.has_mtp, len(dev.stores[m.cfg.L]["slots"]) if dev.has_mtp else 0),
        flush=True)
    H = dev.prefill(ids, streams=True)
    hp = np.concatenate([np.zeros((1, H.shape[1]), np.float32), H[:-1]])
    for c0 in range(0, n, 256):     # (every row's output: dev.mtp, not mtp_rows, which runs only the last)
        dev.mtp(hp[c0:c0 + 256], ids[c0:c0 + 256], c0)
    rows = dev.rows          # (the last group)
    ours = np.asarray(dev.logits(rows=rows)).reshape(rows, -1)
    top = ours[:-1].argmax(-1) == np.asarray(ids[n - rows + 1:])
    print("GPU MTP rows: drafts' top-1 = the next token: %d/%d" % (top.sum(), rows - 1))
    f = D + "mtp_ref_%s.npy" % name
    if os.path.exists(f):
        r = np.load(f)[n - rows:]
        k = kl(r, ours)
        print("vs the reference: KL mean %.3g max %.3g, top-1 %d/%d" % (
            k.mean(), k.max(), (r.argmax(-1) == ours.argmax(-1)).sum(), rows))

    # the plain greedy decode
    dev.attach(m.cache(ctx))
    dev.prefill(ids)
    plain = []
    t0 = time.time()
    last = np.asarray(dev.logits()).reshape(-1)
    for s in range(ngen):
        tk = int(last.argmax())
        plain.append(tk)
        dev.step(tk, n + s)
        last = np.asarray(dev.logits()).reshape(-1)
    dt_plain = time.time() - t0
    print("plain greedy: %s" % plain)
    print("plain %.1f tok/s" % (ngen / dt_plain))
    # the MTP decode (gpu38.generate_mtp_gpu's loop), for each count of drafts
    for k in drafts:
        for rnd in range(2):
            dev.attach(m.cache(ctx))
            target = QwenTarget(dev)
            H = dev.prefill(ids, streams=True)
            tok = RowPicker(target, 1, greedy_pick).token(0)
            drafter = QwenMTPDrafter(dev)
            drafter.observe(ids + [tok], np.concatenate([np.zeros((1, H.shape[1]), np.float32), H]), 0)
            st = {}
            t0 = time.time()
            out = list(stream(target, drafter, tok, None, n, k, greedy_pick, (), ngen, st,
                              room=lambda p: dev.cache.max_len - p - 2))[:ngen]
            dt = time.time() - t0
        same = next((i for i, (a, b) in enumerate(zip(out, plain)) if a != b), min(len(out), len(plain)))
        print("draft %d: the same as plain %d/%d; drafts %d, accepted %d (%.0f%%), %.2f tokens a round; "
              "%.1f tok/s (draft %.2f s, verify %.2f s of %.2f)" % (
                  k, same, ngen, st["drafts"], st["accepted"], 100.0 * st["accepted"] / max(1, st["drafts"]),
                  len(out) / max(1, st["steps"]), len(out) / dt, st["draft_s"], st["verify_s"], dt), flush=True)


if __name__ == "__main__":
    mode, path, D, name = sys.argv[1], sys.argv[2], sys.argv[3].rstrip("/") + "/", sys.argv[4]
    if mode == "ref":
        ref(path, D, name)
    else:
        gpu(path, D, name, int(sys.argv[5]), [int(v) for v in (sys.argv[6] if len(sys.argv) > 6 else "3").split(",")])

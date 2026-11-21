#!/usr/bin/env python3
"""Inkling 2 Mini's GPU records (kernels/inkling/inkling.cu) against the reference (models/inkling2/
model.py) on real rows: the reference's forward of a prompt, the inputs of chosen visits taken on the
way, then each record on the reference's own inputs (the errors do not add up).

    python scripts/check_inkling2_ops.py [--dump text]

The visits: layer 0 (sliding, the first), 5 (full: the dynamic conv, the log scale, 3 queries), and
layers 6 and 11 in the loop's second pass (the messages). Each record's error in dB (10 log10 of the
error's energy over the reference's); a float32 record gives -100 or less. The convs run in two parts
(their state carried between runs) against the whole. The caches are float16 (the sliding visits' in a
ring): the k and v records against the reference's rows rounded to float16, the attention on those rows
(and, for information, against the float32 rows). The attention of a prompt's group runs on the tensor cores
(k_ink_attn_tc: q, the bias's parts and p as float16, float32 sums), so its record has a bound of its own,
ATTN_BOUND (it gives -76 to -84 dB, about the float16 cache's own -71 to -77; RECLANK_GPU_INK_ATTN_TC=0, the
float32 kernel: -100 or less).
"""
from __future__ import annotations

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from reclank.backends.cuda.runtime import GPUProgram, Mirror  # noqa: E402
from reclank.ir import program as P  # noqa: E402
from reclank.models.inkling2 import model as M  # noqa: E402

BOUND = -90.0
ATTN_BOUND = -70.0 if os.environ.get("RECLANK_GPU_INK_ATTN_TC", "1") != "0" else BOUND


def db(got, want):
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    return 10 * math.log10(max(((got - want) ** 2).sum(), 1e-300) / max((want ** 2).sum(), 1e-300))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("~/models/Inkling-2-Mini"))
    ap.add_argument("--dump", default="text")
    a = ap.parse_args()
    ids = np.load(os.path.join(os.path.expanduser("~/models/Inkling-2-Mini-ref/dumps"), a.dump + ".npz"))["ids"]
    ref = M.Inkling2Model(a.model)
    t, H, nh, nkv, hd, dr = len(ids), ref.H, ref.nh, ref.nkv, ref.hd, ref.d_rel
    want = {0: "layer 0", 5: "layer 5 (full)", ref.L + 0: "layer 6 pass 2", ref.L + 5: "layer 11 pass 2 (full)"}
    caps = {}
    orig = ref._layer

    def spy(i, slot, h, blocks, msgs, pos):
        if slot in want:
            caps[slot] = (i, h.copy(), [b.copy() for b in blocks], None if msgs is None else msgs.copy(), pos)
        return orig(i, slot, h, blocks, msgs, pos)

    ref._layer = spy
    ref.forward(ids)
    mirror = Mirror()
    keep = []

    def arr(x, dtype=np.float32):
        x = np.array(x, dtype, copy=True, order="C")
        keep.append(x)
        return x

    def run(emit, outs):
        prog = P.Program()
        emit(prog)
        for k, v in outs.items():
            prog.names[k] = v
        g = GPUProgram(prog.finish(), graph=False, mirror=mirror)
        g.run()
        for k in outs:
            g.download(k)
        g.close()
        return outs

    worst = -999.0
    info = []
    for slot, (i, h, blocks, msgs, pos) in sorted(caps.items()):
        res = []
        full = ref.full[i]
        p = "layers.%d." % i
        ap_ = p + "attn."
        # the attention residual (the attention's input)
        if i > 0:
            q = ref.w("attn_res.attn_queries.%d" % (i - 1)).reshape(-1, H)
            nq = q.shape[0]
            bl = arr(np.stack(blocks)) if blocks else arr(np.zeros((1, t, H)))
            hp, qa, out = arr(h), arr(q), arr(np.zeros((nq, t, H)))
            run(lambda pr: pr.emit(P.INK_ATTN_RES, qa, bl, len(blocks), hp, out, nq, t, H, t * H, t * H, M.EPS_UNW),
                {"out": out})
            want_ar = ref._attn_res(q, blocks, h)
            res.append(("attn residual (%d queries, %d blocks)" % (nq, len(blocks)), db(out, want_ar)))
            mixes = list(want_ar) if full else [want_ar[0]] * 3
        else:
            mixes = [h] * 3
        if msgs is not None:
            # the q message gate: RMSCAT, then the down, forget and gain products in NumPy, then GATE_MIX
            hq, mq = arr(mixes[0]), arr(msgs[0])
            cat = arr(np.zeros((t, 2 * H)))
            run(lambda pr: pr.emit(P.INK_RMSCAT, hq, mq, cat, t, H, ref.eps), {"cat": cat})
            want_cat = np.concatenate([M._rms(mixes[0], ref.eps), M._rms(msgs[0], ref.eps)], axis=-1)
            res.append(("message gate's rms cat", db(cat, want_cat)))
            c = p + "controllers.attn."
            gd = want_cat @ ref.w(c + "down_weight").T
            f, gn = arr(gd @ ref.w(c + "forget_weight").T), arr(gd @ ref.w(c + "gain_weight").T)
            mix = arr(np.zeros((t, H)))
            run(lambda pr: pr.emit(P.INK_GATE_MIX, hq, mq, f, gn, mix, t * H), {"mix": mix})
            res.append(("message gate's mix", db(mix, ref._gate(c, mixes[0], msgs[0]))))
            mixes = [ref._gate(p + "controllers.attn.", mixes[0], msgs[0]),
                     ref._gate(p + "controllers.k.", mixes[1], msgs[1]),
                     ref._gate(p + "controllers.v.", mixes[2], msgs[2])]
        if full:
            q_in, k_in, v_in = (M._rms(x, ref.eps) * ref.w(p + "%s_input_norm.weight" % n)
                                for x, n in zip(mixes, ("q", "k", "v")))
        else:
            nw = ref.w(p + "attn_norm.weight")
            q_in, k_in, v_in = (M._rms(x, ref.eps) * nw for x in mixes)
        # INK_QR
        qq = arr(q_in @ ref.w(ap_ + "wq_du.weight").T)
        rr = arr(q_in @ ref.w(ap_ + "wr_du.weight").T)
        qs, rs = arr(ref.w(ap_ + "q_l2_clip.scale")), arr(ref.w(ap_ + "rel_l2_clip.scale"))
        run(lambda pr: pr.emit(P.INK_QR, qq, rr, qs, rs, 0, t, nh, hd, dr, ref.qk_clip, ref.rel_clip, int(full),
                               ref.log_alpha, float(ref.log_floor)), {"qq": qq, "rr": rr})
        wq, wr = ref._qr(i, q_in, pos)
        res.append(("q (scale, clip%s)" % (", log scale" if full else ""), db(qq, wq.reshape(t, -1))))
        res.append(("relative states", db(rr, wr.reshape(t, -1))))
        # INK_CONV of k and v into a cache, in two parts (the state carried)
        ref.conv[0] = [None] * 4
        wk, wv = ref._kv(i, 0, k_in, v_in)
        ref.conv[0] = [None] * 4
        # (float16 caches: the record's rows against the reference's rounded to float16; the sliding visits in
        # a ring of t + 7 rows)
        ring = 0 if full else t + 7
        Kc = arr(np.zeros((t + 8, nkv * hd)), np.uint16)
        Vc = arr(np.zeros((t + 8, nkv * hd)), np.uint16)
        for x_in, wname, dst, idx, norm in ((k_in, "wk_dv", Kc, "k", 1), (v_in, "wv_dv", Vc, "v", 2)):
            x = x_in @ ref.w(ap_ + wname + ".weight").T
            st = arr(np.zeros((M.INK_K - 1 if hasattr(M, "INK_K") else 3, nkv * hd)))
            for a0, a1 in ((0, t // 2 + 1), (t // 2 + 1, t)):
                xa = arr(x[a0:a1])
                if full:
                    dyn = arr(x_in[a0:a1] @ ref.w(ap_ + "%s_sconv.weight_proj" % idx).T)
                    w = arr(ref.w(ap_ + "%s_sconv.static_w" % idx))
                    mode = 1
                else:
                    dyn, w, mode = None, arr(ref.w(ap_ + "%s_sconv.weight" % idx)[:, 0, :]), 0
                run(lambda pr: pr.emit(P.INK_CONV, xa, dyn, w, st, dst, a0, a1 - a0, nkv * hd, nkv, hd, mode, norm,
                                       ref.qk_clip, ref.eps, 1, None, ring), {"dst": dst, "st": st})
        f16 = lambda a: a.astype(np.float16).astype(np.float32)  # noqa: E731
        rows_of = lambda c: c[:t].view(np.float16).astype(np.float32)  # noqa: E731
        res.append(("k conv%s + clip (float16), in 2 parts" % (" (dynamic)" if full else ""),
                    db(rows_of(Kc), f16(wk.reshape(t, -1)))))
        res.append(("v conv + rms (float16), in 2 parts", db(rows_of(Vc), f16(wv.reshape(t, -1)))))
        # INK_ATTN on the reference's q, r and the GPU's K, V
        sink = arr(q_in @ ref.w(ap_ + "attn_sink_proj.weight").T)
        qa_, ra_ = arr(wq.reshape(t, -1)), arr(wr.reshape(t, -1))
        proj = arr(ref.w(ap_ + "rel_logits_proj.proj"))
        att = arr(np.zeros((t, nh * hd)))
        run(lambda pr: pr.emit(P.INK_ATTN, qa_, ra_, Kc, Vc, proj, sink, 0, att, t, nh, nkv, hd, dr, ref.rel_extent,
                               0 if full else ref.window, 1.0 / math.sqrt(hd), ring), {"att": att})
        kf = rows_of(Kc).reshape(t, nkv, hd)
        vf = rows_of(Vc).reshape(t, nkv, hd)
        want_att = ref._attn_core(i, wq, wr, kf, vf, q_in @ ref.w(ap_ + "attn_sink_proj.weight").T, np.arange(t))
        res.append(("attention (on the float16 rows)", db(att, want_att)))
        want_att = ref._attn_core(i, wq, wr, wk, wv, q_in @ ref.w(ap_ + "attn_sink_proj.weight").T, np.arange(t))
        info.append(("%s: the attention against float32 keys and values" % want[slot], db(att, want_att)))
        # the post-attention conv (static, 2304, no norm), in two parts
        o = want_att * M._sigmoid(q_in @ ref.w(ap_ + "gate_attn.weight").T) @ ref.w(ap_ + "wo_ud.weight").T
        ref.conv[0] = [None] * 4
        want_pc = ref._sconv(o, ref.w(p + "attn_sconv.weight"), 0, 2)
        st = arr(np.zeros((3, H)))
        pc = arr(np.zeros((t, H)))
        w2 = arr(ref.w(p + "attn_sconv.weight")[:, 0, :])
        for a0, a1 in ((0, 5), (5, t)):
            xa = arr(o[a0:a1])
            part = arr(np.zeros((a1 - a0, H)))
            run(lambda pr: pr.emit(P.INK_CONV, xa, None, w2, st, part, 0, a1 - a0, H, 1, H, 0, 0, 0.0, 0.0, 0, None),
                {"part": part, "st": st})
            pc[a0:a1] = part
        res.append(("post-attention conv, in 2 parts", db(pc, want_pc)))
        print("%s:" % want[slot])
        for name, v in res:
            print("  %-42s %7.1f dB" % (name, v))
            # (the attention against its own bound: worst is its margin past BOUND's scale)
            worst = max(worst, v - (ATTN_BOUND - BOUND) if name.startswith("attention") else v)
    for name, v in info:
        print("(%s: %.1f dB, the float16 cache)" % (name, v))
    print("worst %.1f dB against %.0f (the attention's %.1f against %.0f): %s" % (
        worst, BOUND, worst + (ATTN_BOUND - BOUND), ATTN_BOUND, "PASS" if worst < BOUND else "FAIL"))
    return 0 if worst < BOUND else 1


if __name__ == "__main__":
    sys.exit(main())

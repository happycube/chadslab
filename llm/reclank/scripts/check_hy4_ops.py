"""Hy4's GPU records (kernels/hy4/hy4.cu) against the reference (models/hy4/model.py) on real rows: the
streams of a prompt entering a layer (the reference's forward to there), then each record on the
reference's own inputs (the errors do not add up).

    python scripts/check_hy4_ops.py MODEL.gguf IDS_FILE [LAYERS]

Prints the error of each record in dB (10 log10 of the error's energy over the reference's); the
float16 cache and the tensor cores' float16 q and P give about -60 dB, a float32 record -100 or less."""
from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from reclank.backends.cuda.runtime import GPUProgram, Mirror  # noqa: E402
from reclank.ir import program as P  # noqa: E402
from reclank.models.hy4 import model as M  # noqa: E402
from reclank.models.hy4.program import DL, RD, rope_table  # noqa: E402


def db(got, want):
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    return 10 * math.log10(max(((got - want) ** 2).sum(), 1e-300) / max((want ** 2).sum(), 1e-300))


def main():
    path, idf = sys.argv[1], sys.argv[2]
    layers = [int(v) for v in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0, 1, 2]
    ids = [int(v) for v in open(idf).read().split()]
    ref = M.Hy4Model(path, quiet=True)
    c = ref.cfg
    t = len(ids)
    mirror = Mirror()
    pos = np.arange(t)
    emb = M.cops.kq_rows(ref.emb.data, ref.emb.t, c.H, np.asarray(ids))
    x = np.repeat(emb[:, None, :], c.hc, axis=1)
    ref.tokens.extend(ids)
    cs = {False: rope_table(4096, c.base, c.n_rot), True: rope_table(4096, c.base_swa, c.n_rot)}
    keep = []

    def arr(a, dtype=np.float32):
        a = np.array(a, dtype, copy=True, order="C")        # (a copy: the records in place write it)
        keep.append(a)
        return a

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
    for i in range(max(layers) + 1):
        w = ref.layers[i]
        b = "blk.%d." % i
        res = []
        if i in layers:
            if i in c.e_layers:
                e = c.e_layers.index(i)
                rid = ref.engram_ids(e, ref.tokens, pos)
                codes = arr(ref.table[0].reshape(-1, c.e_dim)[rid.reshape(-1)], np.uint8)
                rows = ref.engram_rows(rid).reshape(t, c.e_cols, c.e_dim)
                rn = M.rms(rows, M.ENGRAM_EPS) * w["engram_lookup_norm"][None]
                kv = w["e_kv"](rn.reshape(t, -1))
                lnorm, gr = arr(w["engram_lookup_norm"]), arr(np.zeros((t * c.e_cols, c.e_dim)))
                run(lambda p: p.emit(P.HY_ENGRAM_ROWS, codes, lnorm, gr, t * c.e_cols, c.e_dim, c.e_cols,
                                     M.ENGRAM_EPS), {"gr": gr})
                res.append(("engram rows", db(gr, rn.reshape(t * c.e_cols, -1))))
                Hs = arr(x.reshape(t, -1))
                kvg = arr(kv)
                bias, gate, gam, hcs = (arr(w[n]) for n in ("engram_kv_b", "engram_gate", "engram_pre_gamma",
                                                            "engram_hc_scale"))
                run(lambda p: p.emit(P.HY_ENGRAM, kvg, bias, gate, gam, hcs, Hs, t, c.H, c.hc, M.ENGRAM_EPS),
                    {"Hs": Hs})
                want = ref.engram(x, w, rows)
                res.append(("engram", db(Hs, want.reshape(t, -1))))
        if i in c.e_layers:
            e = c.e_layers.index(i)
            rows = ref.engram_rows(ref.engram_ids(e, ref.tokens, pos)).reshape(t, c.e_cols, c.e_dim)
            x = ref.engram(x, w, rows)
        hin, post = ref.hc_pre(x, *w["hc_attn"])
        hn = M.rms(hin, c.eps, w["attn_norm"])
        if i in layers:
            fn, sc, base = w["hc_attn"]
            Hs, xo, po = arr(x.reshape(t, -1)), arr(np.zeros((t, c.H))), arr(np.zeros((t, c.hc)))
            fnw, scw, bw, nw = arr(fn.data.view(np.float32)), arr(sc), arr(base), arr(w["attn_norm"])
            run(lambda p: p.emit(P.HY_HC_PRE, Hs, fnw, scw, bw, nw, xo, po, t, c.H, c.hc, 2 * c.hc, c.eps,
                                 c.hc_eps, c.hc_mag), {"xo": xo, "po": po})
            res.append(("hc_pre x", db(xo, hn)))
            res.append(("hc_pre post", db(po, post)))
            # the attention's pieces
            nh, swa = w["heads"], w["swa"]
            base_r = c.base_swa if swa else c.base
            qr = M.rms(w["attn_q_a"](hn), c.eps, w["attn_q_a_norm"])
            q = w["attn_q_b"](qr)
            kvr = w["attn_kv_a_mqa"](hn)
            lat = M.rms(kvr[:, :c.kv_rank], c.eps, w["attn_kv_a_norm"])
            kpe = M.rope_norm(kvr[:, None, c.kv_rank:], pos, base_r, c.n_rot)[:, 0]
            cache = arr(np.zeros((4096, DL + RD), np.uint16), np.uint16)
            kvg, kvn, csg = arr(kvr), arr(w["attn_kv_a_norm"]), cs[swa]
            run(lambda p: p.emit(P.HY_KV, kvg, kvn, cache, csg, 0, t, c.eps, DL, RD), {"cache": cache})
            ch = cache[:t].view(np.float16).astype(np.float32)
            res.append(("kv latent", db(ch[:, :DL], lat)))
            res.append(("kv rope", db(ch[:, DL:], kpe)))
            q3 = q.reshape(t, nh, c.hd_k)
            kb = w["attn_k_b"]
            q_abs = np.stack([kb.sub(h * c.kv_rank, c.kv_rank)(np.ascontiguousarray(q3[:, h, :c.nope]))
                              for h in range(nh)], 1)
            qg, kbr, qa = arr(q), arr(np.asarray(ref.g.raw(b + "attn_k_b.weight")[0]).view(np.uint8).reshape(-1),
                                      np.uint8), arr(np.zeros((t, nh * DL)))
            for tt in (t, 1, 5):
                qa[:] = 0
                run(lambda p: p.emit(P.Q8_GLINEAR, qg, kbr, qa, nh * DL, c.nope, tt, nh, nh * c.hd_k, c.hd_k),
                    {"qa": qa})
                res.append(("k_b t=%d" % tt, db(qa[:tt], q_abs.reshape(t, -1)[:tt])))
            # the reference attention over the cache's float16 values
            q_pe = M.rope_norm(np.ascontiguousarray(q3[..., c.nope:]), pos, base_r, c.n_rot)
            L_, Pe = ch[:, :DL], ch[:, DL:]
            s = (np.einsum("thc,kc->thk", q_abs, L_) + np.einsum("thr,kr->thk", q_pe, Pe)) / math.sqrt(c.hd_k)
            kp = np.arange(t)
            mask = kp[None, :] > pos[:, None]
            if swa:
                mask |= (pos[:, None] - kp[None, :]) >= c.window
            s = np.where(mask[:, None, :], -np.inf, s).astype(np.float64)
            sink = w["attn_sinks"].astype(np.float64)[None, :, None]
            mx = np.maximum(s.max(-1, keepdims=True), sink)
            ex = np.exp(s - mx)
            pr = ex / (ex.sum(-1, keepdims=True) + np.exp(sink - mx))
            o_lat = np.einsum("thk,kc->thc", pr, L_)
            qag, sk = arr(q_abs.reshape(t, -1)), arr(w["attn_sinks"])
            for label, lo, n, part in (("attn prompt", 0, t, None), ("attn step", t - 1, 1, True),
                                       ("attn group of 5", t - 5, 5, True)):
                qsub, qfull = arr(qag[lo:lo + n]), arr(q[lo:lo + n])
                ol = arr(np.zeros((n, nh * DL)))
                pt = arr(np.zeros((n, nh, 16, DL + 2))) if part else None
                run(lambda p: p.emit(P.HY_ATTN, qsub, qfull, cache, csg, sk, ol, lo, n, nh,
                                     c.window if swa else 0, float(c.hd_k ** -0.5), pt, c.nope), {"ol": ol})
                res.append((label, db(ol, o_lat[lo:lo + n].reshape(n, -1))))
            vb = w["attn_v_b"]
            o = np.stack([vb.sub(h * c.hd_v, c.hd_v)(np.ascontiguousarray(o_lat[:, h].astype(np.float32)))
                          for h in range(nh)], 1).reshape(t, -1)
            olg = arr(o_lat.reshape(t, -1))
            vbr = arr(np.asarray(ref.g.raw(b + "attn_v_b.weight")[0]).view(np.uint8).reshape(-1), np.uint8)
            og = arr(np.zeros((t, nh * c.hd_v)))
            run(lambda p: p.emit(P.Q8_GLINEAR, olg, vbr, og, nh * c.hd_v, DL, t, nh, nh * DL, DL), {"og": og})
            res.append(("v_b", db(og, o)))
        y = ref.attention(i, hn, pos)
        if i in layers:
            Hs, yg, pg = arr(x.reshape(t, -1)), arr(y), arr(post)
            run(lambda p: p.emit(P.HY_HC_POST, yg, Hs, pg, t, c.H, c.hc), {"Hs": Hs})
            res.append(("hc_post", db(Hs, ref.hc_post(y, x, post).reshape(t, -1))))
        x = ref.hc_post(y, x, post)
        hin, post = ref.hc_pre(x, *w["hc_ffn"])
        y = M.rms(ref.ffn(i, M.rms(hin, c.eps, w["ffn_norm"])), c.eps, w["post_ffw_norm"])
        x = ref.hc_post(y, x, post)
        if res:
            print("layer %d: " % i + "; ".join("%s %.1f" % r for r in res), flush=True)
            worst = max(worst, *(r[1] for r in res))
    ok = worst < -50
    print("check_hy4_ops: %s (worst %.1f dB)" % ("OK" if ok else "FAILED", worst))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

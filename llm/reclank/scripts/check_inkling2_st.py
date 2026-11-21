#!/usr/bin/env python3
"""Check the GGUF view of Inkling 2 Mini (reclank/formats/inkling2_st.py, docs/INKLING2_PLAN.md
phase 2) against the CPU reference's weights (reclank/models/inkling2/model.py), value for value.

- **The experts:** every expert of every layer, its gate, up and down rows decoded from KQ_NVX or
  KQ_MXF8 (cops.kq_rows), against the reference's decode of the file's bytes.
  - MXFP8: the same bits.
  - NVFP4: the same up to the order of the float32 products (code x scale x the matrix's scale
    in KQ_NVX's order); the largest relative difference is reported.
- **The BF12 matrices:** against their BF16 values, except the values BF12 zeroes (kq_bf16_to_bf12's
  report: their count, and the largest of them, per matrix and in all).
- **Every float32 tensor:** the same bits.

    python scripts/check_inkling2_st.py [--layers 0,20] [--experts N]
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from reclank.formats.inkling2_st import KQ_BF12, KQ_F32, Inkling2Source  # noqa: E402
from reclank.models.inkling2.model import Inkling2Model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("~/models/Inkling-2-Mini"))
    ap.add_argument("--layers", default="")
    ap.add_argument("--experts", type=int, default=0, help="the first N experts of each layer (0: all)")
    a = ap.parse_args()
    src = Inkling2Source(a.model)
    ref = Inkling2Model(a.model)
    layers = [int(x) for x in a.layers.split(",")] if a.layers else list(range(src.L))
    ok = True
    t0 = time.time()
    # the dense tensors and the float32 ones
    zeroed, worst, n_bf12, n_f32 = 0, 0.0, 0, 0
    for g, (dims, type_, _) in src.tensors.items():
        kind, hf = src._map[g]
        if kind in ("nvx", "mxf8") or g == "token_embd.weight":
            continue
        if g.startswith("blk.") and int(g.split(".")[1]) not in layers:
            continue
        v = src.dequant(g)
        if kind == "msgq":
            want = ref.msg_q
        elif kind == "mat":
            name, rows = hf
            want = ref.w(name)[:rows]
        else:
            want = ref.w(hf)
        want = want.reshape(v.shape)
        if type_ == KQ_F32:
            n_f32 += 1
            if not np.array_equal(v.view(np.uint32), want.astype(np.float32).view(np.uint32)):
                print("%s: float32 differs" % g)
                ok = False
            continue
        n_bf12 += 1
        diff = v != want
        rep = src.rep.get(g)
        nz = rep["zeroed"] + rep["collisions"] if rep is not None else 0
        if type_ == KQ_BF12 and (diff.sum() != nz or (diff & (v != 0)).any()):
            print("%s: %d values differ, the report has %d" % (g, int(diff.sum()), nz))
            ok = False
        if nz:
            zeroed += nz
            worst = max(worst, rep["largest"])
            print("  %-28s BF12 zeroes %d values (the largest %.3g; the matrix's max %.3g)" % (
                g, nz, rep["largest"], float(np.abs(want).max())))
        src.drop(g)
    print("dense: %d BF12 matrices, %d values zeroed in all (the largest %.3g); %d float32 tensors the same "
          "bits (%.0f s)" % (n_bf12, zeroed, worst, n_f32, time.time() - t0), flush=True)
    # the experts
    nvx_rel = 0.0
    for i in layers:
        t1 = time.time()
        n = src.E if not a.experts else a.experts
        g13 = [src.raw("blk.%d.ffn_%s_exps.weight" % (i, x)) for x in ("gate", "up", "down")]
        kind = src._map["blk.%d.ffn_gate_exps.weight" % i][0]
        bad = 0
        for e in range(n):
            w13, w2 = ref._decode_expert(i, e)
            for x, want in (("gate", w13[0::2]), ("up", w13[1::2]), ("down", w2)):
                v = src.dequant("blk.%d.ffn_%s_exps.weight" % (i, x), rows=[e])[0]
                if kind == "mxf8":
                    bad += not np.array_equal(v, want)
                else:
                    d = np.abs(v - want)
                    rel = float((d / np.maximum(np.abs(want), 1e-30)).max())
                    nvx_rel = max(nvx_rel, rel)
                    bad += rel > 2.4e-7         # 2 ulp of float32: the order of the products
        for x in ("gate", "up", "down"):
            src.drop("blk.%d.ffn_%s_exps.weight" % (i, x))
        print("layer %2d (%s): %d experts, %s (%.0f s)" % (i, kind, n, "ok" if not bad else "%d matrices differ" % bad,
                                                       time.time() - t1), flush=True)
        ok &= not bad
        del g13
    print("NVFP4: the largest relative difference %.2e" % nvx_rel)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

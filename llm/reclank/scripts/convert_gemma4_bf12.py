#!/usr/bin/env python3
"""Convert a Gemma 4 dense checkpoint (the bfloat16 safetensors of transformers, as
google/gemma-4-12B-it-qat-q4_0-unquantized) to one GGUF file of its text model with the matrices in
BF12 (the bfloat16 values in 12.25 bits, plan-scripts/BF12_PLAN.md), for the GPU path of the 12B
(models/gemma4/gpu.py: GP_KQ_LINEAR on the BF12 rows) and the CPU.

- The names, the metadata, the tokenizer and rope_freqs.weight come from --template, a GGUF of the
  same model (Google's q4_0 file, or unsloth's): only its header and that small tensor are read. Each
  tensor of the template takes the checkpoint's tensor of the same name in the reader
  (formats/gguf.py GGUF._to_gguf), so the file has the template's tensors in its order.
- Each matrix (two dims, its rows a multiple of 32: the attention, the MLP, the token table that is the
  tied head) goes to BF12 unless BF12 cannot hold it (a zeroed value above 2^-8 of its RMS, or an Inf or
  NaN: it stays bfloat16, scripts/convert_gguf_bf12.py's rule); the norms and the layer scalars are
  float32. The QAT checkpoint of the 12B goes to BF12 with no value zeroed: the file holds its values.
- The vision and audio parts are not in the file (the mmproj GGUF has the encoder).
- Two passes: the BF12 report of every matrix first (the types go in the header), then the write,
  converting each tensor again when the writer comes to it (one tensor in memory).

    python scripts/convert_gemma4_bf12.py MODELS/gemma-4-12B-it-qat-q4_0-unquantized \\
        --template MODELS/gemma-4-12B/gemma-4-12b-it-qat-q4_0.gguf \\
        MODELS/gemma-4-12B-BF12/gemma-4-12B-it-qat-BF12.gguf
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from reclank.backends.cpu import cops  # noqa: E402
from reclank.formats.gguf import BF12, BF16, F32, GGUF, tensor_bytes, write_gguf  # noqa: E402
from reclank.formats.safetensors import Shards  # noqa: E402


def plain(v):
    """A metadata value as write_gguf takes it."""
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    return v


def open_checkpoint(path):
    """The safetensors of a checkpoint folder (its index, or model.safetensors)."""
    idx = os.path.join(path, "model.safetensors.index.json")
    if os.path.exists(idx):
        return Shards(path)
    from reclank.formats.safetensors import SafeTensors
    return SafeTensors(os.path.join(path, "model.safetensors"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="the checkpoint folder")
    ap.add_argument("out")
    ap.add_argument("--template", required=True, help="a GGUF of the same model: names, metadata, tokenizer")
    a = ap.parse_args()
    t0 = time.time()
    st = open_checkpoint(a.src)
    tpl = GGUF(a.template, stage=False)
    to_hf = {g: h for h, g in tpl._to_gguf.items()}
    missing = [g for g in tpl.tensors if g not in to_hf and g != "rope_freqs.weight"]
    if missing:
        raise SystemExit("no checkpoint tensor for %s" % missing[:8])

    def bits(h):
        b = np.ascontiguousarray(st.get_bf16(h))
        if b.dtype != np.uint16:
            raise SystemExit("%s: not bfloat16 (%s)" % (h, b.dtype))
        return b.reshape(-1, b.shape[-1])

    # pass 1: the type of each tensor (BF12 when it holds the matrix), the BF12 report
    kind, report, dims_of = {}, {}, {}
    for g, (dims, _t, _o) in tpl.tensors.items():
        dims = tuple(int(d) for d in dims)
        dims_of[g] = dims
        if g == "rope_freqs.weight":
            kind[g] = F32
            continue
        h = to_hf[g]
        shape = tuple(st.shape(h))
        if tuple(reversed(shape)) != dims and int(np.prod(shape)) != int(np.prod(dims)):
            raise SystemExit("%s: the checkpoint's %s against the template's %s" % (g, shape, dims))
        if len(dims) < 2 or dims[0] % 32:
            kind[g] = F32
            continue
        _rows, r = cops.kq_bf16_to_bf12(bits(h), dims[0])
        report[g] = r
        kind[g] = BF16 if (r["nonfinite"] > 0 or r["largest"] > r["rms"] * 2.0 ** -8) else BF12
    kept = [g for g in report if kind[g] == BF16]
    zeroed = sum(r["zeroed"] for g, r in report.items() if kind[g] == BF12)
    vals = sum(int(np.prod(dims_of[g])) for g in report)
    print("pass 1: %d matrices (%.2f G values) %.0f s: %d values zeroed (%.5f%%), %d kept bfloat16 %s"
          % (len(report), vals / 1e9, time.time() - t0, zeroed, 100.0 * zeroed / max(vals, 1), len(kept), kept),
          flush=True)

    def maker(g):
        if g == "rope_freqs.weight":
            return lambda: np.ascontiguousarray(tpl.raw(g)[0]).view(np.uint8).reshape(-1)
        h = to_hf[g]
        if kind[g] == BF12:
            return lambda: cops.kq_bf16_to_bf12(bits(h), dims_of[g][0])[0].reshape(-1)
        if kind[g] == BF16:
            return lambda: bits(h).view(np.uint8).reshape(-1)
        return lambda: np.ascontiguousarray(st.get(h), np.float32).reshape(-1)

    tensors = [(g, dims_of[g], kind[g], maker(g)) for g in tpl.tensors]
    total = sum(tensor_bytes(d, t) for _g, d, t, _m in tensors)
    print("%d tensors, %.2f GB -> %s" % (len(tensors), total / 1e9, a.out), flush=True)

    meta = {}
    for k, v in tpl.meta.items():
        if k in ("general.alignment", "general.file_type", "general.quantization_version",
                 "general.quantized_by"):
            continue
        if isinstance(v, dict) and "__array__" in v:
            v = tpl.meta_strings(k)
        meta[k] = plain(v)
    meta["general.name"] = "%s, BF12 (reclank)" % os.path.basename(os.path.abspath(a.src))
    meta["general.source"] = os.path.basename(os.path.abspath(a.src))
    meta["reclank.bf12.kept_bf16"] = ",".join(kept)
    meta["reclank.bf12.zeroed"] = int(zeroed)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + ".part"
    write_gguf(tmp, list(meta.items()), tensors)
    os.replace(tmp, a.out)
    json.dump({g: {k: v for k, v in r.items() if k != "worst"} for g, r in report.items()},
              open(a.out + ".bf12.json", "w"), indent=0)
    print("done %.0f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()

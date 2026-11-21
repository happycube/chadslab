"""Nemotron-Labs-Sigma on the CPU: the programs of models/sigma/gpu.py on the CPU's runner
(backends/cpu/csrc/common/interp.c), the same records but three:

    the products   ENC_LINEAR of the checkpoint's bfloat16 rows in groups of 16
                   (KQ_BF16X16, rc_kq_pack_x16f, 16 GB made at load), float32 x
                   and sums (kq_x16f_body), not the GPU's KQ_BF16 rows
    the attention  ENC_ATTN_KV (simd: a KV head's tiles of keys shared by its
                   query heads and 4 queries of the same lo), not DG_ATTN
    the sampler    DG_SAMPLE and SG_MEAN's CPU cases (a row a task)

The cache is the host arrays themselves (no mirror), the rows of a pass the
programs' own arrays.

    m = SigmaCPU("MODELS/Nemotron-Labs-Sigma-8B-instruct")
    toks = sampler.generate(m, prompt_ids, 128, sampler.card_settings(16))
"""
from __future__ import annotations

import numpy as np

from reclank.ir import program as P
from reclank.encoders.runtime import _Plain
from reclank.backends.cpu import cops
from reclank.models.sigma.gpu import SigmaGPU


class SigmaCPU(SigmaGPU):
    """The model on the CPU (OMP_NUM_THREADS threads)."""

    DEVICE = "cpu"

    def _lin(self, name):
        raw = self.W.get_bf16(name + ".weight")       # (the checkpoint's pages)
        assert raw.dtype == np.uint16, name
        lin = _Plain(raw)
        lin.shape = raw.shape
        lin.b = None
        lin.x16 = cops.kq_pack_x16f(raw, 1, raw.shape[0], raw.shape[1])
        return lin

    def _mirror(self):
        return None

    def _compiler(self):
        from reclank.encoders.runtime import _EncCompiler
        return _EncCompiler(self.cfg.eps, pack=True)

    def _attn(self, c, q, i, lo, hi):
        cfg = self.cfg
        return P.k_enc_attn_kv(c, q, self.K[i], self.V[i], lo, hi, cfg.heads, cfg.hd, self.T, cfg.kvh, simd=1)

    def _wrap(self, prog):
        prog.prog_ = prog
        return prog

    def _set(self, g, d):
        names = g.names
        for k, a in d.items():
            names[k][...] = a

    def _down(self, g, *names):
        pass

    def release_device(self):
        pass

    def reload_device(self):
        pass

    def device_bytes(self):
        return 0

"""Nemotron-Labs-Sigma on the GPU (docs/SIGMA_PLAN.md, phase S2).

The checkpoint's bfloat16 matrices as they are (KQ_BF16 rows: the tensor cores with x as two
bfloat16 planes, float32 sums; models/qwen3/dense.py lin16), 15.9 GB with the diffusion head. The
token table stays on the host (the encoder's rows are gathered there). Two kinds of program
(records of reclank/ir/program.py, one CUDA graph each):

    ("enc", R)   R committed tokens (a prompt chunk, padded; a finished block): their keys and
                 values into the cache (ENC_SCATTER), causal attention over the cache
                 (DG_ATTN: row i over [0, n + i])
    ("dec", R)   a denoise pass: B conditional rows, and with guidance B unconditional ones after
                 them (R = 2B). The conditional rows write their keys and values at the cache's
                 rows n..n + B - 1 (scratch: a later encode writes the block's own there) and read
                 [0, n + B); the unconditional rows write the rows max_len..max_len + B - 1 and
                 read those alone. Then the final norm, diffusion_head, the output prior (prior
                 E^T, float32), the softmax and argmax of each row (DG_SAMPLE at temperature 1, no
                 ban) and the estimate of the clean latent (the probabilities times E, float32).

The host builds the rows of a pass (Diffusion.inputs: 16 -> 4096 and the gamma embedding, a few
MFLOP) and reads back 16 values and the argmax a row. The softmax's scale hd^-1/2 rides on q's
rope table (the attention records have scale 1).

The cache: float32 rows of kvh x hd each layer, max_len + B rows (the Mirror's device copies,
written on the device).

    m = SigmaGPU("MODELS/Nemotron-Labs-Sigma-8B")
    toks = sampler.generate(m, prompt_ids, 128, sampler.card_settings(32))
"""
from __future__ import annotations

import os
import time

import numpy as np

from reclank.ir import program as P
from reclank.formats.safetensors import Shards
from reclank.models.qwen3.dense import lin16
from reclank.models.sigma.model import Config, Diffusion, rope_tables, yarn_inv_freq


# the bfloat16 products of a pass (32 or 64 rows) in parts of the columns (GPUProgram sk): the 128 x 128
# tiles alone gave too few blocks (RECLANK_SIGMA_SPLIT_K=0: those)
SPLIT_K = os.environ.get("RECLANK_SIGMA_SPLIT_K", "1") != "0"
# x of those products as one bfloat16 plane (GPUProgram x1: half the products; the checkpoint's own code
# runs every activation in bfloat16); 0: two planes (about 16 bits of x)
X1 = os.environ.get("RECLANK_SIGMA_X1", "0") != "0"
# the attention: "dg" DG_ATTN (tiles of 128 rows of (query, head) that share each tile of keys), "kv"
# ENC_ATTN_KV (each (query, head) reads its keys alone)
ATTN = os.environ.get("RECLANK_SIGMA_ATTN", "dg")
# RECLANK_SIGMA_BF12=1: the matrices as BF12 rows (12.25 bits; encoders.runtime.to_bf12_dev's rule, a matrix
# that fails keeps bfloat16), the products k_bf12_skinny (gg_gemm_bf12_sk): 3.5 GB less of the card (15.4 GB
# at a context of 8192), about 10% slower (the products are not bound by DRAM)
BF12 = os.environ.get("RECLANK_SIGMA_BF12", "0") != "0"


class _F32:
    """A float32 matrix for enc_linear (no clamps, no bias)."""

    def __init__(self, w):
        self.w = np.ascontiguousarray(w, np.float32)
        self.b = None
        self.imin = self.imax = self.omin = self.omax = None


class SigmaGPU:
    """The model on the GPU. The cache holds max_len positions (and B scratch rows)."""

    ENC_ROWS = 256      # a prompt chunk (the rest of a prompt in blocks of B)

    def __init__(self, path, max_len=4096, block=None):
        t0 = time.time()
        self.path = path
        self.cfg = cfg = Config(path)
        self.W = W = Shards(path)
        self.diff = Diffusion(W, cfg)
        self.B = int(block or cfg.block)
        # the query scale 1 + beta log(1 + floor(pos / 16384)) is 1 below 16384
        assert max_len <= cfg.orig_max, "the long-context query scale is not ported (max_len %d)" % max_len
        self.max_len = max_len
        self.T = max_len + self.B
        self.inv = yarn_inv_freq(cfg)
        self.qscale = np.float32(cfg.hd ** -0.5)
        f = lambda n: np.ascontiguousarray(W.get(n), np.float32)  # noqa: E731
        self.layers = []
        for i in range(cfg.L):
            p = "encoder.layers.%d." % i
            L = lambda n: self._lin(p + n)  # noqa: E731
            self.layers.append(dict(ln_a=f(p + "input_layernorm.weight"), ln_m=f(p + "post_attention_layernorm.weight"),
                                    q=L("self_attn.q_proj"), k=L("self_attn.k_proj"), v=L("self_attn.v_proj"),
                                    o=L("self_attn.o_proj"), gate=L("mlp.gate_proj"), up=L("mlp.up_proj"),
                                    down=L("mlp.down_proj")))
        self.norm = f("encoder.norm.weight")
        self.head = self._lin("diffusion_head")
        self.E = _F32(self.diff.E)          # (vocab, 16): the prior's logits
        kv = cfg.kvh * cfg.hd
        self.K = [np.zeros((self.T, kv), np.float32) for _ in range(cfg.L)]
        self.V = [np.zeros((self.T, kv), np.float32) for _ in range(cfg.L)]
        self.mirror = self._mirror()
        self.progs = {}
        self.reset()
        print("sigma %s: weights %.0f s" % (self.DEVICE, time.time() - t0), flush=True)

    # ---- the device (SigmaCPU, models/sigma/cpu.py, the CPU's) ----------------------------------
    DEVICE = "gpu"

    def _lin(self, name):
        lin = lin16(self.W, name, True, bias=False)
        if BF12:
            from reclank.encoders.runtime import to_bf12_dev
            if not to_bf12_dev(lin, True):
                print("sigma: %s keeps bfloat16" % name)
        return lin

    def _mirror(self):
        from reclank.backends.cuda.runtime import Mirror
        m = Mirror()
        m.kind = "sigma"
        return m

    def _compiler(self):
        from reclank.encoders.runtime import _EncCompiler
        return _EncCompiler(self.cfg.eps)

    def _attn(self, c, q, i, lo, hi):
        cfg = self.cfg
        if ATTN == "kv":
            return P.k_enc_attn_kv(c, q, self.K[i], self.V[i], lo, hi, cfg.heads, cfg.hd, self.T, cfg.kvh)
        return P.k_dg_attn(c, q, self.K[i], self.V[i], lo, hi, cfg.heads, cfg.kvh, cfg.hd)

    def _wrap(self, prog):
        from reclank.backends.cuda.runtime import GPUProgram
        g = GPUProgram(prog, graph=True, mirror=self.mirror, sk=SPLIT_K, x1=X1)
        g.prog_ = prog
        return g

    def _set(self, g, d):
        names = g.prog_.names
        for k, a in d.items():
            names[k][...] = a
            g.upload(k)

    def _down(self, g, *names):
        for k in names:
            g.download(k)

    # ---- the cache -------------------------------------------------------------------------
    def reset(self):
        self.n = 0
        self.held = []      # the tokens of the cache's positions

    def reuse(self, ids):
        """Keep the positions of the cache that hold the start of ids; return how many."""
        n = 0
        for a, b in zip(self.held, ids):
            if a != int(b):
                break
            n += 1
        self.n = n
        self.held = self.held[:n]
        return n

    # ---- the programs ----------------------------------------------------------------------
    def _program(self, kind, R):
        cfg = self.cfg
        H, hd, nh, kvh = cfg.H, cfg.hd, cfg.heads, cfg.kvh
        c = self._compiler()
        z = lambda *s: np.zeros(s, np.float32)  # noqa: E731
        i32 = lambda *s: np.zeros(s, np.int32)  # noqa: E731
        c.env.update(x=z(R, H), kvi=i32(R), lo=i32(R), hi=i32(R), cq=z(R, hd // 2), sq=z(R, hd // 2),
                     ck=z(R, hd // 2), sk=z(R, hd // 2), hn=z(R, H))
        dec = kind == "dec"
        if dec:
            V = cfg.vocab
            c.env.update(prior=z(R, cfg.ed), logits=z(R, V), probs=z(R, V), mean=z(R, cfg.ed), am=i32(R),
                         temp=np.ones(1, np.float32), ban=i32(R), u=np.full(R, 0.5, np.float32), ent=z(R),
                         draw=i32(R), eos=np.array([cfg.raw.get("eos_token_id", 2)], np.int32))
        e = c.env
        x = e["x"]
        for i, w in enumerate(self.layers):
            h = P.k_enc_rms(c, x, w["ln_a"], H)
            q = P.k_enc_linear(c, w["q"], h)
            k = P.k_enc_linear(c, w["k"], h)
            v = P.k_enc_linear(c, w["v"], h)
            P.k_enc_rope_tab(c, q, e["cq"], e["sq"], nh, hd, neox=True)
            P.k_enc_rope_tab(c, k, e["ck"], e["sk"], kvh, hd, neox=True)
            P.k_enc_scatter(c, k, e["kvi"], self.K[i])
            P.k_enc_scatter(c, v, e["kvi"], self.V[i])
            o = self._attn(c, q, i, e["lo"], e["hi"])
            P.k_enc_add(c, x, P.k_enc_linear(c, w["o"], o))
            h = P.k_enc_rms(c, x, w["ln_m"], H)
            gm = P.k_enc_silu_mul(c, P.k_enc_linear(c, w["gate"], h), P.k_enc_linear(c, w["up"], h))
            P.k_enc_add(c, x, P.k_enc_linear(c, w["down"], gm))
        P.k_enc_rms(c, x, self.norm, H, out=e["hn"])
        if dec:
            P.k_enc_linear(c, self.head, e["hn"], out=e["logits"])
            if cfg.prior:
                P.k_enc_add(c, e["logits"], P.k_enc_linear(c, self.E, e["prior"]))
            P.k_dg_sample(c, e["logits"], e["probs"], e["temp"], e["ban"], e["eos"], e["u"], e["ent"], e["am"],
                          e["draw"])
            P.k_sg_mean(c, e["probs"], self.diff.E, out=e["mean"])
        prog = c.p.finish()
        from reclank.ir import alloc
        alloc.pack(prog)
        return prog

    def _get(self, kind, R):
        key = (kind, R)
        g = self.progs.get(key)
        if g is None:
            t0 = time.time()
            g = self._wrap(self._program(kind, R))
            self.progs[key] = g
            print("sigma %s: program %s %d %.1f s" % (self.DEVICE, kind, R, time.time() - t0), flush=True)
        return g

    def _rope(self, pos):
        cos, sin = rope_tables(self.cfg, self.inv, pos)
        return dict(cq=cos * self.qscale, sq=sin * self.qscale, ck=cos, sk=sin)

    # ---- the device half (server/gpushare.py) ------------------------------------------------
    def release_device(self):
        """Free the device: the cache's rows in use to the host arrays, then the programs and the
        mirror (reload_device, or the next run, makes them again)."""
        from reclank.backends.cuda.gpumm import mem
        mem().poll(wait=True)
        for a in self.K + self.V:
            b = self.mirror.bufs.get(a.ctypes.data)
            if b is not None and self.n > 0:
                b.download(a[:self.n])
        for g in self.progs.values():
            g.close()
        self.progs = {}
        for b in self.mirror.bufs.values():
            b.free()
        self.mirror = self._mirror()

    def reload_device(self):
        self._get("enc", self.B)

    def device_bytes(self):
        return self.mirror.nbytes()

    # ---- the engine interface (sampler.py) ----------------------------------------------------
    def embed(self, ids):
        ids = np.asarray(ids, np.int64).reshape(-1)
        u, inv = np.unique(ids, return_inverse=True)
        rows = np.stack([self.W.get_row("encoder.embed_tokens.weight", int(t)) for t in u])
        return rows[inv].astype(np.float32)

    def encode(self, ids, want_hidden=False):
        """The committed ids at the end of the cache (chunks of ENC_ROWS, the rest in blocks of B, or in
        chunks when B is the larger).
        want_hidden: return the final normed rows (for the checks)."""
        ids = [int(v) for v in ids]
        assert self.n + len(ids) <= self.max_len, "the cache holds %d positions" % self.max_len
        outs = []
        a = 0
        while a < len(ids):
            rest = len(ids) - a
            # (blocks larger than a chunk: the rest in chunks too)
            R = self.ENC_ROWS if rest >= self.ENC_ROWS or self.B > self.ENC_ROWS else self.B
            m = min(rest, R)
            part = ids[a:a + m]
            blk = np.zeros(R, np.int64)
            blk[:m] = part
            n = self.n
            pos = n + np.arange(R)
            real = np.arange(R) < m
            d = dict(x=self.embed(blk), kvi=np.where(real, pos, -1).astype(np.int32),
                     lo=np.zeros(R, np.int32), hi=np.where(real, pos + 1, 1).astype(np.int32), **self._rope(pos))
            g = self._get("enc", R)
            self._set(g, d)
            g.run()
            if want_hidden:
                self._down(g, "hn")
                outs.append(g.prog_.names["hn"][:m].copy())
            self.n += m
            self.held.extend(part)
            a += m
        return np.concatenate(outs) if want_hidden and outs else None

    def denoise(self, h, h_u, prior, want_logits=False):
        """A denoise pass at positions n..n + B - 1 (sampler.py): h the conditional rows, h_u the
        unconditional ones (or None: no guidance), prior the output prior's rows (B, 16)."""
        B, n = h.shape[0], self.n
        assert n + B <= self.max_len
        guided = h_u is not None
        R = 2 * B if guided else B
        pos = n + np.arange(B)
        kvi = n + np.arange(B)
        lo = np.zeros(B, np.int32)
        hi = np.full(B, n + B, np.int32)
        x, pr = h, prior
        if guided:
            pos = np.concatenate([pos, pos])
            kvi = np.concatenate([kvi, self.max_len + np.arange(B)])
            lo = np.concatenate([lo, np.full(B, self.max_len, np.int32)])
            hi = np.concatenate([hi, np.full(B, self.max_len + B, np.int32)])
            x = np.concatenate([h, h_u])
            pr = np.concatenate([prior, prior])
        g = self._get("dec", R)
        self._set(g, dict(x=x, kvi=kvi.astype(np.int32), lo=lo, hi=hi, prior=pr, **self._rope(pos)))
        g.run()
        self._down(g, "mean", "am")
        names = g.prog_.names
        mean = names["mean"]
        out = dict(am=names["am"][:B].copy(), mean=mean[:B].copy(), mean_u=mean[B:].copy() if guided else None)
        if want_logits:
            self._down(g, "logits")
            out["logits"] = names["logits"][:B].copy()
            if guided:
                out["logits_u"] = names["logits"][B:].copy()
        return out

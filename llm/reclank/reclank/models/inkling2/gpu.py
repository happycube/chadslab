"""Inkling 2 Mini on the GPU (phase 3 of docs/INKLING2_PLAN.md): Inkling2GPU is the machinery of Qwen3.8
on the GPU (reclank/models/qwen/gpu38.py, Qwen4GPU; gpu35.QwenGPU) in its resident form (every expert on
the GPU: KQ_HOT_MOE, no CPU part, no HotCache), with the program of compile_inkling2_step (reclank/
models/inkling2/program.py) and Inkling's cache (Inkling2Cache). The experts: KQ_NVX (layers 0-19) and
KQ_MXF8 (20-23) stacks of the file, the act of Inkling (rc_gpu_set_moe_inkling: bit 16). The logits get
the softcap (30 tanh(x / 30)) on the host.

    m = Inkling2Prog(path)
    g = Inkling2GPU(m)
    cache = m.cache(4096)
    g.attach(cache)
    g.prefill(ids); logits = g.logits()
    g.step(token, pos); logits = g.logits()
"""
from __future__ import annotations

import os

import numpy as np

from reclank.backends.cuda.runtime import lib
from reclank.ir import alloc
from reclank.models.inkling2.program import Inkling2Cache, compile_inkling2_step
from reclank.models.qwen.gpu35 import QwenGPU
from reclank.models.qwen.gpu38 import Qwen4GPU


# RECLANK_INK_GROUP_MOE=1: the small groups (a verify group, a short prompt's) on GP_KQ_GROUP_MOE too (each
# expert read once, its rows sorted by expert); 0: GP_KQ_HOT_MOE (each pair's expert read for it)
GROUP_MOE_SMALL = os.environ.get("RECLANK_INK_GROUP_MOE", "0") == "1"


class Inkling2Emit:
    """The model as compile_inkling2_step sees it for a GPU program."""

    pack_temps = alloc.PACK

    def __init__(self, dev, t, verify, fetch, mix=False):
        self.dev, self.m, self.t, self.fetch, self.mix = dev, dev.model, t, fetch, mix
        dev._lpool = None

    def __getattr__(self, name):
        return getattr(self.m, name)

    @property
    def model(self):
        return self.m

    def layer_begin(self, prog, i):
        self.dev._layer_begin(prog)

    def dense(self, gname):
        return self.dev.dense(gname)

    def moe(self, prog, i, x, idx, val, slog, out):
        if self.fetch or (self.t > 1 and GROUP_MOE_SMALL):
            self.dev._moe_group(prog, i, x, idx, val, slog, out)
            return
        assert not self.mix, "inkling2: no mixed groups (resident)"
        self.dev._moe_split(prog, i, x, idx, val, slog, out)


class Inkling2GPU(Qwen4GPU):
    """Inkling 2 Mini (an Inkling2Prog) on the GPU; see the module text."""

    warm_short = os.environ.get("RECLANK_GPU_WARM_SHORT", "0") == "1"
    no_mix = True       # (resident: the slots' budget without the mixed groups' ring)

    def __init__(self, model, hot_gb=None, counts=None, graph=True, ctx=None):
        self.head_progs, self.mtp_progs, self.sel_bufs = {}, {}, {}
        self._qsa_buf = None
        self.mcache = None
        self.model = model
        self.mtp_width = model.cfg.H
        lib().rc_gpu_set_moe_rot(0)
        lib().rc_gpu_set_moe_clamp(0)
        lib().rc_gpu_set_moe_inkling(1)
        # the programs' room (gpu35 RECLANK_GPU_PROGRAM_GB): 2 GB, so every expert fits (resident; 4.5, the
        # default with mixed groups of 4096 rows, left 94 of 128 a layer with the float32 caches of 8K)
        os.environ.setdefault("RECLANK_GPU_PROGRAM_GB", "2")
        QwenGPU.__init__(self, model, hot_gb=hot_gb, counts=counts, graph=graph, ctx=ctx, mtp=False)
        # no mixed groups (the CPU and the hot slots share a prompt's experts there): resident, a prompt runs
        # as groups (prefill's _sizes: the large groups of 1024 rows on GP_KQ_GROUP_MOE, whose tables point at
        # the slots, no copies; the rest the small groups' GP_KQ_HOT_MOE)
        self.mix_size = 0

    def _expert_per(self, model):
        """The blocks of the pool: an NVFP4 expert's (layers 0-19); the MXFP8 layers (20-23, 8.2 MB an
        expert against 4.5) do not fit them and keep stores of their own (_store), counted with the dense
        tensors (_dense_bytes). (The most over the layers made every slot an MXFP8 one: 25 GB.)"""
        E = self.cfg.num_experts
        return [min(m.nb for m in (model.M("layers.%d.mlp.switch_mlp.%s" % (i, n)) for i in self.moe_layers))
                for n in ("gate_proj", "up_proj", "down_proj")]

    def _pool_layer_count(self, model):
        """The layers of the pool (the NVFP4 ones, 0-19): the MXFP8 layers' stores are in _dense_bytes (the
        budget counted all 24: 2.3 GB twice, 57344 tokens of context at most for every expert, not 131072)."""
        per = self._expert_per(model)
        n = 0
        for i in self.moe_layers:
            ms = [model.M("layers.%d.mlp.switch_mlp.%s" % (i, x)) for x in ("gate_proj", "up_proj", "down_proj")]
            n += all(m.nb <= p for m, p in zip(ms, per))
        return max(n, 3)

    def _own_store_bytes(self):
        """The bytes of the experts of the layers that keep stores of their own (_expert_per)."""
        per = self._expert_per(self.model)
        n = 0
        for i in range(self.cfg.L):
            ms = [self.model.M("layers.%d.mlp.switch_mlp.%s" % (i, x)) for x in ("gate_proj", "up_proj", "down_proj")]
            if any(m.nb > p for m, p in zip(ms, per)):
                n += sum(m.data.nbytes for m in ms)
        return n

    def _cache_types(self):
        return (Inkling2Cache,)

    def _dense_bytes(self, bf16_as_q8=None):
        """The bytes of the dense tensors on the GPU: all but the experts, the embeddings and the head."""
        from reclank.formats.gguf import tensor_bytes
        n = 0
        for name, (dims, t, _o) in self.model.g.tensors.items():
            if "_exps" in name or name in ("token_embd.weight", "output.weight"):
                continue
            n += tensor_bytes(dims, t) if t in (0, 30) else self.model.g.raw(name)[0].nbytes
        return n + self._own_store_bytes()

    def _scratch_names(self):
        return ()

    def _compile(self, t, verify=False, fetch=False):
        self._pool = {}
        prog = compile_inkling2_step(Inkling2Emit(self, t, verify, fetch), t, verify=verify)
        prog = self._pack(prog)
        prog.sel_buf = self.sel_bufs.get(t)
        return prog

    # ---- the verify groups (speculative.QwenTarget): the conv states of the rows kept

    def verify(self, tokens, pos):
        """A verify group (group with verify): its convs leave their states; commit(n) makes them from the
        first n rows. The keys and values of every row are written (the rows past cache.n stay until a later
        run writes them)."""
        return self.group(tokens, pos, verify=True)

    def _commit_prog(self, prog):
        """The commit program of a verify program: GP_INK_CONV_STATE of each of its convs (the slot nreal: n)."""
        e = getattr(prog, "commit_prog", None)
        if e is None:
            from reclank.ir import program as P
            from reclank.backends.cuda.runtime import GPUProgram
            cp = P.Program()
            n = cp.slot("nreal")
            for x, state, C in prog.commits:
                cp.emit(P.INK_CONV_STATE, x, cp.slot(state), C, n)
            cp.keep += [x for x, _s, _c in prog.commits]
            cp = cp.finish()
            g = GPUProgram(cp, graph=False, mirror=self.g.mirror)
            e = prog.commit_prog = (cp, g)
        return e

    def commit(self, n):
        prog, pos = self._pending[0], self._pending[1]
        cp, g = self._commit_prog(prog)
        kw = self._params(pos, 1, n)
        g.bind(kw, self.cache_dev)
        g.run()
        self.cache.n = pos + n
        self._pending = None

    def _compile_mix(self, t):
        self._pool = {}
        return self._pack(compile_inkling2_step(Inkling2Emit(self, t, False, False, mix=True), t))

    def _moe_group(self, prog, i, h, idx, val, slog, out):
        """The experts of layer i of a large group (gpu35._moe_fetch without its copies: resident, the tables
        point at the slots; and a layer runs at more than one visit, which the copies' order of layer i + 2
        after layer i does not take)."""
        from reclank.ir import program as P
        cfg = self.cfg
        st = self.stores[i]
        k, E, hidden, inner = cfg.top_k, cfg.num_experts, cfg.H, cfg.moe_inter
        t = h.shape[0]
        P_ = t * k + t
        if i not in self.tables:
            # (the tables of the slots: resident, they point at the experts' slots, no copies)
            self._make_tables()
            self._fill_tables()
        tg, tu, td, _ranges = self.tables[i]
        shared, stype = self._shared(i)
        gm, _um, dm = st["mats"]
        tiles = -(-P_ // 64) + E + 1
        work = self._buf("work", lambda: np.zeros(8 + 2 * (E + 2) + 2 * P_ + 3 * tiles, np.int32))
        z = lambda *sh: P.lazy_zeros(sh)  # noqa: E731
        W = self._pair_rows(P_, gm.type, dm.type, shared[0] is not None)
        prog.emit(P.KQ_GROUP_MOE, h, val, idx, t, k, E, hidden, inner, tg, tu, td, gm.type, dm.type, *shared, stype,
                  slog, work, self._tmp("act", lambda: z(W, 2 * inner)), self._tmp("act2", lambda: z(W, inner)),
                  self._tmp("de", lambda: z(W, hidden)), out, prog.slot("nreal"))

    def _params(self, pos, t, nreal):
        cache = self.cache
        assert pos + t <= cache.max_len, "the cache is too short"
        self.cache_dev.share_tail(pos + t, self.cache_dev.before)
        kw = {"pos": pos, "nreal": nreal}
        for s, (K, V) in cache.kv.items():
            if isinstance(s, tuple):
                # (the drafter's context: DK.i, DV.i)
                kw["DK.%d" % s[1]], kw["DV.%d" % s[1]] = K, V
            else:
                kw["K.%d" % s], kw["V.%d" % s] = K, V
        for (nm, s), a in cache.conv.items():
            kw["%s.%d" % (nm, s)] = a
        return kw

    def _inputs(self, prog, g, ids, pos=0, media=None):
        """The normed embeddings of ids, the images' rows (media: the spans at cache positions) over theirs."""
        from reclank.models.qwen.qwen35 import media_inputs
        t = len(ids)
        x = prog.names["x"]
        x[:t] = media_inputs(self.model.embed(ids), pos, media)
        x[t:] = 0.0
        g.upload("x")

    def attach(self, cache):
        assert isinstance(cache, Inkling2Cache)
        self.cache_dev.attach(cache)
        self.cache = cache
        self.cache_dev.finish()

    def streams(self, rows):
        """The head's inputs of the last rows rows (QwenTarget's hidden rows; no hyper-connection streams)."""
        return QwenGPU.streams(self, rows)

    def logits(self, rows=1):
        """The logits of the last rows (the softcap of Inkling)."""
        out = QwenGPU.logits(self, rows)
        cap = self.cfg.logit_cap
        return np.tanh(out / cap) * cap


class InklingDraftGPU:
    """The drafter of Inkling 2 Mini on the GPU (models/inkling2/dspark.py has the NumPy reference and the
    semantics): its context is written by the target's programs (compile_inkling2_step with cfg.dspark); a draft
    is one program: the block [the anchor's embedding, mask_embed x 7] at pos through the 3 layers (INK_DPREP, the
    block's keys into the drafter's caches at pos .. pos + 7, INK_ATTN: the full layer over the context and the
    whole block, the local ones causal with the window from the block's start), the final norm, the head on rows
    1 .. 7, then the 7 Markov steps (DS_GATHER of markov_w1, rnn_proj, INK_RNN, fold, DS_MARKOV: the argmax)."""

    def __init__(self, dev):
        self.dev, self.m = dev, dev.model
        self.ds = self.m.cfg.dspark
        self.prog = None

    def _program(self):
        from reclank.ir import program as P
        from reclank.models.inkling2.program import DRING, FRING
        dev, m, ds, cfg = self.dev, self.m, self.ds, self.m.cfg
        H, B, R, V = cfg.H, ds.block, ds.rank, cfg.vocab
        nq, dkv = ds.nh * ds.hd, ds.nkv * ds.hd
        prog = P.Program()
        pos = prog.slot("pos")
        x = np.zeros((B, H), np.float32)
        ids = np.zeros(B, np.int32)
        frow = np.zeros(1, np.int32)
        prog.names.update(x=x, ids=ids, frow=frow)
        z = lambda *sh: np.zeros(sh, np.float32)  # noqa: E731
        F = m.F

        def lin(gname, xin, out, rows):
            mm = m.M(gname)
            w, ty = dev.dense(gname)
            prog.emit(P.KQ_LINEAR, None, None, None, xin, w, ty, mm.rows, mm.cols, rows, out)
        a, q, k, v, qo, att, o = z(B, H), z(B, nq), z(B, dkv), z(B, dkv), z(B, nq), z(B, nq), z(B, H)
        g, u, mm_, d = z(B, ds.inter), z(B, ds.inter), z(B, ds.inter), z(B, H)
        nosink = np.full((B, ds.nh), -np.inf, np.float32)
        dummy = np.zeros(16, np.float32)
        eps = float(ds.eps)
        for i in range(ds.L):
            b = "dspark.blk.%d." % i
            loc = i in ds.local
            ring = DRING if loc else 0
            prog.emit(P.RMS_NORM, x, F(b + "attn_norm.weight"), a, B, H, eps)
            lin(b + "attn_q.weight", a, q, B)
            lin(b + "attn_k.weight", a, k, B)
            lin(b + "attn_v.weight", a, v, B)
            prog.emit(P.INK_DPREP, q, F(b + "attn_q_norm.weight"), qo, pos, B, ds.nh, ds.hd, ds.theta, eps, 1, 0, 0)
            prog.emit(P.INK_DPREP, k, F(b + "attn_k_norm.weight"), prog.slot("DK.%d" % i), pos, B, ds.nkv, ds.hd,
                      ds.theta, eps, 1, 1, ring)
            prog.emit(P.INK_DPREP, v, None, prog.slot("DV.%d" % i), pos, B, ds.nkv, ds.hd, ds.theta, eps, 0, 1, ring)
            prog.emit(P.INK_ATTN, qo, dummy, prog.slot("DK.%d" % i), prog.slot("DV.%d" % i), dummy, nosink, pos, att, B,
                      ds.nh, ds.nkv, ds.hd, 0, 0, ds.window if loc else 0, 1.0 / float(np.sqrt(ds.hd)), ring,
                      0 if loc else 1, 1 if loc else 0)
            lin(b + "attn_output.weight", att, o, B)
            prog.emit(P.ADD, x, o, x, B * H)
            prog.emit(P.RMS_NORM, x, F(b + "ffn_norm.weight"), a, B, H, eps)
            lin(b + "ffn_gate.weight", a, g, B)
            lin(b + "ffn_up.weight", a, u, B)
            prog.emit(P.ENC_SILU_MUL, g, u, mm_, B * ds.inter)
            lin(b + "ffn_down.weight", mm_, d, B)
            prog.emit(P.ADD, x, d, x, B * H)
        h = z(B, H)
        prog.emit(P.RMS_NORM, x, F("dspark.output_norm.weight"), h, B, H, eps)
        base = z(B - 1, V)
        lin("lm_head", h[1:], base, B - 1)
        f_rnn, state, cat, pr, lat, bias = z(H), z(R), z(2 * R + 2 * H), z(1, 3 * R), z(1, R), z(1, V)
        zero = z(R)
        prog.emit(P.DS_GATHER, prog.slot("fr.0"), frow, 0, f_rnn, H)
        prog.emit(P.COPY, zero, state, state.nbytes)
        w1 = F("dspark.markov_w1.weight")
        for i in range(B - 1):
            prog.emit(P.COPY, state, cat[:R], state.nbytes)
            prog.emit(P.DS_GATHER, w1, ids, i, cat[R:2 * R], R)
            prog.emit(P.COPY, h[i + 1], cat[2 * R:2 * R + H], 4 * H)
            prog.emit(P.COPY, f_rnn, cat[2 * R + H:], 4 * H)
            lin("dspark.markov_rnn.weight", cat.reshape(1, -1), pr, 1)
            prog.emit(P.ADD, pr, F("dspark.markov_rnn.bias").reshape(1, -1), pr, 3 * R)
            prog.emit(P.INK_RNN, pr, state, lat, R)
            lin("dspark.markov_fold.weight", lat, bias, 1)
            prog.emit(P.ADD, bias, F("dspark.markov_fold.bias").reshape(1, -1), bias, V)
            prog.emit(P.DS_MARKOV, base, bias, ids, i, V)
        prog.keep += [base, bias, h, ids, frow]
        prog.tokens = B
        prog = prog.finish()
        from reclank.backends.cuda.runtime import GPUProgram
        return prog, GPUProgram(prog, graph=True, mirror=dev.g.mirror)

    def draft(self, cache, token, pos, n, eos_ids=()):
        """The drafts after token at pos (the target holds the rows before pos): at most 7."""
        from reclank.models.inkling2.program import FRING
        if self.prog is None:
            self.prog = self._program()
        prog, g = self.prog
        dev, m = self.dev, self.m
        x = prog.names["x"]
        x[0] = m.embed([token])[0]
        x[1:] = m.F("dspark.mask_embed")[None]
        prog.names["ids"][:] = 0
        prog.names["ids"][0] = token
        prog.names["frow"][0] = (pos - 1) % FRING
        for nm in ("x", "ids", "frow"):
            g.upload(nm)
        kw = dev._params(pos, self.ds.block, self.ds.block)
        g.bind(kw, dev.cache_dev)
        g.run()
        g.download("ids")
        out = [int(t) for t in prog.names["ids"][1:1 + n]]
        for j, t in enumerate(out):
            if t in eos_ids:
                return out[:j + 1]
        return out

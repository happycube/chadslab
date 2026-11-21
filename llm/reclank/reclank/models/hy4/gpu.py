"""Hy4-flash on the GPU (H3 of docs/HY4_PLAN.md): Hy4GPU is the machinery of Qwen3.8 on the GPU
(reclank/models/qwen/gpu38.py, Qwen4GPU; gpu35.QwenGPU: the hot experts and HotCache, the cold experts
on the CPU at the same time, the mixed groups of a prompt, the head) with the program of
compile_hy4_step (reclank/models/hy4/program.py) and Hy4's cache (Hy4Cache).

The experts: the Q4_K / Q6_K stacks of 512 of the file, on the latent of 1536 (cfg.moe_hidden); the
CPU part with act bit 512 (the clamped SwiGLU: Hy4Prog.moe_act), the GPU act kernels with
rc_gpu_set_moe_clamp. The shared expert is the program's. Engram's rows are gathered on the host
(Hy4Prog.engram_codes, the table in the page cache) and uploaded with the embeddings.

    m = Hy4Prog(path)
    g = Hy4GPU(m)
    cache = m.cache(8192)
    g.attach(cache)
    g.prefill(ids); logits = g.logits()
    g.step(token, pos); logits = g.logits()
"""
from __future__ import annotations

import os

import numpy as np

from reclank.backends.cuda.runtime import lib
from reclank.ir import alloc
from reclank.models.hy4.program import Hy4Cache, Hy4MTPCache, compile_hy4_step
from reclank.models.qwen.gpu35 import MT, QwenGPU
from reclank.models.qwen.gpu38 import Qwen4GPU


class Hy4Emit:
    """The model as compile_hy4_step sees it for a GPU program (glm53.gpu.GLM53Emit for Hy4)."""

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

    @property
    def maxn(self):
        return self.dev.maxn

    def rope(self):
        """The rope tables of the programs: the positions of the largest context (Hy4GPU.npos)."""
        return self.m.rope(self.dev.npos)

    def dense(self, gname):
        return self.dev.dense(gname)

    def moe(self, prog, i, x, idx, val, slog, out, side=None):
        """side (or None): emits the records that do not need the experts (the shared expert): in the
        split form while the CPU runs the cold experts, else after the experts."""
        from reclank.ir import program as P
        if self.fetch or self.mix:
            (self.dev._moe_fetch if self.fetch else self.dev._moe_mix)(prog, i, x, idx, val, slog, out)
            if side is not None:
                side()
            return
        if self.t > 1:
            sel = self.dev.sel_of(self.t)
            prog.emit(P.COPY, idx, sel[i], idx.nbytes)
        self.dev._moe_split(prog, i, x, idx, val, slog, out, side=side)


# The key of mtp_progs of the MTP block's attention alone (Hy4GPU.mtp_cache) of t rows: MTP_CACHE_KEY + t.
MTP_CACHE_KEY = 100000
# mtp_rows: above this many rows (a prompt's), the rows before the last into the cache alone (mtp_cache).
MTP_ROWS_SPLIT = 16


class Hy4GPU(Qwen4GPU):
    """Hy4-flash (a Hy4Prog) on the GPU; see the module text."""

    # The programs of a prompt stay through the decode (RECLANK_GPU_WARM_SHORT=1: they go at its first step,
    # their memory to HotCache's warm experts, as QwenGPU's): 1.35 GB (the windows of the experts, the
    # chunks of the attention), and made again they took 3.4 s of the next prompt of 4000 tokens (315
    # against 433 tok/s), with no gain in the first 64 steps of the decode.
    warm_short = os.environ.get("RECLANK_GPU_WARM_SHORT", "0") == "1"

    def __init__(self, model, hot_gb=None, counts=None, graph=True, ctx=None, mtp=False):
        """mtp: the MTP block (blk.L) on the GPU when the file has it (its program, cache and experts:
        mtp, verify, commit); False: none (no memory for it)."""
        self.head_progs, self.mtp_progs, self.sel_bufs = {}, {}, {}
        self._qsa_buf = None
        self.mcache = None
        self.model = model
        # the width of the MTP block's h (the head's input; Qwen3.8's are its 4 streams): the engine's
        self.mtp_width = model.cfg.H
        os.environ.setdefault("RECLANK_PART_DYN_MIN", "3")
        # the positions of the rope tables of the programs: the largest context (ctx, RECLANK_GPU_CTX, else
        # 32768)
        self.npos = int(ctx or os.environ.get("RECLANK_GPU_CTX", "0") or 32768)
        # the pools of the indexer's scores (a literal of the programs): those of npos
        self.maxn = self.npos // model.cfg.kpool + 1
        lib().rc_gpu_set_moe_rot(0)
        lib().rc_gpu_set_moe_clamp(1)
        if counts is None:
            path = os.environ.get("RECLANK_EXPERT_COUNTS") or os.path.join(
                os.path.dirname(getattr(model, "path", "")), "expert_profile.npy")
            if os.path.exists(path):
                counts = np.load(path)
        QwenGPU.__init__(self, model, hot_gb=hot_gb, counts=counts if counts is not False else None, graph=graph,
                         ctx=ctx, mtp=bool(mtp) and model.has_mtp)

    def _cache_types(self):
        return (Hy4Cache, Hy4MTPCache) if self.has_mtp else (Hy4Cache,)

    def _dense_bytes(self, bf16_as_q8=None):
        """The bytes of the dense tensors on the GPU: all but the experts, the embeddings, the head and
        the Engram table (the MTP block's when it runs)."""
        from reclank.formats.gguf import tensor_bytes
        L = self.model.cfg.L
        skip = ("token_embd.weight", "output.weight", "per_layer_token_embd.weight")
        n = 0
        for name, (dims, t, _o) in self.model.g.tensors.items():
            if "_exps" in name or name in skip or (name.startswith("blk.%d." % L) and not self.has_mtp):
                continue
            n += tensor_bytes(dims, t)
        return n

    def _scratch_names(self):
        return ("scores",)

    def _compile(self, t, verify=False, fetch=False):
        """(A verify group is a group: no state but the rows of the cache, which commit keeps n of;
        its routers' choices go to sel_of for HotCache, as any group's.)"""
        from reclank.ir import program as P
        self._pool = {}
        prog = compile_hy4_step(Hy4Emit(self, t, verify, fetch), t)
        if fetch:
            first = []
            for i in self.moe_layers[:2]:
                ranges = self.tables[i][3]
                first.append((P.FETCH, [prog._enc(ranges), prog._enc(len(ranges)),
                                        prog._enc(i), prog._enc(i % 2)]))
            prog.recs[:0] = first
            prog.finish()       # (the code again with the FETCH records: compile_hy4_step finished it)
        prog = self._pack(prog)
        prog.sel_buf = self.sel_bufs.get(t)
        return prog

    def _compile_mix(self, t):
        self._pool = {}
        return self._pack(compile_hy4_step(Hy4Emit(self, t, False, False, mix=True), t))

    def _params(self, pos, t, nreal):
        cache = self.cache
        assert pos + t <= cache.max_len, "the cache is too short"
        self.cache_dev.share_tail(pos + t, self.cache_dev.before)
        assert pos + t <= self.npos, "hy4: position %d past the rope tables of %d (ctx)" % (pos + t, self.npos)
        # (the indexer's scores: a scratch of t x maxn, no copy)
        kw = {"pos": pos, "nreal": nreal, "scores": np.empty(t * self.maxn, np.float32)}
        for i, kv in cache.kv.items():
            kw["lat.%d" % i] = kv[0]
            if len(kv) > 1:
                kw["ivg.%d" % i], kw["pooled.%d" % i] = kv[1], kv[2]
        return kw

    def _inputs(self, prog, g, ids, pos=0, media=None):
        """The embeddings in each stream and the Engram rows of the tokens ids at pos (the cache keeps
        the last tokens before them)."""
        cfg = self.cfg
        t = len(ids)
        pos = self.cache.n          # (every run starts at the cache's end; gpu38's step gives no pos)
        x = self.model.embed(ids)
        H = prog.names["H"]
        H[:t] = np.repeat(x[:, None, :], cfg.hc_count, axis=1).reshape(t, -1)
        H[t:] = 0.0
        g.upload("H")
        if self.model.table is not None:
            codes = self.model.engram_codes(self.cache.ple_ids, ids, pos)
            for e in range(codes.shape[0]):
                a = prog.names.get("eg.%d" % e)
                if a is None:
                    continue
                a[:t] = codes[e]
                a[t:] = 0
                g.upload("eg.%d" % e)
            ctx = cfg.ngram - 1
            self.cache.ple_ids = np.concatenate([self.cache.ple_ids, np.asarray(ids, np.int64)])[-ctx:].copy()

    def attach(self, cache):
        """Copy the cache to the GPU, with a new cache of the MTP block (has_mtp)."""
        assert isinstance(cache, Hy4Cache)
        assert cache.max_len <= self.npos, "a cache of %d positions: the programs were made for %d (ctx)" % (
            cache.max_len, self.npos)
        self.cache_dev.attach(cache)
        self.cache = cache
        if self.has_mtp:
            self.mcache = Hy4MTPCache(self.cfg, cache.max_len)
            self.cache_dev.add(self.mcache.kv[self.L], fresh=True)
        self.cache_dev.finish()

    # ---- the verify groups and the MTP block (speculative.QwenTarget, QwenMTPDrafter) ----

    def commit(self, n):
        """Keep the first n tokens of the last verify group: cache.n, Engram's history (the tokens
        before the group and the n kept), and HotCache scores those rows' choices. (No recurrent
        state: the rows past cache.n stay until a later run writes them; a pool of the indexer that
        rejected rows completed is made again by the run that completes it.)"""
        prog, pos, ids, snap = self._pending
        sel = self._sel_host(prog.tokens, prog)
        self._score(prog.tokens, n, self.moe_layers, sel=sel)
        ctx = self.cfg.ngram - 1
        self.cache.ple_ids = np.concatenate([snap[0], np.asarray(ids[:n], np.int64)])[-ctx:].copy()
        self.cache.n = pos + n
        self._pending = None

    def streams(self, rows):
        """The head's inputs of the last rows rows of the last run (the h of the MTP block)."""
        return QwenGPU.streams(self, rows)

    def _mtp_group(self, t, cache=False):
        """The MTP block's program of t rows; cache: its attention only (the rows into its cache: key
        MTP_CACHE_KEY + t, above MT, so it goes with the programs of a prompt)."""
        key = MTP_CACHE_KEY + t if cache else t
        e = self.mtp_progs.get(key)
        if e is None:
            self._pool = {}
            prog = self._pack(compile_hy4_step(Hy4Emit(self, t, False, False), t, mtp=True, mtp_cache=cache))
            prog.sel_buf = self.sel_bufs.get(t)
            e = self.mtp_progs[key] = (prog, self._gpu_program(prog, ("mtp_progs", key)))
        self._used(key, "mtp_progs")
        return e

    def mtp(self, Hs, ids, pos):
        """The MTP block on rows j: the token ids[j] at pos + j and Hs[j], the head's input of the
        model at pos + j - 1 (host rows). logits() then gives the drafts. Return the block's head
        inputs (host rows: the Hs of a chained draft)."""
        cfg = self.cfg
        t = len(ids)
        size = next((s for s in (1, 2, 4, 8, 16, 64, 128, 256) if s >= t), None)
        assert size is not None, "a group of the MTP block has at most 256 rows"
        assert pos + size <= self.mcache.max_len, "the MTP cache is too short"
        self._warm_on(prompt=size > MT)
        prog, g = self._mtp_group(size)
        if self.hot_cache is not None:
            self.hot_cache.prepare()
        e, h = prog.names["e"], prog.names["h"]
        e[:t] = self.model.embed(ids)
        e[t:] = 0.0
        h[:t] = np.asarray(Hs, np.float32).reshape(t, -1)
        h[t:] = 0.0
        g.upload("e")
        g.upload("h")
        L = self.L
        self.cache_dev.share_tail(pos + size, self.cache_dev.before)
        lat, ivg, pooled = self.mcache.kv[L]
        kw = {"pos": pos, "nreal": t, "scores": np.empty(size * self.maxn, np.float32),
              "lat.%d" % L: lat, "ivg.%d" % L: ivg, "pooled.%d" % L: pooled}
        g.bind(kw, self.cache_dev, scratch=("scores",))
        g.run()
        g.download("xn")
        if self.hot_cache is not None:
            if size == 1:
                k = cfg.top_k
                r = [i for i, e2 in enumerate(self.hot_cache.layers) if e2["layer"] == L]
                self.hot_cache.score_rows(r, self.stores[L]["ip"][None, k + 1:2 * k + 1])
            else:
                self._score(size, t, (L,), sel=self._sel_host(size, prog))
        self.mcache.n = pos + t
        self.last = g.mirror.buffer_of(prog.names["xn"]).ptr + (t - 1) * cfg.hidden_size * 4
        self._mtp_last = self.last
        self.rows = t
        return prog.names["xn"][:t].copy()

    def mtp_cache(self, Hs, ids, pos):
        """The MTP block's attention on rows (groups of 256): their keys into its cache, no output (the
        rows of a prompt before the last, which no draft reads; their MoE, the BF16 experts mostly on
        the CPU, took 0.65 s of a prompt of 457 tokens)."""
        L, t0 = self.L, len(ids)
        for c0 in range(0, t0, 256):
            t = min(256, t0 - c0)
            size = next(s for s in (1, 2, 4, 8, 16, 64, 128, 256) if s >= t)
            p = pos + c0
            assert p + size <= self.mcache.max_len, "the MTP cache is too short"
            self._warm_on(prompt=size > MT)
            prog, g = self._mtp_group(size, cache=True)
            e, h = prog.names["e"], prog.names["h"]
            e[:t] = self.model.embed(ids[c0:c0 + t])
            e[t:] = 0.0
            h[:t] = np.asarray(Hs[c0:c0 + t], np.float32).reshape(t, -1)
            h[t:] = 0.0
            g.upload("e")
            g.upload("h")
            self.cache_dev.share_tail(p + size, self.cache_dev.before)
            lat, ivg, pooled = self.mcache.kv[L]
            kw = {"pos": p, "nreal": t, "scores": np.empty(size * self.maxn, np.float32),
                  "lat.%d" % L: lat, "ivg.%d" % L: ivg, "pooled.%d" % L: pooled}
            g.bind(kw, self.cache_dev, scratch=("scores",))
            g.run()
            self.mcache.n = p + t

    def mtp_rows(self, Hs, ids, pos):
        """mtp on any count of rows (groups of 256); above MTP_ROWS_SPLIT rows, the rows before the last
        through mtp_cache and the last alone (its output and logits: those a draft reads)."""
        t = len(ids)
        if t > MTP_ROWS_SPLIT and os.environ.get("RECLANK_HY4_MTP_CACHE", "1") != "0":
            self.mtp_cache(Hs[:t - 1], ids[:t - 1], pos)
            return self.mtp(Hs[t - 1:], ids[t - 1:], pos + t - 1)
        hm = None
        for c0 in range(0, t, 256):
            hm = self.mtp(Hs[c0:c0 + 256], ids[c0:c0 + 256], pos + c0)
        return hm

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

from reclank.backends.cuda.gpumm import Buffer, pinned
from reclank.backends.cuda.runtime import _check, lib
from reclank.ir import alloc, program as P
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
        self.dev, self.m, self.t, self.verify, self.fetch, self.mix = dev, dev.model, t, verify, fetch, mix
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
        if self.fetch or (self.dev.resident and self.t > 1 and GROUP_MOE_SMALL):
            self.dev._moe_group(prog, i, x, idx, val, slog, out)
            return
        assert not self.mix, "inkling2: no mixed groups (resident)"
        if self.verify and self.t > 1 and not self.dev.resident:
            prog.emit(P.COPY, idx, self.dev.sel_of(self.t)[i], idx.nbytes)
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
        # On 2-socket NUMA hosts, default RECLANK_GPU_PARTS=1 before CUDA loads (so helper threads
        # pin to the GPU's node) whenever non-resident mode is expected; full expert copies (~15.7 GB)
        # then live on both NUMA nodes with zero cross-socket reads.
        if "RECLANK_GPU_PARTS" not in os.environ:
            from reclank.backends.cuda import runtime as _rt
            from reclank.runtime import moe_parts, numa
            eff_ctx = int(ctx or os.environ.get("RECLANK_GPU_CTX", "0") or 0)
            want_nonres = (hot_gb is not None or bool(os.environ.get("RECLANK_GPU_HOT_GB"))
                           or os.environ.get("RECLANK_GPU_RESIDENT") == "0" or eff_ctx > 131072)
            if want_nonres and _rt._lib is None and numa.enabled() and len(moe_parts.nodes()) == 2:
                os.environ["RECLANK_GPU_PARTS"] = "1"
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

    def _stage_per(self):
        """Max per-expert bytes across all MoE layers (MXFP8 layers 20-23 need 8.2 MB vs NVFP4's 4.5 MB)."""
        return [max(self._expert_nb(self.model.M("layers.%d.mlp.switch_mlp.%s" % (i, n))) for i in self.moe_layers)
                for n in ("gate_proj", "up_proj", "down_proj")]

    def _dense_fixed_bytes(self):
        """Non-expert dense tensors on the GPU (excluding embeddings, head, and MXFP8 expert stores)."""
        from reclank.formats.gguf import tensor_bytes
        n = 0
        for name, (dims, t, _o) in self.model.g.tensors.items():
            if "_exps" in name or name in ("token_embd.weight", "output.weight"):
                continue
            n += tensor_bytes(dims, t) if t in (0, 30) else self.model.g.raw(name)[0].nbytes
        return n

    def _dense_bytes(self, bf16_as_q8=None):
        """The bytes of the dense tensors on the GPU: all but the experts, the embeddings and the head."""
        return self._dense_fixed_bytes() + self._own_store_bytes()

    def _plan_n_slots(self, model, hot_gb, per):
        """Slot budget for Inkling 2 Mini: check full residency first (NVFP4 + MXFP8); if non-resident
        (e.g. 512K ctx on 24 GB), size slots accurately across both NVFP4 (20 layers) and MXFP8 (4 layers)
        plus 2 MXFP8-sized staging buffers instead of over-reserving all 512 MXFP8 experts."""
        E = self.E
        Lp = self._pool_layer_count(model)
        Lown = len(self.moe_layers) - Lp
        per_own = sum(self._stage_per()) if Lown > 0 else per
        per_all = Lp * per + Lown * per_own
        if hot_gb is not None:
            return int(max(1, hot_gb * 1e9 // per_all))
        head = self._gpu_bytes("output.weight")
        prog_gb = float(os.environ.get("RECLANK_GPU_PROGRAM_GB", "2.0"))
        fixed_room = self.free0 - self._dense_fixed_bytes() - head - prog_gb * 1e9 - self._kv_bytes(self.ctx)
        if fixed_room >= E * per_all:
            return E
        # Non-resident: n slots across all 24 layers + 2 * (E - n) staging buffers sized for MXFP8.
        return int(max(1, (fixed_room - 2 * E * per_own) // max(1, per_all - 2 * per_own)))

    def _prefer_dual_numa(self):
        return not self.resident

    def _numa_copy_experts(self):
        """Keep full copies of Inkling's experts (~15.7 GB) on both NUMA nodes when non-resident:
        node `gnode` (the GPU's node) feeds local PCIe DMA and part 0, and `other` feeds part 1."""
        self.numa_mats1 = {}
        if self.resident or os.environ.get("RECLANK_GPU_NUMA_COPY", "auto") == "0":
            return
        if getattr(self, "zc_dev", None):
            return
        from reclank.backends.cpu import cops
        from reclank.runtime import moe_parts, numa
        if not numa.enabled():
            return
        nodes = sorted(set(numa.node_of_cpu().values()))
        if len(nodes) != 2:
            return
        gnode = self._gpu_node()
        other = nodes[1] if gnode == nodes[0] else nodes[0]
        mats = [(i, name, self.model.M("layers.%d.mlp.switch_mlp.%s" % (i, name)))
                for i in self.moe_layers for name in ("gate_proj", "up_proj", "down_proj")]
        xbytes = sum(m.data.nbytes for _i, _n, m in mats)
        if xbytes > 0.5 * min(numa.node_bytes(gnode), numa.node_bytes(other)):
            return super()._numa_copy_experts()
        import sys
        import time
        t0 = time.time()
        copied = 0
        for i, name, m in mats:
            src = m.data.reshape(-1).view(np.uint8)
            hn = moe_parts.home_node(src)
            if hn == gnode:
                a0 = src
                a1 = numa.empty_on(src.nbytes, np.uint8, other, strict=True)
                cops.kq_memcpy_par(a1, a0)
                copied += src.nbytes
            elif hn == other:
                a1 = src
                a0 = numa.empty_on(src.nbytes, np.uint8, gnode, strict=True)
                cops.kq_memcpy_par(a0, a1)
                copied += src.nbytes
            else:
                a0 = numa.empty_on(src.nbytes, np.uint8, gnode, strict=True)
                a1 = numa.empty_on(src.nbytes, np.uint8, other, strict=True)
                cops.kq_memcpy_par(a0, src)
                cops.kq_memcpy_par(a1, a0)
                copied += 2 * src.nbytes
            m.data = a0
            self.numa_mats1.setdefault(i, {})[name] = a1
        if os.environ.get("RECLANK_QUIET") != "1":
            dt = time.time() - t0
            print("the experts on node %d and on node %d (full dual-node copy): %.1f GB copied in %.1f s (%.1f GB/s)" % (
                gnode, other, copied / 1e9, dt, copied / 1e9 / max(dt, 1e-9)), file=sys.stderr)

    def _register_experts(self):
        """Page-lock Inkling's writable expert arrays for fast PCIe DMA when non-resident."""
        if self.resident or os.environ.get("RECLANK_GPU_REGISTER", "1") == "0":
            return
        super()._register_experts()
        if getattr(self, "_registered", None):
            return
        import sys
        import time
        t0 = time.time()
        total = 0
        self._registered = []
        for i in self.moe_layers:
            for name in ("gate_proj", "up_proj", "down_proj"):
                a = self.model.M("layers.%d.mlp.switch_mlp.%s" % (i, name)).data
                if not lib().rc_gpu_host_register_rw(a.ctypes.data, a.nbytes):
                    print("cudaHostRegister: %s" % lib().rc_gpu_last_error().decode(), file=sys.stderr)
                    return
                self._registered.append(a)
                total += a.nbytes
        if os.environ.get("RECLANK_QUIET") != "1":
            print("the experts page-locked for the copies to the GPU: %.1f GB in %.1f s" % (
                total / 1e9, time.time() - t0), file=sys.stderr)

    def _scratch_names(self):
        return ()

    def _compile(self, t, verify=False, fetch=False):
        from reclank.ir import program as P
        from reclank.models.inkling2.program import visits
        self._pool = {}
        self._visits = visits(self.cfg)
        self._visit_idx = 0
        self._compiling_fetch = bool(fetch)
        prog = compile_inkling2_step(Inkling2Emit(self, t, verify, fetch), t, verify=verify)
        if fetch and not self.resident:
            # Prime the two staging buffers for visits 0 and 1 (v % 2 == layer % 2 for all 48 visits).
            first = []
            for v in range(min(2, len(self._visits))):
                lay = self._visits[v][0]
                ranges = self.tables[lay][3]
                first.append((P.FETCH, [prog._enc(ranges), prog._enc(len(ranges)),
                                        prog._enc(v), prog._enc(v % 2)]))
            prog.recs[:0] = first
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
            g = GPUProgram(cp, graph=os.environ.get("RECLANK_INK_COMMIT_GRAPH", "1") != "0", mirror=self.g.mirror)
            e = prog.commit_prog = (cp, g)
        return e

    def commit(self, n):
        prog, pos = self._pending[0], self._pending[1]
        sel = self._sel_host(prog.tokens, prog) if self.hot_cache is not None and prog.tokens > 1 else None
        cp, g = self._commit_prog(prog)
        # (the states' device buffers as the last bind found them: then only nreal changes; a bind took 0.35 ms of
        # a round, the GPU idle)
        dev = self.cache_dev
        key = (id(self.cache),) + tuple(dev.device(a) for a in self.cache.conv.values())
        s = cp.by_name.get("nreal")
        if getattr(g, "bound_key", None) == key and s is not None and "pos" not in cp.by_name:
            g.env[s.index] = int(n)
        else:
            g.bind(self._params(pos, 1, n), dev)
            g.bound_key = key
        g.run()
        if sel is not None:
            self._score(prog.tokens, n, range(self.L), sel=sel)
        self.cache.n = pos + n
        self._pending = None

    def _compile_mix(self, t):
        self._pool = {}
        return self._pack(compile_inkling2_step(Inkling2Emit(self, t, False, False, mix=True), t))

    def _moe_group(self, prog, i, h, idx, val, slog, out):
        """The experts of layer i of a large group. Resident: tables point directly at VRAM slots (no copies).
        Non-resident: visit-pipelined GP_FETCH into 2 MXFP8-sized staging buffers (v % 2 == i % 2 because
        n_loop = 12 is even)."""
        from reclank.ir import program as P
        cfg = self.cfg
        st = self.stores[i]
        k, E, hidden, inner = cfg.top_k, cfg.num_experts, cfg.H, cfg.moe_inter
        t = h.shape[0]
        P_ = t * k + t
        if i not in self.tables:
            self._make_tables()
            self._fill_tables()
        tg, tu, td, _ranges = self.tables[i]
        shared, stype = self._shared(i)
        gm, _um, dm = st["mats"]
        tiles = -(-P_ // 64) + E + 1
        work = self._buf("work", lambda: np.zeros(8 + 2 * (E + 2) + 2 * P_ + 3 * tiles, np.int32))
        z = lambda *sh: P.lazy_zeros(sh)  # noqa: E731
        W = self._pair_rows(P_, gm.type, dm.type, shared[0] is not None)
        do_fetch = getattr(self, "_compiling_fetch", False) and not self.resident
        if do_fetch:
            v = self._visit_idx
            self._visit_idx += 1
            assert (v % 2) == (i % 2), "inkling2 non-resident fetch expects even loop length (v=%d, layer=%d)" % (v, i)
            prog.emit(P.FETCH_WAIT, v)
        prog.emit(P.KQ_GROUP_MOE, h, val, idx, t, k, E, hidden, inner, tg, tu, td, gm.type, dm.type, *shared, stype,
                  slog, work, self._tmp("act", lambda: z(W, 2 * inner)), self._tmp("act2", lambda: z(W, inner)),
                  self._tmp("de", lambda: z(W, hidden)), out, prog.slot("nreal"))
        if do_fetch:
            prog.emit(P.FETCH_DONE, v % 2)
            vis = self._visits
            if v + 2 < len(vis):
                nxt = vis[v + 2][0]
                ranges = self.tables[nxt][3]
                prog.emit(P.FETCH, ranges, len(ranges), v + 2, v % 2)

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
        self._head_runs = getattr(self, "_head_runs", 0) + 1
        out = QwenGPU.logits(self, rows)
        cap = self.cfg.logit_cap
        return np.tanh(out / cap) * cap

    def spec_accept(self, q, drafts, t, u):
        """Rejection sampling of a verify group of len(drafts) + 1 rows against the drafter's rows q (device
        address, [k, V] before the softcap: InklingDraftGPU.qrows) at the temperature t, the uniforms u (k + 1):
        (the drafts kept, the token after them). rc_gpu_spec_accept on the GPU: 8 bytes to the host."""
        k = len(drafts)
        rows = k + 1
        hp, hg = self._kq_head(rows)
        assert 1 <= rows <= self.rows
        step = self.cfg.hidden_size * 4
        _check(lib().rc_gpu_d2d(hg.mirror.buffer_of(hp.names["x"]).ptr, self.last - (rows - 1) * step, rows * step))
        hg.run()
        self._head_runs = getattr(self, "_head_runs", 0) + 1
        if getattr(self, "_spec", None) is None:
            self._spec = (Buffer(128, "program"), pinned((128,), np.uint8), Buffer(512, "program"),
                          Buffer(8, "program"), pinned((2,), np.int32))
        inb, inh, stb, outb, outh = self._spec
        inh[:] = 0
        inh[:32].view(np.int32)[:k] = drafts
        inh[32:32 + 72].view(np.float64)[:k + 1] = u
        _check(lib().rc_gpu_h2d(inb.ptr, inh.ctypes.data, 128))
        out = hp.names["out"]
        _check(lib().rc_gpu_spec_accept(hg.mirror.buffer_of(out).ptr, q, k, out.shape[-1], self.cfg.logit_cap,
                                        float(t), inb.ptr, stb.ptr, outb.ptr))
        _check(lib().rc_gpu_d2h(outh.ctypes.data, outb.ptr, 8))
        return int(outh[0]), int(outh[1])

    def logits_dev(self):
        """The logits of the last row left on the GPU (DevLogits): a step's sampler takes its token there (4
        bytes to the host, not the 0.8 MB row and its softcap on the host); np.asarray of it gives logits()."""
        assert not self._q6k_head()
        hp, hg = self._kq_head(1)
        _check(lib().rc_gpu_d2d(hg.mirror.buffer_of(hp.names["x"]).ptr, self.last, self.cfg.hidden_size * 4))
        hg.run()
        self._head_runs = getattr(self, "_head_runs", 0) + 1
        return DevLogits(self, hp, hg)


class DevLogits:
    """The logits of a step's row on the GPU (Inkling2GPU.logits_dev), before the softcap. sample_dev(t, u):
    the token of the sampler at the temperature t alone from its uniform u (rc_gpu_sample_row: the softcap and
    rng.choice's inverse CDF on the GPU; t <= 0 the best, as np.argmax of the capped row); np.asarray: the row
    on the host with the softcap, as logits(). Good until the head runs again (a later step's logits)."""

    def __init__(self, dev, hp, hg):
        self.dev, self.hp, self.hg = dev, hp, hg
        self.run = dev._head_runs
        self._host = None

    def _live(self):
        if self.dev._head_runs != self.run:
            raise RuntimeError("DevLogits: the head ran again; these logits are gone")

    def sample_dev(self, t, u):
        self._live()
        d = self.dev
        if getattr(d, "_sample_buf", None) is None:
            d._sample_buf = Buffer(4, "program")
            d._sample_host = pinned((1,), np.int32)
        out = self.hp.names["out"]
        _check(lib().rc_gpu_sample_row(self.hg.mirror.buffer_of(out).ptr, out.shape[-1], d.cfg.logit_cap,
                                       float(t), float(u or 0.0), d._sample_buf.ptr))
        _check(lib().rc_gpu_d2h(d._sample_host.ctypes.data, d._sample_buf.ptr, 4))
        return int(d._sample_host[0])

    def __array__(self, dtype=None, copy=None):
        if self._host is None:
            self._live()
            self.hg.download("out")
            cap = self.dev.cfg.logit_cap
            self._host = np.tanh(self.hp.names["out"][0] / cap) * cap
        return self._host if dtype is None else self._host.astype(dtype, copy=False)

    def reshape(self, *shape):
        return np.asarray(self).reshape(*shape)


# The BF12 products of a verify group (2 to 4 tokens) of at most 4096 rows on the CUDA cores, a visit's in one
# launch (runner.cu bf12_grp_cc; the 3090: a verify of 2 tokens 23.0 -> 21.2 ms). The runner reads it once, at
# the first launch; RECLANK_GPU_BF12_GRP_CC=0: the tensor cores.
os.environ.setdefault("RECLANK_GPU_BF12_GRP_CC", "1")

# The drafter's local layers as vLLM runs them (vllm/models/inkling2/nvidia/dspark.py, with Thinking Machines; and
# llama.cpp's DSpark): the block not causal, the context the 1024 positions before the block's start. The P6000,
# 4 chats of 160 tokens with thinking on and off, 7 drafts: 1.57 / 1.61 -> 1.73 / 1.77 accepted a round.
# RECLANK_INK_DS_BIDIR=0: the reading of SGLang's defaults before (the block causal, 1023 positions).
DS_BIDIR = os.environ.get("RECLANK_INK_DS_BIDIR", "1") != "0"
# The Markov steps' argmax by DS_MK_NB blocks with the fold's bias in it (runner.cu k_ds_markov_mb: the 3090,
# 85 us a step by one block, and a GP_ADD of 200058 less); RECLANK_INK_DS_MK=0: one block and the add.
DS_MK = os.environ.get("RECLANK_INK_DS_MK", "1") != "0"
DS_MK_NB = 128      # (step.cuh)

class InklingDraftGPU:
    """The drafter of Inkling 2 Mini on the GPU (models/inkling2/dspark.py has the NumPy reference and the
    semantics): its context is written by the target's programs (compile_inkling2_step with cfg.dspark); a draft
    is one program: the block [the anchor's embedding, mask_embed x 7] at pos through the 3 layers (INK_DPREP, the
    block's keys into the drafter's caches at pos .. pos + 7, INK_ATTN: every layer over the whole block, the full
    one over the context, the local ones over the 1024 positions before the block's start: DS_BIDIR), the final
    norm, the head on rows 1 .. n, then the n Markov steps (DS_GATHER of markov_w1, rnn_proj, INK_RNN, fold,
    DS_MARKOV: the argmax): a program for each count n of drafts (the block stays 8 rows: its attention is not
    causal, so the masks after row n change rows 1 .. n)."""

    def __init__(self, dev):
        self.dev, self.m = dev, dev.model
        self.ds = self.m.cfg.dspark
        self.progs = {}
        self.last_n = 0
        # (the drafts of a sampled request: DS_MARKOV's Gumbel-max, rejection sampling; core/speculative.stream)
        self.samples = DS_MK

    def _program(self, n):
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
            # (the local layers: INK_ATTN's window counts the anchor, so 1025 for the 1024 positions before it)
            lwin = ds.window + 1 if DS_BIDIR else ds.window
            prog.emit(P.INK_ATTN, qo, dummy, prog.slot("DK.%d" % i), prog.slot("DV.%d" % i), dummy, nosink, pos, att, B,
                      ds.nh, ds.nkv, ds.hd, 0, 0, lwin if loc else 0, 1.0 / float(np.sqrt(ds.hd)), ring,
                      1 if (DS_BIDIR or not loc) else 0, 1 if loc else 0)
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
        base = z(n, V)
        lin("lm_head", h[1:1 + n], base, n)
        f_rnn, state, cat, pr, lat, bias = z(H), z(R), z(2 * R + 2 * H), z(1, 3 * R), z(1, R), z(1, V)
        zero = z(R)
        prog.emit(P.DS_GATHER, prog.slot("fr.0"), frow, 0, f_rnn, H)
        prog.emit(P.COPY, zero, state, state.nbytes)
        w1 = F("dspark.markov_w1.weight")
        part = np.zeros(2 * DS_MK_NB + 1, np.float32)
        rs = np.zeros(4, np.float32)       # (the temperature, the seed's two words: draft's temp and seed)
        prog.names["rs"] = rs
        for i in range(n):
            prog.emit(P.COPY, state, cat[:R], state.nbytes)
            prog.emit(P.DS_GATHER, w1, ids, i, cat[R:2 * R], R)
            prog.emit(P.COPY, h[i + 1], cat[2 * R:2 * R + H], 4 * H)
            prog.emit(P.COPY, f_rnn, cat[2 * R + H:], 4 * H)
            lin("dspark.markov_rnn.weight", cat.reshape(1, -1), pr, 1)
            prog.emit(P.ADD, pr, F("dspark.markov_rnn.bias").reshape(1, -1), pr, 3 * R)
            prog.emit(P.INK_RNN, pr, state, lat, R)
            lin("dspark.markov_fold.weight", lat, bias, 1)
            if DS_MK:
                prog.emit(P.DS_MARKOV, base, bias, ids, i, V, part, F("dspark.markov_fold.bias"), rs,
                          float(cfg.logit_cap))
            else:
                prog.emit(P.ADD, bias, F("dspark.markov_fold.bias").reshape(1, -1), bias, V)
                prog.emit(P.DS_MARKOV, base, bias, ids, i, V)
        prog.keep += [base, bias, h, ids, frow, part, rs]
        prog.names["base"] = base
        prog.tokens = B
        prog = prog.finish()
        from reclank.backends.cuda.runtime import GPUProgram
        # (a live program of the target's LRU, as the Gemma drafter's: the head's device copy is also the target's
        # head programs', and their eviction freed it under this graph: the server's first draft at 114688 on the
        # P6000, k_kq_linear_bf12_r reading freed memory)
        dev.__dict__.setdefault("extra_progs", []).append(prog)
        return prog, GPUProgram(prog, graph=True, mirror=dev.g.mirror)

    def qrows(self):
        """The device address of the last draft's rows of logits (before the softcap: [n, V], row j the logits of
        draft j) and n."""
        prog, g = self.progs[self.last_n]
        return g.mirror.buffer_of(prog.names["base"]).ptr, self.last_n

    def draft(self, cache, token, pos, n, eos_ids=(), temp=0.0, seed=0):
        """The drafts after token at pos (the target holds the rows before pos): at most 7. temp > 0 (DS_MK): each
        sampled from softmax(softcap(logits) / temp), the noise from seed (64 bits); else the best."""
        from reclank.models.inkling2.program import FRING
        n = max(1, min(int(n), self.ds.block - 1))
        if n not in self.progs:
            self.progs[n] = self._program(n)
        prog, g = self.progs[n]
        self.last_n = n
        dev, m = self.dev, self.m
        if DS_MK:
            rs = prog.names["rs"]
            rs[0] = temp if temp and temp > 0 else 0.0
            rs[1:3] = np.array([seed & 0xffffffff, (seed >> 32) & 0xffffffff], np.uint32).view(np.float32)
            g.upload("rs")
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

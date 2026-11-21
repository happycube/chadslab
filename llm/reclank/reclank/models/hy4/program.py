"""The program of a step of Hy4-flash on the GPU (H3 of docs/HY4_PLAN.md): the records of the layers of
the reference (reclank/models/hy4/model.py, Hy4Model) for the GPU runner, and the model as the GPU
machinery of Qwen (reclank/models/qwen/gpu35.py, QwenGPU) takes it.

compile_hy4_step(em, t) has the inputs names["H"] (t x 4 hidden: the embeddings in each stream) and
names["eg.<e>"] (t x 16 x 96: the E4M3 rows of Engram module e, gathered on the host), and the output
names["xn"] (the input of the head). A layer:

- Engram (layers 1, 11, 21, 31): HY_ENGRAM_ROWS (the values, normed, times the lookup norm), the
  Q8_0 engram_kv, HY_ENGRAM (the gates into the streams);
- HY_HC_PRE (the mixes of the streams, the pre and post gates, the input and its norm);
- the attention: q_a, its norm, q_b; kv_a_mqa, HY_KV (the latent normed and the rope key into the
  float16 cache); Q8_GLINEAR (each head's k_b on q_nope: the latent query), HY_ATTN (keys of 576,
  the sink, the window of the SWA layers; full attention on the others: exact below 2048 keys, the
  indexer is H4), Q8_GLINEAR (each head's v_b), SIGMUL (the gate), attn_output, the post norm;
- HY_HC_POST; HY_HC_PRE;
- the MLP: layer 0 dense (SwiGLU of 13824); the others the float32 router, ROUTER_SIG (sigmoid, the
  bias for the choice, 16 weights normed, x 3.998), routed_down to the latent of 1536, the experts
  of the machinery on the latent (em.moe: the hot experts on the GPU, the cold ones on the CPU; the
  SwiGLU clamped at 10), routed_up, plus the shared expert (not clamped), the post norm;
- HY_HC_POST.

The head: HY_HC_PRE with the head's 4 mixes (no post) and output_norm.

The slots of a run: pos, nreal, lat.<i> (the cache of layer i: [max_len, 576] float16). The cos and sin
of the rope of each position (base 1e7 of the sparse layers, 1e4 of the window layers) are constants of
the programs (em.rope: the positions of the largest context).
"""
from __future__ import annotations

import os

import numpy as np

from reclank.formats.gguf import F8_E4M3, open_gguf
from reclank.models.hy4.model import ENGRAM_EPS, Config

DL, RD = 512, 64            # the latent and the rope key of a token
BIG = 3.0e38                # DS_SWIGLU with no clamp


# RECLANK_HY4_INDEXER=0: the sparse layers attend every key before them (exact below 2048 tokens)
INDEXER = os.environ.get("RECLANK_HY4_INDEXER", "1") != "0"


def indexed(cfg, i):
    """True for a sparse layer with the indexer (the attention over its chosen keys)."""
    return INDEXER and bool(cfg.idx_top_k) and not cfg.swa[i]


class Hy4Cache:
    """The state of a sequence on the GPU (its arrays go there: gpu35._DevCache): the latents and rope
    keys of each layer (kv[i] = (lat,), [max_len, 576] float16 bits; a sparse layer's indexer too), and
    the last tokens for Engram's n-grams (ple_ids). (No constants here: a fresh cache's arrays are zeroed
    on the GPU, not copied.)"""

    def __init__(self, cfg, max_len=4096):
        self.max_len, self.n = max_len, 0
        # the last ngram - 1 tokens before position n (Engram's n-grams): the name of Qwen3.8's n-gram
        # history, which the engine's contexts save and restore (qwen/engine.py _save, _restore)
        self.ple_ids = np.zeros(0, np.int64)
        self.qpos = None
        self.conv, self.ple_conv, self.idx_k, self.idx_blk = {}, {}, {}, {}
        # (lat,) a layer, (lat, ivg, pooled) a sparse layer with the indexer: the value and gate rows
        # of each token [max_len, 2 d] and the pooled keys [max_len / kpool + 1, d], float32
        self.kv = {}
        for i in range(cfg.L):
            lat = np.zeros((max_len, DL + RD), np.uint16)
            if indexed(cfg, i):
                self.kv[i] = (lat, np.zeros((max_len, 2 * cfg.idx_dim), np.float32),
                              np.zeros((max_len // cfg.kpool + 1, cfg.idx_dim), np.float32))
            else:
                self.kv[i] = (lat,)
        self.state = {}

    def set_rope(self, pos):
        """(No M-RoPE: the positions are those of the cache.)"""


class Hy4MTPCache:
    """The cache of the MTP block (layer L = cfg.L, a sparse layer with the indexer): kv[L] as a sparse
    layer's of Hy4Cache; n its rows (positions 0 .. n - 1)."""

    def __init__(self, cfg, max_len=4096):
        self.max_len, self.n = max_len, 0
        self.kv = {cfg.L: (np.zeros((max_len, DL + RD), np.uint16),
                           np.zeros((max_len, 2 * cfg.idx_dim), np.float32),
                           np.zeros((max_len // cfg.kpool + 1, cfg.idx_dim), np.float32))}


def rope_table(n, base, rd):
    """(cos, sin) of position p and pair i: [n, rd / 2, 2] float32, made in float64 (model.rope_norm)."""
    inv = base ** (-np.arange(rd // 2, dtype=np.float64) * 2.0 / rd)
    ang = np.arange(n, dtype=np.float64)[:, None] * inv[None]
    return np.ascontiguousarray(np.stack([np.cos(ang), np.sin(ang)], -1).astype(np.float32))


class _Mat:
    """A GGUF matrix (or a stack of experts) as the machinery takes it (qwen35.KMat): data (uint8 view
    of the file), type, rows, cols of one; nb the bytes of one expert."""

    def __init__(self, g, gname):
        blocks, dims, self.type = g.raw(gname)
        self.data = np.ascontiguousarray(blocks).view(np.uint8).reshape(-1)
        self.cols = int(dims[0])
        self.rows = int(dims[1]) if len(dims) > 1 else 1
        self.rot = False
        if len(dims) == 3:
            self.nb = self.data.nbytes // int(dims[2])

    def c(self):
        return (self.data, self.type)


# the names of the Qwen modules that gpu35 asks for (M), in the GGUF names
_MOD = {"switch_mlp.gate_proj": "ffn_gate_exps.weight", "switch_mlp.up_proj": "ffn_up_exps.weight",
        "switch_mlp.down_proj": "ffn_down_exps.weight"}


class Hy4Prog:
    """Hy4-flash as QwenGPU takes a model: g (the GGUF), cfg (model.Config with the fields of the
    machinery), K / M (matrices), F (float32 tensors), embed, the Engram rows of a run (engram_codes)."""

    moe_act = 512           # the CPU experts: the clamped SwiGLU (moe_part.c flag 512)
    rot_experts = False
    dense = "q8"

    def __init__(self, path, layers=None):
        """layers: the first layers only (a check: the head on their streams)."""
        self.path = path
        self.g = open_model(path)
        c = self.cfg = Config(self.g.meta, self.g.tensors)
        self.n_layers = layers or c.L
        # the fields of gpu35 / gpu38: the experts run on the latent (moe_hidden); the shared expert
        # is the program's (shared_inter 0: none in the machinery)
        c.family = "hy4"
        c.hidden_size = c.H
        c.moe_hidden = c.latent
        c.moe_inter = c.ff_exp
        c.num_experts, c.top_k = c.n_expert, c.k
        c.shared_inter = 0
        c.num_hidden_layers = c.n_layers = self.n_layers
        c.dense_layers = c.dense_lead
        c.hc_count = c.hc
        c.ple_layers = []
        c.num_heads, c.num_kv_heads, c.head_dim = max(c.heads), 1, c.hd_k
        c.rms_norm_eps = c.eps
        self._k, self._f = {}, {}
        # the MTP block (blk.L: its nextn tensors, all BF16 but the norms)
        self.has_mtp = c.n_mtp > 0 and "blk.%d.nextn.eh_proj.weight" % c.L in self.g.tensors
        self.table = None
        self.table_kept = False
        if c.e_layers:
            name = "per_layer_token_embd.weight"
            d, tt, _o = self.g.tensors[name]
            assert tt == F8_E4M3, "Engram table type %d" % tt
            self.e_row = int(d[0])
            if getattr(self.g, "kept", False) and self.g.index["tensors"][name]["place"] == "rows":
                # the weightkeeper's: its rows split between the nodes (engram_codes gathers them)
                self.table, self.table_kept = name, True
            else:
                self.table = np.asarray(self.g.raw(name)[0]).view(np.uint8).reshape(-1, int(d[0]))
                part = getattr(self.g, "_where", {}).get(name, self.g)
                part.advise_random(name)
            self.e_mult = np.asarray(c.e_mult, np.uint64).reshape(len(c.e_layers), c.ngram)
            self.e_primes = np.asarray(c.e_primes, np.uint64).reshape(len(c.e_layers), c.e_cols)
            self.e_offs = np.asarray(c.e_offsets, np.uint64).reshape(len(c.e_layers), c.e_cols)

    def K(self, gname):
        m = self._k.get(gname)
        if m is None and getattr(self.g, "kept", False) and \
                self.g.index["tensors"].get(gname, {}).get("place") == "experts":
            # a stack of experts in the weightkeeper (on each node, or split between them): data those
            # of the first node, kept all (gpu35.QwenGPU._kept_split), as qwen38.Qwen4CPU.K
            d = self.g.index["tensors"][gname]
            m = _Mat.__new__(_Mat)
            m.kept = self.g.experts(gname)
            m.data = m.kept[0][1].reshape(-1)
            m.type, m.cols, m.rows, m.rot = int(d["type"]), int(d["dims"][0]), int(d["dims"][1]), False
            m.nb = int(d["nb"])
            self._k[gname] = m
        if m is None:
            m = self._k[gname] = _Mat(self.g, gname)
        return m

    def M(self, name):
        if name in self._k:
            return self._k[name]
        if name == "lm_head":
            return self.K("output.weight")
        if name in self.g.tensors:
            return self.K(name)
        i, mod = name.split(".", 2)[1], name.split(".", 3)[3]
        return self.K("blk.%s.%s" % (i, _MOD[mod]))

    def idx_vg(self, i):
        """The name of the indexer's value and gate matrices of layer i stacked (256 x 128 Q8_0: one
        product gives the rows [value | gate] of HY_IDX_POOL), made once."""
        name = "blk.%d.indexer_vg" % i
        if name not in self._k:
            b = "blk.%d.indexer_compressor_" % i
            mv, mg = self.K(b + "value.weight"), self.K(b + "gate.weight")
            assert mv.type == mg.type and mv.cols == mg.cols, (mv.type, mg.type)
            m = _Mat.__new__(_Mat)
            m.data = np.concatenate([mv.data, mg.data])
            m.type, m.rows, m.cols, m.rot = mv.type, mv.rows + mg.rows, mv.cols, False
            self._k[name] = m
        return name

    def eh_split(self):
        """The names of the MTP block's eh_proj in two halves (3072 x 3072 each: the columns of the
        normed embedding, then of the normed h), made once: two products and an add, no concat."""
        L = self.cfg.L
        names = ("blk.%d.nextn.eh_e" % L, "blk.%d.nextn.eh_h" % L)
        if names[0] not in self._k:
            m = self.K("blk.%d.nextn.eh_proj.weight" % L)
            from reclank.formats.gguf import BF16
            assert m.type == BF16 and m.cols % 2 == 0, m.type
            w = m.data.view(np.uint16).reshape(m.rows, m.cols)
            half = m.cols // 2
            for k, nm in enumerate(names):
                h = _Mat.__new__(_Mat)
                h.data = np.ascontiguousarray(w[:, k * half:(k + 1) * half]).view(np.uint8).reshape(-1)
                h.type, h.rows, h.cols, h.rot = m.type, m.rows, half, False
                self._k[nm] = h
        return names

    def gname(self, name):
        return "output.weight" if name == "lm_head" else name

    def F(self, gname):
        a = self._f.get(gname)
        if a is None:
            blocks, _dims, t = self.g.raw(gname)
            assert t == 0, (gname, t)
            a = self._f[gname] = np.ascontiguousarray(blocks).view(np.float32).reshape(-1)
        return a

    def raw(self, gname):
        """The bytes of a tensor as stored (a contiguous copy: the GPU program's arrays)."""
        a = self._f.get(("raw", gname))
        if a is None:
            blocks, dims, t = self.g.raw(gname)
            from reclank.formats.gguf import BF16
            if t == BF16:
                # (the MTP block's k_b and v_b: Q8_GLINEAR takes Q8_0 rows)
                from reclank.backends.cpu import cops
                a = cops.kq_to_q8_0(np.asarray(blocks).view(np.uint16).reshape(-1), int(dims[0]))
            else:
                a = np.array(np.asarray(blocks).view(np.uint8).reshape(-1))
            self._f[("raw", gname)] = a
        return a

    def embed(self, ids):
        from reclank.backends.cpu import cops
        m = self.K("token_embd.weight")
        return cops.kq_rows(m.data, m.type, m.cols, np.asarray(ids, np.int64)).astype(np.float32)

    def engram_ids(self, hist, ids, pos):
        """The table rows of each Engram module for the tokens ids at pos .. (after the tokens hist, the
        last ones before pos): [modules, t, cols] (Hy4Model.engram_ids)."""
        c = self.cfg
        t = len(ids)
        seq = np.concatenate([np.asarray(hist, np.int64), np.asarray(ids, np.int64)])
        h0 = len(hist)
        cmap = c.e_map
        pad = np.uint64(int(cmap[c.e_pad]))
        g = np.empty((c.ngram, t), np.uint64)
        for s in range(c.ngram):
            q = np.arange(t) + h0 - s                       # the index in seq
            p = np.arange(t) + pos - s                      # the position
            tk = np.where(q >= 0, seq[np.maximum(q, 0)], -1)
            ok = (p >= 0) & (q >= 0) & (tk >= 0) & (tk < cmap.size)
            v = np.where(ok, cmap[np.clip(tk, 0, cmap.size - 1)], -1)
            g[s] = np.where(v >= 0, v.astype(np.uint64), pad)
        out = np.empty((len(c.e_layers), t, c.e_cols), np.int64)
        for e in range(len(c.e_layers)):
            rolling = g[0] * self.e_mult[e, 0]
            for o in range(1, c.ngram):
                rolling = rolling ^ (g[o] * self.e_mult[e, o])
                cols = slice((o - 1) * c.e_heads, o * c.e_heads)
                out[e, :, cols] = (rolling[:, None] % self.e_primes[e, None, cols] +
                                   self.e_offs[e, None, cols]).astype(np.int64)
        return out

    def engram_codes(self, hist, ids, pos):
        """The E4M3 rows of each module for the tokens ids: [modules, t, cols * 96] uint8."""
        rid = self.engram_ids(hist, ids, pos)
        if self.table_kept:
            from reclank.backends.cpu import cops
            rows = cops.kq_gather(self.g.row_addrs(self.table, rid.reshape(-1)), self.e_row)
            return rows.reshape(rid.shape[0], rid.shape[1], -1)
        return self.table[rid.reshape(-1)].reshape(rid.shape[0], rid.shape[1], -1)

    def rope(self, n):
        """The cos and sin tables of positions 0 .. n - 1 (rope_table) of the sparse and the window
        layers, made once for the largest n asked."""
        if getattr(self, "_rope", None) is None or self._rope[0].shape[0] < n:
            c = self.cfg
            self._rope = (rope_table(n, c.base, c.n_rot), rope_table(n, c.base_swa, c.n_rot))
        return self._rope

    def cache(self, max_len):
        return Hy4Cache(self.cfg, max_len)


def open_model(path):
    """The GGUF model at path: the weightkeeper's (keep.KeptGGUF: the experts on the nodes, the Engram
    table's rows; the rest in the file) when one holds it, else the file (open_gguf)."""
    from reclank.models.qwen import keep
    if keep.holds(path):
        g = keep.KeptGGUF(path)
        print("the experts and the Engram table from the weightkeeper (pid %s, the experts %s)" % (
            g.w.index.get("pid"), "on each node" if g.index.get("copies") == "both" else "split between the nodes"),
            flush=True)
        return g
    return open_gguf(path)


# The attention's branch (F_SIDE) in the programs of at most this many rows (a step, the MTP verify groups;
# gpu35 MT); its chunks of query rows in a larger group (a multiple of them).
ATTN_BRANCH_MAX = 16
ATTN_CHUNK = int(os.environ.get("RECLANK_HY4_ATTN_CHUNK", "1024"))


def compile_hy4_step(em, t, mtp=False, mtp_cache=False):
    """The program of t tokens (see the module text). em: the model and the machinery as the program
    sees them (gpu.Hy4Emit): cfg, F, raw, dense (the device copy of a matrix and its type), moe (the
    experts of a layer), layer_begin, pack_temps.

    mtp: the MTP block (llama.cpp graph_mtp) instead: the inputs names["e"] (t x hidden: the embedding
    of the token of each row) and names["h"] (the head's input of the model at the position before),
    the output names["xn"] (shared_head_norm: the head's input, and the h of a chained draft). Its
    layer L (cfg.L): eh_proj of the two normed inputs, the sparse attention (with the indexer: the
    slots lat.L, ivg.L, pooled.L of the MTP cache) and the latent MoE, each on a plain residual."""
    from reclank.ir import program as P
    cfg = em.cfg
    g = em.g
    prog = P.Program()
    hid, hc, eps = cfg.H, cfg.hc, float(cfg.eps)
    HD = hc * hid
    k, E, lat_d = cfg.k, cfg.n_expert, cfg.latent
    H = np.zeros((t, HD), np.float32) if not mtp else None
    xn = np.zeros((t, hid), np.float32)
    prog.names.update(xn=xn)
    if not mtp:
        prog.names.update(H=H)
    egs = {}
    for e, i in enumerate(cfg.e_layers):
        if mtp or i >= em.n_layers or em.model.table is None:
            continue
        egs[i] = prog.names["eg.%d" % e] = np.zeros((t, cfg.e_cols * cfg.e_dim), np.uint8)
    pos, nreal = prog.slot("pos"), prog.slot("nreal")
    cs = em.rope()
    scores, maxn = prog.slot("scores"), em.maxn         # (the indexer's scores: a scratch of t x maxn)
    pack = getattr(em, "pack_temps", False)
    # no shared expert in the machinery (the program runs Hy4's): no logit of one, as LFM2 (a logit made
    # GP_MOE_COMBINE add a row of de that no record wrote: the steps' rows form)
    slog = None

    # RECLANK_HY4_DEBUG=1 (a check: scripts/check_hy4_gpu.py --layers): the temporaries of layer 0 kept
    # (not packed) under names dbg.<what>, which a check downloads
    debug = os.environ.get("RECLANK_HY4_DEBUG") == "1"

    def tmp(*sh, dtype=np.float32):
        a = P.lazy_zeros(sh, dtype)
        if pack and not debug:
            prog.temps.append(a)
        return a

    def dbg(name, a):
        if debug and "dbg." + name not in prog.names:
            prog.names["dbg." + name] = a
        return a

    def lin(gname, x, out, rows=t):
        m = em.M(gname)
        w, ty = em.dense(gname)
        prog.emit(P.KQ_LINEAR, None, None, None, x, w, ty, m.rows, m.cols, rows, out)

    def hc_pre(i, kind, x, post):
        b = "blk.%d.hc_%s_" % (i, kind)
        norm = "blk.%d.%s_norm.weight" % (i, kind)
        prog.emit(P.HY_HC_PRE, H, em.F(b + "fn.weight"), em.F(b + "scale.weight"), em.F(b + "base.weight"),
                  em.F(norm), x, post, t, hid, hc, 2 * hc, eps, float(cfg.hc_eps), float(cfg.hc_mag))

    def engram(i):
        b = "blk.%d." % i
        n = t * cfg.e_cols
        rows, kv = tmp(n, cfg.e_dim), tmp(t, (hc + 1) * hid)
        prog.emit(P.HY_ENGRAM_ROWS, egs[i], em.F(b + "engram_lookup_norm.weight"), rows, n, cfg.e_dim,
                  cfg.e_cols, ENGRAM_EPS)
        lin(b + "engram_kv.weight", rows, kv)
        prog.emit(P.HY_ENGRAM, kv, em.F(b + "engram_kv_b.weight"), em.F(b + "engram_gate.weight"),
                  em.F(b + "engram_pre_gamma.weight"), em.F(b + "engram_hc_scale.weight"), H, t, hid, hc,
                  ENGRAM_EPS)

    kp, d, ih = cfg.kpool, cfg.idx_dim, cfg.idx_heads
    kpn = cfg.idx_pools
    maxk = kpn * kp + kp
    posm1 = prog.temp()
    prog.emit(P.S_ADD, posm1, pos, -1)

    def indexer(i, x, qr):
        """The keys of each query of sparse layer i (Hy4Model.index_keep): the value and gate rows
        and the pools of the run (HY_IDX_POOL), the scores of the pools each query sees, the best kpn
        of them (DS_TOPK: the pools before the query's own group, from pos - 1), their positions and
        the tail (HY_EXPAND). Below kpn + 1 groups: every key, ascending (as lo .. p)."""
        b = "blk.%d." % i
        ik, ikn, vg = tmp(t, d), tmp(t, d), tmp(t, 2 * d)
        lin(b + "indexer.attn_k.weight", x, ik)
        prog.emit(P.RMS_NORM, ik, em.F(b + "indexer.k_norm.weight"), ikn, t, d, eps)
        lin(em.idx_vg(i), ikn, vg)
        ivg, pooled = prog.slot("ivg.%d" % i), prog.slot("pooled.%d" % i)
        prog.emit(P.HY_IDX_POOL, vg, ivg, pooled, em.F(b + "indexer_compressor_ape.weight"),
                  em.F(b + "indexer_compressor_norm.weight"), cs[0], pos, t, d, kp, RD, eps)
        iq, wts = tmp(t, ih * d), tmp(t, ih)
        lin(b + "indexer.attn_q_b.weight", qr, iq)
        lin(b + "indexer.proj.weight", x, wts)
        prog.emit(P.HY_IDX_SCORE, iq, wts, pooled, cs[0], pos, t, ih, d, kp, float((d * ih) ** -0.5),
                  scores, maxn, RD)
        psel, pcnt = tmp(t, kpn, dtype=np.int32), tmp(t, dtype=np.int32)
        prog.emit(P.DS_TOPK, scores, posm1, kp, 1, kpn, psel, pcnt, None, maxn, t)
        sel, cnt = tmp(t, maxk, dtype=np.int32), tmp(t, dtype=np.int32)
        prog.emit(P.HY_EXPAND, psel, pcnt, sel, cnt, pos, t, kp, kpn, maxk)
        return sel, cnt

    def attention(i, x, y):
        b = "blk.%d." % i
        nh, swa = cfg.heads[i], cfg.swa[i]
        qr_d = cfg.q_rank
        qa, qr, q = tmp(t, qr_d), tmp(t, qr_d), tmp(t, nh * cfg.hd_k)
        att, gate, o = tmp(t, nh * cfg.hd_v), tmp(t, nh * cfg.hd_v), tmp(t, hid)
        # attn_gate (x only) beside the chain of the attention's small kernels in a step or a small group
        # (not a prompt's: no gain there, and gate would live across the chain): the chain on the branch
        # of the GPU's graph (F_SIDE, the higher priority), attn_gate on the stream, joined at SIGMUL
        # (F_JOIN); the CPU runs them in order. q_a first (the branch forks there, before attn_gate is
        # launched), then attn_gate: in the program's order gate lives across the whole chain, so
        # alloc.pack gives it no temporary of the chain (emitted after the chain, it took one the chain
        # still used beside it). Not the MTP block (its BF16 products use scratches the branch has not).
        branch = t <= ATTN_BRANCH_MAX and i != cfg.L
        side0 = len(prog.recs)
        lin(b + "attn_q_a.weight", x, qa)
        gate_rec = None
        if branch:
            lin(b + "attn_gate.weight", x, gate)
            gate_rec = prog.recs[-1][1]
        prog.emit(P.RMS_NORM, qa, em.F(b + "attn_q_a_norm.weight"), qr, t, qr_d, eps)
        lin(b + "attn_q_b.weight", qr, q)
        dbg("q.%d" % i, q)
        dbg("kv.%d" % i, kv := tmp(t, DL + RD))
        lin(b + "attn_kv_a_mqa.weight", x, kv)
        lat, csl = prog.slot("lat.%d" % i), cs[1 if swa else 0]
        prog.emit(P.HY_KV, kv, em.F(b + "attn_kv_a_norm.weight"), lat, csl, pos, t, eps, DL, RD)
        sel = cnt = None
        if indexed(cfg, i):
            sel, cnt = indexer(i, x, qr)
        # k_b, the attention and v_b in chunks of ATTN_CHUNK query rows for a large group (every row's key
        # is in the cache already, HY_KV): qabs and ol hold a chunk (a mixed group of 4096 rows of 64
        # heads: 537 MB each, the peak of its arena). Each row's values are those of the whole group.
        ch = ATTN_CHUNK if t > ATTN_CHUNK and t % ATTN_CHUNK == 0 else t
        qabs, ol = tmp(ch, nh * DL), tmp(ch, nh * DL)
        part = tmp(t, nh, 16, DL + 2) if t <= 8 else None
        for c0 in range(0, t, ch):
            n = min(ch, t - c0)
            qc = q[c0:c0 + n] if ch < t else q
            pc = pos
            if c0:
                pc = prog.temp()
                prog.emit(P.S_ADD, pc, pos, c0)
            prog.emit(P.Q8_GLINEAR, qc, em.raw(b + "attn_k_b.weight"), qabs[:n], nh * DL, cfg.nope, n, nh,
                      nh * cfg.hd_k, cfg.hd_k)
            prog.emit(P.HY_ATTN, qabs[:n], qc, lat, csl, em.F(b + "attn_sinks.weight"), ol[:n], pc, n, nh,
                      cfg.window if swa else 0, float(cfg.hd_k ** -0.5), part, cfg.nope,
                      sel[c0:c0 + n] if sel is not None and ch < t else sel,
                      cnt[c0:c0 + n] if cnt is not None and ch < t else cnt, maxk)
            prog.emit(P.Q8_GLINEAR, ol[:n], em.raw(b + "attn_v_b.weight"), att[c0:c0 + n] if ch < t else att,
                      nh * cfg.hd_v, DL, n, nh, nh * DL, DL)
        if branch:
            for _op, ops in prog.recs[side0:]:
                if ops is not gate_rec:
                    prog.rflags[id(ops)] = prog.rflags.get(id(ops), 0) | P.F_SIDE
        else:
            lin(b + "attn_gate.weight", x, gate)
        dbg("ol.%d" % i, ol)
        dbg("att.%d" % i, att)
        if branch:
            prog.mark(P.F_JOIN)
        prog.emit(P.SIGMUL, att, gate, att, t * nh * cfg.hd_v)
        lin(b + "attn_output.weight", att, o)
        prog.emit(P.RMS_NORM, o, em.F(b + "post_attention_norm.weight"), y, t, hid, eps)
        dbg("o.%d" % i, o)
        dbg("y.%d" % i, y)

    def ffn(i, x, y):
        b = "blk.%d." % i
        f = tmp(t, hid)
        if i < cfg.dense_lead:
            n = cfg.ff
            gg, uu, a = tmp(t, n), tmp(t, n), tmp(t, n)
            lin(b + "ffn_gate.weight", x, gg)
            lin(b + "ffn_up.weight", x, uu)
            prog.emit(P.DS_SWIGLU, gg, uu, a, t * n, BIG)
            lin(b + "ffn_down.weight", a, f)
        else:
            logits, val, idx = tmp(t, E), tmp(t, k), tmp(t, k, dtype=np.int32)
            lin(b + "ffn_gate_inp.weight", x, logits)
            prog.emit(P.ROUTER_SIG, logits, t, E, k, val, idx, em.F(b + "exp_probs_b.bias"),
                      float(cfg.exp_scale), 1e-20)
            dbg("r.%d" % i, logits)
            dbg("idx.%d" % i, idx)
            xl, yl, ru = tmp(t, lat_d), tmp(t, lat_d), tmp(t, hid)
            lin(b + "ffn_routed_down.weight", x, xl)
            n = int(g.tensors[b + "ffn_gate_shexp.weight"][0][1])
            sg, su, sa, sd = tmp(t, n), tmp(t, n), tmp(t, n), tmp(t, hid)

            def shared():
                # (the moe's side: on the GPU while the CPU runs the cold experts)
                lin(b + "ffn_gate_shexp.weight", x, sg)
                lin(b + "ffn_up_shexp.weight", x, su)
                prog.emit(P.DS_SWIGLU, sg, su, sa, t * n, BIG)
                lin(b + "ffn_down_shexp.weight", sa, sd)
            em.moe(prog, i, xl, idx, val, slog, yl, side=shared)
            lin(b + "ffn_routed_up.weight", yl, ru)
            prog.emit(P.ADD, ru, sd, f, t * hid)
        prog.emit(P.RMS_NORM, f, em.F(b + "post_ffw_norm.weight"), y, t, hid, eps)
        dbg("f.%d" % i, f)

    if mtp:
        L = cfg.L
        b = "blk.%d." % L
        e_in, h_in = np.zeros((t, hid), np.float32), np.zeros((t, hid), np.float32)
        prog.names.update(e=e_in, h=h_in)
        em.layer_begin(prog, L)
        en, hn, ee, eh, x0 = tmp(t, hid), tmp(t, hid), tmp(t, hid), tmp(t, hid), tmp(t, hid)
        prog.emit(P.RMS_NORM, e_in, em.F(b + "nextn.enorm.weight"), en, t, hid, eps)
        prog.emit(P.RMS_NORM, h_in, em.F(b + "nextn.hnorm.weight"), hn, t, hid, eps)
        ne, nh_ = em.eh_split()
        lin(ne, en, ee)
        lin(nh_, hn, eh)
        prog.emit(P.ADD, ee, eh, x0, t * hid)
        x, y, x1 = tmp(t, hid), tmp(t, hid), tmp(t, hid)
        prog.emit(P.RMS_NORM, x0, em.F(b + "attn_norm.weight"), x, t, hid, eps)
        attention(L, x, y)
        if mtp_cache:
            # (mtp_cache: the rows' keys into the MTP block's cache only; Hy4GPU.mtp_rows for the rows
            # of a prompt before the last, whose outputs no draft reads)
            prog.tokens = t
            return prog.finish()
        prog.emit(P.ADD, x0, y, x1, t * hid)
        x2, y2, x3 = tmp(t, hid), tmp(t, hid), tmp(t, hid)
        prog.emit(P.RMS_NORM, x1, em.F(b + "ffn_norm.weight"), x2, t, hid, eps)
        ffn(L, x2, y2)
        prog.emit(P.ADD, x1, y2, x3, t * hid)
        prog.emit(P.RMS_NORM, x3, em.F(b + "nextn.shared_head_norm.weight"), xn, t, hid, eps)
        prog.tokens = t
        return prog.finish()

    for i in range(em.n_layers):
        em.layer_begin(prog, i)
        if i in egs:
            engram(i)
        x, y, post = tmp(t, hid), tmp(t, hid), tmp(t, hc)
        hc_pre(i, "attn", x, post)
        dbg("x.%d" % i, x)
        attention(i, x, y)
        prog.emit(P.HY_HC_POST, y, H, post, t, hid, hc)
        x2, y2, post2 = tmp(t, hid), tmp(t, hid), tmp(t, hc)
        hc_pre(i, "ffn", x2, post2)
        ffn(i, x2, y2)
        prog.emit(P.HY_HC_POST, y2, H, post2, t, hid, hc)
    prog.emit(P.HY_HC_PRE, H, em.F("output_hc_fn.weight"), em.F("output_hc_scale.weight"),
              em.F("output_hc_base.weight"), em.F("output_norm.weight"), xn, None, t, hid, hc, hc, eps,
              float(cfg.hc_eps), float(cfg.hc_mag))
    prog.tokens = t
    return prog.finish()


def default_path():
    return os.path.expanduser("~/models/Hy4-flash-GGUF/Hy4-flash-Q4_K_M-00001-of-00002.gguf")

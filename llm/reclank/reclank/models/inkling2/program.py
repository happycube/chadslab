"""The program of a step of Inkling 2 Mini on the GPU (phase 3 of docs/INKLING2_PLAN.md): the records of
the 48 visits of the reference (reclank/models/inkling2/model.py, Inkling2Model) for the GPU runner, and
the model as the GPU machinery of Qwen (reclank/models/qwen/gpu35.py, QwenGPU) takes it (resident: every
expert on the GPU).

compile_inkling2_step(em, t) has the input names["x"] (t x hidden: the normed embeddings, Inkling2Prog.
embed) and the output names["xn"] (the head's input). A visit of layer i (slot s: layers 0-23, then the
loop's passes 2 and 3 of layers 6-17 at 24-35 and 36-47):

- at a block's first layer (i % 6 == 0) its input to the block states (COPY to B[nb]);
- the attention's input: INK_ATTN_RES over the block states and the partial (layer 0: the partial; the
  full layers 3 queries, q k v); in passes 2 and 3 the message gates (INK_RMSCAT, the down, forget and
  gain products, INK_GATE_MIX);
- the norms (the sliding layers' attn_norm, the full layers' q, k, v norms); the products q, gate, rel,
  sink of the query input, k and v (and the full layers' conv taps) of theirs;
- INK_QR; INK_CONV of k and v into the visit's cache (K.s, V.s; states ck.s, cv.s); INK_ATTN; SIGMUL
  (the gate); the output product; INK_CONV (cpa.s); the partial (a block's first layer: the output;
  else plus the input);
- the MoE's input: INK_ATTN_RES with its query (the MLP message gate in passes 2, 3), the norm, the
  float32 router, ROUTER_SIG (sigmoid, the bias for the choice, the 8 weights normed, x 8), the
  machinery's experts (act bit 16), INK_CONV (cpm.s), plus the partial.

The messages of passes 2 and 3: before a pass, the last pass's block state of layers 6-11 (B[2], copied
to Mb) and its output; each loop layer's 4 by INK_ATTN_RES with its queries (a small group: all 48 of a pass
in one record at its start, Mb copied with B[2] at layer 12). The records are in the orders the runner
fuses (runner.cu bf12_batch, ink_resn, ink_mixn, ink_chain): a visit's products together, the q, k and v
message gates interleaved. The head: INK_ATTN_RES with the output query over the 4 block states,
output_norm.

The slots of a run: pos, nreal, and per visit s: K.s, V.s (float16: the full visits [max_len, 1024], a row a
position; the sliding visits a ring of RING rows, position p at row p % RING), ck.s, cv.s ([3, 1024]),
cpa.s, cpm.s ([3, 2304]).
"""
from __future__ import annotations

import math
import os

import numpy as np

from reclank.formats.inkling2_st import Inkling2Source

ATTN_SCALE = 1.0 / math.sqrt(128)
# the rows of a group at most (the large groups of a prompt: gpu35 FETCH_SIZES), and the ring of a sliding
# visit's keys and values: its window and a group (a group's queries see the window before each)
GROUP_MAX = 1024
RING = 1024 + GROUP_MAX
# the drafter's local layers' rings (the window of 1024 from a block's start, and the block or a group), and
# the ring of f_rnn rows (the last position's is the one a draft reads)
DRING = 1024 + GROUP_MAX
FRING = 2 * GROUP_MAX


class Config:
    """The fields of the machinery (gpu35, gpu38) and of the program."""

    def __init__(self, src, passes=None):
        """passes: the passes of the loop's layers (core_start .. core_end - 1; None: the checkpoint's
        num_passes, 3). The same weights in each pass (HF's loop_num_passes)."""
        hf = src.hf
        self.family = "inkling2"
        self.H = self.hidden_size = self.moe_hidden = hf["hidden_size"]
        self.L = self.num_hidden_layers = self.n_layers = hf["num_hidden_layers"]
        self.num_experts, self.top_k = hf["n_routed_experts"], hf["num_experts_per_tok"]
        self.moe_inter = hf["intermediate_size"]
        self.shared_inter = 0
        self.dense_layers = 0
        self.hc_count = 1
        self.ple_layers = []
        self.num_heads, self.num_kv_heads, self.head_dim = (hf["num_attention_heads"], hf["num_key_value_heads"],
                                                           hf["head_dim"])
        self.rms_norm_eps = self.eps = hf["rms_norm_eps"]
        self.vocab = hf["unpadded_vocab_size"]
        self.d_rel, self.rel_extent, self.window = hf["d_rel"], hf["rel_extent"], hf["sliding_window_size"]
        self.qk_clip, self.rel_clip = hf["qk_l2_clip_threshold"], hf["rel_l2_clip_threshold"]
        self.log_alpha, self.log_floor = hf["log_scaling_alpha"], float(hf["log_scaling_n_floor"])
        self.route_scale = hf["route_scale"]
        self.logit_cap = hf["final_logit_softcapping"]
        self.block = hf["n_layers_per_attn_res_block"]
        lc = hf["loop_config"]
        self.loop0, self.loop1 = lc["core_start"], lc["core_end"]
        self.passes0 = lc["num_passes"]
        self.passes = int(passes) if passes else self.passes0
        if self.passes < 1:
            raise ValueError("Inkling 2 Mini: %d passes of the loop (1 at least)" % self.passes)
        self.full = [(i + 1) % 6 == 0 for i in range(self.L)]
        self.n_loop = self.loop1 - self.loop0
        self.n_visits = self.L + (self.passes - 1) * self.n_loop
        self.dspark = None      # the drafter's fields (Inkling2Prog drafter=True: DSparkCfg)


class DSparkCfg:
    """The drafter's fields (mtp_config): layers, heads, the local layers (windowed), the taps (visits)."""

    def __init__(self, mc):
        self.L, self.H = mc["num_hidden_layers"], mc["hidden_size"]
        self.nh, self.nkv, self.hd = mc["num_attention_heads"], mc["num_key_value_heads"], mc["head_dim"]
        self.eps, self.theta = mc["rms_norm_eps"], float(mc["rope_theta"])
        self.local = set(mc["local_layer_ids"])
        self.window, self.block, self.rank = mc["sliding_window_size"], mc["block_size"], mc["markov_rank"]
        self.inter = mc["intermediate_size"]
        # the visits whose input streams are taps (and the last, 48: the final normed state)
        self.taps = list(mc["target_layer_ids"])


def visits(cfg):
    """(layer, slot, pass) of each visit in order."""
    out = [(i, i, 0) for i in range(cfg.loop0)]
    out += [(i, i, 0) for i in range(cfg.loop0, cfg.loop1)]
    for ps in range(1, cfg.passes):
        out += [(i, cfg.L + (ps - 1) * cfg.n_loop + j, ps) for j, i in enumerate(range(cfg.loop0, cfg.loop1))]
    out += [(i, i, 0) for i in range(cfg.loop1, cfg.L)]
    return out


class Inkling2Cache:
    """The state of a sequence on the GPU (its arrays go there: gpu35._DevCache): per visit the keys and
    values of every position ([max_len, 1024] float32) and the 4 conv states (the last 3 inputs)."""

    def __init__(self, cfg, max_len=4096):
        self.max_len, self.n = max_len, 0
        kv = cfg.num_kv_heads * cfg.head_dim
        # the full visits: a row a position, [max_len, 1024] float16 bits (position-major: the rows past those in
        # use are lent, gpu35._DevCache); the sliding visits a ring of RING rows, [1, RING, 1024] (not position-
        # major: never lent)
        self.kv = {}
        for _i, s, _ps in visits(cfg):
            if cfg.full[_i]:
                self.kv[s] = (np.zeros((max_len, kv), np.uint16), np.zeros((max_len, kv), np.uint16))
            else:
                self.kv[s] = (np.zeros((1, RING, kv), np.uint16), np.zeros((1, RING, kv), np.uint16))
        self.conv = {}
        for s in range(cfg.n_visits):
            self.conv[("ck", s)] = np.zeros((3, kv), np.float32)
            self.conv[("cv", s)] = np.zeros((3, kv), np.float32)
            self.conv[("cpa", s)] = np.zeros((3, cfg.H), np.float32)
            self.conv[("cpm", s)] = np.zeros((3, cfg.H), np.float32)
        ds = cfg.dspark
        if ds is not None:
            # the drafter's context: the full layers a row a position, the local layers a ring; the f_rnn rows
            dkv = ds.nkv * ds.hd
            for i in range(ds.L):
                if i in ds.local:
                    self.kv[("d", i)] = (np.zeros((1, DRING, dkv), np.uint16), np.zeros((1, DRING, dkv), np.uint16))
                else:
                    self.kv[("d", i)] = (np.zeros((max_len, dkv), np.uint16), np.zeros((max_len, dkv), np.uint16))
            self.conv[("fr", 0)] = np.zeros((1, FRING, cfg.H), np.float32)
        self.state = {}
        # (the machinery's other families' arrays: none)
        self.ple_conv, self.idx_k, self.idx_blk = {}, {}, {}
        self.ple_ids = np.zeros(0, np.int64)
        self.qpos = None

    def set_rope(self, pos):
        """(No rope.)"""


class _Mat:
    """A GGUF matrix (or a stack of experts) as the machinery takes it (qwen35.KMat)."""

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


_MOD = {"switch_mlp.gate_proj": "ffn_gate_exps.weight", "switch_mlp.up_proj": "ffn_up_exps.weight",
        "switch_mlp.down_proj": "ffn_down_exps.weight"}


class Inkling2Prog:
    """Inkling 2 Mini as QwenGPU takes a model: g (Inkling2Source), cfg, K / M (matrices), F (float32
    tensors), embed (the normed embeddings)."""

    moe_act = 32768     # Inkling2LoopSoftcappedSwiGLU for CPU cold experts (kernels/kq/moe.c)
    rot_experts = False
    dense = "bf12"

    def __init__(self, path, drafter=False, passes=None):
        """drafter: the drafter's tensors and fields too (cfg.dspark; the programs then write its context).
        passes: the passes of the loop (Config; None: the checkpoint's)."""
        import json
        self.path = os.path.expanduser(path)
        self.g = Inkling2Source(self.path, drafter=drafter)
        self.cfg = Config(self.g, passes)
        if drafter and self.cfg.passes != self.cfg.passes0:
            # (its taps are visits of the checkpoint's passes: 5, 23, 41 and the last, 48)
            raise ValueError("Inkling 2 Mini: the drafter needs the checkpoint's %d passes of the loop, not %d" % (
                self.cfg.passes0, self.cfg.passes))
        if drafter:
            self.cfg.dspark = DSparkCfg(json.load(open(os.path.join(self.path, "config.json")))["mtp_config"])
        self.n_layers = self.cfg.L
        self.has_mtp = False
        self._k, self._f = {}, {}
        self._embed_norm = None

    def K(self, gname):
        m = self._k.get(gname)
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

    def gname(self, name):
        return "output.weight" if name == "lm_head" else name

    def F(self, gname):
        a = self._f.get(gname)
        if a is None:
            blocks, _dims, t = self.g.raw(gname)
            assert t == 0, (gname, t)
            a = self._f[gname] = np.ascontiguousarray(blocks).view(np.float32).reshape(-1)
        return a

    def embed(self, ids):
        """The embeddings of ids after embed_norm (float32)."""
        from reclank.backends.cpu import cops
        m = self.K("token_embd.weight")
        x = cops.kq_rows(m.data, m.type, m.cols, np.asarray(ids, np.int64)).astype(np.float32)
        if self._embed_norm is None:
            self._embed_norm = self.F("token_embd_norm.weight")
        eps = self.cfg.eps
        return (x / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + eps)) * self._embed_norm

    def rope(self, n):
        return None

    def cache(self, max_len):
        return Inkling2Cache(self.cfg, max_len)


def compile_inkling2_step(em, t, verify=False):
    """The program of t tokens (see the module text). em: the model and the machinery as the program sees
    them (gpu.Inkling2Emit): cfg, F, dense (the device copy of a matrix and its type), moe (the experts of
    a layer), layer_begin, pack_temps."""
    from reclank.ir import program as P
    cfg = em.cfg
    prog = P.Program()
    H, eps = cfg.H, float(cfg.eps)
    nh, nkv, hd, dr = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim, cfg.d_rel
    kvd = nkv * hd
    x = np.zeros((t, H), np.float32)
    xn = np.zeros((t, H), np.float32)
    prog.names.update(x=x, xn=xn)
    pos, nreal = prog.slot("pos"), prog.slot("nreal")
    pack = getattr(em, "pack_temps", False)
    # the block states (the embedding, then the blocks 0-5, 6-11, 12-17) and the last pass's block of
    # 6-11 for the messages: not packed (they live across the passes)
    B = np.zeros((4, t, H), np.float32)
    Mb = np.zeros((1, t, H), np.float32)

    # RECLANK_INK_DEBUG=s (a check): the temporaries of visit s kept (not packed) under names dbg.<what>,
    # which a check downloads
    dslot = int(os.environ.get("RECLANK_INK_DEBUG", "-1"))
    cur = [None]

    def tmp(*sh, dtype=np.float32, keep=False):
        a = P.lazy_zeros(sh, dtype)
        if pack and cur[0] != dslot and not keep:
            prog.temps.append(a)
        return a

    # a verify group: the convs leave their states (INK_CONV operand 17), their inputs kept (not packed) for the
    # commit (prog.commits: (input, the state's slot name, C)), which takes the first n rows
    commits = []

    def dbg(name, a):
        if cur[0] == dslot:
            prog.names["dbg." + name] = a
        return a

    def lin(gname, xin, out):
        m = em.M(gname)
        w, ty = em.dense(gname)
        prog.emit(P.KQ_LINEAR, None, None, None, xin, w, ty, m.rows, m.cols, t, out)

    def attn_res(query, nq, nb, partial, blocks=B):
        out = tmp(nq, t, H)
        prog.emit(P.INK_ATTN_RES, query, blocks, nb, partial, out, nq, t, H, t * H, t * H, 1e-6)
        return out

    def gates(cs, hs, ms):
        """The message gates cs on the inputs hs with the messages ms, each step of them together (the runner's
        one launch of their rows, k_ink_chain, and of their forget and gain products, bf12_batch)."""
        n = len(cs)
        cat = [tmp(t, 2 * H) for _ in cs]
        g = [tmp(t, 64) for _ in cs]
        f, gn, out = [tmp(t, H) for _ in cs], [tmp(t, H) for _ in cs], [tmp(t, H) for _ in cs]
        for k in range(n):
            prog.emit(P.INK_RMSCAT, hs[k], ms[k], cat[k], t, H, eps)
        for k in range(n):
            lin(cs[k] + "_down.weight", cat[k], g[k])
        for k in range(n):
            lin(cs[k] + "_forget.weight", g[k], f[k])
            lin(cs[k] + "_gain.weight", g[k], gn[k])
        for k in range(n):
            prog.emit(P.INK_GATE_MIX, hs[k], ms[k], f[k], gn[k], out[k], t * H)
        return out

    def gate(c, h, m):
        return gates([c], [h], [m])[0]

    def norm(xin, w):
        out = tmp(t, H)
        prog.emit(P.RMS_NORM, xin, em.F(w), out, t, H, eps)
        return out

    assert t <= GROUP_MAX, "a group of %d rows: the sliding visits' ring holds %d" % (t, GROUP_MAX)

    def conv(xin, w, state, out, C, dyn=None, mode=0, nrm=0, heads=1, hdim=None, cache=0, ring=0):
        """(state: the name of the state's slot)"""
        prog.emit(P.INK_CONV, xin, dyn, w, prog.slot(state), out, pos, t, C, heads, hdim or C, mode, nrm,
                  float(cfg.qk_clip), eps, cache, nreal, ring, int(verify))
        if verify:
            commits.append((xin, state, C))

    def visit(i, s, h, nb, msgs, mb_copy=False):
        b = "blk.%d." % i
        cur[0] = s
        full, boundary = cfg.full[i], i % cfg.block == 0
        if boundary:
            prog.emit(P.COPY, h, B[nb], h.nbytes)
        if mb_copy:
            # (the block of layers 6-11 of this pass for the next one's messages, with its copy to B)
            prog.emit(P.COPY, h, Mb[0], h.nbytes)
        if i == 0:
            qa = ka = va = h
        elif full:
            ar = attn_res(em.F(b + "attn_res_q.weight"), 3, nb, h)
            qa, ka, va = ar[0], ar[1], ar[2]
        else:
            qa = ka = va = attn_res(em.F(b + "attn_res_q.weight"), 1, nb, h)[0]
        if msgs is not None:
            qa, ka, va = gates([b + "msg_q", b + "msg_k", b + "msg_v"], [qa, ka, va], msgs[:3])
        if full:
            q_in = norm(qa, b + "attn_q_in_norm.weight")
            k_in = norm(ka, b + "attn_k_in_norm.weight")
            v_in = norm(va, b + "attn_v_in_norm.weight")
        elif msgs is not None:
            q_in, k_in, v_in = (norm(a, b + "attn_norm.weight") for a in (qa, ka, va))
        else:
            q_in = k_in = v_in = norm(qa, b + "attn_norm.weight")
        if full and i > 0 and msgs is None:
            dbg("ar", ar)
        dbg("q_in", q_in)
        dbg("k_in", k_in)
        q, rr, sink, gt = tmp(t, nh * hd), tmp(t, nh * dr), tmp(t, nh), tmp(t, nh * hd)
        lin(b + "attn_q.weight", q_in, q)
        lin(b + "attn_rel.weight", q_in, rr)
        lin(b + "attn_sink.weight", q_in, sink)
        lin(b + "attn_gate.weight", q_in, gt)
        kl, vl = tmp(t, kvd, keep=verify), tmp(t, kvd, keep=verify)
        lin(b + "attn_k.weight", k_in, kl)
        lin(b + "attn_v.weight", v_in, vl)
        dbg("kl", kl)
        if full:
            # (the products of the visit consecutive: the runner's one launch of them, bf12_batch)
            kd, vd = tmp(t, nkv * 4), tmp(t, nkv * 4)
            lin(b + "attn_k_conv_proj.weight", k_in, kd)
            lin(b + "attn_v_conv_proj.weight", v_in, vd)
            dbg("kd", kd)
        prog.emit(P.INK_QR, q, rr, em.F(b + "attn_q_scale.weight"), em.F(b + "attn_rel_scale.weight"), pos, t, nh,
                  hd, dr, float(cfg.qk_clip), float(cfg.rel_clip), int(full), float(cfg.log_alpha), cfg.log_floor)
        K, V = prog.slot("K.%d" % s), prog.slot("V.%d" % s)
        if full:
            conv(kl, em.F(b + "attn_k_conv_static.weight"), "ck.%d" % s, K, kvd, dyn=kd, mode=1, nrm=1,
                 heads=nkv, hdim=hd, cache=1)
            conv(vl, em.F(b + "attn_v_conv_static.weight"), "cv.%d" % s, V, kvd, dyn=vd, mode=1, nrm=2,
                 heads=nkv, hdim=hd, cache=1)
        else:
            conv(kl, em.F(b + "attn_k_conv.weight"), "ck.%d" % s, K, kvd, nrm=1, heads=nkv, hdim=hd,
                 cache=1, ring=RING)
            conv(vl, em.F(b + "attn_v_conv.weight"), "cv.%d" % s, V, kvd, nrm=2, heads=nkv, hdim=hd,
                 cache=1, ring=RING)
        att = tmp(t, nh * hd)
        prog.emit(P.INK_ATTN, q, rr, K, V, em.F(b + "attn_rel_proj.weight"), sink, pos, att, t, nh, nkv, hd, dr,
                  cfg.rel_extent, 0 if full else cfg.window, ATTN_SCALE, 0 if full else RING)
        dbg("attg", att)        # (downloaded after the run: the gated attention, SIGMUL in place)
        prog.emit(P.SIGMUL, att, gt, att, t * nh * hd)
        o, pa = tmp(t, H, keep=verify), tmp(t, H)
        lin(b + "attn_output.weight", att, o)
        conv(o, em.F(b + "attn_post_conv.weight"), "cpa.%d" % s, pa, H)
        dbg("o", o)
        dbg("pa", pa)
        if boundary:
            partial, nb = pa, nb + 1
        else:
            partial = tmp(t, H)
            prog.emit(P.ADD, h, pa, partial, t * H)
        m = attn_res(em.F(b + "ffn_res_q.weight"), 1, nb, partial)[0]
        if msgs is not None:
            m = gate(b + "msg_ffn", m, msgs[3])
        xm = norm(m, b + "ffn_norm.weight")
        dbg("xm", xm)
        logits, val, idx = tmp(t, cfg.num_experts), tmp(t, cfg.top_k), tmp(t, cfg.top_k, dtype=np.int32)
        lin(b + "ffn_gate_inp.weight", xm, logits)
        prog.emit(P.ROUTER_SIG, logits, t, cfg.num_experts, cfg.top_k, val, idx, em.F(b + "exp_probs_b.bias"),
                  float(cfg.route_scale), 1e-20)
        mo, pm, out = tmp(t, H, keep=verify), tmp(t, H), tmp(t, H)
        em.moe(prog, i, xm, idx, val, None, mo)
        dbg("idx", idx)
        dbg("mo", mo)
        conv(mo, em.F(b + "ffn_post_conv.weight"), "cpm.%d" % s, pm, H)
        prog.emit(P.ADD, partial, pm, out, t * H)
        dbg("pm", pm)
        dbg("out", out)
        return out

    h, nb = x, 0
    pre_h = None
    msg_q = em.F("loop_msg_q.weight").reshape(cfg.n_loop, 4, H)
    ds = cfg.dspark
    taps = tmp(4, t, H) if ds is not None else None
    prev_h = None
    # a small group (a step, a verify group): a pass's messages of all its layers at its start, one GP_INK_ATTN_RES
    # of their 48 queries (they read only the last pass's state); its Mb copied at the copy of the block of
    # layers 6-11 to B[2] (no message reads Mb after its pass's start). A large group's at each layer (their rows
    # are large), Mb at the pass's start.
    early = t <= 16
    pass_msgs = None
    for v, (i, s, ps) in enumerate(visits(cfg)):
        if ps > 0 and i == cfg.loop0:
            # a new pass of the loop: the messages from the last one; restart at the states before the loop
            if not early:
                prog.emit(P.COPY, B[2], Mb[0], B[2].nbytes)
            prev_h, h, nb = h, pre_h, 1
            if early:
                pass_msgs = attn_res(np.ascontiguousarray(msg_q.reshape(-1, H)), 4 * cfg.n_loop, 1, prev_h,
                                     blocks=Mb)
        if i == cfg.loop0 and ps == 0:
            pre_h = h
        msgs = None
        if ps > 0:
            j = i - cfg.loop0
            msgs = pass_msgs[4 * j:4 * j + 4] if early else attn_res(np.ascontiguousarray(msg_q[j]), 4, 1, prev_h,
                                                                     blocks=Mb)
        mb_copy = early and i == cfg.loop0 + cfg.block and ps < cfg.passes - 1
        if ds is not None and v in ds.taps:
            # (a tap: the stream entering visit v)
            prog.emit(P.COPY, h, taps[ds.taps.index(v)], h.nbytes)
        em.layer_begin(prog, i)
        h = visit(i, s, h, nb, msgs, mb_copy)
        if i % cfg.block == 0:
            nb += 1
    fin = attn_res(em.F("output_res_q.weight"), 1, nb, h)[0]
    prog.emit(P.RMS_NORM, fin, em.F("output_norm.weight"), xn, t, H, eps)
    if ds is not None:
        # the final normed state is the last tap; the drafter's context of these rows (its layers' K and V at
        # pos .., the f_rnn rows)
        prog.emit(P.COPY, xn, taps[3], xn.nbytes)
        alpha = softmax_rows(em.F("dspark.fuse_weight").reshape(4, 4))
        dkv = ds.nkv * ds.hd
        for i in range(ds.L):
            b = "dspark.blk.%d." % i
            ctx, kc, vc = tmp(t, H), tmp(t, dkv), tmp(t, dkv)
            prog.emit(P.INK_MIXNORM, taps, np.ascontiguousarray(alpha[i]), em.F(b + "dflare_norm.weight"), ctx, t, H,
                      float(ds.eps), t * H, 0, pos)
            lin(b + "ctx_k.weight", ctx, kc)
            lin(b + "ctx_v.weight", ctx, vc)
            ring = DRING if i in ds.local else 0
            prog.emit(P.INK_DPREP, kc, em.F(b + "ctx_k_norm.weight"), prog.slot("DK.%d" % i), pos, t, ds.nkv, ds.hd,
                      ds.theta, float(ds.eps), 1, 1, ring)
            prog.emit(P.INK_DPREP, vc, None, prog.slot("DV.%d" % i), pos, t, ds.nkv, ds.hd, ds.theta, float(ds.eps), 0,
                      1, ring)
        prog.emit(P.INK_MIXNORM, taps, np.ascontiguousarray(alpha[ds.L]), em.F("dspark.markov_dflare_norm.weight"),
                  prog.slot("fr.0"), t, H, float(ds.eps), t * H, FRING, pos)
    prog.commits = commits
    prog.tokens = t
    return prog.finish()


def softmax_rows(a):
    """The softmax of each row (float64, then float32): the drafter's mixes of its taps (fuse_weight)."""
    a = np.asarray(a, np.float64)
    e = np.exp(a - a.max(axis=1, keepdims=True))
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)

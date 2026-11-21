"""Hy4-flash (tencent/Hy4-flash, AngelSlim's GGUF builds): the reference forward on the CPU.

The source of truth is llama.cpp's src/models/hy-v4-flash.cpp of PR 32517 (the graph that the GGUF
files were made for). Every formula here is that graph's; HY4_PLAN.md has the model.

The matrices stay as the file has them: cops.kq_linear for the Q8_0, Q4_K and Q6_K rows (x as int8
in the blocks of the GGUF products, as llama.cpp's CPU does), cops.linear_bf16 for the BF16 head,
float32 NumPy for the float32 tensors (the router, the hyper-connections, the indexer's weights).

The sparse layers' indexer (build_kpool_select of the graph, the pools of llama-memory-idx-iswa):
each token's key (indexer.attn_k, its RMSNorm) gives a value and a gate (indexer_compressor_value,
_gate); each group of 4 positions [4g, 4g + 3], once complete, pools to the sum of its values
weighted by the softmax over the 4 of gate + ape (each column apart), RMS-normed and turned at
position 4g (the last 64 of 128). A token at p scores the pools of the groups before its own
(g < p // 4): sum over the 16 heads of relu(q . pooled) weight (the query indexer.attn_q_b of the
attention's q latent, turned at p; the weight indexer.proj x / sqrt(128 16)), keeps the 511 best
(ties to the lower group) and its own group up to p (the tail): 2048 keys at most. Below 512 groups
every key is kept (full causal attention).

    m = Hy4Model("~/models/Hy4-flash-GGUF/Hy4-flash-Q4_K_M-00001-of-00002.gguf")
    logits = m.forward(ids)          # (len(ids), vocab), the cache advanced
"""
from __future__ import annotations

import math
import time

import numpy as np

from reclank.backends.cpu import cops
from reclank.formats.gguf import BF16, E4M3_VALUES, F8_E4M3, F32, Q4_K, Q5_K, Q6_K, Q8_0, meta_get, open_gguf

ARCH = "hy_v4_flash"
# the Engram norms: an RMSNorm with eps left unset (torch's float32 epsilon), not rms_norm_eps
ENGRAM_EPS = 1.1920929e-07
# the indexer keeps every key below this many tokens (top_k): full attention is exact there
FULL_ATTN_MAX = 2048
# the queries of a block of the attention (its scores in float64: memory)
ATTN_QB = 256


def _row_bytes(t, cols):
    if t == Q8_0:
        return cols // 32 * 34
    if t == Q4_K:
        return cols // 256 * 144
    if t == Q5_K:
        return cols // 256 * 176
    if t == Q6_K:
        return cols // 256 * 210
    if t == F32:
        return cols * 4
    if t == BF16:
        return cols * 2
    raise ValueError("type %d" % t)


class Mat:
    """A matrix of the file: out = x W^T (W rows x cols), from its raw rows."""

    def __init__(self, data, t, rows, cols):
        self.data, self.t, self.rows, self.cols = data, t, rows, cols

    def __call__(self, x):
        x = np.ascontiguousarray(x, np.float32)
        if x.ndim == 1:
            return self(x[None])[0]
        if self.t == F32:
            return x @ self.data.view(np.float32).reshape(self.rows, self.cols).T
        if self.t == BF16:
            return cops.linear_bf16(x, self.data.view(np.uint16).reshape(self.rows, self.cols))
        t = x.shape[0]
        xq = np.empty((t, self.cols), np.int8)
        xs = np.empty((t, self.cols // 32), np.float32)
        xm = np.empty((t, self.cols // 16), np.float32)
        cops.kq_quant_x(x, xq, xs, xm)
        out = np.empty((t, self.rows), np.float32)
        cops.kq_linear(self.data, self.t, self.rows, self.cols, xq, xs, xm, x, t, out)
        return out

    def sub(self, r0, n):
        """Rows r0 .. r0 + n (an expert or a head of a stack)."""
        rb = _row_bytes(self.t, self.cols)
        return Mat(self.data[r0 * rb:(r0 + n) * rb], self.t, n, self.cols)


class Config:
    def __init__(self, meta, tensors):
        a = ARCH + "."
        g = lambda k, d=None: meta_get(meta, a + k, d)  # noqa: E731
        self.n_layer_all = int(g("block_count"))
        self.n_mtp = int(g("nextn_predict_layers", 0))
        self.L = self.n_layer_all - self.n_mtp
        self.H = int(g("embedding_length"))
        self.vocab = int(g("vocab_size"))
        self.eps = float(g("attention.layer_norm_rms_epsilon"))
        self.heads = [int(h) for h in np.asarray(g("attention.head_count"))]
        self.swa = [bool(s) for s in np.asarray(g("attention.sliding_window_pattern"))]
        self.window = int(g("attention.sliding_window"))
        self.base = float(g("rope.freq_base"))
        self.base_swa = float(g("rope.freq_base_swa"))
        self.n_rot = int(g("rope.dimension_count"))
        self.q_rank = int(g("attention.q_lora_rank"))
        self.kv_rank = int(g("attention.kv_lora_rank"))
        self.hd_k = int(g("attention.key_length_mla"))       # 256: 192 nope + 64 rope
        self.hd_v = int(g("attention.value_length_mla"))     # 256
        self.nope = self.hd_k - self.n_rot
        self.dense_lead = int(g("leading_dense_block_count"))
        self.ff = int(g("feed_forward_length"))
        self.n_expert = int(g("expert_count"))
        self.k = int(g("expert_used_count"))
        self.ff_exp = int(g("expert_feed_forward_length"))
        self.latent = int(g("expert_latent_length", 0)) or self.H
        self.exp_scale = float(g("expert_weights_scale"))
        self.exp_norm = bool(g("expert_weights_norm"))
        if int(g("expert_gating_func")) != 2:
            raise ValueError("%s: expected sigmoid gating (2)" % ARCH)
        clamp = np.asarray(g("swiglu_clamp_exp"), np.float32)
        self.clamp = [float(c) for c in clamp]
        self.hc = int(g("hyper_connection.count"))
        self.hc_eps = float(g("hyper_connection.epsilon"))
        self.hc_mag = float(g("hyper_connection.magnitude"))
        self.idx_top_k = int(g("attention.indexer.top_k", 0))
        self.idx_heads = int(g("attention.indexer.head_count", 0))
        self.idx_dim = int(g("attention.indexer.key_length", 0))
        self.kpool = int(g("attention.indexer.kpool", 4) or 4)
        # the pools a token keeps beside the tail of its own group (select_tail)
        self.idx_pools = self.idx_top_k // self.kpool - 1 if self.idx_top_k else 0
        # Engram
        self.e_layers = [int(v) for v in np.asarray(g("ple.layers", []))]
        self.ngram = int(g("ple.ngram_size", 0))
        self.e_heads = int(g("ple.heads_per_ngram", 0))
        self.e_dim = int(g("embedding_length_per_layer_input", 0))
        self.e_cols = (self.ngram - 1) * self.e_heads
        self.e_mult = [int(v) for v in np.asarray(g("ple.layer_multipliers", []), np.uint64)]
        self.e_offsets = [int(v) for v in np.asarray(g("ple.head_offsets", []), np.uint64)]
        self.e_primes = [int(v) for v in np.asarray(g("ple.head_vocab_sizes", []), np.uint64)]
        self.e_pad = int(g("engram.pad_token_id", 0))
        tm = g("engram.token_map")
        self.e_map = np.asarray(tm, np.int64) if tm is not None else None


def rms(x, eps, w=None):
    x = np.asarray(x, np.float32)
    y = x / np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True) + eps).astype(np.float32)
    return y if w is None else y * w


def sigmoid(x):
    return (1.0 / (1.0 + np.exp(-np.asarray(x, np.float64)))).astype(np.float32)


def silu(x):
    return x * sigmoid(x)


def rope_norm(x, pos, base, n_rot):
    """ggml's NORM rope over the last axis of x (..., n_rot): pairs (2i, 2i + 1), theta = pos
    base^(-2i / n_rot). x: (t, ..., n_rot); pos: (t,)."""
    half = n_rot // 2
    inv = base ** (-np.arange(half, dtype=np.float64) * 2.0 / n_rot)
    ang = np.asarray(pos, np.float64)[:, None] * inv[None]          # (t, half)
    shape = (x.shape[0],) + (1,) * (x.ndim - 2) + (half,)
    c = np.cos(ang).astype(np.float32).reshape(shape)
    s = np.sin(ang).astype(np.float32).reshape(shape)
    x0, x1 = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = x0 * c - x1 * s
    out[..., 1::2] = x0 * s + x1 * c
    return out


class Hy4Model:
    def __init__(self, path, max_len=4096, quiet=False):
        t0 = time.time()
        self.g = open_gguf(path)
        if meta_get(self.g.meta, "general.architecture") != ARCH:
            raise ValueError("%s is not a %s file" % (path, ARCH))
        self.cfg = c = Config(self.g.meta, self.g.tensors)
        self.max_len = max_len
        self.emb = self._mat("token_embd.weight")
        self.head = self._mat("output.weight")
        self.out_norm = self._f("output_norm.weight")
        self.hc_head = (self._mat("output_hc_fn.weight"), self._f("output_hc_scale.weight"),
                        self._f("output_hc_base.weight"))
        self.layers = [self._layer(i) for i in range(c.L)]
        # the MTP block (blk.L, its nextn tensors): self.layers[L], a sparse layer with no hc; mtp()
        self.has_mtp = c.n_mtp > 0 and self._has("blk.%d.nextn.eh_proj.weight" % c.L)
        if self.has_mtp:
            self.layers.append(self._layer(c.L, mtp=True))
        self.table = None
        if c.e_layers:
            name = [n for n in self.g.tensors if n.startswith("per_layer_token_embd")]
            if name:
                d, tt, _o = self.g.tensors[name[0]]
                raw = self.g.raw(name[0])[0]
                self.table = (np.asarray(raw).view(np.uint8), tt, int(d[0]))
                part = getattr(self.g, "_where", {}).get(name[0], self.g)
                part.advise_random(name[0])
        self.reset()
        if not quiet:
            print("hy4: %d layers, %d experts (top %d), Engram %s; %.1f s" % (
                c.L, c.n_expert, c.k, c.e_layers, time.time() - t0), flush=True)

    # ---- the weights ----
    def _has(self, name):
        return name in self.g.tensors

    def _f(self, name):
        raw, dims, t = self.g.raw(name)
        if t == F32:
            return np.asarray(raw).view(np.float32).reshape(tuple(reversed([int(d) for d in dims])))
        if t == BF16:
            return (np.asarray(raw).view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(
                tuple(reversed([int(d) for d in dims])))
        raise ValueError("%s: type %d is not float" % (name, t))

    def _mat(self, name):
        raw, dims, t = self.g.raw(name)
        cols = int(dims[0])
        rows = int(np.prod([int(d) for d in dims[1:]]))
        return Mat(np.asarray(raw).view(np.uint8).reshape(-1), t, rows, cols)

    def _layer(self, i, mtp=False):
        c = self.cfg
        p = "blk.%d." % i
        w = {"heads": c.heads[i], "swa": c.swa[i]}
        if mtp:
            w["eh_proj"] = self._mat(p + "nextn.eh_proj.weight")
            for k in ("enorm", "hnorm", "shared_head_norm"):
                w[k] = self._f(p + "nextn.%s.weight" % k)
        for k in ("attn_norm", "attn_q_a_norm", "attn_kv_a_norm", "post_attention_norm", "ffn_norm",
                  "post_ffw_norm", "attn_sinks"):
            w[k] = self._f(p + k + ".weight")
        for k in ("attn_q_a", "attn_q_b", "attn_kv_a_mqa", "attn_k_b", "attn_v_b", "attn_output",
                  "attn_gate"):
            w[k] = self._mat(p + k + ".weight")
        for k in ("attn", "ffn") if not mtp else ():
            w["hc_" + k] = (self._mat(p + "hc_%s_fn.weight" % k), self._f(p + "hc_%s_scale.weight" % k),
                            self._f(p + "hc_%s_base.weight" % k))
        if i < c.dense_lead:
            for k in ("ffn_gate", "ffn_up", "ffn_down"):
                w[k] = self._mat(p + k + ".weight")
        else:
            w["router"] = self._f(p + "ffn_gate_inp.weight")             # (n_expert, H)
            w["bias"] = self._f(p + "exp_probs_b.bias")
            for k in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_shexp", "ffn_up_shexp",
                      "ffn_down_shexp", "ffn_routed_down", "ffn_routed_up"):
                if self._has(p + k + ".weight"):
                    w[k] = self._mat(p + k + ".weight")
        if not c.swa[i] and self._has(p + "indexer.attn_k.weight"):
            for k, n in (("idx_q_b", "indexer.attn_q_b"), ("idx_k", "indexer.attn_k"),
                         ("idx_proj", "indexer.proj"), ("idx_v", "indexer_compressor_value"),
                         ("idx_g", "indexer_compressor_gate")):
                w[k] = self._mat(p + n + ".weight")
            w["idx_k_norm"] = self._f(p + "indexer.k_norm.weight")
            w["idx_pnorm"] = self._f(p + "indexer_compressor_norm.weight")
            w["idx_ape"] = self._f(p + "indexer_compressor_ape.weight").reshape(c.kpool, c.idx_dim)
        if i in c.e_layers:
            w["e_kv"] = self._mat(p + "engram_kv.weight")
            for k in ("engram_kv_b", "engram_gate", "engram_lookup_norm", "engram_pre_gamma",
                      "engram_hc_scale"):
                w[k] = self._f(p + k + ".weight")
        return w

    # ---- the cache ----
    def reset(self):
        c = self.cfg
        self.n = 0
        self.mn = 0             # the rows in the MTP block's cache (its positions 0 .. mn - 1)
        self.tokens = []
        self.last_h = None      # the input of the head of the last forward's rows (the MTP's h)
        nl = len(self.layers)
        self.lat = [np.zeros((self.max_len, c.kv_rank), np.float32) for _ in range(nl)]
        self.kpe = [np.zeros((self.max_len, c.n_rot), np.float32) for _ in range(nl)]
        # the indexer of each sparse layer: the value and gate rows of each token, the pooled keys
        self.ivg = {i: np.zeros((self.max_len, 2 * c.idx_dim), np.float32) for i in range(nl)
                    if "idx_k" in self.layers[i]}
        self.pooled = {i: np.zeros((self.max_len // c.kpool + 1, c.idx_dim), np.float32) for i in self.ivg}

    # ---- the blocks ----
    def hc_pre(self, x, fn, scale, base):
        """x: (t, hc, H). The input of a sublayer and its post gates."""
        c = self.cfg
        t = x.shape[0]
        flat = rms(x.reshape(t, c.hc * c.H), c.eps)
        mix = fn(flat)                                                    # (t, 2 hc)
        pre = sigmoid(mix[:, :c.hc] * scale[0] + base[:c.hc]) + c.hc_eps
        post = sigmoid(mix[:, c.hc:] * scale[1] + base[c.hc:]) * c.hc_mag + c.hc_eps
        return np.einsum("th,thd->td", pre, x), post

    @staticmethod
    def hc_post(y, res, post):
        return res + y[:, None, :] * post[:, :, None]

    def engram_ids(self, e, toks, pos):
        """The table rows of module e for each token: (t, cols) int64. toks: the token ids of the
        whole sequence so far (the history), pos: the positions of the new tokens."""
        c = self.cfg
        mult = c.e_mult[e * c.ngram:(e + 1) * c.ngram]
        primes = c.e_primes[e * c.e_cols:(e + 1) * c.e_cols]
        offs = c.e_offsets[e * c.e_cols:(e + 1) * c.e_cols]
        cmap = c.e_map
        pad = int(cmap[c.e_pad])
        M = (1 << 64) - 1
        cid = lambda tk: int(cmap[tk]) if 0 <= tk < cmap.size else -1  # noqa: E731
        out = np.empty((len(pos), c.e_cols), np.int64)
        for j, p in enumerate(pos):
            g = []
            for s in range(c.ngram):
                q = p - s
                v = cid(toks[q]) if q >= 0 else -1
                g.append(pad if v < 0 else v)
            rolling = (g[0] * mult[0]) & M
            for o in range(1, c.ngram):
                rolling ^= (g[o] * mult[o]) & M
                for h in range(c.e_heads):
                    col = (o - 1) * c.e_heads + h
                    out[j, col] = rolling % primes[col] + offs[col]
        return out

    def engram_rows(self, rid):
        """The float32 rows rid (any shape) of the Engram table."""
        tab, tt, dim = self.table
        rid = np.asarray(rid, np.int64).reshape(-1)
        if tt == F8_E4M3:
            return E4M3_VALUES[tab.reshape(-1, dim)[rid]]
        return cops.kq_rows(tab, tt, dim, rid)

    def engram(self, x, w, rows):
        """x: (t, hc, H) streams; rows: (t, cols, e_dim) looked-up rows."""
        c = self.cfg
        t = x.shape[0]
        r = rms(rows, ENGRAM_EPS) * w["engram_lookup_norm"][None]       # (t, cols, e_dim)
        kv = w["e_kv"](r.reshape(t, c.e_cols * c.e_dim)).reshape(t, c.hc + 1, c.H) + w["engram_kv_b"][None]
        key, value = kv[:, :c.hc], kv[:, c.hc]
        egate = w["engram_gate"]                                          # (hc, H)
        dot = (rms(x, ENGRAM_EPS) * rms(key, ENGRAM_EPS) * egate[None]).sum(-1) / math.sqrt(c.H)
        gate = sigmoid(np.sign(dot + (dot == 0)) * np.sqrt(np.maximum(np.abs(dot), 1e-6)))   # (t, hc)
        signal = rms(value, ENGRAM_EPS) * w["engram_pre_gamma"]          # (t, H)
        scale = gate[:, :, None] + w["engram_hc_scale"][None]           # (t, hc, H)
        return x + signal[:, None, :] * scale

    def index_keep(self, i, h, qr, pos):
        """The indexer of sparse layer i (see the module text): the value and gate rows of the new
        tokens, the pools they complete, and the keys each new token keeps: a bool array (t, n + t), or
        None when every token keeps every causal key (no token with more than idx_pools groups before
        its own)."""
        c = self.cfg
        w = self.layers[i]
        t, n0, kp, d = h.shape[0], self.n, c.kpool, c.idx_dim
        ikn = rms(w["idx_k"](h), c.eps, w["idx_k_norm"])
        self.ivg[i][n0:n0 + t, :d] = w["idx_v"](ikn)
        self.ivg[i][n0:n0 + t, d:] = w["idx_g"](ikn)
        for g in range(n0 // kp, (n0 + t) // kp):
            if g * kp + kp - 1 < n0:
                continue            # (complete before this run)
            rows = self.ivg[i][g * kp:(g + 1) * kp].astype(np.float64)
            logit = rows[:, d:] + w["idx_ape"]
            ex = np.exp(logit - logit.max(0, keepdims=True))
            pk = ((ex / ex.sum(0, keepdims=True)) * rows[:, :d]).sum(0).astype(np.float32)
            pk = rms(pk[None], c.eps, w["idx_pnorm"])
            pk[:, d - c.n_rot:] = rope_norm(np.ascontiguousarray(pk[:, None, d - c.n_rot:]), [g * kp], c.base,
                                            c.n_rot)[:, 0]
            self.pooled[i][g] = pk[0]
        if (n0 + t - 1) // kp <= c.idx_pools:
            return None
        iq = w["idx_q_b"](qr).reshape(t, c.idx_heads, d)
        iq[..., d - c.n_rot:] = rope_norm(np.ascontiguousarray(iq[..., d - c.n_rot:]), pos, c.base, c.n_rot)
        wts = w["idx_proj"](h) / math.sqrt(d * c.idx_heads)                # (t, heads)
        keep = np.zeros((t, n0 + t), bool)
        for j, p in enumerate(pos):
            nv = int(p) // kp
            keep[j, kp * nv:p + 1] = True                                    # the tail: its own group
            if nv <= c.idx_pools:
                keep[j, :p + 1] = True
                continue
            sc = (np.maximum(iq[j] @ self.pooled[i][:nv].T, 0.0) * wts[j][:, None]).sum(0)
            for g in np.argsort(-sc, kind="stable")[:c.idx_pools]:
                keep[j, g * kp:(g + 1) * kp] = True
        return keep

    def attention(self, i, h, pos):
        c = self.cfg
        w = self.layers[i]
        t = h.shape[0]
        nh = w["heads"]
        base = c.base_swa if w["swa"] else c.base
        qr = rms(w["attn_q_a"](h), c.eps, w["attn_q_a_norm"])
        q = w["attn_q_b"](qr).reshape(t, nh, c.hd_k)
        q_nope, q_pe = q[..., :c.nope], q[..., c.nope:]
        kv = w["attn_kv_a_mqa"](h)
        lat = rms(kv[:, :c.kv_rank], c.eps, w["attn_kv_a_norm"])
        k_pe = rope_norm(kv[:, None, c.kv_rank:], pos, base, c.n_rot)[:, 0]
        q_pe = rope_norm(np.ascontiguousarray(q_pe), pos, base, c.n_rot)
        # q_nope through each head's k_b: (t, nh, kv_rank)
        kb = w["attn_k_b"]
        q_abs = np.empty((t, nh, c.kv_rank), np.float32)
        for hh in range(nh):
            q_abs[:, hh] = kb.sub(hh * c.kv_rank, c.kv_rank)(np.ascontiguousarray(q_nope[:, hh]))
        n0 = self.n
        self.lat[i][n0:n0 + t] = lat
        self.kpe[i][n0:n0 + t] = k_pe
        keep = self.index_keep(i, h, qr, pos) if i in self.ivg else None
        L = self.lat[i][:n0 + t]
        P = self.kpe[i][:n0 + t]
        scale = 1.0 / math.sqrt(c.hd_k)
        kp = np.arange(n0 + t)
        sink = w["attn_sinks"].astype(np.float64)[None, :, None]
        o_lat = np.empty((t, nh, c.kv_rank), np.float32)
        for b0 in range(0, t, ATTN_QB):
            b1 = min(t, b0 + ATTN_QB)
            s = (np.einsum("thc,kc->thk", q_abs[b0:b1], L) + np.einsum("thr,kr->thk", q_pe[b0:b1], P)) * scale
            qp = np.asarray(pos)[b0:b1]
            mask = kp[None, :] > qp[:, None]
            if w["swa"]:
                mask |= (qp[:, None] - kp[None, :]) >= c.window
            if keep is not None:
                mask |= ~keep[b0:b1]
            s = np.where(mask[:, None, :], -np.inf, s).astype(np.float64)
            m = np.maximum(s.max(-1, keepdims=True), sink)
            e = np.exp(s - m)
            pr = (e / (e.sum(-1, keepdims=True) + np.exp(sink - m))).astype(np.float32)
            o_lat[b0:b1] = np.einsum("thk,kc->thc", pr, L)
        vb = w["attn_v_b"]
        o = np.empty((t, nh, c.hd_v), np.float32)
        for hh in range(nh):
            o[:, hh] = vb.sub(hh * c.hd_v, c.hd_v)(np.ascontiguousarray(o_lat[:, hh]))
        o = o.reshape(t, nh * c.hd_v) * sigmoid(w["attn_gate"](h))
        return rms(w["attn_output"](o), c.eps, w["post_attention_norm"])

    def ffn(self, i, h):
        c = self.cfg
        w = self.layers[i]
        if i < c.dense_lead:
            return w["ffn_down"](silu(w["ffn_gate"](h)) * w["ffn_up"](h))
        t = h.shape[0]
        logits = h @ w["router"].T
        probs = sigmoid(logits)
        sel = np.argsort(-(probs + w["bias"][None]), axis=1, kind="stable")[:, :c.k]
        val = np.take_along_axis(probs, sel, 1)
        if c.exp_norm:
            val = val / val.sum(1, keepdims=True)
        val = val * c.exp_scale
        xin = w["ffn_routed_down"](h) if "ffn_routed_down" in w else h
        acc = np.zeros((t, c.latent), np.float32)
        lim = c.clamp[i]
        for e in np.unique(sel):
            tok, slot = np.nonzero(sel == e)
            xe = xin[tok]
            g = w["ffn_gate_exps"].sub(int(e) * c.ff_exp, c.ff_exp)(xe)
            u = w["ffn_up_exps"].sub(int(e) * c.ff_exp, c.ff_exp)(xe)
            if lim > 1e-6:
                g = np.minimum(g, lim)
                u = np.clip(u, -lim, lim)
            d = w["ffn_down_exps"].sub(int(e) * c.latent, c.latent)(silu(g) * u)
            acc[tok] += d * val[tok, slot][:, None]
        out = w["ffn_routed_up"](acc) if "ffn_routed_up" in w else acc
        sh = w["ffn_down_shexp"](silu(w["ffn_gate_shexp"](h)) * w["ffn_up_shexp"](h))
        return out + sh

    def forward(self, ids, logits_all=False):
        """Run new tokens ids after the cache; return the logits of the last (or of all)."""
        c = self.cfg
        ids = [int(v) for v in ids]
        t = len(ids)
        if self.n + t > self.max_len:
            raise ValueError("hy4: %d tokens past the cache of %d (max_len)" % (self.n + t, self.max_len))
        pos = np.arange(self.n, self.n + t)
        self.tokens.extend(ids)
        emb = cops.kq_rows(self.emb.data, self.emb.t, c.H, np.asarray(ids))
        x = np.repeat(emb[:, None, :], c.hc, axis=1)                    # (t, hc, H)
        for i in range(c.L):
            w = self.layers[i]
            if i in c.e_layers and self.table is not None:
                e = c.e_layers.index(i)
                rid = self.engram_ids(e, self.tokens, pos)
                rows = self.engram_rows(rid).reshape(t, c.e_cols, c.e_dim)
                x = self.engram(x, w, rows)
            hin, post = self.hc_pre(x, *w["hc_attn"])
            y = self.attention(i, rms(hin, c.eps, w["attn_norm"]), pos)
            x = self.hc_post(y, x, post)
            hin, post = self.hc_pre(x, *w["hc_ffn"])
            y = rms(self.ffn(i, rms(hin, c.eps, w["ffn_norm"])), c.eps, w["post_ffw_norm"])
            x = self.hc_post(y, x, post)
        self.n += t
        if not logits_all:
            x = x[-1:]
        fn, scale, base = self.hc_head
        flat = rms(x.reshape(x.shape[0], c.hc * c.H), c.eps)
        pre = sigmoid(fn(flat) * scale[0] + base) + c.hc_eps
        h = rms(np.einsum("th,thd->td", pre, x), c.eps, self.out_norm)
        self.last_h = h
        return self.head(h)

    def mtp(self, hprev, ids):
        """The MTP block (llama.cpp graph_mtp) on rows at positions mn ..: row j has the token ids[j]
        at mn + j and hprev[j], the head's input (output_norm's) of the model at mn + j - 1. Its own
        cache (layer L's). Return (logits, h): h the block's shared_head_norm rows, the hprev of a
        chained draft."""
        c = self.cfg
        L = c.L
        w = self.layers[L]
        ids = [int(v) for v in ids]
        t = len(ids)
        pos = np.arange(self.mn, self.mn + t)
        emb = cops.kq_rows(self.emb.data, self.emb.t, c.H, np.asarray(ids))
        x = w["eh_proj"](np.concatenate([rms(emb, c.eps, w["enorm"]),
                                         rms(np.asarray(hprev, np.float32).reshape(t, c.H), c.eps, w["hnorm"])],
                                        axis=1))
        n = self.n
        self.n = self.mn            # (attention and the indexer write the rows at self.n)
        try:
            x = x + self.attention(L, rms(x, c.eps, w["attn_norm"]), pos)
        finally:
            self.n = n
        x = x + rms(self.ffn(L, rms(x, c.eps, w["ffn_norm"])), c.eps, w["post_ffw_norm"])
        h = rms(x, c.eps, w["shared_head_norm"])
        self.mn += t
        return self.head(h), h

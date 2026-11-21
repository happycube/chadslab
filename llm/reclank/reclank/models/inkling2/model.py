"""Inkling 2 Mini (thinkingmachines/Inkling-2-Mini, model_type inkling2_loop): the reference
forward on the CPU, in float32 NumPy.

The source of truth is transformers PR 51050 (modeling_inkling2_loop.py at 6173a2f6, in
~/models/Inkling-2-Mini-ref/transformers-pr51050); every formula here is that file's, and
docs/INKLING2_PLAN.md section 1 has the model. The checkpoint's names and the decoding of its
experts are the PR's conversion_mapping.py and core_model_loading.py.

Everything runs in float32. The BF16 matrices are used as they are. The experts are decoded
from the file's bytes for each visit, in float32 (HF casts them to BF16):
- NVFP4: E2M1 codes (low nibble = even column) x E4M3 scale of each 16, x amax / denominator;
- MXFP8: E4M3 x 2^(E8M0 - 127) of each 32.

In the file, w13's rows interleave gate (even) and up (odd).

The cache has one slot per visit (48): the keys and values of every position so far (masked to
the window in the sliding layers), and the last 3 inputs of each of the visit's 4 convolutions
(k, v, after the attention, after the MoE). So forward() may take a prompt whole, in parts, or
one token at a time, with the same result.

    m = Inkling2Model("~/models/Inkling-2-Mini")
    logits = m.forward(ids)                    # (len(ids), 200058), the cache advanced
    logits, hidden = m.forward(ids, hidden=True)   # hidden: (49, len(ids), 2304) as HF's
    #   (the embedding, the 47 first visits' outputs, the final normed state)
    m.reset()
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from reclank.formats.nvfp4_st import E4M3
from reclank.formats.safetensors import SafeTensors

E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)
# a byte of NVFP4 codes to its two values (low nibble first)
E2M1_PAIR = np.stack([E2M1[np.arange(256) & 15], E2M1[np.arange(256) >> 4]], axis=1)
# (scale byte << 8 | code byte) -> the two values of an NVFP4 byte times its E4M3 block scale; -> an
# MXFP8 value times 2^(E8M0 - 127): exact in float32 (E8M0 255, NaN, is not used)
NV4_LUT = (E2M1_PAIR[None, :, :] * E4M3[:, None, None]).reshape(65536, 2).astype(np.float32)
with np.errstate(over="ignore"):
    MX8_LUT = (E4M3[None, :].astype(np.float64) * np.exp2(np.arange(256.0) - 127)[:, None]).astype(
        np.float32).reshape(65536)
NV4_LUT64 = NV4_LUT.view(np.uint64).reshape(65536)     # a pair as one item (np.take: 3x the fancy index)
# RECLANK_INK_REF_EXPERT_BF16=1 (a comparison): the decoded experts rounded to BF16 (nearest, even), as HF's
# Inkling2LoopDequantizeExperts casts them to the model's dtype
EXPERT_BF16 = os.environ.get("RECLANK_INK_REF_EXPERT_BF16") == "1"
# RECLANK_INK_REF_MOE_IN_BF16=1 (a comparison): the MoE's input (router and experts) rounded to BF16, as HF's
# post_attention_layernorm(...).to(dtype)
MOE_IN_BF16 = os.environ.get("RECLANK_INK_REF_MOE_IN_BF16") == "1"


def _bf16_round(a):
    u = np.ascontiguousarray(a, np.float32).view(np.uint32)
    u = (u + (np.uint32(0x7FFF) + ((u >> 16) & 1))) & np.uint32(0xFFFF0000)
    return u.view(np.float32)


# RECLANK_INK_REF_ACTQ=1 (phase 8, a comparison): the experts' activations quantized as SGLang serves them
# (sglang/kernels/jit/csrc/inkling2/routed_quant.cuh): NVFP4 (layers 0-19) by rows, the row's amax / 1536 the outer
# scale, each 16 the E4M3 scale of max / 6 or of max / 4, whichever leaves the smaller sum of errors (the
# "fouroversix_mae" rule of hf_quant_config.json); MXFP8 (layers 20-23) each 32 a power of two of max / 448 (up).
# The input rounded to BF16, the gate and up products to BF16, the act times the routing weight (before the down
# product) to BF16, then quantized.
ACTQ = os.environ.get("RECLANK_INK_REF_ACTQ") == "1"
E4M3_POS = E4M3[:127].astype(np.float32)                 # codes 0 .. 126: the finite positive values, ascending
E2M1_POS = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)


def _round_table(a, table, top):
    """|a| to the nearest of the ascending table (ties to the even code), saturated at top; the sign kept."""
    m = np.minimum(np.abs(a), top)
    i = np.clip(np.searchsorted(table, m), 1, len(table) - 1)
    lo, hi = table[i - 1], table[i]
    up = (m - lo > hi - m) | ((m - lo == hi - m) & ((i % 2) == 0))
    return np.copysign(np.where(up, hi, lo), a).astype(np.float32)


def _nvfp4_act(x):
    """x [n, C] as SGLang's quantize_part: (dequantized float32 values)."""
    x = np.asarray(x, np.float32)
    n, C = x.shape
    amax = np.abs(x).max(axis=1, keepdims=True)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        enc = np.minimum(np.float32(1536.0) / amax, np.float32(3.4028234663852886e38))
        dec = np.float32(1.0) / enc
        outer = (amax * np.float32(1.0 / 1536.0))[:, :, None]
        b = x.reshape(n, C // 16, 16)
        bmax = np.abs(b).max(axis=2, keepdims=True)
        best = None
        for div in (np.float32(1.0 / 6.0), np.float32(0.25)):
            sc = _round_table(np.minimum(bmax * (enc[:, :, None] * div), 448.0), E4M3_POS, 448.0)
            inv = np.minimum(np.float32(1.0) / (sc * dec[:, :, None]), np.float32(3.4028234663852886e38))
            r = _round_table(np.nan_to_num(b * inv), E2M1_POS, 6.0)
            v = r * sc * outer
            err = np.abs(v - b).sum(axis=2, keepdims=True)
            best = (v, err) if best is None else (np.where(err < best[1], v, best[0]), np.minimum(err, best[1]))
    return np.nan_to_num(best[0]).reshape(n, C).astype(np.float32)


def _mxfp8_act(x):
    """x [n, C] as SGLang's mxfp8_half_block (each 32)."""
    x = np.asarray(x, np.float32)
    n, C = x.shape
    b = x.reshape(n, C // 32, 32)
    raw = (np.abs(b).max(axis=2, keepdims=True) * np.float32(1.0 / 448.0)).astype(np.float32)
    bits = raw.view(np.int32)
    ex = ((bits + 0x007FFFFF) & 0x7F800000) >> 23
    ex = np.where(raw <= np.float32(2.0 ** -127), 0, np.minimum(ex, 254))
    scale = np.maximum((ex << 23).astype(np.int32).view(np.float32), np.float32(2.0 ** -127))
    v = _round_table(np.clip(b / scale, -448.0, 448.0), E4M3_POS, 448.0) * scale
    return v.reshape(n, C).astype(np.float32)


# the queries of a block of the attention (memory of the scores)
ATTN_QB = 256
EPS_UNW = 1e-6      # Inkling2LoopUnweightedRMSNorm's default (the attention residuals)


def _rms(x, eps):
    return x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps))


def _l2clip(x, thr):
    n = np.sqrt(np.sum(x * x, axis=-1, keepdims=True))
    return x * np.minimum(thr / (n + 1e-6), 1.0)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


class Inkling2Model:
    def __init__(self, path, n_passes=None):
        path = os.path.expanduser(path)
        cfg = json.load(open(os.path.join(path, "config.json")))
        tc = cfg["text_config"]
        self.cfg = tc
        self.H = tc["hidden_size"]
        self.L = tc["num_hidden_layers"]
        self.vocab = tc["unpadded_vocab_size"]
        self.nh, self.nkv, self.hd = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
        self.eps = tc["rms_norm_eps"]
        self.window = tc["sliding_window_size"]
        self.rel_extent = tc["rel_extent"]
        self.d_rel = tc["d_rel"]
        self.K = tc["sconv_kernel_size"]
        self.block = tc["n_layers_per_attn_res_block"]
        lc = tc["loop_config"]
        self.loop0, self.loop1 = lc["core_start"], lc["core_end"]
        self.passes = n_passes or lc["num_passes"]
        self.full = [(i + 1) % 6 == 0 for i in range(self.L)]     # layer_types: hybrid / hybrid_sliding
        assert sorted(set(range(self.L)) - {i for i in range(self.L) if self.full[i]}) == tc["local_layer_ids"]
        self.top_k, self.route_scale = tc["num_experts_per_tok"], tc["route_scale"]
        self.gate_cap, self.up_cap = tc["mlp_gate_softcap"], tc["mlp_up_softcap"]
        self.logit_cap = tc["final_logit_softcapping"]
        self.qk_clip, self.rel_clip = tc["qk_l2_clip_threshold"], tc["rel_l2_clip_threshold"]
        self.log_alpha, self.log_floor = tc["log_scaling_alpha"], tc["log_scaling_n_floor"]
        self.st = SafeTensors(os.path.join(path, "model-00001-of-00001.safetensors"))
        self._w = {}
        n_loop = self.loop1 - self.loop0
        q = self.st.get("model.llm.middle_cycle_cross_pass_queries").reshape(n_loop, 2, self.H)
        kv = self.st.get("model.llm.middle_cycle_cross_pass_kv_queries").reshape(n_loop, 2, self.H)
        # (loop layer, [q, k, v, mlp], hidden): Inkling2LoopMergeMessageQueries
        self.msg_q = np.concatenate([q[:, :1], kv, q[:, 1:]], axis=1)
        self.n_visits = self.L + (self.passes - 1) * n_loop
        self._ex, self._ex_bytes = {}, 0
        self._ex_max = float(os.environ.get("RECLANK_INK_REF_CACHE_GB", "16")) * 1e9
        self.reset()

    # ---- the weights

    def w(self, name):
        """A tensor of the file in float32 (the BF16 ones kept: the dense matrices, 2.7 GB)."""
        v = self._w.get(name)
        if v is None:
            v = self._w[name] = np.ascontiguousarray(self.st.get("model.llm." + name, dtype=np.float32))
        return v

    def has(self, name):
        return "model.llm." + name in self.st.header

    def expert(self, layer, e):
        """Expert e of a layer: (w13 (2304 x 2304, rows gate, up, gate, ...), w2 (2304 x 1152)), float32.
        The last ones decoded are kept (RECLANK_INK_REF_CACHE_GB, default 16)."""
        key = (layer, e)
        v = self._ex.pop(key, None)
        if v is None:
            v = self._decode_expert(layer, e)
            nb = sum(a.nbytes for a in v)
            while self._ex and self._ex_bytes + nb > self._ex_max:
                self._ex_bytes -= sum(a.nbytes for a in self._ex.pop(next(iter(self._ex))))
            self._ex_bytes += nb
        self._ex[key] = v
        return v

    def _decode_expert(self, layer, e):
        p = "model.llm.layers.%d.mlp.experts." % layer
        out = []
        for m in ("w13", "w2"):
            raw = self.st.get_rows(p + m + "_weight", e, e + 1, dtype=None)[0]
            sc = self.st.get_rows(p + m + "_weight_scale", e, e + 1, dtype=None)[0]
            rows = raw.shape[0]
            if p + m + "_weight_amax" in self.st.header:
                # NVFP4 (Inkling2LoopDequantizeExperts): code x block scale (NV4_LUT: exact), then x
                # amax / denominator; a scale for each 16 values = 8 bytes
                fac = np.float32(self.st.get(p + m + "_weight_amax")[e]) / np.float32(
                    self.st.get(p + m + "_weight_outer_scale_denominator")[0])
                idx = (np.repeat(sc.astype(np.int32), 8, axis=1) << 8) | raw
                v = np.take(NV4_LUT64, idx).view(np.float32).reshape(rows, -1) * fac
            else:
                # MXFP8: E4M3 x 2^(E8M0 - 127) of each 32 (MX8_LUT: exact)
                idx = (np.repeat(sc.astype(np.int32), 32, axis=1) << 8) | raw
                v = MX8_LUT[idx]      # (the fancy index: 2x np.take on a 1-D float32 table)
            v = np.ascontiguousarray(v, dtype=np.float32)
            if EXPERT_BF16:
                v = _bf16_round(v)
            out.append(v)
        return tuple(out)

    # ---- the cache

    def reset(self):
        self.pos = 0
        self.kv = [None] * self.n_visits             # (k (n, kv heads, hd), v)
        self.conv = [[None] * 4 for _ in range(self.n_visits)]

    def _conv_in(self, slot, idx, x):
        """x (t, c) after the last K - 1 inputs of this convolution (zeros at the start); keep the new
        last K - 1."""
        prev = self.conv[slot][idx]
        if prev is None:
            prev = np.zeros((self.K - 1, x.shape[1]), np.float32)
        ext = np.concatenate([prev, x], axis=0)
        self.conv[slot][idx] = ext[-(self.K - 1):].copy()
        return ext

    def _sconv(self, x, w, slot, idx):
        """Inkling2LoopShortConvolution: the causal depthwise conv (w (c, 1, K): w[:, 0, K - 1] the
        current token), (conv + x) / sqrt(K + 1)."""
        ext = self._conv_in(slot, idx, x)
        t, k = x.shape[0], self.K
        w = w[:, 0, :]
        out = np.zeros_like(x)
        for j in range(k):
            out += ext[j:j + t] * w[:, j]
        return (out + x) / math.sqrt(k + 1)

    def _dconv(self, x, dyn_in, static_w, weight_proj, heads, slot, idx):
        """Inkling2LoopDynamicShortConvolution: taps static_w[lag] (lag 0 the current token) +
        weight_proj(dyn_in) of each head; (sum + x) / sqrt(2 K + 1)."""
        ext = self._conv_in(slot, idx, x)
        t, k, c = x.shape[0], self.K, x.shape[1]
        dyn = (dyn_in @ weight_proj.T).reshape(t, heads, 1, k)                # (t, heads, 1, lag)
        wts = static_w.T.reshape(heads, c // heads, k)[None] + dyn            # (t, heads, c/h, lag)
        out = np.zeros((t, heads, c // heads), np.float32)
        for lag in range(k):
            win = ext[k - 1 - lag:k - 1 - lag + t].reshape(t, heads, c // heads)
            out += win * wts[..., lag]
        return (out.reshape(t, c) + x) / math.sqrt(2 * k + 1)

    # ---- the parts of a layer

    def _attn_res(self, query, blocks, partial):
        """Inkling2LoopBlockAttentionResidual (or the message one): query (nq, H); the softmax over the
        normalized stack [blocks..., partial] of each row; returns (nq, t, H)."""
        st = np.stack(list(blocks) + [partial], axis=1)                       # (t, n, H)
        st = _rms(st, EPS_UNW)
        sc = np.einsum("qh,tnh->qtn", query, st) / math.sqrt(self.H)
        return np.einsum("qtn,tnh->qth", _softmax(sc), st)

    def _gate(self, pre, h, m):
        """Inkling2LoopMessageGate: (1 - tanh(F g)) h + tanh(G g) m, g = down(cat(rms h, rms m))."""
        g = np.concatenate([_rms(h, self.eps), _rms(m, self.eps)], axis=-1) @ self.w(pre + "down_weight").T
        f = np.tanh(g @ self.w(pre + "forget_weight").T)
        gn = np.tanh(g @ self.w(pre + "gain_weight").T)
        return (1.0 - f) * h + gn * m

    def _tau(self, pos):
        return (1.0 + self.log_alpha * np.log(np.maximum((pos + 1).astype(np.float32) / self.log_floor,
                                                        1.0))).astype(np.float32)

    def _qr(self, i, q_in, pos):
        """The queries and the relative states of layer i (after their scales, clips, log scale)."""
        p = "layers.%d.attn." % i
        t, nh, hd = q_in.shape[0], self.nh, self.hd
        q = (q_in @ self.w(p + "wq_du.weight").T).reshape(t, nh, hd) * self.w(p + "q_l2_clip.scale")
        q = _l2clip(q, self.qk_clip)
        r = (q_in @ self.w(p + "wr_du.weight").T).reshape(t, nh, self.d_rel) * self.w(p + "rel_l2_clip.scale")
        r = _l2clip(r, self.rel_clip)
        if self.full[i]:
            tau = self._tau(pos)[:, None, None]
            q, r = q * tau, r * tau
        return q, r

    def _kv(self, i, slot, k_in, v_in):
        """The keys and values of the run (the convs with the visit's states, the clip and norm)."""
        p = "layers.%d.attn." % i
        t, nkv, hd = k_in.shape[0], self.nkv, self.hd
        k = k_in @ self.w(p + "wk_dv.weight").T
        v = v_in @ self.w(p + "wv_dv.weight").T
        if self.full[i]:
            k = self._dconv(k, k_in, self.w(p + "k_sconv.static_w"), self.w(p + "k_sconv.weight_proj"), nkv, slot, 0)
            v = self._dconv(v, v_in, self.w(p + "v_sconv.static_w"), self.w(p + "v_sconv.weight_proj"), nkv, slot, 1)
        else:
            k = self._sconv(k, self.w(p + "k_sconv.weight"), slot, 0)
            v = self._sconv(v, self.w(p + "v_sconv.weight"), slot, 1)
        return _l2clip(k.reshape(t, nkv, hd), self.qk_clip), _rms(v.reshape(t, nkv, hd), self.eps)

    def _attn_core(self, i, q, r, k, v, sink, pos):
        """The attention of the queries q (t, nh, hd) at pos over the keys and values k, v (n, nkv, hd)
        of positions 0 .. n - 1: the relative bias of r (t, nh, d_rel), the sink logits (t, nh), the
        window of a sliding layer. Returns (t, nh hd)."""
        p = "layers.%d.attn." % i
        t, nh, nkv, hd = q.shape[0], self.nh, self.nkv, self.hd
        n = k.shape[0]
        kpos = np.arange(n)
        rel = np.einsum("thd,de->the", r, self.w(p + "rel_logits_proj.proj"))   # (t, nh, extent)
        rep = nh // nkv
        kk = np.repeat(k.transpose(1, 0, 2), rep, axis=0)                       # (nh, n, hd)
        vv = np.repeat(v.transpose(1, 0, 2), rep, axis=0)
        out = np.empty((t, nh, hd), np.float32)
        for a in range(0, t, ATTN_QB):
            b = min(t, a + ATTN_QB)
            d = pos[a:b, None] - kpos[None, :]                                  # (tb, n)
            sc = np.einsum("thd,hnd->htn", q[a:b], kk) / math.sqrt(hd)
            inb = (d >= 0) & (d < self.rel_extent)
            bias = np.take_along_axis(rel[a:b], np.clip(d, 0, self.rel_extent - 1)[:, None, :].repeat(nh, 1), axis=2)
            sc = sc + np.where(inb[:, None, :], bias, 0.0).transpose(1, 0, 2)
            ok = d >= 0
            if not self.full[i]:
                ok &= d < self.window
            sc = np.where(ok[None], sc, -np.inf)
            sc = np.concatenate([sc, sink[a:b].T[:, :, None]], axis=2)
            pr = _softmax(sc)[:, :, :-1]
            out[a:b] = np.einsum("htn,hnd->thd", pr, vv)
        return out.reshape(t, nh * hd)

    def _attention(self, i, slot, q_in, k_in, v_in, pos):
        p = "layers.%d.attn." % i
        q, r = self._qr(i, q_in, pos)
        k, v = self._kv(i, slot, k_in, v_in)
        if self.kv[slot] is not None:
            k = np.concatenate([self.kv[slot][0], k])
            v = np.concatenate([self.kv[slot][1], v])
        self.kv[slot] = (k, v)
        sink = q_in @ self.w(p + "attn_sink_proj.weight").T                     # (t, nh)
        out = self._attn_core(i, q, r, k, v, sink, pos)
        out = out * _sigmoid(q_in @ self.w(p + "gate_attn.weight").T)
        return out @ self.w(p + "wo_ud.weight").T

    def _moe(self, i, x):
        p = "layers.%d.mlp." % i
        if MOE_IN_BF16:
            x = _bf16_round(x)
        logits = x @ self.w(p + "gate.weight").T
        sc = _sigmoid(logits)
        sel = np.argsort(-(sc + self.w(p + "gate.bias")), axis=1, kind="stable")[:, :self.top_k]
        wt = np.take_along_axis(sc, sel, axis=1)
        wt = wt / (wt.sum(axis=1, keepdims=True) + 1e-20) * self.route_scale
        out = np.zeros_like(x)
        if ACTQ:
            nv = "model.llm.layers.%d.mlp.experts.w13_weight_amax" % i in self.st.header
            q = _nvfp4_act if nv else _mxfp8_act
            xq = q(_bf16_round(x))
        for e in np.unique(sel):
            rows, kpos = np.nonzero(sel == e)
            w13, d_w = self.expert(i, int(e))
            if ACTQ:
                gu = xq[rows] @ w13.T
                g, u = _bf16_round(gu[:, 0::2]), _bf16_round(gu[:, 1::2])
                act = (np.tanh(g / self.gate_cap) * self.gate_cap) * _sigmoid(g) * (np.tanh(u / self.up_cap) * self.up_cap)
                act = q(_bf16_round(act * wt[rows, kpos][:, None]))
                out[rows] += act @ d_w.T
                continue
            gu = x[rows] @ w13.T
            g, u = gu[:, 0::2], gu[:, 1::2]
            act = (np.tanh(g / self.gate_cap) * self.gate_cap) * _sigmoid(g) * (np.tanh(u / self.up_cap) * self.up_cap)
            out[rows] += (act @ d_w.T) * wt[rows, kpos][:, None]
        return out

    def _layer(self, i, slot, h, blocks, msgs, pos):
        """One visit of layer i (Inkling2Loop{Sliding,Full}{,Loop}DecoderLayer)."""
        p = "layers.%d." % i
        full, boundary = self.full[i], i % self.block == 0
        block_res = h
        if i == 0:
            qa = ka = va = h
        elif full:
            qa, ka, va = self._attn_res(self.w("attn_res.attn_queries.%d" % (i - 1)), blocks, h)
        else:
            qa = ka = va = self._attn_res(self.w("attn_res.attn_queries.%d" % (i - 1))[None], blocks, h)[0]
        if msgs is not None:
            c = p + "controllers."
            qa = self._gate(c + "attn.", qa, msgs[0])
            ka = self._gate(c + "k.", ka, msgs[1])
            va = self._gate(c + "v.", va, msgs[2])
        if full:
            q_in = _rms(qa, self.eps) * self.w(p + "q_input_norm.weight")
            k_in = _rms(ka, self.eps) * self.w(p + "k_input_norm.weight")
            v_in = _rms(va, self.eps) * self.w(p + "v_input_norm.weight")
        else:
            nw = self.w(p + "attn_norm.weight")
            q_in, k_in, v_in = (_rms(a, self.eps) * nw for a in (qa, ka, va))
        a = self._attention(i, slot, q_in, k_in, v_in, pos)
        a = self._sconv(a, self.w(p + "attn_sconv.weight"), slot, 2)
        if boundary:
            blocks = list(blocks) + [block_res]
            partial = a
        else:
            partial = block_res + a
        m = self._attn_res(self.w("attn_res.mlp_queries.%d" % i)[None], blocks, partial)[0]
        if msgs is not None:
            m = self._gate(p + "controllers.mlp.", m, msgs[3])
        m = self._moe(i, _rms(m, self.eps) * self.w(p + "mlp_norm.weight"))
        m = self._sconv(m, self.w(p + "mlp_sconv.weight"), slot, 3)
        return partial + m

    # ---- the model

    def embed(self, ids):
        x = np.stack([self.st.get_row("model.llm.embed.weight", int(t)) for t in ids])
        return _rms(x, self.eps) * self.w("embed_norm.weight")

    def forward(self, ids, hidden=False, embeds=None):
        """The logits (after the softcap) of the positions of ids, after those of the cache."""
        h = self.embed(ids) if embeds is None else embeds
        t = h.shape[0]
        pos = np.arange(self.pos, self.pos + t)
        hs = [h]
        blocks = []

        def run(i, slot, h, blocks, msgs=None):
            new = self._layer(i, slot, h, blocks, msgs, pos)
            if i % self.block == 0:
                blocks = blocks + [h]
            hs.append(new)
            return new, blocks

        for i in range(self.loop0):
            h, blocks = run(i, i, h, blocks)
        pre_h, pre_blocks = h, list(blocks)
        for i in range(self.loop0, self.loop1):
            h, blocks = run(i, i, h, blocks)
        n_loop = self.loop1 - self.loop0
        for ps in range(1, self.passes):
            prev_blocks, prev_h = blocks[len(pre_blocks) + 1:], h
            h, blocks = pre_h, list(pre_blocks)
            for j, i in enumerate(range(self.loop0, self.loop1)):
                msgs = self._attn_res(self.msg_q[j], prev_blocks, prev_h)
                h, blocks = run(i, self.L + (ps - 1) * n_loop + j, h, blocks, msgs)
        for i in range(self.loop1, self.L):
            h, blocks = run(i, i, h, blocks)
        out = self._attn_res(self.w("attn_res.output_query")[None], blocks, h)[0]
        out = _rms(out, self.eps) * self.w("norm.weight")
        hs[-1] = out        # (HF's last hidden entry: the final normed state, not layer 23's)
        logits = out @ self.unembed().T
        logits = np.tanh(logits / self.logit_cap) * self.logit_cap
        self.pos += t
        if hidden:
            return logits, np.stack(hs)
        return logits

    def unembed(self):
        u = self._w.get("unembed")
        if u is None:
            u = self._w["unembed"] = np.ascontiguousarray(
                self.st.get_rows("model.llm.unembed.weight", 0, self.vocab, dtype=np.float32))
        return u
